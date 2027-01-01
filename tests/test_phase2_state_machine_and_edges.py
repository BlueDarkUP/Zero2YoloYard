"""Test-first failure-injection & real-HTTP regression suite for H-11 state machine
and the 5 residual edge cases:

1. H-11 State Machine (Node.js failure injection):
   - Edit during fetch wait is NOT overwritten by stale GET response
   - HTTP 500 followed by 409 does not loop or wedge; next edit succeeds
   - GET failure after local edit does NOT reset local annotations to []
2. HTTP /cancelTask & bogus model_type:
   - Real POST /cancelTask stops extract_frames_task loop -> CANCELLED
   - agent_hub.handle_import_trained_model & database.create_model_entry reject bogus model_type
3. Strict annotation validation & KITTI NaN resilience:
   - AnnotationData.validate() and POST /saveFrameAnnotations reject unknown type,
     inverted/zero-area bbox, bool coordinates, and empty/whitespace labels
   - KittiExporter / Kitti3DExporter survive a single NaN object and emit valid Car
4. Datumaro bridge OBB missing angle:
   - 100x20 OBB rotated 30 deg with angle_deg=None and obb={} round-trips < 0.05px
5. Real HTTP /createDataset (cifar/mnist twice in background threads), yolo_cls split
   alignment, and CVAT exporter dropped-object warnings
6. Backup dataset zip overwrite rollback & real warnings
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zipfile
from unittest import mock

import numpy as np
from werkzeug.serving import make_server

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import agent_hub
import app as web_app
import auth_tokens
import background_tasks
import backup_restore
import config
import database
import file_storage
import settings_manager
from annotation_model import AnnotationData, AnnotationObject
from exporters.classification.yolo_cls import YoloClassificationExporter
from formats.cvat_io import CvatXmlExporter
from formats.datumaro_bridge import annotation_object_to_datumaro, datumaro_annotation_to_object
from formats.kitti_io import Kitti3DExporter, KittiExporter
from tests.helpers import cleanup_datasets, cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestPhase2StateMachineAndEdges(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        self.created_datasets = []
        self.created_backups = []
        self.tmpdir = tempfile.mkdtemp(prefix='z2yy_sm_')
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        admin = database.get_user_with_hash_by_username('admin')
        self.admin_token = auth_tokens.generate_auth_token(admin, config.STORAGE_DIR)
        self.client = web_app.app.test_client()

    def tearDown(self):
        for vu in self.created_videos:
            cleanup_video(vu)
        for prefix in self.created_datasets:
            cleanup_datasets(prefix)
        for bu in self.created_backups:
            try:
                database.delete_backup_archive(bu)
            except Exception:
                pass
            p = os.path.join(config.STORAGE_DIR, 'backups', f'{bu}.zip')
            if os.path.exists(p):
                os.remove(p)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _auth_headers(self):
        return {'Authorization': f'Bearer {self.admin_token}', 'Content-Type': 'application/json'}

    def _run_node(self, script: str):
        js_path = os.path.join(PROJECT_ROOT, 'static', 'js', 'annotation', 'annotation_core.js')
        proc = subprocess.run(['node', '-e', script, js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        return json.loads(proc.stdout.strip())

    # ==================== 1. H-11 State Machine Failure Injection ====================

    def test_h11_edit_during_fetch_wait_not_overwritten(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let resolveSave1;
const save1Promise = new Promise((r) => { resolveSave1 = r; });
const posts = [];
let serverFrame1 = { objects: [{ id: 'init' }], classifications: [] };

global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = (url, opts) => {
  if (url === '/saveFrameAnnotations') {
    const body = JSON.parse(opts.body);
    posts.push(body);
    if (posts.length === 1) {
      return save1Promise.then((res) => {
        serverFrame1 = JSON.parse(body.annotations_json);
        return res;
      });
    }
    serverFrame1 = JSON.parse(body.annotations_json);
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 3 }) });
  }
  if (url.includes('frame_number=1')) {
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: serverFrame1, version: 2 }) });
  }
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [], classifications: [] }, version: 1 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1], [2, 1]]);
  core._frameStates = new Map(); core._saveQueue = new Set(); core._savePumpPromise = null;
  core._pendingSaves = new Map(); core._failedSaves = new Map(); core._conflictSaves = new Map();
  core._inFlightSaveFrame = null; core._inFlightSaveSnapshot = null; core._isSaving = false; core._fetchSeq = 0;
  core.annotations = { objects: [{ id: 'edit1' }], classifications: [] };
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  // edit1 starts saving (in flight)
  const p1 = core.saveAnnotations(false);
  // switch to 2 then back to 1 (fetch waits on save1)
  core.loadFrame(2);
  core.loadFrame(1);
  // User makes edit2 on Frame 1 WHILE fetchAnnotations() is waiting
  core.annotations = { objects: [{ id: 'edit2' }], classifications: [] };
  core.saveAnnotations(false);
  // save1 finishes -> fetch must NOT overwrite edit2, and save2 must flush edit2
  resolveSave1({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 2 }) });
  await p1;
  if (core._savePumpPromise) await core._savePumpPromise;
  await new Promise((r) => setTimeout(r, 40));

  console.log(JSON.stringify({
    localIds: core.annotations.objects.map((o) => o.id),
    postCount: posts.length,
    serverIds: serverFrame1.objects.map((o) => o.id),
    lastExpectedVer: posts[posts.length - 1].expected_version,
  }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['localIds'], ['edit2'])
        self.assertEqual(out['serverIds'], ['edit2'])
        self.assertEqual(out['postCount'], 2)
        self.assertEqual(out['lastExpectedVer'], 2)

    def test_h11_failed_plus_409_does_not_loop_or_wedge(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
const posts = [];
global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = (url, opts) => {
  if (url === '/saveFrameAnnotations') {
    const body = JSON.parse(opts.body);
    posts.push(body);
    if (posts.length === 1) {
      return Promise.resolve({ ok: false, status: 500, json: () => Promise.resolve({ success: false, message: 'err' }) });
    }
    if (posts.length === 2) {
      return Promise.resolve({ ok: false, status: 409, json: () => Promise.resolve({ conflict: true, current_version: 10, last_modified_by: 'u2' }) });
    }
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 11 }) });
  }
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'srv' }], classifications: [] }, version: 10 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]);
  core._frameStates = new Map(); core._saveQueue = new Set(); core._savePumpPromise = null;
  core._pendingSaves = new Map(); core._failedSaves = new Map(); core._conflictSaves = new Map();
  core._inFlightSaveFrame = null; core._inFlightSaveSnapshot = null; core._isSaving = false; core._fetchSeq = 0;
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  core.annotations = { objects: [{ id: 'e1' }], classifications: [] };
  await core.saveAnnotations(false); // 500
  core.annotations = { objects: [{ id: 'e2' }], classifications: [] };
  await core.saveAnnotations(false); // 409 -> current_version becomes 10
  await new Promise((r) => setTimeout(r, 20));
  core.annotations = { objects: [{ id: 'e3' }], classifications: [] };
  const finalRes = await core.saveAnnotations(false); // must use version 10 and succeed

  console.log(JSON.stringify({
    postCount: posts.length,
    thirdExpectedVer: posts[2] ? posts[2].expected_version : null,
    finalOk: finalRes && finalRes.success,
    finalVer: finalRes && finalRes.version,
  }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['postCount'], 3)
        self.assertEqual(out['thirdExpectedVer'], 10)
        self.assertTrue(out['finalOk'])
        self.assertEqual(out['finalVer'], 11)

    def test_h11_get_failure_followed_by_edit_not_overwritten(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let rejectGet;
const getPromise = new Promise((_, rej) => { rejectGet = rej; });
global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = (url) => {
  if (url.includes('/getFrameAnnotations')) return getPromise;
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 2 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]);
  core._frameStates = new Map(); core._saveQueue = new Set(); core._savePumpPromise = null;
  core._pendingSaves = new Map(); core._failedSaves = new Map(); core._conflictSaves = new Map();
  core._inFlightSaveFrame = null; core._inFlightSaveSnapshot = null; core._isSaving = false; core._fetchSeq = 0;
  core.annotations = { objects: [], classifications: [] };
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  const pGet = core.fetchAnnotations();
  core.annotations = { objects: [{ id: 'edit_local' }], classifications: [] };
  await core.saveAnnotations(false);
  rejectGet(new Error('network down'));
  await pGet;
  await new Promise((r) => setTimeout(r, 20));
  console.log(JSON.stringify({ ids: core.annotations.objects.map((o) => o.id) }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['ids'], ['edit_local'])

    # ==================== 2. HTTP /cancelTask & bogus model_type ====================

    def test_http_cancel_task_cancels_extracting_video(self):
        vu = database.create_video_entry(unique_desc('http_cancel'), 'dummy.mp4', 100, int(time.time() * 1000))
        self.created_videos.append(vu)
        vpath = file_storage.get_video_path(vu)
        os.makedirs(os.path.dirname(vpath), exist_ok=True)
        with open(vpath, 'wb') as f:
            f.write(b'0')

        import cv2
        class SlowCap:
            def __init__(self, _p): self.i = 0
            def isOpened(self): return True
            def get(self, prop):
                return {cv2.CAP_PROP_FRAME_WIDTH: 32, cv2.CAP_PROP_FRAME_HEIGHT: 24,
                        cv2.CAP_PROP_FPS: 10.0, cv2.CAP_PROP_FRAME_COUNT: 40}.get(prop, 0)
            def set(self, *_a): pass
            def read(self):
                if self.i >= 40: return False, None
                self.i += 1; time.sleep(0.02)
                return True, np.zeros((24, 32, 3), dtype=np.uint8)
            def release(self): pass

        with mock.patch.object(cv2, 'VideoCapture', SlowCap):
            t = threading.Thread(target=background_tasks.extract_frames_task, args=(vu, 1))
            t.start()
            deadline = time.time() + 2.0
            while time.time() < deadline and background_tasks.active_tasks.get(vu) != 'EXTRACTING':
                time.sleep(0.01)
            self.assertEqual(background_tasks.active_tasks.get(vu), 'EXTRACTING')
            resp = self.client.post('/cancelTask', data=json.dumps({'video_uuid': vu}), headers=self._auth_headers())
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())

        self.assertEqual(database.get_video_entity(vu)['status'], 'CANCELLED')

    def test_bogus_model_type_rejected(self):
        fake_pt = os.path.join(self.tmpdir, 'w.pt')
        with open(fake_pt, 'wb') as f:
            f.write(b'pt')
        with self.assertRaises(ValueError):
            database.create_model_entry(unique_desc('bogus'), 'w.pt', 2, int(time.time() * 1000), '', 'bogus_xyz')
        with self.assertRaises(ValueError):
            agent_hub.handle_import_trained_model({
                'description': unique_desc('bogus2'),
                'model_path': fake_pt,
                'model_type': 'bogus_xyz',
            })

    # ==================== 3. Strict validation & KITTI NaN ====================

    def test_invalid_annotations_rejected_with_400_and_validate_reports_errors(self):
        vu = create_frame_project(unique_desc('strict_val'), frames=1)
        self.created_videos.append(vu)

        cases = [
            {'objects': [{'id': 'o1', 'type': 'alien_shape', 'label': 'car', 'bbox': [1, 2, 10, 20]}], 'classifications': []},
            {'objects': [{'id': 'o2', 'type': 'bbox', 'label': 'car', 'bbox': [50, 50, 10, 10]}], 'classifications': []},
            {'objects': [{'id': 'o3', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 10, 20]}], 'classifications': []},
            {'objects': [{'id': 'o4', 'type': 'bbox', 'label': 'car', 'bbox': [True, 0, 20, 20]}], 'classifications': []},
            {'objects': [{'id': 'o5', 'type': 'bbox', 'label': '   ', 'bbox': [1, 2, 20, 20]}], 'classifications': []},
        ]
        for idx, payload in enumerate(cases):
            ann = AnnotationData.from_dict(payload)
            self.assertTrue(len(ann.validate()) > 0, f'Case {idx} should fail validate(): {payload}')
            resp = self.client.post(
                '/saveFrameAnnotations',
                data=json.dumps({
                    'video_uuid': vu, 'frame_number': 0,
                    'annotations_json': json.dumps(payload), 'expected_version': 1,
                }),
                headers=self._auth_headers(),
            )
            self.assertEqual(resp.status_code, 400, f'Case {idx} expected 400, got {resp.status_code}: {resp.get_data(as_text=True)}')

    def test_kitti_export_survives_single_nan_object(self):
        bad = AnnotationObject(id='bad', type='bbox', label='Car', bbox=[float('nan'), 1, 20, 30])
        good = AnnotationObject(id='good', type='bbox', label='Car', bbox=[10, 20, 60, 80])
        frames = [{'frame_number': 0, 'annotations': AnnotationData(objects=[bad, good])}]
        for key, exp in [('2d', KittiExporter()), ('3d', Kitti3DExporter())]:
            out_dir = os.path.join(self.tmpdir, f'kitti_{key}')
            exp.export(out_dir, frames, ['Car'], save_media=False)
            with open(os.path.join(out_dir, 'label_2', '000000.txt'), 'r', encoding='utf-8') as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0].startswith('Car '))

    # ==================== 4. Datumaro OBB missing angle ====================

    def test_datumaro_obb_missing_angle_derives_from_corners(self):
        cx, cy, w, h, angle_deg = 100.0, 80.0, 100.0, 20.0, 30.0
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        corners = [
            [cx + sx * (w / 2) * c - sy * (h / 2) * s, cy + sx * (w / 2) * s + sy * (h / 2) * c]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        obj = AnnotationObject(id='obb_no_angle', type='obb', label='car', points=corners, angle_deg=None, obb={})
        dm_ann = annotation_object_to_datumaro(obj, 0, annotation_type='obb')
        self.assertIsNotNone(dm_ann)

        class FakeCat:
            items = [type('L', (), {'name': 'car'})()]

        rec = datumaro_annotation_to_object(dm_ann, FakeCat())
        for rp in rec.points:
            dist = min(math.hypot(rp[0] - bp[0], rp[1] - bp[1]) for bp in corners)
            self.assertLess(dist, 0.05, f'Missing-angle OBB corner error {dist:.2f}px')

    # ==================== 5. Real HTTP cifar/mnist + yolo_cls split + CVAT warnings ====================

    def test_real_http_create_dataset_cifar_and_mnist_twice(self):
        vu = create_frame_project(unique_desc('cls_http'), frames=2, annotation_type='classification')
        self.created_videos.append(vu)
        database.save_frame_annotations(vu, 0, json.dumps({'objects': [], 'classifications': ['cat']}), user='admin', auto_register_classes=True)
        database.save_frame_annotations(vu, 1, json.dumps({'objects': [], 'classifications': ['dog']}), user='admin', auto_register_classes=True)

        srv = make_server('127.0.0.1', 0, web_app.app, threaded=True)
        port = srv.server_address[1]
        st = threading.Thread(target=srv.serve_forever, daemon=True)
        st.start()
        try:
            for fmt in ('cifar', 'cifar', 'mnist', 'mnist'):
                desc = unique_desc(f'http_{fmt}')
                self.created_datasets.append(desc)
                payload = {
                    'description': desc,
                    'video_uuids': [vu],
                    'eval_percent': 0,
                    'test_percent': 0,
                    'export_format': fmt,
                }
                req = urllib.request.Request(
                    f'http://127.0.0.1:{port}/createDataset',
                    data=json.dumps(payload).encode('utf-8'),
                    headers=self._auth_headers(),
                    method='POST',
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read().decode('utf-8'))
                self.assertTrue(body.get('success'), body)
                ds_uuid = body['dataset_uuid']
                deadline = time.time() + 30.0
                ds = None
                while time.time() < deadline:
                    ds = database.get_dataset_entity(ds_uuid)
                    if ds and ds['status'] in ('READY', 'FAILED'):
                        break
                    time.sleep(0.1)
                self.assertEqual(ds['status'], 'READY', f'{fmt} failed under real HTTP thread: {ds}')
        finally:
            srv.shutdown()

    def test_yolo_cls_preserves_class_dirs_across_splits(self):
        vu = create_frame_project(unique_desc('ycls_split'), frames=2, annotation_type='classification')
        self.created_videos.append(vu)
        frames = [
            {'video_uuid': vu, 'frame_number': 0, 'annotations': AnnotationData(classifications=['cat']), 'width': 128, 'height': 96},
            {'video_uuid': vu, 'frame_number': 1, 'annotations': AnnotationData(classifications=['dog']), 'width': 128, 'height': 96},
        ]
        out_dir = os.path.join(self.tmpdir, 'ycls_out')
        with mock.patch.object(settings_manager, 'load_settings', return_value={**settings_manager.load_settings(), 'dataset_split_strategy': 'random'}):
            YoloClassificationExporter().export(out_dir, frames, ['cat', 'dog'], eval_percent=50, test_percent=0)
        for split in ('train', 'val'):
            split_dir = os.path.join(out_dir, split)
            self.assertTrue(os.path.isdir(split_dir), f'Missing split dir {split}')
            self.assertTrue(os.path.isdir(os.path.join(split_dir, 'cat')), f'{split} missing cat/')
            self.assertTrue(os.path.isdir(os.path.join(split_dir, 'dog')), f'{split} missing dog/')

    def test_cvat_exporter_records_dropped_unsupported_objects(self):
        kp_obj = AnnotationObject(
            id='u1', type='unsupported_shape', label='person',
            points=[[10, 10]],
        )
        frames = [{'frame_number': 0, 'width': 128, 'height': 96, 'annotations': AnnotationData(objects=[kp_obj])}]
        exp = CvatXmlExporter()
        exp.export(os.path.join(self.tmpdir, 'cvat_warn'), frames, ['person'], save_media=False)
        self.assertTrue(bool(getattr(exp, 'last_warnings', [])), 'Expected CvatXmlExporter.last_warnings to record dropped unsupported object')

    # ==================== 6. Backup dataset zip rollback & real warnings ====================

    def test_backup_restore_overwrite_preserves_dataset_zip_on_failure(self):
        vu = create_frame_project(unique_desc('bk_dszip'), frames=1)
        self.created_videos.append(vu)
        ds_desc = unique_desc('ds_rb')
        self.created_datasets.append(ds_desc)
        ds_uuid = database.create_dataset_entry(ds_desc, [vu], int(time.time() * 1000))
        zip_dest = file_storage.get_dataset_zip_path(ds_uuid)
        os.makedirs(os.path.dirname(zip_dest), exist_ok=True)
        with open(zip_dest, 'wb') as f:
            f.write(b'ORIGINAL_ZIP_BYTES')
        database.update_dataset_status(ds_uuid, 'READY', zip_path=zip_dest)

        vid_row = dict(database.get_video_entity(vu))
        ds_row = dict(database.get_dataset_entity(ds_uuid))
        ent_bytes = json.dumps({
            'videos': [vid_row],
            'datasets': [ds_row],
            'tasks': [],
            'review_logs': [],
            'class_labels': {},
        }).encode('utf-8')
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode='wb') as gz:
            pass
        ann_bytes = buf.getvalue()
        new_zip_bytes = b'NEW_BACKUP_ZIP_BYTES'
        ds_arc = f'data/datasets/{ds_uuid}.zip'
        manifest = {
            'format': backup_restore.BACKUP_FORMAT,
            'version': backup_restore.BACKUP_VERSION,
            'checksums': {
                'entities.json': hashlib.sha256(ent_bytes).hexdigest(),
                'annotations.jsonl.gz': hashlib.sha256(ann_bytes).hexdigest(),
                ds_arc: hashlib.sha256(new_zip_bytes).hexdigest(),
            },
        }
        bk_path = os.path.join(self.tmpdir, 'ds_overwrite_fail.zip')
        with zipfile.ZipFile(bk_path, 'w') as zf:
            zf.writestr('manifest.json', json.dumps(manifest))
            zf.writestr('entities.json', ent_bytes)
            zf.writestr('annotations.jsonl.gz', ann_bytes)
            zf.writestr(ds_arc, new_zip_bytes)

        orig_execute = None
        def boom_on_dataset_insert(sql, *args, **kwargs):
            if 'INSERT OR REPLACE INTO datasets' in str(sql):
                raise RuntimeError('injected DB failure after dataset zip write')
            return orig_execute(sql, *args, **kwargs)

        orig_begin = database.engine.begin
        class WrappedBegin:
            def __enter__(self_inner):
                self_inner.cm = orig_begin()
                conn = self_inner.cm.__enter__()
                nonlocal orig_execute
                orig_execute = conn.execute
                conn.execute = boom_on_dataset_insert
                return conn
            def __exit__(self_inner, exc_type, exc, tb):
                return self_inner.cm.__exit__(exc_type, exc, tb)

        with mock.patch.object(database.engine, 'begin', side_effect=lambda: WrappedBegin()):
            with self.assertRaises(RuntimeError):
                backup_restore.restore_backup('', zip_path=bk_path, options={'conflict_policy': 'overwrite'})

        self.assertTrue(os.path.exists(zip_dest), 'Original dataset zip was deleted on failed overwrite restore!')
        with open(zip_dest, 'rb') as f:
            self.assertEqual(f.read(), b'ORIGINAL_ZIP_BYTES')

    def test_backup_restore_reports_real_warnings(self):
        vu = create_frame_project(unique_desc('bk_warn'), frames=1)
        self.created_videos.append(vu)
        bu = database.create_backup_archive('project', unique_desc('bkw'), 'admin')
        self.created_backups.append(bu)
        res = backup_restore.export_backup(bu, scope='project', video_uuids=[vu], options={'media_mode': 'full'})
        restored = backup_restore.restore_backup('', zip_path=res['file_path'], options={'conflict_policy': 'skip'})
        self.assertTrue(len(restored.get('warnings', [])) > 0, f'Expected non-empty warnings on skip restore, got: {restored}')


if __name__ == '__main__':
    unittest.main()
