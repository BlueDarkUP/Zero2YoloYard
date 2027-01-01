"""Test-first regression suite for the 6 Phase 2 edge-case clusters:

1. H-11 edges (Node.js):
   - Stale fetch when switching back to a frame whose save is still in flight
   - HTTP 500 save shows error toast and records failed save
   - HTTP 409 preserves newer queued pending edit in _conflictSaves
2. AI tool & task cancel/status edges:
   - z2yy_sam_prompt_predict returns success: False when SAM returns None
   - z2yy_cancel_task actually stops extract_frames_task loop -> CANCELLED
   - z2yy_get_task_status returns real video task status
3. NaN string "NaN" & legacy NaN DB rows:
   - HTTP /saveFrameAnnotations and bulk_save_frame_annotations reject string "NaN"
   - Legacy raw NaN in DB does not crash YOLO/COCO/VOC exports or poison COCO JSON
4. Datumaro bridge OBB cyclic point-order:
   - All 4 cyclic rotations of a 100x20 OBB at 30 deg round-trip within < 0.05px
5. Classification HTTP collection layer & empty zip:
   - folder_classification and cifar keep both 'cat' and 'dog' classes
   - Missing images yielding an empty zip mark dataset FAILED (not READY)
6. Backup symlink escape, atomic overwrite restore, and real-HTTP settings race:
   - export_backup never follows symlinks outside STORAGE_DIR (e.g. settings.json)
   - restore_backup(overwrite) rolls back DB & files cleanly on malformed annotations
   - Real threaded Werkzeug HTTP server concurrent POST /api/settings loses 0 keys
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
from sqlalchemy import text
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
from annotation_model import AnnotationData, AnnotationObject, strict_json_loads
from exporters.detection.coco_detect import COCODetectionExporter
from exporters.detection.pascal_voc import PascalVOCExporter
from exporters.detection.yolo_detect import YoloDetectionExporter
from formats.datumaro_bridge import annotation_object_to_datumaro, datumaro_annotation_to_object
from tests.helpers import cleanup_datasets, cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestPhase2EdgeCases(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        self.created_datasets = []
        self.created_backups = []
        self.tmpdir = tempfile.mkdtemp(prefix='z2yy_p2edge_')
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        self.orig_settings = settings_manager.load_settings()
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
        settings_manager.save_settings(self.orig_settings, overwrite=True)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _auth_headers(self):
        return {'Authorization': f'Bearer {self.admin_token}', 'Content-Type': 'application/json'}

    def _run_node(self, script: str):
        js_path = os.path.join(PROJECT_ROOT, 'static', 'js', 'annotation', 'annotation_core.js')
        proc = subprocess.run(['node', '-e', script, js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        return json.loads(proc.stdout.strip())

    # ==================== 1. H-11 edge cases ====================

    def test_h11_stale_fetch_on_switch_back_does_not_overwrite_edit(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');

let resolveSave1;
const save1Promise = new Promise((r) => { resolveSave1 = r; });
let serverFrame1 = { objects: [{ id: 'old' }], classifications: [] };
let serverVer1 = 1;

global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = {
  getElementById: () => ({
    getContext: () => ({}),
    addEventListener: () => {},
    getBoundingClientRect: () => ({ width: 100, height: 100, left: 0, top: 0 }),
    width: 100, height: 100
  })
};
global.Image = class {};
global.fetch = (url, opts) => {
  if (url === '/saveFrameAnnotations') {
    const body = JSON.parse(opts.body);
    return save1Promise.then((res) => {
      if (res.status === 200) {
        serverFrame1 = JSON.parse(body.annotations_json);
        serverVer1 = 2;
      }
      return res;
    });
  }
  if (url.includes('frame_number=1')) {
    // Snapshot server state at request time (stale if requested before save1 finishes)
    const snap = JSON.parse(JSON.stringify(serverFrame1));
    const v = serverVer1;
    return Promise.resolve({
      ok: true,
      status: 200,
      json: () => Promise.resolve({ success: true, annotations: snap, version: v })
    });
  }
  return Promise.resolve({
    ok: true,
    status: 200,
    json: () => Promise.resolve({ success: true, annotations: { objects: [], classifications: [] }, version: 1 })
  });
};

vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1';
  core.currentFrame = 1;
  core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1], [2, 1]]);
  core._pendingSaves = new Map();
  core._inFlightSaveFrame = null;
  core._inFlightSaveSnapshot = null;
  core._failedSaves = new Map();
  core._conflictSaves = new Map();
  core._isSaving = false;
  core._fetchSeq = 0;
  core.annotations = { objects: [{ id: 'edit1' }], classifications: [] };
  core.history = [];
  core.historyIndex = -1;
  core.saveStateToHistory = () => {};
  core.updateSidebarList = () => {};
  core.render = () => {};

  const pSave = core.saveAnnotations(false);
  core.loadFrame(2);
  core.loadFrame(1);
  // Resolve save1 slightly later
  setTimeout(() => {
    resolveSave1({ status: 200, ok: true, json: () => Promise.resolve({ success: true, version: 2 }) });
  }, 20);
  await pSave;
  await new Promise((r) => setTimeout(r, 40));
  console.log(JSON.stringify({ ids: (core.annotations.objects || []).map((o) => o.id) }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['ids'], ['edit1'])

    def test_h11_http_500_shows_error_and_records_failed_save(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
const toasts = [];
global.window = { currentSettings: {}, showToast: (m) => toasts.push(m), addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = () => Promise.resolve({
  ok: false, status: 500,
  json: () => Promise.resolve({ success: false, message: 'boom' })
});
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1';
  core.currentFrame = 1;
  core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]);
  core._pendingSaves = new Map();
  core._inFlightSaveFrame = null;
  core._inFlightSaveSnapshot = null;
  core._failedSaves = new Map();
  core._conflictSaves = new Map();
  core._isSaving = false;
  core._fetchSeq = 0;
  core.annotations = { objects: [{ id: 'x1' }], classifications: [] };
  core.history = [];
  core.historyIndex = -1;
  core.saveStateToHistory = () => {};
  core.updateSidebarList = () => {};
  core.render = () => {};

  const res = await core.saveAnnotations(false);
  console.log(JSON.stringify({
    toasts,
    hasFailed: core._failedSaves instanceof Map && core._failedSaves.has(1),
    ok: res && res.success
  }));
})();
"""
        out = self._run_node(script)
        self.assertTrue(out['hasFailed'], f'Expected frame 1 in _failedSaves, got: {out}')
        self.assertTrue(len(out['toasts']) >= 1 and '500' in out['toasts'][0], f'Expected 500 toast, got: {out}')
        self.assertFalse(bool(out['ok']))

    def test_h11_409_does_not_silently_drop_newer_pending_edit(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let resolveFirst;
const firstPromise = new Promise((r) => { resolveFirst = r; });
global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = (url) => {
  if (url === '/saveFrameAnnotations') return firstPromise;
  return Promise.resolve({
    ok: true, status: 200,
    json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'srv' }], classifications: [] }, version: 9 })
  });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1';
  core.currentFrame = 1;
  core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]);
  core._pendingSaves = new Map();
  core._inFlightSaveFrame = null;
  core._inFlightSaveSnapshot = null;
  core._failedSaves = new Map();
  core._conflictSaves = new Map();
  core._isSaving = false;
  core._fetchSeq = 0;
  core.annotations = { objects: [{ id: 'edit1' }], classifications: [] };
  core.history = [];
  core.historyIndex = -1;
  core.saveStateToHistory = () => {};
  core.updateSidebarList = () => {};
  core.render = () => {};

  const p = core.saveAnnotations(false);
  core.annotations = { objects: [{ id: 'edit2' }], classifications: [] };
  core.saveAnnotations(false);
  resolveFirst({
    ok: false, status: 409,
    json: () => Promise.resolve({ conflict: true, current_version: 9, last_modified_by: 'other' })
  });
  await p;
  const saved = core._conflictSaves instanceof Map ? core._conflictSaves.get(1) : null;
  console.log(JSON.stringify({
    preserved: saved ? JSON.parse(saved.annotationsJson).objects.map((o) => o.id) : null
  }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['preserved'], ['edit2'])

    # ==================== 2. AI tool & task cancel/status ====================

    def test_sam_prompt_predict_returns_false_when_model_unavailable(self):
        vu = create_frame_project(unique_desc('sam_none'), frames=1, with_media=True)
        self.created_videos.append(vu)
        import ultralytics_sam_tasks
        with mock.patch.object(ultralytics_sam_tasks, 'predict_box_from_point_ultralytics', return_value=None):
            res = agent_hub.handle_sam_prompt_predict({
                'video_uuid': vu, 'frame_number': 0,
                'points': [[10, 10]], 'point_labels': [1],
            })
        self.assertFalse(res['success'], f'Expected success=False when SAM returns None, got: {res}')

    def test_cancel_extraction_actually_stops_loop_and_status_reports_real_state(self):
        vu = database.create_video_entry(unique_desc('cancel_ext'), 'dummy.mp4', 100, int(time.time() * 1000))
        self.created_videos.append(vu)
        vpath = file_storage.get_video_path(vu)
        os.makedirs(os.path.dirname(vpath), exist_ok=True)
        with open(vpath, 'wb') as f:
            f.write(b'0')

        import cv2

        class FakeCap:
            def __init__(self, _path):
                self.idx = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 32
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 24
                if prop == cv2.CAP_PROP_FPS:
                    return 10.0
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                return 0

            def set(self, *_a):
                pass

            def read(self):
                if self.idx >= 30:
                    return False, None
                self.idx += 1
                time.sleep(0.02)
                return True, np.zeros((24, 32, 3), dtype=np.uint8)

            def release(self):
                pass

        with mock.patch.object(cv2, 'VideoCapture', FakeCap):
            t = threading.Thread(target=background_tasks.extract_frames_task, args=(vu, 1))
            t.start()
            # Wait until extraction actually starts
            deadline = time.time() + 2.0
            while time.time() < deadline and background_tasks.active_tasks.get(vu) != 'EXTRACTING':
                time.sleep(0.01)
            self.assertEqual(background_tasks.active_tasks.get(vu), 'EXTRACTING')

            st_during = agent_hub.handle_get_task_status({'task_uuid': vu})
            self.assertNotEqual(st_during.get('status'), 'UNKNOWN_OR_COMPLETED')

            cancel_res = agent_hub.handle_cancel_task({'video_uuid': vu})
            self.assertTrue(cancel_res['success'])
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())

        ent = database.get_video_entity(vu)
        self.assertEqual(ent['status'], 'CANCELLED', f"Expected CANCELLED, got {ent['status']}")

    # ==================== 3. String "NaN" & legacy NaN DB rows ====================

    def test_bulk_save_and_http_reject_string_nan(self):
        vu = create_frame_project(unique_desc('str_nan'), frames=2, with_media=False)
        self.created_videos.append(vu)
        payload_str = json.dumps({
            'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': ['NaN', 1, 20, 30]}],
            'classifications': [],
        })
        resp = self.client.post(
            '/saveFrameAnnotations',
            data=json.dumps({'video_uuid': vu, 'frame_number': 0, 'annotations_json': payload_str, 'expected_version': 1}),
            headers=self._auth_headers(),
        )
        self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))

        written = database.bulk_save_frame_annotations(vu, [(0, payload_str)], user='admin')
        self.assertEqual(written, 0)
        self.assertEqual((database.get_frame_annotations(vu, 0) or {}).get('objects', []), [])

    def test_legacy_nan_in_db_does_not_crash_or_poison_exports(self):
        vu = create_frame_project(unique_desc('legacy_nan'), frames=2, with_media=True)
        self.created_videos.append(vu)
        bad_raw = '{"objects":[{"id":"bad","type":"bbox","label":"car","bbox":[NaN,0,10,10]},{"id":"ok","type":"bbox","label":"car","bbox":[5,5,25,25]}],"classifications":[]}'
        with database.engine.begin() as conn:
            conn.execute(
                text("UPDATE video_frames SET annotations_json = :aj WHERE video_uuid = :vu AND frame_number = 0"),
                {'aj': bad_raw, 'vu': vu},
            )

        row = database.get_frame_annotations(vu, 0)
        ann = AnnotationData.from_dict(row) if isinstance(row, dict) else AnnotationData.empty()
        frames = [{'video_uuid': vu, 'frame_number': 0, 'annotations': ann, 'width': 128, 'height': 96}]
        for name, exp in [('yolo', YoloDetectionExporter()), ('coco', COCODetectionExporter()), ('voc', PascalVOCExporter())]:
            out_dir = os.path.join(self.tmpdir, f'exp_{name}')
            exp.export(out_dir, frames, ['car'], eval_percent=0, test_percent=0)
            if name == 'coco':
                coco_path = os.path.join(out_dir, 'annotations.json')
                with open(coco_path, 'r', encoding='utf-8') as f:
                    parsed = strict_json_loads(f.read())
                self.assertEqual(len(parsed['annotations']), 1)

    # ==================== 4. Datumaro bridge OBB cyclic point order ====================

    def test_datumaro_obb_cyclic_point_order_zero_error(self):
        cx, cy, w, h, angle_deg = 100.0, 80.0, 100.0, 20.0, 30.0
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        base_corners = [
            [cx + sx * (w / 2) * c - sy * (h / 2) * s, cy + sx * (w / 2) * s + sy * (h / 2) * c]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        for shift in range(4):
            rotated_pts = base_corners[shift:] + base_corners[:shift]
            obj = AnnotationObject(
                id=f'obb_{shift}', type='obb', label='car',
                points=rotated_pts, angle_deg=angle_deg, obb={},
            )
            dm_ann = annotation_object_to_datumaro(obj, 0, annotation_type='obb')
            self.assertIsNotNone(dm_ann)

            class FakeCat:
                items = [type('L', (), {'name': 'car'})()]

            rec = datumaro_annotation_to_object(dm_ann, FakeCat())
            self.assertIsNotNone(rec)
            # Match each recovered corner to nearest original corner
            for rp in rec.points:
                dist = min(math.hypot(rp[0] - bp[0], rp[1] - bp[1]) for bp in base_corners)
                self.assertLess(dist, 0.05, f'Cyclic shift {shift} had corner error {dist:.2f}px')

    # ==================== 5. Classification collection layer & empty zip ====================

    def test_create_dataset_folder_classification_keeps_all_classes_and_frames(self):
        vu = create_frame_project(unique_desc('cls_col'), frames=2, annotation_type='classification', with_media=True)
        self.created_videos.append(vu)
        database.save_frame_annotations(vu, 0, json.dumps({'objects': [], 'classifications': ['cat']}), user='admin', auto_register_classes=True)
        database.save_frame_annotations(vu, 1, json.dumps({'objects': [], 'classifications': ['dog']}), user='admin', auto_register_classes=True)

        for fmt in ('folder_classification', 'cifar'):
            prefix = unique_desc(f'ds_{fmt}')
            self.created_datasets.append(prefix)
            ds_uuid = database.create_dataset_entry(prefix, json.dumps([vu]), int(time.time() * 1000))
            background_tasks.create_dataset_task(ds_uuid, [vu], eval_percent=0, test_percent=0, export_format=fmt)
            ds = database.get_dataset_entity(ds_uuid)
            self.assertEqual(ds['status'], 'READY', f'{fmt} failed: {ds}')
            sorted_labels = json.loads(ds['sorted_label_list'])
            self.assertEqual(sorted_labels, ['cat', 'dog'], f'{fmt} lost class labels: {sorted_labels}')
            self.assertTrue(ds['zip_path'] and os.path.exists(ds['zip_path']))
            with zipfile.ZipFile(ds['zip_path'], 'r') as zf:
                names = zf.namelist()
            self.assertTrue(len(names) > 0)
            if fmt == 'folder_classification':
                self.assertTrue(any('cat' in n for n in names), names)
                self.assertTrue(any('dog' in n for n in names), names)

    def test_create_dataset_empty_zip_marks_failed_not_ready(self):
        vu = create_frame_project(unique_desc('cls_empty'), frames=1, annotation_type='classification', with_media=False)
        self.created_videos.append(vu)
        # create_frame_project() always writes media files; delete them to simulate missing images on disk
        f_path = file_storage.get_frame_path(vu, 0)
        if os.path.exists(f_path):
            os.remove(f_path)
        database.save_frame_annotations(vu, 0, json.dumps({'objects': [], 'classifications': ['cat']}), user='admin')

        prefix = unique_desc('ds_empty')
        self.created_datasets.append(prefix)
        ds_uuid = database.create_dataset_entry(prefix, json.dumps([vu]), int(time.time() * 1000))
        background_tasks.create_dataset_task(ds_uuid, [vu], eval_percent=0, test_percent=0, export_format='folder_classification')
        ds = database.get_dataset_entity(ds_uuid)
        self.assertEqual(ds['status'], 'FAILED', f'Empty zip should be FAILED, got: {ds}')
        self.assertFalse(bool(ds.get('zip_path')) and os.path.exists(ds.get('zip_path')))

    # ==================== 6. Backup symlink escape, atomic overwrite restore, real HTTP settings race ====================

    def test_backup_export_does_not_follow_symlinks(self):
        vu = create_frame_project(unique_desc('bk_sym'), frames=1, with_media=True)
        self.created_videos.append(vu)
        evil_file = os.path.join(file_storage.get_frame_dir(vu), 'evil.jpg')
        with open(evil_file, 'wb') as f:
            f.write(b'DO_NOT_LEAK_CANARY')

        orig_islink = os.path.islink
        def fake_islink(p):
            if os.path.abspath(p) == os.path.abspath(evil_file):
                return True
            return orig_islink(p)

        bu = database.create_backup_archive('project', unique_desc('bk'), 'admin')
        self.created_backups.append(bu)
        with mock.patch('os.path.islink', side_effect=fake_islink):
            res = backup_restore.export_backup(bu, scope='project', video_uuids=[vu], options={'media_mode': 'full'})
        with zipfile.ZipFile(res['file_path'], 'r') as zf:
            names = zf.namelist()
            self.assertNotIn(f'data/frames/{vu}/evil.jpg', names)
            for n in names:
                if n.endswith('.jpg') or n.endswith('.json'):
                    self.assertNotIn(b'DO_NOT_LEAK_CANARY', zf.read(n))

    def test_backup_export_blocks_outside_realpath(self):
        vu = create_frame_project(unique_desc('bk_rp'), frames=1, with_media=True)
        self.created_videos.append(vu)
        evil_file = os.path.join(file_storage.get_frame_dir(vu), 'escape.jpg')
        with open(evil_file, 'wb') as f:
            f.write(b'OUTSIDE_CANARY')
        outside_path = os.path.join(self.tmpdir, 'outside_secret.json')
        orig_realpath = os.path.realpath
        def fake_realpath(p):
            if os.path.abspath(p) == os.path.abspath(evil_file):
                return orig_realpath(outside_path)
            return orig_realpath(p)

        bu = database.create_backup_archive('project', unique_desc('bkrp'), 'admin')
        self.created_backups.append(bu)
        with mock.patch('os.path.realpath', side_effect=fake_realpath):
            res = backup_restore.export_backup(bu, scope='project', video_uuids=[vu], options={'media_mode': 'full'})
        with zipfile.ZipFile(res['file_path'], 'r') as zf:
            self.assertNotIn(f'data/frames/{vu}/escape.jpg', zf.namelist())

    def test_backup_restore_overwrite_rolls_back_on_failure(self):
        vu = create_frame_project(unique_desc('bk_atomic'), frames=2, with_media=True)
        self.created_videos.append(vu)
        orig_ann = json.dumps({'objects': [{'id': 'keep', 'type': 'bbox', 'label': 'car', 'bbox': [1, 2, 10, 20]}], 'classifications': []})
        database.save_frame_annotations(vu, 0, orig_ann, user='admin')
        orig_frame_path = file_storage.get_frame_path(vu, 0)
        with open(orig_frame_path, 'rb') as f:
            orig_frame_bytes = f.read()

        # Build a valid-checksum backup containing corrupted JSONL inside annotations.jsonl.gz
        ent_bytes = json.dumps({
            'videos': [dict(database.get_video_entity(vu))],
            'tasks': [], 'datasets': [], 'review_logs': [], 'class_labels': {},
        }).encode('utf-8')
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode='wb') as gz:
            gz.write(b'{not valid json at all\n')
        ann_bytes = buf.getvalue()
        manifest = {
            'format': backup_restore.BACKUP_FORMAT,
            'version': backup_restore.BACKUP_VERSION,
            'checksums': {
                'entities.json': hashlib.sha256(ent_bytes).hexdigest(),
                'annotations.jsonl.gz': hashlib.sha256(ann_bytes).hexdigest(),
            },
        }
        bad_zip = os.path.join(self.tmpdir, 'bad_overwrite.zip')
        with zipfile.ZipFile(bad_zip, 'w') as zf:
            zf.writestr('manifest.json', json.dumps(manifest))
            zf.writestr('entities.json', ent_bytes)
            zf.writestr('annotations.jsonl.gz', ann_bytes)

        with self.assertRaises(Exception):
            backup_restore.restore_backup('', zip_path=bad_zip, options={'conflict_policy': 'overwrite'})

        # Original DB row, annotation, and media file must ALL remain intact
        self.assertIsNotNone(database.get_video_entity(vu))
        restored_ann = database.get_frame_annotations(vu, 0)
        self.assertEqual([o['id'] for o in restored_ann.get('objects', [])], ['keep'])
        self.assertTrue(os.path.exists(orig_frame_path))
        with open(orig_frame_path, 'rb') as f:
            self.assertEqual(f.read(), orig_frame_bytes)

    def test_settings_real_http_concurrent_updates(self):
        srv = make_server('127.0.0.1', 0, web_app.app, threaded=True)
        port = srv.server_address[1]
        st = threading.Thread(target=srv.serve_forever, daemon=True)
        st.start()
        try:
            updates = [
                {'canvas_line_width': 4},
                {'canvas_point_radius': 7},
                {'canvas_history_limit': 80},
                {'default_preannotation_conf': 0.62},
                {'sam_mask_confidence': 0.85},
                {'gkdt_bbox_padding': 0.28},
            ]
            barrier = threading.Barrier(len(updates))
            codes = []

            def send(payload):
                req = urllib.request.Request(
                    f'http://127.0.0.1:{port}/api/settings',
                    data=json.dumps(payload).encode('utf-8'),
                    headers=self._auth_headers(),
                    method='POST',
                )
                barrier.wait()
                with urllib.request.urlopen(req, timeout=10) as resp:
                    codes.append(resp.status)

            threads = [threading.Thread(target=send, args=(u,)) for u in updates]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(codes, [200] * len(updates))
            final = settings_manager.load_settings()
            for u in updates:
                for k, v in u.items():
                    self.assertEqual(final.get(k), v, f'Real HTTP race lost key {k}')
        finally:
            srv.shutdown()


if __name__ == '__main__':
    unittest.main()
