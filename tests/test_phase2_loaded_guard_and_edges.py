"""Test-first regression suite for H-11 loaded guard, required expected_version,
conflict recovery, and the 4 remaining edge cases:

1. H-11 Loaded Guard & Conflict Recovery (Node.js):
   - Save blocked while initial frame GET has not resolved
   - Save blocked when switching back to a frame before its GET resolves
   - GET 500 JSON checks res.ok, shows toast, keeps loaded=false, blocks overwrite
   - 409 conflict persists across unrelated frame saves, exposes hasConflict /
     getConflictSnapshot / restoreConflictEdits / dismissConflict
2. Backend rejects /saveFrameAnnotations without expected_version (HTTP 400)
3. Nested string "NaN" in ellipse/cuboid/obb rejected (HTTP 400 & bulk_save skips)
4. Backup overwrite with media_mode='none' preserves local frames & emits warning
5. yolo_cls zip preserves empty class subdirectories after unzipping
6. RBAC: annotator cannot call /cancelTask (HTTP 403)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from unittest import mock

from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as web_app
import auth_tokens
import background_tasks
import backup_restore
import config
import database
import file_storage
import settings_manager
from tests.helpers import cleanup_datasets, cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestPhase2LoadedGuardAndEdges(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        self.created_datasets = []
        self.created_backups = []
        self.tmpdir = tempfile.mkdtemp(prefix='z2yy_lg_')
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        admin = database.get_user_with_hash_by_username('admin')
        annotator = database.get_user_with_hash_by_username('annotator')
        self.admin_token = auth_tokens.generate_auth_token(admin, config.STORAGE_DIR)
        self.annotator_token = auth_tokens.generate_auth_token(annotator, config.STORAGE_DIR)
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

    def _headers(self, token=None):
        return {'Authorization': f'Bearer {token or self.admin_token}', 'Content-Type': 'application/json'}

    def _run_node(self, script: str):
        js_path = os.path.join(PROJECT_ROOT, 'static', 'js', 'annotation', 'annotation_core.js')
        proc = subprocess.run(['node', '-e', script, js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        return json.loads(proc.stdout.strip())

    # ==================== 1. H-11 Loaded Guard & Conflict Recovery ====================

    def test_h11_save_blocked_while_frame_not_loaded(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let postCount = 0;
const toasts = [];
let resolveGet;
const getPromise = new Promise((r) => { resolveGet = r; });

global.window = { currentSettings: {}, showToast: (m) => toasts.push(m), addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = (url) => {
  if (url === '/saveFrameAnnotations') {
    postCount++;
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 2 }) });
  }
  return getPromise;
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 0; core.currentVersion = undefined;
  core._frameVersions = new Map(); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0;
  core.annotations = { objects: [], classifications: [] };
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  core.loadFrame(1, '/f1.jpg');
  core.annotations = { objects: [{ id: 'premature' }], classifications: [] };
  const res = await core.saveAnnotations(false);
  resolveGet({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'v9' }], classifications: [] }, version: 9 }) });
  console.log(JSON.stringify({ postCount, res, toasts }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['postCount'], 0, f'Save must be blocked before frame finishes loading: {out}')
        self.assertFalse(bool(out['res'] and out['res'].get('success')))
        self.assertTrue(bool(out['res'] and out['res'].get('blocked')))
        self.assertTrue(len(out['toasts']) >= 1)

    def test_h11_switch_back_before_fetch_blocks_save_until_loaded(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let postCount = 0;
let resolveGet1;
let get1Count = 0;

global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = (url) => {
  if (url === '/saveFrameAnnotations') {
    postCount++;
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 2 }) });
  }
  if (url.includes('frame_number=1')) {
    get1Count++;
    if (get1Count === 1) {
      return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'edit1' }], classifications: [] }, version: 1 }) });
    }
    return new Promise((r) => { resolveGet1 = r; });
  }
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [], classifications: [] }, version: 1 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 0; core.currentVersion = undefined;
  core._frameVersions = new Map(); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0;
  core.annotations = { objects: [], classifications: [] };
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  core.loadFrame(1);
  await new Promise((r) => setTimeout(r, 15));
  core.loadFrame(2);
  await new Promise((r) => setTimeout(r, 15));
  core.loadFrame(1); // reload GET now pending
  core.annotations = { objects: [{ id: 'overwrite_risk' }], classifications: [] };
  const blockedRes = await core.saveAnnotations(false);
  if (resolveGet1) resolveGet1({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'server_v5' }], classifications: [] }, version: 5 }) });
  console.log(JSON.stringify({ postCount, blocked: blockedRes && blockedRes.blocked }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['postCount'], 0)
        self.assertTrue(bool(out['blocked']))

    def test_h11_get_500_json_checks_res_ok_toasts_and_blocks_overwrite(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let postCount = 0;
const toasts = [];
global.window = { currentSettings: {}, showToast: (m) => toasts.push(m), addEventListener: () => {} };
global.document = { getElementById: () => ({ getContext: () => ({}), addEventListener: () => {} }) };
global.Image = class {};
global.fetch = (url) => {
  if (url === '/saveFrameAnnotations') {
    postCount++;
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 10 }) });
  }
  return Promise.resolve({
    ok: false, status: 500,
    json: () => Promise.resolve({ success: false, message: 'db err' })
  });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = undefined;
  core._frameVersions = new Map(); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0;
  core.annotations = { objects: [], classifications: [] };
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  core.loadFrame(1);
  await new Promise((r) => setTimeout(r, 20));
  const res = await core.saveAnnotations(false);
  console.log(JSON.stringify({ postCount, toasts, blocked: res && res.blocked }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['postCount'], 0)
        self.assertTrue(bool(out['blocked']))
        self.assertTrue(any('500' in t or 'db err' in t or 'Failed' in t for t in out['toasts']), out['toasts'])

    def test_h11_409_conflict_recovery_api_and_no_silent_wipe(self):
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
    if (body.frame_number === 1 && posts.filter(p => p.frame_number === 1).length === 1) {
      return Promise.resolve({ ok: false, status: 409, json: () => Promise.resolve({ conflict: true, current_version: 9, last_modified_by: 'alice' }) });
    }
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: (body.expected_version || 1) + 1 }) });
  }
  const fn = url.includes('frame_number=1') ? 1 : 2;
  const ver = fn === 1 ? 9 : 1;
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'srv' }], classifications: [] }, version: ver }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1], [2, 1]]); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0;
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  core.annotations = { objects: [{ id: 'mine' }], classifications: [] };
  await core.saveAnnotations(false); // 409 on frame 1
  await new Promise((r) => setTimeout(r, 20));
  const hasAfter409 = typeof core.hasConflict === 'function' ? core.hasConflict(1) : false;
  const snap = typeof core.getConflictSnapshot === 'function' ? core.getConflictSnapshot(1) : null;

  // Unrelated save on frame 2 must NOT clear frame 1's conflict
  core.currentFrame = 2;
  core.annotations = { objects: [{ id: 'f2' }], classifications: [] };
  await core.saveAnnotations(false);
  const stillHasConflict = typeof core.hasConflict === 'function' ? core.hasConflict(1) : false;

  // Normal edit+save on frame 1 must NOT silently wipe conflict either
  core.currentFrame = 1;
  core.annotations = { objects: [{ id: 'other' }], classifications: [] };
  await core.saveAnnotations(false);
  const stillAfterNormalSave = typeof core.hasConflict === 'function' ? core.hasConflict(1) : false;

  // Explicit recovery restores 'mine' and clears conflict upon success
  let restoreRes = null;
  if (typeof core.restoreConflictEdits === 'function') {
    restoreRes = await core.restoreConflictEdits(1);
  }
  const hasAfterRestore = typeof core.hasConflict === 'function' ? core.hasConflict(1) : true;
  console.log(JSON.stringify({
    hasAfter409,
    mineIds: snap ? JSON.parse(snap.annotationsJson).objects.map(o => o.id) : null,
    stillHasConflict,
    stillAfterNormalSave,
    restoreOk: restoreRes && restoreRes.success,
    hasAfterRestore,
    restoredIds: core.annotations.objects.map(o => o.id),
  }));
})();
"""
        out = self._run_node(script)
        self.assertTrue(out['hasAfter409'])
        self.assertEqual(out['mineIds'], ['mine'])
        self.assertTrue(out['stillHasConflict'])
        self.assertTrue(out['stillAfterNormalSave'])
        self.assertTrue(out['restoreOk'])
        self.assertFalse(out['hasAfterRestore'])
        self.assertEqual(out['restoredIds'], ['mine'])

    # ==================== 2. Backend requires expected_version ====================

    def test_save_frame_annotations_rejects_missing_expected_version(self):
        vu = create_frame_project(unique_desc('req_ver'), frames=1)
        self.created_videos.append(vu)
        v9_ann = json.dumps({'objects': [{'id': 'v9_obj', 'type': 'bbox', 'label': 'car', 'bbox': [1, 2, 20, 30]}], 'classifications': []})
        with database.engine.begin() as conn:
            conn.execute(
                text("UPDATE video_frames SET annotations_json = :aj, version = 9 WHERE video_uuid = :vu AND frame_number = 0"),
                {'aj': v9_ann, 'vu': vu},
            )
        # Missing expected_version -> 400
        resp_missing = self.client.post(
            '/saveFrameAnnotations',
            data=json.dumps({
                'video_uuid': vu, 'frame_number': 0,
                'annotations_json': json.dumps({'objects': [], 'classifications': []}),
            }),
            headers=self._headers(),
        )
        self.assertEqual(resp_missing.status_code, 400, resp_missing.get_data(as_text=True))
        # Stale expected_version -> 409
        resp_stale = self.client.post(
            '/saveFrameAnnotations',
            data=json.dumps({
                'video_uuid': vu, 'frame_number': 0,
                'annotations_json': json.dumps({'objects': [], 'classifications': []}),
                'expected_version': 1,
            }),
            headers=self._headers(),
        )
        self.assertEqual(resp_stale.status_code, 409)
        kept = database.get_frame_annotations(vu, 0)
        self.assertEqual([o['id'] for o in kept.get('objects', [])], ['v9_obj'])

    # ==================== 3. Nested string "NaN" in ellipse/cuboid/obb ====================

    def test_ellipse_nested_string_nan_rejected(self):
        vu = create_frame_project(unique_desc('ell_nan'), frames=1)
        self.created_videos.append(vu)
        bad_payload = json.dumps({
            'objects': [{'id': 'e1', 'type': 'ellipse', 'label': 'sign', 'ellipse': {'cx': 'NaN', 'cy': 10, 'rx': 5, 'ry': 5}}],
            'classifications': [],
        })
        resp = self.client.post(
            '/saveFrameAnnotations',
            data=json.dumps({'video_uuid': vu, 'frame_number': 0, 'annotations_json': bad_payload, 'expected_version': 1}),
            headers=self._headers(),
        )
        self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))
        written = database.bulk_save_frame_annotations(vu, [(0, bad_payload)], user='admin')
        self.assertEqual(written, 0)

    # ==================== 4. Backup overwrite without frames ====================

    def test_backup_overwrite_without_frames_preserves_local_frames_and_warns(self):
        vu = create_frame_project(unique_desc('bk_nomedia'), frames=1)
        self.created_videos.append(vu)
        f_path = file_storage.get_frame_path(vu, 0)
        with open(f_path, 'wb') as f:
            f.write(b'ORIG_FRAME_BYTES')

        bu = database.create_backup_archive('project', unique_desc('bknm'), 'admin')
        self.created_backups.append(bu)
        res = backup_restore.export_backup(bu, scope='project', video_uuids=[vu], options={'media_mode': 'none'})
        restored = backup_restore.restore_backup('', zip_path=res['file_path'], options={'conflict_policy': 'overwrite'})
        self.assertTrue(os.path.exists(f_path), 'Local frame was deleted during media_mode=none overwrite restore!')
        with open(f_path, 'rb') as f:
            self.assertEqual(f.read(), b'ORIG_FRAME_BYTES')
        self.assertTrue(
            any('preserved' in w.lower() for w in restored.get('warnings', [])),
            f"Expected warning about preserving local frames, got: {restored.get('warnings')}"
        )

    # ==================== 5. yolo_cls empty dirs survive zip & unzip ====================

    def test_yolo_cls_zip_preserves_empty_class_dirs_after_unzip(self):
        vu = create_frame_project(unique_desc('ycls_zip'), frames=2, annotation_type='classification')
        self.created_videos.append(vu)
        database.save_frame_annotations(vu, 0, json.dumps({'objects': [], 'classifications': ['cat']}), user='admin')
        database.save_frame_annotations(vu, 1, json.dumps({'objects': [], 'classifications': ['dog']}), user='admin')

        desc = unique_desc('ds_ycls_zip')
        self.created_datasets.append(desc)
        ds_uuid = database.create_dataset_entry(desc, [vu], int(time.time() * 1000))
        with mock.patch.object(settings_manager, 'load_settings', return_value={**settings_manager.load_settings(), 'dataset_split_strategy': 'random'}):
            background_tasks.create_dataset_task(ds_uuid, [vu], eval_percent=50, test_percent=0, export_format='yolo_cls')
        ds = database.get_dataset_entity(ds_uuid)
        self.assertEqual(ds['status'], 'READY', ds)

        unzip_dir = os.path.join(self.tmpdir, 'unzipped')
        with zipfile.ZipFile(ds['zip_path'], 'r') as zf:
            zf.extractall(unzip_dir)
        for split in ('train', 'val'):
            self.assertTrue(os.path.isdir(os.path.join(unzip_dir, split, 'cat')), f'{split}/cat missing after unzip')
            self.assertTrue(os.path.isdir(os.path.join(unzip_dir, split, 'dog')), f'{split}/dog missing after unzip')

    # ==================== 6. RBAC: annotator cannot cancel task ====================

    def test_annotator_cannot_cancel_task(self):
        vu = create_frame_project(unique_desc('rbac_cancel'), frames=1)
        self.created_videos.append(vu)
        resp = self.client.post(
            '/cancelTask',
            data=json.dumps({'video_uuid': vu}),
            headers=self._headers(self.annotator_token),
        )
        self.assertEqual(resp.status_code, 403, resp.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main()
