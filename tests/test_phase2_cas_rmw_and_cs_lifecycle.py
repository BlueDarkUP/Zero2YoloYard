"""Test-first regression suite for:
1. Real HTTP /api/agent/execute registry check for z2yy_save_frame_annotations
   (proves @register_tool binds handle_save_frame_annotations, not _save_frame_checked)
2. z2yy_clear_video_annotations & z2yy_rename_class RBAC + version bump
3. Atomic CAS on /storeVideoFrameBboxesText under 8 concurrent threads (1x200, 7x409)
4. HTTP RMW routes reject stale expected_version with 409 and bump on match
5. Conflict snapshot (cs) lifecycle:
   - Newer saved edit on same frame supersedes conflict & hides banner
   - restoreConflictEdits() is blocked when a newer edit is saving/queued/failed
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import app as web_app
import auth_tokens
import config
import database
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestPhase2CasRmwAndCsLifecycle(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        self.tmpdir = tempfile.mkdtemp(prefix='z2yy_cas_')
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        admin = database.get_user_with_hash_by_username('admin')
        annotator = database.get_user_with_hash_by_username('annotator')
        self.admin_token = auth_tokens.generate_auth_token(admin, config.STORAGE_DIR)
        self.annotator_token = auth_tokens.generate_auth_token(annotator, config.STORAGE_DIR)
        self.client = web_app.app.test_client()

    def tearDown(self):
        for vu in self.created_videos:
            cleanup_video(vu)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _headers(self, token=None):
        return {'Authorization': f'Bearer {token or self.admin_token}', 'Content-Type': 'application/json'}

    def _run_node(self, script: str):
        js_path = os.path.join(PROJECT_ROOT, 'static', 'js', 'annotation', 'annotation_core.js')
        proc = subprocess.run(['node', '-e', script, js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        return json.loads(proc.stdout.strip())

    def _frame_version(self, vu, fn=0):
        with database.engine.connect() as conn:
            return conn.execute(
                text("SELECT version FROM video_frames WHERE video_uuid = :vu AND frame_number = :fn"),
                {'vu': vu, 'fn': fn},
            ).scalar()

    # ==================== 1. Real HTTP /api/agent/execute registry ====================

    def test_agent_execute_http_save_frame_annotations_via_registry(self):
        vu = create_frame_project(unique_desc('ag_reg'), frames=1)
        self.created_videos.append(vu)

        payload = {
            'tool': 'z2yy_save_frame_annotations',
            'arguments': {
                'video_uuid': vu,
                'frame_number': 0,
                'annotations': {
                    'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 40, 40]}],
                    'classifications': [],
                },
                'expected_version': 1,
                'auth_token': self.admin_token,
            },
        }
        r_ok = self.client.post('/api/agent/execute', data=json.dumps(payload), headers=self._headers(self.admin_token))
        self.assertEqual(r_ok.status_code, 200, r_ok.get_data(as_text=True))
        body = r_ok.get_json()
        self.assertTrue(body.get('success'), body)
        self.assertEqual(self._frame_version(vu, 0), 2)

        # Missing expected_version rejected
        bad_payload = json.loads(json.dumps(payload))
        bad_payload['arguments'].pop('expected_version')
        r_miss = self.client.post('/api/agent/execute', data=json.dumps(bad_payload), headers=self._headers(self.admin_token))
        self.assertNotEqual(r_miss.status_code, 200, r_miss.get_data(as_text=True))

        # Annotator force=True rejected
        force_payload = json.loads(json.dumps(bad_payload))
        force_payload['arguments']['force'] = True
        force_payload['arguments']['auth_token'] = self.annotator_token
        r_force = self.client.post('/api/agent/execute', data=json.dumps(force_payload), headers=self._headers(self.annotator_token))
        self.assertNotEqual(r_force.status_code, 200, r_force.get_data(as_text=True))

    # ==================== 2. clear_video_annotations & rename_class RBAC + bump ====================

    def test_clear_video_annotations_requires_admin_and_bumps_version(self):
        vu = create_frame_project(unique_desc('ag_clr'), frames=2)
        self.created_videos.append(vu)
        ann = json.dumps({'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 40, 40]}], 'classifications': ['day']})
        database.save_frame_annotations(vu, 0, ann, expected_version=1, user='admin')
        before_ver = self._frame_version(vu, 0)

        r_ann = self.client.post(
            '/api/agent/execute',
            data=json.dumps({'tool': 'z2yy_clear_video_annotations', 'arguments': {'video_uuid': vu, 'auth_token': self.annotator_token}}),
            headers=self._headers(self.annotator_token),
        )
        self.assertNotEqual(r_ann.status_code, 200, r_ann.get_data(as_text=True))
        self.assertEqual(len((database.get_frame_annotations(vu, 0) or {}).get('objects', [])), 1)

        r_adm = self.client.post(
            '/api/agent/execute',
            data=json.dumps({'tool': 'z2yy_clear_video_annotations', 'arguments': {'video_uuid': vu, 'auth_token': self.admin_token}}),
            headers=self._headers(self.admin_token),
        )
        self.assertEqual(r_adm.status_code, 200, r_adm.get_data(as_text=True))
        self.assertGreater(self._frame_version(vu, 0), before_ver)
        self.assertEqual(database.get_frame_annotations(vu, 0), None)

    def test_rename_class_requires_admin_and_bumps_version(self):
        vu = create_frame_project(unique_desc('ag_ren'), frames=1)
        self.created_videos.append(vu)
        ann = json.dumps({'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 40, 40]}], 'classifications': []})
        database.save_frame_annotations(vu, 0, ann, expected_version=1, user='admin')
        before_ver = self._frame_version(vu, 0)

        r_ann = self.client.post(
            '/api/agent/execute',
            data=json.dumps({
                'tool': 'z2yy_rename_class',
                'arguments': {'old_class_name': 'car', 'new_class_name': 'truck', 'video_uuid': vu, 'auth_token': self.annotator_token},
            }),
            headers=self._headers(self.annotator_token),
        )
        self.assertNotEqual(r_ann.status_code, 200, r_ann.get_data(as_text=True))

        r_adm = self.client.post(
            '/api/agent/execute',
            data=json.dumps({
                'tool': 'z2yy_rename_class',
                'arguments': {'old_class_name': 'car', 'new_class_name': 'truck', 'video_uuid': vu, 'auth_token': self.admin_token},
            }),
            headers=self._headers(self.admin_token),
        )
        self.assertEqual(r_adm.status_code, 200, r_adm.get_data(as_text=True))
        self.assertGreater(self._frame_version(vu, 0), before_ver)
        self.assertEqual(database.get_frame_annotations(vu, 0)['objects'][0]['label'], 'truck')

    # ==================== 3. Atomic CAS on /storeVideoFrameBboxesText ====================

    def test_store_video_frame_bboxes_text_atomic_cas_concurrency(self):
        vu = create_frame_project(unique_desc('cas_bbox'), frames=1)
        self.created_videos.append(vu)
        n = 8
        barrier = threading.Barrier(n)
        codes = []

        def worker(i):
            c = web_app.app.test_client()
            barrier.wait()
            r = c.post(
                '/storeVideoFrameBboxesText',
                data=json.dumps({
                    'video_uuid': vu,
                    'frame_number': 0,
                    'bboxes_text': f'{i+1},{i+1},{i+20},{i+20},car,b_{i}',
                    'expected_version': 1,
                }),
                headers=self._headers(self.admin_token),
            )
            codes.append(r.status_code)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(codes.count(200), 1, f'Expected exactly 1x200 under CAS, got: {codes}')
        self.assertEqual(codes.count(409), n - 1, f'Expected {n - 1}x409 under CAS, got: {codes}')
        self.assertEqual(self._frame_version(vu, 0), 2)

    # ==================== 4. HTTP RMW routes version check ====================

    def test_rmw_routes_reject_stale_expected_version_with_409(self):
        vu = create_frame_project(unique_desc('rmw_ver'), frames=1)
        self.created_videos.append(vu)
        v5_ann = json.dumps({
            'objects': [
                {'id': 'p1', 'type': 'polygon', 'label': 'road', 'points': [[5, 5], [40, 5], [45, 30], [20, 40], [5, 30]], 'z_order': 0},
                {'id': 'b1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50], 'z_order': 1},
            ],
            'classifications': [],
        })
        with database.engine.begin() as conn:
            conn.execute(
                text("UPDATE video_frames SET annotations_json = :aj, version = 5 WHERE video_uuid = :vu AND frame_number = 0"),
                {'aj': v5_ann, 'vu': vu},
            )

        routes = [
            ('/api/annotations/zOrder', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'b1', 'action': 'back', 'expected_version': 1}),
            ('/api/simplifyPolygon', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'p1', 'epsilon_ratio': 0.05, 'expected_version': 1}),
            ('/api/convertAnnotationShape', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'b1', 'target_shape': 'polygon', 'expected_version': 1}),
        ]
        for path, body in routes:
            r = self.client.post(path, data=json.dumps(body), headers=self._headers())
            self.assertEqual(r.status_code, 409, f'{path} expected 409 on stale version, got {r.status_code}: {r.get_data(as_text=True)}')
        self.assertEqual(self._frame_version(vu, 0), 5)

        # Matching expected_version succeeds and bumps version
        r_ok = self.client.post(
            '/api/annotations/zOrder',
            data=json.dumps({'video_uuid': vu, 'frame_number': 0, 'object_id': 'b1', 'action': 'back', 'expected_version': 5}),
            headers=self._headers(),
        )
        self.assertEqual(r_ok.status_code, 200, r_ok.get_data(as_text=True))
        self.assertEqual(self._frame_version(vu, 0), 6)

    # ==================== 5. Conflict snapshot (cs) lifecycle ====================

    def test_h11_newer_saved_edit_on_same_frame_supersedes_conflict_banner(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
const banner = { style: { display: 'none' } };
const textEl = { textContent: '' };
const posts = [];

global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = {
  getElementById: (id) => {
    if (id === 'conflict-recovery-banner') return banner;
    if (id === 'conflict-recovery-text') return textEl;
    return null;
  }
};
global.Image = class {};
global.fetch = (url, opts) => {
  if (url === '/saveFrameAnnotations') {
    const body = JSON.parse(opts.body);
    posts.push(body);
    if (posts.length === 1) {
      return Promise.resolve({ ok: false, status: 409, json: () => Promise.resolve({ conflict: true, current_version: 5, last_modified_by: 'alice' }) });
    }
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: (body.expected_version || 5) + 1 }) });
  }
  const fn = url.includes('frame_number=2') ? 2 : 1;
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [], classifications: [] }, version: fn === 1 ? 5 : 1 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1], [2, 1]]); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0; core._canvasFrame = 1;
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  core.annotations = { objects: [{ id: 'mine' }], classifications: [] };
  await core.saveAnnotations(false); // 409 on frame 1
  await new Promise((r) => setTimeout(r, 20));
  const after409 = core.hasConflict(1);
  const bannerShown = banner.style.display !== 'none';

  // Unrelated save on frame 2 preserves frame 1 conflict
  core.currentFrame = 2; core._canvasFrame = 2;
  core.annotations = { objects: [{ id: 'f2' }], classifications: [] };
  await core.saveAnnotations(false);
  const preservedAfterF2 = core.hasConflict(1);

  // New saved edit on frame 1 supersedes frame 1's older conflict & hides banner
  core.currentFrame = 1; core._canvasFrame = 1;
  core.annotations = { objects: [{ id: 'newer' }], classifications: [] };
  await core.saveAnnotations(false);
  const clearedAfterNewerSave = !core.hasConflict(1);
  const bannerHidden = banner.style.display === 'none';

  console.log(JSON.stringify({ after409, bannerShown, preservedAfterF2, clearedAfterNewerSave, bannerHidden }));
})();
"""
        out = self._run_node(script)
        self.assertTrue(out['after409'])
        self.assertTrue(out['bannerShown'])
        self.assertTrue(out['preservedAfterF2'])
        self.assertTrue(out['clearedAfterNewerSave'])
        self.assertTrue(out['bannerHidden'])

    def test_h11_restore_conflict_blocked_when_newer_edit_saving_or_failed(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let postCount = 0;
global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => null };
global.Image = class {};
global.fetch = (url) => {
  if (url === '/saveFrameAnnotations') {
    postCount++;
    if (postCount === 1) {
      return Promise.resolve({ ok: false, status: 409, json: () => Promise.resolve({ conflict: true, current_version: 5, last_modified_by: 'alice' }) });
    }
    return Promise.resolve({ ok: false, status: 500, json: () => Promise.resolve({ success: false, message: 'server err' }) });
  }
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [], classifications: [] }, version: 5 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0; core._canvasFrame = 1;
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  core.annotations = { objects: [{ id: 'old_mine' }], classifications: [] };
  await core.saveAnnotations(false); // 409
  await new Promise((r) => setTimeout(r, 20));
  // User makes newer edit that fails with HTTP 500
  core.annotations = { objects: [{ id: 'newer_failed' }], classifications: [] };
  await core.saveAnnotations(false); // 500 -> status=failed
  const restoreRes = await core.restoreConflictEdits(1);
  console.log(JSON.stringify({
    blocked: restoreRes && restoreRes.blocked,
    reason: restoreRes && restoreRes.reason,
    localIds: core.annotations.objects.map(o => o.id),
  }));
})();
"""
        out = self._run_node(script)
        self.assertTrue(bool(out['blocked']))
        self.assertEqual(out['reason'], 'newer_edit_pending')
        self.assertEqual(out['localIds'], ['newer_failed'])


if __name__ == '__main__':
    unittest.main()
