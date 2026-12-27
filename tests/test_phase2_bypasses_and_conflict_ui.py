"""Test-first regression suite for:
1. 3 backend overwrite bypasses:
   - /saveFrameAnnotations force_overwrite requires admin (403 for annotator)
   - /storeVideoFrameBboxesText requires expected_version (400), enforces conflict (409),
     and restricts force_overwrite to admin (403 for annotator)
   - Agent tools (z2yy_save_frame_annotations, z2yy_clear_frame_annotations,
     z2yy_set_frame_classifications) enforce expected_version, admin-only force,
     and never return fake success on nonexistent frames
2. H-11 cross-frame contamination & 409 reload window (Node.js):
   - Switching back to a frame while its save is in flight restores its own canvas & history
     (undo cannot apply Frame 2's history onto Frame 1)
   - 409 reload window clears loaded=false and blocks saves until external state finishes loading
3. Real Conflict Recovery UI:
   - templates/labelVideo.html wires #conflict-recovery-banner with restoreConflictEdits & dismissConflict
   - Node.js mock DOM verifies banner shows on 409, persists across normal edits, and hides on restore/dismiss
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from sqlalchemy import text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import agent_hub
import app as web_app
import auth_tokens
import config
import database
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestPhase2BypassesAndConflictUI(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        self.tmpdir = tempfile.mkdtemp(prefix='z2yy_byp_')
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

    def _seed_v9(self, vu, frame_number=0):
        v9_ann = json.dumps({
            'objects': [{'id': 'v9_obj', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]}],
            'classifications': [],
        })
        with database.engine.begin() as conn:
            conn.execute(
                text("UPDATE video_frames SET annotations_json = :aj, bboxes_text = '10,10,50,50,car,v9_obj', version = 9 WHERE video_uuid = :vu AND frame_number = :fn"),
                {'aj': v9_ann, 'vu': vu, 'fn': frame_number},
            )

    def _run_node(self, script: str):
        js_path = os.path.join(PROJECT_ROOT, 'static', 'js', 'annotation', 'annotation_core.js')
        proc = subprocess.run(['node', '-e', script, js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        return json.loads(proc.stdout.strip())

    # ==================== 1. Backend Bypasses ====================

    def test_annotator_cannot_use_force_overwrite(self):
        vu = create_frame_project(unique_desc('byp_force'), frames=1)
        self.created_videos.append(vu)
        self._seed_v9(vu, 0)

        r_ann = self.client.post(
            '/saveFrameAnnotations',
            data=json.dumps({
                'video_uuid': vu, 'frame_number': 0,
                'annotations_json': json.dumps({'objects': [], 'classifications': []}),
                'force_overwrite': True,
            }),
            headers=self._headers(self.annotator_token),
        )
        self.assertEqual(r_ann.status_code, 403, r_ann.get_data(as_text=True))
        kept = database.get_frame_annotations(vu, 0)
        self.assertEqual([o['id'] for o in kept.get('objects', [])], ['v9_obj'])

        r_adm = self.client.post(
            '/saveFrameAnnotations',
            data=json.dumps({
                'video_uuid': vu, 'frame_number': 0,
                'annotations_json': json.dumps({'objects': [], 'classifications': []}),
                'force_overwrite': True,
            }),
            headers=self._headers(self.admin_token),
        )
        self.assertEqual(r_adm.status_code, 200, r_adm.get_data(as_text=True))

    def test_store_video_frame_bboxes_text_requires_expected_version_and_blocks_non_admin_force(self):
        vu = create_frame_project(unique_desc('byp_bbox'), frames=1)
        self.created_videos.append(vu)
        self._seed_v9(vu, 0)

        # Missing expected_version -> 400
        r_miss = self.client.post(
            '/storeVideoFrameBboxesText',
            data=json.dumps({'video_uuid': vu, 'frame_number': 0, 'bboxes_text': ''}),
            headers=self._headers(self.annotator_token),
        )
        self.assertEqual(r_miss.status_code, 400, r_miss.get_data(as_text=True))

        # Annotator force_overwrite -> 403
        r_force = self.client.post(
            '/storeVideoFrameBboxesText',
            data=json.dumps({'video_uuid': vu, 'frame_number': 0, 'bboxes_text': '', 'force_overwrite': True}),
            headers=self._headers(self.annotator_token),
        )
        self.assertEqual(r_force.status_code, 403, r_force.get_data(as_text=True))

        # Stale expected_version -> 409
        r_stale = self.client.post(
            '/storeVideoFrameBboxesText',
            data=json.dumps({'video_uuid': vu, 'frame_number': 0, 'bboxes_text': '', 'expected_version': 1}),
            headers=self._headers(self.annotator_token),
        )
        self.assertEqual(r_stale.status_code, 409, r_stale.get_data(as_text=True))
        self.assertEqual([o['id'] for o in database.get_frame_annotations(vu, 0).get('objects', [])], ['v9_obj'])

        # Matching expected_version -> 200 and version bumps to 10
        r_ok = self.client.post(
            '/storeVideoFrameBboxesText',
            data=json.dumps({'video_uuid': vu, 'frame_number': 0, 'bboxes_text': '1,2,20,30,car,new1', 'expected_version': 9}),
            headers=self._headers(self.annotator_token),
        )
        self.assertEqual(r_ok.status_code, 200, r_ok.get_data(as_text=True))
        self.assertEqual(r_ok.get_json().get('version'), 10)

    def test_agent_save_frame_annotations_enforces_version_rbac_and_no_fake_success(self):
        vu = create_frame_project(unique_desc('byp_agent'), frames=1)
        self.created_videos.append(vu)
        self._seed_v9(vu, 0)

        # Missing expected_version -> raises ValueError
        with self.assertRaises(ValueError):
            agent_hub.handle_save_frame_annotations({
                'video_uuid': vu, 'frame_number': 0,
                'annotations': {'objects': [], 'classifications': []},
                'auth_token': self.admin_token,
            })

        # Annotator force=True -> raises PermissionError
        with self.assertRaises(PermissionError):
            agent_hub.handle_save_frame_annotations({
                'video_uuid': vu, 'frame_number': 0,
                'annotations': {'objects': [], 'classifications': []},
                'force': True,
                'auth_token': self.annotator_token,
            })

        # Nonexistent frame -> MUST NOT report success: True
        with self.assertRaises(ValueError):
            agent_hub.handle_save_frame_annotations({
                'video_uuid': vu, 'frame_number': 99999,
                'annotations': {'objects': [], 'classifications': []},
                'expected_version': 1,
                'auth_token': self.admin_token,
            })

        with self.assertRaises(ValueError):
            agent_hub.handle_clear_frame_annotations({
                'video_uuid': vu, 'frame_number': 99999,
                'auth_token': self.admin_token,
            })

        with self.assertRaises(ValueError):
            agent_hub.handle_set_frame_classifications({
                'video_uuid': vu, 'frame_number': 99999,
                'classifications': ['cat'],
                'auth_token': self.admin_token,
            })

        # Original v9 untouched
        self.assertEqual([o['id'] for o in database.get_frame_annotations(vu, 0).get('objects', [])], ['v9_obj'])

    # ==================== 2. H-11 Cross-Frame & 409 Reload Window ====================

    def test_h11_switch_back_during_saving_restores_target_frame_canvas_and_history(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let resolveSave1;
const save1Promise = new Promise((r) => { resolveSave1 = r; });

global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => null };
global.Image = class {};
global.fetch = (url, opts) => {
  if (url === '/saveFrameAnnotations') return save1Promise;
  if (url.includes('frame_number=2')) {
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'f2_obj' }], classifications: [] }, version: 1 }) });
  }
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'edit1' }], classifications: [] }, version: 2 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0;
  core._canvasFrame = 1;
  core.annotations = { objects: [{ id: 'edit1' }], classifications: [] };
  core.history = [{ objects: [], classifications: [] }, { objects: [{ id: 'edit1' }], classifications: [] }];
  core.historyIndex = 1;
  core.updateSidebarList = () => {}; core.render = () => {};

  const pSave = core.saveAnnotations(false);
  core.loadFrame(2);
  await new Promise((r) => setTimeout(r, 20));
  // Frame 2 is now on canvas & in history
  const f2Ids = core.annotations.objects.map(o => o.id);
  // Switch back to Frame 1 while save1 is STILL in flight
  core.loadFrame(1);
  const f1ImmediateIds = core.annotations.objects.map(o => o.id);
  // Attempt undo immediately — must NOT pull f2_obj onto Frame 1
  if (typeof core.undo === 'function') core.undo();
  const afterUndoIds = core.annotations.objects.map(o => o.id);

  resolveSave1({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 2 }) });
  await pSave;
  console.log(JSON.stringify({ f2Ids, f1ImmediateIds, afterUndoIds }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['f2Ids'], ['f2_obj'])
        self.assertEqual(out['f1ImmediateIds'], ['edit1'])
        self.assertEqual(out['afterUndoIds'], ['edit1'])

    def test_h11_409_reload_window_blocks_save_until_ext_loaded(self):
        script = r"""
const fs = require('fs');
const vm = require('vm');
let postCount = 0;
let resolveReload;
const reloadPromise = new Promise((r) => { resolveReload = r; });

global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = { getElementById: () => null };
global.Image = class {};
global.fetch = (url, opts) => {
  if (url === '/saveFrameAnnotations') {
    postCount++;
    return Promise.resolve({ ok: false, status: 409, json: () => Promise.resolve({ conflict: true, current_version: 2, last_modified_by: 'ext' }) });
  }
  return reloadPromise;
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0;
  core._canvasFrame = 1;
  core.annotations = { objects: [{ id: 'mine' }], classifications: [] };
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  await core.saveAnnotations(false); // hits 409, starts reload GET (held open)
  // Attempt to save while 409 reload GET is still pending -> MUST be blocked
  core.annotations = { objects: [{ id: 'clobber_ext' }], classifications: [] };
  const duringReload = await core.saveAnnotations(false);

  resolveReload({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'ext_obj' }], classifications: [] }, version: 2 }) });
  await new Promise((r) => setTimeout(r, 25));

  console.log(JSON.stringify({
    postCount,
    blocked: duringReload && duringReload.blocked,
    loadedIds: core.annotations.objects.map(o => o.id),
    hasConflict: typeof core.hasConflict === 'function' ? core.hasConflict(1) : false,
  }));
})();
"""
        out = self._run_node(script)
        self.assertEqual(out['postCount'], 1)
        self.assertTrue(bool(out['blocked']))
        self.assertEqual(out['loadedIds'], ['ext_obj'])
        self.assertTrue(out['hasConflict'])

    # ==================== 3. Real Conflict Recovery UI ====================

    def test_label_video_template_wires_conflict_recovery_ui(self):
        tpl_path = os.path.join(PROJECT_ROOT, 'templates', 'labelVideo.html')
        with open(tpl_path, 'r', encoding='utf-8') as f:
            html = f.read()
        self.assertIn('id="conflict-recovery-banner"', html)
        self.assertIn('restoreConflictEdits', html)
        self.assertIn('dismissConflict', html)

    def test_h11_conflict_banner_dom_toggles_on_409_and_resolve(self):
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
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, annotations: { objects: [{ id: 'srv' }], classifications: [] }, version: 5 }) });
};
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n');

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'v1'; core.currentFrame = 1; core.currentVersion = 1;
  core._frameVersions = new Map([[1, 1]]); core._frameStates = new Map(); core._saveQueue = new Set();
  core._savePumpPromise = null; core._pendingSaves = new Map(); core._failedSaves = new Map();
  core._conflictSaves = new Map(); core._isSaving = false; core._fetchSeq = 0;
  core._canvasFrame = 1;
  core.annotations = { objects: [{ id: 'mine' }], classifications: [] };
  core.history = []; core.historyIndex = -1;
  core.saveStateToHistory = () => {}; core.updateSidebarList = () => {}; core.render = () => {};

  await core.saveAnnotations(false); // 409
  await new Promise((r) => setTimeout(r, 20));
  const shownOn409 = banner.style.display !== 'none';
  const msgText = textEl.textContent;

  // Normal edit must NOT hide banner
  core.annotations = { objects: [{ id: 'other' }], classifications: [] };
  await core.saveAnnotations(false);
  const stillShown = banner.style.display !== 'none';

  // Restore clears conflict and hides banner
  await core.restoreConflictEdits(1);
  const hiddenAfterRestore = banner.style.display === 'none';

  console.log(JSON.stringify({ shownOn409, msgText, stillShown, hiddenAfterRestore }));
})();
"""
        out = self._run_node(script)
        self.assertTrue(out['shownOn409'])
        self.assertIn('alice', out['msgText'])
        self.assertIn('5', out['msgText'])
        self.assertTrue(out['stillShown'])
        self.assertTrue(out['hiddenAfterRestore'])


if __name__ == '__main__':
    unittest.main()
