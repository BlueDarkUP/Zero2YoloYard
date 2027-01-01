"""Test-first regression suite for Phase 3:
1. Priority 1: RMW version enforcement (all 9 HTTP routes + all agent write tools),
   atomic multi-frame CAS, no fake success on nonexistent frames/tools, admin RBAC on 5 class write routes.
2. Priority 2: dismissConflict cancels in-flight/queued/failed restore; restoreConflictEdits retries after 500.
3. Priority 3: 200 non-JSON on GET/POST fails safely and preserves conflictSnapshot + banner.
4. Priority 4: clear_video_annotations clears suggested_bboxes_text; rename_class syncs bboxes_text;
   strict expected_version (rejects float/bool/str/full-width/Inf -> 400); array body -> 400.
5. Priority 5: crafted backup overwrite preserves frames/warns, settings concurrency, NaN export sanitization,
   cifar missing-media fails instead of all-zero READY, nested string "NaN" -> 400, agent cancel RBAC + stale lock cleanup.
"""
import concurrent.futures
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import uuid
import zipfile

import auth_tokens
import app as app_module
import agent_hub
import background_tasks
import config
import database
import file_storage
import settings_manager
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestPhase3RmwAndResiduals(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        self.created_datasets = []
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        admin = database.get_user_with_hash_by_username('admin')
        annotator = database.get_user_with_hash_by_username('annotator')
        self.admin_token = auth_tokens.generate_auth_token(admin, config.STORAGE_DIR)
        self.annotator_token = auth_tokens.generate_auth_token(annotator, config.STORAGE_DIR)
        self.app = app_module.app
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()

    def tearDown(self):
        for vu in self.created_videos:
            cleanup_video(vu)
        for ds_uuid in self.created_datasets:
            ds = database.get_dataset_entity(ds_uuid)
            if ds and ds.get('zip_path') and os.path.exists(ds['zip_path']):
                try:
                    os.remove(ds['zip_path'])
                except OSError:
                    pass
            try:
                database.delete_dataset(ds_uuid)
            except Exception:
                pass

    def _headers(self, role='admin'):
        tok = self.admin_token if role == 'admin' else self.annotator_token
        return {'Authorization': f'Bearer {tok}', 'Content-Type': 'application/json'}

    def _post(self, path, payload, role='admin'):
        return self.client.post(path, data=json.dumps(payload), headers=self._headers(role))

    def _mk_video(self, frames=3, annotation_type='detection'):
        vu = create_frame_project(unique_desc('p3'), frames=frames, annotation_type=annotation_type, with_media=True)
        self.created_videos.append(vu)
        return vu

    def _exec_agent(self, role, tool, arguments):
        return self._post('/api/agent/execute', {'tool': tool, 'arguments': arguments}, role=role)

    # ==================== PRIORITY 1: RMW & FAKE SUCCESS ====================

    def test_http_all_rmw_routes_require_and_enforce_expected_version(self):
        vu = self._mk_video(frames=4, annotation_type='detection')
        ann0 = json.dumps({
            'objects': [
                {'id': 'obj1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]},
                {'id': 'poly1', 'type': 'polygon', 'label': 'car',
                 'points': [[10, 10], [50, 10], [50, 20], [50, 50], [10, 50]]},
            ],
            'classifications': [],
        })
        ann3 = json.dumps({
            'objects': [
                {'id': 'obj1', 'type': 'bbox', 'label': 'car', 'bbox': [40, 40, 80, 80]},
            ],
            'classifications': [],
        })
        database.save_frame_annotations(vu, 0, ann0, expected_version=1, user='admin')  # -> v2
        database.save_frame_annotations(vu, 3, ann3, expected_version=1, user='admin')  # -> v2
        # Bump frame 1 to v2 so expected_version=1 is stale on frame 1
        database.save_frame_annotations(
            vu, 1, json.dumps({'objects': [], 'classifications': []}),
            expected_version=1, user='admin'
        )  # -> v2

        # Pose video for interpolatePoseKeypoints
        pvu = self._mk_video(frames=3, annotation_type='pose')
        kps_s = [{'name': 'nose', 'x': 10, 'y': 10, 'v': 2}]
        kps_e = [{'name': 'nose', 'x': 30, 'y': 30, 'v': 2}]
        database.save_frame_annotations(pvu, 0, json.dumps({
            'objects': [{'id': 'p1', 'type': 'keypoint', 'label': 'person', 'bbox': [5, 5, 20, 20], 'keypoints': kps_s}]
        }), expected_version=1, user='admin')
        database.save_frame_annotations(pvu, 2, json.dumps({
            'objects': [{'id': 'p1', 'type': 'keypoint', 'label': 'person', 'bbox': [25, 25, 40, 40], 'keypoints': kps_e}]
        }), expected_version=1, user='admin')
        database.save_frame_annotations(pvu, 1, json.dumps({'objects': []}), expected_version=1, user='admin')  # -> v2

        # 1. Missing expected_version on ALL 9 RMW routes -> 400
        missing_cases = [
            ('/api/annotations/zOrder', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'obj1', 'action': 'front'}),
            ('/api/simplifyPolygon', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'poly1', 'tolerance': 2.0}),
            ('/api/convertAnnotationShape', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'obj1', 'target_shape': 'polygon'}),
            ('/api/interpolateBboxes', {
                'video_uuid': vu, 'object_id': 'obj1',
                'start_frame': {'frame_number': 0, 'bbox': {'x1': 10, 'y1': 10, 'x2': 50, 'y2': 50, 'label': 'car'}},
                'end_frame': {'frame_number': 3, 'bbox': {'x1': 40, 'y1': 40, 'x2': 80, 'y2': 80, 'label': 'car'}},
            }),
            ('/api/interpolatePoseKeypoints', {'video_uuid': pvu, 'start_frame_number': 0, 'end_frame_number': 2, 'object_id': 'p1'}),
            ('/api/interpolateTrackGaps', {'video_uuid': vu, 'object_id': 'obj1'}),
            ('/api/batchTagClusterImages', {'target_images': [{'video_uuid': vu, 'frame_number': 1}], 'tag_name': 'sedan'}),
            ('/api/flagAmbiguousCluster', {'target_images': [{'video_uuid': vu, 'frame_number': 1}], 'is_ambiguous': True}),
        ]
        for path, payload in missing_cases:
            res = self._post(path, payload, role='admin')
            self.assertEqual(res.status_code, 400, f"{path} without expected_version returned {res.status_code}: {res.get_data(as_text=True)}")

        # 2. Stale expected_version=1 on the 5 multi-frame RMW routes -> 409
        stale_cases = [
            ('/api/interpolateBboxes', {
                'video_uuid': vu, 'object_id': 'obj1', 'expected_version': 1,
                'start_frame': {'frame_number': 0, 'bbox': {'x1': 10, 'y1': 10, 'x2': 50, 'y2': 50, 'label': 'car'}},
                'end_frame': {'frame_number': 3, 'bbox': {'x1': 40, 'y1': 40, 'x2': 80, 'y2': 80, 'label': 'car'}},
            }),
            ('/api/interpolatePoseKeypoints', {'video_uuid': pvu, 'start_frame_number': 0, 'end_frame_number': 2, 'object_id': 'p1', 'expected_version': 1}),
            ('/api/interpolateTrackGaps', {'video_uuid': vu, 'object_id': 'obj1', 'expected_version': 1}),
            ('/api/batchTagClusterImages', {'target_images': [{'video_uuid': vu, 'frame_number': 1}], 'tag_name': 'sedan', 'expected_version': 1}),
            ('/api/flagAmbiguousCluster', {'target_images': [{'video_uuid': vu, 'frame_number': 1}], 'is_ambiguous': True, 'expected_version': 1}),
        ]
        for path, payload in stale_cases:
            res = self._post(path, payload, role='admin')
            self.assertEqual(res.status_code, 409, f"{path} with stale expected_version=1 returned {res.status_code}: {res.get_data(as_text=True)}")

    def test_batch_tag_atomic_and_rejects_nonexistent_frame(self):
        vu = self._mk_video(frames=3, annotation_type='classification')
        # Frame 0 is v1, Frame 1 is v2
        database.save_frame_annotations(
            vu, 1, json.dumps({'objects': [], 'classifications': ['old']}),
            expected_version=1, user='admin'
        )
        # Atomic rollback: frame 0 matches v1, frame 1 mismatches v1 -> entire batch must 409 and frame 0 must stay untagged
        res = self._post('/api/batchTagClusterImages', {
            'target_images': [
                {'video_uuid': vu, 'frame_number': 0, 'expected_version': 1},
                {'video_uuid': vu, 'frame_number': 1, 'expected_version': 1},
            ],
            'tag_name': 'cat',
        }, role='admin')
        self.assertEqual(res.status_code, 409)
        f0 = database.get_frame_annotations(vu, 0) or {}
        self.assertNotIn('cat', f0.get('classifications', []))

        # Nonexistent frame must NOT return success or inflate updated_count
        res2 = self._post('/api/batchTagClusterImages', {
            'target_images': [
                {'video_uuid': vu, 'frame_number': 9999, 'expected_version': 1},
            ],
            'tag_name': 'cat',
        }, role='admin')
        self.assertEqual(res2.status_code, 404)

    def test_agent_write_tools_require_version_no_double_bump_and_no_outer_true_inner_false(self):
        vu = self._mk_video(frames=4, annotation_type='detection')
        ann0 = {'objects': [
            {'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]},
            {'id': 'p1', 'type': 'polygon', 'label': 'car', 'points': [[10, 10], [50, 10], [50, 20], [50, 50], [10, 50]]},
        ], 'classifications': []}
        database.save_frame_annotations(vu, 0, json.dumps(ann0), expected_version=1, user='admin')  # -> v2
        database.save_frame_annotations(vu, 3, json.dumps({
            'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [40, 40, 80, 80]}],
            'classifications': [],
        }), expected_version=1, user='admin')  # -> v2

        pvu = self._mk_video(frames=3, annotation_type='pose')

        # Missing expected_version on agent annotation write tools -> HTTP 400 & success=False
        tools_missing = [
            ('z2yy_interpolate_bboxes', {
                'video_uuid': vu, 'start_frame': 0, 'end_frame': 2,
                'start_bbox': [10, 10, 50, 50], 'end_bbox': [30, 30, 70, 70], 'class_name': 'car'
            }),
            ('z2yy_interpolate_pose_keypoints', {
                'video_uuid': pvu, 'start_frame': 0, 'end_frame': 2,
                'start_keypoints': [{'x': 1, 'y': 1, 'v': 2}],
                'end_keypoints': [{'x': 3, 'y': 3, 'v': 2}], 'class_name': 'person'
            }),
            ('z2yy_interpolate_track_gaps', {'video_uuid': vu, 'object_id': 'o1'}),
            ('z2yy_simplify_polygon', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'p1'}),
            ('z2yy_convert_annotation_shape', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'o1', 'target_shape': 'polygon'}),
            ('z2yy_add_annotation_object', {'video_uuid': vu, 'frame_number': 0, 'label': 'car', 'bbox': [1, 1, 5, 5]}),
            ('z2yy_delete_annotation_object', {'video_uuid': vu, 'frame_number': 0, 'object_id': 'o1'}),
            ('z2yy_clear_frame_annotations', {'video_uuid': vu, 'frame_number': 0}),
            ('z2yy_set_frame_ambiguous', {'video_uuid': vu, 'frame_number': 0, 'is_ambiguous': True}),
            ('z2yy_batch_tag_cluster', {'video_uuid': vu, 'class_name': 'car', 'frame_numbers': [1]}),
            ('z2yy_set_frame_classifications', {'video_uuid': vu, 'frame_number': 0, 'classifications': ['car']}),
            ('z2yy_clear_frame_classifications', {'video_uuid': vu, 'frame_number': 0}),
        ]
        for tool_name, args in tools_missing:
            r = self._exec_agent('admin', tool_name, args)
            self.assertEqual(r.status_code, 400, f"{tool_name} without expected_version returned {r.status_code}: {r.get_json()}")
            self.assertFalse(r.get_json().get('success'))

        # z2yy_interpolate_track_gaps with expected_version=1 must bump frame 1 & 2 ONCE (v1 -> v2, not v3!)
        r_tg = self._exec_agent('admin', 'z2yy_interpolate_track_gaps', {
            'video_uuid': vu, 'object_id': 'o1', 'expected_version': 1,
        })
        self.assertEqual(r_tg.status_code, 200, r_tg.get_json())
        self.assertEqual(database.get_frame_annotations_meta(vu, 1)['version'], 2)
        self.assertEqual(database.get_frame_annotations_meta(vu, 2)['version'], 2)

        # execute_tool outer success must be False when handler returns inner success=False
        res_cancel = agent_hub.execute_tool(
            'z2yy_cancel_task', {'video_uuid': vu},
            context={'user': {'username': 'admin', 'role': 'admin'}, 'from_http': True}
        )
        self.assertFalse(res_cancel['success'])

    def test_class_write_routes_require_admin_rbac(self):
        vu = self._mk_video(frames=1, annotation_type='detection')
        routes = [
            ('/addClass', {'label_name': 'evil_cls', 'video_uuid': vu}),
            ('/deleteClass', {'label_name': 'car', 'video_uuid': vu}),
            ('/api/setClassSam3Prompt', {'class_name': 'car', 'sam3_prompt': 'a car', 'video_uuid': vu}),
            ('/api/saveClassKeypointSchema', {'label': 'person', 'schema': {'keypoints': ['nose'], 'skeleton': []}, 'video_uuid': vu}),
            ('/api/classes/attributes', {'label_name': 'car', 'schema': [], 'video_uuid': vu}),
        ]
        for path, payload in routes:
            res = self._post(path, payload, role='annotator')
            self.assertEqual(res.status_code, 403, f"Annotator allowed on {path}: {res.status_code}")

    # ==================== PRIORITY 2 & 3: FRONTEND STATE MACHINE ====================

    def _run_node_core_script(self, script_body):
        core_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'static', 'js', 'annotation', 'annotation_core.js'))
        full_js = f"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync({json.dumps(core_path)}, 'utf8');
const elements = {{}};
function makeEl(id) {{
  const el = {{
    id, style: {{ display: 'none' }}, textContent: '',
    width: 128, height: 96, children: [],
    parentElement: {{ addEventListener: () => {{}} }},
    getBoundingClientRect: () => ({{ left: 0, top: 0, width: 128, height: 96 }}),
    getContext: () => ({{ clearRect: () => {{}}, save: () => {{}}, restore: () => {{}}, translate: () => {{}}, scale: () => {{}}, drawImage: () => {{}}, beginPath: () => {{}}, rect: () => {{}}, stroke: () => {{}}, fill: () => {{}}, fillText: () => {{}}, measureText: () => ({{ width: 10 }}), setLineDash: () => {{}} }}),
    querySelector: () => null, querySelectorAll: () => [],
    appendChild: (c) => {{ el.children.push(c); if (el.children.length === 1 && el._isSelect) el._value = c.value; return c; }},
    addEventListener: () => {{}}, classList: {{ add: () => {{}}, remove: () => {{}} }}
  }};
  let html = '';
  Object.defineProperty(el, 'innerHTML', {{ get: () => html, set: (v) => {{ html = v; if (v === '') {{ el.children = []; if (el._isSelect) el._value = ''; }} }} }});
  if (id === 'conflict-history-select') {{
    el._isSelect = true; el._value = '';
    Object.defineProperty(el, 'value', {{ get: () => el._value, set: (v) => {{ el._value = el.children.some(c => c.value === v) ? v : ''; }} }});
  }} else {{ el.value = ''; }}
  return el;
}}
const sandbox = {{
  console, setTimeout, clearTimeout, Promise, Set, Map, Array, Object, JSON, Math, Error, Number, Boolean, String,
  AbortController: typeof AbortController !== 'undefined' ? AbortController : undefined,
  window: {{
    addEventListener: () => {{}},
    showToast: (m) => sandbox.__toasts.push(m),
    updateAmbiguousCountBadge: () => {{}}
  }},
  document: {{
    getElementById: (id) => (elements[id] = elements[id] || makeEl(id)),
    createElement: (tag) => makeEl(tag),
    querySelector: () => null,
    querySelectorAll: () => []
  }},
  Image: class {{ set src(v) {{}} }},
  $: () => ({{ length: 0, on: () => {{}}, off: () => {{}}, val: () => '', text: () => '', html: () => '', empty: () => {{}}, append: () => {{}}, is: () => false, find: () => ({{ length: 0 }}) }}),
  __toasts: [],
  __elements: elements,
  alert: (m) => sandbox.__toasts.push(m),
  fetch: async () => ({{ ok: true, status: 200, json: async () => ({{ success: true, version: 1 }}) }})
}};
vm.createContext(sandbox);
vm.runInContext(code + '\\nthis.AnnotationCore = AnnotationCore;', sandbox);
(async () => {{
{script_body}
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run(['node', '-e', full_js], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_frontend_dismiss_cancels_inflight_restore_and_restore_retries_after_500(self):
        out = self._run_node_core_script("""
let postCount = 0;
let releasePost = null;
let mode = 'conflict_then_500';
sandbox.fetch = async (url, opts) => {
  if (url.startsWith('/getFrameAnnotations')) {
    return { ok: true, status: 200, json: async () => ({ success: true, version: 2, annotations: { objects: [{id:'srv', type:'bbox', label:'car', bbox:[0,0,10,10]}], classifications: [] } }) };
  }
  postCount += 1;
  if (mode === 'conflict_then_500') {
    if (postCount === 1) {
      return { ok: false, status: 409, json: async () => ({ success: false, conflict: true, current_version: 2, last_modified_by: 'bob' }) };
    }
    if (postCount === 2) {
      return { ok: false, status: 500, json: async () => ({ success: false, message: 'boom' }) };
    }
    return { ok: true, status: 200, json: async () => ({ success: true, version: 3 }) };
  }
  if (mode === 'slow_restore') {
    return await new Promise((resolve, reject) => {
      releasePost = () => resolve({ ok: true, status: 200, json: async () => ({ success: true, version: 4 }) });
      if (opts && opts.signal) {
        opts.signal.addEventListener('abort', () => reject(new Error('Aborted')));
      }
    });
  }
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
await core.fetchAnnotations();
core.annotations.objects = [{ id: 'mine', type: 'bbox', label: 'car', bbox: [1,1,2,2] }];
await core.saveAnnotations(false); // 409 -> conflictSnapshot created, fetchAnnotations reloads v2
const hadConflictAfter409 = core.hasConflict(0);

// Restore fails with 500 -> must allow retry (not blocked as 'newer_edit_pending')
const rFail = await core.restoreConflictEdits(0);
const rRetry = await core.restoreConflictEdits(0);
const retrySucceeded = Boolean(rRetry && rRetry.success);

// Trigger another 409, start restore (in-flight), then dismissConflict -> must abort/cancel & keep server
mode = 'conflict_then_500';
postCount = 0;
core.annotations.objects = [{ id: 'mine2', type: 'bbox', label: 'car', bbox: [2,2,3,3] }];
await core.saveAnnotations(false); // 409
mode = 'slow_restore';
const restorePromise = core.restoreConflictEdits(0);
core.dismissConflict(0);
if (releasePost) releasePost();
await restorePromise;
const st = core._getFrameState(0);
console.log(JSON.stringify({
  hadConflictAfter409,
  rFailSuccess: rFail && rFail.success,
  retryBlocked: Boolean(rRetry && rRetry.blocked),
  retrySucceeded,
  hasConflictAfterDismiss: core.hasConflict(0),
  dirtyAfterDismiss: Boolean(st.dirtySnapshot),
  statusAfterDismiss: st.status
}));
""")
        self.assertTrue(out['hadConflictAfter409'])
        self.assertFalse(out['rFailSuccess'])
        self.assertFalse(out['retryBlocked'])
        self.assertTrue(out['retrySucceeded'])
        self.assertFalse(out['hasConflictAfterDismiss'])
        self.assertFalse(out['dirtyAfterDismiss'])
        self.assertEqual(out['statusAfterDismiss'], 'clean')

    def test_frontend_200_non_json_get_and_post_preserve_safety_and_conflict(self):
        out = self._run_node_core_script("""
let phase = 'get_html';
sandbox.fetch = async (url, opts) => {
  if (phase === 'get_html') {
    return { ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } };
  }
  if (phase === 'get_ok') {
    return { ok: true, status: 200, json: async () => ({ success: true, version: 1, annotations: { objects: [], classifications: [] } }) };
  }
  if (phase === 'post_409') {
    return { ok: false, status: 409, json: async () => ({ success: false, conflict: true, current_version: 2, last_modified_by: 'bob' }) };
  }
  if (phase === 'post_html_200') {
    return { ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <'); } };
  }
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
await core.fetchAnnotations(); // 200 HTML -> must NOT set loaded=true
const loadedAfterHtmlGet = core._getFrameState(0).loaded;
const blockedSave = await core.saveAnnotations(false);

phase = 'get_ok';
await core.fetchAnnotations();
phase = 'post_409';
core.annotations.objects = [{ id: 'mine', type: 'bbox', label: 'car', bbox: [1,1,5,5] }];
await core.saveAnnotations(false); // 409 -> conflictSnapshot created
// reload completes via get_ok? wait: phase was post_409, so fetchAnnotations inside 409 gets 409!
// Set phase = 'get_ok' and fetchAnnotations explicitly so frame is loaded again:
phase = 'get_ok';
await core.fetchAnnotations();
phase = 'post_html_200';
core.annotations.objects = [{ id: 'newer', type: 'bbox', label: 'car', bbox: [2,2,6,6] }];
await core.saveAnnotations(false); // 200 non-JSON!
const st = core._getFrameState(0);
console.log(JSON.stringify({
  loadedAfterHtmlGet,
  blockedReason: blockedSave && blockedSave.reason,
  statusAfterHtmlPost: st.status,
  dirtyKept: Boolean(st.dirtySnapshot),
  conflictKept: Boolean(st.conflictSnapshot),
  bannerVisible: sandbox.__elements['conflict-recovery-banner'].style.display
}));
""")
        self.assertFalse(out['loadedAfterHtmlGet'])
        self.assertEqual(out['blockedReason'], 'frame_not_loaded')
        self.assertEqual(out['statusAfterHtmlPost'], 'failed')
        self.assertTrue(out['dirtyKept'])
        self.assertTrue(out['conflictKept'])
        self.assertNotEqual(out['bannerVisible'], 'none')

    # ==================== PRIORITY 4: DESYNC & STRICT TYPES ====================

    def test_clear_clears_suggestions_and_rename_syncs_bboxes_text(self):
        vu = self._mk_video(frames=1, annotation_type='detection')
        with database.engine.begin() as conn:
            conn.execute(database.text(
                "UPDATE video_frames SET suggested_bboxes_text = '10,10,50,50,car,s1' WHERE video_uuid = :vu AND frame_number = 0"
            ), {'vu': vu})
        database.save_frame_annotations(vu, 0, json.dumps({
            'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]}],
            'classifications': [],
        }), expected_version=1, user='admin')

        # Rename car -> truck must sync bboxes_text too
        r_ren = self._exec_agent('admin', 'z2yy_rename_class', {
            'old_class_name': 'car', 'new_class_name': 'truck', 'video_uuid': vu
        })
        self.assertEqual(r_ren.status_code, 200, r_ren.get_json())
        bb = database.get_frame_bboxes(vu, 0)
        self.assertIn('truck', bb['bboxes_text'])
        self.assertNotIn('car', bb['bboxes_text'])

        # Clear video annotations must clear suggested_bboxes_text too
        with database.engine.begin() as conn:
            conn.execute(database.text(
                "UPDATE video_frames SET suggested_bboxes_text = '10,10,50,50,truck,s1' WHERE video_uuid = :vu AND frame_number = 0"
            ), {'vu': vu})
        r_clr = self._exec_agent('admin', 'z2yy_clear_video_annotations', {'video_uuid': vu})
        self.assertEqual(r_clr.status_code, 200, r_clr.get_json())
        with database.engine.connect() as conn:
            sugg = conn.execute(database.text(
                "SELECT suggested_bboxes_text FROM video_frames WHERE video_uuid = :vu AND frame_number = 0"
            ), {'vu': vu}).scalar()
        self.assertFalse((sugg or '').strip())

    def test_strict_expected_version_and_array_body_rejections(self):
        vu = self._mk_video(frames=1, annotation_type='detection')
        for bad_ver in [1.9, True, '1', '１']:
            res = self._post('/saveFrameAnnotations', {
                'video_uuid': vu, 'frame_number': 0,
                'annotations_json': {'objects': [], 'classifications': []},
                'expected_version': bad_ver,
            }, role='admin')
            self.assertEqual(res.status_code, 400, f"expected_version={bad_ver!r} returned {res.status_code}")

        # Raw JSON with Infinity expected_version -> 400 (never 500!)
        res_inf = self.client.post(
            '/saveFrameAnnotations',
            data='{"video_uuid":"' + vu + '","frame_number":0,"annotations_json":{"objects":[]},"expected_version":1e309}',
            headers=self._headers('admin'),
        )
        self.assertEqual(res_inf.status_code, 400)

        # Array JSON body on endpoints -> 400 (never 500!)
        for path in ['/saveFrameAnnotations', '/api/annotations/zOrder', '/api/classes/attributes', '/api/agent/execute']:
            res_arr = self.client.post(path, data='[1, 2, 3]', headers=self._headers('admin'))
            self.assertEqual(res_arr.status_code, 400, f"Array body on {path} returned {res_arr.status_code}")

    # ==================== PRIORITY 5: 11 RESIDUALS ====================

    def test_crafted_backup_overwrite_preserves_frames_and_warns(self):
        import backup_restore
        vu = self._mk_video(frames=2, annotation_type='detection')
        bak_dir = os.path.join(config.STORAGE_DIR, 'backups')
        os.makedirs(bak_dir, exist_ok=True)
        bak_info = backup_restore.export_backup(
            uuid.uuid4().hex, scope='video', video_uuids=[vu],
            options={'media_mode': 'none'}
        )
        bak_zip = bak_info['file_path']

        # Craft a backup zip with valid checksums containing an empty dir entry data/frames/{vu}/ and a non-image .txt entry
        import hashlib
        crafted_zip = os.path.join(bak_dir, f'crafted_{uuid.uuid4().hex[:8]}.zip')
        dummy_bytes = b'not an image'
        dummy_arc = f'data/frames/{vu}/dummy.txt'
        with zipfile.ZipFile(bak_zip, 'r') as zin, zipfile.ZipFile(crafted_zip, 'w') as zout:
            manifest = json.loads(zin.read('manifest.json').decode('utf-8'))
            manifest.setdefault('checksums', {})[dummy_arc] = hashlib.sha256(dummy_bytes).hexdigest()
            for item in zin.infolist():
                if item.filename == 'manifest.json':
                    zout.writestr('manifest.json', json.dumps(manifest).encode('utf-8'))
                else:
                    zout.writestr(item, zin.read(item.filename))
            zout.writestr(f'data/frames/{vu}/', b'')
            zout.writestr(dummy_arc, dummy_bytes)

        res = backup_restore.restore_backup(
            uuid.uuid4().hex, zip_path=crafted_zip,
            options={'conflict_policy': 'overwrite', 'restore_media': True}
        )
        self.assertTrue(os.path.exists(file_storage.get_frame_path(vu, 0)), "Local frames were wiped by crafted backup!")
        self.assertTrue(len(res.get('warnings', [])) > 0, "Expected non-empty warnings for crafted backup without real frame images!")

    def test_nested_string_nan_rejected_and_export_nan_sanitized(self):
        vu = self._mk_video(frames=1, annotation_type='detection')
        bad_payloads = [
            {'objects': [{'id': 'e1', 'type': 'ellipse', 'label': 'car', 'ellipse': {'cx': 'NaN', 'cy': 10, 'rx': 5, 'ry': 5, 'angle_deg': 0}}]},
            {'objects': [{'id': 'c1', 'type': 'cuboid', 'label': 'car', 'cuboid': {'dimensions': ['NaN', 1.8, 1.5], 'location': [0, 0, 5]}}]},
            {'objects': [{'id': 'o1', 'type': 'obb', 'label': 'car', 'obb': {'cx': 10, 'cy': 10, 'w': 'Infinity', 'h': 5, 'angle_deg': 0}}]},
            {'objects': [{'id': 'k1', 'type': 'keypoint', 'label': 'person', 'keypoints': [{'name': 'nose', 'x': 'nan', 'y': 10, 'v': 2}]}]},
            {'objects': [{'id': 'p1', 'type': 'polygon', 'label': 'car', 'points': [['NaN', 0], [10, 0], [10, 10]]}]},
        ]
        for p in bad_payloads:
            res = self._post('/saveFrameAnnotations', {
                'video_uuid': vu, 'frame_number': 0, 'annotations_json': p, 'expected_version': 1,
            }, role='admin')
            self.assertEqual(res.status_code, 400, f"Nested string NaN accepted: {p}")

        # Seed NaN directly in DB and verify dataset export sanitizes it instead of writing 'nan'
        database.add_class_label('car', video_uuid=vu)
        with database.engine.begin() as conn:
            conn.execute(database.text(
                "UPDATE video_frames SET annotations_json = :aj WHERE video_uuid = :vu AND frame_number = 0"
            ), {
                'vu': vu,
                'aj': '{"objects":[{"id":"bad","type":"bbox","label":"car","bbox":[NaN,0,10,10]},{"id":"ok","type":"bbox","label":"car","bbox":[1,1,20,20]}],"classifications":[]}'
            })
        for fmt in ('cvat_xml', 'pascal_voc_detection', 'yolo_v8_detect'):
            ds_uuid = database.create_dataset_entry(f'nan_{fmt}', [vu], 0, export_format=fmt)
            self.created_datasets.append(ds_uuid)
            background_tasks.create_dataset_task(ds_uuid, [vu], 0.0, 0.0, export_format=fmt)
            ds = database.get_dataset_entity(ds_uuid)
            self.assertEqual(ds['status'], 'READY', ds)
            with zipfile.ZipFile(ds['zip_path'], 'r') as zf:
                for name in zf.namelist():
                    if name.endswith(('.xml', '.txt', '.json')):
                        txt = zf.read(name).decode('utf-8', errors='ignore').lower()
                        self.assertNotIn('nan', txt, f"Found 'nan' in {fmt}/{name}: {txt}")

    def test_cifar_missing_media_fails_instead_of_all_zero_ready(self):
        vu = self._mk_video(frames=2, annotation_type='classification')
        database.save_frame_annotations(vu, 0, json.dumps({'objects': [], 'classifications': ['cat']}), expected_version=1, user='admin')
        # Remove all frame images from disk
        for fn in (0, 1):
            p = file_storage.get_frame_path(vu, fn)
            if os.path.exists(p):
                os.remove(p)
        ds_uuid = database.create_dataset_entry('cifar_nomedia', [vu], 0, export_format='cifar')
        self.created_datasets.append(ds_uuid)
        background_tasks.create_dataset_task(ds_uuid, [vu], 0.0, 0.0, export_format='cifar')
        ds = database.get_dataset_entity(ds_uuid)
        self.assertEqual(ds['status'], 'FAILED', f"cifar with 0 real images should fail, got {ds['status']}")

    def test_agent_cancel_requires_admin_and_clears_stale_lock(self):
        vu = self._mk_video(frames=1, annotation_type='detection')
        background_tasks.active_tasks[vu] = 'EXTRACTING'
        try:
            # Annotator must get 403 via agent too (matching /cancelTask)
            r_ann = self._exec_agent('annotator', 'z2yy_cancel_task', {'video_uuid': vu})
            self.assertEqual(r_ann.status_code, 403)

            # Admin cancel clears stale lock when no live worker is running
            r_adm = self._exec_agent('admin', 'z2yy_cancel_task', {'video_uuid': vu})
            self.assertEqual(r_adm.status_code, 200, r_adm.get_json())
            self.assertNotIn(vu, background_tasks.active_tasks)
        finally:
            background_tasks.active_tasks.pop(vu, None)
            background_tasks.cancel_requests.discard(vu)

    def test_settings_concurrency_8x10_no_lost_keys(self):
        def worker(idx):
            c = self.app.test_client()
            for r in range(10):
                res = c.post('/api/settings', data=json.dumps({f'custom_race_k_{idx}': f'v_{r}'}), headers=self._headers('admin'))
                assert res.status_code == 200

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(worker, i) for i in range(8)]
            for f in futs:
                f.result()
        loaded = settings_manager.load_settings()
        for i in range(8):
            self.assertEqual(loaded.get(f'custom_race_k_{i}'), 'v_9')

    def test_frontend_restore_inflight_plus_new_edit_no_fake_409(self):
        out = self._run_node_core_script("""
let postVersions = [];
let releaseRestore = null;
let step = 0;
sandbox.fetch = async (url, opts) => {
  if (url.startsWith('/getFrameAnnotations')) {
    return { ok: true, status: 200, json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } }) };
  }
  const body = JSON.parse(opts.body);
  postVersions.push(body.expected_version);
  step += 1;
  if (step === 1) {
    return { ok: false, status: 409, json: async () => ({ success: false, conflict: true, current_version: 2, last_modified_by: 'bob' }) };
  }
  if (step === 2) {
    return await new Promise((resolve) => {
      releaseRestore = () => resolve({ ok: true, status: 200, json: async () => ({ success: true, version: 3 }) });
    });
  }
  return { ok: true, status: 200, json: async () => ({ success: true, version: 4 }) };
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
await core.fetchAnnotations();
core.annotations.objects = [{ id: 'mine', type: 'bbox', label: 'car', bbox: [1,1,2,2] }];
await core.saveAnnotations(false); // 409 -> v2
await core.fetchAnnotations();
const restoreP = core.restoreConflictEdits(0); // in-flight with expected_version=2
core.annotations.objects = [{ id: 'newer', type: 'bbox', label: 'car', bbox: [3,3,4,4] }];
const newerP = core.saveAnnotations(false); // queued while restore is in-flight!
releaseRestore();
await restoreP;
await newerP;
const st = core._getFrameState(0);
console.log(JSON.stringify({ postVersions, finalVersion: st.version, status: st.status }));
""")
        # postVersions: [2 (409), 2 (restore->v3), 3 (newer->v4)]
        self.assertEqual(out['postVersions'], [2, 2, 3])
        self.assertEqual(out['finalVersion'], 4)
        self.assertEqual(out['status'], 'clean')

    def test_frontend_post_version_must_exceed_expected_and_409_non_json_and_get_bad_shape_and_dismiss_refetch(self):
        out = self._run_node_core_script("""
let mode = 'get_bad_shape';
let releaseDismissGet = null;
sandbox.fetch = async (url, opts) => {
  if (url.startsWith('/getFrameAnnotations')) {
    if (mode === 'get_bad_shape') {
      return { ok: true, status: 200, json: async () => ({ success: true, version: 1, annotations: [1, 2, 3] }) };
    }
    if (mode === 'slow_dismiss_get') {
      return await new Promise((resolve) => {
        releaseDismissGet = () => resolve({ ok: true, status: 200, json: async () => ({ success: true, version: 2, annotations: { objects: [{id:'srv'}], classifications: [] } }) });
      });
    }
    return { ok: true, status: 200, json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } }) };
  }
  if (mode === 'post_stale_ver_200') {
    return { ok: true, status: 200, json: async () => ({ success: true, version: 2 }) }; // expected was 2, not expected+1
  }
  if (mode === 'post_v99_200') {
    return { ok: true, status: 200, json: async () => ({ success: true, version: 99 }) }; // forged jump, not expected+1
  }
  if (mode === 'post_409_html') {
    return { ok: false, status: 409, json: async () => { throw new SyntaxError('html'); } };
  }
  return { ok: false, status: 409, json: async () => ({ success: false, conflict: true, current_version: 2, last_modified_by: 'bob' }) };
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
await core.fetchAnnotations();
const loadedBadShape = core._getFrameState(0).loaded;

mode = 'get_ok';
await core.fetchAnnotations();
mode = 'post_409_html';
core.annotations.objects = [{ id: 'a', type: 'bbox', label: 'car', bbox: [1,1,2,2] }];
await core.saveAnnotations(false);
const statusAfter409Html = core._getFrameState(0).status;

mode = 'get_ok';
await core.fetchAnnotations();
mode = 'post_stale_ver_200';
core.annotations.objects = [{ id: 'b', type: 'bbox', label: 'car', bbox: [1,1,2,2] }];
await core.saveAnnotations(false);
const statusAfterUnbumped200 = core._getFrameState(0).status;
const conflictStillKept = Boolean(core._getFrameState(0).conflictSnapshot);

mode = 'get_ok';
await core.fetchAnnotations();
mode = 'post_v99_200';
core.annotations.objects = [{ id: 'c', type: 'bbox', label: 'car', bbox: [1,1,2,2] }];
await core.saveAnnotations(false);
const statusAfterV99 = core._getFrameState(0).status;
const conflictKeptAfterV99 = Boolean(core._getFrameState(0).conflictSnapshot);

// dismissConflict when newer user edit failed must NOT swallow the newer edit
core.dismissConflict(0);
const newerEditPreservedOnDismiss = Boolean(core._getFrameState(0).dirtySnapshot) && core._getFrameState(0).status === 'failed';
core._getFrameState(0).dirtySnapshot = null;
core._getFrameState(0).status = 'conflict';
core._getFrameState(0).conflictSnapshot = { frameNumber: 0, annotationsJson: '{}', editGen: 1, serverVersion: 2 };
core.annotations = JSON.parse(core._loadedAnnotationsJson);

mode = 'slow_dismiss_get';
core.dismissConflict(0);
const blockedDuringDismissRefetch = await core.saveAnnotations(false);
releaseDismissGet();
await new Promise(r => setTimeout(r, 10));
console.log(JSON.stringify({
  loadedBadShape,
  statusAfter409Html,
  statusAfterUnbumped200,
  conflictStillKept,
  statusAfterV99,
  conflictKeptAfterV99,
  newerEditPreservedOnDismiss,
  blockedReason: blockedDuringDismissRefetch && blockedDuringDismissRefetch.reason
}));
""")
        self.assertFalse(out['loadedBadShape'])
        self.assertEqual(out['statusAfter409Html'], 'conflict')
        self.assertEqual(out['statusAfterUnbumped200'], 'failed')
        self.assertTrue(out['conflictStillKept'])
        self.assertEqual(out['statusAfterV99'], 'failed')
        self.assertTrue(out['conflictKeptAfterV99'])
        self.assertTrue(out['newerEditPreservedOnDismiss'])
        self.assertEqual(out['blockedReason'], 'frame_not_loaded')

    def test_ghost_count_bboxes_nan_400_and_direct_exporter_nan(self):
        vu = self._mk_video(frames=3, annotation_type='detection')
        # Compact empty JSON on frames 1 and 2, real label only on frame 0
        with database.engine.begin() as conn:
            conn.execute(database.text(
                "UPDATE video_frames SET annotations_json = '{\"objects\":[],\"classifications\":[]}' "
                "WHERE video_uuid = :vu AND frame_number IN (1, 2)"
            ), {'vu': vu})
        database.save_frame_annotations(vu, 0, json.dumps({
            'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]}],
            'classifications': [],
        }), expected_version=1, user='admin')
        v_ent = database.get_video_entity(vu)
        self.assertEqual(v_ent['labeled_frame_count'], 1)

        # /storeVideoFrameBboxesText with NaN -> 400 (never 500)
        res_nan = self._post('/storeVideoFrameBboxesText', {
            'video_uuid': vu, 'frame_number': 0,
            'bboxes_text': 'nan,0,10,20,car',
            'expected_version': 2,
        }, role='admin')
        self.assertEqual(res_nan.status_code, 400)

        # Direct formats.export_dataset('cvat_xml', ...) with NaN sanitizes it
        import formats
        from annotation_model import AnnotationData, AnnotationObject
        out_dir = tempfile.mkdtemp(prefix='z2yy_direct_nan_')
        try:
            bad_ann = AnnotationData(objects=[
                AnnotationObject(id='bad', type='bbox', label='car', bbox=[float('nan'), 0, 10, 10]),
                AnnotationObject(id='ok', type='bbox', label='car', bbox=[1, 1, 20, 20]),
            ])
            formats.export_dataset('cvat_xml', out_dir, [{
                'video_uuid': vu, 'frame_number': 0,
                'annotations': bad_ann, 'width': 128, 'height': 96,
            }], ['car'])
            xml_path = os.path.join(out_dir, 'annotations.xml')
            with open(xml_path, 'r', encoding='utf-8') as f:
                xml_txt = f.read().lower()
            self.assertNotIn('nan', xml_txt)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_part1_multi_track_single_bump_flag_status_force_and_bogus_targets(self):
        vu = self._mk_video(frames=4, annotation_type='detection')
        # Two tracks sharing intermediate frame 1 and frame 2
        database.save_frame_annotations(vu, 0, json.dumps({
            'objects': [
                {'id': 't1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 30, 30]},
                {'id': 't2', 'type': 'bbox', 'label': 'car', 'bbox': [50, 50, 70, 70]},
            ], 'classifications': []
        }), expected_version=1, user='admin')
        database.save_frame_annotations(vu, 3, json.dumps({
            'objects': [
                {'id': 't1', 'type': 'bbox', 'label': 'car', 'bbox': [20, 20, 40, 40]},
                {'id': 't2', 'type': 'bbox', 'label': 'car', 'bbox': [60, 60, 80, 80]},
            ], 'classifications': []
        }), expected_version=1, user='admin')

        # All-tracks mode on frames 1 & 2 (both at v1) must NOT self-conflict
        r_all = self._post('/api/interpolateTrackGaps', {'video_uuid': vu, 'expected_version': 1}, role='admin')
        self.assertEqual(r_all.status_code, 200, r_all.get_json())
        self.assertEqual(database.get_frame_annotations_meta(vu, 1)['version'], 2)

        # flagAmbiguousCluster respects flag_status=False
        r_flag = self._post('/api/flagAmbiguousCluster', {
            'target_images': [{'video_uuid': vu, 'frame_number': 1}],
            'flag_status': False,
            'expected_version': 2,
        }, role='admin')
        self.assertEqual(r_flag.status_code, 200, r_flag.get_json())
        self.assertFalse(database.get_frame_annotations(vu, 1).get('is_ambiguous'))

        # convertAnnotationShape on bboxes-only frame bumps version ONCE (v1 -> v2)
        vu_bb = self._mk_video(frames=1, annotation_type='detection')
        with database.engine.begin() as conn:
            conn.execute(database.text(
                "UPDATE video_frames SET bboxes_text = '10,10,50,50,car,bb1' WHERE video_uuid = :vu AND frame_number = 0"
            ), {'vu': vu_bb})
        r_conv = self._post('/api/convertAnnotationShape', {
            'video_uuid': vu_bb, 'frame_number': 0, 'object_id': 'bb1',
            'target_shape': 'polygon', 'expected_version': 1,
        }, role='admin')
        self.assertEqual(r_conv.status_code, 200, r_conv.get_json())
        self.assertEqual(r_conv.get_json()['version'], 2)

        # agent force="false" string must be rejected (400), not treated as True
        r_force = self._exec_agent('admin', 'z2yy_save_frame_annotations', {
            'video_uuid': vu_bb, 'frame_number': 0,
            'annotations': {'objects': []}, 'force': 'false',
        })
        self.assertEqual(r_force.status_code, 400)

        # 12 agent write tools declare expected_version in schema
        schemas = {t['function']['name']: t['function']['parameters'] for t in agent_hub.get_all_tools_schema()}
        for tname in (
            'z2yy_interpolate_bboxes', 'z2yy_interpolate_pose_keypoints', 'z2yy_interpolate_track_gaps',
            'z2yy_simplify_polygon', 'z2yy_convert_annotation_shape', 'z2yy_add_annotation_object',
            'z2yy_delete_annotation_object', 'z2yy_clear_frame_annotations', 'z2yy_set_frame_ambiguous',
            'z2yy_batch_tag_cluster', 'z2yy_set_frame_classifications', 'z2yy_clear_frame_classifications',
        ):
            self.assertIn('expected_version', schemas[tname]['properties'], f"{tname} missing expected_version in schema")

        # Bogus targets return 404 / success=False
        self.assertEqual(self._post('/deleteVideo', {'video_uuid': 'no_such_vid'}, role='admin').status_code, 404)
        self.assertEqual(self._post('/deleteTask', {'task_uuid': 'no_such_task'}, role='admin').status_code, 404)
        self.assertEqual(self._post('/deleteClass', {'label_name': 'no_such_cls'}, role='admin').status_code, 404)
        self.assertEqual(self._post('/stopTracking', {'tracker_uuid': 'no_such_trk'}, role='admin').status_code, 404)
        self.assertEqual(self._exec_agent('admin', 'z2yy_delete_video', {'video_uuid': 'no_such_vid'}).status_code, 400)

        # attributes string "NaN" -> 400 & bboxes_text zero-area -> 400
        r_attr_nan = self._post('/saveFrameAnnotations', {
            'video_uuid': vu_bb, 'frame_number': 0, 'expected_version': 2,
            'annotations_json': {'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [1, 1, 5, 5], 'attributes': {'ocr': 'NaN'}}]},
        }, role='admin')
        self.assertEqual(r_attr_nan.status_code, 400)
        r_zero_bb = self._post('/storeVideoFrameBboxesText', {
            'video_uuid': vu_bb, 'frame_number': 0, 'expected_version': 2,
            'bboxes_text': '20,20,10,10,car',
        }, role='admin')
        self.assertEqual(r_zero_bb.status_code, 400)

    def test_07a301b_feedback_create_dataset_versions_flag_cancel_cvat_kpt(self):
        vu = self._mk_video(frames=2, annotation_type='detection')
        database.save_frame_annotations(vu, 0, json.dumps({
            'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]}],
            'classifications': []
        }), expected_version=1, user='admin')

        # z2yy_create_dataset with valid video succeeds
        r_ds = self._exec_agent('admin', 'z2yy_create_dataset', {
            'description': unique_desc('agent_ds'),
            'video_uuids': [vu],
            'export_format': 'yolo_v8_detect',
        })
        self.assertEqual(r_ds.status_code, 200, r_ds.get_json())
        ds_uuid = r_ds.get_json()['result']['dataset_uuid']
        self.created_datasets.append(ds_uuid)

        # /api/frames/versions strict validation & no fabricated version=1
        self.assertEqual(self._post('/api/frames/versions', {'video_uuid': vu, 'frame_numbers': ['x']}, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/frames/versions', {'video_uuid': vu, 'frame_numbers': [9999]}, role='admin').status_code, 404)
        self.assertEqual(self._post('/api/frames/versions', {'target_images': [{'video_uuid': vu, 'frame_number': 9999}]}, role='admin').status_code, 404)
        self.assertEqual(self._post('/api/frames/versions', {'video_uuid': 'no_such_vid'}, role='admin').status_code, 404)

        # /getFrameAnnotations nonexistent frame -> 404
        r_get_nf = self.client.get(f'/getFrameAnnotations?video_uuid={vu}&frame_number=9999', headers=self._headers('admin'))
        self.assertEqual(r_get_nf.status_code, 404)

        # flag_status="false" string -> 400
        r_flag_str = self._post('/api/flagAmbiguousCluster', {
            'target_images': [{'video_uuid': vu, 'frame_number': 0}],
            'flag_status': 'false',
            'expected_version': 2,
        }, role='admin')
        self.assertEqual(r_flag_str.status_code, 400)

        # frame_attributes NaN -> 400
        r_fa = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 2,
            'annotations_json': {'objects': [], 'classifications': [], 'frame_attributes': {'ocr': 'NaN'}},
        }, role='admin')
        self.assertEqual(r_fa.status_code, 400)

        # CVAT XML exports keypoint objects as <points> instead of dropping
        import formats
        from annotation_model import AnnotationData, AnnotationObject
        out_dir = tempfile.mkdtemp(prefix='z2yy_cvat_kpt_')
        try:
            kpt_ann = AnnotationData(objects=[
                AnnotationObject(id='k1', type='keypoint', label='person',
                                 keypoints=[{'name': 'nose', 'x': 12, 'y': 14, 'v': 2}, {'name': 'eye', 'x': 18, 'y': 20, 'v': 2}])
            ])
            formats.export_dataset('cvat_xml', out_dir, [{
                'video_uuid': vu, 'frame_number': 0,
                'annotations': kpt_ann, 'width': 128, 'height': 96,
            }], ['person'])
            with open(os.path.join(out_dir, 'annotations.xml'), 'r', encoding='utf-8') as f:
                xml_txt = f.read()
            self.assertIn('<points', xml_txt)
            self.assertIn('12.00,14.00;18.00,20.00', xml_txt)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_2b8e5a8_feedback_cvat_json_kpt_bad_kpt_get_elements_sam2_bboxes_int(self):
        vu = self._mk_video(frames=1, annotation_type='detection')
        # 1. cvat_json exports keypoint as 'points' and skips bad keypoint without failing cvat_xml
        import formats
        from annotation_model import AnnotationData, AnnotationObject
        out_dir = tempfile.mkdtemp(prefix='z2yy_cvat_json_kpt_')
        try:
            good_kp = AnnotationObject(id='k1', type='keypoint', label='person',
                                       keypoints=[{'name': 'nose', 'x': 12, 'y': 14, 'v': 2}])
            bad_kp = AnnotationObject(id='kbad', type='keypoint', label='person',
                                      keypoints=[{'name': 'nose', 'x': 'bad', 'y': 14, 'v': 2}])
            formats.export_dataset('cvat_json', out_dir, [{
                'video_uuid': vu, 'frame_number': 0,
                'annotations': AnnotationData(objects=[good_kp, bad_kp]), 'width': 128, 'height': 96,
            }], ['person'])
            with open(os.path.join(out_dir, 'annotations.json'), 'r', encoding='utf-8') as f:
                cj = json.load(f)
            self.assertEqual(len(cj['shapes']), 1)
            self.assertEqual(cj['shapes'][0]['type'], 'points')

            xml_dir = os.path.join(out_dir, 'xml')
            formats.export_dataset('cvat_xml', xml_dir, [{
                'video_uuid': vu, 'frame_number': 0,
                'annotations': AnnotationData(objects=[good_kp, bad_kp]), 'width': 128, 'height': 96,
            }], ['person'])
            self.assertTrue(os.path.exists(os.path.join(xml_dir, 'annotations.xml')))
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

        # 2. agent sam2_track_video & batch_apply bogus checks
        self.assertEqual(self._exec_agent('admin', 'z2yy_sam2_track_video', {
            'video_uuid': 'no_such_vid', 'start_frame': 0, 'end_frame': 1, 'init_bboxes_text': '1,1,5,5,car'
        }).status_code, 400)
        self.assertEqual(self._exec_agent('admin', 'z2yy_batch_apply_class_to_videos', {
            'class_name': 'no_such_cls_xyz', 'video_uuids': [vu]
        }).status_code, 400)

        # 3. bboxes_text int -> 400, classifications 'NaN' -> 400
        self.assertEqual(self._post('/storeVideoFrameBboxesText', {
            'video_uuid': vu, 'frame_number': 0, 'bboxes_text': 123, 'expected_version': 1
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [], 'classifications': ['NaN']}
        }, role='admin').status_code, 400)

        # 4. GET bad object elements -> loaded=false in annotation_core.js
        out = self._run_node_core_script("""
sandbox.fetch = async () => ({
  ok: true, status: 200,
  json: async () => ({ success: true, version: 1, annotations: { objects: ['bad_elem'], classifications: [] } })
});
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
await core.fetchAnnotations();
console.log(JSON.stringify({ loaded: core._getFrameState(0).loaded }));
""")
        self.assertFalse(out['loaded'])

    def test_64f139b_feedback_convert_no_fallback_class_rbac_status_msg_1e999(self):
        vu = self._mk_video(frames=1, annotation_type='detection')
        database.save_frame_annotations(vu, 0, json.dumps({
            'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]}],
            'classifications': []
        }), expected_version=1, user='admin')

        # 1. convertAnnotationShape with nonexistent object_id must NOT fall back to objects[0]
        r_conv = self._post('/api/convertAnnotationShape', {
            'video_uuid': vu, 'frame_number': 0, 'object_id': 'nope_id',
            'target_shape': 'polygon', 'expected_version': 2,
        }, role='admin')
        self.assertEqual(r_conv.status_code, 404)
        self.assertEqual(database.get_frame_annotations(vu, 0)['objects'][0]['type'], 'bbox')

        # 2. annotator saving an unregistered class must NOT auto-register it into class_labels
        self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 2,
            'annotations_json': {'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'sneaky_cls', 'bbox': [10, 10, 50, 50]}], 'classifications': []},
        }, role='annotator')
        self.assertNotIn('sneaky_cls', database.get_all_class_labels(video_uuid=vu))

        # 3. attributes "1e999" is OCR free text -> 200 (labels still reject non-finite literals)
        r_1e = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 3,
            'annotations_json': {'objects': [{'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50], 'attributes': {'ocr': '1e999'}}]},
        }, role='admin')
        self.assertEqual(r_1e.status_code, 200)

        # 4. deleteDataset bogus -> 404, setClassSam3Prompt bogus video -> 404
        self.assertEqual(self._post('/deleteDataset', {'dataset_uuid': 'no_such_ds'}, role='admin').status_code, 404)
        self.assertEqual(self._post('/api/setClassSam3Prompt', {'class_name': 'car', 'sam3_prompt': 'a car', 'video_uuid': 'no_such_vid'}, role='admin').status_code, 404)

        # 5. status_message records dropped non-finite objects on dataset export
        with database.engine.begin() as conn:
            conn.execute(database.text(
                "UPDATE video_frames SET annotations_json = :aj WHERE video_uuid = :vu AND frame_number = 0"
            ), {
                'vu': vu,
                'aj': '{"objects":[{"id":"bad","type":"bbox","label":"car","bbox":[NaN,0,10,10]},{"id":"ok","type":"bbox","label":"car","bbox":[1,1,20,20]}],"classifications":[]}'
            })
        ds_uuid = database.create_dataset_entry(unique_desc('warn_ds'), [vu], 0, export_format='yolo_v8_detect')
        self.created_datasets.append(ds_uuid)
        background_tasks.create_dataset_task(ds_uuid, [vu], 0.0, 0.0, export_format='yolo_v8_detect')
        ds = database.get_dataset_entity(ds_uuid)
        self.assertEqual(ds['status'], 'READY')
        self.assertIn('warning', (ds.get('status_message') or '').lower())

    def test_fd7dac4_residuals_round2(self):
        vu = self._mk_video(frames=2, annotation_type='detection')
        database.add_class_label('car', video_uuid=vu)

        # 1. digit-index convert -> 404
        self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'real_obj', 'type': 'bbox', 'label': 'car', 'bbox': [5, 5, 25, 25]}], 'classifications': []},
        }, role='admin')
        r_digit = self._post('/api/annotations/convert', {
            'video_uuid': vu, 'frame_number': 0, 'object_id': '0',
            'target_shape': 'polygon', 'expected_version': 2,
        }, role='admin')
        self.assertEqual(r_digit.status_code, 404)

        # 2. storeVideoFrameBboxesText as annotator must NOT auto-register classes
        r_bt = self._post('/storeVideoFrameBboxesText', {
            'video_uuid': vu, 'frame_number': 1, 'expected_version': 1,
            'bboxes_text': '10,10,40,40,sneaky_bt',
        }, role='annotator')
        self.assertEqual(r_bt.status_code, 200)
        self.assertNotIn('sneaky_bt', database.get_all_class_labels(video_uuid=vu))

        # 3. createDataset bogus video_uuids & bad types -> 400 / 404
        self.assertEqual(self._post('/createDataset', {
            'description': unique_desc('bad_ds_type'), 'video_uuids': 'not_a_list',
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/createDataset', {
            'description': unique_desc('bad_ds_missing'), 'video_uuids': ['no_such_vid_123'],
        }, role='admin').status_code, 404)
        self.assertEqual(self._post('/addClass', {'label_name': 123, 'video_uuid': vu}, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/setClassSam3Prompt', {'class_name': 'car', 'sam3_prompt': 123, 'video_uuid': vu}, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/simplifyPolygon', {
            'video_uuid': vu, 'frame_number': 0, 'object_id': 'real_obj', 'tolerance': 'bad', 'expected_version': 2,
        }, role='admin').status_code, 400)

        # 4. Single-frame backup overwrite preserves extra local frames
        import backup_restore
        from PIL import Image
        frames_dir = file_storage.get_frame_dir(vu)
        for fn in (0, 1):
            Image.new('RGB', (100, 100), color=(fn * 40, 10, 10)).save(file_storage.get_frame_path(vu, fn))
        single_zip = None
        try:
            exp_res = backup_restore.export_backup(
                uuid.uuid4().hex, scope='task', video_uuids=[vu], options={'media_mode': 'full'}
            )
            single_zip = exp_res['file_path']
            # Add an extra local frame 2 after backup
            f2_path = file_storage.get_frame_path(vu, 2)
            with database.engine.begin() as conn:
                conn.execute(database.text(
                    "INSERT INTO video_frames (video_uuid, frame_number) VALUES (:u, 2)"
                ), {"u": vu})
            Image.new('RGB', (100, 100), color=(80, 10, 10)).save(f2_path)
            # Restore with overwrite -> frame 2 must still exist!
            res_ov = backup_restore.restore_backup(exp_res['backup_uuid'], zip_path=single_zip, options={'conflict_policy': 'overwrite'})
            self.assertTrue(res_ov.get('success'), res_ov)
            self.assertTrue(os.path.exists(f2_path))
        finally:
            if single_zip and os.path.exists(single_zip):
                os.remove(single_zip)

        # 5. yolo_obb obj.obb meta fallback & empty error
        from annotation_model import AnnotationData, AnnotationObject
        from exporters.obb.yolo_obb import YoloObbExporter
        tmp_obb_dir = tempfile.mkdtemp()
        try:
            obb_obj = AnnotationObject(
                id='obb1', type='obb', label='car',
                obb={'cx': 50.0, 'cy': 50.0, 'w': 40.0, 'h': 20.0, 'angle_deg': 15.0}
            )
            f0_path = file_storage.get_frame_path(vu, 0)
            YoloObbExporter().export(
                tmp_obb_dir,
                [{'video_uuid': vu, 'frame_number': 0, 'frame_path': f0_path, 'width': 100, 'height': 100, 'annotations': AnnotationData(objects=[obb_obj])}],
                ['car'], eval_percent=0, test_percent=0
            )
            lbl_files = [f for f in os.listdir(os.path.join(tmp_obb_dir, 'labels', 'train')) if f.endswith('.txt')]
            self.assertEqual(len(lbl_files), 1)
            with open(os.path.join(tmp_obb_dir, 'labels', 'train', lbl_files[0]), 'r', encoding='utf-8') as f:
                self.assertTrue(len(f.read().strip().split()) >= 9)
            with self.assertRaises(ValueError):
                YoloObbExporter().export(
                    tmp_obb_dir,
                    [{'video_uuid': vu, 'frame_number': 0, 'frame_path': f0_path, 'width': 100, 'height': 100, 'annotations': AnnotationData(objects=[])}],
                    ['car'], eval_percent=0, test_percent=0
                )
        finally:
            shutil.rmtree(tmp_obb_dir, ignore_errors=True)

        # 6. Behavioral Node vm test: dismissConflict refetch in-flight edit & error preserve local edits
        out_dismiss = self._run_node_core_script("""
let resolveFetch;
sandbox.fetch = () => new Promise(res => { resolveFetch = res; });
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
const st = core._getFrameState(0);
st.loaded = true;
st.version = 1;
st.status = 'conflict';
st.conflictSnapshot = { annotationsJson: JSON.stringify({ objects: [{ id: 'c1', type: 'bbox', label: 'car', bbox: [0,0,10,10] }], classifications: [] }) };
core.annotations = { objects: [{ id: 'old', type: 'bbox', label: 'car', bbox: [1,1,5,5] }], classifications: [] };
core._loadedAnnotationsJson = JSON.stringify(core.annotations);

core.dismissConflict(0); // sets st.loaded = false and starts fetchAnnotations()
// Simulate user making an in-memory edit WHILE dismissConflict refetch is in flight
core.annotations.objects.push({ id: 'inflight_edit', type: 'bbox', label: 'car', bbox: [2,2,8,8] });
resolveFetch({
  ok: true, status: 200,
  json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } })
});
await new Promise(r => setTimeout(r, 20));
const keptInThen = core.annotations.objects.some(o => o.id === 'inflight_edit');
const loadedAfterThen = core._getFrameState(0).loaded;

// Edit again AFTER guard while status==='failed', then loadFrame(0) -> must NOT roll back newer edit!
core.annotations.objects.push({ id: 'post_guard_edit', type: 'bbox', label: 'car', bbox: [4,4,9,9] });
core.loadFrame(0);
await new Promise(r => setTimeout(r, 20));
const keptAfterReload = core.annotations.objects.some(o => o.id === 'post_guard_edit');

// Preserved edit must be immediately saveable (BEFORE any second fetch) and keep _preDismissVersion (1) for CAS
let savePosts = 0;
let sentExpectedVer = null;
let sentHasInflight = false;
sandbox.fetch = async (_url, opts) => {
  savePosts++;
  const body = JSON.parse((opts && opts.body) || '{}');
  sentExpectedVer = body.expected_version;
  sentHasInflight = String(body.annotations_json || '').includes('inflight_edit');
  return { ok: true, status: 200, json: async () => ({ success: true, version: 3 }) };
};
const saveRes = await core.saveAnnotations(false);
const saveableAfterThen = Boolean(saveRes && !saveRes.blocked && savePosts === 1 && sentHasInflight && sentExpectedVer === 1);

// Second fetchAnnotations (when clean after save) or while dirty must NOT overwrite
sandbox.fetch = async () => ({
  ok: true, status: 200,
  json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } })
});
await core.fetchAnnotations();
const keptAfterSecondFetch = core.annotations.objects.some(o => o.id === 'inflight_edit');

// Also test fetchAnnotations 500 error while in-memory edit was made in flight
let rejectOr500;
sandbox.fetch = () => new Promise(res => { rejectOr500 = res; });
st.status = 'conflict';
st.conflictSnapshot = { annotationsJson: JSON.stringify(core.annotations) };
core._loadedAnnotationsJson = JSON.stringify(core.annotations);
core.dismissConflict(0);
core.annotations.objects.push({ id: 'err_edit', type: 'bbox', label: 'car', bbox: [3,3,9,9] });
rejectOr500({ ok: false, status: 500, json: async () => ({ success: false, message: 'boom' }) });
await new Promise(r => setTimeout(r, 20));
const keptInCatch = core.annotations.objects.some(o => o.id === 'err_edit');
const loadedAfterCatch = core._getFrameState(0).loaded;
console.log(JSON.stringify({ keptInThen, loadedAfterThen, keptAfterReload, keptAfterSecondFetch, saveableAfterThen, keptInCatch, loadedAfterCatch }));
""")
        self.assertTrue(out_dismiss['keptInThen'], out_dismiss)
        self.assertTrue(out_dismiss['loadedAfterThen'], out_dismiss)
        self.assertTrue(out_dismiss['keptAfterReload'], out_dismiss)
        self.assertTrue(out_dismiss['keptAfterSecondFetch'], out_dismiss)
        self.assertTrue(out_dismiss['saveableAfterThen'], out_dismiss)
        self.assertTrue(out_dismiss['keptInCatch'], out_dismiss)
        self.assertTrue(out_dismiss['loadedAfterCatch'], out_dismiss)

    def test_816ea41_residuals_resync_unregistered_dota_folder_types(self):
        vu = self._mk_video(frames=2, annotation_type='detection')
        database.add_class_label('car', video_uuid=vu)

        # 1. annotator saves unregistered class -> NOT in class_labels AND NOT in frame_labels, and survives force_resync
        r_save = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {
                'objects': [
                    {'id': 'o_reg', 'type': 'bbox', 'label': 'car', 'bbox': [5, 5, 25, 25]},
                    {'id': 'o_unreg', 'type': 'bbox', 'label': 'sneaky_restart', 'bbox': [30, 30, 60, 60]},
                ],
                'classifications': []
            },
        }, role='annotator')
        self.assertEqual(r_save.status_code, 200)
        database.force_resync_all_dataset_labels()
        self.assertNotIn('sneaky_restart', database.get_all_class_labels(video_uuid=vu))
        self.assertNotIn('sneaky_restart', database.get_all_class_labels())
        with database.engine.connect() as conn:
            fl = {r[0] for r in conn.execute(database.text(
                "SELECT fl.label_name FROM frame_labels fl JOIN video_frames vf ON fl.frame_id = vf.frame_id WHERE vf.video_uuid = :u"
            ), {'u': vu})}
        self.assertIn('car', fl)
        self.assertNotIn('sneaky_restart', fl)

        # 2. batchTagClusterImages & z2yy_batch_tag_cluster reject unregistered class -> 400
        r_bt_http = self._post('/api/batchTagClusterImages', {
            'tag_name': 'bogus_tag_xyz',
            'target_images': [{'video_uuid': vu, 'frame_number': 1, 'expected_version': 1}],
        }, role='annotator')
        self.assertEqual(r_bt_http.status_code, 400)
        r_bt_agent = self._exec_agent('annotator', 'z2yy_batch_tag_cluster', {
            'video_uuid': vu, 'class_name': 'bogus_tag_xyz', 'frame_numbers': [1], 'expected_version': 1,
        })
        self.assertEqual(r_bt_agent.status_code, 400)

        # 3. deleteClass / addClass empty string video_uuid -> 400; convert frame_number='x' -> 400; createDataset desc=123 -> 400
        self.assertEqual(self._post('/deleteClass', {'label_name': 'car', 'video_uuid': ''}, role='admin').status_code, 400)
        self.assertEqual(self._post('/addClass', {'label_name': 'truck', 'video_uuid': ''}, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/convertAnnotationShape', {
            'video_uuid': vu, 'frame_number': 'x', 'object_id': 'o_reg', 'target_shape': 'polygon', 'expected_version': 2,
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/createDataset', {
            'description': 123, 'video_uuids': [vu],
        }, role='admin').status_code, 400)

        # 4. malformed annotations_json ('{not json', '[1,2]', '"hello"') triggers export_warnings in create_dataset_task
        from PIL import Image
        Image.new('RGB', (100, 100), color=(10, 20, 30)).save(file_storage.get_frame_path(vu, 0))
        with database.engine.begin() as conn:
            conn.execute(database.text(
                "UPDATE video_frames SET annotations_json = :aj WHERE video_uuid = :u AND frame_number = 1"
            ), {'u': vu, 'aj': '{not json'})
        ds_uuid = database.create_dataset_entry(unique_desc('bad_json_warn'), [vu], 0, export_format='yolo_v8_detect')
        self.created_datasets.append(ds_uuid)
        background_tasks.create_dataset_task(ds_uuid, [vu], 0.0, 0.0, export_format='yolo_v8_detect')
        ds = database.get_dataset_entity(ds_uuid)
        self.assertEqual(ds['status'], 'READY')
        self.assertIn('malformed', (ds.get('status_message') or '').lower())

        # 5. folder_classification missing-media warning & dota meta-only OBB conversion
        from annotation_model import AnnotationData, AnnotationObject
        from exporters.classification.folder_class import FolderClassificationExporter
        tmp_dir = tempfile.mkdtemp()
        try:
            fexp = FolderClassificationExporter()
            fexp.export(
                tmp_dir,
                [{'video_uuid': vu, 'frame_number': 99, 'annotations': AnnotationData(classifications=['car'])}],
                ['car'], eval_percent=0, test_percent=0
            )
            self.assertTrue(getattr(fexp, 'last_warnings', []), 'Expected missing-media warning from FolderClassificationExporter')
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        from formats.datumaro_bridge import annotation_object_to_datumaro
        obb_meta_only = AnnotationObject(
            id='obb_m', type='obb', label='car',
            obb={'cx': 50.0, 'cy': 50.0, 'w': 40.0, 'h': 20.0, 'angle_deg': 15.0}
        )
        dm_shape = annotation_object_to_datumaro(obb_meta_only, 0, annotation_type='obb')
        self.assertIsNotNone(dm_shape)

    def test_a3a1277_migrate_db_no_register_and_dota_partial_obb_and_types(self):
        vu = self._mk_video(frames=2, annotation_type='obb')
        database.add_class_label('car', video_uuid=vu)

        # 1. annotator plants valid bbox with unregistered class (assert 200), then migrate_db() + force_resync() run
        r_plant = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {
                'objects': [
                    {'id': 'o1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 30, 30]},
                    {'id': 'o2', 'type': 'bbox', 'label': 'restart_sneak', 'bbox': [40, 40, 70, 70]},
                ],
                'classifications': []
            },
        }, role='annotator')
        self.assertEqual(r_plant.status_code, 200, r_plant.get_data(as_text=True))
        database.migrate_db()
        database.force_resync_all_dataset_labels()
        self.assertNotIn('restart_sneak', database.get_all_class_labels(video_uuid=vu))
        self.assertNotIn('restart_sneak', database.get_all_class_labels())
        with database.engine.begin() as conn:
            conn.execute(database.text("UPDATE users SET must_change_password = 0 WHERE username IN ('admin', 'annotator')"))

        # 1b. zero-reg admin-touch laundering blocked: video with 0 registered classes, annotator plants + admin zOrders -> export STILL drops it
        vu_zero = self._mk_video(frames=1, annotation_type='detection')
        r_zsave = self._post('/saveFrameAnnotations', {
            'video_uuid': vu_zero, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'z1', 'type': 'bbox', 'label': 'zero_launder', 'bbox': [10, 10, 30, 30]}], 'classifications': []},
        }, role='annotator')
        self.assertEqual(r_zsave.status_code, 200)
        r_zord = self._post('/api/annotations/zOrder', {
            'video_uuid': vu_zero, 'frame_number': 0, 'object_id': 'z1', 'action': 'front', 'expected_version': 2,
        }, role='admin')
        self.assertEqual(r_zord.status_code, 200)
        ds_z = database.create_dataset_entry(unique_desc('zero_launder_ds'), [vu_zero], 0, export_format='yolo_v8_detect')
        self.created_datasets.append(ds_z)
        background_tasks.create_dataset_task(ds_z, [vu_zero], 0.0, 0.0, export_format='yolo_v8_detect')
        ds_z_ent = database.get_dataset_entity(ds_z)
        self.assertEqual(ds_z_ent['status'], 'READY')
        self.assertEqual(json.loads(ds_z_ent['sorted_label_list'] or '[]'), [])

        # 2. per-video apply_class_to_videos & batchTagClusterImages & agent batch_tag_cluster reject class registered only on another video
        vu2 = self._mk_video(frames=1, annotation_type='detection')
        database.add_class_label('only_vu2', video_uuid=vu2)
        r_apply = self._post('/api/apply_class_to_videos', {
            'video_uuids': [vu], 'class_name': 'only_vu2',
        }, role='admin')
        self.assertEqual(r_apply.status_code, 400)
        r_apply_list = self._post('/api/apply_class_to_videos', {
            'video_uuids': [vu], 'class_name': ['car'],
        }, role='admin')
        self.assertEqual(r_apply_list.status_code, 400)
        self.assertEqual(self._post('/api/batchTagClusterImages', {
            'tag_name': 'only_vu2',
            'target_images': [{'video_uuid': vu, 'frame_number': 1, 'expected_version': 1}],
        }, role='annotator').status_code, 400)
        self.assertEqual(self._exec_agent('annotator', 'z2yy_batch_tag_cluster', {
            'video_uuid': vu, 'class_name': 'only_vu2', 'frame_numbers': [0], 'expected_version': 2,
        }).status_code, 400)
        # admin interpolate_bboxes auto-registers class
        vu_interp = self._mk_video(frames=3, annotation_type='detection')
        r_adm_interp = self._post('/api/interpolateBboxes', {
            'video_uuid': vu_interp, 'object_id': 'oi1', 'expected_version': 1,
            'start_frame': {'frame_number': 0, 'bbox': {'x1': 0, 'y1': 0, 'x2': 20, 'y2': 20, 'label': 'adm_interp_cls'}},
            'end_frame': {'frame_number': 2, 'bbox': {'x1': 20, 'y1': 20, 'x2': 40, 'y2': 40, 'label': 'adm_interp_cls'}},
        }, role='admin')
        self.assertEqual(r_adm_interp.status_code, 200)
        self.assertIn('adm_interp_cls', database.get_all_class_labels(video_uuid=vu_interp))

        # 2b. collateral laundering blocked: annotator plants unregistered class, admin adds 'car' on same frame -> planted class is NOT auto-registered
        vu_col = self._mk_video(frames=1, annotation_type='detection')
        self.assertEqual(self._post('/saveFrameAnnotations', {
            'video_uuid': vu_col, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'p1', 'type': 'bbox', 'label': 'planted_col', 'bbox': [5, 5, 25, 25]}], 'classifications': []},
        }, role='annotator').status_code, 200)
        self.assertEqual(self._post('/saveFrameAnnotations', {
            'video_uuid': vu_col, 'frame_number': 0, 'expected_version': 2,
            'annotations_json': {'objects': [
                {'id': 'p1', 'type': 'bbox', 'label': 'planted_col', 'bbox': [5, 5, 25, 25]},
                {'id': 'a1', 'type': 'bbox', 'label': 'car', 'bbox': [30, 30, 60, 60]},
            ], 'classifications': []},
        }, role='admin').status_code, 200)
        col_labels = database.get_all_class_labels(video_uuid=vu_col)
        self.assertIn('car', col_labels)
        self.assertNotIn('planted_col', col_labels)

        # 2c. previousMines recovery via restoreConflictEdits(0, 0) in annotation_core.js
        out_pm = self._run_node_core_script("""
let postIdx = 0;
sandbox.fetch = async (url) => {
  if (url.includes('getFrameAnnotations')) {
    return { ok: true, status: 200, json: async () => ({ success: true, version: postIdx + 1, annotations: { objects: [], classifications: [] } }) };
  }
  postIdx++;
  return { ok: false, status: 409, json: async () => ({ conflict: true, current_version: postIdx + 1, last_modified_by: 'other' }) };
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
const st = core._getFrameState(0);
st.loaded = true; st.version = 1; core._canvasFrame = 0;
core.annotations = { objects: [{ id: 'mine1', type: 'bbox', label: 'car', bbox: [1,1,5,5] }], classifications: [] };
await core.saveAnnotations(false);
st.loaded = true; st.version = 2; core._canvasFrame = 0;
core.annotations = { objects: [{ id: 'mine2', type: 'bbox', label: 'car', bbox: [2,2,6,6] }], classifications: [] };
await core.saveAnnotations(false);
const hist = core.getConflictHistory(0);
const invalidIdxRes = await core.restoreConflictEdits(0, 99);
let restoreCalls = 0;
let restorePostedIds = [];
sandbox.fetch = async (_url, opts) => {
  restoreCalls++;
  if (restoreCalls === 1) {
    return { ok: false, status: 500, json: async () => ({ success: false, message: 'boom' }) };
  }
  const body = JSON.parse((opts && opts.body) || '{}');
  const parsed = JSON.parse(body.annotations_json || '{}');
  restorePostedIds = (parsed.objects || []).map(o => o.id);
  return { ok: true, status: 200, json: async () => ({ success: true, version: 4 }) };
};
await core.restoreConflictEdits(0, 0); // hits 500
const retryRes = await core.restoreConflictEdits(0, 0); // retry after 500 MUST NOT deadlock and MUST POST mine1!
console.log(JSON.stringify({
  histLen: hist.length,
  invalidReason: invalidIdxRes && invalidIdxRes.reason,
  retryBlocked: Boolean(retryRes && retryRes.blocked),
  restoredIds: core.annotations.objects.map(o => o.id),
  restorePostedIds,
}));
""")
        self.assertEqual(out_pm['histLen'], 1, out_pm)
        self.assertEqual(out_pm['invalidReason'], 'invalid_history_index', out_pm)
        self.assertFalse(out_pm['retryBlocked'], out_pm)
        self.assertEqual(out_pm['restoredIds'], ['mine1'], out_pm)
        self.assertEqual(out_pm['restorePostedIds'], ['mine1'], out_pm)

        # 2d. interpolation laundering blocked: annotator plants unregistered track on endpoints, admin interpolates across -> NOT auto-registered
        vu_il = self._mk_video(frames=3, annotation_type='detection')
        self.assertEqual(self._post('/saveFrameAnnotations', {
            'video_uuid': vu_il, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'tr1', 'type': 'bbox', 'label': 'unreg_track', 'bbox': [0, 0, 20, 20]}], 'classifications': []},
        }, role='annotator').status_code, 200)
        self.assertEqual(self._post('/saveFrameAnnotations', {
            'video_uuid': vu_il, 'frame_number': 2, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'tr1', 'type': 'bbox', 'label': 'unreg_track', 'bbox': [20, 20, 40, 40]}], 'classifications': []},
        }, role='annotator').status_code, 200)
        self.assertEqual(self._post('/api/interpolateTrackGaps', {
            'video_uuid': vu_il, 'object_id': 'tr1', 'expected_version': 1,
        }, role='admin').status_code, 200)
        self.assertNotIn('unreg_track', database.get_all_class_labels(video_uuid=vu_il))
        self.assertEqual(self._post('/api/interpolateBboxes', {
            'video_uuid': vu, 'object_id': 'o1',
            'start_frame': {'frame_number': 0, 'bbox': {'x1': 'x', 'y1': 0, 'x2': 10, 'y2': 10, 'label': 'car'}},
            'end_frame': {'frame_number': 1, 'bbox': {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10, 'label': 'car'}},
        }, role='admin').status_code, 400)

        # 3. remaining 400 type guards & empty video_uuid on keypoint/attribute schemas
        self.assertEqual(self._post('/api/annotations/zOrder', {
            'video_uuid': vu, 'frame_number': 'x', 'object_id': 'o1', 'expected_version': 2,
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/interpolateBboxes', {
            'video_uuid': vu, 'object_id': 'o1',
            'start_frame': {'frame_number': 'x', 'bbox': {}}, 'end_frame': {'frame_number': 1, 'bbox': {}},
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/interpolatePoseKeypoints', {
            'video_uuid': vu, 'start_frame_number': 'x', 'end_frame_number': 1,
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/interpolateTrackGaps', {
            'video_uuid': vu, 'start_frame': 'x',
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/saveClassKeypointSchema', {
            'label': 'car', 'schema': {'keypoints': ['nose'], 'skeleton': []}, 'video_uuid': '',
        }, role='admin').status_code, 400)
        self.assertEqual(self._post('/api/classes/attributes', {
            'label_name': 'car', 'schema': [], 'video_uuid': '',
        }, role='admin').status_code, 400)

        # 4. dota & yolo_obb: malformed corners do NOT crash whole export; corners meta works
        from annotation_model import AnnotationData, AnnotationObject
        from exporters.obb.yolo_obb import YoloObbExporter
        from formats.datumaro_bridge import annotation_object_to_datumaro, DatumaroExporter
        self.assertIsNone(annotation_object_to_datumaro(AnnotationObject(id='bad', type='obb', label='car'), 0, 'obb'))
        self.assertIsNone(annotation_object_to_datumaro(
            AnnotationObject(id='bad_c', type='obb', label='car', obb={'corners': [[10], [20, 20], [30, 30], [40, 40]]}),
            0, 'obb'
        ))
        self.assertIsNotNone(annotation_object_to_datumaro(
            AnnotationObject(id='corners', type='obb', label='car', obb={'corners': [[10,10],[30,10],[30,20],[10,20]]}),
            0, 'obb'
        ))
        from PIL import Image
        Image.new('RGB', (100, 100), color=(20, 30, 40)).save(file_storage.get_frame_path(vu, 0))
        dota_dir = tempfile.mkdtemp()
        yobb_dir = tempfile.mkdtemp()
        try:
            exp = DatumaroExporter('dota', 'DOTA', 'dota')
            exp.export(dota_dir, [{
                'video_uuid': vu, 'frame_number': 0, 'width': 100, 'height': 100,
                'annotations': AnnotationData(objects=[
                    AnnotationObject(id='bad_partial', type='obb', label='car', obb={'cx': 10, 'cy': 10}),
                    AnnotationObject(id='bad_corners', type='obb', label='car', obb={'corners': [['x', 10], [20, 20], [30, 30], [40, 40]]}),
                    AnnotationObject(id='good_obb', type='obb', label='car', obb={'cx': 50, 'cy': 50, 'w': 30, 'h': 20, 'angle_deg': 15}),
                ]),
            }], ['car'], eval_percent=0, test_percent=0)
            self.assertTrue(any('incomplete' in w.lower() for w in exp.last_warnings), exp.last_warnings)

            yexp = YoloObbExporter()
            yexp.export(yobb_dir, [{
                'video_uuid': vu, 'frame_number': 0, 'width': 100, 'height': 100,
                'annotations': AnnotationData(objects=[
                    AnnotationObject(id='bad_corners', type='obb', label='car', obb={'corners': [[10], [20, 20], [30, 30], [40, 40]]}),
                    AnnotationObject(id='good_obb', type='obb', label='car', obb={'cx': 50, 'cy': 50, 'w': 30, 'h': 20, 'angle_deg': 15}),
                ]),
            }], ['car'], eval_percent=0, test_percent=0)
            self.assertTrue(any('incomplete' in w.lower() for w in yexp.last_warnings), yexp.last_warnings)
        finally:
            shutil.rmtree(dota_dir, ignore_errors=True)
            shutil.rmtree(yobb_dir, ignore_errors=True)

    def test_frontend_conflict_select_p10_blocked_replay_and_save_dedup(self):
        out = self._run_node_core_script("""
const tick = async (n = 8) => { for (let i = 0; i < n; i++) await new Promise(r => setTimeout(r, 0)); };
const ann = id => ({ objects: [{ id, type: 'bbox', label: 'car', bbox: [1,1,2,2] }], classifications: [] });
let posts = []; let ver = 5;
sandbox.fetch = async (url, opts) => {
  const body = JSON.parse(opts.body); posts.push(body); ver += 1;
  return { ok: true, status: 200, json: async () => ({ success: true, version: ver }) };
};
const postIds = () => posts.map(p => JSON.parse(p.annotations_json).objects.map(o => o.id).join(','));
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
const setupConflict = (latestId, histIds) => {
  const st = core._getFrameState(0);
  st.loaded = true; st.version = ver; st.status = 'conflict'; core.currentFrame = 0; core._canvasFrame = 0;
  core.annotations = ann('srv');
  st.conflictSnapshot = { frameNumber: 0, annotationsJson: JSON.stringify(ann(latestId)), editGen: 3, serverVersion: ver, lastModifiedBy: 'bob',
    previousMines: histIds.map((id, i) => ({ annotationsJson: JSON.stringify(ann(id)), editGen: i + 1, serverVersion: 3 + i, lastModifiedBy: 'bob' })) };
  core._updateConflictUI();
  return st;
};
const clickRestore = () => {
  const sel = sandbox.__elements['conflict-history-select'];
  return core.restoreConflictEdits(core.currentFrame, (sel && sel.value !== '') ? parseInt(sel.value, 10) : null);
};
// Re-render preserves selection; restore POSTs the selected older mine.
setupConflict('mine2', ['mine1']);
const sel = sandbox.__elements['conflict-history-select'];
sel.value = '0';
core._updateConflictUI();
const selAfterRerender = sel.value;
await clickRestore();
// Next conflict without history: hidden select must not keep stale value.
setupConflict('mine3', []);
const selHiddenValue = sel.value;
await clickRestore();
const postsAfterSelect = postIds();
// Invalid historyIndex: toast, zero POST.
setupConflict('mine2', ['mine1']);
sandbox.__toasts.length = 0;
const invalidRes = await core.restoreConflictEdits(0, 99);
const invalidToast = sandbox.__toasts.some(t => /invalid/i.test(t));
// P10: new edit synced via saveStateToHistory after failed restore is not swallowed.
const st = setupConflict('mine', []);
st.status = 'failed';
st.dirtySnapshot = { frameNumber: 0, annotationsJson: JSON.stringify(ann('mine')), editGen: st.editGen, expectedVersion: ver, fromConflictResolution: true };
core.annotations = ann('newEdit');
core.saveStateToHistory();
const postsBeforeP10 = posts.length;
const p10Res = await core.restoreConflictEdits(0);
const p10Canvas = core.annotations.objects.map(o => o.id);
// Blocked first-frame edit replays after load; duplicate saves dedup.
posts = []; ver = 1;
let releaseGet = null;
sandbox.fetch = (url, opts) => {
  if (url.startsWith('/getFrameAnnotations')) {
    return new Promise(res => { releaseGet = () => res({ ok: true, status: 200, json: async () => ({ success: true, version: 1, annotations: ann('a') }) }); });
  }
  const body = JSON.parse(opts.body); posts.push(body); ver += 1;
  return Promise.resolve({ ok: true, status: 200, json: async () => ({ success: true, version: ver }) });
};
const core2 = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core2.loadFrame(0); await tick(2);
core2.annotations = ann('x');
const blocked = await core2.saveAnnotations(false);
releaseGet(); await tick(12);
await core2.saveAnnotations(false); await core2.saveAnnotations(false);
core2.annotations = ann('y');
const p1 = core2.saveAnnotations(false); const p2 = core2.saveAnnotations(false);
await Promise.all([p1, p2]); await tick(4);
console.log(JSON.stringify({
  selAfterRerender, selHiddenValue, postsAfterSelect,
  invalidReason: invalidRes && invalidRes.reason, invalidToast,
  p10Blocked: Boolean(p10Res && p10Res.blocked), p10Canvas,
  p10Posts: postsBeforeP10,
  blockedReason: blocked && blocked.reason,
  replayPosts: postIds(),
  replayExpected: posts.length ? posts[0].expected_version : null
}));
""")
        self.assertEqual(out['selAfterRerender'], '0', out)
        self.assertEqual(out['selHiddenValue'], '', out)
        self.assertEqual(out['postsAfterSelect'], ['mine1', 'mine3'], out)
        self.assertEqual(out['invalidReason'], 'invalid_history_index', out)
        self.assertTrue(out['invalidToast'], out)
        self.assertTrue(out['p10Blocked'], out)
        self.assertEqual(out['p10Canvas'], ['newEdit'], out)
        self.assertEqual(out['blockedReason'], 'frame_not_loaded', out)
        self.assertEqual(out['replayPosts'], ['x', 'y'], out)
        self.assertEqual(out['replayExpected'], 1, out)
