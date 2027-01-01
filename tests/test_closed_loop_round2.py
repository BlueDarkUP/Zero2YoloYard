"""Closed-loop round 2 residuals (2027-01-01 round-1 report):

1. settings unknown-key nested non-finite / list / __proto__ / null must not
   be persisted as illegal JSON; a pre-existing bad settings.json self-heals.
2. 409 reload-window replay must not silently discard the conflict mine.
3. annotator/reviewer unregistered labels warn on every entry point.
4. dedupe in conflict state must not fake success.
5. dismiss-window edits must toast (kept, needs manual save).
6. GET /api/tasks/{bogus}/history -> 404.
7. historyIndex strings are strict; whitespace/corrupt planted labels do
   not bypass the interpolation skip scan.
"""
import json
import os
import subprocess
import unittest

import app as app_module
import auth_tokens
import config
import database
import settings_manager
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


def _strict_loads(text):
    def _bad(x):
        raise ValueError(f'non-strict JSON constant {x}')
    return json.loads(text, parse_constant=_bad)


class TestClosedLoopRound2(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        self.tokens = {}
        for role in ('admin', 'reviewer', 'annotator'):
            user = database.get_user_with_hash_by_username(role)
            self.tokens[role] = auth_tokens.generate_auth_token(user, config.STORAGE_DIR)
        self.app = app_module.app
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()
        with open(settings_manager.SETTINGS_FILE, 'rb') as fh:
            self._settings_backup = fh.read()

    def tearDown(self):
        with open(settings_manager.SETTINGS_FILE, 'wb') as fh:
            fh.write(self._settings_backup)
        for vu in self.created_videos:
            cleanup_video(vu)

    def _headers(self, role='admin'):
        return {'Authorization': f'Bearer {self.tokens[role]}', 'Content-Type': 'application/json'}

    def _post(self, path, payload, role='admin'):
        return self.client.post(path, data=json.dumps(payload), headers=self._headers(role))

    def _post_raw(self, path, raw, role='admin'):
        return self.client.post(path, data=raw, headers=self._headers(role))

    def _get(self, path, role='admin'):
        return self.client.get(path, headers=self._headers(role))

    def _mk_video(self, frames=5):
        vu = create_frame_project(unique_desc('fix2'), frames=frames, annotation_type='detection', with_media=True)
        self.created_videos.append(vu)
        return vu

    def _exec_agent(self, role, tool, arguments):
        return self._post('/api/agent/execute', {'tool': tool, 'arguments': arguments}, role=role)

    @staticmethod
    def _result(resp):
        body = resp.get_json() or {}
        return body.get('result') if isinstance(body.get('result'), dict) else body

    # ---------------------------------------------------------- 1. settings
    def test_settings_unknown_nested_dangerous_rejected(self):
        bad_raw = [
            '{"evil_nested": {"x": 1e999}}',
            '{"evil_list": [1e999]}',
            '{"evil_list": [1, 2]}',
            '{"evil_dict": {"x": 1}}',
            '{"evil_null": null}',
            '{"__proto__": {"polluted": true}}',
            '{"__proto__": "x"}',
            '{"constructor": "x"}',
            '{"prototype": "x"}',
            # class_colors keys are class names: __proto__ allowed (round 3)
            '{"max_workers": 1e999}',
        ]
        for raw in bad_raw:
            r = self._post_raw('/api/settings', raw)
            self.assertEqual(r.status_code, 400, f'{raw} -> {r.status_code} {r.get_data(as_text=True)[:200]}')
            self.assertFalse((r.get_json() or {}).get('success'))
        # agent update/import same gate
        for tool, args in (
            ('z2yy_update_settings', {'settings': {'evil_nested': {'x': float('inf')}}}),
            ('z2yy_import_settings', {'settings': {'__proto__': 'x'}}),
            ('z2yy_update_settings', {'settings': {'evil_null': None}}),
        ):
            r = self._exec_agent('admin', tool, args)
            self.assertEqual(r.status_code, 400, f'{tool} {args} -> {r.status_code} {r.get_data(as_text=True)[:200]}')
        # nothing landed; GET is strict JSON
        r = self._get('/api/settings')
        self.assertEqual(r.status_code, 200)
        settings = _strict_loads(r.get_data(as_text=True))['settings']
        for k in ('evil_nested', 'evil_list', 'evil_dict', 'evil_null', '__proto__', 'constructor', 'prototype'):
            self.assertNotIn(k, settings)
        with open(settings_manager.SETTINGS_FILE, encoding='utf-8') as fh:
            _strict_loads(fh.read())
        # unknown scalar custom key still allowed (existing feature)
        key = unique_desc('custom_scalar')
        r = self._post('/api/settings', {key: 'v1'})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(settings_manager.load_settings().get(key), 'v1')

    def test_settings_bad_existing_file_self_heals(self):
        bad = (
            '{"max_workers": 4, "sam_box_padding": Infinity, '
            '"evil_nested": {"x": Infinity}, "evil_list": [NaN], '
            '"evil_null": null, "__proto__": {"polluted": true}, '
            '"class_colors": {"__proto__": "#fff", "cat": "#123456"}}'
        )
        with open(settings_manager.SETTINGS_FILE, 'w', encoding='utf-8') as fh:
            fh.write(bad)
        loaded = settings_manager.load_settings()
        json.dumps(loaded, allow_nan=False)  # must be strict-JSON safe
        for k in ('evil_nested', 'evil_list', 'evil_null', '__proto__'):
            self.assertNotIn(k, loaded)
        # round 3: class_colors __proto__ is a legitimate class name, kept
        self.assertEqual((loaded.get('class_colors') or {}).get('__proto__'), '#fff')
        self.assertEqual((loaded.get('class_colors') or {}).get('cat'), '#123456')
        # GET never emits illegal JSON
        r = self._get('/api/settings')
        self.assertEqual(r.status_code, 200)
        _strict_loads(r.get_data(as_text=True))
        # file itself healed to strict JSON
        with open(settings_manager.SETTINGS_FILE, encoding='utf-8') as fh:
            _strict_loads(fh.read())
        # a following valid update still works and stays strict
        r = self._post('/api/settings', {'max_workers': 5})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        with open(settings_manager.SETTINGS_FILE, encoding='utf-8') as fh:
            self.assertEqual(_strict_loads(fh.read())['max_workers'], 5)

    # ------------------------------------------------- 3. non-admin warning
    def test_non_admin_unregistered_label_warns_all_entries(self):
        vu = self._mk_video(frames=6)
        cases = []
        # HTTP save annotator (object label) + reviewer (classification)
        lbl = unique_desc('ann_unreg')
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'o1', 'type': 'bbox', 'label': lbl, 'bbox': [1, 1, 9, 9]}], 'classifications': []},
        }, role='annotator')
        cases.append(('http save annotator', r, lbl))
        lbl = unique_desc('rev_unreg')
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 1, 'expected_version': 1,
            'annotations_json': {'objects': [], 'classifications': [lbl]},
        }, role='reviewer')
        cases.append(('http save reviewer cls', r, lbl))
        # bboxes_text annotator
        lbl = unique_desc('bt_unreg')
        r = self._post('/storeVideoFrameBboxesText', {
            'video_uuid': vu, 'frame_number': 2, 'expected_version': 1,
            'bboxes_text': f'1,1,9,9,{lbl}',
        }, role='annotator')
        cases.append(('bboxes_text annotator', r, lbl))
        # agent save annotator
        lbl = unique_desc('agent_unreg')
        r = self._exec_agent('annotator', 'z2yy_save_frame_annotations', {
            'video_uuid': vu, 'frame_number': 3, 'expected_version': 1,
            'annotations': {'objects': [{'id': 'o3', 'type': 'bbox', 'label': lbl, 'bbox': [1, 1, 9, 9]}], 'classifications': []},
        })
        cases.append(('agent save annotator', r, lbl))
        # agent add object annotator
        lbl = unique_desc('add_unreg')
        r = self._exec_agent('annotator', 'z2yy_add_annotation_object', {
            'video_uuid': vu, 'frame_number': 4, 'expected_version': 1,
            'type': 'bbox', 'label': lbl, 'bbox': [1, 1, 9, 9],
        })
        cases.append(('agent add annotator', r, lbl))
        # agent set classifications reviewer
        lbl = unique_desc('setcls_unreg')
        r = self._exec_agent('reviewer', 'z2yy_set_frame_classifications', {
            'video_uuid': vu, 'frame_number': 5, 'expected_version': 1,
            'classifications': [lbl],
        })
        cases.append(('agent setcls reviewer', r, lbl))

        for name, resp, label in cases:
            self.assertEqual(resp.status_code, 200, f'{name}: {resp.get_data(as_text=True)[:300]}')
            body = self._result(resp)
            self.assertIn(label, body.get('skipped_unregistered_classes') or [], f'{name}: {body}')
            self.assertTrue(any(label in w for w in (body.get('warnings') or [])), f'{name}: {body}')
            self.assertNotIn(label, database.get_all_class_labels(video_uuid=vu), name)

    # ------------------------------------------------------- 6. task history
    def test_task_history_bogus_404_real_200(self):
        for path in ('/api/tasks/bogus-task-xyz/history', '/api/tasks/bogus-task-xyz/review_history'):
            r = self._get(path)
            self.assertEqual(r.status_code, 404, f'{path} -> {r.status_code} {r.get_data(as_text=True)[:200]}')
            self.assertFalse((r.get_json() or {}).get('success', False))
        vu = self._mk_video(frames=2)
        task_uuid = database.create_annotation_task(vu, 'annotator', unique_desc('task'), 0, 1)
        r = self._get(f'/api/tasks/{task_uuid}/history')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertTrue(r.get_json().get('success'))
        self.assertIn('history', r.get_json())

    # ------------------------------------------- 7b. skip scan ws / corrupt
    def _interp_bboxes(self, vu, label):
        return self._post('/api/interpolateBboxes', {
            'video_uuid': vu, 'object_id': 'oi_ws', 'expected_version': 1,
            'start_frame': {'frame_number': 2, 'bbox': {'x1': 0, 'y1': 0, 'x2': 20, 'y2': 20, 'label': label}},
            'end_frame': {'frame_number': 4, 'bbox': {'x1': 20, 'y1': 20, 'x2': 40, 'y2': 40, 'label': label}},
        }, role='admin')

    def test_skip_scan_whitespace_variant_blocked(self):
        vu = self._mk_video(frames=5)
        label = unique_desc('ws_plant')
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'p1', 'type': 'bbox', 'label': label, 'bbox': [1, 1, 9, 9]}], 'classifications': []},
        }, role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        r = self._interp_bboxes(vu, f'  {label}  ')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        registered = database.get_all_class_labels(video_uuid=vu)
        self.assertNotIn(label, registered)
        self.assertFalse(any(x.strip() == label for x in registered), registered)
        body = self._result(r)
        self.assertTrue(any(label in w for w in (body.get('warnings') or [])), body)

    def test_skip_scan_corrupt_plant_blocked(self):
        vu = self._mk_video(frames=5)
        label = unique_desc('corrupt_plant')
        from sqlalchemy import text
        with database.engine.begin() as conn:
            conn.execute(
                text('UPDATE video_frames SET annotations_json = :aj WHERE video_uuid = :u AND frame_number = 0'),
                {'aj': '{"objects":[{"id":"p1","type":"bbox","label":"' + label + '"', 'u': vu},
            )
        r = self._interp_bboxes(vu, label)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertNotIn(label, database.get_all_class_labels(video_uuid=vu))
        body = self._result(r)
        self.assertTrue(any(label in w for w in (body.get('warnings') or [])), body)

    # ------------------------------------------------------- frontend (node)
    def _run_node_core_script(self, script_body):
        core_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', 'static', 'js', 'annotation', 'annotation_core.js'))
        full_js = f"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync({json.dumps(core_path)}, 'utf8');
const elements = {{}};
function makeEl(id) {{
  return {{
    id, style: {{ display: 'none' }}, textContent: '', innerHTML: '', value: '',
    width: 128, height: 96,
    parentElement: {{ addEventListener: () => {{}} }},
    getBoundingClientRect: () => ({{ left: 0, top: 0, width: 128, height: 96 }}),
    getContext: () => ({{ clearRect: () => {{}}, save: () => {{}}, restore: () => {{}}, translate: () => {{}}, scale: () => {{}}, drawImage: () => {{}}, beginPath: () => {{}}, rect: () => {{}}, stroke: () => {{}}, fill: () => {{}}, fillText: () => {{}}, measureText: () => ({{ width: 10 }}), setLineDash: () => {{}} }}),
    querySelector: () => null, querySelectorAll: () => [],
    appendChild: () => {{}},
    addEventListener: () => {{}}, classList: {{ add: () => {{}}, remove: () => {{}} }}
  }};
}}
const sandbox = {{
  console, setTimeout, clearTimeout, Promise, Set, Map, Array, Object, JSON, Math, Error, Number, Boolean, String, RegExp,
  AbortController: typeof AbortController !== 'undefined' ? AbortController : undefined,
  window: {{
    addEventListener: () => {{}},
    showToast: (m) => sandbox.__toasts.push(String(m)),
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
  alert: (m) => sandbox.__toasts.push(String(m)),
  fetch: async () => ({{ ok: true, status: 200, json: async () => ({{ success: true, version: 1 }}) }})
}};
vm.createContext(sandbox);
vm.runInContext(code + '\\nthis.AnnotationCore = AnnotationCore;', sandbox);
const tick = () => new Promise(r => setTimeout(r, 0));
(async () => {{
{script_body}
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run(['node', '-e', full_js], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_frontend_409_replay_discards_mine_with_toast(self):
        out = self._run_node_core_script("""
const posts = [];
let resolveGet = null;
let postCount = 0;
sandbox.fetch = (url, opts) => {
  if (url.includes('getFrameAnnotations')) {
    return new Promise(res => { resolveGet = () => res({ ok: true, status: 200,
      json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } }) }); });
  }
  postCount += 1;
  posts.push(JSON.parse(opts.body));
  if (postCount === 1) {
    return Promise.resolve({ ok: false, status: 409,
      json: async () => ({ conflict: true, current_version: 2, last_modified_by: 'other' }) });
  }
  return Promise.resolve({ ok: true, status: 200, json: async () => ({ success: true, version: 3 }) });
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
const st = core._getFrameState(0);
st.loaded = true; st.version = 1; core._canvasFrame = 0; st.status = 'clean';
core.annotations = { objects: [{ id: 'mine1', type: 'bbox', label: 'car', bbox: [1, 1, 5, 5] }], classifications: [] };
await core.saveAnnotations(false);   // 409 -> cs=mine1, reload GET pending
const csDuring = Boolean(core.getConflictSnapshot(0));
// edit during the 409 reload window: blocked, stashed for replay
core.annotations = { objects: [{ id: 'edit2', type: 'bbox', label: 'dog', bbox: [2, 2, 6, 6] }], classifications: [] };
await core.saveAnnotations(false);
sandbox.__toasts.length = 0;
resolveGet();
await tick(); await tick(); await tick();
console.log(JSON.stringify({
  csDuring,
  posts: posts.map(p => p.annotations_json),
  csAfter: Boolean(core.getConflictSnapshot(0)),
  toasts: sandbox.__toasts,
  status: st.status,
}));
""")
        self.assertTrue(out['csDuring'], out)
        self.assertEqual(len(out['posts']), 2, out)
        self.assertIn('edit2', out['posts'][1], out)
        self.assertFalse(out['csAfter'], out)
        self.assertTrue(
            any('discard' in t.lower() and 'preserved' in t.lower() for t in out['toasts']),
            f"mine discarded without discard toast: {out}")

    def test_frontend_dedupe_conflict_not_fake_success(self):
        out = self._run_node_core_script("""
let postCount = 0;
sandbox.fetch = async () => { postCount += 1;
  return { ok: true, status: 200, json: async () => ({ success: true, version: 3 }) }; };
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
const st = core._getFrameState(0);
const serverAnn = { objects: [], classifications: [] };
core.annotations = JSON.parse(JSON.stringify(serverAnn));
st.loaded = true; st.version = 2; core._canvasFrame = 0;
st.lastSavedJson = JSON.stringify(serverAnn);
st.status = 'conflict';
st.conflictSnapshot = { frameNumber: 0, annotationsJson: JSON.stringify({ objects: [{ id: 'm', type: 'bbox', label: 'car', bbox: [1,1,2,2] }], classifications: [] }),
  editGen: 1, serverVersion: 2, lastModifiedBy: 'other', previousMines: [] };
const res = await core.saveAnnotations(false);
const csKept = Boolean(core.getConflictSnapshot(0));
// clean dedupe still succeeds without POST
st.status = 'clean'; st.conflictSnapshot = null;
const res2 = await core.saveAnnotations(false);
console.log(JSON.stringify({ res, res2, postCount, csKept, toasts: sandbox.__toasts }));
""")
        self.assertFalse(out['res'].get('success'), out)
        self.assertTrue(out['res'].get('conflict'), out)
        self.assertTrue(out['csKept'], out)
        self.assertTrue(out['res2'].get('success'), out)
        self.assertEqual(out['postCount'], 0, out)

    def test_frontend_dismiss_window_edit_toasts_manual_save(self):
        out = self._run_node_core_script("""
let resolveGet = null;
sandbox.fetch = (url) => {
  if (url.includes('getFrameAnnotations')) {
    return new Promise(res => { resolveGet = () => res({ ok: true, status: 200,
      json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } }) }); });
  }
  return Promise.resolve({ ok: true, status: 200, json: async () => ({ success: true, version: 3 }) });
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
const st = core._getFrameState(0);
const mine = { objects: [{ id: 'mine1', type: 'bbox', label: 'car', bbox: [1, 1, 5, 5] }], classifications: [] };
core.annotations = JSON.parse(JSON.stringify(mine));
core._loadedAnnotationsJson = JSON.stringify(mine);
st.loaded = true; st.version = 2; core._canvasFrame = 0; st.status = 'conflict';
st.conflictSnapshot = { frameNumber: 0, annotationsJson: JSON.stringify(mine),
  editGen: 1, serverVersion: 2, lastModifiedBy: 'other', previousMines: [] };
core.dismissConflict(0);            // Keep Server -> refetch GET pending
core.annotations = { objects: [{ id: 'edit2', type: 'bbox', label: 'dog', bbox: [2, 2, 6, 6] }], classifications: [] };
await core.saveAnnotations(false);  // blocked during dismiss refetch
sandbox.__toasts.length = 0;
resolveGet();
await tick(); await tick(); await tick();
console.log(JSON.stringify({
  status: st.status,
  canvas: JSON.stringify(core.annotations),
  toasts: sandbox.__toasts,
}));
""")
        self.assertIn('edit2', out['canvas'], out)  # edit not lost
        self.assertTrue(
            any(('not saved' in t.lower() or 'manually' in t.lower() or 'press save' in t.lower())
                for t in out['toasts']),
            f"dismiss-window edit left without manual-save toast: {out}")

    def test_frontend_history_index_string_strict(self):
        out = self._run_node_core_script("""
let postCount = 0;
sandbox.fetch = async (url) => {
  if (url.includes('getFrameAnnotations')) {
    return { ok: true, status: 200, json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } }) };
  }
  postCount += 1;
  return { ok: true, status: 200, json: async () => ({ success: true, version: 3 }) };
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
const st = core._getFrameState(0);
st.loaded = true; st.version = 2; core._canvasFrame = 0; st.status = 'conflict';
const older = { annotationsJson: JSON.stringify({ objects: [{ id: 'old', type: 'bbox', label: 'car', bbox: [1,1,2,2] }], classifications: [] }),
  editGen: 1, serverVersion: 2, lastModifiedBy: 'other' };
st.conflictSnapshot = { frameNumber: 0,
  annotationsJson: JSON.stringify({ objects: [{ id: 'mine', type: 'bbox', label: 'dog', bbox: [3,3,4,4] }], classifications: [] }),
  editGen: 2, serverVersion: 2, lastModifiedBy: 'other', previousMines: [older] };
const results = {};
for (const bad of ['0', ' 0 ', '0x0', true, 0.5, -1, 1]) {
  const r = await core.restoreConflictEdits(0, bad);
  results[JSON.stringify(bad)] = r && r.reason;
}
const postsAfterBad = postCount;
const okRes = await core.restoreConflictEdits(0, 0);
console.log(JSON.stringify({ results, postsAfterBad, postCount, okSuccess: Boolean(okRes && okRes.success) }));
""")
        for bad, reason in out['results'].items():
            self.assertEqual(reason, 'invalid_history_index', f'{bad}: {out}')
        self.assertEqual(out['postsAfterBad'], 0, out)
        self.assertTrue(out['okSuccess'], out)
        self.assertEqual(out['postCount'], 1, out)


if __name__ == '__main__':
    unittest.main()
