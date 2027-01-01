"""Closed-loop round 4 low-toxicity residuals (2027-01-01 round-3 report):

1. settings import: known-key wrong type coerced/dropped per key, good keys apply
2. object note free-text label fragment must not count as existing label
   (extractor only recognises structured label fields)
3. batchTag annotator no-op reports ghost like admin
4. appending another ghost object on the same frame warns again
5. class_colors colour strings length/format capped
6. known-key null in a settings update dropped per key, rest applies
7. dismiss false-alarm toast when edit equals server; dedupe toast throttle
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


class TestClosedLoopRound4(unittest.TestCase):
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
        if os.path.exists(settings_manager.SETTINGS_FILE):
            with open(settings_manager.SETTINGS_FILE, 'rb') as fh:
                self._settings_backup = fh.read()
        else:
            self._settings_backup = None

    def tearDown(self):
        if self._settings_backup is None:
            if os.path.exists(settings_manager.SETTINGS_FILE):
                os.remove(settings_manager.SETTINGS_FILE)
        else:
            with open(settings_manager.SETTINGS_FILE, 'wb') as fh:
                fh.write(self._settings_backup)
        for vu in self.created_videos:
            cleanup_video(vu)

    def _headers(self, role='admin'):
        return {'Authorization': f'Bearer {self.tokens[role]}', 'Content-Type': 'application/json'}

    def _post(self, path, payload, role='admin'):
        return self.client.post(path, data=json.dumps(payload), headers=self._headers(role))

    def _mk_video(self, frames=5):
        vu = create_frame_project(unique_desc('fix4'), frames=frames,
                                  annotation_type='detection', with_media=True)
        self.created_videos.append(vu)
        return vu

    def _exec_agent(self, role, tool, arguments):
        return self._post('/api/agent/execute', {'tool': tool, 'arguments': arguments}, role=role)

    @staticmethod
    def _result(resp):
        body = resp.get_json() or {}
        return body.get('result') if isinstance(body.get('result'), dict) else body

    def _raw_frame(self, vu, fn):
        from sqlalchemy import text
        with database.engine.connect() as conn:
            row = conn.execute(
                text('SELECT annotations_json, bboxes_text, tags, version FROM video_frames '
                     'WHERE video_uuid = :u AND frame_number = :fn'),
                {'u': vu, 'fn': fn}).fetchone()
        return dict(row._mapping)

    def _plant_raw(self, vu, fn, aj):
        from sqlalchemy import text
        with database.engine.begin() as conn:
            conn.execute(text('UPDATE video_frames SET annotations_json = :aj '
                              'WHERE video_uuid = :u AND frame_number = :fn'),
                         {'aj': aj, 'u': vu, 'fn': fn})

    def _save(self, vu, fn, ver, objects, classifications=None, role='annotator'):
        return self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': fn, 'expected_version': ver,
            'annotations_json': {'objects': objects,
                                 'classifications': classifications or []},
        }, role=role)

    # ------------------------------------------------- 1. import per-key
    def test_import_known_wrong_type_per_key(self):
        ok, _o, _n = settings_manager.update_settings(
            {'max_workers': 7, 'use_autocast': False, 'gpu_device': 'cpu',
             'default_confidence': 0.5, 'canvas_line_width': 2})
        self.assertTrue(ok)
        r = self._post('/api/settings/import', {
            'max_workers': 'four',          # uncoercible -> dropped, keep 7
            'use_autocast': 'yes',          # coercible -> True
            'default_confidence': '0.33',   # coercible -> 0.33
            'gpu_device': 123,              # uncoercible -> dropped, keep cpu
            'canvas_line_width': 5,         # good key must apply
            'good_custom': 'keep',
        })
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = r.get_json() or {}
        dropped = body.get('dropped_settings_keys') or []
        coerced = body.get('coerced_settings_keys') or []
        self.assertIn('max_workers', dropped, body)
        self.assertIn('gpu_device', dropped, body)
        self.assertIn('use_autocast', coerced, body)
        self.assertIn('default_confidence', coerced, body)
        self.assertTrue(any('max_workers' in w for w in (body.get('warnings') or [])), body)
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['max_workers'], 7, loaded)
        self.assertEqual(loaded['gpu_device'], 'cpu', loaded)
        self.assertIs(loaded['use_autocast'], True, loaded)
        self.assertAlmostEqual(loaded['default_confidence'], 0.33)
        self.assertEqual(loaded['canvas_line_width'], 5, loaded)
        self.assertEqual(loaded['good_custom'], 'keep', loaded)

        # known null in import: dropped per key, good key applies
        r = self._post('/api/settings/import',
                       {'max_workers': None, 'canvas_line_width': 6})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = r.get_json() or {}
        self.assertIn('max_workers', body.get('dropped_settings_keys') or [], body)
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['max_workers'], 7, loaded)
        self.assertEqual(loaded['canvas_line_width'], 6, loaded)

        # all-bad import still 400 with report, zero write
        r = self._post('/api/settings/import',
                       {'max_workers': 'four', 'gpu_device': 123})
        self.assertEqual(r.status_code, 400, r.get_data(as_text=True)[:300])
        body = r.get_json() or {}
        self.assertIn('max_workers', body.get('dropped_settings_keys') or [], body)
        self.assertEqual(settings_manager.load_settings()['canvas_line_width'], 6)

        # agent import behaves the same
        r = self._exec_agent('admin', 'z2yy_import_settings', {'settings': {
            'max_workers': 'four', 'canvas_line_width': 3, 'use_autocast': 'no'}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = self._result(r)
        self.assertIn('max_workers', body.get('dropped_settings_keys') or [], body)
        self.assertIn('use_autocast', body.get('coerced_settings_keys') or [], body)
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['canvas_line_width'], 3, loaded)
        self.assertIs(loaded['use_autocast'], False, loaded)
        self.assertEqual(loaded['max_workers'], 7, loaded)

    # ------------------------------------------------- 2. note free text
    def test_note_free_text_not_a_label(self):
        ghost = unique_desc('ghostN')
        raw = json.dumps({'objects': [{'id': 'p', 'type': 'bbox', 'label': 'car',
                                       'bbox': [1, 1, 9, 9],
                                       'note': '{"label": "%s"}' % ghost}],
                          'classifications': []})
        self.assertNotIn(ghost, database._labels_from_annotations_raw(raw))
        raw2 = json.dumps({'objects': [{'id': 'p', 'type': 'bbox', 'label': 'car',
                                        'bbox': [1, 1, 9, 9],
                                        'note': 'label %s here' % ghost}],
                           'classifications': []})
        self.assertNotIn(ghost, database._labels_from_annotations_raw(raw2))
        # corrupt payload whose only label fragment sits inside a note string
        raw3 = '{"objects":[],"note":"{\\"label\\": \\"%s\\"}"' % ghost
        self.assertNotIn(ghost, database._labels_from_annotations_raw(raw3))
        # structured fields still recognised
        raw4 = json.dumps({'objects': [{'id': 'p', 'type': 'bbox', 'label': ghost,
                                        'bbox': [1, 1, 9, 9]}],
                           'classifications': []})
        self.assertIn(ghost, database._labels_from_annotations_raw(raw4))
        raw5 = json.dumps({'objects': [], 'classifications': [ghost]})
        self.assertIn(ghost, database._labels_from_annotations_raw(raw5))
        raw6 = json.dumps({'objects': json.dumps(
            [{'id': 'p', 'type': 'bbox', 'label': ghost, 'bbox': [1, 1, 9, 9]}])})
        self.assertIn(ghost, database._labels_from_annotations_raw(raw6))

        # end to end: note-only mention does not block admin interpolation;
        # registration happens with the auto-register warning (not silent)
        for note in ('{"label": "%s"}', 'label %s here'):
            lbl = unique_desc('ghostNote')
            vu = self._mk_video(frames=5)
            self._plant_raw(vu, 0, json.dumps(
                {'objects': [{'id': 'p', 'type': 'bbox', 'label': 'car',
                              'bbox': [1, 1, 9, 9], 'note': note % lbl}],
                 'classifications': []}))
            r = self._post('/api/interpolateBboxes', {
                'video_uuid': vu, 'object_id': 'oi_r4', 'expected_version': 1,
                'start_frame': {'frame_number': 2,
                                'bbox': {'x1': 0, 'y1': 0, 'x2': 20, 'y2': 20, 'label': lbl}},
                'end_frame': {'frame_number': 4,
                              'bbox': {'x1': 20, 'y1': 20, 'x2': 40, 'y2': 40, 'label': lbl}},
            }, role='admin')
            self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
            self.assertIn(lbl, database.get_all_class_labels(video_uuid=vu))
            body = self._result(r)
            self.assertTrue(any(lbl in w for w in (body.get('warnings') or [])), body)

    # ------------------------------------------------- 3. batchTag ghost
    def test_batchtag_annotator_noop_reports_ghost(self):
        vu = self._mk_video(frames=3)
        database.add_class_label('car', vu)
        ghost = unique_desc('ghost_bt4')
        r = self._save(vu, 0, 1,
                       [{'id': 'p1', 'type': 'bbox', 'label': ghost, 'bbox': [1, 1, 9, 9]}],
                       classifications=['car'], role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertIn(ghost, self._result(r).get('skipped_unregistered_classes') or [])
        ver = self._raw_frame(vu, 0)['version']
        # annotator batchTag already-present registered tag = no-op; must
        # report the ghost exactly like admin does
        for role in ('annotator', 'admin'):
            r = self._post('/api/batchTagClusterImages', {
                'tag_name': 'car',
                'target_images': [{'video_uuid': vu, 'frame_number': 0,
                                   'expected_version': ver}],
            }, role=role)
            self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
            body = self._result(r)
            self.assertEqual(body.get('updated_count'), 0, body)
            self.assertIn(ghost, body.get('skipped_unregistered_classes') or [],
                          f'{role}: {body}')
            self.assertTrue(any(ghost in w for w in (body.get('warnings') or [])), body)
        # agent batch tag, annotator, same expectation
        r = self._exec_agent('annotator', 'z2yy_batch_tag_cluster', {
            'video_uuid': vu, 'class_name': 'car', 'frame_numbers': [0],
            'expected_version': ver})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = self._result(r)
        self.assertIn(ghost, body.get('skipped_unregistered_classes') or [], body)

    # ------------------------------------------------- 4. same-frame append
    def test_same_frame_append_ghost_warns_again(self):
        vu = self._mk_video(frames=3)
        ghost = unique_desc('ghost_app')
        obj1 = {'id': 'p1', 'type': 'bbox', 'label': ghost, 'bbox': [1, 1, 9, 9]}
        r = self._save(vu, 0, 1, [obj1], role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertIn(ghost, self._result(r).get('skipped_unregistered_classes') or [])
        # identical re-save: still deduped (no noise)
        r = self._save(vu, 0, 2, [obj1], role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertNotIn(ghost, self._result(r).get('skipped_unregistered_classes') or [])
        # appending a second object with the same ghost label warns again
        obj2 = {'id': 'p2', 'type': 'bbox', 'label': ghost, 'bbox': [2, 2, 9, 9]}
        r = self._save(vu, 0, 3, [obj1, obj2], role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body = self._result(r)
        self.assertIn(ghost, body.get('skipped_unregistered_classes') or [], body)
        self.assertTrue(any(ghost in w for w in (body.get('warnings') or [])), body)
        # agent add of a third ghost object also warns
        ver = self._raw_frame(vu, 0)['version']
        r = self._exec_agent('annotator', 'z2yy_add_annotation_object', {
            'video_uuid': vu, 'frame_number': 0, 'type': 'bbox', 'label': ghost,
            'bbox': [3, 3, 9, 9], 'object_id': 'p3', 'expected_version': ver})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = self._result(r)
        self.assertIn(ghost, body.get('skipped_unregistered_classes') or [], body)

    # ------------------------------------------------- 5. class_colors cap
    def test_class_colors_colour_format_and_length(self):
        for bad in ('#' + 'a' * 5000, 'not-a-colour!!', '#12345', 'rgb(999,0,0)',
                    'expression(alert(1))', ''):
            r = self._post('/api/settings', {'class_colors': {'car': bad}})
            self.assertEqual(r.status_code, 400, f'{bad[:30]!r}: {r.get_data(as_text=True)[:200]}')
        for good in ('#abc', '#abcd', '#aabbcc', '#aabbccdd', 'red',
                     'rgb(255, 0, 0)', 'rgba(255,0,0,0.5)', 'hsl(120, 50%, 50%)'):
            r = self._post('/api/settings', {'class_colors': {'car': good}})
            self.assertEqual(r.status_code, 200, f'{good}: {r.get_data(as_text=True)[:200]}')
            self.assertEqual(settings_manager.load_settings()['class_colors']['car'], good)
        # self-heal drops a planted bad colour, keeps the good entry
        with open(settings_manager.SETTINGS_FILE, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'class_colors': {'car': '#123456',
                                                  'dog': 'x' * 5000,
                                                  'bird': 'bogus!!'}}))
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['class_colors'].get('car'), '#123456')
        self.assertNotIn('dog', loaded['class_colors'])
        self.assertNotIn('bird', loaded['class_colors'])
        # import: bad entries dropped per entry, good entry + good key apply
        r = self._post('/api/settings/import', {
            'class_colors': {'car': '#111111', 'dog': 'x' * 100, 'bird': 123},
            'canvas_line_width': 4})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = r.get_json() or {}
        reported = (body.get('dropped_settings_keys') or []) + \
                   (body.get('coerced_settings_keys') or [])
        self.assertIn('class_colors', reported, body)
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['class_colors'].get('car'), '#111111')
        self.assertNotIn('dog', loaded['class_colors'])
        self.assertEqual(loaded['canvas_line_width'], 4)

    # ------------------------------------------------- 6. known null update
    def test_known_null_update_per_key(self):
        ok, _o, _n = settings_manager.update_settings(
            {'default_confidence': 0.42, 'canvas_line_width': 2})
        self.assertTrue(ok)
        r = self._post('/api/settings',
                       {'default_confidence': None, 'canvas_line_width': 7})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = r.get_json() or {}
        self.assertIn('default_confidence',
                      body.get('dropped_settings_keys') or [], body)
        self.assertTrue(any('default_confidence' in w
                            for w in (body.get('warnings') or [])), body)
        loaded = settings_manager.load_settings()
        self.assertAlmostEqual(loaded['default_confidence'], 0.42)
        self.assertEqual(loaded['canvas_line_width'], 7)
        # all-null payload: nothing to apply -> 400, no write
        r = self._post('/api/settings', {'default_confidence': None})
        self.assertEqual(r.status_code, 400, r.get_data(as_text=True)[:300])
        self.assertAlmostEqual(settings_manager.load_settings()['default_confidence'], 0.42)
        # unknown null dropped per-key (round5); wrong-typed known stays strict
        r = self._post('/api/settings', {'unknown_null': None, 'canvas_line_width': 8})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        self.assertEqual(settings_manager.load_settings()['canvas_line_width'], 8)
        settings_manager.update_settings({'canvas_line_width': 7})
        r = self._post('/api/settings', {'max_workers': 'four', 'canvas_line_width': 8})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(settings_manager.load_settings()['canvas_line_width'], 7)
        # agent update same per-key null handling
        r = self._exec_agent('admin', 'z2yy_update_settings', {'settings': {
            'default_confidence': None, 'canvas_line_width': 9}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = self._result(r)
        self.assertIn('default_confidence',
                      body.get('dropped_settings_keys') or [], body)
        self.assertEqual(settings_manager.load_settings()['canvas_line_width'], 9)

    # ------------------------------------------------- 7. frontend toasts
    def _run_node_core(self, script_body):
        core_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', 'static', 'js', 'annotation',
            'annotation_core.js'))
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
  console, setTimeout, clearTimeout, Promise, Set, Map, Array, Object, JSON, Math, Error, Number, Boolean, String, RegExp, Date,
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
        proc = subprocess.run(['node', '-e', full_js], capture_output=True,
                              text=True, timeout=30)
        self.assertEqual(proc.returncode, 0,
                         f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_frontend_dedupe_conflict_toast_throttled(self):
        out = self._run_node_core("""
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
const results = [];
for (let i = 0; i < 5; i++) results.push(await core.saveAnnotations(false));
console.log(JSON.stringify({ results, toasts: sandbox.__toasts }));
""")
        self.assertTrue(all(not r.get('success') and r.get('conflict')
                            for r in out['results']), out)
        conflict_toasts = [t for t in out['toasts'] if 'unresolved conflict' in t]
        self.assertEqual(len(conflict_toasts), 1, out)

    def test_frontend_dismiss_equal_to_server_no_false_alarm(self):
        out = self._run_node_core("""
sandbox.fetch = async (url) => ({ ok: true, status: 200,
  json: async () => ({ success: true, version: 2, annotations: { objects: [], classifications: [] } }) });
function setup(annotations) {
  const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
  core.currentFrame = 0;
  const st = core._getFrameState(0);
  core._loadedAnnotationsJson = JSON.stringify({
    objects: [{ id: 'a', type: 'bbox', label: 'car', bbox: [1, 1, 5, 5] }],
    classifications: [], is_ambiguous: false });
  core.annotations = annotations;
  st.loaded = true; st.version = 2; core._canvasFrame = 0; st.status = 'conflict';
  st.conflictSnapshot = { frameNumber: 0, annotationsJson: core._loadedAnnotationsJson,
    editGen: 1, serverVersion: 2, lastModifiedBy: 'other', previousMines: [] };
  return { core, st };
}
// semantically equal to server, different key order -> no false alarm,
// dismiss proceeds (full Keep Server path)
const eq = setup({ classifications: [], is_ambiguous: false,
  objects: [{ bbox: [1, 1, 5, 5], label: 'car', type: 'bbox', id: 'a' }] });
sandbox.__toasts.length = 0;
eq.core.dismissConflict(0);
const eqToasts = sandbox.__toasts.slice();
const eqStatus = eq.st.status;
// genuine unsaved edit -> preserving toast still fires
const ne = setup({ objects: [{ id: 'b', type: 'bbox', label: 'dog', bbox: [2, 2, 6, 6] }],
  classifications: [], is_ambiguous: false });
sandbox.__toasts.length = 0;
ne.core.dismissConflict(0);
console.log(JSON.stringify({ eqToasts, eqStatus, neToasts: sandbox.__toasts }));
""")
        self.assertFalse(any('preserving unsaved' in t for t in out['eqToasts']), out)
        self.assertEqual(out['eqStatus'], 'clean', out)
        self.assertTrue(any('preserving unsaved' in t for t in out['neToasts']), out)


if __name__ == '__main__':
    unittest.main()
