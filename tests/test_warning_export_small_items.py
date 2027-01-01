"""Warning / export small-item regressions:

- admin explicitly introducing an unregistered class auto-registers it, but
  the response must warn (typo classes must not be created silently).
- interpolation blocked from registering an endpoint-only unregistered class
  (laundering guard) must warn instead of silently not registering.
- folder_classification silent drops (unlabeled / multilabel truncation /
  multilabel skip / duplicate frame overwrite) must warn.
- create_dataset duplicate video_uuids must be de-duplicated.
- previousMines: dropping the oldest beyond 10 and discarding the other
  preserved edits on restore must notify the user.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile

import app as app_module
import auth_tokens
import background_tasks
import config
import database
import file_storage
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestWarningExportSmallItems(unittest.TestCase):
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
        vu = create_frame_project(unique_desc('fixc'), frames=frames, annotation_type=annotation_type, with_media=True)
        self.created_videos.append(vu)
        return vu

    def _exec_agent(self, role, tool, arguments):
        return self._post('/api/agent/execute', {'tool': tool, 'arguments': arguments}, role=role)

    @staticmethod
    def _warnings(resp):
        body = resp.get_json() or {}
        # agent execute wraps handler result
        result = body.get('result') if isinstance(body.get('result'), dict) else body
        return result, (result.get('warnings') or [])

    def test_admin_explicit_new_class_registers_with_warning(self):
        vu = self._mk_video(frames=2)
        label = unique_desc('brand_new_cls')
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'o1', 'type': 'bbox', 'label': label, 'bbox': [1, 1, 9, 9]}], 'classifications': []},
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body, warnings = self._warnings(r)
        self.assertIn(label, database.get_all_class_labels(video_uuid=vu))
        self.assertTrue(any(label in w for w in warnings), body)
        self.assertIn(label, body.get('newly_registered_classes') or [])

        # Saving the same (now registered) label again must not warn again.
        r2 = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 2,
            'annotations_json': {'objects': [{'id': 'o1', 'type': 'bbox', 'label': label, 'bbox': [2, 2, 9, 9]}], 'classifications': []},
        }, role='admin')
        self.assertEqual(r2.status_code, 200, r2.get_data(as_text=True))
        _b2, w2 = self._warnings(r2)
        self.assertFalse(any(label in w for w in w2), _b2)

        # Agent save path warns too.
        label2 = unique_desc('agent_new_cls')
        r3 = self._exec_agent('admin', 'z2yy_save_frame_annotations', {
            'video_uuid': vu, 'frame_number': 1, 'expected_version': 1,
            'annotations': {'objects': [{'id': 'o2', 'type': 'bbox', 'label': label2, 'bbox': [1, 1, 9, 9]}], 'classifications': []},
        })
        self.assertEqual(r3.status_code, 200, r3.get_data(as_text=True))
        body3, w3 = self._warnings(r3)
        self.assertTrue(any(label2 in w for w in w3), body3)

        # bboxes_text save path warns too.
        vu2 = self._mk_video(frames=1)
        label3 = unique_desc('bt_new_cls')
        r4 = self._post('/storeVideoFrameBboxesText', {
            'video_uuid': vu2, 'frame_number': 0, 'expected_version': 1,
            'bboxes_text': f'1,1,9,9,{label3}',
        }, role='admin')
        self.assertEqual(r4.status_code, 200, r4.get_data(as_text=True))
        body4, w4 = self._warnings(r4)
        self.assertTrue(any(label3 in w for w in w4), body4)

        # batchTag introducing a new class as admin warns too.
        label4 = unique_desc('tag_new_cls')
        r5 = self._post('/api/batchTagClusterImages', {
            'tag_name': label4,
            'target_images': [{'video_uuid': vu2, 'frame_number': 0, 'expected_version': 2}],
        }, role='admin')
        self.assertEqual(r5.status_code, 200, r5.get_data(as_text=True))
        body5, w5 = self._warnings(r5)
        self.assertTrue(any(label4 in w for w in w5), body5)

        # Admin touching a frame with a planted unregistered class: the
        # planted class stays unregistered, but that must not be silent.
        vu3 = self._mk_video(frames=1)
        planted = unique_desc('planted_cls')
        adm = unique_desc('adm_cls')
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu3, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'p1', 'type': 'bbox', 'label': planted, 'bbox': [1, 1, 9, 9]}], 'classifications': []},
        }, role='annotator')
        self.assertEqual(r.status_code, 200)
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu3, 'frame_number': 0, 'expected_version': 2,
            'annotations_json': {'objects': [
                {'id': 'p1', 'type': 'bbox', 'label': planted, 'bbox': [1, 1, 9, 9]},
                {'id': 'a1', 'type': 'bbox', 'label': adm, 'bbox': [10, 10, 19, 19]},
            ], 'classifications': []},
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body6, w6 = self._warnings(r)
        self.assertNotIn(planted, database.get_all_class_labels(video_uuid=vu3))
        self.assertIn(planted, body6.get('skipped_unregistered_classes') or [], body6)
        self.assertTrue(any(planted in w for w in w6), body6)

    def test_interpolation_blocked_registration_warns(self):
        # Annotator plants unregistered track endpoints; admin interpolates.
        # Laundering guard must still block registration, but response warns.
        vu = self._mk_video(frames=3)
        label = unique_desc('unreg_track')
        for fn, box in ((0, [0, 0, 20, 20]), (2, [20, 20, 40, 40])):
            r = self._post('/saveFrameAnnotations', {
                'video_uuid': vu, 'frame_number': fn, 'expected_version': 1,
                'annotations_json': {'objects': [{'id': 'tr1', 'type': 'bbox', 'label': label, 'bbox': box}], 'classifications': []},
            }, role='annotator')
            self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        r = self._post('/api/interpolateTrackGaps', {
            'video_uuid': vu, 'object_id': 'tr1', 'expected_version': 1,
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body, warnings = self._warnings(r)
        self.assertNotIn(label, database.get_all_class_labels(video_uuid=vu))
        self.assertTrue(any(label in w and 'not' in w.lower() for w in warnings), body)
        self.assertIn(label, body.get('skipped_unregistered_classes') or [])

        # Agent interpolate_bboxes with an endpoint-existing unregistered class.
        vu2 = self._mk_video(frames=3)
        label2 = unique_desc('unreg_agent')
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu2, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [{'id': 'a1', 'type': 'bbox', 'label': label2, 'bbox': [0, 0, 20, 20]}], 'classifications': []},
        }, role='annotator')
        self.assertEqual(r.status_code, 200)
        r = self._exec_agent('admin', 'z2yy_interpolate_bboxes', {
            'video_uuid': vu2, 'start_frame': 0, 'end_frame': 2,
            'start_bbox': [0, 0, 20, 20], 'end_bbox': [20, 20, 40, 40],
            'class_name': label2, 'expected_version': 1,
        })
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body2, w2 = self._warnings(r)
        self.assertNotIn(label2, database.get_all_class_labels(video_uuid=vu2))
        self.assertTrue(any(label2 in w for w in w2), body2)

        # Legit admin interpolation of a brand-new class registers AND warns
        # that a new class was created (not silent either way).
        vu3 = self._mk_video(frames=3)
        label3 = unique_desc('interp_new')
        r = self._post('/api/interpolateBboxes', {
            'video_uuid': vu3, 'object_id': 'oi1', 'expected_version': 1,
            'start_frame': {'frame_number': 0, 'bbox': {'x1': 0, 'y1': 0, 'x2': 20, 'y2': 20, 'label': label3}},
            'end_frame': {'frame_number': 2, 'bbox': {'x1': 20, 'y1': 20, 'x2': 40, 'y2': 40, 'label': label3}},
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body3, w3 = self._warnings(r)
        self.assertIn(label3, database.get_all_class_labels(video_uuid=vu3))
        self.assertTrue(any(label3 in w for w in w3), body3)

    def test_folder_classification_silent_drops_warn_and_zip(self):
        from annotation_model import AnnotationData
        from exporters.classification.folder_class import FolderClassificationExporter
        vu = self._mk_video(frames=3, annotation_type='classification')
        tmp_dir = tempfile.mkdtemp()
        try:
            exp = FolderClassificationExporter()
            exp.export(tmp_dir, [
                {'video_uuid': vu, 'frame_number': 0, 'annotations': AnnotationData(classifications=['cat', 'dog'])},
                {'video_uuid': vu, 'frame_number': 1, 'annotations': AnnotationData(classifications=[])},
                {'video_uuid': vu, 'frame_number': 2, 'annotations': AnnotationData(classifications=['cat'])},
                # duplicate frame entry overwrites the same output file
                {'video_uuid': vu, 'frame_number': 2, 'annotations': AnnotationData(classifications=['cat'])},
            ], ['cat', 'dog'], eval_percent=0, test_percent=0)
            warnings = getattr(exp, 'last_warnings', []) or []
            joined = ' | '.join(warnings).lower()
            self.assertIn('multi', joined, warnings)       # first-strategy truncation
            self.assertIn('unlabeled', joined, warnings)   # unlabeled skipped
            self.assertIn('duplicate', joined, warnings)   # overwrite
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # multilabel_strategy=skip drops the whole frame: must warn.
        tmp_dir = tempfile.mkdtemp()
        try:
            exp = FolderClassificationExporter()
            exp.export(tmp_dir, [
                {'video_uuid': vu, 'frame_number': 0, 'annotations': AnnotationData(classifications=['cat', 'dog'])},
                {'video_uuid': vu, 'frame_number': 2, 'annotations': AnnotationData(classifications=['cat'])},
            ], ['cat', 'dog'], eval_percent=0, test_percent=0, multilabel_strategy='skip')
            warnings = getattr(exp, 'last_warnings', []) or []
            self.assertTrue(any('skip' in w.lower() and 'multi' in w.lower() for w in warnings), warnings)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # End-to-end export: multilabel frame through create_dataset_task must
        # surface the warning in status_message and the zip must open.
        database.add_class_label('cat', video_uuid=vu)
        database.add_class_label('dog', video_uuid=vu)
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [], 'classifications': ['cat', 'dog']},
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        ds_uuid = database.create_dataset_entry(unique_desc('folder_warn'), [vu], 0, export_format='folder_classification')
        self.created_datasets.append(ds_uuid)
        background_tasks.create_dataset_task(ds_uuid, [vu], 0.0, 0.0, export_format='folder_classification')
        ds = database.get_dataset_entity(ds_uuid)
        self.assertEqual(ds['status'], 'READY', ds)
        self.assertIn('warning', (ds.get('status_message') or '').lower(), ds)
        with zipfile.ZipFile(ds['zip_path']) as zf:
            names = zf.namelist()
        self.assertTrue(any(n.endswith('.jpg') for n in names), names)

    def test_create_dataset_duplicate_video_uuids_deduped(self):
        vu = self._mk_video(frames=2, annotation_type='classification')
        database.add_class_label('cat', video_uuid=vu)
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {'objects': [], 'classifications': ['cat']},
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))

        # HTTP createDataset with duplicates: deduped + warning, export has
        # the frame exactly once.
        r = self._post('/createDataset', {
            'description': unique_desc('dup_ds'),
            'video_uuids': [vu, vu, vu],
            'eval_percent': 0, 'test_percent': 0,
            'export_format': 'folder_classification',
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body, warnings = self._warnings(r)
        ds_uuid = body['dataset_uuid']
        self.created_datasets.append(ds_uuid)
        self.assertTrue(any('duplicate' in w.lower() for w in warnings), body)
        ds = database.get_dataset_entity(ds_uuid)
        self.assertEqual(json.loads(ds['video_uuids']), [vu], ds)
        # wait for background thread
        import time
        for _ in range(100):
            ds = database.get_dataset_entity(ds_uuid)
            if ds['status'] in ('READY', 'FAILED'):
                break
            time.sleep(0.1)
        self.assertEqual(ds['status'], 'READY', ds)
        with zipfile.ZipFile(ds['zip_path']) as zf:
            jpgs = [n for n in zf.namelist() if n.endswith('.jpg')]
        self.assertEqual(len(jpgs), 1, jpgs)

        # Agent tool dedupes too.
        r = self._exec_agent('admin', 'z2yy_create_dataset', {
            'description': unique_desc('dup_agent_ds'),
            'video_uuids': [vu, vu],
            'eval_percent': 0, 'test_percent': 0,
            'export_format': 'folder_classification',
        })
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body2, w2 = self._warnings(r)
        self.created_datasets.append(body2['dataset_uuid'])
        self.assertTrue(any('duplicate' in w.lower() for w in w2), body2)
        ds2 = database.get_dataset_entity(body2['dataset_uuid'])
        self.assertEqual(json.loads(ds2['video_uuids']), [vu], ds2)

        # Direct task call with duplicates (regenerate of an old dup row)
        # must not double-export frames.
        ds3 = database.create_dataset_entry(unique_desc('dup_task'), [vu, vu], 0, export_format='folder_classification')
        self.created_datasets.append(ds3)
        self.assertEqual(json.loads(database.get_dataset_entity(ds3)['video_uuids']), [vu])
        background_tasks.create_dataset_task(ds3, [vu, vu], 0.0, 0.0, export_format='folder_classification')
        ds3e = database.get_dataset_entity(ds3)
        self.assertEqual(ds3e['status'], 'READY', ds3e)
        with zipfile.ZipFile(ds3e['zip_path']) as zf:
            jpgs = [n for n in zf.namelist() if n.endswith('.jpg')]
        self.assertEqual(len(jpgs), 1, jpgs)

    def _run_node_core_script(self, script_body):
        core_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'static', 'js', 'annotation', 'annotation_core.js'))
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
  console, setTimeout, clearTimeout, Promise, Set, Map, Array, Object, JSON, Math, Error, Number, Boolean, String,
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
(async () => {{
{script_body}
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run(['node', '-e', full_js], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_previous_mines_overflow_and_restore_discard_notify(self):
        out = self._run_node_core_script("""
let ver = 1;
sandbox.fetch = async (url) => {
  if (url.includes('getFrameAnnotations')) {
    return { ok: true, status: 200, json: async () => ({ success: true, version: ver, annotations: { objects: [], classifications: [] } }) };
  }
  ver += 1;
  const cur = ver;
  return { ok: false, status: 409, json: async () => ({ conflict: true, current_version: cur, last_modified_by: 'other' }) };
};
const core = new sandbox.AnnotationCore({ canvas: makeEl('canvas'), videoUuid: 'v1' });
core.currentFrame = 0;
const st = core._getFrameState(0);
// 13 successive conflicts: previousMines capped at 10, oldest dropped.
for (let i = 1; i <= 13; i++) {
  st.loaded = true; st.version = ver; core._canvasFrame = 0; st.status = 'clean';
  core.annotations = { objects: [{ id: 'mine' + i, type: 'bbox', label: 'car', bbox: [i, i, i + 4, i + 4] }], classifications: [] };
  await core.saveAnnotations(false);
}
const histLen = core.getConflictHistory(0).length;
const overflowToasts = sandbox.__toasts.filter(t => /oldest|dropped|discard/i.test(t));
// Restore the latest: the 10 older preserved edits are discarded -> notify.
sandbox.__toasts.length = 0;
sandbox.fetch = async (url) => {
  if (url.includes('getFrameAnnotations')) {
    return { ok: true, status: 200, json: async () => ({ success: true, version: ver, annotations: { objects: [], classifications: [] } }) };
  }
  return { ok: true, status: 200, json: async () => ({ success: true, version: ver + 1 }) };
};
await core.restoreConflictEdits(0);
const restoreToasts = sandbox.__toasts.filter(t => /discard|dropped/i.test(t));
console.log(JSON.stringify({ histLen, overflowToasts, restoreToasts, csAfter: Boolean(core.getConflictSnapshot(0)) }));
""")
        self.assertEqual(out['histLen'], 10, out)
        self.assertTrue(out['overflowToasts'], out)
        self.assertTrue(any('10' in t for t in out['restoreToasts']), out)
        self.assertFalse(out['csAfter'], out)


if __name__ == '__main__':
    unittest.main()
