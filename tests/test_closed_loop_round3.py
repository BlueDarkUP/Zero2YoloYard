"""Closed-loop round 3 residuals (2027-01-01 round-2 report):

1. whitespace label ' car ' must canonicalize in storage (no silent export drop)
2. settings known-key wrong type self-heals (no bricked startup)
3. huge int rejected on write / clamped on load (known + unknown)
4. class_colors dangerous class names allowed (only real proto paths guarded)
5. corrupt laundering seams: unicode escapes / escaped quotes /
   objects-non-list / damaged tags / note-embedded fragment
6. warning noise dedupe + batchTag no-op still reports ghost
7. old backup with unknown nested keys imports via migration (dropped+warned)
"""
import json
import unittest

import app as app_module
import auth_tokens
import config
import database
import settings_manager
from annotation_model import AnnotationData, AnnotationObject
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc

HUGE = 10 ** 400
MAX_SAFE = 2 ** 53 - 1


def _strict_loads(text):
    def _bad(x):
        raise ValueError(f'non-strict JSON constant {x}')
    return json.loads(text, parse_constant=_bad)


class TestClosedLoopRound3(unittest.TestCase):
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
        vu = create_frame_project(unique_desc('fix3'), frames=frames, annotation_type='detection', with_media=True)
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

    def _plant_raw(self, vu, fn, aj=None, tags=None):
        from sqlalchemy import text
        with database.engine.begin() as conn:
            if aj is not None:
                conn.execute(text('UPDATE video_frames SET annotations_json = :aj '
                                  'WHERE video_uuid = :u AND frame_number = :fn'),
                             {'aj': aj, 'u': vu, 'fn': fn})
            if tags is not None:
                conn.execute(text('UPDATE video_frames SET tags = :tg '
                                  'WHERE video_uuid = :u AND frame_number = :fn'),
                             {'tg': tags, 'u': vu, 'fn': fn})

    # ------------------------------------------------- 1. whitespace label
    def test_whitespace_label_canonicalized_in_storage(self):
        vu = self._mk_video(frames=3)
        database.add_class_label('car', vu)
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {
                'objects': [{'id': 'o1', 'type': 'bbox', 'label': ' car ', 'bbox': [1, 1, 9, 9]}],
                'classifications': [' car ']},
        }, role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        raw = self._raw_frame(vu, 0)
        stored = json.loads(raw['annotations_json'])
        self.assertEqual(stored['objects'][0]['label'], 'car', stored)
        self.assertEqual(stored['classifications'], ['car'], stored)
        self.assertIn('car', raw['bboxes_text'])
        self.assertNotIn(' car ', raw['bboxes_text'])
        # admin introducing ' dog ' registers dog and stores dog
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 1, 'expected_version': 1,
            'annotations_json': {
                'objects': [{'id': 'o2', 'type': 'bbox', 'label': ' dog ', 'bbox': [1, 1, 9, 9]}],
                'classifications': []},
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertIn('dog', database.get_all_class_labels(video_uuid=vu))
        stored = json.loads(self._raw_frame(vu, 1)['annotations_json'])
        self.assertEqual(stored['objects'][0]['label'], 'dog', stored)
        # bboxes_text path canonicalizes too
        r = self._post('/storeVideoFrameBboxesText', {
            'video_uuid': vu, 'frame_number': 2, 'expected_version': 1,
            'bboxes_text': '1,1,9,9, car ',
        }, role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        raw = self._raw_frame(vu, 2)
        self.assertNotIn(' car ', raw['bboxes_text'], raw)
        stored = json.loads(raw['annotations_json'])
        self.assertEqual(stored['objects'][0]['label'], 'car', stored)
        # legacy stored whitespace label loads canonical (export match)
        legacy = AnnotationData.from_json(
            '{"objects":[{"id":"x","type":"bbox","label":" car ","bbox":[1,1,9,9]}],'
            '"classifications":[" car "]}')
        self.assertEqual(legacy.objects[0].label, 'car')
        self.assertEqual(legacy.classifications, ['car'])
        self.assertEqual(AnnotationObject(id='x', type='bbox', label=' car ',
                                          bbox=[1, 1, 9, 9]).label, 'car')

    # ------------------------------------------- 2. settings type self-heal
    def test_settings_known_wrong_type_self_heals(self):
        bad = {
            'max_workers': 'four', 'use_autocast': 'yes',
            'sam_model_checkpoint': 123, 'canvas_line_width': 4.5,
            'default_confidence': 'high', 'initial_setup_done': 'maybe',
            'gpu_device': None, 'clip_kmeans_default_k': [5],
            'sam_mask_confidence': {'x': 1}, 'export_coord_precision': True,
            'my_custom': 5,
        }
        with open(settings_manager.SETTINGS_FILE, 'w', encoding='utf-8') as fh:
            json.dump(bad, fh)
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['max_workers'], 8)
        self.assertIs(loaded['use_autocast'], True)
        self.assertEqual(loaded['sam_model_checkpoint'], 'sam2.1_t.pt')
        self.assertIsInstance(loaded['canvas_line_width'], int)
        self.assertEqual(loaded['default_confidence'], 0.50)
        self.assertIs(loaded['initial_setup_done'], False)
        self.assertEqual(loaded['gpu_device'], 'auto')
        self.assertEqual(loaded['clip_kmeans_default_k'], 5)
        self.assertEqual(loaded['sam_mask_confidence'], 0.70)
        self.assertEqual(loaded['export_coord_precision'], 6)
        self.assertEqual(loaded['my_custom'], 5)
        # file rewritten healed; app startup int() path cannot brick
        with open(settings_manager.SETTINGS_FILE, encoding='utf-8') as fh:
            healed = _strict_loads(fh.read())
        self.assertEqual(healed['max_workers'], 8)
        int(healed['max_workers'])
        # null max_workers + numeric-string / auto legacy forms
        for raw_val, expect in ((None, 8), ('6', 6), ('auto', 'auto'), (4.0, 4)):
            with open(settings_manager.SETTINGS_FILE, 'w', encoding='utf-8') as fh:
                json.dump({'max_workers': raw_val}, fh)
            self.assertEqual(settings_manager.load_settings()['max_workers'], expect,
                             raw_val)
        # sanitize directly: every known key wrong-typed -> default type
        poisoned = {}
        for k, v in settings_manager.DEFAULT_SETTINGS.items():
            poisoned[k] = {'bad': [1]} if not isinstance(v, dict) else 'red'
        clean = settings_manager.sanitize_settings(poisoned)
        for k, v in settings_manager.DEFAULT_SETTINGS.items():
            self.assertEqual(type(clean[k]), type(v), f'{k}: {clean[k]!r}')
        json.dumps(clean, allow_nan=False)
        # UI <select> native forms for max_workers are accepted + coerced
        r = self._post('/api/settings', {'max_workers': '6'})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(settings_manager.load_settings()['max_workers'], 6)
        r = self._post('/api/settings', {'max_workers': 'auto'})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(settings_manager.load_settings()['max_workers'], 'auto')
        r = self._post('/api/settings', {'max_workers': 'four'})
        self.assertEqual(r.status_code, 400)

    # ------------------------------------------------------- 3. huge int
    def test_huge_int_rejected_on_write_clamped_on_load(self):
        for payload in ({'evil_big': HUGE}, {'evil_big': -HUGE},
                        {'max_workers': HUGE}, {'default_confidence': HUGE},
                        {'canvas_line_width': HUGE}):
            r = self._post('/api/settings', payload)
            self.assertEqual(r.status_code, 400,
                             f'{list(payload)} -> {r.status_code} {r.get_data(as_text=True)[:200]}')
        r = self._exec_agent('admin', 'z2yy_update_settings',
                             {'settings': {'evil_big': HUGE}})
        self.assertEqual(r.status_code, 400, r.get_data(as_text=True)[:200])
        # boundary safe int still allowed for unknown key
        key = unique_desc('big_ok')
        r = self._post('/api/settings', {key: MAX_SAFE})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(settings_manager.load_settings()[key], MAX_SAFE)
        # pre-existing huge values clamp on load (unknown -> safe bound,
        # known -> its range), file heals, whole-package repost works
        with open(settings_manager.SETTINGS_FILE, 'w', encoding='utf-8') as fh:
            fh.write('{"evil_big": %d, "max_workers": %d, "default_confidence": 1e308}'
                     % (HUGE, HUGE))
        loaded = settings_manager.load_settings()
        self.assertLessEqual(abs(loaded['evil_big']), MAX_SAFE)
        self.assertLessEqual(loaded['max_workers'], 64)
        self.assertLessEqual(loaded['default_confidence'], 1.0)
        with open(settings_manager.SETTINGS_FILE, encoding='utf-8') as fh:
            _strict_loads(fh.read())
        r = self._post('/api/settings', loaded)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])

    # ------------------------------------------- 4. class_colors danger names
    def test_class_colors_dangerous_class_names_allowed(self):
        colors = {'constructor': '#111111', '__proto__': '#222222',
                  'prototype': '#333333', 'car': '#444444'}
        r = self._post('/api/settings', {'class_colors': colors})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        loaded = settings_manager.load_settings()
        for k, v in colors.items():
            self.assertEqual((loaded.get('class_colors') or {}).get(k), v, k)
        r = self._get('/api/settings')
        self.assertEqual(r.status_code, 200)
        got = _strict_loads(r.get_data(as_text=True))['settings']['class_colors']
        for k, v in colors.items():
            self.assertEqual(got.get(k), v, k)
        # agent path too
        r = self._exec_agent('admin', 'z2yy_update_settings',
                             {'settings': {'class_colors': {'constructor': '#555555'}}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:200])
        self.assertEqual(settings_manager.load_settings()['class_colors']['constructor'],
                         '#555555')
        # self-heal keeps them (no silent delete)
        with open(settings_manager.SETTINGS_FILE, 'w', encoding='utf-8') as fh:
            fh.write('{"class_colors": {"__proto__": "#fff", "constructor": "#000",'
                     ' "cat": "#123456"}}')
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['class_colors'].get('__proto__'), '#fff')
        self.assertEqual(loaded['class_colors'].get('constructor'), '#000')
        self.assertEqual(loaded['class_colors'].get('cat'), '#123456')
        # top-level dangerous keys still rejected (real pollution path)
        for raw in ('{"__proto__": {"polluted": true}}', '{"constructor": "x"}',
                    '{"evil": {"__proto__": 1}}'):
            r = self._post_raw('/api/settings', raw)
            self.assertEqual(r.status_code, 400, raw)

    # ------------------------------------------------- 5. corrupt laundering
    def _interp(self, vu, label):
        return self._post('/api/interpolateBboxes', {
            'video_uuid': vu, 'object_id': 'oi_r3', 'expected_version': 1,
            'start_frame': {'frame_number': 2,
                            'bbox': {'x1': 0, 'y1': 0, 'x2': 20, 'y2': 20, 'label': label}},
            'end_frame': {'frame_number': 4,
                          'bbox': {'x1': 20, 'y1': 20, 'x2': 40, 'y2': 40, 'label': label}},
        }, role='admin')

    def test_corrupt_variants_do_not_launder(self):
        cases = []
        # unicode-escaped label value in truncated payload
        lbl = unique_desc('ghostU')
        esc = '\\u%04x' % ord(lbl[0])
        cases.append(('unicode value', lbl,
                      '{"objects":[{"id":"p","type":"bbox","label":"%s%s"'
                      % (esc, lbl[1:]), None))
        # unicode-escaped "label" key
        lbl = unique_desc('ghostK')
        cases.append(('unicode key', lbl,
                      '{"objects":[{"id":"p","type":"bbox","\\u006cabel":"%s"' % lbl, None))
        # escaped quote inside label
        lbl = unique_desc('ghost') + '"Q'
        cases.append(('escaped quote', lbl,
                      '{"objects":[{"id":"p","type":"bbox","label":"%s"'
                      % lbl.replace('"', '\\"'), None))
        # valid JSON, objects is a stringified payload
        lbl = unique_desc('ghostS')
        cases.append(('objects string json', lbl,
                      json.dumps({'objects': json.dumps(
                          [{'id': 'p', 'type': 'bbox', 'label': lbl,
                            'bbox': [1, 1, 9, 9]}])}), None))
        # valid JSON, objects is a dict carrying label
        lbl = unique_desc('ghostD')
        cases.append(('objects dict', lbl,
                      json.dumps({'objects': {'label': lbl}}), None))
        # valid JSON, classifications is a plain string
        lbl = unique_desc('ghostC')
        cases.append(('classifications string', lbl,
                      json.dumps({'objects': [], 'classifications': lbl}), None))
        # damaged tags list (trailing comma / truncated)
        lbl = unique_desc('ghostT')
        cases.append(('tags trailing comma', lbl, '', '["%s",]' % lbl))
        lbl = unique_desc('ghostT2')
        cases.append(('tags truncated', lbl, '', '["%s"' % lbl))
        # Round 4: a label fragment in a note string is free text, not a
        # structured label field; it no longer blocks registration (the
        # admin introduction registers with a warning). See round-4 tests.
        # corrupt classifications with escaped quote
        lbl = unique_desc('ghostCQ') + '"Q'
        cases.append(('cls escaped quote', lbl,
                      '{"classifications":["%s"]' % lbl.replace('"', '\\"'), None))

        for name, label, aj, tags in cases:
            vu = self._mk_video(frames=5)
            self._plant_raw(vu, 0, aj=aj, tags=tags)
            r = self._interp(vu, label)
            self.assertEqual(r.status_code, 200,
                             f'{name}: {r.get_data(as_text=True)[:300]}')
            self.assertNotIn(label, database.get_all_class_labels(video_uuid=vu),
                             f'{name} laundered {label!r}')
            body = self._result(r)
            self.assertTrue(any(label in w for w in (body.get('warnings') or [])),
                            f'{name}: no warning {body}')

    # ------------------------------------------- 6. warning dedupe/batchTag
    def test_warning_dedupe_and_batchtag_reports_ghost(self):
        vu = self._mk_video(frames=3)
        database.add_class_label('car', vu)
        ghost = unique_desc('ghost_warn')
        # annotator introduces ghost + car classification on frame 0
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 1,
            'annotations_json': {
                'objects': [{'id': 'p1', 'type': 'bbox', 'label': ghost,
                             'bbox': [1, 1, 9, 9]}],
                'classifications': ['car']},
        }, role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body = self._result(r)
        self.assertIn(ghost, body.get('skipped_unregistered_classes') or [], body)
        # same user re-saving identical content: deduped, no repeat warning
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 2,
            'annotations_json': {
                'objects': [{'id': 'p1', 'type': 'bbox', 'label': ghost,
                             'bbox': [1, 1, 9, 9]}],
                'classifications': ['car']},
        }, role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body = self._result(r)
        self.assertNotIn(ghost, body.get('skipped_unregistered_classes') or [], body)
        self.assertFalse(any(ghost in w for w in (body.get('warnings') or [])), body)
        # a different user touching the same frame still gets warned once
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 0, 'expected_version': 3,
            'annotations_json': {
                'objects': [{'id': 'p1', 'type': 'bbox', 'label': ghost,
                             'bbox': [2, 2, 9, 9]}],
                'classifications': ['car']},
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body = self._result(r)
        self.assertIn(ghost, body.get('skipped_unregistered_classes') or [], body)
        # batchTag registered 'car' (already present -> no-op) on a fresh
        # ghost frame must still report the ghost
        ghost2 = unique_desc('ghost_bt')
        r = self._post('/saveFrameAnnotations', {
            'video_uuid': vu, 'frame_number': 1, 'expected_version': 1,
            'annotations_json': {
                'objects': [{'id': 'p2', 'type': 'bbox', 'label': ghost2,
                             'bbox': [1, 1, 9, 9]}],
                'classifications': ['car']},
        }, role='annotator')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        ver = self._raw_frame(vu, 1)['version']
        r = self._post('/api/batchTagClusterImages', {
            'tag_name': 'car',
            'target_images': [{'video_uuid': vu, 'frame_number': 1,
                               'expected_version': ver}],
        }, role='admin')
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body = self._result(r)
        self.assertIn(ghost2, body.get('skipped_unregistered_classes') or [], body)
        self.assertTrue(any(ghost2 in w for w in (body.get('warnings') or [])), body)

    # ------------------------------------------- 7. old backup import compat
    def test_old_backup_unknown_nested_import_migrates(self):
        backup = {
            'max_workers': 6,
            'my_custom': 'keep',
            'old_nested': {'x': 1},
            'old_list': [1, 2],
            'old_null': None,
            '__proto__': {'polluted': True},
            'class_colors': {'constructor': '#111111', 'car': '#222222'},
        }
        r = self._post('/api/settings/import', backup)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = r.get_json() or {}
        dropped = body.get('dropped_settings_keys') or []
        for k in ('old_nested', 'old_list', 'old_null', '__proto__'):
            self.assertIn(k, dropped, body)
        self.assertTrue(any('old_nested' in w for w in (body.get('warnings') or [])),
                        body)
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded['max_workers'], 6)
        self.assertEqual(loaded['my_custom'], 'keep')
        for k in ('old_nested', 'old_list', 'old_null', '__proto__'):
            self.assertNotIn(k, loaded)
        self.assertEqual(loaded['class_colors'].get('constructor'), '#111111')
        # agent import migrates the same way
        r = self._exec_agent('admin', 'z2yy_import_settings', {'settings': {
            'max_workers': 7, 'legacy_nested': {'y': [1]}, 'legacy_null': None}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        body = self._result(r)
        self.assertIn('legacy_nested', body.get('dropped_settings_keys') or [], body)
        self.assertEqual(settings_manager.load_settings()['max_workers'], 7)
        # strict update path still rejects unknown nested (no silent drop)
        r = self._post('/api/settings', {'old_nested': {'x': 1}})
        self.assertEqual(r.status_code, 400)
        # Round 4: known-key wrong type drops per key; with no importable
        # key left the import is still 400 and writes nothing.
        r = self._post('/api/settings/import',
                       {'max_workers': 'four', 'old_nested': {'x': 1}})
        self.assertEqual(r.status_code, 400, r.get_data(as_text=True)[:200])
        self.assertEqual(settings_manager.load_settings()['max_workers'], 7)


if __name__ == '__main__':
    unittest.main()
