"""Phase 4: bogus-target fake success, 5-tool schema required, trackGaps
no-gap/no-version, settings type errors, label '1e999' registration."""
import json
import os
import unittest

import app as app_module
import agent_hub
import auth_tokens
import background_tasks
import config
import database
import settings_manager
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc

BOGUS = 'bogus-nonexistent-xyz'


class TestPhase4(unittest.TestCase):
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
        self.orig_settings = settings_manager.load_settings()
        self.vu = create_frame_project(unique_desc('p4'), frames=3, annotation_type='detection')
        self.created_videos.append(self.vu)
        database.add_class_label('car', video_uuid=self.vu)

    def tearDown(self):
        settings_manager.save_settings(self.orig_settings, overwrite=True)
        for vu in self.created_videos:
            cleanup_video(vu)

    def _post(self, path, payload, role='admin'):
        return self.client.post(path, data=json.dumps(payload), headers={
            'Authorization': f"Bearer {self.tokens[role]}", 'Content-Type': 'application/json'})

    def _tool(self, name, args, role='annotator'):
        return self._post('/api/agent/execute', {'tool': name, 'arguments': args}, role=role)

    def test_bogus_agent_targets_rejected(self):
        cases = [
            ('z2yy_get_video_frames', {'video_uuid': BOGUS}),
            ('z2yy_list_classes', {'video_uuid': BOGUS}),
            ('z2yy_list_class_prompts', {'video_uuid': BOGUS}),
            ('z2yy_get_pose_schemas', {'video_uuid': BOGUS}),
            ('z2yy_check_class_usage', {'class_name': BOGUS}),
            ('z2yy_check_class_usage', {'class_name': 'car', 'video_uuid': BOGUS}),
            ('z2yy_retrieve_tracked_bboxes', {'tracker_uuid': BOGUS}),
            ('z2yy_stop_tracking', {'tracker_uuid': BOGUS}),
            ('z2yy_sam2_track_video', {'video_uuid': self.vu, 'start_frame': 2, 'end_frame': 0,
                                       'init_bboxes_text': '1,1,5,5,car'}),
            ('z2yy_sam2_track_video', {'video_uuid': self.vu, 'start_frame': 0, 'end_frame': 9999,
                                       'init_bboxes_text': '1,1,5,5,car'}),
            ('z2yy_get_frame_annotations', {'video_uuid': BOGUS, 'frame_number': 0}),
            ('z2yy_get_frame_annotations', {'video_uuid': self.vu, 'frame_number': 9999}),
            ('z2yy_get_ambiguous_frames', {'video_uuid': BOGUS}),
            ('z2yy_cluster_images', {'video_uuid': BOGUS, 'k_clusters': 2}),
            ('z2yy_get_task_status', {'task_uuid': BOGUS}),
            ('z2yy_get_task_review_history', {'task_uuid': BOGUS}),
            ('z2yy_datasets_containing_video', {'video_uuid': BOGUS}),
            ('z2yy_get_model_download_status', {'model_id': BOGUS}),
            ('z2yy_list_tasks', {'video_uuid': BOGUS}),
        ]
        sessions_before = set(background_tasks.tracking_sessions)
        for name, args in cases:
            r = self._tool(name, args)
            self.assertIn(r.status_code, (400, 404), f'{name} {args} -> {r.status_code} {r.get_json()}')
            self.assertFalse(r.get_json().get('success'), name)
        self.assertEqual(set(background_tasks.tracking_sessions), sessions_before)
        # valid counterparts still work
        for name, args in [
            ('z2yy_get_video_frames', {'video_uuid': self.vu}),
            ('z2yy_list_classes', {'video_uuid': self.vu}),
            ('z2yy_list_classes', {}),
            ('z2yy_check_class_usage', {'class_name': 'car', 'video_uuid': self.vu}),
            ('z2yy_get_frame_annotations', {'video_uuid': self.vu, 'frame_number': 0}),
            ('z2yy_get_task_status', {'task_uuid': self.vu}),
            ('z2yy_get_model_download_status', {'model_id': 'sam2_tiny'}),
            ('z2yy_datasets_containing_video', {'video_uuid': self.vu}),
        ]:
            r = self._tool(name, args)
            self.assertEqual(r.status_code, 200, f'{name} valid -> {r.status_code} {r.get_json()}')

    def test_bogus_http_counterparts_rejected(self):
        r = self._post('/api/checkClassUsage', {'label_name': BOGUS})
        self.assertIn(r.status_code, (400, 404), r.get_json())
        r = self._post('/api/checkClassUsage', {'label_name': 'car', 'video_uuid': BOGUS})
        self.assertIn(r.status_code, (400, 404), r.get_json())
        r = self._post('/api/checkClassUsage', {'label_name': 'car', 'video_uuid': self.vu})
        self.assertEqual(r.status_code, 200, r.get_json())
        r = self._post('/retrieveTrackedBboxes', {'tracker_uuid': BOGUS})
        self.assertIn(r.status_code, (400, 404), r.get_json())
        r = self._post('/startSam2Tracking', {'video_uuid': BOGUS, 'start_frame': 0, 'end_frame': 1,
                                              'init_bboxes_text': '1,1,5,5,car'})
        self.assertIn(r.status_code, (400, 404), r.get_json())
        r = self._post('/startSam2BatchTracking', {'video_uuid': self.vu, 'start_frame': 2, 'end_frame': 0,
                                                   'init_bboxes_text': '1,1,5,5,car'})
        self.assertIn(r.status_code, (400, 404), r.get_json())

    def test_five_tool_schemas_require_expected_version(self):
        five = ['z2yy_save_frame_annotations', 'z2yy_interpolate_bboxes',
                'z2yy_interpolate_pose_keypoints', 'z2yy_interpolate_track_gaps',
                'z2yy_batch_tag_cluster']
        runtime = {t['function']['name']: t['function']['parameters']
                   for t in agent_hub.get_all_tools_schema()}
        static = {t['function']['name']: t['function']['parameters']
                  for t in json.load(open(os.path.join(os.path.dirname(__file__), '..', 'AGENT_TOOLS.json'), encoding='utf-8'))}
        for name in five:
            self.assertIn('expected_version', runtime[name].get('required', []), name)
            self.assertIn('expected_version', static[name].get('required', []), name)
        # static and runtime schemas identical for all tools
        self.assertEqual(set(runtime), set(static))
        for name in runtime:
            self.assertEqual(runtime[name], static[name], name)

    def test_track_gaps_no_gap_requires_version(self):
        # no annotations at all -> no gap; without version must not fake-succeed
        r = self._post('/api/interpolateTrackGaps', {'video_uuid': self.vu})
        self.assertEqual(r.status_code, 400, r.get_json())
        r = self._post('/api/interpolateTrackGaps', {'video_uuid': self.vu, 'expected_versions': {}})
        self.assertEqual(r.status_code, 400, r.get_json())
        r = self._post('/api/interpolateTrackGaps', {'video_uuid': self.vu, 'expected_version': 'x'})
        self.assertEqual(r.status_code, 400, r.get_json())
        r = self._post('/api/interpolateTrackGaps', {'video_uuid': self.vu, 'expected_version': 1})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertEqual(r.get_json()['interpolated_frames_count'], 0)
        # agent side
        r = self._tool('z2yy_interpolate_track_gaps', {'video_uuid': self.vu}, role='admin')
        self.assertEqual(r.status_code, 400, r.get_json())
        r = self._tool('z2yy_interpolate_track_gaps',
                       {'video_uuid': self.vu, 'expected_version': 1}, role='admin')
        self.assertEqual(r.status_code, 200, r.get_json())

    def test_settings_type_errors_rejected_zero_write(self):
        before = settings_manager.load_settings()
        for payload in [{'settings': 'x'}, {'max_workers': 'x'}, {'use_autocast': 'false'},
                        {'default_confidence': 'high'}, {'gpu_device': 123},
                        {'class_colors': 'red'}, {'max_workers': True},
                        {'default_confidence': float('inf')}]:
            r = self._post('/api/settings', payload)
            self.assertEqual(r.status_code, 400, f'{payload} -> {r.status_code} {r.get_json()}')
            self.assertFalse(r.get_json().get('success'))
        after = settings_manager.load_settings()
        for k in ('max_workers', 'use_autocast', 'default_confidence', 'gpu_device', 'class_colors'):
            self.assertEqual(after.get(k), before.get(k), k)
        self.assertNotIn('settings', after)
        # agent update/import type errors
        r = self._tool('z2yy_update_settings', {'settings': {'max_workers': 'x'}}, role='admin')
        self.assertEqual(r.status_code, 400, r.get_json())
        r = self._tool('z2yy_update_settings', {'settings': 'x'}, role='admin')
        self.assertEqual(r.status_code, 400, r.get_json())
        # Round 4: import coerces legacy bool strings per key (reported);
        # an uncoercible-only import still rejects.
        r = self._tool('z2yy_import_settings', {'settings': {'use_autocast': 'false'}}, role='admin')
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertIs(settings_manager.load_settings()['use_autocast'], False)
        r = self._tool('z2yy_import_settings', {'settings': {'max_workers': 'x'}}, role='admin')
        self.assertEqual(r.status_code, 400, r.get_json())
        # valid still works
        r = self._post('/api/settings', {'max_workers': 4})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertEqual(settings_manager.load_settings()['max_workers'], 4)

    def test_label_1e999_rejected_not_registered(self):
        for label in ('1e999', '-1e999', 'nan', 'inf', 'Infinity'):
            r = self._post('/addClass', {'label_name': label, 'video_uuid': self.vu})
            self.assertEqual(r.status_code, 400, f'{label} -> {r.status_code}')
            r = self._tool('z2yy_add_class', {'class_name': label, 'video_uuid': self.vu}, role='admin')
            self.assertEqual(r.status_code, 400, f'agent {label} -> {r.status_code}')
        self.assertNotIn('1e999', database.get_all_class_labels(video_uuid=self.vu))
        # admin save with object label 1e999 must not register (and must reject)
        ann = json.dumps({'objects': [{'id': 'o1', 'type': 'bbox', 'label': '1e999',
                                       'bbox': [1, 1, 5, 5]}], 'classifications': []})
        r = self._post('/saveFrameAnnotations', {'video_uuid': self.vu, 'frame_number': 0,
                                                 'annotations_json': ann, 'expected_version': 1})
        self.assertEqual(r.status_code, 400, r.get_json())
        self.assertNotIn('1e999', database.get_all_class_labels(video_uuid=self.vu))
        self.assertEqual(database.get_frame_annotations_meta(self.vu, 0)['version'], 1)
        # classifications 1e999 via agent set_classifications
        r = self._tool('z2yy_set_frame_classifications',
                       {'video_uuid': self.vu, 'frame_number': 0, 'classifications': ['1e999'],
                        'expected_version': 1}, role='admin')
        self.assertEqual(r.status_code, 400, r.get_json())
        self.assertNotIn('1e999', database.get_all_class_labels(video_uuid=self.vu))


if __name__ == '__main__':
    unittest.main()
