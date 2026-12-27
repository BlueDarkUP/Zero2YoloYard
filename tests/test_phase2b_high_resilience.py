"""Phase 2B High-Priority Resilience, Concurrency, Import & Agent Tool Tests."""

import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
import uuid
import zipfile
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import agent_hub
import app as application
import database
import file_storage
import formats.service as import_service
from formats.base import ImportBundle, ImportedFrame, ImportedObject, ImportedSequence
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, make_frame_images, unique_desc
from video_index.decoder import CHUNK_MAGIC, DiskChunkCache
from video_index.manifest import VideoIndexError, VideoManifest


class TestPhase2BHighResilience(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        application.app.config['TESTING'] = True
        ensure_test_user_ready('admin')
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_p2b_')
        cls.created_videos = []

    @classmethod
    def tearDownClass(cls):
        for vu in cls.created_videos:
            cleanup_video(vu)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---------- H-10: Upload extension, zip-bomb, and bounded SSE wait ----------
    def test_h10_upload_video_rejects_bad_ext_and_zip_bomb_blocked(self):
        c = application.app.test_client()
        c.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})

        # Disallowed extension on /uploadVideo
        res = c.post('/uploadVideo', data={
            'description': unique_desc('badext'),
            'video_file': (io.BytesIO(b'MZevil'), 'evil.exe'),
        }, content_type='multipart/form-data')
        self.assertEqual(res.status_code, 400)
        self.assertIn('Unsupported video extension', res.get_json()['message'])

        # Zip bomb check (high compression ratio)
        bomb_zip = os.path.join(self.tmp, 'bomb.zip')
        with zipfile.ZipFile(bomb_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('huge.txt', b'0' * (12 * 1024 * 1024))
        with self.assertRaises(ValueError) as ctx:
            application._safe_extract_zip(bomb_zip, os.path.join(self.tmp, 'bomb_out'))
        self.assertIn('compression ratio', str(ctx.exception).lower())

        # Path traversal entry in zip blocked
        trav_zip = os.path.join(self.tmp, 'trav.zip')
        with zipfile.ZipFile(trav_zip, 'w') as zf:
            zf.writestr('../escape.txt', b'bad')
        with self.assertRaises(ValueError):
            application._safe_extract_zip(trav_zip, os.path.join(self.tmp, 'trav_out'))

    def test_h10_sse_nonexistent_tracker_returns_error_promptly(self):
        c = application.app.test_client()
        c.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        res = c.get('/streamSam2Tracking/does_not_exist_tracker_xyz')
        self.assertEqual(res.status_code, 200)
        body = res.get_data(as_text=True)
        self.assertIn('"event": "error"', body)

    # ---------- H-12: Import merge idempotency & OBB angle fidelity ----------
    def test_h12_merge_idempotent_and_obb_angle_preserved(self):
        vu = create_frame_project(unique_desc('z2yy_p2b_mrg'), frames=2, annotation_type='obb')
        self.created_videos.append(vu)

        ang = math.radians(35.0)
        ca, sa = math.cos(ang), math.sin(ang)
        hw, hh = 40.0, 20.0
        corners = [
            [60 + (-hw * ca - (-hh) * sa), 50 + (-hw * sa + (-hh) * ca)],
            [60 + (hw * ca - (-hh) * sa), 50 + (hw * sa + (-hh) * ca)],
            [60 + (hw * ca - hh * sa), 50 + (hw * sa + hh * ca)],
            [60 + (-hw * ca - hh * sa), 50 + (-hw * sa + hh * ca)],
        ]
        bundle = ImportBundle(
            format_key='test',
            classes=['ship'],
            sequences=[ImportedSequence(
                name='seq',
                frames=[ImportedFrame(frame_number=0, objects=[
                    ImportedObject(type='obb', label='ship', points=corners, rotation=0.0)
                ])],
                annotation_type='obb',
                labels=['ship'],
            )],
        )

        import_service.attach_to_video(bundle, vu, merge_mode='merge')
        first = database.get_frame_annotations(vu, 0)
        self.assertEqual(len(first['objects']), 1)
        obb_obj = first['objects'][0]
        self.assertAlmostEqual(obb_obj['angle_deg'], 35.0, places=0)
        self.assertIsInstance(obb_obj.get('obb'), dict)
        self.assertAlmostEqual(obb_obj['obb']['angle_deg'], 35.0, places=0)

        # Re-importing the exact same bundle in merge mode MUST NOT duplicate objects
        import_service.attach_to_video(bundle, vu, merge_mode='merge')
        second = database.get_frame_annotations(vu, 0)
        self.assertEqual(len(second['objects']), 1)

    # ---------- H-13 & H-20: video_index cache key isolation, self-heal, empty keyframes ----------
    def test_h13_20_chunk_cache_isolation_self_heal_and_empty_keyframes(self):
        cache_dir = os.path.join(self.tmp, 'vcache')
        cache = DiskChunkCache(cache_dir, max_bytes=10 * 1024 * 1024)
        vid = f'vid_{uuid.uuid4().hex[:8]}'
        data_a = CHUNK_MAGIC + b'payload_a'
        data_b = CHUNK_MAGIC + b'payload_b'

        cache.put(vid, 0, data_a, chunk_size=16, quality=88)
        cache.put(vid, 0, data_b, chunk_size=32, quality=70)
        self.assertEqual(cache.get(vid, 0, chunk_size=16, quality=88), data_a)
        self.assertEqual(cache.get(vid, 0, chunk_size=32, quality=70), data_b)

        # Corrupt disk chunk self-heals (evicted and returns None)
        corrupt_path = cache._path(vid, 1, chunk_size=16, quality=88)
        os.makedirs(os.path.dirname(corrupt_path), exist_ok=True)
        with open(corrupt_path, 'wb') as fh:
            fh.write(b'BAD!')
        self.assertIsNone(cache.get(vid, 1, chunk_size=16, quality=88))
        self.assertFalse(os.path.exists(corrupt_path))

        # Empty keyframes raises VideoIndexError instead of IndexError
        manifest = VideoManifest(manifest_path='', index_path='', properties={'length': 10}, keyframes=[])
        with self.assertRaises(VideoIndexError):
            manifest.nearest_keyframe(0)

    # ---------- H-02: Agent tool fixes ----------
    def test_h02_agent_import_frames_and_regenerate_dataset_dict_opts(self):
        admin_ctx = {'user': database.get_user_by_username('admin'), 'from_http': True}
        img_dir = os.path.join(self.tmp, 'imp_imgs')
        make_frame_images(img_dir, count=3, width=80, height=60)

        res = agent_hub.execute_tool('z2yy_import_frames', {
            'folder_path': img_dir,
            'description': unique_desc('agimp'),
            'annotation_type': 'detection',
        }, context=admin_ctx)
        self.assertTrue(res['success'], res)
        v_uuid = res['result']['video_uuid']
        self.created_videos.append(v_uuid)
        frames = database.get_video_frames(v_uuid)
        self.assertEqual(len(frames), 3)
        vid = database.get_video_entity(v_uuid)
        self.assertEqual(vid['frame_count'], 3)
        self.assertEqual(vid['width'], 80)

        # handle_regenerate_dataset must accept dict options without json.loads(dict) TypeError
        fake_ds = {
            'dataset_uuid': 'ds_fake_1',
            'video_uuids': [v_uuid],
            'eval_percent': 20.0,
            'test_percent': 10.0,
            'export_format': 'yolo_v8_detect',
            'augmentation_options': {'enabled': False},
            'export_options': {'include_background': True},
        }
        with mock.patch('database.get_dataset_entity', return_value=fake_ds), \
             mock.patch('threading.Thread') as mock_thread:
            r_regen = agent_hub.handle_regenerate_dataset({'dataset_uuid': 'ds_fake_1'})
            self.assertTrue(r_regen['success'])
            mock_thread.assert_called_once()


if __name__ == '__main__':
    unittest.main()
