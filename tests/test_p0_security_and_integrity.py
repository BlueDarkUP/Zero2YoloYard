"""Regression test suite verifying all 12 P0 security and data integrity fixes."""

import io
import json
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
import auth_tokens
import background_tasks
import backup_restore
import config
import database
import file_storage
from annotation_model import AnnotationData, AnnotationObject
from formats import get_exporter
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc
from video_index.decoder import DiskChunkCache


class TestP0SecurityAndIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        application.app.config['TESTING'] = True
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_p0_')
        cls.created_videos = []
        cls.video_a = create_frame_project(unique_desc('z2yy_p0_a'), frames=4)
        cls.video_b = create_frame_project(unique_desc('z2yy_p0_b'), frames=4)
        cls.created_videos.extend([cls.video_a, cls.video_b])

    @classmethod
    def tearDownClass(cls):
        for vu in cls.created_videos:
            cleanup_video(vu)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _new_client(self):
        return application.app.test_client()

    # ---------- P0-01: Delete foundation model safety ----------
    def test_p0_01_delete_foundation_model_blocks_base_dir_and_requires_admin(self):
        # Unauthenticated call must fail
        res = agent_hub.execute_tool('z2yy_delete_foundation_model', {'model_id': 'bad'})
        self.assertFalse(res['success'])
        self.assertEqual(res['message'], 'Permission denied.')

        # Non-admin user must be denied
        annotator = database.get_user_by_username('annotator')
        res = agent_hub.execute_tool(
            'z2yy_delete_foundation_model',
            {'model_id': 'bad'},
            context={'user': annotator, 'from_http': True},
        )
        self.assertFalse(res['success'])
        self.assertIn('Access denied', res['error'])

        # Admin call with missing 'dest' and unsafe path (BASE_DIR) must be refused
        admin = database.get_user_by_username('admin')
        unsafe_model = {'id': 'evil_empty', 'name': 'Evil'}
        with mock.patch('local_model_manager.get_model_registry', return_value=[unsafe_model]):
            res = agent_hub.execute_tool(
                'z2yy_delete_foundation_model',
                {'model_id': 'evil_empty'},
                context={'user': admin, 'from_http': True},
            )
        self.assertFalse(res['success'])
        self.assertIn('unsafe model path', res['error'].lower())

        traversal_model = {'id': 'evil_trav', 'name': 'Evil', 'path': '../something'}
        with mock.patch('local_model_manager.get_model_registry', return_value=[traversal_model]):
            res = agent_hub.execute_tool(
                'z2yy_delete_foundation_model',
                {'model_id': 'evil_trav'},
                context={'user': admin, 'from_http': True},
            )
        self.assertFalse(res['success'])
        self.assertIn('unsafe model path', res['error'].lower())

    # ---------- P0-02 & P0-03: Real tokens, global auth, /media protection ----------
    def test_p0_02_03_auth_tokens_and_global_guard(self):
        client = self._new_client()

        # Secret key is never the old hardcoded string
        self.assertNotEqual(application.app.secret_key, 'zero2yoloyard_commercial_pro_secret_key_2026')
        self.assertGreaterEqual(len(application.app.secret_key), 32)

        # Unsigned username Bearer token MUST be rejected
        res = client.get('/api/users', headers={'Authorization': 'Bearer admin'})
        self.assertEqual(res.status_code, 401)

        # Unauthenticated write & /media access MUST be rejected
        self.assertEqual(client.get('/api/annotationTypes').status_code, 401)
        self.assertEqual(client.get('/media/.agent_session.json').status_code, 401)
        self.assertEqual(client.post('/saveFrameAnnotations', json={}).status_code, 401)

        # Unauthenticated /api/agent/execute for destructive tool MUST fail
        res_ag = client.post('/api/agent/execute', json={'tool': 'z2yy_delete_video', 'arguments': {'video_uuid': 'x'}})
        self.assertEqual(res_ag.status_code, 401)

        # Valid login returns signed token (not bare username)
        res_login = client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        self.assertEqual(res_login.status_code, 200)
        token = res_login.get_json()['token']
        self.assertTrue(token.startswith('z2y.'))
        self.assertNotEqual(token, 'admin')

        # Signed token grants access on fresh client
        fresh = self._new_client()
        self.assertEqual(fresh.get('/api/users', headers={'Authorization': f'Bearer {token}'}).status_code, 200)

        # /media blocks sensitive files even when authenticated
        self.assertEqual(fresh.get('/media/.agent_session.json', headers={'Authorization': f'Bearer {token}'}).status_code, 403)
        self.assertEqual(fresh.get('/media/.secret_key', headers={'Authorization': f'Bearer {token}'}).status_code, 403)
        self.assertEqual(fresh.get('/media/backups/any.zip', headers={'Authorization': f'Bearer {token}'}).status_code, 403)
        self.assertEqual(fresh.get('/media/frames/../.secret_key', headers={'Authorization': f'Bearer {token}'}).status_code, 403)

        # Forged .agent_session.json without valid signed token MUST be rejected
        orig_session = agent_hub.AGENT_SESSION_FILE
        orig_mem = agent_hub._CURRENT_SESSION
        try:
            fake_session = os.path.join(self.tmp, '.agent_session.json')
            with open(fake_session, 'w', encoding='utf-8') as fh:
                json.dump({'username': 'admin'}, fh)
            agent_hub.AGENT_SESSION_FILE = fake_session
            agent_hub._CURRENT_SESSION = None
            with mock.patch.dict(os.environ, {'Z2Y_LOCAL_NO_AUTH': '0'}):
                self.assertIsNone(agent_hub.resolve_agent_user())
        finally:
            agent_hub.AGENT_SESSION_FILE = orig_session
            agent_hub._CURRENT_SESSION = orig_mem

        # Explicit Z2Y_LOCAL_NO_AUTH=1 enables local loopback fallback
        with mock.patch.dict(os.environ, {'Z2Y_LOCAL_NO_AUTH': '1'}):
            self.assertTrue(auth_tokens.is_local_no_auth_enabled())
            local_client = self._new_client()
            self.assertEqual(local_client.get('/api/annotationTypes').status_code, 200)

    # ---------- P0-04: Path traversal defenses ----------
    def test_p0_04_path_traversal_blocked_everywhere(self):
        with self.assertRaises(ValueError):
            file_storage.get_video_path('../../victim')
        with self.assertRaises(ValueError):
            file_storage.delete_frames_for_video('../../victim')
        with self.assertRaises(ValueError):
            file_storage.get_pointcloud_path(self.video_a, 0, ext='/../../evil.sh')
        with self.assertRaises(ValueError):
            file_storage.get_dataset_dir('../outside')

        class _FakeUpload:
            filename = 'evil.exe'
            def save(self, _p):
                raise AssertionError('Should not save disallowed extension')

        with self.assertRaises(ValueError):
            file_storage.save_imported_model(_FakeUpload(), 'model123')

        # Backup arcname safety
        self.assertFalse(backup_restore._safe_arcname('/etc/passwd'))
        self.assertFalse(backup_restore._safe_arcname('C:/Windows/System32/evil'))
        self.assertFalse(backup_restore._safe_arcname('data/../../evil'))
        self.assertTrue(backup_restore._safe_arcname('data/videos/abc123.mp4'))

        # DiskChunkCache traversal safety
        cache = DiskChunkCache(os.path.join(self.tmp, 'cache'), max_bytes=1024 * 1024)
        with self.assertRaises(ValueError):
            cache._path('../../evil', 0)

        # ImageNet class name traversal (folder format is
        # media-is-label, so export with a real image)
        from PIL import Image as _PILImage
        _im_path = os.path.join(self.tmp, 'real.jpg')
        _PILImage.new('RGB', (10, 10)).save(_im_path)
        out_im = os.path.join(self.tmp, 'imagenet_out')
        exp = get_exporter('imagenet')
        frames = [{'video_uuid': self.video_a, 'frame_number': 0,
                   'image_path': _im_path,
                   'annotations': AnnotationData(classifications=['../../evil_cls']).to_dict()}]
        exp.export(out_im, frames, ['../../evil_cls'], save_media=True)
        self.assertFalse(os.path.exists(os.path.abspath(os.path.join(out_im, '..', '..', 'evil_cls'))))

        # Cityscapes split/city traversal
        out_cs = os.path.join(self.tmp, 'cityscapes_out')
        cs_exp = get_exporter('cityscapes')
        cs_exp.export(out_cs, frames, ['car'], split_name='../../bad_split', city='../../bad_city', save_media=False)
        self.assertFalse(os.path.exists(os.path.abspath(os.path.join(out_cs, '..', '..', 'bad_split'))))

    # ---------- P0-05: Backup scope fallback ----------
    def test_p0_05_backup_scope_never_falls_back_to_all_videos(self):
        with self.assertRaises(ValueError):
            backup_restore._select_entities('task', video_uuids=['nonexistent_uuid_999'], task_uuids=None)
        with self.assertRaises(ValueError):
            backup_restore._select_entities('task', video_uuids=None, task_uuids=['nonexistent_task_999'])

    # ---------- P0-06: Formats multi-video filename collision ----------
    def test_p0_06_formats_multi_video_distinct_filenames(self):
        # Real images: exporters transcode media and strictly reject
        # non-image bytes, so fake 1-byte files are not valid fixtures.
        from PIL import Image
        img_a = os.path.join(self.tmp, 'a.jpg')
        img_b = os.path.join(self.tmp, 'b.jpg')
        Image.new('RGB', (100, 100), (255, 0, 0)).save(img_a)
        Image.new('RGB', (100, 100), (0, 0, 255)).save(img_b)
        ann = AnnotationData(objects=[
            AnnotationObject(id='o1', type='bbox', label='car', bbox=[1, 2, 30, 40])
        ], classifications=['car']).to_dict()
        frames = [
            {'video_uuid': self.video_a, 'frame_number': 0, 'image_path': img_a, 'width': 100, 'height': 100, 'annotations': ann},
            {'video_uuid': self.video_b, 'frame_number': 0, 'image_path': img_b, 'width': 100, 'height': 100, 'annotations': ann},
        ]

        # Z2YY JSON
        z_dir = os.path.join(self.tmp, 'multi_z2yy')
        get_exporter('z2yy_json').export(z_dir, frames, ['car'], save_media=True)
        with open(os.path.join(z_dir, 'annotations.json'), 'r', encoding='utf-8') as f:
            payload = json.load(f)
        self.assertEqual(len(payload['frames']), 2)
        self.assertNotEqual(payload['frames'][0]['image'], payload['frames'][1]['image'])

        # CVAT XML
        c_dir = os.path.join(self.tmp, 'multi_cvat')
        get_exporter('cvat_xml').export(c_dir, frames, ['car'], save_media=True)
        with open(os.path.join(c_dir, 'annotations.xml'), 'r', encoding='utf-8') as f:
            xml = f.read()
        self.assertIn(self.video_a[:8], xml)
        self.assertIn(self.video_b[:8], xml)

        # KITTI 2D
        k_dir = os.path.join(self.tmp, 'multi_kitti')
        get_exporter('kitti_2d').export(k_dir, frames, ['car'], save_media=True)
        self.assertEqual(len(os.listdir(os.path.join(k_dir, 'label_2'))), 2)

        # MOT
        m_dir = os.path.join(self.tmp, 'multi_mot')
        get_exporter('mot').export(m_dir, frames, ['car'], save_media=True)
        self.assertEqual(len(os.listdir(os.path.join(m_dir, 'img1'))), 2)

    # ---------- P0-07 & P0-08: Dual-track sync + fake success elimination ----------
    def test_p0_07_08_dual_track_sync_and_no_fake_success(self):
        client = self._new_client()
        client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})

        # Nonexistent frame returns 404 + success: False
        res = client.post('/saveFrameAnnotations', json={
            'video_uuid': self.video_a,
            'frame_number': 99999,
            'annotations_json': json.dumps({'objects': [], 'classifications': []}),
            'expected_version': 1,
        })
        self.assertEqual(res.status_code, 404)
        self.assertFalse(res.get_json()['success'])

        # Save valid bbox + classification
        ann = AnnotationData(
            objects=[AnnotationObject(id='b1', type='bbox', label='car', bbox=[10, 20, 50, 60])],
            classifications=['day'],
        )
        res_ok = client.post('/saveFrameAnnotations', json={
            'video_uuid': self.video_a,
            'frame_number': 0,
            'annotations_json': ann.to_json(),
            'expected_version': 1,
        })
        self.assertEqual(res_ok.status_code, 200)
        next_ver = res_ok.get_json()['version']

        # Invalid JSON shape '[]' returns 400 and does NOT wipe saved annotation
        res_bad = client.post('/saveFrameAnnotations', json={
            'video_uuid': self.video_a,
            'frame_number': 0,
            'annotations_json': '[]',
            'expected_version': next_ver,
        })
        self.assertEqual(res_bad.status_code, 400)
        self.assertFalse(res_bad.get_json()['success'])
        kept = database.get_frame_annotations(self.video_a, 0)
        self.assertEqual(len(kept['objects']), 1)

        # Malformed JSON returns 400
        res_mal = client.post('/saveFrameAnnotations', json={
            'video_uuid': self.video_a,
            'frame_number': 0,
            'annotations_json': '{not json',
            'expected_version': next_ver,
        })
        self.assertEqual(res_mal.status_code, 400)

        # Clearing annotations_json clears bboxes_text and tags (no resurrection)
        res_clr = client.post('/saveFrameAnnotations', json={
            'video_uuid': self.video_a,
            'frame_number': 0,
            'annotations_json': json.dumps({'objects': [], 'classifications': []}),
            'expected_version': next_ver,
        })
        self.assertEqual(res_clr.status_code, 200)
        row = database.get_frame_bboxes(self.video_a, 0)
        self.assertEqual((row.get('bboxes_text') or '').strip(), '')

        # Clearing bboxes_text clears bbox objects in annotations_json
        database.save_frame_bboxes(self.video_a, 1, '1,2,30,40,car,b2')
        self.assertEqual(len(database.get_frame_annotations(self.video_a, 1)['objects']), 1)
        database.save_frame_bboxes(self.video_a, 1, '')
        after = database.get_frame_annotations(self.video_a, 1)
        self.assertTrue(after is None or len(after.get('objects', [])) == 0)

        # save_frame_bboxes on nonexistent frame returns success: False
        missing = database.save_frame_bboxes(self.video_a, 99999, '1,2,3,4,car')
        self.assertFalse(missing['success'])

    # ---------- P0-09 & P0-10: app_context=None + missing frame detection ----------
    def test_p0_09_10_batch_apply_without_app_context_and_missing_frames_fail(self):
        task_id = str(uuid.uuid4())
        # Ensure frames have no image files on disk
        file_storage.delete_frames_for_video(self.video_b)
        background_tasks.apply_class_to_videos_task(
            task_id, [self.video_b], 'car', 0.5, app_context=None, process_all_frames=True
        )
        sess = background_tasks.batch_apply_sessions[task_id]
        # Must NOT crash with TypeError on app_context=None; must report FAILED for unreadable frames
        self.assertEqual(sess['status'], 'FAILED')
        self.assertNotIn('TypeError', sess.get('error') or '')
        self.assertIn('No readable frame images', sess.get('error') or '')

    # ---------- P0-11 & P0-12: bulk_create / finalize / re-extract protection ----------
    def test_p0_11_12_bulk_create_validation_and_preserve_annotations(self):
        with self.assertRaises(ValueError):
            database.bulk_create_video_frames(self.video_a, -5)

        vu = create_frame_project(unique_desc('z2yy_p0_pres'), frames=3)
        self.created_videos.append(vu)
        ann = AnnotationData(objects=[
            AnnotationObject(id='k1', type='bbox', label='dog', bbox=[5, 5, 20, 20])
        ])
        database.save_frame_annotations(vu, 1, ann.to_json())

        # Re-running with preserve_annotations=True keeps frame 1 annotations
        database.bulk_create_video_frames(vu, 4, preserve_annotations=True)
        after = database.get_frame_annotations(vu, 1)
        self.assertIsNotNone(after)
        self.assertEqual(len(after['objects']), 1)
        self.assertEqual(database.get_video_entity(vu)['labeled_frame_count'], 1)

        # update_video_after_extraction_start preserves annotations for frames < new count
        database.update_video_after_extraction_start(vu, 640, 480, 30.0, 5, preserve_annotations=True)
        after2 = database.get_frame_annotations(vu, 1)
        self.assertIsNotNone(after2)
        self.assertEqual(len(after2['objects']), 1)

        # trim_video_frames_after removes orphan frames beyond short read
        database.trim_video_frames_after(vu, 2)
        self.assertEqual(len(database.get_video_frames(vu)), 2)
        self.assertEqual(database.get_video_entity(vu)['frame_count'], 2)

    # ---------- Muse live-test regressions ----------
    def test_must_change_password_enforced_and_cleared(self):
        uname = f'mcp_{uuid.uuid4().hex[:8]}'
        uid = database.create_user(uname, 'initpass123', 'MCP User', 'admin')
        try:
            with database.engine.begin() as conn:
                conn.execute(database.text("UPDATE users SET must_change_password = 1 WHERE user_id = :id"), {"id": uid})
            c = self._new_client()
            res_login = c.post('/api/auth/login', json={'username': uname, 'password': 'initpass123'})
            self.assertEqual(res_login.status_code, 200)
            self.assertTrue(res_login.get_json()['must_change_password'])

            # Must block privileged and normal API routes until password is changed
            self.assertEqual(c.get('/api/users').status_code, 403)
            self.assertEqual(c.get('/api/settings').status_code, 403)
            self.assertEqual(c.get('/api/annotationTypes').status_code, 403)

            # Password change endpoint remains reachable and unlocks access
            res_cp = c.post('/api/auth/change_password', json={
                'old_password': 'initpass123',
                'new_password': 'newstrongpass123',
                'confirm_password': 'newstrongpass123',
            })
            self.assertEqual(res_cp.status_code, 200)
            self.assertEqual(c.get('/api/users').status_code, 200)
            self.assertEqual(c.get('/api/settings').status_code, 200)
        finally:
            database.delete_user(uid)

    def test_logout_revokes_bearer_token(self):
        c = self._new_client()
        res_login = c.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        self.assertEqual(res_login.status_code, 200)
        token = res_login.get_json()['token']
        hdr = {'Authorization': f'Bearer {token}'}

        fresh = self._new_client()
        self.assertEqual(fresh.get('/api/users', headers=hdr).status_code, 200)
        self.assertEqual(fresh.post('/api/auth/logout', headers=hdr).status_code, 200)
        # Reusing revoked token MUST return 401
        self.assertEqual(fresh.get('/api/users', headers=hdr).status_code, 401)

    def test_annotator_rbac_wall_and_csrf_protection(self):
        c = self._new_client()
        self.assertEqual(c.post('/api/auth/login', json={'username': 'annotator', 'password': 'annotator123'}).status_code, 200)

        # Annotator blocked on admin/destructive endpoints
        self.assertEqual(c.post('/api/settings', json={'gpu_device': 'cpu'}).status_code, 403)
        self.assertEqual(c.post('/deleteVideo', json={'video_uuid': 'nonexistent'}).status_code, 403)
        self.assertEqual(c.post('/api/backup/create', json={'scope': 'task'}).status_code, 403)
        self.assertEqual(c.get('/api/users').status_code, 403)

        # Cross-origin POST blocked (CSRF)
        res_csrf = c.post('/saveFrameAnnotations', json={}, headers={'Origin': 'https://evil.example'})
        self.assertEqual(res_csrf.status_code, 403)

    def test_media_xss_extension_and_symlink_blocked(self):
        c = self._new_client()
        c.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        fdir = file_storage.get_frame_dir(self.video_a)
        os.makedirs(fdir, exist_ok=True)
        html_path = os.path.join(fdir, 'evil.html')
        with open(html_path, 'w', encoding='utf-8') as fh:
            fh.write('<script>alert(1)</script>')
        self.assertEqual(c.get(f'/media/frames/{self.video_a}/evil.html').status_code, 403)

        # Symlink pointing outside STORAGE_DIR MUST be blocked
        outside_file = os.path.join(self.tmp, 'secret_outside.jpg')
        with open(outside_file, 'wb') as fh:
            fh.write(b'OUTSIDE_SECRET')
        link_path = os.path.join(fdir, 'leak.jpg')
        try:
            os.symlink(outside_file, link_path)
            self.assertEqual(c.get(f'/media/frames/{self.video_a}/leak.jpg').status_code, 403)
        except OSError:
            pass  # OS lacks symlink privilege in this environment
        finally:
            if os.path.lexists(link_path):
                os.remove(link_path)

    def test_review_state_machine_enforced(self):
        task_uuid = database.create_annotation_task(self.video_a, 'annotator', f'sm_{uuid.uuid4().hex[:6]}', 0, 2)
        rev_c = self._new_client()
        rev_c.post('/api/auth/login', json={'username': 'reviewer', 'password': 'reviewer123'})
        ann_c = self._new_client()
        ann_c.post('/api/auth/login', json={'username': 'annotator', 'password': 'annotator123'})

        # Unsubmitted task cannot be approved directly
        self.assertEqual(rev_c.post(f'/api/tasks/{task_uuid}/review', json={'decision': 'APPROVED'}).status_code, 400)

        # Annotator cannot mark COMPLETED directly via /updateTaskStatus
        self.assertEqual(ann_c.post('/updateTaskStatus', json={'task_uuid': task_uuid, 'status': 'COMPLETED'}).status_code, 403)

        # Proper flow: submit -> approve -> locked against re-review/flip
        self.assertEqual(ann_c.post(f'/api/tasks/{task_uuid}/submit', json={'notes': 'done'}).status_code, 200)
        self.assertEqual(rev_c.post(f'/api/tasks/{task_uuid}/review', json={'decision': 'APPROVED'}).status_code, 200)
        self.assertEqual(rev_c.post(f'/api/tasks/{task_uuid}/review', json={'decision': 'REJECTED'}).status_code, 400)
        self.assertEqual(ann_c.post('/updateTaskStatus', json={'task_uuid': task_uuid, 'status': 'PENDING'}).status_code, 403)

    def test_malformed_objects_null_returns_400_not_500(self):
        c = self._new_client()
        c.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        for bad_payload in ('{"objects":null}', '{"classifications":null}', '{"objects":"bad"}'):
            res = c.post('/saveFrameAnnotations', json={
                'video_uuid': self.video_a,
                'frame_number': 2,
                'annotations_json': bad_payload,
                'expected_version': 1,
            })
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad_payload}, got {res.status_code}")
            self.assertFalse(res.get_json()['success'])

    def test_detection_export_excludes_cls_tags_and_keypoints_keeps_background(self):
        from exporters.detection import yolo_detect
        vu = create_frame_project(unique_desc('z2yy_p0_exp'), frames=3)
        self.created_videos.append(vu)
        # Create valid tiny JPEG frames
        import cv2
        import numpy as np
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        for fn in range(3):
            file_storage.save_frame_image(vu, fn, buf.tobytes())
        database.update_video_after_extraction_start(vu, 64, 64, 30.0, 3)

        database.add_class_label('car', video_uuid=vu)
        # Frame 0: bbox 'car' + classification tag 'day_scene' + keypoint 'person_kp'
        database.add_class_label('ship', video_uuid=vu)
        ann0 = AnnotationData(
            objects=[
                AnnotationObject(id='b1', type='bbox', label='car', bbox=[5, 5, 40, 40]),
                AnnotationObject(id='kp1', type='keypoint', label='person_kp', keypoints=[[10, 10, 2], [20, 20, 2]]),
            ],
            classifications=['day_scene'],
        )
        # Seed legacy DB row directly (save_frame_annotations now strictly rejects empty labels)
        from sqlalchemy import text as sa_text
        with database.engine.begin() as conn:
            conn.execute(
                sa_text("UPDATE video_frames SET annotations_json = :aj WHERE video_uuid = :vu AND frame_number = 0"),
                {"aj": ann0.to_json(), "vu": vu},
            )
        # Frames 1 & 2 are background (no objects)

        ds_uuid = f'ds_{uuid.uuid4().hex[:8]}'
        database.create_dataset_entry(ds_uuid, f'p0_exp_{ds_uuid}', json.dumps([vu]), 0.0, 0.0, 'yolo_v8_detect')
        try:
            background_tasks.create_dataset_task(
                ds_uuid, [vu], 0.0, 0.0, export_format='yolo_v8_detect',
                export_options={'include_background': True}
            )
            zip_path = file_storage.get_dataset_zip_path(ds_uuid)
            self.assertTrue(os.path.exists(zip_path))
            with zipfile.ZipFile(zip_path, 'r') as zf:
                names = set(zf.namelist())
                yaml_text = zf.read('data.yaml').decode('utf-8')
                # Classification tag and keypoint label must NOT leak into detection names
                self.assertIn('car', yaml_text)
                self.assertNotIn('day_scene', yaml_text)
                self.assertNotIn('person_kp', yaml_text)
                # All 3 frames (including 2 background frames) must be exported
                img_files = [n for n in names if n.startswith('images/train/') and n.endswith('.jpg')]
                self.assertEqual(len(img_files), 3)
        finally:
            file_storage.delete_dataset_files(ds_uuid)
            database.delete_dataset(ds_uuid)

    def test_fresh_db_init_succeeds_from_scratch(self):
        from sqlalchemy import create_engine
        fresh_db = os.path.join(self.tmp, 'fresh_install.db')
        fresh_engine = create_engine(f'sqlite:///{fresh_db}', future=True)
        orig_engine = database.engine
        try:
            database.engine = fresh_engine
            database.init_db()
            admin = database.get_user_by_username('admin')
            self.assertIsNotNone(admin)
            self.assertEqual(admin.get('must_change_password'), 1)
        finally:
            database.engine = orig_engine
            fresh_engine.dispose()

    def test_legacy_default_password_migration_sets_must_change_flag(self):
        # Simulate legacy DB where default 'admin' password has must_change_password=0
        try:
            with database.engine.begin() as conn:
                conn.execute(database.text("UPDATE users SET must_change_password = 0 WHERE username = 'admin'"))
            database.init_db()
            admin = database.get_user_by_username('admin')
            self.assertEqual(admin.get('must_change_password'), 1)
        finally:
            ensure_test_user_ready('admin', 'reviewer', 'annotator')

    def test_malformed_element_objects_null_item_returns_400_preserves_existing(self):
        c = self._new_client()
        c.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        good_ann = AnnotationData(objects=[
            AnnotationObject(id='keep1', type='bbox', label='car', bbox=[10, 10, 40, 40])
        ])
        res_good = c.post('/saveFrameAnnotations', json={
            'video_uuid': self.video_a,
            'frame_number': 2,
            'annotations_json': good_ann.to_json(),
            'expected_version': 1,
        })
        self.assertEqual(res_good.status_code, 200)
        good_ver = res_good.get_json()['version']

        for bad in ('{"objects":[null]}', '{"objects":[123]}', '{"classifications":[null]}', '{"classifications":[""]}'):
            res = c.post('/saveFrameAnnotations', json={
                'video_uuid': self.video_a,
                'frame_number': 2,
                'annotations_json': bad,
                'expected_version': good_ver,
            })
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad}")
            self.assertFalse(res.get_json()['success'])

        kept = database.get_frame_annotations(self.video_a, 2)
        self.assertEqual(len(kept['objects']), 1)
        self.assertEqual(kept['objects'][0]['id'], 'keep1')

    def test_session_only_logout_revokes_previous_bearer_tokens_and_origin_null_csrf(self):
        # 1. Mint a bearer token via login A
        c_tok = self._new_client()
        tok_resp = c_tok.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        token = tok_resp.get_json()['token']
        hdr = {'Authorization': f'Bearer {token}'}

        # 2. Separate browser session logs in B and logs out WITHOUT presenting the bearer token
        c_sess = self._new_client()
        self.assertEqual(c_sess.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'}).status_code, 200)
        self.assertEqual(c_sess.post('/api/auth/logout').status_code, 200)

        # 3. Previously minted bearer token MUST now be rejected with 401
        c_verify = self._new_client()
        self.assertEqual(c_verify.get('/api/users', headers=hdr).status_code, 401)

        # 4. Origin: null cross-origin POST MUST be blocked with 403
        self.assertEqual(c_verify.post('/api/auth/login', json={}, headers={'Origin': 'null'}).status_code, 403)

    def test_obb_export_includes_background_and_excludes_empty_or_cls_labels(self):
        vu = create_frame_project(unique_desc('z2yy_p0_obb'), frames=3, annotation_type='obb')
        self.created_videos.append(vu)
        import cv2
        import numpy as np
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        for fn in range(3):
            file_storage.save_frame_image(vu, fn, buf.tobytes())
        database.update_video_after_extraction_start(vu, 64, 64, 30.0, 3)

        database.add_class_label('ship', video_uuid=vu)
        ann0 = AnnotationData(
            objects=[
                AnnotationObject(id='o1', type='obb', label='ship', points=[[10, 10], [40, 10], [40, 30], [10, 30]]),
                AnnotationObject(id='e1', type='obb', label='', points=[[1, 1], [2, 1], [2, 2], [1, 2]]),
                AnnotationObject(id='kp1', type='keypoint', label='kp_ignore', keypoints=[[5, 5, 2]]),
            ],
            classifications=['cls_ignore'],
        )
        # Seed legacy DB row directly (save_frame_annotations now strictly rejects empty labels)
        from sqlalchemy import text as sa_text
        with database.engine.begin() as conn:
            conn.execute(
                sa_text("UPDATE video_frames SET annotations_json = :aj WHERE video_uuid = :vu AND frame_number = 0"),
                {"aj": ann0.to_json(), "vu": vu},
            )

        ds_uuid = f'ds_{uuid.uuid4().hex[:8]}'
        database.create_dataset_entry(ds_uuid, f'p0_obb_{ds_uuid}', json.dumps([vu]), 0.0, 0.0, 'yolo_obb')
        try:
            background_tasks.create_dataset_task(ds_uuid, [vu], 0.0, 0.0, export_format='yolo_obb')
            zip_path = file_storage.get_dataset_zip_path(ds_uuid)
            self.assertTrue(os.path.exists(zip_path))
            with zipfile.ZipFile(zip_path, 'r') as zf:
                names = set(zf.namelist())
                yaml_text = zf.read('data.yaml').decode('utf-8')
                self.assertIn('ship', yaml_text)
                self.assertNotIn('cls_ignore', yaml_text)
                self.assertNotIn('kp_ignore', yaml_text)
                self.assertNotIn("''", yaml_text)
                img_files = [n for n in names if n.startswith('images/train/') and n.endswith('.jpg')]
                self.assertEqual(len(img_files), 3)
        finally:
            file_storage.delete_dataset_files(ds_uuid)
            database.delete_dataset(ds_uuid)


if __name__ == '__main__':
    unittest.main()
