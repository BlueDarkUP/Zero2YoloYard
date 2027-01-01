import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import app as application
import database
import file_storage
from formats import get_exporter
from tests.helpers import (
    cleanup_description, cleanup_video, create_frame_project, create_indexed_project,
    ensure_test_user_ready, make_frame_images, sample_annotations, unique_desc,
)


class TestNewWebEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_test_user_ready('admin')
        cls.client = application.app.test_client()
        cls.client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_web_')
        cls.description = unique_desc('z2yy_web')
        cls.video_uuid = create_frame_project(cls.description, frames=3)
        cls.created = [cls.video_uuid]
        ann = sample_annotations()
        database.bulk_save_frame_annotations(cls.video_uuid, [(0, ann.to_json())])
        database.set_class_attribute_schema('car', [
            {'name': 'ocr_text', 'input_type': 'text'},
            {'name': 'color', 'input_type': 'text'},
        ], video_uuid=cls.video_uuid)
        cls.task_uuid = database.create_annotation_task(
            cls.video_uuid, 'admin', f'{cls.description}_task', 0, 2)
        cls.indexed_uuid = create_indexed_project(unique_desc('z2yy_webidx'), frames=60)
        cls.created.append(cls.indexed_uuid)
        cls.backup_uuids = []

    @classmethod
    def tearDownClass(cls):
        cleanup_description('z2yy_web')
        for backup_uuid in cls.backup_uuids:
            archive = database.get_backup_archive(backup_uuid)
            if archive and archive.get('file_path') and os.path.exists(archive['file_path']):
                try:
                    os.remove(archive['file_path'])
                except OSError:
                    pass
            database.delete_backup_archive(backup_uuid)
        with database.engine.begin() as conn:
            from sqlalchemy import text
            conn.execute(text("DELETE FROM import_jobs WHERE source_path LIKE '%z2yy_web%'"))
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_import_export_catalogs(self):
        res = self.client.get('/api/import_formats')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertGreaterEqual(data['count'], 35)
        self.assertGreaterEqual(data['total_registered'], 35)
        keys = {item['key'] for item in data['formats']}
        for required in ('cvat_xml', 'mot', 'kitti_2d', 'kitti_3d', 'cityscapes',
                         'imagenet', 'tfrecord'):
            self.assertIn(required, keys)
        res = self.client.get('/api/export_formats')
        data = res.get_json()
        self.assertTrue(data['success'])
        export_keys = {item['key'] for item in data['formats']}
        for required in ('cvat_xml', 'mot', 'kitti_2d', 'kitti_3d', 'cityscapes',
                         'imagenet', 'tfrecord'):
            self.assertIn(required, export_keys)

    def test_annotation_types_and_attributes(self):
        res = self.client.get('/api/annotationTypes')
        types = {item['key'] for item in res.get_json()['types']}
        self.assertIn('mixed', types)
        res = self.client.get('/api/classes/attributes', query_string={'video_uuid': self.video_uuid})
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertIn('car', data['schemas'])
        self.assertEqual([s['name'] for s in data['schemas']['car']], ['ocr_text', 'color'])
        res = self.client.post('/api/classes/attributes', json={
            'label_name': 'car',
            'video_uuid': self.video_uuid,
            'schema': [
                {'name': 'ocr_text', 'input_type': 'text'},
                {'name': 'color', 'input_type': 'select', 'values': ['red', 'blue']},
                {'name': 'occluded_flag', 'input_type': 'checkbox', 'default_value': True},
            ]
        })
        self.assertTrue(res.get_json()['success'])
        schema = database.get_class_attribute_schema('car', video_uuid=self.video_uuid)
        self.assertEqual(len(schema), 3)
        self.assertEqual(schema[1]['values'], ['red', 'blue'])
        self.assertTrue(schema[2]['default_value'])

    def test_z_order_endpoint(self):
        frame = database.get_frame_annotations(self.video_uuid, 0)
        box = next(o for o in frame['objects'] if o['type'] == 'bbox')
        meta = database.get_frame_annotations_meta(self.video_uuid, 0)
        res = self.client.post('/api/annotations/zOrder', json={
            'video_uuid': self.video_uuid, 'frame_number': 0,
            'object_id': box['id'], 'action': 'front',
            'expected_version': meta.get('version', 1),
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data['success'])
        objects = data['objects']
        self.assertEqual(objects[-1]['id'], box['id'])
        self.assertEqual([o['z_order'] for o in objects], list(range(len(objects))))
        res = self.client.post('/api/annotations/zOrder', json={
            'video_uuid': self.video_uuid, 'frame_number': 0,
            'object_id': 'does_not_exist', 'action': 'front',
            'expected_version': data['version'],
        })
        self.assertEqual(res.status_code, 400)

    def test_frame_chunk_index_prefetch_endpoints(self):
        res = self.client.get(f'/api/frame/{self.indexed_uuid}/30.jpg')
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.mimetype, 'image/jpeg')
        self.assertTrue(res.data.startswith(b'\xff\xd8'))
        self.assertEqual(res.headers.get('X-Z2YY-Storage-Mode'), 'video')

        res = self.client.get(f'/api/videos/{self.indexed_uuid}/chunks/1')
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.data.startswith(b'Z2YYCHK1'))
        self.assertEqual(res.headers.get('X-Z2YY-Chunk-Index'), '1')
        # 304 on ETag
        etag = res.headers.get('ETag')
        res2 = self.client.get(f'/api/videos/{self.indexed_uuid}/chunks/1',
                               headers={'If-None-Match': etag})
        self.assertEqual(res2.status_code, 304)

        res = self.client.get(f'/api/videos/{self.indexed_uuid}/chunks/1/json')
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertGreaterEqual(len(data['frames_b64']), 1)
        self.assertGreaterEqual(data['meta']['keyframe_byte_offset'], 0)

        res = self.client.get(f'/api/videos/{self.indexed_uuid}/index')
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['storage_mode'], 'video')
        self.assertEqual(data['index']['frame_count'], 60)
        self.assertGreaterEqual(data['index']['keyframe_count'], 2)

        res = self.client.post(f'/api/videos/{self.indexed_uuid}/prefetch',
                               json={'start_frame': 10, 'count': 16})
        self.assertTrue(res.get_json()['success'])
        res = self.client.get(f'/api/videos/{self.indexed_uuid}/cache_stats')
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertGreaterEqual(data['memory']['chunks'], 1)

    def test_media_fallback_serves_indexed_frame(self):
        res = self.client.get(f'/media/frames/{self.indexed_uuid}/frame_00025.jpg')
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.mimetype, 'image/jpeg')

    def test_pointcloud_upload_download(self):
        pcd = b'# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n' \
              b'WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n0 0 0\n1 2 3\n'
        res = self.client.post(
            f'/api/frames/{self.video_uuid}/0/pointcloud',
            data={'pointcloud': (io.BytesIO(pcd), 'cloud.pcd')},
            content_type='multipart/form-data')
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()['success'])
        path = database.get_frame_pointcloud_path(self.video_uuid, 0)
        self.assertTrue(os.path.exists(path))
        res = self.client.get(f'/api/frames/{self.video_uuid}/0/pointcloud')
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data, pcd)
        res = self.client.post(
            f'/api/frames/{self.video_uuid}/0/pointcloud',
            data={'pointcloud': (io.BytesIO(b'x'), 'bad.exe')},
            content_type='multipart/form-data')
        self.assertEqual(res.status_code, 400)

    def test_sync_import_endpoint(self):
        fixture = os.path.join(self.tmp, 'cvat_import')
        from tests.helpers import make_frame_images
        images = make_frame_images(os.path.join(self.tmp, 'import_src'), 2)
        frames = []
        for i, image in enumerate(images):
            ann = sample_annotations()
            frames.append({'video_uuid': 'x', 'frame_number': i, 'image_path': image,
                           'width': 128, 'height': 96, 'annotations': ann})
        target = create_indexed_project(unique_desc('z2yy_webimp'), frames=60)
        self.created.append(target)
        get_exporter('cvat_xml').export(
            fixture, frames, ['car', 'road', 'lane', 'defect', 'sign', 'truck'],
            save_media=True,
            attribute_schemas={'car': [{'name': 'ocr_text', 'input_type': 'text'}]})
        res = self.client.post('/api/import_annotations', json={
            'format': 'auto', 'path': fixture, 'target_video_uuid': target,
            'merge_mode': 'replace', 'sync': True
        })
        self.assertEqual(res.status_code, 200, res.data[:500])
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['result']['resolved_format'], 'cvat_xml')
        self.assertEqual(data['result']['frames_imported'], 2)
        ann = database.get_frame_annotations(target, 0)
        self.assertEqual(len(ann['objects']), 6)
        self.assertEqual(database.get_import_job(data['job_uuid'])['status'], 'COMPLETED')

    def test_backup_create_download_restore_endpoints(self):
        res = self.client.post('/api/backup/create', json={
            'scope': 'project', 'video_uuids': [self.video_uuid],
            'task_uuids': [self.task_uuid], 'media_mode': 'full', 'sync': True
        })
        self.assertEqual(res.status_code, 200, res.data[:500])
        data = res.get_json()
        self.assertTrue(data['success'])
        backup_uuid = data['backup_uuid']
        self.backup_uuids.append(backup_uuid)

        res = self.client.get(f'/api/backup/{backup_uuid}')
        info = res.get_json()['backup']
        self.assertEqual(info['status'], 'READY')
        self.assertTrue(info['manifest']['format'] == 'z2yy_backup')
        res = self.client.get(f'/api/backup/{backup_uuid}/download')
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.data.startswith(b'PK'))
        res = self.client.post('/api/backup/inspect', json={'path': info['file_path']})
        inspect = res.get_json()
        self.assertTrue(inspect['success'])
        self.assertTrue(inspect['has_annotations'])

        res = self.client.post(f'/api/backup/{backup_uuid}/restore', json={
            'conflict_policy': 'duplicate', 'verify_checksums': True, 'sync': True
        })
        self.assertEqual(res.status_code, 200, res.data[:500])
        result = res.get_json()['result']
        self.assertEqual(result['videos_restored'], 1)
        new_uuid = list(result['video_map'].values())[0]
        self.created.append(new_uuid)
        self.assertNotEqual(new_uuid, self.video_uuid)
        self.assertGreaterEqual(len(database.get_frame_annotations(new_uuid, 0)['objects']), 6)

    def test_upload_restore_endpoint(self):
        # Export first via sync endpoint, then upload the archive back.
        res = self.client.post('/api/backup/create', json={
            'scope': 'project', 'video_uuids': [self.video_uuid],
            'media_mode': 'annotations', 'sync': True
        })
        backup_uuid = res.get_json()['backup_uuid']
        self.backup_uuids.append(backup_uuid)
        archive = database.get_backup_archive(backup_uuid)
        with open(archive['file_path'], 'rb') as fh:
            payload = fh.read()
        res = self.client.post(
            '/api/backup/upload_restore',
            data={'archive': (io.BytesIO(payload), 'uploaded.zip'),
                  'conflict_policy': 'duplicate', 'sync': 'true'},
            content_type='multipart/form-data')
        self.assertEqual(res.status_code, 200, res.data[:500])
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['result']['videos_restored'], 1)
        self.backup_uuids.append(data['backup_uuid'])
        self.created.append(list(data['result']['video_map'].values())[0])

    def test_label_and_root_pages_contain_new_ui(self):
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        for marker in ('importAnnotationsModal', 'backupRestoreModal', 'IMPORT_INDUSTRIAL_ANNOTATIONS',
                       'backup/upload_restore', 'Mixed Shapes'):
            self.assertIn(marker, html)

        task_uuid = database.create_annotation_task(
            self.indexed_uuid, 'admin', 'ui-mixed', 0, 59)
        try:
            # Make the indexed project's annotation type mixed for the mixed UI.
            with database.engine.begin() as conn:
                from sqlalchemy import text
                conn.execute(text("UPDATE videos SET annotation_type='mixed' WHERE video_uuid=:u"),
                             {"u": self.indexed_uuid})
            res = self.client.get(f'/labelVideo?task_uuid={task_uuid}')
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            for marker in ('shape-toolbar', 'shape-tool-btn', 'attribute-panel',
                           'attribute-occluded', 'attribute-zorder',
                           'annotator_multishape.js', 'attribute_panel.js',
                           'video_chunk_client.js', 'gop-cache-badge',
                           'CUBOID', 'POINTS', 'ELLIPSE'):
                self.assertIn(marker, html)
        finally:
            database.delete_task(task_uuid)


if __name__ == '__main__':
    unittest.main()
