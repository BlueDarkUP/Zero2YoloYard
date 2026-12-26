import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import uuid
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import backup_restore
import config
import database
import file_storage
from tests.helpers import (
    cleanup_datasets, cleanup_description, cleanup_video, create_frame_project,
    create_indexed_project, sample_annotations, unique_desc,
)


class TestBackupRestore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.created = []
        cls.backups = []
        cls.description = unique_desc('z2yy_bak')
        cls.video_uuid = create_frame_project(cls.description, frames=3)
        cls.created.append(cls.video_uuid)
        ann = sample_annotations()
        database.bulk_save_frame_annotations(cls.video_uuid, [
            (0, ann.to_json()), (1, ann.to_json())
        ])
        database.set_class_attribute_schema('car', [
            {'name': 'ocr_text', 'input_type': 'text', 'default_value': ''},
            {'name': 'color', 'input_type': 'select', 'values': ['red', 'blue']},
        ], video_uuid=cls.video_uuid)
        cls.task_uuid = database.create_annotation_task(
            cls.video_uuid, 'admin', f'{cls.description}_task', 0, 2)
        cls.dataset_uuid = database.create_dataset_entry(
            f'{cls.description}_ds', [cls.video_uuid], int(time.time() * 1000),
            export_format='cvat_xml')
        with database.engine.begin() as conn:
            from sqlalchemy import text
            conn.execute(text("UPDATE videos SET status='READY' WHERE video_uuid=:u"),
                         {"u": cls.video_uuid})
        cls.backup_uuid = database.create_backup_archive('project', cls.description, 'tester')
        cls.backups.append(cls.backup_uuid)
        cls.backup_result = backup_restore.export_backup(
            cls.backup_uuid, scope='project', video_uuids=[cls.video_uuid],
            task_uuids=[cls.task_uuid], options={'media_mode': 'full'},
            created_by='tester')
        cls.backup_path = cls.backup_result['file_path']

    @classmethod
    def tearDownClass(cls):
        cleanup_description('z2yy_bak')
        cleanup_datasets('z2yy_bak')
        for backup_uuid in cls.backups:
            archive = database.get_backup_archive(backup_uuid)
            if archive and archive.get('file_path') and os.path.exists(archive['file_path']):
                try:
                    os.remove(archive['file_path'])
                except OSError:
                    pass
            database.delete_backup_archive(backup_uuid)

    def test_01_export_inspect_checksums(self):
        result = self.backup_result
        self.assertTrue(os.path.exists(result['file_path']))
        manifest = result['manifest']
        self.assertEqual(manifest['format'], 'z2yy_backup')
        self.assertEqual(manifest['summary']['videos'], 1)
        self.assertEqual(manifest['summary']['tasks'], 1)
        self.assertGreaterEqual(manifest['summary']['annotated_frames'], 2)
        self.assertIn('entities.json', manifest['checksums'])
        self.assertTrue(any(name.startswith('data/frames/') for name in manifest['checksums']))
        info = backup_restore.inspect_backup(result['file_path'])
        self.assertTrue(info['has_annotations'])
        self.assertGreater(info['entry_count'], 3)
        checks = backup_restore.validate_checksums(result['file_path'])
        self.assertTrue(checks['ok'], checks)
        self.assertGreater(checks['checked'], 3)
        with zipfile.ZipFile(result['file_path']) as zf:
            names = zf.namelist()
            self.assertIn('entities.json', names)
            self.assertIn('annotations.jsonl.gz', names)

    def test_02_restore_duplicate_and_compare(self):
        result = backup_restore.restore_backup(
            self.backup_uuid, zip_path=self.backup_path,
            options={'conflict_policy': 'duplicate', 'verify_checksums': True})
        self.assertEqual(result['videos_restored'], 1)
        self.assertEqual(result['tasks_restored'], 1)
        self.assertGreaterEqual(result['annotated_frames_restored'], 2)
        new_uuid = list(result['video_map'].values())[0]
        self.created.append(new_uuid)
        self.assertNotEqual(new_uuid, self.video_uuid)
        video = database.get_video_entity(new_uuid)
        self.assertEqual(video['frame_count'], 3)
        self.assertTrue(video['description'].startswith(self.description))
        ann = database.get_frame_annotations(new_uuid, 0)
        self.assertEqual(len(ann['objects']), 6)
        types = {o['type'] for o in ann['objects']}
        self.assertTrue({'bbox', 'polygon', 'polyline', 'points', 'ellipse', 'cuboid'} <= types)
        car = next(o for o in ann['objects'] if o['label'] == 'car')
        self.assertTrue(car['occluded'])
        self.assertEqual(car['attributes']['ocr_text'], 'ABC-123')
        self.assertEqual(car['z_order'], 2)
        schema = database.get_class_attribute_schema('car', video_uuid=new_uuid)
        self.assertEqual([s['name'] for s in schema], ['ocr_text', 'color'])
        tasks = database.get_tasks_for_video(new_uuid)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]['assigned_to'], 'admin')
        for i in range(3):
            self.assertTrue(os.path.exists(file_storage.get_frame_path(new_uuid, i)))
        datasets = [d for d in database.get_dataset_list()
                    if new_uuid in json.loads(d.get('video_uuids') or '[]')]
        self.assertEqual(len(datasets), 1)

    def test_03_restore_overwrite(self):
        result = backup_restore.restore_backup(
            self.backup_uuid, zip_path=self.backup_path,
            options={'conflict_policy': 'overwrite', 'verify_checksums': True})
        self.assertEqual(result['videos_restored'], 1)
        # Overwrite keeps the original UUID and replaces its annotations/media.
        ann = database.get_frame_annotations(self.video_uuid, 1)
        self.assertEqual(len(ann['objects']), 6)
        self.assertTrue(os.path.exists(file_storage.get_frame_path(self.video_uuid, 2)))

    def test_04_checksum_tamper_detection(self):
        tampered = os.path.join(config.STORAGE_DIR, 'backups', f'tamper_{uuid.uuid4().hex}.zip')
        shutil.copy2(self.backup_path, tampered)
        try:
            # Corrupt one byte inside a media entry without touching the zip directory.
            with zipfile.ZipFile(tampered, 'r') as zf:
                media_names = [n for n in zf.namelist() if n.startswith('data/frames/')]
                self.assertTrue(media_names)
                target = media_names[0]
                data = bytearray(zf.read(target))
            data[0] ^= 0xFF
            # Rebuild the archive with the corrupted entry.
            with zipfile.ZipFile(self.backup_path, 'r') as src:
                with zipfile.ZipFile(tampered + '.new', 'w', zipfile.ZIP_DEFLATED) as dst:
                    for name in src.namelist():
                        payload = bytes(data) if name == target else src.read(name)
                        dst.writestr(name, payload)
            os.replace(tampered + '.new', tampered)
            checks = backup_restore.validate_checksums(tampered)
            self.assertFalse(checks['ok'])
            self.assertTrue(any(f['error'] == 'checksum_mismatch' for f in checks['failures']))
            with self.assertRaises(ValueError):
                backup_restore.restore_backup('', zip_path=tampered,
                                              options={'conflict_policy': 'duplicate',
                                                       'verify_checksums': True})
        finally:
            if os.path.exists(tampered):
                os.remove(tampered)

    def test_05_restore_indexed_video(self):
        description = unique_desc('z2yy_bakvid')
        indexed_uuid = create_indexed_project(description, frames=90)
        self.created.append(indexed_uuid)
        backup_uuid = database.create_backup_archive('task', description, 'tester')
        self.backups.append(backup_uuid)
        result = backup_restore.export_backup(
            backup_uuid, scope='task', video_uuids=[indexed_uuid],
            options={'media_mode': 'full'}, created_by='tester')
        restore = backup_restore.restore_backup(
            backup_uuid, zip_path=result['file_path'],
            options={'conflict_policy': 'duplicate'})
        new_uuid = list(restore['video_map'].values())[0]
        self.created.append(new_uuid)
        video = database.get_video_entity(new_uuid)
        self.assertEqual(video['storage_mode'], 'video')
        self.assertEqual(video['frame_count'], 90)
        for name in ('manifest.jsonl', 'index.json', 'gop_index.json.gz'):
            self.assertTrue(os.path.exists(os.path.join(
                config.STORAGE_DIR, 'video_index', new_uuid, name)), name)
        from video_index import get_video_index_service
        jpeg = get_video_index_service().get_frame_jpeg(new_uuid, 60)
        self.assertTrue(jpeg.startswith(b'\xff\xd8'))


if __name__ == '__main__':
    unittest.main()
