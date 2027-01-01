"""Phase 2A High-Priority Data Integrity & Robustness Regression Suite."""

import json
import math
import os
import shutil
import sys
import tempfile
import threading
import unittest
import uuid
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import backup_restore
import bbox_writer
import database
import file_storage
import formats
import settings_manager
from annotation_model import AnnotationData, AnnotationObject
from tests.helpers import cleanup_video, create_frame_project, unique_desc


class TestPhase2AHighIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_p2a_')
        cls.created_videos = []

    @classmethod
    def tearDownClass(cls):
        for vu in cls.created_videos:
            cleanup_video(vu)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---------- H-04: Zero-admin protection ----------
    def test_h04_cannot_demote_or_delete_last_active_admin(self):
        # Create an isolated fresh sqlite DB to test zero-admin boundaries without touching prod users
        from sqlalchemy import create_engine
        db_path = os.path.join(self.tmp, 'h04.db')
        fresh_eng = create_engine(f'sqlite:///{db_path}', future=True)
        orig_eng = database.engine
        try:
            database.engine = fresh_eng
            database.init_db()
            admin = database.get_user_by_username('admin')
            # Add a second admin and deactivate it so only 1 ACTIVE admin remains
            uid2 = database.create_user('admin_inactive', 'Pass@1234', 'Inactive Admin', 'admin')
            database.update_user(uid2, is_active=0)

            # Demoting the last active admin MUST fail
            with self.assertRaises(ValueError):
                database.update_user(admin['user_id'], role='annotator')

            # Deactivating the last active admin MUST fail
            with self.assertRaises(ValueError):
                database.update_user(admin['user_id'], is_active=0)

            # Deleting the last active admin (even though an inactive admin exists) MUST fail
            with self.assertRaises(ValueError):
                database.delete_user(admin['user_id'])
        finally:
            database.engine = orig_eng
            fresh_eng.dispose()

    # ---------- H-05 & H-06: Settings concurrency, non-dict rejection, isolated clamps ----------
    def test_h05_06_settings_concurrency_nondict_and_isolated_clamps(self):
        orig_file = settings_manager.SETTINGS_FILE
        tmp_settings = os.path.join(self.tmp, 'settings_test.json')
        settings_manager.SETTINGS_FILE = tmp_settings
        try:
            self.assertTrue(settings_manager.save_settings({'gpu_device': 'cpu'}, overwrite=True))

            # Non-dict MUST return False and leave file intact
            self.assertFalse(settings_manager.save_settings('garbage'))
            self.assertFalse(settings_manager.save_settings(['bad']))
            self.assertEqual(settings_manager.load_settings()['gpu_device'], 'cpu')

            # Multi-threaded concurrent updates must preserve all keys
            errors = []
            def writer(i):
                try:
                    for j in range(15):
                        ok = settings_manager.save_settings({f'k_{i}': j})
                        if not ok:
                            errors.append(f'write failed {i}/{j}')
                except Exception as exc:
                    errors.append(str(exc))

            threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            loaded = settings_manager.load_settings()
            for i in range(6):
                self.assertEqual(loaded.get(f'k_{i}'), 14)

            # One bad field must NOT skip clamping of later fields
            res = settings_manager.sanitize_settings({
                'sam_mask_confidence': 'not_a_number',
                'frame_extraction_jpeg_quality': 9999,
                'gkdt_soft_argmax_tau': -5.0,
            })
            self.assertEqual(res['sam_mask_confidence'], 0.70)
            self.assertEqual(res['frame_extraction_jpeg_quality'], 100)
            self.assertEqual(res['gkdt_soft_argmax_tau'], 0.05)
        finally:
            settings_manager.SETTINGS_FILE = orig_file

    # ---------- H-03: KITTI 3D round-trip preserves (h, w, l) ----------
    def test_h03_kitti_3d_roundtrip_preserves_hwl(self):
        out_dir = os.path.join(self.tmp, 'kitti_3d_rt')
        ann = AnnotationData(objects=[
            AnnotationObject(
                id='c1', type='cuboid', label='Car', bbox=[10, 20, 100, 120],
                cuboid={'dimensions': [1.5, 1.8, 4.2], 'center': [1.0, 2.0, 15.0], 'rotation_y': 0.5},
            )
        ])
        formats.get_exporter('kitti_3d').export(
            out_dir,
            [{'frame_number': 0, 'width': 640, 'height': 480, 'annotations': ann.to_dict()}],
            ['Car'],
            save_media=False,
        )
        bundle = formats.get_importer('kitti_3d').parse(out_dir)
        obj = bundle.sequences[0].frames[0].objects[0]
        self.assertEqual(obj.cuboid['dimensions'], [1.5, 1.8, 4.2])

    # ---------- H-03: Datumaro OBB bridge preserves rotated (w, h) ----------
    def test_h03_datumaro_obb_preserves_true_dimensions(self):
        from formats import datumaro_bridge
        try:
            datumaro_bridge._require_datumaro()
        except Exception:
            self.skipTest('datumaro not installed')
        # 100x50 box rotated 30 degrees around (200, 200)
        ang = math.radians(30)
        ca, sa = math.cos(ang), math.sin(ang)
        hw, hh = 50.0, 25.0
        corners = [
            [200 + (-hw * ca - (-hh) * sa), 200 + (-hw * sa + (-hh) * ca)],
            [200 + (hw * ca - (-hh) * sa), 200 + (hw * sa + (-hh) * ca)],
            [200 + (hw * ca - hh * sa), 200 + (hw * sa + hh * ca)],
            [200 + (-hw * ca - hh * sa), 200 + (-hw * sa + hh * ca)],
        ]
        obj = AnnotationObject(id='o1', type='obb', label='ship', points=corners, angle_deg=30.0)
        dm_ann = datumaro_bridge.annotation_object_to_datumaro(obj, 0)
        self.assertIsNotNone(dm_ann)
        self.assertAlmostEqual(dm_ann.w, 100.0, places=1)
        self.assertAlmostEqual(dm_ann.h, 50.0, places=1)

    # ---------- H-03: Pose exporters skip unknown classes ----------
    def test_h03_pose_exporters_skip_unknown_classes(self):
        from exporters.pose.yolo_pose import YOLOPoseExporter
        from exporters.pose.coco_pose import COCOPoseExporter
        vu = create_frame_project(unique_desc('z2yy_p2a_pose'), frames=1, annotation_type='pose')
        self.created_videos.append(vu)
        ann = AnnotationData(objects=[
            AnnotationObject(id='k1', type='keypoint', label='unknown_cls', bbox=[10, 10, 50, 50],
                             keypoints=[{'x': 20, 'y': 20, 'v': 2}]),
        ])
        frames = [{'video_uuid': vu, 'frame_number': 0, 'width': 128, 'height': 96, 'annotations': ann}]

        yolo_dir = os.path.join(self.tmp, 'pose_yolo')
        YOLOPoseExporter().export(yolo_dir, frames, ['person'], eval_percent=0.0, test_percent=0.0)
        lbl_file = os.path.join(yolo_dir, 'labels', 'train', f'{vu}_00000.txt')
        with open(lbl_file, 'r', encoding='utf-8') as f:
            self.assertEqual(f.read().strip(), '')

        coco_dir = os.path.join(self.tmp, 'pose_coco')
        COCOPoseExporter().export(coco_dir, frames, ['person'])
        with open(os.path.join(coco_dir, 'person_keypoints.json'), 'r', encoding='utf-8') as f:
            self.assertEqual(len(json.load(f)['annotations']), 0)

    # ---------- H-03: Semantic mask renders BOTH bbox and polygon ----------
    def test_h03_semantic_mask_renders_both_bbox_and_polygon(self):
        import cv2
        import numpy as np
        from exporters.segmentation.semantic_mask import process_semantic_frame_worker
        vu = create_frame_project(unique_desc('z2yy_p2a_sem'), frames=1, annotation_type='segmentation')
        self.created_videos.append(vu)
        ann = AnnotationData(objects=[
            AnnotationObject(id='b1', type='bbox', label='box_cls', bbox=[5, 5, 25, 25]),
            AnnotationObject(id='p1', type='polygon', label='poly_cls', points=[[60, 40], [90, 40], [90, 70], [60, 70]]),
        ])
        img_out = os.path.join(self.tmp, 'sem_img')
        msk_out = os.path.join(self.tmp, 'sem_msk')
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(msk_out, exist_ok=True)
        res = process_semantic_frame_worker((
            {'type': 'original', 'video_uuid': vu, 'frame_number': 0, 'annotations': ann},
            img_out, msk_out, {'box_cls': 0, 'poly_cls': 1}, {},
        ))
        self.assertIsNotNone(res)
        mask = cv2.imread(os.path.join(msk_out, f'{vu}_00000.png'), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(int(mask[15, 15]), 1)  # bbox_cls rendered
        self.assertEqual(int(mask[55, 75]), 2)  # poly_cls rendered

    # ---------- H-18: NaN/Inf rejection ----------
    def test_h18_nan_inf_rejected(self):
        rects, labels, _ = bbox_writer.convert_text_to_rects_and_labels('nan,0,10,20,car\ninf,0,10,20,car\n1,2,30,40,dog')
        self.assertEqual(len(rects), 1)
        self.assertEqual(labels, ['dog'])
        with self.assertRaises(ValueError):
            bbox_writer.validate_bboxes_text('nan,0,10,20,car')

        bad_ann = AnnotationData(objects=[
            AnnotationObject(id='n1', type='bbox', label='car', bbox=[float('nan'), 0, 10, 20])
        ])
        with self.assertRaises(ValueError):
            bad_ann.to_json()

    # ---------- H-03: detect_format accuracy ----------
    def test_h03_detect_format_fixes(self):
        empty_dir = os.path.join(self.tmp, 'empty_fmt_dir')
        os.makedirs(empty_dir, exist_ok=True)
        self.assertEqual(formats.detect_format(empty_dir), '')

        z2yy_file = os.path.join(self.tmp, 'annotations.json')
        with open(z2yy_file, 'w', encoding='utf-8') as f:
            json.dump({'format': 'z2yy_json', 'version': 1, 'classes': ['car'], 'frames': []}, f)
        self.assertEqual(formats.detect_format(z2yy_file), 'z2yy_json')

        csv_file = os.path.join(self.tmp, 'annotations.csv')
        with open(csv_file, 'w', encoding='utf-8') as f:
            f.write('image,label,x1,y1,x2,y2\nf1.jpg,car,1,2,30,40\n')
        self.assertEqual(formats.detect_format(csv_file), 'generic_csv')

    # ---------- H-07: Backup empty checksums rejected ----------
    def test_h07_backup_empty_checksums_rejected(self):
        zpath = os.path.join(self.tmp, 'no_checksums.zip')
        with zipfile.ZipFile(zpath, 'w') as zf:
            zf.writestr('manifest.json', json.dumps({'format': backup_restore.BACKUP_FORMAT, 'version': 1, 'checksums': {}}))
        res = backup_restore.validate_checksums(zpath)
        self.assertFalse(res['ok'])
        self.assertEqual(res['failures'][0]['error'], 'missing_checksums')

    # ---------- H-09: bulk_save_frame_annotations syncs class_labels & skips bad inputs ----------
    def test_h09_bulk_save_syncs_class_labels_and_skips_invalid(self):
        vu = create_frame_project(unique_desc('z2yy_p2a_bulk'), frames=2)
        self.created_videos.append(vu)
        new_lbl = f'bulkcls_{uuid.uuid4().hex[:6]}'
        good = AnnotationData(objects=[
            AnnotationObject(id='b1', type='bbox', label=new_lbl, bbox=[1, 2, 20, 30])
        ]).to_json()
        written = database.bulk_save_frame_annotations(vu, [
            (-1, good),
            (0, '{not valid json'),
            (1, '{"objects":[null]}'),
            (0, good),
        ])
        self.assertEqual(written, 1)
        self.assertIn(new_lbl, database.get_all_class_labels(video_uuid=vu))


if __name__ == '__main__':
    unittest.main()
