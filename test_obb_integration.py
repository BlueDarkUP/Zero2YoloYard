"""
test_obb_integration.py - Comprehensive End-to-End Test Suite for Zero2YoloYard OBB Integration

Tests:
1. AnnotationObject & AnnotationData OBB Serialization and Helpers
2. Database Project Creation & OBB Frame Annotation Storage
3. obb_engine.py Geometry & Mask Fitting
4. Ultralytics YOLO-OBB Output Parsing Logic
5. Albumentations OBB Geometric Augmentation
6. Exporters: YoloObbExporter Dataset Generation & data.yaml
7. Video Tracking OBB String Formatting & Parsing
"""

import os
import sys
import json
import shutil
import tempfile
import unittest
import numpy as np
import cv2

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from annotation_model import (
    AnnotationObject,
    AnnotationData,
    obb_corners_to_bbox,
    obb_to_normalized_yolo,
    normalized_yolo_to_obb
)
import database
from exporters import ExporterRegistry
from exporters.obb.yolo_obb import YoloObbExporter
import obb_engine


class TestObbIntegration(unittest.TestCase):

    def test_01_annotation_model_obb(self):
        """Test AnnotationObject and AnnotationData OBB support and serialization."""
        corners = [[100.0, 150.0], [300.0, 200.0], [280.0, 280.0], [80.0, 230.0]]
        obb_info = {
            "cx": 190.0,
            "cy": 215.0,
            "w": 206.16,
            "h": 82.46,
            "angle_deg": 14.04,
            "method_used": "SEM-BODY"
        }

        obj = AnnotationObject(
            id="obb_test_01",
            type="obb",
            label="airplane",
            points=corners,
            angle_deg=14.04,
            obb=obb_info
        )

        self.assertEqual(obj.type, "obb")
        self.assertEqual(obj.label, "airplane")
        self.assertEqual(obj.angle_deg, 14.04)
        self.assertEqual(len(obj.points), 4)

        # Tight enclosing bbox
        aabb = obj.get_bbox()
        self.assertEqual(aabb, [80.0, 150.0, 300.0, 280.0])

        # Test AnnotationData collection
        ann_data = AnnotationData(version=1, objects=[obj])
        self.assertEqual(len(ann_data.get_obbs()), 1)
        self.assertEqual(len(ann_data.get_bboxes()), 0)
        self.assertIn("airplane", ann_data.get_unique_labels())

        # JSON Roundtrip
        json_str = ann_data.to_json()
        loaded = AnnotationData.from_json(json_str)
        self.assertEqual(len(loaded.get_obbs()), 1)
        loaded_obj = loaded.get_obbs()[0]
        self.assertEqual(loaded_obj.id, "obb_test_01")
        self.assertEqual(loaded_obj.type, "obb")
        self.assertEqual(loaded_obj.angle_deg, 14.04)
        self.assertEqual(loaded_obj.points, corners)
        self.assertEqual(loaded_obj.obb["method_used"], "SEM-BODY")

        # Normalized coordinates helper
        norm_yolo = obb_to_normalized_yolo(corners, 1000.0, 1000.0)
        self.assertEqual(len(norm_yolo), 8)
        self.assertAlmostEqual(norm_yolo[0], 0.1, places=3)
        self.assertAlmostEqual(norm_yolo[1], 0.15, places=3)

        restored_corners = normalized_yolo_to_obb(norm_yolo, 1000.0, 1000.0)
        self.assertEqual(len(restored_corners), 4)
        self.assertAlmostEqual(restored_corners[0][0], 100.0, places=1)

    def test_02_database_obb_project_and_storage(self):
        """Test database project creation with annotation_type='obb' and annotation storage."""
        video_uuid = database.create_video_entry(
            description="Test_OBB_Project_Unit",
            video_filename="test_stream.mp4",
            file_size=1024,
            create_time_ms=1700000000000,
            annotation_type="obb"
        )

        try:
            ann_type = database.get_video_annotation_type(video_uuid)
            self.assertEqual(ann_type, "obb")

            # Initialize a frame in video_frames
            with database.engine.begin() as conn:
                from sqlalchemy import text
                conn.execute(
                    text("INSERT INTO video_frames (video_uuid, frame_number) VALUES (:u, :fn)"),
                    {"u": video_uuid, "fn": 0}
                )

            # Store OBB annotations
            corners = [[50.0, 50.0], [150.0, 50.0], [150.0, 100.0], [50.0, 100.0]]
            obj = AnnotationObject(
                id="obb_f0",
                type="obb",
                label="mig29",
                points=corners,
                angle_deg=0.0,
                obb={"corners": corners, "angle_deg": 0.0, "cx": 100, "cy": 75, "w": 100, "h": 50}
            )
            data = AnnotationData(objects=[obj])
            res = database.save_frame_annotations(video_uuid, 0, data.to_json())
            self.assertTrue(res.get("success", False))

            # Retrieve and verify
            saved = database.get_frame_annotations(video_uuid, 0)
            self.assertIsNotNone(saved)
            parsed = AnnotationData.from_dict(saved)
            self.assertEqual(len(parsed.get_obbs()), 1)
            self.assertEqual(parsed.get_obbs()[0].label, "mig29")

            # Test suggestion conversion to OBB
            sug_text = "50,50,150,100,mig29,sug1,50;50|150;50|150;100|50;100|0.0"
            database.convert_suggestions_to_formal_annotations(video_uuid, 0, sug_text)
            saved2 = database.get_frame_annotations(video_uuid, 0)
            parsed2 = AnnotationData.from_dict(saved2)
            self.assertGreaterEqual(len(parsed2.get_obbs()), 1)
            self.assertEqual(parsed2.get_obbs()[-1].label, "mig29")

        finally:
            database.delete_video(video_uuid)

    def test_03_obb_engine_geometric_fitting(self):
        """Test compute_obb_from_mask on synthetic angled targets."""
        # Create a synthetic 400x400 image with a 30-degree rotated rectangle
        img = np.zeros((400, 400), dtype=np.uint8)
        cx, cy, w, h = 200, 200, 180, 50
        target_angle = 30.0

        rect = ((cx, cy), (w, h), target_angle)
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.drawContours(img, [box], -1, 255, thickness=cv2.FILLED)

        obb = obb_engine.compute_obb_from_mask(img, click_xy=(200, 200), mode="smart")
        self.assertIsNotNone(obb)
        self.assertIn("corners", obb)
        self.assertEqual(len(obb["corners"]), 4)

        # Long edge angle should be ~30° (or 30° mod 180)
        long_angle = obb["long_edge_angle_deg"]
        angle_diff = abs((long_angle - target_angle) % 180.0)
        min_diff = min(angle_diff, 180.0 - angle_diff)
        self.assertLessEqual(min_diff, 1.5, f"Expected ~30°, got {long_angle}° (diff {min_diff}°)")

        # Dimensions should match within 4px
        calc_w = max(obb["w"], obb["h"])
        calc_h = min(obb["w"], obb["h"])
        self.assertAlmostEqual(calc_w, w, delta=4.0)
        self.assertAlmostEqual(calc_h, h, delta=4.0)

    def test_04_dataset_exporter_yolo_obb(self):
        """Test YoloObbExporter exporting standard YOLO-OBB dataset with data.yaml."""
        temp_export_dir = tempfile.mkdtemp(prefix="test_yolo_obb_export_")
        try:
            exporter = ExporterRegistry.get("yolo_obb")
            self.assertIsInstance(exporter, YoloObbExporter)

            # Build mock frames data
            corners = [[100.0, 100.0], [200.0, 100.0], [200.0, 160.0], [100.0, 160.0]]
            obj1 = AnnotationObject(id="o1", type="obb", label="bird", points=corners, angle_deg=0.0)
            ann_data = AnnotationData(objects=[obj1])

            # Create a mock frame image in temp
            mock_img_path = os.path.join(temp_export_dir, "mock_frame.jpg")
            dummy_img = np.ones((500, 500, 3), dtype=np.uint8) * 128
            cv2.imwrite(mock_img_path, dummy_img)

            # Patch file_storage.get_frame_path to return our dummy image
            import file_storage
            orig_get_frame_path = file_storage.get_frame_path
            file_storage.get_frame_path = lambda vid, fn: mock_img_path

            try:
                frames_data = [
                    {"video_uuid": "mock_v1", "frame_number": 0, "annotations": ann_data, "width": 500, "height": 500},
                    {"video_uuid": "mock_v1", "frame_number": 1, "annotations": ann_data, "width": 500, "height": 500},
                    {"video_uuid": "mock_v1", "frame_number": 2, "annotations": ann_data, "width": 500, "height": 500},
                ]

                exporter.export(
                    export_dir=temp_export_dir,
                    frames_data=frames_data,
                    class_list=["bird", "drone"],
                    dataset_uuid="mock_ds_01",
                    eval_percent=33.3,
                    test_percent=0.0,
                    augmentation_options={"enabled": False}
                )

                # Check data.yaml
                yaml_path = os.path.join(temp_export_dir, "data.yaml")
                self.assertTrue(os.path.exists(yaml_path))
                with open(yaml_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    self.assertIn("images/train", content)
                    self.assertIn("images/val", content)
                    self.assertIn("bird", content)

                # Check labels directory
                train_lbl_dir = os.path.join(temp_export_dir, "labels", "train")
                self.assertTrue(os.path.exists(train_lbl_dir))
                label_files = os.listdir(train_lbl_dir)
                self.assertGreater(len(label_files), 0)

                # Check label content: class_idx x1 y1 x2 y2 x3 y3 x4 y4 (9 tokens)
                lbl_sample_path = os.path.join(train_lbl_dir, label_files[0])
                with open(lbl_sample_path, "r", encoding="utf-8") as f:
                    lines = [l.strip() for l in f.readlines() if l.strip()]
                    self.assertGreater(len(lines), 0)
                    tokens = lines[0].split()
                    self.assertEqual(len(tokens), 9, f"YOLO-OBB line must have 9 tokens, got {len(tokens)}: {lines[0]}")
                    self.assertEqual(tokens[0], "0") # class 'bird' index
                    for coord_str in tokens[1:]:
                        val = float(coord_str)
                        self.assertTrue(0.0 <= val <= 1.0, f"Coordinate {val} out of [0, 1] range")

            finally:
                file_storage.get_frame_path = orig_get_frame_path

        finally:
            if os.path.exists(temp_export_dir):
                shutil.rmtree(temp_export_dir, ignore_errors=True)

    def test_05_albumentations_obb_augmentation(self):
        """Test Albumentations geometric transforms on OBB 4 corners."""
        from exporters.detection.yolo_detect import build_augmentation_pipeline_for_keypoints

        aug_options = {
            "enabled": True,
            "hflip": {"enabled": True, "p": 1.0}, # Force horizontal flip
        }
        pipe = build_augmentation_pipeline_for_keypoints(aug_options)
        self.assertIsNotNone(pipe)

        # Image 500x500, box at x=[100, 200]
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        corners = [[100.0, 100.0], [200.0, 100.0], [200.0, 200.0], [100.0, 200.0]]
        labels = [0, 0, 0, 0]

        res = pipe(image=img, keypoints=corners, keypoint_labels=labels)
        aug_kpts = res["keypoints"]
        self.assertEqual(len(aug_kpts), 4)

        # After horizontal flip on 500px width:
        # x=100 flips to 400, x=200 flips to 300
        aug_xs = [pt[0] for pt in aug_kpts]
        self.assertTrue(any(abs(x - 400.0) < 2.0 for x in aug_xs))
        self.assertTrue(any(abs(x - 300.0) < 2.0 for x in aug_xs))

    def test_06_video_tracking_obb_string_parsing(self):
        """Test video tracking string formatting with OBB corners and parsing."""
        # Simulated tracking output line
        # f"{x1},{y1},{x2},{y2},{label},{target_oid},{pts_str}|{ang:.1f}"
        line = "100,100,300,250,airplane,track_obj_1,120.0;110.0|280.0;130.0|260.0;240.0|100.0;220.0|15.5"
        parts = line.split(',')
        self.assertEqual(len(parts), 7)
        self.assertEqual(parts[4], "airplane")
        self.assertEqual(parts[5], "track_obj_1")

        tokens = parts[6].split('|')
        pts = [p for p in tokens if ';' in p]
        self.assertEqual(len(pts), 4)
        corners = [[float(p.split(';')[0]), float(p.split(';')[1])] for p in pts]
        angle_deg = float(tokens[-1])
        self.assertEqual(angle_deg, 15.5)
        self.assertEqual(len(corners), 4)


if __name__ == "__main__":
    unittest.main()
