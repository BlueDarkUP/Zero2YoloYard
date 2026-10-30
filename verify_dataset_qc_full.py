import os
import cv2
import json
import uuid
import shutil
import unittest
import numpy as np
import torch
from PIL import Image

import ai_models
import database
import file_storage
import settings_manager
from app import app


class FullDatasetQCVerification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print("\n" + "=" * 80)
        print(">>> STARTING COMPREHENSIVE DATASET AI QC VERIFICATION SUITE <<<")
        print("=" * 80 + "\n")
        cls.created_video_uuids = []
        cls.created_dataset_uuids = []

    @classmethod
    def tearDownClass(cls):
        print("\n" + "=" * 80)
        print(">>> CLEANING UP ALL TEST ARTIFACTS AND DATABASE ENTRIES <<<")
        print("=" * 80)
        with database.engine.begin() as conn:
            for ds_uuid in cls.created_dataset_uuids:
                conn.execute(database.text("DELETE FROM datasets WHERE dataset_uuid = :u"), {"u": ds_uuid})
            for v_uuid in cls.created_video_uuids:
                conn.execute(database.text("DELETE FROM video_frames WHERE video_uuid = :u"), {"u": v_uuid})
                conn.execute(database.text("DELETE FROM videos WHERE video_uuid = :u"), {"u": v_uuid})

        for v_uuid in cls.created_video_uuids:
            try:
                f_dir = file_storage.get_frame_dir(v_uuid)
                if os.path.exists(f_dir):
                    shutil.rmtree(f_dir)
            except Exception:
                pass

        ai_models.clear_mobilenet_qc_cache()
        print(">>> CLEANUP COMPLETE. NO RESIDUALS LEFT. <<<\n")

    def _create_test_video(self, annotation_type="detection"):
        v_uuid = f"test_vid_{uuid.uuid4().hex[:10]}"
        database.create_video_entry(f"QC Test Video {v_uuid}", "test.mp4", 1024, 0, annotation_type=annotation_type)
        with database.engine.begin() as conn:
            conn.execute(
                database.text("UPDATE videos SET video_uuid = :u WHERE description = :d"),
                {"u": v_uuid, "d": f"QC Test Video {v_uuid}"}
            )
        self.__class__.created_video_uuids.append(v_uuid)
        frames_dir = file_storage.get_frame_dir(v_uuid)
        os.makedirs(frames_dir, exist_ok=True)
        return v_uuid

    def _create_test_dataset(self, video_uuids, export_format="yolo_v8_detection"):
        ds_uuid = database.create_dataset_entry(
            f"QC Test Dataset {uuid.uuid4().hex[:6]}",
            video_uuids,
            0,
            export_format=export_format
        )
        self.__class__.created_dataset_uuids.append(ds_uuid)
        return ds_uuid

    # -------------------------------------------------------------------------
    # SUITE 1: Low-level Component & Defensive Tests
    # -------------------------------------------------------------------------
    def test_01_color_histogram_computations(self):
        print("\n[TEST 1] Testing calculate_color_histogram edge cases...")
        img = np.zeros((120, 120, 3), dtype=np.uint8)
        img[20:80, 20:80] = (0, 255, 0) # Green

        # Standard box
        hist = ai_models.calculate_color_histogram(img, [20, 20, 80, 80])
        self.assertIsNotNone(hist)
        self.assertEqual(len(hist), 256)
        self.assertTrue(np.all(hist >= 0.0) and np.all(hist <= 1.0))

        # Float string box coordinates
        hist_float_strs = ai_models.calculate_color_histogram(img, ["20.5", "20.2", "79.8", "79.9"])
        self.assertIsNotNone(hist_float_strs)
        self.assertEqual(len(hist_float_strs), 256)

        # Degenerate boxes (width or height <= 0)
        self.assertIsNone(ai_models.calculate_color_histogram(img, [30, 30, 30, 50]))
        self.assertIsNone(ai_models.calculate_color_histogram(img, [30, 30, 50, 30]))
        self.assertIsNone(ai_models.calculate_color_histogram(img, [50, 50, 30, 30]))

        # Fully out-of-bounds box
        self.assertIsNone(ai_models.calculate_color_histogram(img, [-100, -100, -10, -10]))
        self.assertIsNone(ai_models.calculate_color_histogram(img, [200, 200, 300, 300]))

        # None or empty image
        self.assertIsNone(ai_models.calculate_color_histogram(None, [10, 10, 50, 50]))
        self.assertIsNone(ai_models.calculate_color_histogram(np.empty((0, 0, 3), dtype=np.uint8), [10, 10, 50, 50]))
        print("  -> calculate_color_histogram passed all defensive tests.")

    def test_02_mobilenet_extractor_and_caching(self):
        print("\n[TEST 2] Testing extract_mobilenet_features and model lifecycle...")
        original_settings = settings_manager.load_settings()
        try:
            settings_manager.save_settings({"mobilenet_model_name": "mobilenet_v3_large"})
            ai_models.clear_mobilenet_qc_cache()
            img = Image.new("RGB", (256, 256), color=(200, 100, 50))
            rects = [
                [10, 10, 100, 100],
                [50, 50, 200, 150],
                [-50, -50, 500, 500] # Extreme coords to test clamp defense
            ]

            # Extract features (large: 960 dim)
            features = ai_models.extract_mobilenet_features(img, rects)
            self.assertIsNotNone(features)
            self.assertEqual(features.shape, (3, 960))
            self.assertEqual(features.device.type, 'cpu')
            self.assertFalse(torch.isnan(features).any())

            # Test empty rects
            self.assertIsNone(ai_models.extract_mobilenet_features(img, []))

            # Test switching to mobilenet_v3_small (576 dim) via settings
            settings_manager.save_settings({"mobilenet_model_name": "mobilenet_v3_small"})
            ai_models.clear_mobilenet_qc_cache()
            small_features = ai_models.extract_mobilenet_features(img, [[20, 20, 80, 80]])
            self.assertIsNotNone(small_features)
            self.assertEqual(small_features.shape, (1, 576))
            print("  -> Switched to mobilenet_v3_small (576-dim) successfully.")

            # Test model cache clear
            ai_models.clear_mobilenet_qc_cache()
            self.assertIsNone(ai_models._mobilenet_qc_cache["model"])
        finally:
            settings_manager.save_settings(original_settings)
            ai_models.clear_mobilenet_qc_cache()
            print("  -> Restored mobilenet_v3_large successfully.")

    # -------------------------------------------------------------------------
    # SUITE 2: End-to-End BBox Object Detection QC
    # -------------------------------------------------------------------------
    def test_03_detection_bbox_semantic_outlier(self):
        print("\n[TEST 3] Testing BBox detection dataset semantic labeling outlier detection...")
        v_uuid = self._create_test_video(annotation_type="detection")

        # Create two distinct visual patterns:
        # Class "circle_shape": drawn filled circles (6 instances)
        # Class "grid_shape": drawn filled grids/crosses (6 instances)
        # Outlier: Frame 3 is labeled "circle_shape" but drawn as "grid_shape"
        for i in range(12):
            img = np.zeros((200, 200, 3), dtype=np.uint8)
            if i < 6:
                label = "circle_shape"
                if i == 3:
                    # Semantic outlier!
                    cv2.rectangle(img, (40, 40), (160, 160), (255, 255, 255), -1)
                    cv2.line(img, (40, 100), (160, 100), (0, 0, 0), 8)
                    cv2.line(img, (100, 40), (100, 160), (0, 0, 0), 8)
                else:
                    cv2.circle(img, (100, 100), 50, (255, 255, 255), -1)
            else:
                label = "grid_shape"
                cv2.rectangle(img, (40, 40), (160, 160), (255, 255, 255), -1)
                cv2.line(img, (40, 100), (160, 100), (0, 0, 0), 8)
                cv2.line(img, (100, 40), (100, 160), (0, 0, 0), 8)

            f_path = file_storage.get_frame_path(v_uuid, i)
            cv2.imwrite(f_path, img)

            bboxes_text = f"30,30,170,170,{label}\n"
            with database.engine.begin() as conn:
                conn.execute(database.text("""
                    INSERT INTO video_frames (video_uuid, frame_number, bboxes_text)
                    VALUES (:u, :fn, :bt)
                """), {"u": v_uuid, "fn": i, "bt": bboxes_text})

        ds_uuid = self._create_test_dataset([v_uuid], export_format="yolo_v8_detection")

        outliers, bboxes, msg = ai_models.check_dataset_consistency(ds_uuid, enable_color_check=False)
        print(f"  -> BBox QC Detected Outliers: {outliers}")
        print(f"  -> Message: {msg}")

        self.assertEqual(len(bboxes), 12)
        self.assertIn(3, outliers, "Frame 3 (semantic outlier) should be flagged!")
        self.assertNotIn(0, outliers)
        self.assertNotIn(7, outliers)
        print("  -> Detection BBox semantic review verified successfully.")

    # -------------------------------------------------------------------------
    # SUITE 3: End-to-End Segmentation (Seg / Polygon) QC
    # -------------------------------------------------------------------------
    def test_04_segmentation_polygon_qc(self):
        print("\n[TEST 4] Testing Segmentation (Seg / Polygon) dataset quality audit...")
        v_uuid = self._create_test_video(annotation_type="segmentation")

        # 6 diamond polygons labeled "diamond", 6 hexagon polygons labeled "hexagon"
        # Frame 2 is a hexagon mislabeled as "diamond"
        for i in range(12):
            img = np.zeros((200, 200, 3), dtype=np.uint8)
            if i < 6:
                label = "diamond"
                if i == 2:
                    # Semantic outlier: hexagon polygon
                    poly = [[100, 40], [150, 70], [150, 130], [100, 160], [50, 130], [50, 70]]
                else:
                    poly = [[100, 40], [160, 100], [100, 160], [40, 100]]
            else:
                label = "hexagon"
                poly = [[100, 40], [150, 70], [150, 130], [100, 160], [50, 130], [50, 70]]

            pts = np.array(poly, np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(img, [pts], (220, 220, 220))

            f_path = file_storage.get_frame_path(v_uuid, i)
            cv2.imwrite(f_path, img)

            ann_json = json.dumps({
                "version": 1,
                "objects": [{
                    "id": f"poly_{i}",
                    "type": "polygon",
                    "label": label,
                    "polygon": poly
                }]
            })
            with database.engine.begin() as conn:
                conn.execute(database.text("""
                    INSERT INTO video_frames (video_uuid, frame_number, annotations_json)
                    VALUES (:u, :fn, :aj)
                """), {"u": v_uuid, "fn": i, "aj": ann_json})

        ds_uuid = self._create_test_dataset([v_uuid], export_format="yolo_v8_segmentation")

        outliers, bboxes, msg = ai_models.check_dataset_consistency(ds_uuid, enable_color_check=False)
        print(f"  -> Seg QC Detected Outliers: {outliers}")
        print(f"  -> Message: {msg}")

        self.assertEqual(len(bboxes), 12)
        self.assertIn(2, outliers, "Frame 2 (polygon mislabel) should be flagged!")
        print("  -> Segmentation Seg / Polygon quality audit verified successfully.")

    # -------------------------------------------------------------------------
    # SUITE 4: Dual-Channel Strict Color Check (HSV)
    # -------------------------------------------------------------------------
    def test_05_color_consistency_toggle(self):
        print("\n[TEST 5] Testing HSV Strict Color consistency toggle...")
        v_uuid = self._create_test_video(annotation_type="detection")

        # Two classes with IDENTICAL geometry (same square):
        # Class "red_part" (pure red BGR: 0, 0, 255)
        # Class "blue_part" (pure blue BGR: 255, 0, 0)
        # Outlier: Frame 4 is labeled "red_part" but drawn as blue!
        for i in range(12):
            img = np.zeros((200, 200, 3), dtype=np.uint8)
            if i < 6:
                label = "red_part"
                color = (255, 0, 0) if i == 4 else (0, 0, 255) # Frame 4 is blue outlier
            else:
                label = "blue_part"
                color = (255, 0, 0)

            cv2.rectangle(img, (40, 40), (160, 160), color, -1)
            f_path = file_storage.get_frame_path(v_uuid, i)
            cv2.imwrite(f_path, img)

            bboxes_text = f"40,40,160,160,{label}\n"
            with database.engine.begin() as conn:
                conn.execute(database.text("""
                    INSERT INTO video_frames (video_uuid, frame_number, bboxes_text)
                    VALUES (:u, :fn, :bt)
                """), {"u": v_uuid, "fn": i, "bt": bboxes_text})

        ds_uuid = self._create_test_dataset([v_uuid], export_format="yolo_v8_detection")

        # 1. With enable_color_check = True -> Frame 4 MUST be detected
        outliers_with_color, _, msg_color = ai_models.check_dataset_consistency(ds_uuid, enable_color_check=True)
        print(f"  -> With Color Check Enabled: {outliers_with_color}")
        self.assertIn(4, outliers_with_color, "Color outlier frame 4 must be caught!")

        # 2. With enable_color_check = False -> Since geometry is identical, semantic-only should NOT flag it
        outliers_no_color, _, msg_no_color = ai_models.check_dataset_consistency(ds_uuid, enable_color_check=False)
        print(f"  -> With Color Check Disabled: {outliers_no_color}")
        self.assertNotIn(4, outliers_no_color, "When color check is disabled, pure color difference shouldn't trigger.")

        print("  -> Color consistency toggle behavior verified perfectly.")

    # -------------------------------------------------------------------------
    # SUITE 5: Mixed Annotations Support (JSON + Text)
    # -------------------------------------------------------------------------
    def test_06_mixed_annotations_format(self):
        print("\n[TEST 6] Testing mixed formats (annotations_json + bboxes_text)...")
        v_uuid = self._create_test_video(annotation_type="detection")

        for i in range(10):
            img = np.zeros((150, 150, 3), dtype=np.uint8)
            cv2.rectangle(img, (20, 20), (120, 120), (100, 150, 200), -1)
            f_path = file_storage.get_frame_path(v_uuid, i)
            cv2.imwrite(f_path, img)

            label = "alpha" if i < 5 else "beta"

            if i % 2 == 0:
                # Even frames use annotations_json
                ann_json = json.dumps({
                    "version": 1,
                    "objects": [{
                        "id": f"box_{i}",
                        "type": "bbox",
                        "label": label,
                        "bbox": [20, 20, 120, 120]
                    }]
                })
                with database.engine.begin() as conn:
                    conn.execute(database.text("""
                        INSERT INTO video_frames (video_uuid, frame_number, annotations_json)
                        VALUES (:u, :fn, :aj)
                    """), {"u": v_uuid, "fn": i, "aj": ann_json})
            else:
                # Odd frames use bboxes_text
                bboxes_text = f"20,20,120,120,{label}\n"
                with database.engine.begin() as conn:
                    conn.execute(database.text("""
                        INSERT INTO video_frames (video_uuid, frame_number, bboxes_text)
                        VALUES (:u, :fn, :bt)
                    """), {"u": v_uuid, "fn": i, "bt": bboxes_text})

        ds_uuid = self._create_test_dataset([v_uuid], export_format="yolo_v8_detection")

        outliers, bboxes, msg = ai_models.check_dataset_consistency(ds_uuid, enable_color_check=True)
        self.assertEqual(len(bboxes), 10, "All 10 mixed frames must be parsed!")
        print(f"  -> Successfully parsed {len(bboxes)} mixed format instances.")

    # -------------------------------------------------------------------------
    # SUITE 6: Task-Type Rejection & Edge Cases
    # -------------------------------------------------------------------------
    def test_07_rejection_and_edge_cases(self):
        print("\n[TEST 7] Testing task-type rejection and boundary conditions...")

        # 1. Pose Dataset Rejection
        v_pose = self._create_test_video(annotation_type="pose")
        ds_pose = self._create_test_dataset([v_pose], export_format="yolo_v8_pose")
        outliers, _, msg = ai_models.check_dataset_consistency(ds_pose)
        self.assertEqual(outliers, set())
        self.assertIn("only supported for object detection", msg.lower())
        print("  -> Pose dataset correctly rejected.")

        # 2. Classification Dataset Rejection
        v_cls = self._create_test_video(annotation_type="classification")
        ds_cls = self._create_test_dataset([v_cls], export_format="yolo_cls")
        outliers, _, msg = ai_models.check_dataset_consistency(ds_cls)
        self.assertEqual(outliers, set())
        self.assertIn("only supported for object detection", msg.lower())
        print("  -> Classification dataset correctly rejected.")

        # 3. Non-existent Dataset
        outliers, _, msg = ai_models.check_dataset_consistency("totally-unknown-uuid")
        self.assertIsNone(outliers)
        self.assertIn("not found", msg.lower())
        print("  -> Missing dataset correctly handled.")

        # 4. Empty Dataset (0 labeled frames)
        v_empty = self._create_test_video(annotation_type="detection")
        ds_empty = self._create_test_dataset([v_empty], export_format="yolo_v8_detection")
        outliers, bboxes, msg = ai_models.check_dataset_consistency(ds_empty)
        self.assertEqual(outliers, set())
        self.assertEqual(bboxes, [])
        self.assertIn("no labeled", msg.lower())
        print("  -> Empty dataset correctly handled.")

        # 5. Single Class Dataset (Should not crash due to no cross-class comparison)
        v_single = self._create_test_video(annotation_type="detection")
        for i in range(6):
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            f_path = file_storage.get_frame_path(v_single, i)
            cv2.imwrite(f_path, img)
            with database.engine.begin() as conn:
                conn.execute(database.text("""
                    INSERT INTO video_frames (video_uuid, frame_number, bboxes_text)
                    VALUES (:u, :fn, '10,10,80,80,lone_class\\n')
                """), {"u": v_single, "fn": i})
        ds_single = self._create_test_dataset([v_single], export_format="yolo_v8_detection")
        outliers, bboxes, msg = ai_models.check_dataset_consistency(ds_single, enable_color_check=True)
        self.assertEqual(outliers, set())
        self.assertEqual(len(bboxes), 6)
        print("  -> Single-class dataset correctly processed without crash.")

        # 6. Small Class (< 5 instances)
        v_small = self._create_test_video(annotation_type="detection")
        for i in range(3):
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            f_path = file_storage.get_frame_path(v_small, i)
            cv2.imwrite(f_path, img)
            with database.engine.begin() as conn:
                conn.execute(database.text("""
                    INSERT INTO video_frames (video_uuid, frame_number, bboxes_text)
                    VALUES (:u, :fn, '10,10,80,80,small_class\\n')
                """), {"u": v_small, "fn": i})
        ds_small = self._create_test_dataset([v_small], export_format="yolo_v8_detection")
        outliers, bboxes, msg = ai_models.check_dataset_consistency(ds_small, enable_color_check=True)
        self.assertEqual(outliers, set())
        print("  -> Class with < 5 instances safely skipped without false positives.")

    # -------------------------------------------------------------------------
    # SUITE 7: Web Flask API Endpoint Tests
    # -------------------------------------------------------------------------
    def test_08_flask_api_route_integration(self):
        print("\n[TEST 8] Testing Flask API route (/api/datasetAnalysis/<uuid>/consistency_check)...")
        v_uuid = self._create_test_video(annotation_type="detection")
        for i in range(10):
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            f_path = file_storage.get_frame_path(v_uuid, i)
            cv2.imwrite(f_path, img)
            lbl = "type_x" if i < 5 else "type_y"
            with database.engine.begin() as conn:
                conn.execute(database.text("""
                    INSERT INTO video_frames (video_uuid, frame_number, bboxes_text)
                    VALUES (:u, :fn, :bt)
                """), {"u": v_uuid, "fn": i, "bt": f"10,10,80,80,{lbl}\n"})

        ds_uuid = self._create_test_dataset([v_uuid], export_format="yolo_v8_detection")

        client = app.test_client()

        # 1. Normal POST request
        resp = client.post(
            f"/api/datasetAnalysis/{ds_uuid}/consistency_check",
            json={"enable_color_check": True}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))
        self.assertIn("outlier_image_indices", data)
        self.assertIn("message", data)
        print("  -> API POST status 200 and schema verified.")

        # 2. Non-existent dataset
        resp_404 = client.post("/api/datasetAnalysis/non-existent-uuid/consistency_check", json={})
        self.assertEqual(resp_404.status_code, 404)
        print("  -> Missing dataset API returns 404 as expected.")

        # 3. Setting disabled check (enable_feature_extractor = False)
        orig_setting = settings_manager.load_settings()
        try:
            settings_manager.save_settings({"enable_feature_extractor": False})
            resp_501 = client.post(f"/api/datasetAnalysis/{ds_uuid}/consistency_check", json={})
            self.assertEqual(resp_501.status_code, 501)
            print("  -> Disabled feature extractor returns 501 as expected.")
        finally:
            settings_manager.save_settings(orig_setting)


if __name__ == '__main__':
    unittest.main()
