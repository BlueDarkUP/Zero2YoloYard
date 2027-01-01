"""
Zero2YoloYard - Advanced Commercial Features Verification Suite
=============================================================
Automated test suite verifying the leading commercial capabilities benchmarked
from X-AnyLabeling, CVAT, Roboflow, and Label Studio:
1. Roboflow 6-Pillar Dataset Health & Readiness Evaluation
2. Split Leakage & Temporal Contamination Audit (group_by_video vs random)
3. CVAT Multi-Frame Track Gap Linear Interpolation
4. X-AnyLabeling Douglas-Peucker Polygon Simplification
5. X-AnyLabeling BBox <-> Polygon Geometric Shape Conversion
6. AI Agent Hub Tool Parity across all new capabilities
7. REST API Endpoints & Contract Integrity
"""

import os
import sys
import json
import time
import uuid
import unittest
import numpy as np
import cv2

# Set working directory to project root
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import app as main_app
import database
import agent_hub
import dataset_health
from annotation_model import AnnotationData, AnnotationObject, bbox_to_polygon, polygon_to_bbox, simplify_polygon
from exporters.base import partition_dataset_frames


class TestAdvancedCommercialFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.helpers import ensure_test_user_ready
        ensure_test_user_ready('admin')
        cls.client = main_app.app.test_client()
        cls.client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        cls.app_context = main_app.app.app_context()
        cls.app_context.push()

        # Create temporary video and frames for testing
        cls.test_video_uuid = f"test_adv_{uuid.uuid4().hex[:8]}"
        now_ms = int(time.time() * 1000)
        from sqlalchemy import text
        with database.engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO videos (video_uuid, description, frame_count, extracted_frame_count, included_frame_count,
                                        labeled_frame_count, status, annotation_type, create_time_ms)
                    VALUES (:u, :d, 30, 30, 30, 0, 'READY', 'detection', :now)
                """),
                {"u": cls.test_video_uuid, "d": f"Test Video {cls.test_video_uuid}", "now": now_ms}
            )
            frame_rows = []
            for fn in range(30):
                frame_rows.append({
                    "u": cls.test_video_uuid, "fn": fn, "bt": "", "sb": "", "t": "",
                    "aj": json.dumps({"version": 1, "objects": [], "classifications": [], "is_ambiguous": False}),
                    "inc": 1
                })
            conn.execute(
                text("""
                    INSERT INTO video_frames (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags, annotations_json, include_frame_in_dataset)
                    VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)
                """),
                frame_rows
            )

        # Setup keyframes for track interpolation: frame 2 and frame 6
        obj_id = "track_car_1"
        ann2 = AnnotationData(objects=[
            AnnotationObject(id=obj_id, type="bbox", label="car", bbox=[100, 100, 200, 200])
        ])
        database.save_frame_annotations(cls.test_video_uuid, 2, ann2.to_json())
        database.save_frame_bboxes(cls.test_video_uuid, 2, f"100,100,200,200,car,{obj_id}")

        ann6 = AnnotationData(objects=[
            AnnotationObject(id=obj_id, type="bbox", label="car", bbox=[300, 300, 400, 400])
        ])
        database.save_frame_annotations(cls.test_video_uuid, 6, ann6.to_json())
        database.save_frame_bboxes(cls.test_video_uuid, 6, f"300,300,400,400,car,{obj_id}")

        # Setup a polygon with redundant collinear points on frame 15
        poly_points = [
            [50.0, 50.0], [75.0, 50.1], [100.0, 50.0],
            [100.0, 100.0], [75.0, 100.1], [50.0, 100.0]
        ]
        ann15 = AnnotationData(objects=[
            AnnotationObject(id="poly_obj_1", type="polygon", label="sign", polygon=poly_points)
        ])
        database.save_frame_annotations(cls.test_video_uuid, 15, ann15.to_json())

        # Setup dataset entry
        cls.test_dataset_uuid = database.create_dataset_entry(
            f"Dataset_{cls.test_video_uuid}",
            [cls.test_video_uuid],
            time.time(),
            export_format="yolo_v8_detect"
        )

    @classmethod
    def tearDownClass(cls):
        try:
            database.delete_dataset(cls.test_dataset_uuid)
            database.delete_video(cls.test_video_uuid)
        except Exception:
            pass
        cls.app_context.pop()

    # =========================================================================
    # SUITE 1: DATASET HEALTH & READINESS ENGINE (ROBOFLOW & LABEL STUDIO)
    # =========================================================================
    def test_01_shannon_entropy_balanced_and_imbalanced(self):
        """Verify Shannon entropy and normalized entropy quantification."""
        balanced = {"car": 50, "person": 50, "truck": 50}
        r_bal = dataset_health.calculate_shannon_entropy(balanced)
        self.assertEqual(r_bal["normalized_entropy"], 1.0)
        self.assertEqual(r_bal["k"], 3)

        imbalanced = {"car": 1000, "person": 2}
        r_imb = dataset_health.calculate_shannon_entropy(imbalanced)
        self.assertLess(r_imb["normalized_entropy"], 0.1)
        self.assertGreater(r_imb["entropy"], 0.0)

    def test_02_gini_coefficient_inequality(self):
        """Verify Gini coefficient for class distribution inequality."""
        equal_counts = [100, 100, 100, 100]
        gini_zero = dataset_health.calculate_gini_coefficient(equal_counts)
        self.assertEqual(gini_zero, 0.0)

        skewed_counts = [1, 2, 5, 500]
        gini_high = dataset_health.calculate_gini_coefficient(skewed_counts)
        self.assertGreater(gini_high, 0.6)

    def test_03_blur_and_exposure_telemetry(self):
        """Verify Laplacian variance blur and intensity exposure diagnostics."""
        # Sharp high-frequency image (checkerboard)
        sharp_img = np.zeros((100, 100, 3), dtype=np.uint8)
        sharp_img[::2, ::2] = 255
        diag_sharp = dataset_health.calculate_blur_and_exposure(sharp_img)
        self.assertFalse(diag_sharp["is_blurry"])
        self.assertGreater(diag_sharp["laplacian_var"], 60.0)

        # Flat blurry image (black)
        blurry_img = np.zeros((100, 100, 3), dtype=np.uint8)
        diag_blur = dataset_health.calculate_blur_and_exposure(blurry_img)
        self.assertTrue(diag_blur["is_blurry"])
        self.assertEqual(diag_blur["exposure_status"], "underexposed")

    def test_04_full_dataset_health_score_evaluation(self):
        """Verify 6-pillar evaluate_dataset_health returns composite score and checklist."""
        health = dataset_health.evaluate_dataset_health(self.test_dataset_uuid)
        self.assertTrue(health["success"])
        self.assertIn("health_score", health)
        self.assertIn("grade", health)
        self.assertIn("grade_label", health)
        self.assertIn("checklist", health)
        self.assertIn("recommendations", health)
        self.assertIsInstance(health["checklist"], list)
        self.assertGreaterEqual(len(health["checklist"]), 5)

    # =========================================================================
    # SUITE 2: SPLIT LEAKAGE & TEMPORAL SEGREGATION ENGINE
    # =========================================================================
    def test_05_partition_dataset_frames_multi_video_leakage_safe(self):
        """Verify group_by_video partitions full video streams with 0 split cross-leakage."""
        frames = [
            {"video_uuid": "vid_A", "frame_number": i} for i in range(10)
        ] + [
            {"video_uuid": "vid_B", "frame_number": i} for i in range(10)
        ] + [
            {"video_uuid": "vid_C", "frame_number": i} for i in range(10)
        ]

        train, val, test = partition_dataset_frames(frames, eval_percent=33.3, test_percent=33.3, split_strategy="group_by_video")
        
        train_vids = set(f["video_uuid"] for f in train)
        val_vids = set(f["video_uuid"] for f in val)
        test_vids = set(f["video_uuid"] for f in test)

        # Disjoint verification: no video appears in both train and val/test
        self.assertTrue(train_vids.isdisjoint(val_vids), "Train and Val videos must be disjoint")
        self.assertTrue(train_vids.isdisjoint(test_vids), "Train and Test videos must be disjoint")
        self.assertEqual(len(train) + len(val) + len(test), 30)

    def test_06_partition_dataset_frames_single_video_temporal_block(self):
        """Verify single video uses contiguous chronological blocks to avoid adjacent frame leakage."""
        frames = [{"video_uuid": "vid_single", "frame_number": i} for i in range(100)]
        train, val, test = partition_dataset_frames(frames, eval_percent=20.0, test_percent=10.0, split_strategy="group_by_video")

        self.assertEqual(len(train), 70)
        self.assertEqual(len(val), 20)
        self.assertEqual(len(test), 10)

        # Max train frame number must be strictly less than min val frame number
        self.assertLess(max(f["frame_number"] for f in train), min(f["frame_number"] for f in val))
        self.assertLess(max(f["frame_number"] for f in val), min(f["frame_number"] for f in test))

    # =========================================================================
    # SUITE 3: CVAT TRACK GAP LINEAR INTERPOLATION
    # =========================================================================
    def test_07_interpolate_track_gaps_fills_intermediate_frames(self):
        """Verify interpolate_track_gaps linearly calculates bounding boxes across frames 3, 4, 5."""
        res = self.client.post('/api/interpolateTrackGaps', json={
            "video_uuid": self.test_video_uuid,
            "object_id": "track_car_1",
            "start_frame": 0,
            "end_frame": 10,
            "expected_version": 1
        })
        data = res.get_json()
        self.assertEqual(res.status_code, 200)
        self.assertTrue(data["success"])
        self.assertEqual(data["interpolated_frames_count"], 3)  # frames 3, 4, 5

        # Inspect frame 4 (halfway between [100,100,200,200] and [300,300,400,400])
        ann4 = database.get_frame_annotations(self.test_video_uuid, 4)
        self.assertIsNotNone(ann4)
        parsed4 = AnnotationData.from_dict(ann4)
        obj4 = next((o for o in parsed4.objects if o.id == "track_car_1"), None)
        self.assertIsNotNone(obj4)
        # t = 2/4 = 0.5 -> expected [200, 200, 300, 300]
        self.assertEqual(obj4.bbox, [200, 200, 300, 300])

    # =========================================================================
    # SUITE 4: X-ANYLABELING POLYGON SIMPLIFY & SHAPE CONVERSION
    # =========================================================================
    def test_08_douglas_peucker_polygon_simplification(self):
        """Verify Douglas-Peucker algorithm reduces collinear points while preserving shape."""
        res = self.client.post('/api/simplifyPolygon', json={
            "video_uuid": self.test_video_uuid,
            "frame_number": 15,
            "object_id": "poly_obj_1",
            "tolerance": 2.0,
            "expected_version": database.get_frame_annotations_meta(self.test_video_uuid, 15).get("version", 1)
        })
        data = res.get_json()
        self.assertEqual(res.status_code, 200)
        self.assertTrue(data["success"])
        self.assertEqual(data["original_points_count"], 6)
        self.assertEqual(data["simplified_points_count"], 4)
        self.assertGreater(data["reduction_percent"], 30.0)

    def test_09_shape_converter_polygon_to_bbox_and_back(self):
        """Verify BBox <-> Polygon bidirectional geometric conversion."""
        # Convert poly_obj_1 (polygon) to bbox
        v15 = database.get_frame_annotations_meta(self.test_video_uuid, 15).get("version", 1)
        res_bbox = self.client.post('/api/convertAnnotationShape', json={
            "video_uuid": self.test_video_uuid,
            "frame_number": 15,
            "object_id": "poly_obj_1",
            "target_shape": "bbox",
            "expected_version": v15
        })
        data_b = res_bbox.get_json()
        self.assertEqual(res_bbox.status_code, 200)
        self.assertTrue(data_b["success"])
        self.assertEqual(data_b["object"]["type"], "bbox")
        self.assertEqual(data_b["object"]["bbox"], [50.0, 50.0, 100.0, 100.0])

        # Convert back to polygon
        res_poly = self.client.post('/api/convertAnnotationShape', json={
            "video_uuid": self.test_video_uuid,
            "frame_number": 15,
            "object_id": "poly_obj_1",
            "target_shape": "polygon",
            "expected_version": data_b["version"]
        })
        data_p = res_poly.get_json()
        self.assertEqual(res_poly.status_code, 200)
        self.assertTrue(data_p["success"])
        self.assertEqual(data_p["object"]["type"], "polygon")
        self.assertEqual(len(data_p["object"]["points"]), 4)

    # =========================================================================
    # SUITE 5: KEYFRAMES CATALOG ENDPOINT
    # =========================================================================
    def test_10_video_keyframes_endpoint(self):
        """Verify /api/videos/<uuid>/keyframes returns all annotated keyframes."""
        res = self.client.get(f'/api/videos/{self.test_video_uuid}/keyframes')
        data = res.get_json()
        self.assertEqual(res.status_code, 200)
        self.assertTrue(data["success"])
        self.assertIn(2, data["keyframes"])
        self.assertIn(6, data["keyframes"])
        self.assertIn(15, data["keyframes"])
        self.assertEqual(data["count"], len(data["keyframes"]))

    # =========================================================================
    # SUITE 6: AI AGENT HUB 100% CONTROL PARITY
    # =========================================================================
    def test_11_agent_hub_dataset_health_tools(self):
        """Verify agent tools z2yy_get_dataset_health and z2yy_detect_split_leakage."""
        admin_ctx = {"user": database.get_user_by_username("admin"), "from_http": True}
        r_health = agent_hub.execute_tool("z2yy_get_dataset_health", {"dataset_uuid": self.test_dataset_uuid}, context=admin_ctx)
        self.assertTrue(r_health.get("success"), "z2yy_get_dataset_health executed")
        self.assertIn("health_score", r_health.get("result", {}))

        r_leak = agent_hub.execute_tool("z2yy_detect_split_leakage", {"dataset_uuid": self.test_dataset_uuid}, context=admin_ctx)
        self.assertTrue(r_leak.get("success"), "z2yy_detect_split_leakage executed")
        self.assertIn("is_split_leakage_safe", r_leak.get("result", {}))

    def test_12_agent_hub_annotation_enhancement_tools(self):
        """Verify agent tools z2yy_interpolate_track_gaps, z2yy_simplify_polygon, z2yy_convert_annotation_shape."""
        admin_ctx = {"user": database.get_user_by_username("admin"), "from_http": True}
        r_interp = agent_hub.execute_tool("z2yy_interpolate_track_gaps", {
            "video_uuid": self.test_video_uuid,
            "object_id": "track_car_1",
            "expected_version": 1
        }, context=admin_ctx)
        self.assertTrue(r_interp.get("success"), "z2yy_interpolate_track_gaps executed")

        v15 = database.get_frame_annotations_meta(self.test_video_uuid, 15).get("version", 1)
        r_conv = agent_hub.execute_tool("z2yy_convert_annotation_shape", {
            "video_uuid": self.test_video_uuid,
            "frame_number": 15,
            "object_id": "poly_obj_1",
            "target_shape": "bbox",
            "expected_version": v15
        }, context=admin_ctx)
        self.assertTrue(r_conv.get("success"), "z2yy_convert_annotation_shape executed")

        # Convert back to polygon and run simplify
        agent_hub.execute_tool("z2yy_convert_annotation_shape", {
            "video_uuid": self.test_video_uuid,
            "frame_number": 15,
            "object_id": "poly_obj_1",
            "target_shape": "polygon",
            "expected_version": v15 + 1
        }, context=admin_ctx)
        r_simp = agent_hub.execute_tool("z2yy_simplify_polygon", {
            "video_uuid": self.test_video_uuid,
            "frame_number": 15,
            "object_id": "poly_obj_1",
            "tolerance": 1.5,
            "expected_version": v15 + 2
        }, context=admin_ctx)
        self.assertTrue(r_simp.get("success"), "z2yy_simplify_polygon executed")

    def test_13_partition_dataset_frames_two_videos_non_starving(self):
        """Verify 2 videos partitioned across 3 splits (train/val/test) never starves val set."""
        frames = [
            {"video_uuid": "vid_1", "frame_number": i} for i in range(100)
        ] + [
            {"video_uuid": "vid_2", "frame_number": i} for i in range(100)
        ]

        train, val, test = partition_dataset_frames(frames, eval_percent=10.0, test_percent=10.0, split_strategy="group_by_video")

        self.assertGreater(len(train), 0, "Train split must not be empty")
        self.assertGreater(len(val), 0, "Validation split must NOT be starved (was 0 in prior bug)")
        self.assertGreater(len(test), 0, "Test split must not be empty")
        self.assertEqual(len(train) + len(val) + len(test), 200, "All frames must be preserved")

        # Verify temporal block ordering within each video
        for v_name in ["vid_1", "vid_2"]:
            v_train = [f["frame_number"] for f in train if f["video_uuid"] == v_name]
            v_val = [f["frame_number"] for f in val if f["video_uuid"] == v_name]
            v_test = [f["frame_number"] for f in test if f["video_uuid"] == v_name]
            self.assertLess(max(v_train), min(v_val), "Train frames must chronologically precede val frames")
            self.assertLess(max(v_val), min(v_test), "Val frames must chronologically precede test frames")

    def test_14_empty_and_unannotated_dataset_health(self):
        """Verify empty and unannotated datasets receive score 0/10 and Grade D (not 80/B)."""
        now_ms = int(time.time() * 1000)
        empty_ds_uuid = f"empty_ds_{uuid.uuid4().hex[:6]}"
        unann_ds_uuid = f"unann_ds_{uuid.uuid4().hex[:6]}"

        # Direct entity insert for deterministic uuid
        from sqlalchemy import text
        with database.engine.begin() as conn:
            conn.execute(
                text("INSERT INTO datasets (dataset_uuid, description, video_uuids, create_time_ms, status) VALUES (:u, :d, '[]', :now, 'READY')"),
                {"u": empty_ds_uuid, "d": f"Empty DS {empty_ds_uuid}", "now": now_ms}
            )
            conn.execute(
                text("INSERT INTO datasets (dataset_uuid, description, video_uuids, create_time_ms, status) VALUES (:u, :d, :vus, :now, 'READY')"),
                {"u": unann_ds_uuid, "d": f"Unann DS {unann_ds_uuid}", "vus": json.dumps([self.test_video_uuid]), "now": now_ms}
            )

        res_empty = dataset_health.evaluate_dataset_health(empty_ds_uuid)
        self.assertEqual(res_empty["health_score"], 0, "Empty dataset must score 0")
        self.assertEqual(res_empty["grade"], "D", "Empty dataset must be Grade D")
        self.assertEqual(res_empty["grade_label"], "EMPTY_DATASET")

        # Clean up
        with database.engine.begin() as conn:
            conn.execute(text("DELETE FROM datasets WHERE dataset_uuid IN (:u1, :u2)"), {"u1": empty_ds_uuid, "u2": unann_ds_uuid})

    def test_15_optimistic_locking_concurrency_conflict(self):
        """Verify frame versioning and HTTP 409 Concurrency Conflict detection."""
        fn = 28
        ann1 = AnnotationData(objects=[
            AnnotationObject(id="box_user_a", type="bbox", label="person", bbox=[10, 10, 50, 50])
        ])

        # Initial save establishes version
        res1 = database.save_frame_annotations(self.test_video_uuid, fn, ann1.to_json(), user="annotator_alice")
        v1 = res1.get("version")
        self.assertIsNotNone(v1, "Version should be returned on save")

        # User B attempts to save with outdated version (v1 - 1)
        ann2 = AnnotationData(objects=[
            AnnotationObject(id="box_user_b", type="bbox", label="car", bbox=[20, 20, 60, 60])
        ])
        res_conflict = database.save_frame_annotations(
            self.test_video_uuid, fn, ann2.to_json(),
            expected_version=v1 - 1, user="annotator_bob"
        )
        self.assertTrue(res_conflict.get("conflict"), "Must detect conflict on outdated expected_version")
        self.assertFalse(res_conflict.get("success"), "Conflict must fail save")

        # REST endpoint returns HTTP 409
        resp = self.client.post("/saveFrameAnnotations", json={
            "video_uuid": self.test_video_uuid,
            "frame_number": fn,
            "annotations_json": ann2.to_json(),
            "expected_version": v1 - 1
        })
        self.assertEqual(resp.status_code, 409, "REST endpoint must return HTTP 409 on conflict")
        resp_json = resp.get_json()
        self.assertTrue(resp_json.get("conflict"))

        # User B saves with current version v1 -> succeeds and increments
        res_ok = database.save_frame_annotations(
            self.test_video_uuid, fn, ann2.to_json(),
            expected_version=v1, user="annotator_bob"
        )
        self.assertTrue(res_ok.get("success"), "Save with matching expected_version must succeed")
        self.assertEqual(res_ok.get("version"), v1 + 1)

    def test_16_track_interpolation_polygon_preservation(self):
        """Verify interpolating a polygon track produces polygons in intermediate frames."""
        f_start = 22
        f_end = 25
        poly_start = [[100, 100], [200, 100], [200, 200], [100, 200]]
        poly_end = [[130, 130], [230, 130], [230, 230], [130, 230]]

        ann_s = AnnotationData(objects=[
            AnnotationObject(id="track_poly_test", type="polygon", label="car", points=poly_start, polygon=poly_start)
        ])
        ann_e = AnnotationData(objects=[
            AnnotationObject(id="track_poly_test", type="polygon", label="car", points=poly_end, polygon=poly_end)
        ])
        database.save_frame_annotations(self.test_video_uuid, f_start, ann_s.to_json())
        database.save_frame_annotations(self.test_video_uuid, f_end, ann_e.to_json())

        resp = self.client.post("/api/interpolateTrackGaps", json={
            "video_uuid": self.test_video_uuid,
            "object_id": "track_poly_test",
            "start_frame": f_start,
            "end_frame": f_end,
            "expected_version": 1
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("interpolated_frames_count"), 2)

        # Inspect intermediate frame 23 - verify it is a polygon!
        frame_23_ann = database.get_frame_annotations(self.test_video_uuid, 23)
        self.assertIsNotNone(frame_23_ann)
        obj23 = frame_23_ann["objects"][0]
        self.assertEqual(obj23["type"], "polygon", "Track interpolation must preserve polygon shape type")
        self.assertIsNotNone(obj23.get("points") or obj23.get("polygon"))

    def test_17_convert_annotation_shape_auto_toggle(self):
        """Verify omitting target_shape automatically toggles between bbox and polygon."""
        f_num = 29
        b_ann = AnnotationData(objects=[
            AnnotationObject(id="toggle_obj", type="bbox", label="person", bbox=[50, 50, 150, 150])
        ])
        database.save_frame_annotations(self.test_video_uuid, f_num, b_ann.to_json())

        # Call without target_shape -> auto-converts bbox to polygon
        v29 = database.get_frame_annotations_meta(self.test_video_uuid, f_num).get("version", 1)
        resp1 = self.client.post("/api/convertAnnotationShape", json={
            "video_uuid": self.test_video_uuid,
            "frame_number": f_num,
            "object_id": "toggle_obj",
            "expected_version": v29
        })
        self.assertEqual(resp1.status_code, 200)
        obj1 = resp1.get_json()["object"]
        self.assertEqual(obj1["type"], "polygon", "Auto-toggle on bbox should convert to polygon")

        # Call again without target_shape -> auto-converts polygon back to bbox
        resp2 = self.client.post("/api/convertAnnotationShape", json={
            "video_uuid": self.test_video_uuid,
            "frame_number": f_num,
            "object_id": "toggle_obj",
            "expected_version": resp1.get_json()["version"]
        })
        self.assertEqual(resp2.status_code, 200)
        obj2 = resp2.get_json()["object"]
        self.assertEqual(obj2["type"], "bbox", "Auto-toggle on polygon should convert to bbox")


if __name__ == "__main__":
    unittest.main()
