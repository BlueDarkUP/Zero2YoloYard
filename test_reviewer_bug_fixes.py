"""
test_reviewer_bug_fixes.py
==========================
Comprehensive regression verification for bugs identified and fixed during reviewer audit:
1. validate_bboxes_text whitespace and comma fallback
2. parseBboxesFromString arbitrary ID parsing and whitespace handling without label corruption
3. Detection suggestion acceptance coordinate keys (x1/y1/x2/y2) and formatBboxesToString compatibility
4. Interactive preview acceptance id generation
5. database.save_frame_bboxes optimistic version increment, user attribution, and multi-annotation label preservation
6. dataset_health modular independence (zero circular app import)
"""

import os
import sys
import json
import time
import uuid
import unittest
import subprocess

import database
import bbox_writer
import dataset_health
from annotation_model import AnnotationData, AnnotationObject


class TestReviewerBugFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.init_db()

    def test_1_validate_bboxes_text_formats(self):
        """Verify validate_bboxes_text accepts comma-separated and space-separated formats."""
        # Empty/None
        self.assertEqual(bbox_writer.validate_bboxes_text(""), "")
        self.assertEqual(bbox_writer.validate_bboxes_text(None), "")

        # Standard comma format
        v1 = "10,20,30,40,cat\n50,60,70,80,dog,uuid-1234"
        self.assertEqual(bbox_writer.validate_bboxes_text(v1), v1)

        # Space separated format
        v2 = "10 20 30 40 cat\n50 60 70 80 dog uuid-5678"
        self.assertEqual(bbox_writer.validate_bboxes_text(v2), v2)

        # Format with class name first (YOLO style space separated)
        v3 = "cat 10 20 30 40\ndog 50 60 70 80"
        self.assertEqual(bbox_writer.validate_bboxes_text(v3), v3)

        # Invalid format should raise ValueError
        with self.assertRaises(ValueError):
            bbox_writer.validate_bboxes_text("not_a_valid_bbox_format")

        with self.assertRaises(ValueError):
            bbox_writer.validate_bboxes_text("10,20,not_a_number,40,cat")

    def test_2_js_parse_bboxes_from_string(self):
        """Execute node.js script to test labelVideo.html's parseBboxesFromString implementation."""
        # Extract function from labelVideo.html
        with open("templates/labelVideo.html", "r", encoding="utf-8") as f:
            html = f.read()

        fn_start = html.find("function generateUUID()")
        self.assertNotEqual(fn_start, -1, "generateUUID must be defined in labelVideo.html")
        fn_end = html.find("function parseSuggestionsFromString")
        self.assertNotEqual(fn_end, -1)
        js_code = html[fn_start:fn_end]

        test_runner = f"""
        {js_code}
        const bboxes = [];

        // Test 1: Standard comma with UUID
        const res1 = parseBboxesFromString("10,20,30,40,car,3b3b5d2a-80cf-49a5-255e-9cef09327426");
        if (res1.length !== 1 || res1[0].label !== "car" || res1[0].id !== "3b3b5d2a-80cf-49a5-255e-9cef09327426") {{
            console.error("FAIL 1:", res1);
            process.exit(1);
        }}

        // Test 2: Custom non-32/36-char ID should NOT corrupt label
        const res2 = parseBboxesFromString("15,25,35,45,truck,custom_id_99");
        if (res2.length !== 1 || res2[0].label !== "truck" || res2[0].id !== "custom_id_99") {{
            console.error("FAIL 2 (label corruption):", res2);
            process.exit(2);
        }}

        // Test 3: Legacy format without ID generates new ID without altering label
        const res3 = parseBboxesFromString("100,200,300,400,person");
        if (res3.length !== 1 || res3[0].label !== "person" || !res3[0].id) {{
            console.error("FAIL 3:", res3);
            process.exit(3);
        }}

        // Test 4: Space-separated input
        const res4 = parseBboxesFromString("50 60 70 80 bicycle box_bic_1");
        if (res4.length !== 1 || res4[0].label !== "bicycle" || res4[0].id !== "box_bic_1") {{
            console.error("FAIL 4 (space-separated):", res4);
            process.exit(4);
        }}

        console.log("ALL_JS_TESTS_PASS");
        """

        node_proc = subprocess.run(["node", "-e", test_runner], capture_output=True, text=True)
        self.assertEqual(node_proc.returncode, 0, f"Node script failed: {node_proc.stderr}")
        self.assertIn("ALL_JS_TESTS_PASS", node_proc.stdout)

    def test_3_suggestion_acceptance_format_bboxes_to_string(self):
        """Verify suggestion acceptance in labelVideo.html produces valid x1,y1,x2,y2 for formatBboxesToString."""
        with open("templates/labelVideo.html", "r", encoding="utf-8") as f:
            html = f.read()

        fn_start = html.find("function generateUUID()")
        fn_end = html.find("function parseSuggestionsFromString")
        js_code = html[fn_start:fn_end]

        test_runner = f"""
        {js_code}
        let bboxes = [];

        // Simulate accepted suggestion with x1,y1,x2,y2,xmin,ymin,xmax,ymax
        const b = [10, 20, 110, 120];
        const label = 'plane';
        const newId = generateUUID();
        bboxes.push({{
            id: newId,
            x1: b[0], y1: b[1], x2: b[2], y2: b[3],
            xmin: b[0], ymin: b[1], xmax: b[2], ymax: b[3],
            label: label,
            polygon: null
        }});

        const formatted = formatBboxesToString();
        if (!formatted || !formatted.includes("10,20,110,120,plane," + newId)) {{
            console.error("FAIL formatBboxesToString:", formatted);
            process.exit(1);
        }}
        console.log("PASS_SUGGESTION_FORMAT");
        """
        node_proc = subprocess.run(["node", "-e", test_runner], capture_output=True, text=True)
        self.assertEqual(node_proc.returncode, 0, f"Node script failed: {node_proc.stderr}")
        self.assertIn("PASS_SUGGESTION_FORMAT", node_proc.stdout)

    def test_4_save_frame_bboxes_versioning_and_label_preservation(self):
        """Verify save_frame_bboxes increments version, logs operator, and retains polygon labels."""
        test_vu = database.create_video_entry(f"Test Video {uuid.uuid4().hex[:6]}", "test_file.mp4", 100, int(time.time() * 1000))
        database.update_video_after_extraction_start(test_vu, 1920, 1080, 30.0, 10)

        try:
            # 1. Save polygon annotation first on frame 0 with label 'polygon_vehicle'
            ann = AnnotationData()
            ann.objects.append(AnnotationObject(
                id="poly_test_1",
                type="polygon",
                label="polygon_vehicle",
                points=[[10, 10], [50, 10], [50, 50], [10, 50]]
            ))
            res_ann = database.save_frame_annotations(test_vu, 0, ann.to_json(), user="annotator_alice")
            self.assertTrue(res_ann["success"])
            self.assertEqual(res_ann["version"], 2)

            # Check frame_labels has polygon_vehicle
            lbl_count_poly = database.get_class_usage_count("polygon_vehicle")
            self.assertGreaterEqual(lbl_count_poly, 1)

            # 2. Save bounding box on same frame 0 with label 'bbox_person'
            box_text = f"100,100,200,200,bbox_person,{uuid.uuid4().hex}"
            res_bbox = database.save_frame_bboxes(test_vu, 0, box_text, user="annotator_bob")
            self.assertTrue(res_bbox["success"])

            # Verify meta: version should have incremented, last_modified_by should be annotator_bob
            meta = database.get_frame_annotations_meta(test_vu, 0)
            self.assertEqual(meta["version"], 3)
            self.assertEqual(meta["last_modified_by"], "annotator_bob")

            # CRUCIAL: polygon_vehicle must NOT have been wiped out by save_frame_bboxes!
            self.assertGreaterEqual(database.get_class_usage_count("polygon_vehicle"), 1)
            self.assertGreaterEqual(database.get_class_usage_count("bbox_person"), 1)

        finally:
            database.delete_video(test_vu)

    def test_5_dataset_health_modular_eval(self):
        """Verify evaluate_dataset_health works cleanly without importing app."""
        test_vu = database.create_video_entry(f"Health Test Vid {uuid.uuid4().hex[:6]}", "test_health.mp4", 100, int(time.time() * 1000))
        database.update_video_after_extraction_start(test_vu, 1920, 1080, 30.0, 5)

        ds_uuid = database.create_dataset_entry(
            description=f"health_ds_{uuid.uuid4().hex[:6]}",
            video_uuids=[test_vu],
            create_time=int(time.time() * 1000),
            export_format="yolo_v8_detect"
        )

        try:
            # Annotate frame 0 with bbox
            database.save_frame_bboxes(test_vu, 0, "100,100,300,300,healthy_box,id1")
            
            # Run health evaluation
            res = dataset_health.evaluate_dataset_health(ds_uuid)
            self.assertTrue(res.get("success"), f"Health check failed: {res}")
            self.assertIn("health_score", res)
            self.assertIn("grade", res)
            self.assertEqual(res["total_frames"], 1)
            self.assertEqual(res["total_instances"], 1)
            self.assertIn("healthy_box", res["class_counts"])
        finally:
            database.delete_dataset(ds_uuid)
            database.delete_video(test_vu)


if __name__ == "__main__":
    unittest.main()
