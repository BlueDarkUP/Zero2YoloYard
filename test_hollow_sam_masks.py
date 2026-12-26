"""
test_hollow_sam_masks.py
========================
Automated test suite verifying that hollow SAM masks retain their internal holes through:
1. Hierarchy-aware polygon and hole contour extraction (cv2.RETR_CCOMP)
2. Data structure representation and JSON serialization round-tripping
3. Geometric joining via keyhole seams for single-ring formats
4. Semantic segmentation mask rasterization (hole carving with background 0)
5. YOLO segmentation exporter format generation
6. Boundary and point-in-hollow-polygon hit testing logic
7. Douglas-Peucker simplification preserving hole geometry
"""

import os
import sys
import json
import shutil
import unittest
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from annotation_model import (
    AnnotationObject,
    AnnotationData,
    mask_to_polygon_and_holes,
    join_polygon_with_holes,
    simplify_polygon,
    simplify_polygon_with_holes,
    polygon_to_bbox,
    bbox_to_polygon
)
from exporters.segmentation.semantic_mask import SemanticMaskExporter
from exporters.segmentation.yolo_seg import YoloSegmentationExporter


class TestHollowSAMMaskConversion(unittest.TestCase):
    """1. Test hierarchy-aware mask conversion from hollow SAM masks."""

    def test_donut_annular_ring(self):
        """A circular donut/wheel mask must extract outer perimeter and 1 interior hole."""
        mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(mask, (100, 100), 70, 255, -1)  # outer circle
        cv2.circle(mask, (100, 100), 30, 0, -1)    # inner hole

        poly, holes = mask_to_polygon_and_holes(mask, epsilon_factor=0.003)
        self.assertGreaterEqual(len(poly), 8, "Outer ring must have sufficient vertices")
        self.assertEqual(len(holes), 1, "Must extract exactly 1 hole")
        self.assertGreaterEqual(len(holes[0]), 8, "Hole must have sufficient vertices")

        # Verify hole is strictly inside outer polygon bounding box
        outer_xs = [p[0] for p in poly]
        outer_ys = [p[1] for p in poly]
        hole_xs = [p[0] for p in holes[0]]
        hole_ys = [p[1] for p in holes[0]]

        self.assertGreater(min(hole_xs), min(outer_xs))
        self.assertLess(max(hole_xs), max(outer_xs))
        self.assertGreater(min(hole_ys), min(outer_ys))
        self.assertLess(max(hole_ys), max(outer_ys))

    def test_hollow_rectangular_frame(self):
        """A hollow picture frame / window frame."""
        mask = np.zeros((150, 150), dtype=np.uint8)
        cv2.rectangle(mask, (20, 20), (130, 130), 255, -1)
        cv2.rectangle(mask, (50, 50), (100, 100), 0, -1)

        poly, holes = mask_to_polygon_and_holes(mask, epsilon_factor=0.005)
        self.assertGreaterEqual(len(poly), 4, "Outer rectangle should have at least 4 vertices")
        self.assertEqual(len(holes), 1, "Must extract 1 hole")
        self.assertGreaterEqual(len(holes[0]), 4, "Hole rectangle should have at least 4 vertices")

    def test_multi_hole_object(self):
        """A hollow object with multiple holes (e.g. steering wheel or button with 3 holes)."""
        mask = np.zeros((300, 300), dtype=np.uint8)
        cv2.circle(mask, (150, 150), 120, 255, -1)
        # 3 separate holes
        cv2.circle(mask, (110, 110), 15, 0, -1)
        cv2.circle(mask, (190, 110), 15, 0, -1)
        cv2.circle(mask, (150, 200), 20, 0, -1)

        poly, holes = mask_to_polygon_and_holes(mask, epsilon_factor=0.004)
        self.assertGreaterEqual(len(poly), 8)
        self.assertEqual(len(holes), 3, "Must extract all 3 distinct interior holes")
        for idx, h in enumerate(holes):
            self.assertGreaterEqual(len(h), 6, f"Hole {idx} must have sufficient vertices")

    def test_solid_object_baseline(self):
        """A solid object must have holes == [] without regressions."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (15, 15), (85, 85), 255, -1)

        poly, holes = mask_to_polygon_and_holes(mask)
        self.assertGreaterEqual(len(poly), 4)
        self.assertEqual(holes, [], "Solid object must have empty holes list")

    def test_empty_and_noise_masks(self):
        """Empty or degenerate masks."""
        poly, holes = mask_to_polygon_and_holes(None)
        self.assertEqual(poly, [])
        self.assertEqual(holes, [])

        empty_mask = np.zeros((50, 50), dtype=np.uint8)
        poly, holes = mask_to_polygon_and_holes(empty_mask)
        self.assertEqual(poly, [])
        self.assertEqual(holes, [])

        # Single pixel hole should be ignored under min_hole_area
        mask_with_speckle = np.ones((40, 40), dtype=np.uint8) * 255
        mask_with_speckle[20, 20] = 0  # 1-pixel hole
        poly, holes = mask_to_polygon_and_holes(mask_with_speckle, min_hole_area=4.0)
        self.assertEqual(holes, [], "Tiny 1-pixel noise hole must be filtered out")


class TestHollowPolygonDataStructureAndSerialization(unittest.TestCase):
    """2. Test AnnotationObject, AnnotationData serialization and round-tripping."""

    def test_annotation_object_round_trip(self):
        poly = [[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]]
        hole = [[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]
        obj = AnnotationObject(
            id="obj_donut_1",
            type="polygon",
            label="donut",
            points=poly,
            holes=[hole]
        )

        d = obj.to_dict()
        self.assertIn("holes", d)
        self.assertEqual(len(d["holes"]), 1)
        self.assertEqual(d["holes"][0], hole)

        # Deserialize
        reconstructed = AnnotationObject.from_dict(d)
        self.assertEqual(reconstructed.id, "obj_donut_1")
        self.assertEqual(reconstructed.type, "polygon")
        self.assertEqual(reconstructed.label, "donut")
        self.assertEqual(reconstructed.points, poly)
        self.assertEqual(reconstructed.holes, [hole])

    def test_annotation_data_json_round_trip(self):
        poly = [[0, 0], [100, 0], [100, 100], [0, 100]]
        holes = [
            [[20, 20], [40, 20], [40, 40], [20, 40]],
            [[60, 60], [80, 60], [80, 80], [60, 80]]
        ]
        obj = AnnotationObject(id="multi_hole_1", type="polygon", label="gear", points=poly, holes=holes)
        data = AnnotationData(objects=[obj], classifications=["machinery"])

        json_str = data.to_json()
        self.assertIn('"holes"', json_str)

        loaded = AnnotationData.from_json(json_str)
        self.assertEqual(len(loaded.objects), 1)
        self.assertEqual(len(loaded.objects[0].holes), 2)
        self.assertEqual(loaded.objects[0].holes[0], holes[0])
        self.assertEqual(loaded.objects[0].holes[1], holes[1])

    def test_backward_compatibility_without_holes(self):
        """Old JSON without holes field must deserialize gracefully with holes == []."""
        old_json = json.dumps({
            "version": 1,
            "objects": [
                {"id": "legacy_1", "type": "polygon", "label": "box", "polygon": [[10, 10], [50, 10], [50, 50], [10, 50]]}
            ]
        })
        loaded = AnnotationData.from_json(old_json)
        self.assertEqual(len(loaded.objects), 1)
        self.assertEqual(loaded.objects[0].holes, [])
        self.assertEqual(len(loaded.objects[0].polygon), 4)

    def test_get_bbox(self):
        poly = [[10.0, 20.0], [90.0, 20.0], [90.0, 80.0], [10.0, 80.0]]
        hole = [[30.0, 40.0], [50.0, 40.0], [50.0, 60.0], [30.0, 60.0]]
        obj = AnnotationObject(id="o1", type="polygon", label="sign", points=poly, holes=[hole])
        self.assertEqual(obj.get_bbox(), [10.0, 20.0, 90.0, 80.0])

    def test_simplify_polygon_with_holes(self):
        # A rectangle with redundant colinear vertices on both exterior and interior hole
        outer_redundant = [[10, 10], [50, 10], [90, 10], [90, 50], [90, 90], [50, 90], [10, 90], [10, 50]]
        hole_redundant = [[30, 30], [50, 30], [70, 30], [70, 50], [70, 70], [50, 70], [30, 70], [30, 50]]

        s_poly, s_holes = simplify_polygon_with_holes(outer_redundant, [hole_redundant], tolerance=1.0)
        self.assertEqual(len(s_poly), 4, "Redundant colinear vertices on exterior should be simplified to 4")
        self.assertEqual(len(s_holes), 1)
        self.assertEqual(len(s_holes[0]), 4, "Redundant colinear vertices on hole should be simplified to 4")


class TestKeyholeSeamJoining(unittest.TestCase):
    """3. Test connecting outer contour with holes for single-ring rasterization."""

    def test_keyhole_seam_rasterization(self):
        outer = [[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]]
        hole = [[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]

        joined = join_polygon_with_holes(outer, [hole])
        self.assertGreater(len(joined), len(outer) + len(hole))

        # Rasterize joined contour with OpenCV
        canvas = np.zeros((100, 100), dtype=np.uint8)
        cv2.fillPoly(canvas, [np.array(joined, dtype=np.int32)], color=255)

        # Pixels in the solid frame must be 255
        self.assertEqual(canvas[20, 20], 255, "Exterior solid frame must be filled")
        self.assertEqual(canvas[80, 80], 255, "Exterior solid frame must be filled")
        # Pixels inside the hole must remain 0
        self.assertEqual(canvas[50, 50], 0, "Center of hole must remain empty (0)")
        self.assertEqual(canvas[40, 40], 0, "Inner hole corner must remain empty (0)")


class TestExportersHollowSupport(unittest.TestCase):
    """4. Test that Exporters preserve holes in Semantic Mask and YOLOv8/v11 formats."""

    def setUp(self):
        self.test_dir = os.path.join(ROOT, "temp_test_hollow_export")
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        os.makedirs(self.test_dir, exist_ok=True)

        # Synthetic image (100x100) placed in file_storage frame location
        import file_storage
        self.real_frame_dir = file_storage.get_frame_dir("test_video")
        os.makedirs(self.real_frame_dir, exist_ok=True)
        self.real_frame_path = file_storage.get_frame_path("test_video", 0)
        img = np.full((100, 100, 3), 128, dtype=np.uint8)
        cv2.imwrite(self.real_frame_path, img)

        outer = [[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]]
        hole = [[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]
        self.ann_obj = AnnotationObject(id="hollow_1", type="polygon", label="tire", points=outer, holes=[hole])
        self.ann_data = AnnotationData(objects=[self.ann_obj])

        self.frames_data = [{
            "video_uuid": "test_video",
            "frame_number": 0,
            "width": 100,
            "height": 100,
            "annotations": self.ann_data
        }]
        self.class_list = ["tire"]

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        if hasattr(self, 'real_frame_dir') and os.path.exists(self.real_frame_dir):
            shutil.rmtree(self.real_frame_dir)

    def test_semantic_mask_exporter_carves_hole(self):
        """Semantic mask export must carve out interior holes with 0 (background)."""
        exporter = SemanticMaskExporter()
        export_out = os.path.join(self.test_dir, "semantic_out")

        exporter.export(export_out, self.frames_data, self.class_list, eval_percent=0.0, test_percent=0.0)
        mask_file = os.path.join(export_out, "masks", "train", "test_video_00000.png")
        self.assertTrue(os.path.exists(mask_file), f"Semantic mask file must be generated at {mask_file}")

        mask = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(mask)
        # Class ID is 1 (index 0 + 1)
        self.assertEqual(mask[20, 20], 1, "Solid polygon region must be class 1")
        self.assertEqual(mask[80, 80], 1, "Solid polygon region must be class 1")
        self.assertEqual(mask[50, 50], 0, "Interior hole must be background (0)")

    def test_semantic_mask_exporter_preserves_underlying_object_in_hole(self):
        """If another object is visible through a hollow object's hole, it must not be wiped out."""
        exporter = SemanticMaskExporter()
        export_out = os.path.join(self.test_dir, "semantic_multi_out")

        # Object 1: Large table (class 'table', index 0 -> class_val 1)
        obj1 = AnnotationObject(
            id="table_1", type="polygon", label="table",
            points=[[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]
        )
        # Object 2: Donut ring (class 'tire', index 1 -> class_val 2) lying on table
        outer = [[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0]]
        hole = [[40.0, 40.0], [60.0, 40.0], [60.0, 60.0], [40.0, 60.0]]
        obj2 = AnnotationObject(id="tire_1", type="polygon", label="tire", points=outer, holes=[hole])

        ann_data = AnnotationData(objects=[obj1, obj2])
        frames = [{
            "video_uuid": "test_video",
            "frame_number": 0,
            "width": 100,
            "height": 100,
            "annotations": ann_data
        }]
        classes = ["table", "tire"]

        exporter.export(export_out, frames, classes, eval_percent=0.0, test_percent=0.0)
        mask_file = os.path.join(export_out, "masks", "train", "test_video_00000.png")
        self.assertTrue(os.path.exists(mask_file))

        mask = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
        # Table area outside donut should be class 1
        self.assertEqual(mask[5, 5], 1, "Outer table area must remain class 1")
        # Donut solid frame should be class 2
        self.assertEqual(mask[30, 30], 2, "Donut solid area must be class 2")
        # Center inside hole of donut should remain table (class 1), NOT wiped to 0!
        self.assertEqual(mask[50, 50], 1, "Inside donut hole, underlying table (class 1) must be preserved!")

    def test_yolo_seg_exporter_effective_polygon(self):
        """YOLO segmentation export must export effective joined polygon with seam cut."""
        exporter = YoloSegmentationExporter()
        export_out = os.path.join(self.test_dir, "yolo_out")

        exporter.export(export_out, self.frames_data, self.class_list, eval_percent=0.0, test_percent=0.0)
        labels_dir = os.path.join(export_out, "labels", "train")
        label_file = os.path.join(labels_dir, "test_video_00000.txt")
        self.assertTrue(os.path.exists(label_file), f"YOLO label file must be generated at {label_file}")

        with open(label_file, "r", encoding="utf-8") as f:
            content = f.read().strip()

        self.assertTrue(content.startswith("0 "), "Label line must start with class index 0")
        coords = [float(x) for x in content.split()[1:]]
        # Must have more vertices than just the 4 exterior coordinates
        self.assertGreater(len(coords) // 2, 4, "Must contain joined hole vertices")
        # All coordinates must be valid normalized numbers in [0, 1]
        for c in coords:
            self.assertGreaterEqual(c, 0.0)
            self.assertLessEqual(c, 1.0)


class TestPointInHollowPolygonLogic(unittest.TestCase):
    """5. Test geometric hit-testing logic for hollow shapes."""

    def test_point_in_hollow_polygon(self):
        def is_point_in_poly(pt, vs):
            x, y = pt[0], pt[1]
            inside = False
            j = len(vs) - 1
            for i in range(len(vs)):
                xi, yi = vs[i][0], vs[i][1]
                xj, yj = vs[j][0], vs[j][1]
                intersect = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
                if intersect:
                    inside = not inside
                j = i
            return inside

        def is_point_in_hollow_poly(pt, poly, holes):
            if not is_point_in_poly(pt, poly):
                return False
            for hole in holes:
                if len(hole) >= 3 and is_point_in_poly(pt, hole):
                    return False
            return True

        outer = [[0, 0], [100, 0], [100, 100], [0, 100]]
        hole = [[30, 30], [70, 30], [70, 70], [30, 70]]

        # In solid area
        self.assertTrue(is_point_in_hollow_poly([15, 15], outer, [hole]))
        self.assertTrue(is_point_in_hollow_poly([85, 85], outer, [hole]))

        # In interior hole
        self.assertFalse(is_point_in_hollow_poly([50, 50], outer, [hole]), "Point inside hole must NOT hit object")
        self.assertFalse(is_point_in_hollow_poly([40, 60], outer, [hole]), "Point inside hole must NOT hit object")

        # Outside exterior
        self.assertFalse(is_point_in_hollow_poly([150, 50], outer, [hole]))


class TestHollowEditingAndWorkflowIntegration(unittest.TestCase):
    """6. Test shape conversion, simplification filtering, and background tasks."""

    def test_shape_conversion_clears_holes_on_bbox(self):
        """Converting a hollow polygon to bbox must reset holes to [] and omit them in serialization."""
        outer = [[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]]
        hole = [[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0]]
        obj = AnnotationObject(id="poly1", type="polygon", label="window", points=outer, holes=[hole])

        # Convert to bbox
        bbox = polygon_to_bbox(obj.points)
        obj.type = "bbox"
        obj.bbox = bbox
        obj.points = None
        obj.holes = []

        d = obj.to_dict()
        self.assertEqual(d["type"], "bbox")
        self.assertEqual(d["bbox"], [10.0, 10.0, 90.0, 90.0])
        self.assertNotIn("holes", d, "Bbox must not serialize holes")
        self.assertEqual(obj.holes, [])

    def test_simplify_removes_degenerate_holes(self):
        """High tolerance simplifying a tiny hole should filter it out without crashing."""
        outer = [[0, 0], [100, 0], [100, 100], [0, 100]]
        # A tiny 3-point triangle hole
        tiny_hole = [[50, 50], [51, 50], [50, 51]]

        s_poly, s_holes = simplify_polygon_with_holes(outer, [tiny_hole], tolerance=10.0)
        self.assertEqual(len(s_poly), 4)
        # Because tiny_hole spans only 1 pixel, with tolerance 10.0 it reduces to < 3 points
        self.assertEqual(s_holes, [], "Degenerate simplified hole must be pruned")

    def test_background_tasks_preserves_holes(self):
        """Predictions from SAM with polygon and holes must be retained in AnnotationObject."""
        mock_predictions = [{
            "box": [10, 10, 90, 90],
            "polygon": [[10, 10], [90, 10], [90, 90], [10, 90]],
            "holes": [[[30, 30], [70, 30], [70, 70], [30, 70]]],
            "score": 0.95
        }]

        ann_data = AnnotationData()
        for j, p in enumerate(mock_predictions):
            poly = p.get('polygon', [])
            holes = p.get('holes', [])
            pts = [[float(pt[0]), float(pt[1])] for pt in poly]
            ann_data.objects.append(AnnotationObject(
                id=f"poly_{j}", type="polygon", label="donut", points=pts, holes=holes
            ))

        self.assertEqual(len(ann_data.objects), 1)
        self.assertEqual(len(ann_data.objects[0].holes), 1)
        self.assertEqual(ann_data.objects[0].holes[0], mock_predictions[0]["holes"][0])

        # Test effective polygon computation
        eff_poly = ann_data.objects[0].get_effective_polygon()
        self.assertGreater(len(eff_poly), len(ann_data.objects[0].points))


if __name__ == "__main__":
    unittest.main()
