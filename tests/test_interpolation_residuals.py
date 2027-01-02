"""Interpolation residual regressions.

One shared core (``interpolation.interpolate_object``) backs manual
bbox interpolation, pose keypoint interpolation, track-gap filling and
the three agent tools.  These tests pin the geometry contract:

- holes interpolate (alignment, resampling, grow/shrink, containment
  fallback), OBB/ellipse use parametric angle interpolation with
  equivalent-representation selection, cuboid center/dimensions lerp in
  their own coordinate system (never derived from bbox, unknown
  dimensions never shrink toward zero), point-count mismatches are
  matched/resampled, keypoints match by name with unmatched points
  growing/shrinking, cross-type pairs use the richer common
  representation or switch whole at the midpoint, mask/tag skip with a
  warning, and no result ever pairs frozen geometry with a moving bbox.
- All three HTTP entry points and all three agent tools aggregate
  warnings into the response.
"""
import copy
import json
import math
import unittest

from annotation_model import AnnotationObject, ellipse_bbox
from interpolation import (
    aggregate_warnings, interpolate_object, plan_track_gap_updates,
)


def _bounds(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [round(min(xs), 2), round(min(ys), 2),
            round(max(xs), 2), round(max(ys), 2)]


class _ConsistencyMixin:
    def assertConsistent(self, result):
        """Result must be savable and internally consistent: bbox is the
        bounds of the geometry, mirrors agree, no stale derived fields."""
        self.assertIsNotNone(result)
        errors = AnnotationObject.from_dict(copy.deepcopy(result)).validate()
        self.assertEqual(errors, [], result)
        rtype = result["type"]
        if rtype in ("polygon", "obb", "cuboid") and result.get("points"):
            self.assertEqual(result["bbox"], _bounds(result["points"]),
                             result)
            self.assertEqual(result["polygon"], result["points"], result)
        if rtype == "obb":
            self.assertEqual(result["obb"]["corners"], result["points"])
            self.assertEqual(result["obb"]["angle_deg"],
                             result["angle_deg"])
            cx = sum(p[0] for p in result["points"]) / 4.0
            cy = sum(p[1] for p in result["points"]) / 4.0
            self.assertAlmostEqual(result["obb"]["cx"], cx, places=1)
            self.assertAlmostEqual(result["obb"]["cy"], cy, places=1)
            for stale in ("semantic_polygon", "mask_area",
                          "orientation_axis"):
                self.assertNotIn(stale, result["obb"])
        if rtype == "ellipse":
            e = result["ellipse"]
            self.assertEqual(result["bbox"], ellipse_bbox(
                e["cx"], e["cy"], e["rx"], e["ry"], e["rotation"]))
            self.assertEqual(result["rotation"], e["rotation"])
        if rtype == "cuboid" and result.get("points"):
            cuboid = result["cuboid"]
            if "points" in cuboid:
                self.assertEqual(cuboid["points"], result["points"])
            if "location" in cuboid:
                self.assertEqual(cuboid["location"], cuboid["center"])
            for alias in ("scale", "size"):
                if alias in cuboid:
                    self.assertEqual(cuboid[alias], cuboid["dimensions"])
        if rtype == "points":
            self.assertEqual(result["point_count"], len(result["points"]))
        if rtype == "keypoint" and result.get("bbox"):
            visible = [k for k in result["keypoints"] if k.get("v", 2) > 0]
            self.assertEqual(
                result["bbox"],
                _bounds([[k["x"], k["y"]] for k in visible or
                         result["keypoints"]]))

    def assertWarning(self, warnings, fragment):
        self.assertTrue(
            any(fragment in w for w in warnings),
            f"{fragment!r} not in warnings {warnings}")


class TestInterpolationCore(_ConsistencyMixin, unittest.TestCase):
    def test_bbox_and_metadata_midpoint_switch(self):
        o1 = {"id": "a", "type": "bbox", "label": "car",
              "bbox": [0, 0, 10, 10], "occluded": False, "z_order": 1,
              "score": 0.2, "attributes": {"color": "red", "ocr": "A"},
              "group": 1, "source": "manual", "track_id": 7,
              "custom_meta": "keep-me"}
        o2 = {"id": "a", "type": "bbox", "label": "truck",
              "bbox": [20, 10, 40, 30], "occluded": True, "z_order": 5,
              "score": 0.8, "attributes": {"color": "blue"},
              "group": 2, "source": "ai", "track_id": 7}
        early, warnings = interpolate_object(o1, o2, 0.25)
        late, _ = interpolate_object(o1, o2, 0.75)
        self.assertEqual(early["bbox"], [5.0, 2.5, 17.5, 15.0])
        self.assertEqual(early["label"], "car")
        self.assertNotIn("occluded", early)
        self.assertEqual(early["attributes"], {"color": "red", "ocr": "A"})
        self.assertEqual(early["custom_meta"], "keep-me")
        self.assertAlmostEqual(early["score"], 0.35)
        self.assertEqual(late["label"], "truck")
        self.assertTrue(late["occluded"])
        self.assertEqual(late["attributes"], {"color": "blue"})
        self.assertEqual(late["z_order"], 5)
        self.assertWarning(warnings, "label changes")
        self.assertWarning(warnings, "occluded flag differs")
        self.assertConsistent(early)
        self.assertConsistent(late)

    def test_polygon_holes_equal_counts(self):
        o1 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[0, 0], [40, 0], [40, 40], [0, 40]],
              "holes": [[[10, 10], [20, 10], [20, 20], [10, 20]]]}
        o2 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[20, 0], [60, 0], [60, 40], [20, 40]],
              "holes": [[[30, 10], [40, 10], [40, 20], [30, 20]]]}
        result, warnings = interpolate_object(o1, o2, 0.5)
        self.assertEqual(result["points"],
                         [[10.0, 0.0], [50.0, 0.0], [50.0, 40.0],
                          [10.0, 40.0]])
        self.assertEqual(result["holes"],
                         [[[20.0, 10.0], [30.0, 10.0], [30.0, 20.0],
                           [20.0, 20.0]]])
        self.assertEqual(warnings, [])
        self.assertConsistent(result)

    def test_polygon_ring_rotation_and_winding_alignment(self):
        # Same square, start vertex rotated and winding reversed: the
        # midpoint must be the translated square, not a bowtie morph.
        o1 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}
        o2 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[30, 10], [30, 0], [20, 0], [20, 10]]}
        result, _ = interpolate_object(o1, o2, 0.5)
        self.assertEqual(sorted(map(tuple, result["points"])),
                         [(10.0, 0.0), (10.0, 10.0), (20.0, 0.0),
                          (20.0, 10.0)])
        self.assertConsistent(result)

    def test_polygon_vertex_count_mismatch_resamples(self):
        o1 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[0, 0], [40, 0], [40, 40], [0, 40]]}
        o2 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[20, 0], [40, 0], [60, 0], [60, 40], [20, 40]]}
        result, warnings = interpolate_object(o1, o2, 0.5)
        self.assertEqual(len(result["points"]), 5)
        self.assertWarning(warnings, "arc-length resampled")
        self.assertConsistent(result)

    def test_hole_vertex_count_mismatch_resamples(self):
        o1 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[0, 0], [60, 0], [60, 60], [0, 60]],
              "holes": [[[20, 20], [40, 20], [40, 40], [20, 40]]]}
        o2 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[0, 0], [60, 0], [60, 60], [0, 60]],
              "holes": [[[20, 20], [30, 15], [40, 20], [40, 40],
                         [20, 40]]]}
        result, warnings = interpolate_object(o1, o2, 0.5)
        self.assertEqual(len(result["holes"][0]), 5)
        self.assertWarning(warnings, "hole vertex counts differ")
        self.assertConsistent(result)

    def test_hole_count_mismatch_grows_and_shrinks(self):
        base = {"id": "a", "type": "polygon", "label": "x",
                "points": [[0, 0], [60, 0], [60, 60], [0, 60]]}
        with_hole = dict(base, holes=[[[20, 20], [40, 20], [40, 40],
                                       [20, 40]]])
        growing, warnings = interpolate_object(base, with_hole, 0.5)
        self.assertWarning(warnings, "hole count changes 0 -> 1")
        hole = growing["holes"][0]
        # Half-grown around the hole centroid (30, 30).
        self.assertEqual(_bounds(hole), [25.0, 25.0, 35.0, 35.0])
        shrinking, warnings = interpolate_object(with_hole, base, 0.5)
        self.assertWarning(warnings, "hole count changes 1 -> 0")
        self.assertEqual(_bounds(shrinking["holes"][0]),
                         [25.0, 25.0, 35.0, 35.0])
        self.assertConsistent(growing)
        self.assertConsistent(shrinking)

    def test_holes_matched_by_centroid_not_order(self):
        outer = [[0, 0], [100, 0], [100, 60], [0, 60]]
        hole_a = [[10, 20], [20, 20], [20, 40], [10, 40]]
        hole_b = [[70, 20], [80, 20], [80, 40], [70, 40]]
        o1 = {"id": "a", "type": "polygon", "label": "x",
              "points": outer, "holes": [hole_a, hole_b]}
        o2 = {"id": "a", "type": "polygon", "label": "x",
              "points": outer,
              "holes": [[[80, 20], [90, 20], [90, 40], [80, 40]],
                        [[20, 20], [30, 20], [30, 40], [20, 40]]]}
        result, _ = interpolate_object(o1, o2, 0.5)
        bounds = sorted(_bounds(h) for h in result["holes"])
        self.assertEqual(bounds, [[15.0, 20.0, 25.0, 40.0],
                                  [75.0, 20.0, 85.0, 40.0]])
        self.assertConsistent(result)

    def test_concave_morph_fallbacks_keep_hole_inside(self):
        # L-shape flip: vertex morph self-intersects and the hole
        # escapes; affine-follow fallbacks (or an explicit drop) must
        # keep every intermediate frame savable.
        o1 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[0, 0], [100, 0], [100, 40], [40, 40],
                         [40, 100], [0, 100]],
              "holes": [[[70, 10], [90, 10], [90, 30], [70, 30]]]}
        o2 = {"id": "a", "type": "polygon", "label": "x",
              "points": [[0, 60], [60, 60], [60, 0], [100, 0],
                         [100, 100], [0, 100]],
              "holes": [[[70, 70], [90, 70], [90, 90], [70, 90]]]}
        seen = []
        for t in (0.25, 0.5, 0.75):
            result, warnings = interpolate_object(o1, o2, t)
            seen.extend(warnings)
            self.assertConsistent(result)
        self.assertTrue(any("re-anchored" in w or "dropped" in w
                            for w in seen), seen)

    def test_obb_angle_shortest_arc_period_180(self):
        def obb(angle, cx=50.0, cy=50.0, w=40.0, h=20.0):
            rad = math.radians(angle)
            ux, uy = math.cos(rad), math.sin(rad)
            vx, vy = -uy, ux
            corners = [[cx + sx * w / 2 * ux + sy * h / 2 * vx,
                        cy + sx * w / 2 * uy + sy * h / 2 * vy]
                       for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            return {"id": "a", "type": "obb", "label": "x",
                    "points": corners, "angle_deg": angle,
                    "obb": {"corners": corners, "cx": cx, "cy": cy,
                            "w": w, "h": h, "angle_deg": angle,
                            "method_used": "MANUAL",
                            "semantic_polygon": [[1, 1], [2, 2]],
                            "mask_area": 800,
                            "orientation_axis": [[0, 0], [1, 1]]}}
        result, _ = interpolate_object(obb(170.0), obb(10.0), 0.5)
        # Shortest arc 170 -> 190(=10): midpoint angle 180 == 0, not 90.
        self.assertAlmostEqual(result["angle_deg"] % 180.0, 0.0, places=1)
        self.assertEqual(result["obb"]["method_used"], "MANUAL")
        self.assertConsistent(result)

    def test_obb_equivalent_representation_keeps_same_box(self):
        # (w, h, a) = (40, 20, 0) and (20, 40, 90) are the same box;
        # interpolation must not morph through a square at 45 degrees.
        def obb(w, h, angle):
            rad = math.radians(angle)
            ux, uy = math.cos(rad), math.sin(rad)
            vx, vy = -uy, ux
            corners = [[50 + sx * w / 2 * ux + sy * h / 2 * vx,
                        50 + sx * w / 2 * uy + sy * h / 2 * vy]
                       for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            return {"id": "a", "type": "obb", "label": "x",
                    "points": corners, "angle_deg": angle,
                    "obb": {"corners": corners, "cx": 50, "cy": 50,
                            "w": w, "h": h, "angle_deg": angle}}
        result, _ = interpolate_object(obb(40, 20, 0), obb(20, 40, 90), 0.5)
        self.assertEqual(sorted(map(tuple, result["points"])),
                         [(30.0, 40.0), (30.0, 60.0), (70.0, 40.0),
                          (70.0, 60.0)])
        self.assertConsistent(result)

    def test_ellipse_rotation_wrap_and_equivalence(self):
        o1 = {"id": "a", "type": "ellipse", "label": "x",
              "ellipse": {"cx": 50, "cy": 50, "rx": 30, "ry": 10,
                          "rotation": 170, "x": 50, "width": 30},
              "rotation": 170, "points": [[50, 50]]}
        o2 = {"id": "a", "type": "ellipse", "label": "x",
              "ellipse": {"cx": 70, "cy": 50, "rx": 10, "ry": 30,
                          "rotation": 100},
              "rotation": 100, "points": [[70, 50]]}
        result, _ = interpolate_object(o1, o2, 0.5)
        # Equivalent representation (30, 10, 10) is nearest to
        # (30, 10, 170) on the 180-degree arc: midpoint rotation 0.
        self.assertAlmostEqual(result["ellipse"]["rotation"] % 180.0, 0.0,
                               places=1)
        self.assertEqual(result["ellipse"]["cx"], 60.0)
        self.assertEqual(result["ellipse"]["x"], 60.0)
        self.assertEqual(result["points"], [[60.0, 50.0]])
        self.assertConsistent(result)

    def test_cuboid_image_system_lerp_and_alias_sync(self):
        def cuboid(cx, dims):
            pts = [[cx - 10, 0], [cx + 10, 0], [cx + 10, 20], [cx - 10, 20],
                   [cx - 8, -4], [cx + 12, -4], [cx + 12, 16], [cx - 8, 16]]
            return {"id": "a", "type": "cuboid", "label": "truck",
                    "points": pts,
                    "cuboid": {"points": pts, "center": [cx, 8, 0],
                               "location": [cx, 8, 0],
                               "dimensions": dims, "scale": dims,
                               "coordinate_system": "image"}}
        result, warnings = interpolate_object(
            cuboid(20, [22, 20, 1]), cuboid(60, [42, 30, 1]), 0.5)
        self.assertEqual(result["cuboid"]["center"], [40.0, 8.0, 0.0])
        self.assertEqual(result["cuboid"]["dimensions"], [32.0, 25.0, 1.0])
        self.assertEqual(warnings, [])
        self.assertConsistent(result)

    def test_cuboid_camera_rotation_wrap_and_unknown_dims(self):
        def cuboid(center, dims, ry):
            return {"id": "a", "type": "cuboid", "label": "car",
                    "bbox": [0, 0, 50, 40],
                    "cuboid": {"center": center, "dimensions": dims,
                               "rotation_y": ry,
                               "coordinate_system": "camera"},
                    "attributes": {"dimensions_hwl": [dims[2], dims[1],
                                                      dims[0]],
                                   "location_xyz": center,
                                   "rotation_y": ry}}
        result, warnings = interpolate_object(
            cuboid([0, 1, 10], [4, 2, 1.5], 3.0),
            cuboid([2, 1, 20], [0, 0, 0], -3.0), 0.5)
        self.assertEqual(result["cuboid"]["center"], [1.0, 1.0, 15.0])
        # Unknown [0,0,0] dimensions are carried, not shrunk toward 0.
        self.assertEqual(result["cuboid"]["dimensions"], [4.0, 2.0, 1.5])
        self.assertWarning(warnings, "unknown on one keyframe")
        # rotation_y wraps through pi, not back through 0.
        self.assertAlmostEqual(abs(result["cuboid"]["rotation_y"]),
                               math.pi, places=3)
        # KITTI attribute mirrors stay in sync with the cuboid params.
        self.assertEqual(result["attributes"]["location_xyz"],
                         [1.0, 1.0, 15.0])
        self.assertEqual(result["attributes"]["dimensions_hwl"],
                         [1.5, 2.0, 4.0])
        self.assertConsistent(result)

    def test_cuboid_center_never_derived_from_bbox(self):
        # Stale/moving bbox must not move the center: only the two
        # centers lerp, and the result bbox follows the corners.
        pts1 = [[0, 0], [20, 0], [20, 20], [0, 20],
                [2, -4], [22, -4], [22, 16], [2, 16]]
        pts2 = [[40, 0], [60, 0], [60, 20], [40, 20],
                [42, -4], [62, -4], [62, 16], [42, 16]]
        o1 = {"id": "a", "type": "cuboid", "label": "x", "points": pts1,
              "bbox": [500, 500, 560, 560],
              "cuboid": {"points": pts1, "center": [10, 8, 0],
                         "dimensions": [22, 20, 1],
                         "coordinate_system": "image"}}
        o2 = {"id": "a", "type": "cuboid", "label": "x", "points": pts2,
              "bbox": [900, 900, 960, 960],
              "cuboid": {"points": pts2, "center": [50, 8, 0],
                         "dimensions": [22, 20, 1],
                         "coordinate_system": "image"}}
        result, _ = interpolate_object(o1, o2, 0.5)
        self.assertEqual(result["cuboid"]["center"], [30.0, 8.0, 0.0])
        self.assertEqual(result["bbox"], _bounds(result["points"]))
        self.assertConsistent(result)

    def test_cuboid_coordinate_system_mismatch_switches_params(self):
        pts1 = [[0, 0], [20, 0], [20, 20], [0, 20],
                [2, -4], [22, -4], [22, 16], [2, 16]]
        pts2 = [[40, 0], [60, 0], [60, 20], [40, 20],
                [42, -4], [62, -4], [62, 16], [42, 16]]
        o1 = {"id": "a", "type": "cuboid", "label": "x", "points": pts1,
              "cuboid": {"points": pts1, "center": [11, 8, 0],
                         "dimensions": [22, 20, 1],
                         "coordinate_system": "image"}}
        o2 = {"id": "a", "type": "cuboid", "label": "x", "points": pts2,
              "cuboid": {"points": pts2, "center": [1, 1, 15],
                         "dimensions": [4, 2, 1.5], "rotation_y": 0.5,
                         "coordinate_system": "camera"}}
        early, warnings = interpolate_object(o1, o2, 0.25)
        late, _ = interpolate_object(o1, o2, 0.75)
        self.assertWarning(warnings, "coordinate systems differ")
        self.assertEqual(early["cuboid"]["center"], [11.0, 8.0, 0.0])
        self.assertEqual(late["cuboid"]["center"], [1.0, 1.0, 15.0])
        # 2D corners keep moving on both sides of the switch.
        self.assertNotEqual(early["points"], pts1)
        self.assertNotEqual(late["points"], pts2)
        self.assertConsistent(early)
        self.assertConsistent(late)

    def test_points_unordered_matching_and_count_change(self):
        o1 = {"id": "a", "type": "points", "label": "x",
              "points": [[0, 0], [50, 0]]}
        o2 = {"id": "a", "type": "points", "label": "x",
              "points": [[60, 0], [10, 0], [35, 40]]}
        result, warnings = interpolate_object(o1, o2, 0.5)
        self.assertWarning(warnings, "point count changes 2 -> 3")
        self.assertEqual(len(result["points"]), 3)
        # Matched pairs move halfway; the new point grows from centroid.
        self.assertIn([5.0, 0.0], result["points"])
        self.assertIn([55.0, 0.0], result["points"])
        self.assertConsistent(result)

    def test_polyline_reversal_and_resample(self):
        o1 = {"id": "a", "type": "polyline", "label": "lane",
              "points": [[0, 0], [50, 0]]}
        o2 = {"id": "a", "type": "polyline", "label": "lane",
              "points": [[60, 10], [35, 10], [10, 10]]}
        result, warnings = interpolate_object(o1, o2, 0.5)
        self.assertWarning(warnings, "opposite direction")
        self.assertWarning(warnings, "arc-length resampled")
        self.assertEqual(result["points"][0], [5.0, 5.0])
        self.assertEqual(result["points"][-1], [55.0, 5.0])
        self.assertConsistent(result)

    def test_keypoints_name_match_unmatched_grow_shrink(self):
        o1 = {"id": "p", "type": "keypoint", "label": "person",
              "bbox": [0, 0, 20, 40], "attributes": {"ocr": "keep"},
              "keypoints": [
                  {"name": "nose", "x": 10, "y": 0, "v": 2, "score": 0.4},
                  {"name": "left_wrist", "x": 0, "y": 40, "v": 2}]}
        o2 = {"id": "p", "type": "keypoint", "label": "person",
              "bbox": [20, 0, 50, 40], "attributes": {"ocr": "keep"},
              "keypoints": [
                  {"name": "right_wrist", "x": 50, "y": 40, "v": 1},
                  {"name": "nose", "x": 30, "y": 0, "v": 2, "score": 0.8}]}
        result, warnings = interpolate_object(o1, o2, 0.5)
        by_name = {k["name"]: k for k in result["keypoints"]}
        # kf2-only point is present and moving, kf1-only is not frozen.
        self.assertEqual(set(by_name),
                         {"nose", "left_wrist", "right_wrist"})
        self.assertEqual((by_name["nose"]["x"], by_name["nose"]["y"]),
                         (20.0, 0.0))
        self.assertAlmostEqual(by_name["nose"]["score"], 0.6)
        self.assertNotEqual(by_name["left_wrist"]["x"], 0)
        self.assertNotEqual(by_name["right_wrist"]["x"], 50)
        self.assertEqual(result["attributes"], {"ocr": "keep"})
        self.assertWarning(warnings, "left_wrist")
        self.assertWarning(warnings, "right_wrist")
        self.assertConsistent(result)

    def test_mask_and_tag_skip_with_warning(self):
        for shape in ("mask", "tag"):
            o1 = {"id": "a", "type": shape, "label": "x",
                  "bbox": [0, 0, 10, 10]}
            o2 = {"id": "a", "type": shape, "label": "x",
                  "bbox": [20, 20, 30, 30]}
            result, warnings = interpolate_object(o1, o2, 0.5)
            self.assertIsNone(result)
            self.assertWarning(warnings, "cannot be interpolated")

    def test_cross_type_rich_representations(self):
        cases = [
            # (o1, o2, expected result type)
            ({"type": "bbox", "bbox": [0, 0, 20, 20]},
             {"type": "polygon",
              "points": [[30, 0], [60, 0], [45, 30]]}, "polygon"),
            ({"type": "bbox", "bbox": [0, 0, 20, 20]},
             {"type": "obb", "points": [[30, 0], [60, 0], [60, 20],
                                        [30, 20]],
              "angle_deg": 0}, "obb"),
            ({"type": "obb", "points": [[0, 0], [30, 0], [30, 20], [0, 20]],
              "angle_deg": 0},
             {"type": "polygon",
              "points": [[40, 0], [70, 0], [55, 30]]}, "polygon"),
            ({"type": "ellipse",
              "ellipse": {"cx": 20, "cy": 20, "rx": 15, "ry": 8,
                          "rotation": 20}},
             {"type": "polygon",
              "points": [[50, 0], [80, 0], [65, 40]]}, "polygon"),
            ({"type": "bbox", "bbox": [0, 0, 20, 20]},
             {"type": "ellipse",
              "ellipse": {"cx": 50, "cy": 20, "rx": 15, "ry": 8,
                          "rotation": 0}}, "ellipse"),
        ]
        for raw1, raw2, expected in cases:
            o1 = dict(raw1, id="a", label="x")
            o2 = dict(raw2, id="a", label="x")
            result, warnings = interpolate_object(o1, o2, 0.5)
            self.assertEqual(result["type"], expected, (raw1, raw2))
            self.assertWarning(warnings, "shape type changes")
            self.assertConsistent(result)
            # Geometry actually moved toward the end keyframe.
            self.assertNotEqual(result.get("bbox"), o1.get("bbox"))

    def test_cross_type_no_common_representation_switches_whole(self):
        o1 = {"id": "a", "type": "keypoint", "label": "person",
              "keypoints": [{"name": "nose", "x": 10, "y": 10, "v": 2},
                            {"name": "hip", "x": 10, "y": 40, "v": 2}]}
        o2 = {"id": "a", "type": "polygon", "label": "person",
              "points": [[40, 0], [70, 0], [70, 50], [40, 50]]}
        early, warnings = interpolate_object(o1, o2, 0.25)
        late, _ = interpolate_object(o1, o2, 0.75)
        self.assertEqual(early["type"], "keypoint")
        self.assertEqual(late["type"], "polygon")
        self.assertWarning(warnings, "no common representation")
        # The kept shape and its bbox always agree (no frozen geometry
        # under a moving bbox).
        self.assertConsistent(early)
        self.assertConsistent(late)

    def test_every_type_pair_is_consistent_or_skipped(self):
        samples = {
            "bbox": {"bbox": [10, 10, 50, 50]},
            "polygon": {"points": [[10, 10], [50, 10], [50, 50],
                                   [10, 50]],
                        "holes": [[[25, 25], [35, 25], [35, 35],
                                   [25, 35]]]},
            "polyline": {"points": [[10, 30], [30, 10], [50, 30]]},
            "points": {"points": [[15, 15], [45, 15], [30, 45]]},
            "ellipse": {"ellipse": {"cx": 30, "cy": 30, "rx": 20,
                                    "ry": 12, "rotation": 15}},
            "cuboid": {"points": [[10, 10], [50, 10], [50, 50], [10, 50],
                                  [16, 4], [56, 4], [56, 44], [16, 44]],
                       "cuboid": {"center": [33, 27, 0],
                                  "dimensions": [46, 40, 1],
                                  "coordinate_system": "image"}},
            "keypoint": {"keypoints": [
                {"name": "nose", "x": 30, "y": 10, "v": 2},
                {"name": "hip", "x": 30, "y": 45, "v": 2}]},
            "obb": {"points": [[10, 15], [50, 5], [55, 35], [15, 45]],
                    "angle_deg": -14},
            "mask": {"bbox": [10, 10, 50, 50]},
            "tag": {},
        }
        shifted = {
            "bbox": {"bbox": [40, 30, 90, 80]},
            "polygon": {"points": [[40, 30], [90, 30], [90, 80],
                                   [40, 80]]},
            "polyline": {"points": [[40, 60], [65, 35], [90, 60]]},
            "points": {"points": [[45, 35], [85, 35], [65, 75]]},
            "ellipse": {"ellipse": {"cx": 65, "cy": 55, "rx": 25,
                                    "ry": 15, "rotation": 40}},
            "cuboid": {"points": [[40, 30], [90, 30], [90, 80], [40, 80],
                                  [47, 23], [97, 23], [97, 73], [47, 73]],
                       "cuboid": {"center": [68, 51, 0],
                                  "dimensions": [57, 50, 1],
                                  "coordinate_system": "image"}},
            "keypoint": {"keypoints": [
                {"name": "nose", "x": 65, "y": 35, "v": 2},
                {"name": "hip", "x": 65, "y": 75, "v": 2}]},
            "obb": {"points": [[45, 35], [90, 45], [85, 75], [40, 65]],
                    "angle_deg": 12},
            "mask": {"bbox": [40, 30, 90, 80]},
            "tag": {},
        }
        for type1, geom1 in samples.items():
            for type2, geom2 in shifted.items():
                o1 = dict(copy.deepcopy(geom1), id="a", type=type1,
                          label="x")
                o2 = dict(copy.deepcopy(geom2), id="a", type=type2,
                          label="x")
                for t in (0.25, 0.5, 0.75):
                    result, warnings = interpolate_object(o1, o2, t)
                    if result is None:
                        self.assertTrue(warnings, (type1, type2, t))
                        continue
                    self.assertConsistent(result)
                    if type1 != type2:
                        self.assertTrue(warnings, (type1, type2, t, result))

    def test_plan_track_gaps_warnings(self):
        def frame(fn, objects=None, text=None, raw=None):
            row = {"frame_number": fn, "annotations_json": raw,
                   "bboxes_text": text}
            if objects is not None:
                row["annotations_json"] = json.dumps(
                    {"objects": objects, "classifications": []})
            return row

        poly = lambda x: {"id": "poly1", "type": "polygon", "label": "x",
                          "points": [[x, 0], [x + 20, 0], [x + 20, 20],
                                     [x, 20]]}
        mask = lambda x: {"id": "mask1", "type": "mask", "label": "x",
                          "bbox": [x, 0, x + 10, 10]}
        frames = [
            frame(0, [poly(0), mask(0)], text="not,a,valid,line"),
            frame(1, raw="{corrupt json"),
            frame(2, [poly(20), mask(20)]),
            frame(300, [poly(40)]),
        ]
        plan = plan_track_gap_updates(frames)
        planned = {(fn, oid): obj for fn, oid, obj in plan["planned"]}
        self.assertEqual(planned[(1, "poly1")]["type"], "polygon")
        self.assertNotIn((1, "mask1"), planned)
        warnings = plan["warnings"]
        self.assertWarning(warnings, "corrupt")
        self.assertWarning(warnings, "legacy bbox line")
        self.assertWarning(warnings, "mask objects cannot be interpolated")
        self.assertWarning(warnings, "limit 200")
        self.assertTrue(plan["found"])
        missing = plan_track_gap_updates(frames, object_id="nope")
        self.assertFalse(missing["found"])

    def test_aggregate_warnings_dedupes_and_caps(self):
        merged = aggregate_warnings(["a", "b"], ["b", "c"])
        self.assertEqual(merged, ["a", "b", "c"])
        capped = aggregate_warnings([f"w{i}" for i in range(60)])
        self.assertEqual(len(capped), 51)
        self.assertIn("more interpolation warning", capped[-1])


# ---------------------------------------------------------------------------
# Entry-point integration (HTTP routes + agent tools)
# ---------------------------------------------------------------------------

import app as app_module
import auth_tokens
import config
import database
from tests.helpers import (
    cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc,
)


class TestInterpolationEntryPoints(_ConsistencyMixin, unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        ensure_test_user_ready("admin", "annotator")
        admin = database.get_user_with_hash_by_username("admin")
        self.admin_token = auth_tokens.generate_auth_token(admin, config.STORAGE_DIR)
        self.app = app_module.app
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def tearDown(self):
        for vu in self.created_videos:
            cleanup_video(vu)

    def _headers(self):
        return {"Authorization": f"Bearer {self.admin_token}",
                "Content-Type": "application/json"}

    def _post(self, path, payload):
        return self.client.post(path, data=json.dumps(payload),
                                headers=self._headers())

    def _mk_video(self, frames=5):
        vu = create_frame_project(unique_desc("interp"), frames=frames,
                                  annotation_type="mixed", with_media=True)
        self.created_videos.append(vu)
        return vu

    def _save(self, vu, frame, objects, version=1):
        r = self._post("/saveFrameAnnotations", {
            "video_uuid": vu, "frame_number": frame,
            "expected_version": version,
            "annotations_json": {"objects": objects,
                                 "classifications": []}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        return r

    def _objects(self, vu, frame):
        ann = database.get_frame_annotations(vu, frame) or {}
        return {o["id"]: o for o in ann.get("objects", [])}

    def _agent(self, tool, arguments):
        r = self._post("/api/agent/execute",
                       {"tool": tool, "arguments": arguments})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body = r.get_json() or {}
        return body.get("result") if isinstance(body.get("result"), dict) \
            else body

    def test_manual_rich_payload_preserves_polygon_holes(self):
        vu = self._mk_video(frames=3)
        start = {"id": "o1", "type": "polygon", "label": "car",
                 "points": [[0, 0], [40, 0], [40, 40], [0, 40]],
                 "holes": [[[10, 10], [20, 10], [20, 20], [10, 20]]],
                 "x1": 0, "y1": 0, "x2": 40, "y2": 40}
        end = {"id": "o1", "type": "polygon", "label": "car",
               "points": [[20, 0], [60, 0], [60, 40], [20, 40]],
               "holes": [[[30, 10], [40, 10], [40, 20], [30, 20]]],
               "x1": 20, "y1": 0, "x2": 60, "y2": 40}
        r = self._post("/api/interpolateBboxes", {
            "video_uuid": vu, "object_id": "o1", "expected_version": 1,
            "start_frame": {"frame_number": 0, "bbox": start},
            "end_frame": {"frame_number": 2, "bbox": end}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        mid = self._objects(vu, 1)["o1"]
        self.assertEqual(mid["type"], "polygon")
        self.assertEqual(mid["holes"],
                         [[[20.0, 10.0], [30.0, 10.0], [30.0, 20.0],
                           [20.0, 20.0]]])
        self.assertConsistent(mid)

    def test_manual_plain_payload_enriches_from_stored_shape(self):
        vu = self._mk_video(frames=3)
        poly = lambda x: {"id": "o1", "type": "polygon", "label": "car",
                          "points": [[x, 0], [x + 40, 0], [x + 40, 40],
                                     [x, 40]],
                          "holes": [[[x + 10, 10], [x + 20, 10],
                                     [x + 20, 20], [x + 10, 20]]]}
        self._save(vu, 0, [poly(0)])
        self._save(vu, 2, [poly(20)])
        r = self._post("/api/interpolateBboxes", {
            "video_uuid": vu, "object_id": "o1", "expected_version": 1,
            "start_frame": {"frame_number": 0, "bbox": {
                "x1": 0, "y1": 0, "x2": 40, "y2": 40, "label": "car"}},
            "end_frame": {"frame_number": 2, "bbox": {
                "x1": 20, "y1": 0, "x2": 60, "y2": 40, "label": "car"}}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        mid = self._objects(vu, 1)["o1"]
        self.assertEqual(mid["type"], "polygon")
        self.assertTrue(mid.get("holes"))
        self.assertConsistent(mid)

    def test_manual_warnings_aggregated_in_response(self):
        vu = self._mk_video(frames=3)
        r = self._post("/api/interpolateBboxes", {
            "video_uuid": vu, "object_id": "o1", "expected_version": 1,
            "start_frame": {"frame_number": 0, "bbox": {
                "x1": 0, "y1": 0, "x2": 20, "y2": 20, "label": "car"}},
            "end_frame": {"frame_number": 2, "bbox": {
                "x1": 20, "y1": 0, "x2": 40, "y2": 20, "label": "truck"}}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        warnings = (r.get_json() or {}).get("warnings") or []
        self.assertWarning(warnings, "label changes")

    def test_pose_route_keeps_end_only_keypoint_and_metadata(self):
        vu = self._mk_video(frames=3)
        self._save(vu, 0, [{
            "id": "p1", "type": "keypoint", "label": "person",
            "bbox": [0, 0, 20, 40], "attributes": {"ocr": "keep"},
            "keypoints": [{"name": "nose", "x": 10, "y": 0, "v": 2}]}])
        self._save(vu, 2, [{
            "id": "p1", "type": "keypoint", "label": "person",
            "bbox": [20, 0, 50, 40], "attributes": {"ocr": "keep"},
            "keypoints": [{"name": "nose", "x": 30, "y": 0, "v": 2},
                          {"name": "wrist", "x": 50, "y": 40, "v": 2}]}])
        r = self._post("/api/interpolatePoseKeypoints", {
            "video_uuid": vu, "object_id": "p1",
            "start_frame_number": 0, "end_frame_number": 2,
            "expected_version": 1})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        warnings = (r.get_json() or {}).get("warnings") or []
        self.assertWarning(warnings, "wrist")
        mid = self._objects(vu, 1)["p1"]
        names = {k["name"] for k in mid["keypoints"]}
        self.assertEqual(names, {"nose", "wrist"})
        self.assertEqual(mid["attributes"], {"ocr": "keep"})
        self.assertConsistent(mid)

    def test_track_gaps_route_preserves_all_shape_types(self):
        vu = self._mk_video(frames=3)
        obb = lambda cx: {
            "id": "obb1", "type": "obb", "label": "car",
            "points": [[cx - 20, 10], [cx + 20, 10], [cx + 20, 30],
                       [cx - 20, 30]],
            "angle_deg": 0,
            "obb": {"corners": [[cx - 20, 10], [cx + 20, 10],
                                [cx + 20, 30], [cx - 20, 30]],
                    "cx": cx, "cy": 20, "w": 40, "h": 20,
                    "angle_deg": 0}}
        ellipse = lambda cx: {
            "id": "ell1", "type": "ellipse", "label": "sign",
            "ellipse": {"cx": cx, "cy": 60, "rx": 15, "ry": 8,
                        "rotation": 10}, "rotation": 10}
        cuboid = lambda cx: {
            "id": "cub1", "type": "cuboid", "label": "truck",
            "points": [[cx - 10, 0], [cx + 10, 0], [cx + 10, 20],
                       [cx - 10, 20], [cx - 8, -4], [cx + 12, -4],
                       [cx + 12, 16], [cx - 8, 16]],
            "cuboid": {"center": [cx, 8, 0], "dimensions": [22, 20, 1],
                       "coordinate_system": "image"}}
        mask = lambda x: {"id": "mask1", "type": "mask", "label": "car",
                          "bbox": [x, 0, x + 10, 10]}
        self._save(vu, 0, [obb(30), ellipse(30), cuboid(30), mask(0)])
        self._save(vu, 2, [obb(70), ellipse(70), cuboid(70), mask(20)])
        r = self._post("/api/interpolateTrackGaps", {
            "video_uuid": vu, "expected_version": 1})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        body = r.get_json() or {}
        self.assertWarning(body.get("warnings") or [],
                           "mask objects cannot be interpolated")
        mid = self._objects(vu, 1)
        self.assertEqual(mid["obb1"]["type"], "obb")
        self.assertEqual(mid["obb1"]["obb"]["cx"], 50.0)
        self.assertEqual(mid["ell1"]["type"], "ellipse")
        self.assertEqual(mid["ell1"]["ellipse"]["cx"], 50.0)
        self.assertEqual(mid["cub1"]["type"], "cuboid")
        self.assertEqual(mid["cub1"]["cuboid"]["center"], [50.0, 8.0, 0.0])
        self.assertNotIn("mask1", mid)
        for obj in mid.values():
            self.assertConsistent(obj)

    def test_agent_bboxes_reuses_one_object_id(self):
        vu = self._mk_video(frames=4)
        result = self._agent("z2yy_interpolate_bboxes", {
            "video_uuid": vu, "start_frame": 0, "end_frame": 3,
            "start_bbox": [0, 0, 20, 20], "end_bbox": [30, 0, 50, 20],
            "class_name": "car", "expected_version": 1})
        object_id = result["object_id"]
        self.assertEqual(result["interpolated_frames"], 2)
        for frame in (1, 2):
            objects = self._objects(vu, frame)
            self.assertIn(object_id, objects)
            self.assertEqual(len(objects), 1)

    def test_agent_rich_object_and_pose_name_matching(self):
        vu = self._mk_video(frames=3)
        start = {"id": "poly1", "type": "polygon", "label": "car",
                 "points": [[0, 0], [40, 0], [40, 40], [0, 40]],
                 "holes": [[[10, 10], [20, 10], [20, 20], [10, 20]]]}
        end = {"id": "poly1", "type": "polygon", "label": "car",
               "points": [[20, 0], [60, 0], [60, 40], [20, 40]],
               "holes": [[[30, 10], [40, 10], [40, 20], [30, 20]]]}
        result = self._agent("z2yy_interpolate_bboxes", {
            "video_uuid": vu, "start_frame": 0, "end_frame": 2,
            "start_object": start, "end_object": end,
            "object_id": "poly1", "class_name": "car",
            "expected_version": 1})
        self.assertEqual(result["interpolated_frames"], 1)
        mid = self._objects(vu, 1)["poly1"]
        self.assertEqual(mid["type"], "polygon")
        self.assertTrue(mid.get("holes"))
        self.assertConsistent(mid)

        vu2 = self._mk_video(frames=3)
        result = self._agent("z2yy_interpolate_pose_keypoints", {
            "video_uuid": vu2, "start_frame": 0, "end_frame": 2,
            "start_keypoints": [{"name": "nose", "x": 10, "y": 0, "v": 2}],
            "end_keypoints": [{"name": "wrist", "x": 50, "y": 40, "v": 2},
                              {"name": "nose", "x": 30, "y": 0, "v": 2}],
            "class_name": "person", "object_id": "pose1",
            "expected_version": 1})
        self.assertWarning(result.get("warnings") or [], "wrist")
        mid = self._objects(vu2, 1)["pose1"]
        self.assertEqual({k["name"] for k in mid["keypoints"]},
                         {"nose", "wrist"})
        self.assertConsistent(mid)

    def test_agent_track_gaps_preserves_polygon_and_warns(self):
        vu = self._mk_video(frames=3)
        poly = lambda x: {"id": "poly1", "type": "polygon", "label": "car",
                          "points": [[x, 0], [x + 40, 0], [x + 40, 40],
                                     [x, 40]],
                          "holes": [[[x + 10, 10], [x + 20, 10],
                                     [x + 20, 20], [x + 10, 20]]]}
        tag = {"id": "tag1", "type": "tag", "label": "car"}
        self._save(vu, 0, [poly(0), tag])
        self._save(vu, 2, [poly(20), tag])
        result = self._agent("z2yy_interpolate_track_gaps", {
            "video_uuid": vu, "expected_version": 1})
        self.assertWarning(result.get("warnings") or [],
                           "tag objects cannot be interpolated")
        mid = self._objects(vu, 1)
        self.assertEqual(mid["poly1"]["type"], "polygon")
        self.assertTrue(mid["poly1"].get("holes"))
        self.assertNotIn("tag1", mid)
        self.assertConsistent(mid["poly1"])


if __name__ == "__main__":
    unittest.main()
