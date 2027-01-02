"""P0 shape-fidelity tests for assisted annotation paths.

Model inference is mocked at the prediction boundary only; adapter,
database save/sync, background tasks and HTTP routes run for real
against the isolated clone database.
"""
import sys
import types as _types

# Import stand-ins ONLY so modules that unconditionally `import torch`
# can load in this venv (no torch installed).  No AI inference runs in
# these tests; predictions are mocked at the boundary.
def _install_torch_stub():
    if "torch" in sys.modules:
        return
    torch = _types.ModuleType("torch")
    torch.cuda = _types.SimpleNamespace(
        is_available=lambda: False, empty_cache=lambda: None,
        device_count=lambda: 0)
    torch.hub = _types.SimpleNamespace(get_dir=lambda: "/tmp")
    torch.nn = _types.ModuleType("torch.nn")
    torch.nn.functional = _types.ModuleType("torch.nn.functional")
    torch.no_grad = lambda: __import__("contextlib").nullcontext()
    torch.inference_mode = torch.no_grad
    torch.device = lambda *a, **k: "cpu"
    sys.modules.update({"torch": torch, "torch.hub": torch.hub,
                        "torch.nn": torch.nn,
                        "torch.nn.functional": torch.nn.functional})
    tv = _types.ModuleType("torchvision")
    tv.ops = _types.SimpleNamespace(nms=lambda *a, **k: None,
                                    box_iou=lambda *a, **k: None)
    sys.modules.update({"torchvision": tv, "torchvision.ops": tv.ops})

_install_torch_stub()
if "webview" not in sys.modules:
    _wv = _types.ModuleType("webview")
    _wv.create_window = lambda *a, **k: None
    _wv.start = lambda *a, **k: None
    sys.modules["webview"] = _wv

import json
import math
import unittest
from unittest import mock

import database
from annotation_model import AnnotationData, AnnotationObject
from shape_adapters import (
    DegeneratePredictionError, UnsupportedShapeError, adapt_prediction,
    append_dedup, interpolate_object, polygon_peak_point,
    target_for_project_type,
)
from tests.helpers import create_frame_project, ensure_test_user_ready, unique_desc

database.init_db()

PRED = {
    "box": [10, 10, 50, 40],
    "polygon": [[12, 12], [48, 14], [44, 38], [16, 36]],
    "holes": [[[24, 20], [30, 20], [30, 26], [24, 26]]],
    "score": 0.87,
    "polygon_source": "mask",
    "obb": {"corners": [[12, 12], [48, 14], [44, 38], [16, 36]],
            "cx": 30, "cy": 25, "w": 36, "h": 24, "angle_deg": 3.0,
            "method_used": "MIN_AREA_RECT"},
}
CONCAVE = [[0, 0], [60, 0], [60, 20], [20, 20], [20, 60], [0, 60]]


def point_in_ring(pt, ring):
    x, y = pt
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


class TestAdapter(unittest.TestCase):
    def test_all_supported_targets(self):
        for target, typ in [("bbox", "bbox"), ("polygon", "polygon"),
                            ("obb", "obb"), ("points", "points")]:
            obj, quality = adapt_prediction(dict(PRED), target, "car")
            self.assertEqual(obj.type, typ)
            self.assertEqual(obj.score, 0.87)
            self.assertGreater(quality, 0)
        obj, _ = adapt_prediction(dict(PRED), "polygon", "car")
        self.assertEqual(len(obj.holes), 1)

    def test_unsupported_targets_raise(self):
        for target in ("polyline", "ellipse", "cuboid", "classification", "pose"):
            with self.assertRaises(UnsupportedShapeError):
                adapt_prediction(dict(PRED), target, "car")
        for ptype in ("polyline", "ellipse", "cuboid", "classification", "pose"):
            with self.assertRaises(UnsupportedShapeError):
                target_for_project_type(ptype)
        self.assertEqual(target_for_project_type("mixed"), "bbox")
        self.assertEqual(target_for_project_type("points"), "points")

    def test_degenerate_never_invents_geometry(self):
        with self.assertRaises(DegeneratePredictionError):
            adapt_prediction({"box": [0, 0, 0, 0]}, "bbox", "car")
        with self.assertRaises(DegeneratePredictionError):
            adapt_prediction({"box": [float("nan"), 0, 10, 10]}, "points", "car")
        with self.assertRaises(DegeneratePredictionError):
            adapt_prediction({"box": [True, 0, 10, 10]}, "bbox", "car")
        with self.assertRaises(DegeneratePredictionError):
            adapt_prediction(dict(PRED, polygon_source="box_fallback",
                                  polygon=[[10, 10], [50, 10], [50, 40], [10, 40]]),
                             "polygon", "car")
        fake_obb = dict(PRED)
        fake_obb.pop("polygon")
        fake_obb["obb"] = {"corners": [[10, 10], [50, 10], [50, 40], [10, 40]],
                           "angle_deg": 0.0, "method_used": "BBOX_FALLBACK"}
        with self.assertRaises(DegeneratePredictionError):
            adapt_prediction(fake_obb, "obb", "car")
        with self.assertRaises(DegeneratePredictionError):
            adapt_prediction({"box": [10, 10, 50, 40]}, "obb", "car")

    def test_obb_from_real_polygon(self):
        pred = {k: v for k, v in PRED.items() if k != "obb"}
        obj, quality = adapt_prediction(pred, "obb", "car")
        self.assertEqual(obj.type, "obb")
        self.assertEqual(len(obj.points), 4)
        self.assertAlmostEqual(quality, 0.8)

    def test_points_peak_inside_concave(self):
        pt, quality = polygon_peak_point(CONCAVE)
        self.assertTrue(point_in_ring(pt, CONCAVE), pt)
        self.assertEqual(quality, 1.0)
        obj, _ = adapt_prediction(
            {"box": [0, 0, 60, 60], "polygon": CONCAVE,
             "polygon_source": "mask", "score": 0.5}, "points", "car")
        self.assertTrue(point_in_ring(obj.points[0], CONCAVE))

    def test_dedupe(self):
        obj, _ = adapt_prediction(dict(PRED), "bbox", "car")
        objects = [obj]
        again, _ = adapt_prediction(dict(PRED), "bbox", "car")
        added, skipped = append_dedup(objects, [again])
        self.assertEqual((added, skipped), (0, 1))


class TestInterpolation(unittest.TestCase):
    def test_obb_angle_shortest_arc(self):
        def obb(angle):
            return AnnotationObject(
                id="o1", type="obb", label="car",
                points=[[0, 0], [40, 0], [40, 20], [0, 20]],
                angle_deg=angle,
                obb={"corners": [[0, 0], [40, 0], [40, 20], [0, 20]],
                     "cx": 20, "cy": 10, "w": 40, "h": 20,
                     "angle_deg": angle, "method_used": "AI"})
        mid = interpolate_object(obb(170.0), obb(10.0), 0.5)
        self.assertEqual(mid.type, "obb")
        self.assertAlmostEqual(mid.angle_deg % 180, 0.0, places=3)

    def test_polygon_resample_not_rectangle(self):
        a = AnnotationObject(id="p1", type="polygon", label="car",
                             points=[[0, 0], [40, 0], [20, 30]])
        b = AnnotationObject(id="p1", type="polygon", label="car",
                             points=[[10, 0], [50, 0], [50, 30], [10, 30]])
        mid = interpolate_object(a, b, 0.5)
        self.assertEqual(mid.type, "polygon")
        self.assertGreaterEqual(len(mid.points), 4)

    def test_all_types_preserved(self):
        cases = [
            ("bbox", dict(bbox=[0, 0, 10, 10]), dict(bbox=[10, 10, 30, 30])),
            ("polyline", dict(points=[[0, 0], [10, 10]]),
             dict(points=[[10, 0], [20, 10]])),
            ("points", dict(points=[[0, 0]]), dict(points=[[10, 10]])),
            ("ellipse", dict(ellipse={"cx": 10, "cy": 10, "rx": 5, "ry": 3,
                                      "rotation": 170}),
             dict(ellipse={"cx": 20, "cy": 20, "rx": 7, "ry": 4,
                           "rotation": 10})),
            ("cuboid",
             dict(points=[[0, 0], [40, 0], [40, 30], [0, 30],
                          [10, 10], [50, 10], [50, 40], [10, 40]]),
             dict(points=[[10, 0], [50, 0], [50, 30], [10, 30],
                          [20, 10], [60, 10], [60, 40], [20, 40]])),
            ("keypoint", dict(keypoints=[{"name": "nose", "x": 0, "y": 0, "v": 2}]),
             dict(keypoints=[{"name": "nose", "x": 10, "y": 10, "v": 2}])),
        ]
        for typ, ka, kb in cases:
            a = AnnotationObject(id="x1", type=typ, label="car", **ka)
            b = AnnotationObject(id="x1", type=typ, label="car", **kb)
            mid = interpolate_object(a, b, 0.5)
            self.assertEqual(mid.type, typ, typ)
        with self.assertRaises(UnsupportedShapeError):
            interpolate_object(
                AnnotationObject(id="x", type="bbox", label="c", bbox=[0, 0, 9, 9]),
                AnnotationObject(id="x", type="polygon", label="c",
                                 points=[[0, 0], [9, 0], [9, 9]]), 0.5)


class TestPreannotationMatrix(unittest.TestCase):
    def test_model_project_matrix(self):
        import background_tasks as bt
        expected = {
            ("cls", "classification"): "classification",
            ("obb", "obb"): "obb", ("obb", "detection"): "bbox",
            ("obb", "mixed"): "bbox", ("obb", "points"): "points",
            ("pose", "pose"): "keypoint", ("pose", "mixed"): "keypoint",
            ("pose", "detection"): "bbox",
            ("seg", "segmentation"): "polygon", ("seg", "mixed"): "polygon",
            ("seg", "detection"): "bbox", ("seg", "obb"): "obb",
            ("seg", "points"): "points",
            ("det", "detection"): "bbox", ("det", "mixed"): "bbox",
            ("det", "points"): "points",
        }
        types = ["detection", "obb", "segmentation", "pose", "classification",
                 "polyline", "points", "ellipse", "cuboid", "mixed"]
        for kind in ("cls", "obb", "pose", "seg", "det"):
            for ptype in types:
                self.assertEqual(bt._preannotation_target(kind, ptype),
                                 expected.get((kind, ptype)),
                                 f"{kind} x {ptype}")


class TestDatabasePaths(unittest.TestCase):
    def _project(self, annotation_type, frames=3):
        vu = create_frame_project(unique_desc("p0"), frames=frames,
                                  annotation_type=annotation_type)
        database.add_class_label("car", video_uuid=vu)
        return vu

    def _objects(self, vu, fn=0):
        ann = database.get_frame_annotations(vu, fn) or {}
        return ann.get("objects") or []

    def test_batch_apply_points_mixed_and_rerun_dedupe(self):
        import background_tasks as bt
        for ptype, expected_type in [("points", "points"), ("mixed", "bbox"),
                                     ("segmentation", "polygon"),
                                     ("obb", "obb"), ("detection", "bbox")]:
            vu = self._project(ptype)
            with mock.patch("ai_models.predict_by_class_text",
                            return_value=[dict(PRED)]):
                bt.apply_class_to_videos_task(
                    f"t-{ptype}", [vu], "car", 0.5, None, True)
                bt.apply_class_to_videos_task(
                    f"t2-{ptype}", [vu], "car", 0.5, None, True)
            objects = self._objects(vu)
            self.assertEqual(len(objects), 1, (ptype, objects))
            self.assertEqual(objects[0]["type"], expected_type, ptype)
            self.assertEqual(objects[0].get("score"), 0.87, ptype)
            if ptype == "mixed":
                text = (database.get_frame_bboxes(vu, 0) or {}).get("bboxes_text") or ""
                self.assertIn("car", text)

    def test_batch_apply_preserves_legacy_bbox(self):
        import background_tasks as bt
        vu = self._project("segmentation")
        database.save_frame_bboxes(vu, 0, "1,2,20,30,car,legacy1")
        with mock.patch("ai_models.predict_by_class_text",
                        return_value=[dict(PRED)]):
            bt.apply_class_to_videos_task("t-legacy", [vu], "car", 0.5, None, True)
        ids = {o["id"] for o in self._objects(vu)}
        self.assertIn("legacy1", ids)
        self.assertTrue(any(o["type"] == "polygon" for o in self._objects(vu)))

    def test_tracking_save_preserves_other_shapes(self):
        import background_tasks as bt
        vu = self._project("mixed")
        existing = AnnotationData(objects=[
            AnnotationObject(id="keep1", type="ellipse", label="car",
                             ellipse={"cx": 20, "cy": 20, "rx": 5, "ry": 3,
                                      "rotation": 0}),
            AnnotationObject(id="poly1", type="polygon", label="car",
                             points=[[0, 0], [10, 0], [10, 10]]),
        ], classifications=["day"])
        database.save_frame_annotations(vu, 0, existing.to_json())
        results = {0: [dict(PRED, id="poly1", label="car"),
                       dict(PRED, id="bad1", label="car")]}
        stats = bt.save_tracking_results(
            vu, results, type_by_id={"poly1": "polygon", "bad1": "ellipse"})
        self.assertEqual(stats["objects_saved"], 1)
        self.assertEqual(stats["skipped_unsupported"], 1)
        objects = self._objects(vu)
        by_id = {o["id"]: o for o in objects}
        self.assertEqual(len(objects), 2)
        self.assertEqual(by_id["poly1"]["type"], "polygon")
        self.assertEqual(by_id["keep1"]["type"], "ellipse")
        ann = database.get_frame_annotations(vu, 0)
        self.assertEqual(ann.get("classifications"), ["day"])

    def test_suggestion_conversion_no_fake_shapes(self):
        vu = self._project("segmentation")
        stats = database.convert_suggestions_to_formal_annotations(
            vu, 0, "10,10,50,40,car")
        self.assertEqual(stats["added"], 0)
        self.assertEqual(stats["skipped_degenerate"], 1)
        self.assertEqual(self._objects(vu), [])
        vu2 = self._project("polyline")
        stats = database.convert_suggestions_to_formal_annotations(
            vu2, 0, "10,10,50,40,car")
        self.assertEqual(stats["skipped_unsupported"], 1)
        self.assertEqual(self._objects(vu2), [])
        text = (database.get_frame_bboxes(vu2, 0) or {}).get("bboxes_text") or ""
        self.assertNotIn("car", text)

    def test_atomic_update_preserves_legacy_bboxes(self):
        vu = self._project("mixed")
        database.save_frame_bboxes(vu, 0, "1,2,20,30,car,legacy1\n40,40,60,60,car,legacy2")
        meta = database.get_frame_annotations_meta(vu, 0)
        def _mut(ann):
            ann.classifications.append("day")
            return ann
        res = database.apply_atomic_frame_updates(
            [(vu, 0, meta.get("version"), _mut)])
        self.assertTrue(res.get("success"), res)
        ids = {o["id"] for o in self._objects(vu)}
        self.assertTrue({"legacy1", "legacy2"} <= ids, ids)

    def test_bbox_text_obb_suffix_does_not_pollute_id(self):
        from bbox_writer import convert_text_to_rects_and_labels
        rects, labels, ids = convert_text_to_rects_and_labels(
            "10,10,50,40,car,obj1,12;12|48;14|44;38|16;36|3.0")
        self.assertEqual(labels, ["car"])
        self.assertEqual(ids, ["obj1"])


class TestHttpGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as app_module
        import auth_tokens
        import config
        ensure_test_user_ready("admin")
        cls.app = app_module.app
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()
        user = database.get_user_with_hash_by_username("admin")
        cls.headers = {"Authorization": "Bearer " + auth_tokens.generate_auth_token(user, config.STORAGE_DIR),
                       "Content-Type": "application/json"}

    def _post(self, path, payload):
        return self.client.post(path, data=json.dumps(payload), headers=self.headers)

    def _project(self, annotation_type, frames=2):
        vu = create_frame_project(unique_desc("p0http"), frames=frames,
                                  annotation_type=annotation_type)
        database.add_class_label("car", video_uuid=vu)
        return vu

    def test_batch_apply_unsupported_rejected(self):
        for ptype in ("polyline", "ellipse", "cuboid"):
            vu = self._project(ptype)
            resp = self._post("/api/apply_class_to_videos", {
                "class_name": "car", "video_uuids": [vu]})
            self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))
            ann = database.get_frame_annotations(vu, 0) or {}
            self.assertFalse(ann.get("objects"))

    def test_preannotation_unsupported_rejected(self):
        vu = self._project("ellipse")
        resp = self._post("/startPreAnnotation", {
            "video_uuid": vu, "model_uuid": "missing-model"})
        self.assertIn(resp.status_code, (400, 404), resp.get_data(as_text=True))

    def test_tracking_save_endpoint(self):
        vu = self._project("segmentation")
        resp = self._post("/api/tracking/saveResults", {
            "video_uuid": vu,
            "results": {"0": [dict(PRED, id="poly1", label="car")]},
            "type_by_id": {"poly1": "polygon"}})
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        self.assertTrue(resp.get_json().get("success"))
        ann = database.get_frame_annotations(vu, 0) or {}
        self.assertEqual(ann["objects"][0]["type"], "polygon")

    def test_interpolate_bboxes_refuses_non_bbox(self):
        vu = self._project("segmentation", frames=3)
        data = AnnotationData(objects=[
            AnnotationObject(id="p1", type="polygon", label="car",
                             points=[[0, 0], [40, 0], [20, 30]])])
        database.save_frame_annotations(vu, 0, data.to_json())
        database.save_frame_annotations(vu, 2, data.to_json())
        resp = self._post("/api/interpolateBboxes", {
            "video_uuid": vu, "object_id": "p1",
            "start_frame": {"frame_number": 0, "bbox": {
                "x1": 0, "y1": 0, "x2": 40, "y2": 30, "label": "car"}},
            "end_frame": {"frame_number": 2, "bbox": {
                "x1": 10, "y1": 0, "x2": 50, "y2": 30, "label": "car"}},
            "expected_version": 1})
        self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))
        self.assertIn("not a bbox", resp.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
