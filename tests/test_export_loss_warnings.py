"""Export degradation warnings: no silent drops, aggregated by
(reason, type) with a count and at most three examples.

One frame carrying every object type is exported through each format;
the warnings must name every whole-object drop and every semantic
degradation (holes, rotation, keypoint name/v, classifications,
attributes, metadata).  100 identical losses are one warning line,
a lossless export is silent, and a reused exporter does not leak
counts into the next export.
"""
import os
import tempfile
import unittest

from PIL import Image

import file_storage
from annotation_model import AnnotationData, AnnotationObject
from formats.cityscapes_io import CityscapesExporter
from formats.community_io import CsvExporter, SuperviselyExporter, ViaExporter
from formats.cvat_io import CvatJsonExporter, CvatXmlExporter
from formats.imagenet_io import ImageNetExporter, ImageNetTxtExporter
from formats.kitti_io import Kitti3DExporter, KittiExporter
from formats.mot_io import MotExporter

CLASSES = ["car", "person", "scene"]


def _objects():
    return [
        AnnotationObject(
            id="b1", type="bbox", label="car", bbox=[5, 5, 30, 30],
            rotation=15,
            attributes={"color": "red", "nested": {"a": 1},
                        "none_attr": None},
            track_id=7, score=0.9, z_order=3, occluded=True, group=2,
            source="ai"),
        AnnotationObject(
            id="p1", type="polygon", label="car",
            points=[[10, 10], [60, 10], [60, 50], [10, 50]],
            holes=[[[20, 20], [40, 20], [40, 40], [20, 40]]]),
        AnnotationObject(id="l1", type="polyline", label="car",
                         points=[[5, 60], [50, 60]]),
        AnnotationObject(id="pt1", type="points", label="car",
                         points=[[10, 70], [20, 70], [30, 70]]),
        AnnotationObject(
            id="e1", type="ellipse", label="car",
            ellipse={"cx": 70, "cy": 30, "rx": 10, "ry": 6,
                     "rotation": 30}),
        AnnotationObject(
            id="c1", type="cuboid", label="car",
            points=[[60, 50], [80, 50], [80, 70], [60, 70],
                    [65, 45], [85, 45], [85, 65], [65, 65]],
            cuboid={"center": [1, 2, 10], "dimensions": [2, 2, 4],
                    "rotation_y": 0.5}),
        AnnotationObject(
            id="k1", type="keypoint", label="person",
            bbox=[10, 10, 40, 60],
            keypoints=[{"x": 15, "y": 15, "v": 2, "name": "nose"},
                       {"x": 25, "y": 25, "v": 1, "name": "eye"}]),
        AnnotationObject(
            id="o1", type="obb", label="car",
            points=[[60, 5], [90, 5], [90, 20], [60, 20]],
            obb={"cx": 75, "cy": 12, "w": 30, "h": 15, "angle_deg": 10},
            rotation=10),
        AnnotationObject(id="m1", type="mask", label="car"),
        AnnotationObject(id="t1", type="tag", label="car"),
        AnnotationObject(id="u1", type="bbox", label="unknown_cls",
                         bbox=[1, 1, 9, 9]),
        AnnotationObject(id="empty1", type="polygon", label="car",
                         points=[]),
    ]


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.img = os.path.join(self.tmp.name, "im.jpg")
        Image.new("RGB", (100, 80), (10, 20, 30)).save(self.img)
        self._orig_ensure = file_storage.ensure_frame_image
        file_storage.ensure_frame_image = lambda vu, fn: self.img
        self.addCleanup(
            setattr, file_storage, "ensure_frame_image",
            self._orig_ensure)
        self._seq = 0

    def out(self, name):
        self._seq += 1
        return os.path.join(self.tmp.name, f"{name}_{self._seq}")

    def frame(self, objects=None, classifications=("scene",),
              frame_attributes=None, frame_number=0):
        return {
            "video_uuid": "v1", "frame_number": frame_number,
            "image_path": self.img, "width": 100, "height": 80,
            "annotations": AnnotationData(
                objects=_objects() if objects is None else objects,
                classifications=list(classifications),
                frame_attributes=(
                    {"weather": "rain"} if frame_attributes is None
                    else frame_attributes)),
        }

    def clean_frame(self, kind="bbox"):
        if kind == "polygon":
            objects = [AnnotationObject(
                id="p", type="polygon", label="car",
                points=[[10, 10], [60, 10], [60, 50], [10, 50]])]
        elif kind == "keypoint":
            objects = [AnnotationObject(
                id="k", type="keypoint", label="person",
                bbox=[10, 10, 40, 60],
                keypoints=[{"x": 15, "y": 15, "v": 2, "name": "nose"}])]
        elif kind == "keypoint_noname":
            objects = [AnnotationObject(
                id="k", type="keypoint", label="person",
                bbox=[10, 10, 40, 60],
                keypoints=[{"x": 15, "y": 15, "v": 2}])]
        elif kind == "obb":
            objects = [AnnotationObject(
                id="o", type="obb", label="car",
                points=[[60, 5], [90, 5], [90, 20], [60, 20]])]
        elif kind == "classification":
            objects = []
        elif kind == "tracked_bbox":
            objects = [AnnotationObject(
                id="b", type="bbox", label="car", bbox=[5, 5, 30, 30],
                track_id=1)]
        else:
            objects = [AnnotationObject(
                id="b", type="bbox", label="car", bbox=[5, 5, 30, 30])]
        classifications = ("scene",) if kind == "classification" else ()
        return self.frame(objects=objects,
                          classifications=classifications,
                          frame_attributes={})

    def assertWarningsContain(self, warnings, *substrings):
        joined = "\n".join(warnings)
        for text in substrings:
            self.assertIn(text, joined, warnings)


class TestNativeFormats(_Base):
    def test_via(self):
        exp = ViaExporter()
        exp.export(self.out("via"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped unsupported object type (obb)",
            "dropped unsupported object type (cuboid)",
            "dropped unsupported object type (keypoint)",
            "dropped unsupported object type (mask)",
            "dropped unsupported object type (tag)",
            "exported only the first point",
            "dropped polygon holes",
            "dropped rotation (bbox)",
            "dropped frame classifications",
            "dropped metadata",
            "empty or invalid geometry (polygon)")

    def test_supervisely(self):
        exp = SuperviselyExporter()
        exp.export(self.out("sly"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped unsupported object type (obb)",
            "dropped unsupported object type (cuboid)",
            "dropped unsupported object type (keypoint)",
            "dropped unsupported object type (mask)",
            "dropped polygon holes",
            "dropped rotation (ellipse)",
            "dropped nested (dict/list) object attributes",
            "not declared in meta.json",
            "dropped frame classifications",
            "empty or invalid geometry (polygon)")

    def test_csv(self):
        exp = CsvExporter()
        exp.export(self.out("csv"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "reduced object geometry to its bounding box (polygon)",
            "reduced object geometry to its bounding box (keypoint)",
            "dropped keypoint names and visibility (v)",
            "dropped polygon holes",
            "dropped rotation (obb)",
            "dropped object attributes",
            "dropped unsupported object type (mask)",
            "dropped frame classifications",
            "empty or invalid geometry (polygon)")

    def test_cvat_xml_image_and_video(self):
        exp = CvatXmlExporter()
        exp.export(self.out("cvatxml"), [self.frame()], CLASSES,
                   save_media=False, cvat_mode="image")
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped unsupported object type (obb)",
            "dropped unsupported object type (mask)",
            "degraded keypoint object to points",
            "keypoint names and visibility (v) dropped",
            "dropped polygon holes",
            "dropped rotation (bbox)",
            "dropped 3D cuboid data",
            "dropped null (None) object attributes",
            "stringified nested object attributes",
            "dropped track_id (image mode has no tracks)",
            "not declared in format metadata",
            "empty or invalid geometry (polygon)")
        # Classifications survive as image tags: not reported dropped.
        self.assertNotIn("dropped frame classifications",
                         "\n".join(exp.last_warnings))

        exp = CvatXmlExporter()
        exp.export(self.out("cvatxmlv"), [self.frame()], CLASSES,
                   save_media=False, cvat_mode="video")
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped frame classifications (video mode has no tags)")

    def test_cvat_json_and_obb_dict_only(self):
        exp = CvatJsonExporter()
        exp.export(self.out("cvatjson"), [self.frame()], CLASSES,
                   save_media=False, cvat_mode="image")
        self.assertWarningsContain(
            exp.last_warnings,
            "degraded keypoint object to points",
            "dropped obb parameter dict",
            "dropped unsupported object type (mask)",
            "empty or invalid geometry (polygon)")
        # Holes/rotation/attributes/track_id survive in JSON.
        joined = "\n".join(exp.last_warnings)
        self.assertNotIn("dropped polygon holes", joined)
        self.assertNotIn("dropped rotation", joined)

        # Dict-only obb is supported-but-unrepresentable, not
        # "unsupported type".
        exp = CvatJsonExporter()
        frame = self.frame(objects=[AnnotationObject(
            id="od", type="obb", label="car",
            obb={"cx": 50, "cy": 40, "w": 30, "h": 15,
                 "angle_deg": 10})], classifications=(),
            frame_attributes={})
        exp.export(self.out("cvatjson2"), [frame], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped obb without corner points")
        self.assertNotIn("unsupported",
                         "\n".join(exp.last_warnings))

    def test_cvat_track_attributes_first_frame(self):
        frames = []
        for number, color in ((0, "red"), (1, "blue")):
            frames.append(self.frame(
                objects=[AnnotationObject(
                    id="b", type="bbox", label="car",
                    bbox=[5, 5, 30, 30], track_id=3,
                    attributes={"color": color})],
                classifications=(), frame_attributes={},
                frame_number=number))
        for exporter in (CvatXmlExporter(), CvatJsonExporter()):
            exporter.export(self.out("cvattrack"), frames, CLASSES,
                            save_media=False, cvat_mode="video")
            self.assertWarningsContain(
                exporter.last_warnings,
                "track attributes differ across frames")

    def test_mot_cityscapes_kitti(self):
        exp = MotExporter()
        exp.export(self.out("mot"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped unsupported object type (keypoint)",
            "dropped unsupported object type (polyline)",
            "reduced object geometry to its bounding box (polygon)",
            "dropped polygon holes",
            "dropped rotation (obb)",
            "as class_id 0",
            "dropped object attributes",
            "dropped frame classifications",
            "empty or invalid geometry (polygon)")

        exp = CityscapesExporter()
        exp.export(self.out("city"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped object whose label is not in the class list",
            "reduced object geometry to its bounding-box polygon",
            "dropped polygon holes",
            "dropped keypoint names and visibility (v)",
            "dropped unsupported object type (mask)",
            "dropped frame classifications")

        for exporter, extra in (
                (KittiExporter(),
                 "reduced object geometry to its bounding box"),
                (Kitti3DExporter(), "exported zero 3D dimensions")):
            exporter.export(self.out("kitti"), [self.frame()], CLASSES,
                            save_media=False)
            self.assertWarningsContain(
                exporter.last_warnings,
                "dropped polygon holes",
                "dropped keypoint names and visibility (v)",
                "dropped unsupported object type (tag)",
                "not declared in classes.txt",
                "dropped frame classifications",
                extra)
        exp = KittiExporter()
        exp.export(self.out("kitti2d"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings, "dropped 3D cuboid data in 2D mode")

    def test_imagenet(self):
        # Folder ImageNet is media-is-label: save_media=False is
        # rejected (see test_export_review_round); export with media.
        for exporter in (ImageNetExporter(), ImageNetTxtExporter()):
            exporter.export(self.out("imagenet"), [self.frame()],
                            CLASSES, save_media=True)
            self.assertWarningsContain(
                exporter.last_warnings,
                "dropped object geometry in classification mode",
                "dropped metadata")


class TestTaskFormats(_Base):
    def _export(self, exporter, frame=None, classes=CLASSES):
        exporter.export(self.out("task"), [frame or self.frame()],
                        classes, eval_percent=0, test_percent=0)
        return exporter.last_warnings

    def test_detection_formats(self):
        from exporters.detection.coco_detect import COCODetectionExporter
        from exporters.detection.pascal_voc import PascalVOCExporter
        from exporters.detection.yolo_detect import YoloDetectionExporter
        for exporter in (COCODetectionExporter(), PascalVOCExporter(),
                         YoloDetectionExporter()):
            warnings = self._export(exporter)
            self.assertWarningsContain(
                warnings,
                "dropped unsupported object type (mask)",
                "dropped object whose label is not in the class list",
                "reduced object geometry to its bounding box",
                "dropped polygon holes",
                "dropped rotation",
                "dropped object attributes",
                "dropped frame classifications",
                "empty or invalid geometry")

    def test_segmentation_and_semantic(self):
        from exporters.segmentation.semantic_mask import (
            SemanticMaskExporter)
        from exporters.segmentation.yolo_seg import (
            YoloSegmentationExporter)
        warnings = self._export(YoloSegmentationExporter())
        self.assertWarningsContain(
            warnings,
            "converted bbox to a rectangle polygon",
            "joined polygon holes",
            "dropped unsupported object type (ellipse)",
            "dropped unsupported object type (keypoint)",
            "dropped object whose label is not in the class list",
            "dropped frame classifications",
            "empty or invalid geometry (polygon)")

        warnings = self._export(SemanticMaskExporter())
        self.assertWarningsContain(
            warnings,
            "rendered bbox as a filled rectangle mask",
            "joined polygon holes",
            "dropped unsupported object type (obb)",
            "dropped unsupported object type (keypoint)",
            "dropped object whose label is not in the class list",
            "dropped frame classifications",
            "empty or invalid geometry (polygon)")

    def test_obb_pose_classification(self):
        from exporters.classification.folder_class import (
            FolderClassificationExporter)
        from exporters.classification.yolo_cls import (
            YoloClassificationExporter)
        from exporters.obb.yolo_obb import YoloObbExporter
        from exporters.pose.coco_pose import COCOPoseExporter
        from exporters.pose.yolo_pose import YOLOPoseExporter

        warnings = self._export(YoloObbExporter())
        self.assertWarningsContain(
            warnings,
            "converted bbox to an axis-aligned obb",
            "fitted a minimum-area rotated rectangle",
            "dropped polygon holes",
            "dropped unsupported object type (keypoint)",
            "dropped object whose label is not in the class list")

        for exporter in (COCOPoseExporter(), YOLOPoseExporter()):
            warnings = self._export(exporter)
            self.assertWarningsContain(
                warnings,
                "dropped unsupported object type (bbox)",
                "dropped unsupported object type (polygon)",
                "dropped frame classifications")

        for exporter in (YoloClassificationExporter(),
                         FolderClassificationExporter()):
            warnings = self._export(exporter)
            self.assertWarningsContain(
                warnings,
                "dropped object geometry in classification mode",
                "dropped metadata")


class TestAggregation(_Base):
    def test_100_identical_losses_one_warning(self):
        objects = [AnnotationObject(id=f"m{i}", type="mask",
                                    label="car") for i in range(100)]
        frame = self.frame(objects=objects, classifications=(),
                           frame_attributes={})
        for exporter in (ViaExporter(), KittiExporter()):
            exporter.export(self.out("agg"), [frame], CLASSES,
                            save_media=False)
            matching = [w for w in exporter.last_warnings
                        if "unsupported object type (mask)" in w]
            self.assertEqual(len(matching), 1, exporter.last_warnings)
            self.assertIn("for 100 item(s)", matching[0])
            # At most three examples.
            self.assertLessEqual(matching[0].count("id="), 3)

    def test_100_worker_losses_one_warning(self):
        from exporters.segmentation.yolo_seg import (
            YoloSegmentationExporter)
        objects = [AnnotationObject(
            id=f"l{i}", type="polyline", label="car",
            points=[[5, 60], [50, 60]]) for i in range(100)]
        objects.append(AnnotationObject(
            id="p", type="polygon", label="car",
            points=[[10, 10], [60, 10], [60, 50], [10, 50]]))
        frame = self.frame(objects=objects, classifications=(),
                           frame_attributes={})
        exp = YoloSegmentationExporter()
        exp.export(self.out("aggseg"), [frame], CLASSES,
                   eval_percent=0, test_percent=0)
        matching = [w for w in exp.last_warnings
                    if "unsupported object type (polyline)" in w]
        self.assertEqual(len(matching), 1, exp.last_warnings)
        self.assertIn("for 100 item(s)", matching[0])
        self.assertLessEqual(matching[0].count("id="), 3)

    def test_no_loss_no_warnings(self):
        from exporters.classification.folder_class import (
            FolderClassificationExporter)
        from exporters.detection.coco_detect import COCODetectionExporter
        from exporters.detection.yolo_detect import YoloDetectionExporter
        from exporters.obb.yolo_obb import YoloObbExporter
        from exporters.pose.coco_pose import COCOPoseExporter
        from exporters.pose.yolo_pose import YOLOPoseExporter
        from exporters.segmentation.semantic_mask import (
            SemanticMaskExporter)
        from exporters.segmentation.yolo_seg import (
            YoloSegmentationExporter)
        cases = [
            (ViaExporter(), "bbox", {"save_media": False}),
            (SuperviselyExporter(), "bbox", {"save_media": False}),
            (CsvExporter(), "bbox", {"save_media": False}),
            (CvatXmlExporter(), "bbox", {"save_media": False}),
            (CvatJsonExporter(), "bbox", {"save_media": False}),
            (MotExporter(), "tracked_bbox", {"save_media": False}),
            (CityscapesExporter(), "polygon", {"save_media": False}),
            (KittiExporter(), "bbox", {"save_media": False}),
            (ImageNetExporter(), "classification",
             {"save_media": True}),
            (COCODetectionExporter(), "bbox", {}),
            (YoloDetectionExporter(), "bbox",
             {"eval_percent": 0, "test_percent": 0}),
            (YoloSegmentationExporter(), "polygon",
             {"eval_percent": 0, "test_percent": 0}),
            (SemanticMaskExporter(), "polygon",
             {"eval_percent": 0, "test_percent": 0}),
            (YoloObbExporter(), "obb",
             {"eval_percent": 0, "test_percent": 0}),
            (COCOPoseExporter(), "keypoint", {}),
            (YOLOPoseExporter(), "keypoint_noname",
             {"eval_percent": 0, "test_percent": 0}),
            (FolderClassificationExporter(), "classification",
             {"eval_percent": 0, "test_percent": 0}),
        ]
        for exporter, kind, kwargs in cases:
            with self.subTest(exporter=type(exporter).__name__):
                exporter.export(self.out("clean"),
                                [self.clean_frame(kind)], CLASSES,
                                **kwargs)
                self.assertEqual(exporter.last_warnings, [])

    def test_second_export_does_not_leak(self):
        from exporters.segmentation.yolo_seg import (
            YoloSegmentationExporter)
        exp = ViaExporter()
        exp.export(self.out("leak1"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertTrue(exp.last_warnings)
        exp.export(self.out("leak2"), [self.clean_frame()], CLASSES,
                   save_media=False)
        self.assertEqual(exp.last_warnings, [])

        exp = YoloSegmentationExporter()
        exp.export(self.out("leak3"), [self.frame()], CLASSES,
                   eval_percent=0, test_percent=0)
        self.assertTrue(exp.last_warnings)
        exp.export(self.out("leak4"), [self.clean_frame("polygon")],
                   CLASSES, eval_percent=0, test_percent=0)
        self.assertEqual(exp.last_warnings, [])


class TestDatumaro(_Base):
    def setUp(self):
        super().setUp()
        from formats import datumaro_bridge
        if not datumaro_bridge.DATUMARO_AVAILABLE:
            self.skipTest("datumaro not available")
        self.DatumaroExporter = datumaro_bridge.DatumaroExporter

    def test_general_mask_classification_caption(self):
        exp = self.DatumaroExporter("datumaro", "Datumaro", "datumaro")
        exp.export(self.out("dm"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped object whose label is not in the class list",
            "degraded keypoint object to points",
            "joined polygon holes",
            "converted obb to a polygon",
            "dropped unsupported object type (mask)",
            "dropped frame classifications",
            "empty or invalid geometry (polygon)")

        exp = self.DatumaroExporter(
            "voc_segmentation", "VOC seg", "voc_segmentation",
            mask_mode=True)
        exp.export(self.out("dmmask"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped unsupported object type in mask mode (keypoint)",
            "dropped unsupported object type in mask mode (obb)",
            "rasterized object geometry to a mask",
            "dropped object whose label is not in the class list")

        exp = self.DatumaroExporter(
            "coco_labels", "COCO labels", "coco_labels",
            classification_mode=True)
        exp.export(self.out("dmcls"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "dropped object geometry in classification mode")

        # Multi-label truncation in classification fallback.
        frame = self.frame(objects=[
            AnnotationObject(id="a", type="bbox", label="car",
                             bbox=[1, 1, 9, 9]),
            AnnotationObject(id="b", type="bbox", label="person",
                             bbox=[2, 2, 8, 8]),
        ], classifications=(), frame_attributes={})
        exp = self.DatumaroExporter(
            "coco_labels", "COCO labels", "coco_labels",
            classification_mode=True)
        exp.export(self.out("dmcls2"), [frame], CLASSES,
                   save_media=False)
        self.assertWarningsContain(
            exp.last_warnings,
            "truncated multiple object labels to the first label")

        # Caption mode keeps classifications as captions.
        exp = self.DatumaroExporter(
            "coco_captions", "COCO captions", "coco_captions",
            caption_mode=True)
        exp.export(self.out("dmcap"), [self.frame()], CLASSES,
                   save_media=False)
        self.assertNotIn("dropped frame classifications",
                         "\n".join(exp.last_warnings))


if __name__ == "__main__":
    unittest.main()
