"""Export review-round regressions.

Covers: media-is-label rejection (ImageNet folders, Datumaro
media-only), OBB/semantic peek display size, Datumaro labels-only
sizes (no fabricated 640x480), singleton warning isolation,
augmentation warnings (unsupported / albumentations missing /
empty pipeline), string booleans, native labels-only reference
extensions, image_path precedence, malformed worker results,
exception-path warning flushing, warning aggregation, double
counting, and labels-only empty media directories.
"""
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

# settings_manager imports torch; stub it when absent so the real
# exporter code still executes in a light environment.
try:
    _HAS_TORCH = importlib.util.find_spec("torch") is not None
except (ImportError, ValueError):
    _HAS_TORCH = "torch" in sys.modules
if not _HAS_TORCH and "torch" not in sys.modules:
    _torch = types.ModuleType("torch")
    _torch.cuda = types.SimpleNamespace(
        is_available=lambda: False, device_count=lambda: 0)
    _torch.__version__ = "0.0-stub"
    sys.modules["torch"] = _torch

from PIL import Image

import formats
from annotation_model import AnnotationData, AnnotationObject
from formats import datumaro_bridge
from formats.imagenet_io import ImageNetExporter, ImageNetTxtExporter
from formats.kitti_io import KittiExporter
from formats.community_io import SuperviselyExporter
from formats.mot_io import MotExporter

HAS_CV2 = importlib.util.find_spec("cv2") is not None


def _bbox_frame(number=0, image_path=None, label="car", width=40, height=30,
                **extra):
    frame = {
        "frame_number": number,
        "width": width,
        "height": height,
        "annotations": AnnotationData(objects=[
            AnnotationObject(id=f"o{number}", type="bbox", label=label,
                             bbox=[1, 1, 20, 20]),
        ]),
    }
    if image_path:
        frame["image_path"] = image_path
    frame.update(extra)
    return frame


def _cls_frame(number=0, image_path=None, label="cat", **extra):
    frame = {
        "frame_number": number,
        "width": 40,
        "height": 30,
        "annotations": AnnotationData(classifications=[label]),
    }
    if image_path:
        frame["image_path"] = image_path
    frame.update(extra)
    return frame


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        self.src = os.path.join(self.root, "src")
        os.makedirs(self.src)
        self.a_png = os.path.join(self.src, "a.png")
        Image.new("RGB", (40, 30), (255, 0, 0)).save(self.a_png)
        self.a_jpg = os.path.join(self.src, "a.jpg")
        Image.new("RGB", (40, 30), (0, 255, 0)).save(self.a_jpg)
        # Stored 40x30, EXIF orientation 6 -> display 30x40.
        self.exif_jpg = os.path.join(self.src, "exif.jpg")
        img = Image.new("RGB", (40, 30), (0, 0, 255))
        exif = Image.Exif()
        exif[274] = 6
        img.save(self.exif_jpg, exif=exif)
        self._seq = 0

    def out(self, name):
        self._seq += 1
        return os.path.join(self.root, f"{name}_{self._seq}")


class TestMediaIsLabel(_Tmp):
    def test_imagenet_folder_rejects_labels_only(self):
        out = self.out("imagenet")
        exporter = ImageNetExporter()
        exporter.last_warnings = ["stale"]
        with self.assertRaises(ValueError) as ctx:
            exporter.export(out, [_cls_frame(image_path=self.a_png)],
                            ["cat"], save_media=False)
        self.assertIn("does not support save_media=False", str(ctx.exception))
        self.assertFalse(os.path.exists(out))
        self.assertEqual(exporter.last_warnings, [])

    def test_imagenet_folder_rejects_string_false(self):
        with self.assertRaises(ValueError):
            ImageNetExporter().export(
                self.out("imagenet"), [_cls_frame(image_path=self.a_png)],
                ["cat"], save_media="false")

    def test_datumaro_media_only_rejects_labels_only(self):
        exporter = datumaro_bridge.DatumaroExporter(
            "image_dir", "Plain image directory", "image_dir",
            media_is_label=True)
        exporter.last_warnings = ["stale"]
        with self.assertRaises(ValueError):
            exporter.export(self.out("dm"), [_bbox_frame()], ["car"],
                            save_media=False)
        self.assertEqual(exporter.last_warnings, [])

    def test_labels_only_no_empty_media_dirs(self):
        out = self.out("sly")
        SuperviselyExporter().export(
            out, [_bbox_frame(image_path=self.a_png)], ["car"],
            save_media=False)
        self.assertFalse(os.path.exists(os.path.join(out, "img")))
        self.assertTrue(os.path.exists(os.path.join(out, "ann")))

        out = self.out("imtxt")
        ImageNetTxtExporter().export(
            out, [_cls_frame(image_path=self.a_png)], ["cat"],
            save_media=False)
        self.assertFalse(os.path.exists(os.path.join(out, "images")))
        self.assertIn("images/a.png",
                      Path(os.path.join(out, "labels.txt")).read_text())

        out = self.out("mot")
        frame = _bbox_frame(image_path=self.a_png)
        frame["annotations"].objects[0].track_id = 1
        MotExporter().export(out, [frame], ["car"], save_media=False)
        self.assertFalse(os.path.exists(os.path.join(out, "img1")))
        seqinfo = Path(os.path.join(out, "seqinfo.ini")).read_text()
        self.assertIn("imWidth=40", seqinfo)
        self.assertNotIn("1920", seqinfo)


class _FakeImage:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    @classmethod
    def from_file(cls, path):
        with Image.open(path) as img:
            return cls(img.width, img.height)

    @classmethod
    def from_numpy(cls, array):
        return cls(array.shape[1], array.shape[0])


class _FakeLabelCategories:
    def __init__(self):
        self.names = []

    def add(self, name, attributes=None):
        self.names.append(name)


class _FakeDataset:
    items = None
    export_error = None

    @classmethod
    def from_iterable(cls, items, categories=None):
        cls.items = list(items)
        return cls()

    def export(self, export_dir, format_key, save_media=True, **opts):
        if _FakeDataset.export_error is not None:
            raise _FakeDataset.export_error
        _FakeDataset.exported = (export_dir, format_key, save_media)


class _FakeItem:
    def __init__(self, id, subset, media, annotations):
        self.id = id
        self.subset = subset
        self.media = media
        self.annotations = annotations


class _FakeLabel:
    def __init__(self, label):
        self.label = label


def _patch_datumaro(test):
    _FakeDataset.items = None
    _FakeDataset.export_error = None
    patches = [
        mock.patch.object(datumaro_bridge, "_require_datumaro",
                          lambda: None),
        mock.patch.object(datumaro_bridge, "Image", _FakeImage,
                          create=True),
        mock.patch.object(datumaro_bridge, "LabelCategories",
                          _FakeLabelCategories, create=True),
        mock.patch.object(datumaro_bridge, "Dataset", _FakeDataset,
                          create=True),
        mock.patch.object(datumaro_bridge, "Label", _FakeLabel,
                          create=True),
        mock.patch.object(
            datumaro_bridge, "dm",
            types.SimpleNamespace(DatasetItem=_FakeItem), create=True),
        mock.patch.object(
            datumaro_bridge, "AnnotationType",
            types.SimpleNamespace(label="label"), create=True),
    ]
    for patch in patches:
        patch.start()
        test.addCleanup(patch.stop)


class TestDatumaroLabelsOnly(_Tmp):
    def setUp(self):
        super().setUp()
        _patch_datumaro(self)
        self.exporter = datumaro_bridge.DatumaroExporter(
            "coco_labels", "COCO Image Labels", "coco_labels",
            classification_mode=True)

    def test_known_size_synthetic_media(self):
        self.exporter.export(
            self.out("dm"), [_cls_frame(width=40, height=30)], ["cat"],
            save_media=False)
        media = _FakeDataset.items[0].media
        self.assertEqual((media.width, media.height), (40, 30))

    def test_unknown_size_skipped_not_fabricated(self):
        frame = _cls_frame()
        frame["width"] = 0
        frame["height"] = 0
        frame["image_path"] = os.path.join(self.src, "missing.png")
        with self.assertRaises(ValueError) as ctx:
            self.exporter.export(self.out("dm"), [frame], ["cat"],
                                 save_media=False)
        self.assertIn("no items", str(ctx.exception))
        self.assertTrue(any("unknown image size" in w
                            for w in self.exporter.last_warnings),
                        self.exporter.last_warnings)
        self.assertFalse(any("640" in w
                             for w in self.exporter.last_warnings))

    def test_peek_display_size_fallback(self):
        frame = _cls_frame(image_path=self.exif_jpg)
        frame["width"] = 0
        frame["height"] = 0
        self.exporter.export(self.out("dm"), [frame], ["cat"],
                             save_media=False)
        media = _FakeDataset.items[0].media
        self.assertEqual((media.width, media.height), (30, 40))

    def test_error_does_not_pollute_stale_warnings(self):
        self.exporter.last_warnings = ["stale warning"]
        _FakeDataset.export_error = RuntimeError("boom")
        frame = _cls_frame()
        frame["annotations"].objects.append(AnnotationObject(
            id="b1", type="bbox", label="cat", bbox=[1, 1, 5, 5]))
        with self.assertRaises(RuntimeError):
            self.exporter.export(self.out("dm"), [frame], ["cat"],
                                 save_media=False)
        self.assertNotIn("stale warning", self.exporter.last_warnings)
        self.assertTrue(any("dropped object geometry" in w
                            for w in self.exporter.last_warnings),
                        self.exporter.last_warnings)

    def test_same_label_objects_not_truncation(self):
        frame = _cls_frame(label="")
        frame["annotations"] = AnnotationData(objects=[
            AnnotationObject(id="a", type="bbox", label="cat",
                             bbox=[1, 1, 5, 5]),
            AnnotationObject(id="b", type="bbox", label="cat",
                             bbox=[6, 6, 9, 9]),
        ])
        self.exporter.export(self.out("dm"), [frame], ["cat"],
                             save_media=False)
        self.assertFalse(any("truncated" in w
                             for w in self.exporter.last_warnings),
                         self.exporter.last_warnings)

    def test_split_string_false(self):
        frames = [_cls_frame(i) for i in range(4)]
        self.exporter.export(self.out("dm"), frames, ["cat"],
                             save_media=False, split="false",
                             eval_percent=50)
        self.assertEqual({item.subset for item in _FakeDataset.items},
                         {"train"})


class TestSingletonIsolation(_Tmp):
    def test_fresh_instances(self):
        first = formats.get_exporter("imagenet_txt")
        second = formats.get_exporter("imagenet_txt")
        self.assertIsNot(first, second)
        first.last_warnings.append("only first")
        self.assertEqual(second.last_warnings, [])
        self.assertIsNot(formats.get_importer("imagenet"),
                         formats.get_importer("imagenet"))

    def test_concurrent_exports_do_not_crosstalk(self):
        def run(i):
            exporter = formats.get_exporter("imagenet_txt")
            frame = _cls_frame(image_path=self.a_png,
                               label=f"big cat {i}")
            exporter.export(self.out(f"conc{i}"), [frame],
                            [f"big cat {i}"], save_media=False)
            return exporter.last_warnings

        with ThreadPoolExecutor(max_workers=4) as pool:
            all_warnings = list(pool.map(run, range(8)))
        for i, warnings in enumerate(all_warnings):
            joined = " ".join(warnings)
            self.assertIn(f"big cat {i}", joined)
            for j in range(8):
                if j != i:
                    self.assertNotIn(f"big cat {j}'", joined)

    def test_export_dataset_returns_running_exporter(self):
        supplied = formats.get_exporter("imagenet_txt")
        result = formats.export_dataset(
            "imagenet_txt", self.out("ds"),
            [_cls_frame(image_path=self.a_png)], ["cat"],
            _exporter=supplied, save_media=True,
            augmentation_options={"enabled": True})
        self.assertIs(result, supplied)
        self.assertTrue(any("does not support augmentation" in w
                            for w in supplied.last_warnings),
                        supplied.last_warnings)


@unittest.skipUnless(HAS_CV2, "cv2 required for native exporters")
class TestNativeLabelsOnly(_Tmp):
    def test_reference_extension_and_empty_dirs(self):
        from exporters.detection.coco_detect import COCODetectionExporter
        from exporters.detection.pascal_voc import PascalVOCExporter

        out = self.out("coco")
        COCODetectionExporter().export(
            out, [_bbox_frame(image_path=self.a_png)], ["car"],
            save_media=False)
        payload = json.loads(
            Path(os.path.join(out, "annotations.json")).read_text())
        self.assertTrue(payload["images"][0]["file_name"].endswith(".png"),
                        payload["images"])
        self.assertFalse(os.path.exists(os.path.join(out, "images")))

        out = self.out("voc")
        PascalVOCExporter().export(
            out, [_bbox_frame(image_path=self.a_png)], ["car"],
            save_media=False)
        xml_files = list(Path(os.path.join(out, "Annotations")).glob("*.xml"))
        self.assertIn(".png</filename>", xml_files[0].read_text())
        self.assertFalse(os.path.exists(os.path.join(out, "JPEGImages")))

    def test_resolve_frame_image_path_respects_image_path(self):
        from exporters.base import resolve_frame_image_path
        missing = os.path.join(self.src, "nope.png")
        self.assertEqual(
            resolve_frame_image_path({"image_path": missing}, False),
            missing)
        self.assertEqual(
            resolve_frame_image_path(
                {"image_path": self.a_png, "video_uuid": "v",
                 "frame_number": 3}, True),
            self.a_png)
        self.assertIsNone(resolve_frame_image_path({}, False))

    def test_augmentation_unsupported_warns(self):
        from exporters.detection.coco_detect import COCODetectionExporter
        exporter = COCODetectionExporter()
        exporter.export(
            self.out("coco"), [_bbox_frame(image_path=self.a_png)],
            ["car"], save_media=True,
            augmentation_options={"enabled": True, "multiply_factor": 3})
        self.assertTrue(any("does not support augmentation" in w
                            for w in exporter.last_warnings),
                        exporter.last_warnings)

    def test_include_unlabeled_string_false(self):
        from exporters.classification.folder_class import (
            FolderClassificationExporter)
        frame = _cls_frame(image_path=self.a_png, label="")
        frame["annotations"] = AnnotationData()
        frame["video_uuid"] = "vid1"
        exporter = FolderClassificationExporter()
        exporter.export(self.out("folder"), [frame], ["cat"],
                        eval_percent=0, test_percent=0,
                        include_unlabeled="false")
        self.assertTrue(any("unlabeled" in w
                            for w in exporter.last_warnings),
                        exporter.last_warnings)
        self.assertFalse(any(
            "_unlabeled" in str(p)
            for p in Path(self.root).rglob("*")))

    def test_string_bool_helpers(self):
        from exporters.base import aug_transform_enabled
        self.assertFalse(aug_transform_enabled(
            {"hflip": {"enabled": "false"}}, "hflip"))
        self.assertTrue(aug_transform_enabled(
            {"hflip": {"enabled": "true"}}, "hflip"))
        self.assertFalse(aug_transform_enabled(
            {"hflip": "false"}, "hflip"))


@unittest.skipUnless(HAS_CV2, "cv2 required for native exporters")
class TestNativeLabelsOnlyDirs(_Tmp):
    def test_yolo_family_no_empty_image_dirs(self):
        from exporters.detection.yolo_detect import YoloDetectionExporter
        from exporters.obb.yolo_obb import YoloObbExporter
        from exporters.pose.yolo_pose import YOLOPoseExporter
        from exporters.segmentation.semantic_mask import (
            SemanticMaskExporter)
        from exporters.segmentation.yolo_seg import (
            YoloSegmentationExporter)

        def frame(kind):
            base = _bbox_frame(image_path=self.a_png, video_uuid="vid1")
            if kind == "polygon":
                base["annotations"] = AnnotationData(objects=[
                    AnnotationObject(
                        id="p1", type="polygon", label="car",
                        points=[[1, 1], [20, 1], [20, 20], [1, 20]])])
            elif kind == "obb":
                base["annotations"] = AnnotationData(objects=[
                    AnnotationObject(
                        id="o1", type="obb", label="car",
                        points=[[1, 1], [20, 1], [20, 20], [1, 20]])])
            elif kind == "keypoint":
                base["annotations"] = AnnotationData(objects=[
                    AnnotationObject(
                        id="k1", type="keypoint", label="car",
                        bbox=[1, 1, 20, 20],
                        keypoints=[{"x": 5, "y": 5, "v": 2}])])
            return base

        cases = [
            (YoloDetectionExporter(), "bbox"),
            (YoloSegmentationExporter(), "polygon"),
            (SemanticMaskExporter(), "polygon"),
            (YoloObbExporter(), "obb"),
            (YOLOPoseExporter(), "keypoint"),
        ]
        for exporter, kind in cases:
            with self.subTest(exporter=type(exporter).__name__):
                out = self.out("labels_only")
                exporter.export(out, [frame(kind)], ["car"],
                                eval_percent=0, test_percent=0,
                                save_media=False)
                self.assertFalse(
                    os.path.exists(os.path.join(out, "images")),
                    list(Path(out).rglob("*")))


@unittest.skipUnless(HAS_CV2, "cv2 required for native exporters")
class TestAugmentationWarnings(_Tmp):
    def _frame(self):
        return _bbox_frame(image_path=self.a_jpg, video_uuid="vid1")

    def test_detect_augmentation_impossible_warns_no_duplicates(self):
        from exporters.detection import yolo_detect
        exporter = yolo_detect.YoloDetectionExporter()
        out = self.out("detect")
        exporter.export(
            out, [self._frame()], ["car"], eval_percent=0,
            test_percent=0,
            augmentation_options={"enabled": True, "multiply_factor": 3})
        joined = " ".join(exporter.last_warnings)
        if yolo_detect.A is None:
            self.assertIn("albumentations", joined)
        else:
            self.assertIn("no augmentation transforms", joined)
        images = list(Path(out).rglob("*.jpg"))
        self.assertEqual(len(images), 1, images)

    def test_detect_enabled_string_false_is_silent(self):
        from exporters.detection.yolo_detect import YoloDetectionExporter
        exporter = YoloDetectionExporter()
        exporter.export(
            self.out("detect"), [self._frame()], ["car"],
            eval_percent=0, test_percent=0,
            augmentation_options={"enabled": "false",
                                  "multiply_factor": 3})
        self.assertFalse(any("ugmentation" in w
                             for w in exporter.last_warnings),
                         exporter.last_warnings)

    def test_multiply_factor_one_warns_when_pipeline_exists(self):
        from exporters.base import augmentation_multiply_factor
        exporter = types.SimpleNamespace(last_warnings=[])
        factor = augmentation_multiply_factor(
            exporter, {"multiply_factor": 1}, "YOLO detection")
        self.assertEqual(factor, 1)
        self.assertTrue(any("multiply_factor=1" in w
                            for w in exporter.last_warnings))

    def test_obb_worker_pipeline_none_writes_no_duplicate(self):
        from exporters.obb.yolo_obb import process_obb_frame_worker
        from exporters.base import WORKER_ERROR_RESULT
        img_dir = os.path.join(self.root, "obb_img")
        lbl_dir = os.path.join(self.root, "obb_lbl")
        os.makedirs(img_dir)
        os.makedirs(lbl_dir)
        frame = self._frame()
        frame["type"] = "augmented"
        frame["augmented_id"] = "vid1_00000_aug_1"
        frame["annotations"] = AnnotationData(objects=[
            AnnotationObject(
                id="o1", type="obb", label="car",
                points=[[1, 1], [20, 1], [20, 20], [1, 20]])])
        result = process_obb_frame_worker(
            (frame, img_dir, lbl_dir, {"car": 0},
             {"enabled": True}, "jpg", True))
        self.assertEqual(result[0], WORKER_ERROR_RESULT)
        self.assertEqual(os.listdir(img_dir), [])
        self.assertEqual(os.listdir(lbl_dir), [])


@unittest.skipUnless(HAS_CV2, "cv2 required for native exporters")
class TestPeekDisplaySize(_Tmp):
    def test_obb_labels_only_exif_display_size(self):
        from exporters.obb.yolo_obb import process_obb_frame_worker
        img_dir = os.path.join(self.root, "obb_img")
        lbl_dir = os.path.join(self.root, "obb_lbl")
        os.makedirs(img_dir)
        os.makedirs(lbl_dir)
        frame = {
            "frame_number": 0, "image_path": self.exif_jpg,
            # Stored-orientation recorded size; display is 30x40.
            "width": 40, "height": 30,
            "annotations": AnnotationData(objects=[
                AnnotationObject(
                    id="o1", type="obb", label="car",
                    points=[[0, 0], [30, 0], [30, 40], [0, 40]])]),
        }
        result = process_obb_frame_worker(
            (frame, img_dir, lbl_dir, {"car": 0}, None, "jpg", False))
        self.assertEqual(result[0], 1, result)
        line = Path(os.path.join(
            lbl_dir, os.listdir(lbl_dir)[0])).read_text()
        self.assertIn("0.000000 0.000000 1.000000 0.000000 "
                      "1.000000 1.000000 0.000000 1.000000", line)
        self.assertEqual(os.listdir(img_dir), [])

    def test_obb_labels_only_missing_size_falls_back_to_peek(self):
        from exporters.obb.yolo_obb import process_obb_frame_worker
        img_dir = os.path.join(self.root, "obb_img2")
        lbl_dir = os.path.join(self.root, "obb_lbl2")
        os.makedirs(img_dir)
        os.makedirs(lbl_dir)
        frame = {
            "frame_number": 0, "image_path": self.a_png,
            "width": 0, "height": 0,
            "annotations": AnnotationData(objects=[
                AnnotationObject(
                    id="o1", type="obb", label="car",
                    points=[[0, 0], [40, 0], [40, 30], [0, 30]])]),
        }
        result = process_obb_frame_worker(
            (frame, img_dir, lbl_dir, {"car": 0}, None, "jpg", False))
        self.assertEqual(result[0], 1, result)

    def test_semantic_labels_only_exif_mask_size(self):
        import cv2
        from exporters.segmentation.semantic_mask import (
            process_semantic_frame_worker)
        img_dir = os.path.join(self.root, "sem_img")
        mask_dir = os.path.join(self.root, "sem_mask")
        os.makedirs(img_dir)
        os.makedirs(mask_dir)
        frame = {
            "frame_number": 0, "image_path": self.exif_jpg,
            "width": 0, "height": 0,
            "annotations": AnnotationData(objects=[
                AnnotationObject(
                    id="p1", type="polygon", label="car",
                    points=[[0, 0], [30, 0], [30, 40], [0, 40]])]),
        }
        result = process_semantic_frame_worker(
            (frame, img_dir, mask_dir, {"car": 0}, None, "jpg", False))
        self.assertIsInstance(result, tuple, result)
        mask = cv2.imread(result[0], cv2.IMREAD_UNCHANGED)
        self.assertEqual(mask.shape, (40, 30))
        self.assertEqual(os.listdir(img_dir), [])


@unittest.skipUnless(HAS_CV2, "cv2 required for native exporters")
class TestWorkerResults(_Tmp):
    def test_validators(self):
        from exporters.base import (
            is_valid_obb_worker_result, is_valid_path_worker_result)
        self.assertTrue(is_valid_path_worker_result(("a.jpg", [])))
        self.assertFalse(is_valid_path_worker_result("a.jpg"))
        self.assertFalse(is_valid_path_worker_result((123, [])))
        self.assertFalse(is_valid_path_worker_result(("a.jpg", "junk")))
        self.assertFalse(is_valid_path_worker_result(
            ("a.jpg", [["reason", None, -1, []]])))
        self.assertFalse(is_valid_path_worker_result(None))
        self.assertTrue(is_valid_obb_worker_result((1, 0, [])))
        self.assertFalse(is_valid_obb_worker_result((True, 0, [])))
        self.assertFalse(is_valid_obb_worker_result(("1", 0, [])))
        self.assertFalse(is_valid_obb_worker_result((1, 0)))

    def test_semantic_malformed_result_not_counted_success(self):
        from exporters.segmentation import semantic_mask
        exporter = semantic_mask.SemanticMaskExporter()
        frame = _bbox_frame(image_path=self.a_jpg, video_uuid="vid1")
        with mock.patch.object(
                semantic_mask, "process_semantic_frame_worker",
                lambda args: "garbage"):
            with self.assertRaises(RuntimeError):
                exporter.export(self.out("sem"), [frame], ["car"],
                                eval_percent=0, test_percent=0)
        self.assertTrue(any("malformed" in w
                            for w in exporter.last_warnings),
                        exporter.last_warnings)

    def test_detect_sanitize_count_exact(self):
        from exporters.detection.yolo_detect import process_frame_worker
        img_dir = os.path.join(self.root, "det_img")
        lbl_dir = os.path.join(self.root, "det_lbl")
        os.makedirs(img_dir)
        os.makedirs(lbl_dir)
        objects = [
            AnnotationObject(id=f"bad{i}", type="bbox", label="car",
                             bbox=[0, 0, float("inf"), 10])
            for i in range(3)
        ]
        objects.append(AnnotationObject(
            id="ok", type="bbox", label="car", bbox=[1, 1, 20, 20]))
        frame = _bbox_frame(image_path=self.a_jpg, video_uuid="vid1")
        frame["annotations"] = AnnotationData(objects=objects)
        result = process_frame_worker(
            (frame, img_dir, lbl_dir, {"car": 0}, None, "jpg", True))
        counts = {item[0]: item[2] for item in result[1]}
        key = ("dropped object with empty or invalid geometry "
               "(non-finite numeric values)")
        self.assertEqual(counts.get(key), 3, result)


class TestExceptionFlushAndAggregation(_Tmp):
    def test_formats_exception_flushes_warnings(self):
        # labels.txt as a directory: the write fails after loss
        # warnings were collected but before the body's flush.
        out = self.out("imtxt")
        os.makedirs(os.path.join(out, "labels.txt"))
        frame = _cls_frame(image_path=self.a_png)
        frame["annotations"].objects.append(
            AnnotationObject(id="b1", type="bbox", label="cat",
                             bbox=[1, 1, 5, 5]))
        exporter = ImageNetTxtExporter()
        with self.assertRaises(Exception):
            exporter.export(out, [frame], ["cat"], save_media=False)
        self.assertTrue(any("dropped object geometry" in w
                            for w in exporter.last_warnings),
                        exporter.last_warnings)

    @unittest.skipUnless(HAS_CV2, "cv2 required for native exporters")
    def test_native_exception_flushes_warnings(self):
        from exporters.classification import folder_class
        frame = _cls_frame(image_path=self.a_png, video_uuid="vid1")
        frame["annotations"].objects.append(AnnotationObject(
            id="b1", type="bbox", label="cat", bbox=[1, 1, 5, 5]))
        exporter = folder_class.FolderClassificationExporter()
        with mock.patch.object(
                folder_class, "copy_export_image",
                side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                exporter.export(self.out("folder"), [frame], ["cat"],
                                eval_percent=0, test_percent=0)
        self.assertTrue(any("dropped object geometry" in w
                            for w in exporter.last_warnings),
                        exporter.last_warnings)

    def test_whitespace_warnings_aggregated(self):
        frames = []
        classes = []
        for i in range(20):
            label = f"big ship {i}"
            classes.append(label)
            frames.append(_bbox_frame(
                i, image_path=self.a_png, label=label))
        exporter = KittiExporter()
        exporter.export(self.out("kitti"), frames, classes,
                        save_media=False)
        whitespace = [w for w in exporter.last_warnings
                      if "whitespace" in w]
        self.assertEqual(len(whitespace), 1, exporter.last_warnings)
        self.assertIn("20 class label(s)", whitespace[0])

    def test_rename_collision_warnings_aggregated(self):
        frames = []
        classes = []
        for i in range(10):
            classes.extend([f"big ship {i}", f"big_ship_{i}"])
            frames.append(_bbox_frame(
                i, image_path=self.a_png, label=f"big ship {i}"))
        exporter = KittiExporter()
        exporter.export(self.out("kitti"), frames, classes,
                        save_media=False)
        collisions = [w for w in exporter.last_warnings
                      if "same label" in w]
        self.assertEqual(len(collisions), 1, exporter.last_warnings)
        self.assertIn("10 group(s)", collisions[0])

    def test_clean_numeric_warnings_aggregated(self):
        from formats.cvat_io import CvatJsonExporter
        frame = _bbox_frame(image_path=self.a_png)
        frame["annotations"].objects[0].attributes = {
            f"attr_{i}": float("inf") for i in range(20)}
        exporter = CvatJsonExporter()
        exporter.export(self.out("cvat"), [frame], ["car"],
                        save_media=False)
        numeric = [w for w in exporter.last_warnings
                   if "Non-finite" in w]
        self.assertEqual(len(numeric), 1, exporter.last_warnings)


if __name__ == "__main__":
    unittest.main()
