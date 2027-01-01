"""Residual-round regressions for format exporters / annotation model.

Covers: KITTI zero/negative (unknown) cuboid dims round-trip, same-stem
image name collisions, save_media=False reference names, image-format
warning gating, stale-image overwrite, copy_image_as safety, hole
validation (pinch/flat/dict/large), cuboid dims normalization and
edge-on front faces, and settings fallback for the export extension.
"""
import json
import math
import os
import sys
import tempfile
import time
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from annotation_model import AnnotationData, AnnotationObject
from formats.base import copy_image_as, resolve_export_ext, warn_datumaro_image_format
from formats.community_io import (
    CsvExporter,
    SuperviselyExporter,
    ViaExporter,
    Z2YYJsonExporter,
)
from formats.cvat_io import CvatXmlExporter
from formats.imagenet_io import ImageNetTxtExporter
from formats.kitti_io import Kitti3DImporter, KittiExporter, KittiTrackingImporter


def _frame(number, image_path, label="car"):
    return {
        "frame_number": number,
        "image_path": image_path,
        "width": 40,
        "height": 30,
        "annotations": AnnotationData(objects=[
            AnnotationObject(id=f"o{number}", type="bbox", label=label,
                             bbox=[1, 1, 20, 20]),
        ]),
    }


class _TmpMixin:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        self.src = os.path.join(self.root, "src")
        os.makedirs(self.src)
        # Same stem, different extension/content: the collision case.
        self.a_jpg = os.path.join(self.src, "a.jpg")
        self.a_png = os.path.join(self.src, "a.png")
        Image.new("RGB", (40, 30), (255, 0, 0)).save(self.a_jpg)
        Image.new("RGB", (40, 30), (0, 0, 255)).save(self.a_png)

    def out(self, name):
        return os.path.join(self.root, name)


class TestKittiUnknownDims(_TmpMixin, unittest.TestCase):
    def test_kitti2d_export_reimport_kitti3d_validates(self):
        out = self.out("kitti")
        KittiExporter().export(out, [_frame(0, self.a_jpg)], ["car"],
                               save_media=True)
        bundle = Kitti3DImporter().parse(out)
        obj = bundle.sequences[0].frames[0].objects[0]
        self.assertEqual(obj.cuboid["dimensions"], [0.0, 0.0, 0.0])
        ann = AnnotationObject(id="c", type=obj.type, label=obj.label,
                               bbox=obj.bbox, points=obj.points or None,
                               cuboid=obj.cuboid)
        self.assertEqual(ann.validate(), [])

    def test_kitti_tracking_negative_dims_validates(self):
        root = self.out("tracking")
        os.makedirs(os.path.join(root, "label_02"))
        with open(os.path.join(root, "label_02", "0000.txt"), "w") as fh:
            fh.write("0 1 Car 0 0 -10 10 10 100 100 -1 -1 -1 1 1 20 0\n")
        bundle = KittiTrackingImporter().parse(root)
        obj = bundle.sequences[0].frames[0].objects[0]
        ann = AnnotationObject(id="c", type=obj.type, label=obj.label,
                               bbox=obj.bbox, cuboid=obj.cuboid)
        self.assertEqual(ann.validate(), [])

    def test_mixed_sign_dims_rejected(self):
        ann = AnnotationObject(
            id="c", type="cuboid", label="car", bbox=[0, 0, 10, 10],
            cuboid={"center": [0, 0, 10], "dimensions": [4, 0, 2]})
        self.assertTrue(any("dimensions" in e for e in ann.validate()))


class TestNameCollisionAndSaveMedia(_TmpMixin, unittest.TestCase):
    def frames(self):
        return [_frame(0, self.a_jpg), _frame(1, self.a_png)]

    def test_via_collision_uniquified(self):
        out = self.out("via")
        ViaExporter().export(out, self.frames(), ["car"], save_media=True,
                             export_image_format="jpg")
        payload = json.loads(Path(os.path.join(out, "via_annotations.json")).read_text())
        names = sorted(m["filename"]
                       for m in payload["_via_img_metadata"].values())
        self.assertEqual(names, ["a.jpg", "a_1.jpg"])
        pixels = []
        for name in names:
            with Image.open(os.path.join(out, "images", name)) as img:
                pixels.append(img.convert("RGB").getpixel((5, 5)))
        self.assertNotEqual(pixels[0], pixels[1])  # neither overwrote

    def test_csv_and_cvat_collision_uniquified(self):
        out = self.out("csv")
        CsvExporter().export(out, self.frames(), ["car"], save_media=True,
                             export_image_format="jpg")
        rows = Path(os.path.join(out, "annotations.csv")).read_text()
        self.assertIn("a.jpg", rows)
        self.assertIn("a_1.jpg", rows)
        self.assertTrue(os.path.exists(os.path.join(out, "images", "a_1.jpg")))

        out = self.out("cvat")
        CvatXmlExporter().export(out, self.frames(), ["car"], save_media=True,
                                 export_image_format="jpg")
        root = ET.parse(os.path.join(out, "annotations.xml")).getroot()
        names = sorted(e.get("name") for e in root.findall("image"))
        self.assertEqual(names, ["a.jpg", "a_1.jpg"])
        self.assertTrue(os.path.exists(os.path.join(out, "images", "a_1.jpg")))

    def test_save_media_false_keeps_source_name(self):
        out = self.out("via_nomedia")
        ViaExporter().export(out, [_frame(0, self.a_png)], ["car"],
                             save_media=False, export_image_format="jpg")
        payload = json.loads(Path(os.path.join(out, "via_annotations.json")).read_text())
        meta = list(payload["_via_img_metadata"].values())[0]
        self.assertEqual(meta["filename"], "a.png")
        self.assertEqual(meta["size"], os.path.getsize(self.a_png))

        out = self.out("csv_nomedia")
        CsvExporter().export(out, [_frame(0, self.a_png)], ["car"],
                             save_media=False, export_image_format="jpg")
        self.assertIn("a.png", Path(os.path.join(out, "annotations.csv")).read_text())

        out = self.out("cvat_nomedia")
        CvatXmlExporter().export(out, [_frame(0, self.a_png)], ["car"],
                                 save_media=False, export_image_format="jpg")
        root = ET.parse(os.path.join(out, "annotations.xml")).getroot()
        self.assertEqual(root.find("image").get("name"), "a.png")

        out = self.out("sly_nomedia")
        SuperviselyExporter().export(out, [_frame(0, self.a_png)], ["car"],
                                     save_media=False,
                                     export_image_format="jpg")
        self.assertTrue(os.path.exists(os.path.join(out, "ann", "a.json")))

        out = self.out("z2yy_nomedia")
        Z2YYJsonExporter().export(out, [_frame(0, self.a_png)], ["car"],
                                  save_media=False,
                                  export_image_format="jpg")
        payload = json.loads(Path(os.path.join(out, "annotations.json")).read_text())
        self.assertEqual(payload["frames"][0]["image"], "images/a.png")

        out = self.out("imtxt_nomedia")
        frame = _frame(0, self.a_png)
        frame["annotations"] = AnnotationData(classifications=["cat"])
        ImageNetTxtExporter().export(out, [frame], ["cat"], save_media=False,
                                     export_image_format="jpg")
        self.assertIn("images/a.png",
                      Path(os.path.join(out, "labels.txt")).read_text())


class TestWarningsAndOverwrite(_TmpMixin, unittest.TestCase):
    def test_locked_warning_gating(self):
        exp = KittiExporter()
        exp.export(self.out("k1"), [_frame(0, self.a_jpg)], ["car"],
                   save_media=True, export_image_format="jpg")
        self.assertTrue(any("KITTI" in w for w in exp.last_warnings))

        exp = KittiExporter()  # not explicit: settings default must not warn
        exp.export(self.out("k2"), [_frame(0, self.a_jpg)], ["car"],
                   save_media=True, export_image_format=None)
        self.assertEqual(exp.last_warnings, [])

        exp = KittiExporter()  # nothing copied
        exp.export(self.out("k3"), [_frame(0, self.a_jpg)], ["car"],
                   save_media=False, export_image_format="jpg")
        self.assertEqual(exp.last_warnings, [])

        exp = KittiExporter()  # empty frames
        exp.export(self.out("k4"), [], ["car"], save_media=True,
                   export_image_format="jpg")
        self.assertEqual(exp.last_warnings, [])

        exp = KittiExporter()  # unsupported value: accurate wording
        exp.export(self.out("k5"), [_frame(0, self.a_jpg)], ["car"],
                   save_media=True, export_image_format="gif")
        self.assertTrue(any("Unsupported" in w and "gif" in w and ".png" in w
                            for w in exp.last_warnings), exp.last_warnings)

    def test_datumaro_warning_gating(self):
        class Fake:
            last_warnings = []
        # Any explicit format warns once, in uncertain terms: Datumaro
        # may ignore even explicit jpg for formats that write PNG etc.
        for options, copied, expect in [
                ({"export_image_format": None}, 1, False),
                ({"export_image_format": "jpg"}, 1, True),
                ({"export_image_format": "png"}, 1, True),
                ({"export_image_format": "png"}, 0, False),
                ({"export_image_format": "gif"}, 1, True)]:
            fake = Fake()
            fake.last_warnings = []
            warn_datumaro_image_format(fake, options, "coco", copied)
            self.assertEqual(bool(fake.last_warnings), expect, options)
            if expect:
                self.assertIn("may not", fake.last_warnings[0])

    def test_reexport_overwrites_stale_image(self):
        for exporter, rel in [(SuperviselyExporter, ("img", "000000.jpg")),
                              (ImageNetTxtExporter, ("images", "00000000.jpg"))]:
            out = self.out("stale_" + exporter.key)
            frame = _frame(0, self.a_jpg)
            frame["annotations"] = AnnotationData(classifications=["cat"])
            exporter().export(out, [frame], ["cat"], save_media=True,
                              export_image_format="jpg")
            Image.new("RGB", (40, 30), (0, 0, 255)).save(self.a_jpg)
            exporter().export(out, [frame], ["cat"], save_media=True,
                              export_image_format="jpg")
            with Image.open(os.path.join(out, *rel)) as img:
                _r, _g, b = img.convert("RGB").getpixel((5, 5))
            self.assertGreater(b, 200, exporter.key)
            Image.new("RGB", (40, 30), (255, 0, 0)).save(self.a_jpg)


class TestCopyImageAs(_TmpMixin, unittest.TestCase):
    def test_src_equals_dst_is_noop(self):
        before = Path(self.a_jpg).read_bytes()
        copy_image_as(self.a_jpg, self.a_jpg)
        self.assertEqual(Path(self.a_jpg).read_bytes(), before)

    def test_failure_preserves_existing_dst(self):
        bad = os.path.join(self.src, "bad.jpg")
        open(bad, "wb").write(b"not an image")
        dst = os.path.join(self.root, "keep.png")
        open(dst, "wb").write(b"sentinel")
        with self.assertRaises(Exception):
            copy_image_as(bad, dst)
        self.assertEqual(Path(dst).read_bytes(), b"sentinel")

    def test_cmyk_transcodes_to_png_and_webp(self):
        cmyk = os.path.join(self.src, "cmyk.jpg")
        Image.new("CMYK", (20, 10), (0, 128, 255, 0)).save(cmyk)
        for ext in (".png", ".webp"):
            dst = os.path.join(self.root, "cmyk" + ext)
            copy_image_as(cmyk, dst)
            with Image.open(dst) as img:
                self.assertEqual(img.mode, "RGB")


class TestHolesAndCuboid(unittest.TestCase):
    def poly(self, holes):
        return AnnotationObject(
            id="p", type="polygon", label="x",
            points=[[0, 0], [300, 0], [300, 300], [0, 300]], holes=holes)

    def test_pinch_flat_single_dict_forms(self):
        pinch = [[0, 0], [10, 0], [10, 10], [0, 0], [-10, 0], [-10, -10]]
        self.assertEqual(self.poly([pinch]).validate(), [])
        self.assertEqual(self.poly([0, 0, 10, 0, 10, 10, 0, 10]).validate(), [])
        self.assertEqual(self.poly([[0, 0], [10, 0], [10, 10]]).validate(), [])
        self.assertEqual(
            self.poly({"points": [[0, 0], [10, 0], [10, 10]]}).validate(), [])
        self.assertEqual(
            self.poly([{"points": [[0, 0], [10, 0], [10, 10]]}]).validate(), [])
        self.assertEqual(self.poly([[0, 0, 10, 0, 10, 10]]).validate(), [])
        bowtie = [[0, 0], [10, 10], [10, 0], [0, 10]]
        self.assertTrue(self.poly([bowtie]).validate())

    def test_large_hole_fast(self):
        ring = [[150 + 100 * math.cos(2 * math.pi * i / 4000),
                 150 + 100 * math.sin(2 * math.pi * i / 4000)]
                for i in range(4000)]
        start = time.time()
        self.assertEqual(self.poly([ring]).validate(), [])
        self.assertLess(time.time() - start, 0.2)

    def test_cuboid_dims_forms_and_edge_on_front(self):
        for dims in ([4, 2], {"l": 4, "w": 2, "h": 2},
                     {"length": 4, "width": 2, "height": 2}):
            ann = AnnotationObject(
                id="c", type="cuboid", label="car", bbox=[0, 0, 10, 10],
                cuboid={"center": [0, 0, 10], "dimensions": dims})
            self.assertEqual(ann.cuboid["dimensions"], [4.0, 2.0, 2.0])
            self.assertEqual(ann.validate(), [])
        edge_on = [[0, 0], [10, 0], [20, 0], [30, 0],
                   [0, 10], [10, 10], [20, 10], [30, 10]]
        ann = AnnotationObject(
            id="c", type="cuboid", label="car", points=edge_on,
            cuboid={"dimensions": [4, 2, 2]})
        self.assertEqual(ann.validate(), [])


class TestResolveExportExt(unittest.TestCase):
    def test_settings_fallback(self):
        fake = types.ModuleType("settings_manager")
        fake.load_settings = lambda: {"export_image_format": "png"}
        old = sys.modules.get("settings_manager")
        sys.modules["settings_manager"] = fake
        try:
            self.assertEqual(resolve_export_ext({}), ".png")
            self.assertEqual(resolve_export_ext(
                {"export_image_format": None}), ".png")
            self.assertEqual(resolve_export_ext(
                {"export_image_format": "gif"}), ".png")
            self.assertEqual(resolve_export_ext(
                {"export_image_format": "jpg"}), ".jpg")
            fake.load_settings = lambda: (_ for _ in ()).throw(OSError("x"))
            self.assertEqual(resolve_export_ext({}), ".jpg")
        finally:
            if old is None:
                sys.modules.pop("settings_manager", None)
            else:
                sys.modules["settings_manager"] = old


if __name__ == "__main__":
    unittest.main()
