"""Industrial format registry (import + export) for Z2YY.

Native implementations cover CVAT XML/JSON, MOT, KITTI 2D/3D/Tracking,
Cityscapes, ImageNet, VIA, Supervisely, CSV and lossless Z2YY JSON.
Datumaro (the same library CVAT uses) provides the long tail — 40+ formats such
as COCO, VOC, YOLO, LabelMe, OpenImages, WiderFace, TFRecord, DOTA, CamVid,
ADE20K, ICDAR, CIFAR/MNIST, Market1501, Roboflow and more.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .base import (
    BaseFormatExporter, BaseImporter, natural_key, resolve_save_media,
)

from .cvat_io import CvatJsonExporter, CvatJsonImporter, CvatXmlExporter, CvatXmlImporter
from .mot_io import MotExporter, MotImporter
from .kitti_io import (
    Kitti3DExporter, Kitti3DImporter, KittiExporter, KittiImporter, KittiTrackingImporter,
)
from .cityscapes_io import CityscapesExporter, CityscapesImporter
from .imagenet_io import (
    ImageNetExporter, ImageNetImporter, ImageNetTxtExporter, ImageNetTxtImporter,
)
from .community_io import (
    CsvExporter, CsvImporter, SuperviselyExporter, SuperviselyImporter,
    ViaExporter, ViaImporter, Z2YYJsonExporter, Z2YYJsonImporter,
)


def _datumaro_env():
    try:
        from datumaro.components.environment import Environment
        return Environment(), None
    except Exception as exc:
        return None, exc


_ENV, _ENV_ERROR = _datumaro_env()


def _datumaro_available(key: str, direction: str) -> bool:
    if _ENV is None:
        return False
    if direction == "import":
        return key in _ENV.importers or key in _ENV.extractors
    return key in _ENV.exporters


# key, display name, datumaro key, group, media, caption_mode, mask_mode
_DATUMARO_FORMATS = [
    ("coco_instances", "COCO Instances JSON", "coco_instances", "COCO", "images", False, False),
    ("coco_keypoints", "COCO Person Keypoints", "coco_person_keypoints", "COCO", "images", False, False),
    ("coco_panoptic", "COCO Panoptic", "coco_panoptic", "COCO", "images", False, False),
    ("coco_captions", "COCO Captions", "coco_captions", "COCO", "images", True, False),
    ("coco_labels", "COCO Image Labels", "coco_labels", "COCO", "images", False, False),
    ("voc_detection", "Pascal VOC Detection", "voc_detection", "Pascal VOC", "images", False, False),
    ("voc_segmentation", "Pascal VOC Segmentation", "voc_segmentation", "Pascal VOC", "images", False, True),
    ("voc_classification", "Pascal VOC Classification", "voc_classification", "Pascal VOC", "images", False, False),
    ("voc_layout", "Pascal VOC Layout", "voc_layout", "Pascal VOC", "images", False, False),
    ("yolo", "YOLO / Darknet", "yolo", "YOLO", "images", False, False),
    ("yolo_ultralytics", "YOLO Ultralytics", "yolo_ultralytics", "YOLO", "images", False, False),
    ("labelme", "LabelMe JSON", "label_me", "LabelMe", "images", False, False),
    ("open_images", "Open Images CSV", "open_images", "Open Images", "images", False, False),
    ("wider_face", "WIDER FACE", "wider_face", "WIDER", "images", False, False),
    ("tfrecord", "TensorFlow TFRecord (Detection API)", "tf_detection_api", "TensorFlow", "images", False, False),
    ("datumaro", "Datumaro JSON", "datumaro", "Datumaro", "both", False, False),
    ("arrow", "Apache Arrow", "arrow", "Data", "both", False, False),
    ("tabular", "Tabular annotations", "tabular", "Data", "both", False, False),
    ("cifar", "CIFAR-10/100", "cifar", "Classification", "images", False, False),
    ("mnist", "MNIST", "mnist", "Classification", "images", False, False),
    ("mnist_csv", "MNIST CSV", "mnist_csv", "Classification", "images", False, False),
    ("lfw", "LFW faces", "lfw", "Classification", "images", False, False),
    ("market1501", "Market-1501", "market1501", "ReID", "images", False, False),
    ("vgg_face2", "VGGFace2", "vgg_face2", "Classification", "images", False, False),
    ("camvid", "CamVid semantic segmentation", "camvid", "Segmentation", "images", False, True),
    ("ade20k2020", "ADE20K 2020", "ade20k2020", "Segmentation", "images", False, True),
    ("icdar_text_localization", "ICDAR text localization", "icdar_text_localization", "OCR", "images", False, False),
    ("icdar_word_recognition", "ICDAR word recognition", "icdar_word_recognition", "OCR", "images", True, False),
    ("icdar_text_segmentation", "ICDAR text segmentation", "icdar_text_segmentation", "OCR", "images", False, True),
    ("dota", "DOTA aerial OBB", "dota", "Remote sensing", "images", False, False),
    ("ava", "AVA action", "ava", "Video", "video", False, False),
    ("common_semantic_segmentation", "Common semantic segmentation", "common_semantic_segmentation",
     "Segmentation", "images", False, True),
    ("image_dir", "Plain image directory", "image_dir", "Media", "images", False, False),
    ("kitti_segmentation", "KITTI semantic segmentation", "kitti_segmentation", "KITTI", "images", False, True),
    ("roboflow_coco", "Roboflow COCO", "roboflow_coco", "Roboflow", "images", False, False),
    ("roboflow_yolo", "Roboflow YOLO", "roboflow_yolo", "Roboflow", "images", False, False),
    ("roboflow_voc", "Roboflow VOC", "roboflow_voc", "Roboflow", "images", False, False),
    ("roboflow_yolo_obb", "Roboflow YOLO OBB", "roboflow_yolo_obb", "Roboflow", "images", False, False),
    ("kaggle_yolo", "Kaggle YOLO", "kaggle_yolo", "Kaggle", "images", False, False),
    ("kaggle_voc", "Kaggle VOC", "kaggle_voc", "Kaggle", "images", False, False),
    ("kaggle_coco", "Kaggle COCO", "kaggle_coco", "Kaggle", "images", False, False),
    ("kaggle_image_csv", "Kaggle image CSV", "kaggle_image_csv", "Kaggle", "images", False, False),
    ("kaggle_image_mask", "Kaggle image mask", "kaggle_image_mask", "Kaggle", "images", False, True),
    ("mapillary_vistas", "Mapillary Vistas", "mapillary_vistas", "Segmentation", "images", False, True),
    ("mots", "MOTS (multi-object tracking segmentation)", "mots", "MOT", "video", False, True),
    ("kitti_raw", "KITTI Raw / point clouds", "kitti_raw", "Point cloud", "pointcloud", False, False),
    ("sly_pointcloud", "Supervisely point cloud", "sly_pointcloud", "Point cloud", "pointcloud", False, False),
    ("kinetics", "Kinetics video classification", "kinetics", "Video", "video", False, False),
    ("video_frames", "Raw video frames", "video_frames", "Video", "video", False, False),
    ("video_keyframes", "Raw video keyframes", "video_keyframes", "Video", "video", False, False),
    ("mot_seq", "MOT sequence (Datumaro)", "mot_seq", "MOT", "video", False, False),
    ("brats", "BraTS MRI", "brats", "Medical", "images", False, True),
    ("mpii", "MPII human pose", "mpii", "Pose", "images", False, False),
    ("mpii_json", "MPII pose JSON", "mpii_json", "Pose", "images", False, False),
]

NATIVE_IMPORTERS: Dict[str, BaseImporter] = {}
NATIVE_EXPORTERS: Dict[str, BaseFormatExporter] = {}
IMPORTERS: Dict[str, BaseImporter] = {}
EXPORTERS: Dict[str, BaseFormatExporter] = {}
FORMAT_INFO: Dict[str, Dict[str, Any]] = {}


def _register_native():
    pairs = [
        (CvatXmlImporter(), CvatXmlExporter(), "CVAT", "both",
         "CVAT 1.1 XML for images/video with ellipse, cuboid, attributes and z_order."),
        (CvatJsonImporter(), CvatJsonExporter(), "CVAT", "both",
         "CVAT 1.1 JSON with full-fidelity shape/attribute metadata."),
        (MotImporter(), MotExporter(), "MOT", "both",
         "MOTChallenge ground truth (MOT15/16/17/20)."),
        (KittiImporter(), KittiExporter(), "KITTI", "both",
         "KITTI 2D detection labels and image_2 frames."),
        (Kitti3DImporter(), Kitti3DExporter(), "KITTI", "both",
         "KITTI 3D cuboids with calibration projection."),
        (KittiTrackingImporter(), None, "KITTI", "both",
         "KITTI tracking sequences (label_02 / image_02)."),
        (CityscapesImporter(), CityscapesExporter(), "Cityscapes", "images",
         "Cityscapes gtFine polygons and leftImg8bit images."),
        (ImageNetImporter(), ImageNetExporter(), "ImageNet", "images",
         "ImageNet class-folder classification datasets."),
        (ImageNetTxtImporter(), ImageNetTxtExporter(), "ImageNet", "images",
         "ImageNet TXT label lists."),
        (ViaImporter(), ViaExporter(), "Community", "images",
         "VGG Image Annotator JSON (rect/polygon/polyline/point/ellipse)."),
        (SuperviselyImporter(), SuperviselyExporter(), "Community", "images",
         "Supervisely 2D project (img + ann + meta.json)."),
        (CsvImporter(), CsvExporter(), "Generic", "images",
         "Generic flat CSV annotations."),
        (Z2YYJsonImporter(), Z2YYJsonExporter(), "Native", "both",
         "Lossless Z2YY annotation JSON (all shapes, attributes, z_order)."),
    ]
    for importer, exporter, group, media, description in pairs:
        info = {
            "key": importer.key,
            "name": importer.display_name,
            "group": group,
            "media": media,
            "description": description,
            "extensions": list(getattr(importer, "extensions", []) or []),
            "native": True,
            "directions": [],
        }
        NATIVE_IMPORTERS[importer.key] = importer
        IMPORTERS[importer.key] = importer
        info["directions"].append("import")
        if exporter is not None:
            NATIVE_EXPORTERS[exporter.key] = exporter
            EXPORTERS[exporter.key] = exporter
            info["directions"].append("export")
        if exporter is not None and exporter.key != importer.key:
            FORMAT_INFO[exporter.key] = {
                "key": exporter.key, "name": exporter.display_name, "group": group,
                "media": media, "description": description,
                "extensions": [], "native": True, "directions": ["export"],
            }
        FORMAT_INFO[importer.key] = info


def _register_datumaro():
    from .datumaro_bridge import DatumaroExporter, DatumaroImporter
    classification_formats = {
        "cifar", "mnist", "mnist_csv", "lfw", "market1501", "vgg_face2",
        "voc_classification", "coco_labels", "imagenet", "imagenet_txt",
        "kaggle_image_csv",
    }
    caption_formats = {"coco_captions", "icdar_word_recognition"}
    mask_overrides = {"coco_panoptic", "mapillary_vistas", "mots", "brats"}
    for key, display, dm_key, group, media, caption_mode, mask_mode in _DATUMARO_FORMATS:
        can_import = _datumaro_available(dm_key, "import")
        can_export = _datumaro_available(dm_key, "export")
        # A few Datumaro adapters require a specialized media container that
        # the generic frame exporter does not synthesize.  Keep the working
        # direction exposed instead of advertising a broken roundtrip.
        if key in {"kitti_raw", "sly_pointcloud", "tabular"}:
            can_export = False
        if key in {"voc_layout", "mnist_csv", "ava"}:
            # Export works / import must be done with a format-native loader.
            can_import = False
        if key == "icdar_text_segmentation":
            can_export = False
        if key == "kitti_raw":
            can_import = True
        if key == "sly_pointcloud":
            can_import = True
        if not (can_import or can_export):
            continue
        info = {
            "key": key, "name": display, "group": group, "media": media,
            "description": f"Datumaro industrial format ({dm_key})",
            "extensions": [], "native": False, "directions": [],
            "datumaro_key": dm_key,
        }
        if can_import:
            importer_dm_key = "yolo" if key == "yolo_ultralytics" else dm_key
            IMPORTERS[key] = DatumaroImporter(
                key, display, importer_dm_key, media=media,
                description=info["description"])
            info["directions"].append("import")
        if can_export:
            EXPORTERS[key] = DatumaroExporter(
                key, display, dm_key, media=media,
                caption_mode=caption_mode or key in caption_formats,
                mask_mode=mask_mode or key in mask_overrides,
                classification_mode=key in classification_formats,
                require_val=(key == "yolo_ultralytics"),
                # Pure media dumps and folder-classification formats
                # carry the label in the media layout itself; a
                # labels-only export would be empty/label-free.
                media_is_label=key in {
                    "image_dir", "video_frames", "video_keyframes",
                    "lfw", "vgg_face2", "market1501",
                })
            info["directions"].append("export")
        FORMAT_INFO[key] = info


_register_native()
try:
    _register_datumaro()
except Exception as exc:  # keep the app usable without datumaro
    import logging
    logging.warning(f"Datumaro format registration failed: {exc}")


def list_formats(direction: Optional[str] = None) -> List[Dict[str, Any]]:
    result = []
    for key, info in FORMAT_INFO.items():
        if direction and direction not in info.get("directions", []):
            continue
        result.append({**info, "key": key})
    result.sort(key=lambda item: (item["group"], item["name"], item["key"]))
    return result


def get_import_formats() -> List[Dict[str, Any]]:
    return list_formats("import")


def get_export_formats() -> List[Dict[str, Any]]:
    return list_formats("export")


def _fresh_instance(template):
    """A per-call copy of a registered importer/exporter.

    The registry holds singletons; handing the same object to
    concurrent exports lets their last_warnings and aggregation
    collectors cross-talk (one export resets/appends while another
    reads).  Each caller gets its own shallow copy with fresh
    warning state, mirroring ExporterRegistry.get for native
    exporters.
    """
    import copy
    instance = copy.copy(template)
    instance.__dict__ = {
        name: (list(value) if isinstance(value, list)
               else dict(value) if isinstance(value, dict)
               else set(value) if isinstance(value, set)
               else value)
        for name, value in template.__dict__.items()
    }
    instance.last_warnings = []
    for attr in ("_export_loss_state", "_missing_source_state",
                 "_label_whitespace_state", "_clean_numeric_state",
                 "_unreadable_source_state", "_worker_error_state"):
        instance.__dict__.pop(attr, None)
    return instance


def get_importer(key: str) -> BaseImporter:
    if key not in IMPORTERS:
        raise ValueError(f"Unknown import format: {key}")
    return _fresh_instance(IMPORTERS[key])


def get_exporter(key: str) -> BaseFormatExporter:
    if key not in EXPORTERS:
        raise ValueError(f"Unknown export format: {key}")
    return _fresh_instance(EXPORTERS[key])


def format_count() -> int:
    return len(FORMAT_INFO)


def detect_format(path: str) -> str:
    """Best-effort autodetection for a file or directory."""
    if not os.path.exists(path):
        return ""
    scores: Dict[str, float] = {}
    ext = os.path.splitext(path)[1].lower()
    if os.path.isfile(path):
        # CVAT XML / COCO / VOC / ImageNet / TFRecord fast paths
        if ext == ".xml":
            try:
                with open(path, "rb") as fh:
                    head = fh.read(8192)
                if b"<annotations" in head:
                    scores["cvat_xml"] = 1.0
                elif b"<annotation>" in head or b"<annotation " in head:
                    scores["voc_detection"] = 0.95
            except Exception:
                pass
        if ext == ".json":
            try:
                import json
                with open(path, "r", encoding="utf-8") as fh:
                    head = fh.read(4096)
                if '"tracks"' in head or '"shapes"' in head:
                    scores["cvat_json"] = 0.9
                if '"_via_img_metadata"' in head:
                    scores["via"] = 1.0
                if '"annotations"' in head and '"images"' in head and '"categories"' in head:
                    scores["coco_instances"] = 0.95
                if '"objects"' in head and '"geometryType"' in head:
                    scores["supervisely"] = 0.9
                if '"format": "z2yy_json"' in head or '"format":"z2yy_json"' in head:
                    scores["z2yy_json"] = 1.0
                elif ('"classes"' in head or '"labels"' in head) and '"frames"' in head:
                    scores["z2yy_json"] = 0.95
            except Exception:
                pass
        if ext == ".tfrecord" or path.lower().endswith(".tfrecords"):
            scores["tfrecord"] = 1.0
        if ext in (".csv", ".txt"):
            base = os.path.basename(path).lower()
            if base in ("gt.txt", "groundtruth.txt"):
                scores["mot"] = 1.0
            elif base.endswith(".csv"):
                csv_score = 0.75
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                        first_line = fh.readline().strip().lower()
                    if "image" in first_line and ("label" in first_line or "x1" in first_line):
                        csv_score = 0.95
                except Exception:
                    pass
                scores["generic_csv"] = csv_score
            else:
                scores["generic_csv"] = 0.4
        for key, importer in IMPORTERS.items():
            if key in scores:
                continue
            try:
                score = importer.detect(path)
            except Exception:
                score = 0.0
            if score:
                scores[key] = max(scores.get(key, 0.0), score)
        return max(scores, key=scores.get) if scores else ""
    # Directory heuristics
    names = set(os.listdir(path)) if os.path.isdir(path) else set()
    if os.path.isdir(path) and not names:
        return ""
    lower_names = {n.lower() for n in names}
    for dirpath, dirs, files in os.walk(path):
        lower_dirs = {d.lower() for d in dirs}
        lower_files = {f.lower() for f in files}
        rel = os.path.relpath(dirpath, path).replace("\\", "/").lower()
        if "gtfine" in rel or "leftimg8bit" in lower_names:
            scores["cityscapes"] = 1.0
        if "label_02" in lower_dirs or "image_02" in lower_dirs:
            scores["kitti_tracking"] = 0.95
        elif "label_2" in lower_dirs or "image_2" in lower_dirs:
            scores["kitti_3d" if "calib" in lower_dirs else "kitti_2d"] = 0.9
        if "img1" in lower_dirs and ("gt" in lower_dirs or "gt.txt" in lower_files):
            scores["mot"] = 0.95
        if "synset_words.txt" in lower_files or "loc_synset_mapping.txt" in lower_files:
            scores["imagenet"] = 0.9
        if "meta.json" in lower_files and ("ann" in lower_dirs or "img" in lower_dirs):
            scores["supervisely"] = 0.85
        if any(f.endswith(".xml") for f in lower_files):
            scores["cvat_xml"] = 0.95
        if any(f in ("annotations.json", "default.json") for f in lower_files):
            scores.setdefault("cvat_json", 0.75)
        if any(f.endswith("_polygons.json") for f in lower_files):
            scores["cityscapes"] = 1.0
        if any(f.endswith(".tfrecord") or f.endswith(".tfrecords") for f in lower_files):
            scores["tfrecord"] = 0.95
        if "via_annotations.json" in lower_files or any(f.endswith(".json") and f.startswith("via") for f in lower_files):
            scores["via"] = 0.8
        # Stop walking huge trees after finding something strong.
        if scores.get("cityscapes") or scores.get("kitti_tracking"):
            break
    # ImageNet-style class folders (parent dirs with images)
    if os.path.isdir(path):
        images = []
        for dirpath, _dirs, files in os.walk(path):
            for name in files:
                if name.lower().endswith((".jpg", ".jpeg", ".png", ".jpeg")):
                    images.append(os.path.join(dirpath, name))
            if len(images) > 20:
                break
        if images and not scores:
            parents = {os.path.basename(os.path.dirname(p)) for p in images}
            if len(parents) <= 20:
                scores["imagenet"] = 0.55
            scores.setdefault("image_dir", 0.5)
    for key, importer in IMPORTERS.items():
        if key in scores:
            continue
        try:
            score = importer.detect(path)
        except Exception:
            score = 0.0
        if score:
            scores[key] = max(scores.get(key, 0.0), score)
    if not scores:
        return ""
    return max(scores, key=scores.get)


def export_dataset(format_key: str, export_dir: str, frames_data: List[Dict[str, Any]],
                   class_list: List[str], _exporter=None, **options):
    from annotation_model import AnnotationData
    dropped_non_finite = 0
    for frame in (frames_data or []):
        ann = frame.get("annotations")
        if isinstance(ann, AnnotationData):
            dropped_non_finite += ann.sanitize_non_finite()
    # _exporter lets a caller that must read warnings on the
    # exception path supply the (fresh) instance that will run.
    exporter = _exporter if _exporter is not None else get_exporter(format_key)
    # Promote save_media to the top level exporters read: callers nest
    # it under export_options and may carry it as the string "false".
    options = dict(options)
    options["save_media"] = resolve_save_media(options)
    # Image-format warnings (locked / Datumaro / unsupported) are emitted
    # by each exporter itself, gated on an explicitly requested format
    # and on media actually being copied.  The exporter wrapper
    # validates save_media/media_is_label, warns that augmentation
    # is unsupported, resets warnings, and flushes aggregated
    # warnings on the exception path too.
    try:
        exporter.export(export_dir, frames_data, class_list, **options)
    finally:
        if dropped_non_finite:
            warnings = getattr(exporter, "last_warnings", None)
            if warnings is None:
                warnings = exporter.last_warnings = []
            warnings.insert(
                0,
                f"Export: dropped object with empty or invalid "
                f"geometry (non-finite numeric values) for "
                f"{dropped_non_finite} item(s).")
    # Return the instance that actually ran so callers read its
    # warnings (get_exporter now returns a fresh instance per call).
    return exporter


__all__ = [
    "IMPORTERS", "EXPORTERS", "FORMAT_INFO", "NATIVE_IMPORTERS", "NATIVE_EXPORTERS",
    "list_formats", "get_import_formats", "get_export_formats",
    "get_importer", "get_exporter", "format_count", "detect_format", "export_dataset",
]
