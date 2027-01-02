"""Cityscapes polygon annotations (gtFine polygons JSON + leftImg8bit)."""

from __future__ import annotations

import json
import os
import shutil
from typing import Any, Dict, List, Optional

from .base import (
    resolve_frame_image_path,
    resolve_save_media,
    BaseFormatExporter,
    BaseImporter,
    UniqueNameAllocator,
    copy_image_as,
    exported_image_size,
    export_loss_example,
    flush_export_loss_warnings,
    flush_missing_source_image_warnings,
    note_export_loss,
    note_frame_metadata_loss,
    note_missing_source_image,
    note_object_metadata_loss,
    warn_locked_image_format,
    ImportBundle,
    ImportedFrame,
    ImportedObject,
    ImportedSequence,
    image_size,
    natural_key,
)


class CityscapesImporter(BaseImporter):
    key = "cityscapes"
    display_name = "Cityscapes (gtFine polygons + leftImg8bit)"
    extensions = [".json"]
    media = "images"
    description = "Cityscapes instance polygon JSON annotations with leftImg8bit images."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        root = path if os.path.isdir(path) else os.path.dirname(path)
        json_files = []
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if name.endswith("_polygons.json"):
                    json_files.append(os.path.join(dirpath, name))
        if not json_files:
            for dirpath, _dirs, files in os.walk(root):
                for name in files:
                    if name.endswith(".json") and "gtFine" in dirpath.replace("\\", "/"):
                        json_files.append(os.path.join(dirpath, name))
        json_files.sort(key=lambda p: natural_key(os.path.relpath(p, root)))
        if not json_files:
            raise ValueError(f"No Cityscapes gtFine polygons JSON found under {root}")
        frames = []
        classes = set()
        for index, json_path in enumerate(json_files):
            with open(json_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            stem = os.path.basename(json_path).replace("_gtFine_polygons.json", "")
            # Resolve the corresponding leftImg8bit image.
            rel = os.path.relpath(json_path, root).replace("\\", "/")
            parts = rel.split("/")
            image_path = None
            if "gtFine" in parts:
                gi = parts.index("gtFine")
                img_parts = list(parts)
                img_parts[gi] = "leftImg8bit"
                img_parts[-1] = stem + "_leftImg8bit.png"
                candidate = os.path.join(root, *img_parts)
                if os.path.exists(candidate):
                    image_path = candidate
            if image_path is None:
                for dirpath, _dirs, files in os.walk(root):
                    for name in files:
                        if name.startswith(stem + "_leftImg8bit"):
                            image_path = os.path.join(dirpath, name)
                            break
                    if image_path:
                        break
            width = int(data.get("imgWidth") or 0)
            height = int(data.get("imgHeight") or 0)
            if (not width or not height) and image_path:
                width, height = image_size(image_path)
            frame = ImportedFrame(frame_number=index, image_path=image_path,
                                  width=width, height=height)
            for obj in data.get("objects", []) or []:
                label = str(obj.get("label") or "").strip()
                pts = obj.get("polygon") or []
                if not label or label == "unlabeled" or len(pts) < 3:
                    continue
                classes.add(label)
                frame.objects.append(ImportedObject(
                    type="polygon", label=label,
                    points=[[float(p[0]), float(p[1])] for p in pts if len(p) >= 2],
                    attributes={"group_id": obj.get("group_id", 0)},
                ))
            frames.append(frame)
        if not frames:
            raise ValueError("No Cityscapes frames found")
        class_list = sorted(classes)
        sequence = ImportedSequence(
            name=options.get("name") or os.path.basename(os.path.abspath(root)),
            frames=frames, width=frames[0].width, height=frames[0].height,
            annotation_type="segmentation", labels=class_list,
        )
        return ImportBundle(format_key=self.key, sequences=[sequence], classes=class_list,
                            metadata={"json_count": len(json_files), "root": root})


def _safe_path_segment(name: str, fallback: str = "default") -> str:
    cleaned = str(name or "").replace("\\", "_").replace("/", "_").replace(":", "_").replace("\x00", "")
    cleaned = cleaned.replace("..", "_").strip(" .")
    return cleaned or fallback


def _safe_join_under(base_dir: str, *parts: str) -> str:
    abs_base = os.path.abspath(base_dir)
    target = os.path.abspath(os.path.join(abs_base, *parts))
    if os.path.commonpath([abs_base, target]) != abs_base:
        raise ValueError(f"Path traversal blocked: {parts!r}")
    return target


def _note_cityscapes_degradation(exporter, obj, frame_number) -> None:
    example = export_loss_example(obj, frame_number)
    if obj.type != "polygon":
        note_export_loss(
            exporter, "Cityscapes",
            "reduced object geometry to its bounding-box polygon",
            obj_type=obj.type, example=example)
    elif obj.points and len(obj.points) < 3:
        note_export_loss(
            exporter, "Cityscapes",
            "exported object with insufficient points for its type",
            obj_type=obj.type, example=example)
    if obj.holes:
        note_export_loss(exporter, "Cityscapes",
                         "dropped polygon holes",
                         obj_type=obj.type, example=example)
    if obj.rotation:
        note_export_loss(exporter, "Cityscapes", "dropped rotation",
                         obj_type=obj.type, example=example)
    if obj.type == "keypoint" and obj.keypoints and any(
            isinstance(kp, dict) and (kp.get("name") or "v" in kp)
            for kp in obj.keypoints):
        note_export_loss(
            exporter, "Cityscapes",
            "dropped keypoint names and visibility (v)",
            obj_type=obj.type, example=example)
    if obj.attributes:
        note_export_loss(exporter, "Cityscapes",
                         "dropped object attributes",
                         obj_type=obj.type, example=example)
    note_object_metadata_loss(
        exporter, "Cityscapes", obj, preserved=("attributes",),
        frame_number=frame_number)


class CityscapesExporter(BaseFormatExporter):
    key = "cityscapes"
    display_name = "Cityscapes (gtFine polygons + leftImg8bit)"
    media = "images"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        from annotation_model import AnnotationData
        from .base import is_multi_video, unique_frame_stem
        allocator = UniqueNameAllocator()
        media_copied = 0
        split = _safe_path_segment(options.get("split_name") or "train", "train")
        city = _safe_path_segment(options.get("city") or "z2yy", "z2yy")
        gt_dir = _safe_join_under(export_dir, "gtFine", split, city)
        img_dir = _safe_join_under(export_dir, "leftImg8bit", split, city)
        os.makedirs(gt_dir, exist_ok=True)
        save_media = resolve_save_media(options)
        if save_media:
            os.makedirs(img_dir, exist_ok=True)
        multi = is_multi_video(frames_data)
        # Cityscapes label colors (approximate CVAT/datumaro colors for common classes)
        colors = {
            "road": [128, 64, 128], "sidewalk": [244, 35, 232], "building": [70, 70, 70],
            "wall": [102, 102, 156], "fence": [190, 153, 153], "pole": [153, 153, 153],
            "traffic light": [250, 170, 30], "traffic sign": [220, 220, 0],
            "vegetation": [107, 142, 35], "terrain": [152, 251, 152],
            "sky": [70, 130, 180], "person": [220, 20, 60], "rider": [255, 0, 0],
            "car": [0, 0, 142], "truck": [0, 0, 70], "bus": [0, 60, 100],
            "train": [0, 80, 100], "motorcycle": [0, 0, 230], "bicycle": [119, 11, 32],
        }
        for idx, frame_info in enumerate(frames_data):
            frame_number = int(frame_info.get("frame_number", idx))
            fstem = unique_frame_stem(frame_info, idx, multi_video=multi, prefix="")
            stem, _filename = allocator.claim(f"{city}_{fstem}", ".png")
            objects = []
            ann = frame_info.get("annotations")
            if isinstance(ann, dict):
                ann = AnnotationData.from_dict(ann)
            if isinstance(ann, AnnotationData):
                if ann.classifications:
                    note_export_loss(
                        self, "Cityscapes",
                        "dropped frame classifications",
                        example=export_loss_example(
                            None, frame_number,
                            "labels=" + ",".join(ann.classifications)))
                note_frame_metadata_loss(
                    self, "Cityscapes", ann, frame_number,
                    preserved=("classifications",))
                for obj in ann.sorted_objects():
                    if obj.label not in class_list:
                        note_export_loss(
                            self, "Cityscapes",
                            "dropped object whose label is not in "
                            "the class list",
                            obj_type=obj.type,
                            example=export_loss_example(
                                obj, frame_number))
                        continue
                    if obj.type == "polygon" and obj.points:
                        pts = obj.points
                    elif obj.get_bbox():
                        x1, y1, x2, y2 = obj.get_bbox()
                        pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                    else:
                        supported = obj.type in (
                            "bbox", "polygon", "polyline", "points",
                            "ellipse", "cuboid", "obb", "keypoint")
                        note_export_loss(
                            self, "Cityscapes",
                            "dropped object with empty or invalid "
                            "geometry" if supported else
                            "dropped unsupported object type",
                            obj_type=obj.type,
                            example=export_loss_example(
                                obj, frame_number))
                        continue
                    _note_cityscapes_degradation(
                        self, obj, frame_number)
                    objects.append({
                        "label": obj.label,
                        "polygon": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts],
                    })
            image_path = resolve_frame_image_path(frame_info, save_media, frame_number)
            img_width, img_height = exported_image_size(frame_info,
                                                        image_path)
            payload = {
                "imgHeight": img_height,
                "imgWidth": img_width,
                "objects": objects,
            }
            with open(_safe_join_under(gt_dir, stem + "_gtFine_polygons.json"), "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            if save_media:
                if image_path and os.path.exists(image_path):
                    # leftImg8bit is PNG by specification: transcode for
                    # real instead of copying JPEG bytes under a .png name.
                    copy_image_as(
                        image_path,
                        _safe_join_under(img_dir, stem + "_leftImg8bit.png"))
                    media_copied += 1
                else:
                    note_missing_source_image(
                        self, frame_info, stem + "_leftImg8bit.png")
        with open(_safe_join_under(export_dir, "label_colors.txt"), "w", encoding="utf-8") as fh:
            for name in class_list:
                color = colors.get(name)
                if color:
                    fh.write(f"{name}:{color[0]},{color[1]},{color[2]}\n")
        if options.get("attribute_schemas"):
            note_export_loss(
                self, "Cityscapes",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "Cityscapes")
        flush_missing_source_image_warnings(self, "Cityscapes")
        warn_locked_image_format(self, options, ".png", "Cityscapes",
                                 media_copied)
