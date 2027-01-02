"""KITTI 2D/3D detection and tracking importer & exporter."""

from __future__ import annotations

import math
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annotation_model import (
    cuboid3d_corners, cuboid_center, cuboid_dimensions, cuboid_rotation_y,
)
from .base import (
    resolve_frame_image_path,
    resolve_save_media,
    BaseFormatExporter,
    BaseImporter,
    UniqueNameAllocator,
    copy_image_as,
    finite_float,
    finite_int,
    export_loss_example,
    flush_export_loss_warnings,
    flush_missing_source_image_warnings,
    frame_image_name,
    note_export_loss,
    note_frame_metadata_loss,
    note_missing_source_image,
    note_object_metadata_loss,
    space_delimited_label,
    warn_label_rename_collisions,
    warn_label_whitespace,
    warn_locked_image_format,
    ImportBundle,
    ImportedFrame,
    ImportedObject,
    ImportedSequence,
    natural_key,
)


def _find_label_dir(root: str) -> Tuple[Optional[str], str]:
    for rel in ("label_2", "label_02", "labels", "label"):
        candidate = os.path.join(root, rel)
        if os.path.isdir(candidate):
            return candidate, rel
    # Labels directly in the folder
    if any(name.endswith(".txt") for name in os.listdir(root)) if os.path.isdir(root) else False:
        return root, "."
    return None, ""


def _image_candidates(root: str, stem: str, subdirs: Sequence[str] = ("image_2", "image_02", "images", "image")):
    for sub in subdirs:
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            direct = os.path.join(base, stem + ext)
            if os.path.exists(direct):
                return direct
        for dirpath, _dirs, files in os.walk(base):
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = os.path.join(dirpath, stem + ext)
                if os.path.exists(candidate):
                    return candidate
    return None


def _load_calib_p2(root: str, stem: str) -> Optional[List[float]]:
    candidates = [os.path.join(root, "calib", stem + ".txt"),
                  os.path.join(root, "calib_2", stem + ".txt"),
                  os.path.join(root, "calib", "calib_cam_to_cam.txt")]
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip().startswith("P2:"):
                    values = [float(v) for v in line.split(":", 1)[1].split() if v.strip()]
                    if len(values) >= 12:
                        return values[:12]
    return None


def _project_box(corners3d: Sequence[Sequence[float]], p2: Sequence[float]) -> List[List[float]]:
    projected = []
    for x, y, z in corners3d:
        zz = z if abs(z) > 1e-6 else 1e-6
        u = (p2[0] * x + p2[1] * y + p2[2] * zz + p2[3]) / (p2[8] * x + p2[9] * y + p2[10] * zz + p2[11])
        v = (p2[4] * x + p2[5] * y + p2[6] * zz + p2[7]) / (p2[8] * x + p2[9] * y + p2[10] * zz + p2[11])
        projected.append([round(u, 2), round(v, 2)])
    return projected


def _kitti_corners(location: Sequence[float], dims: Sequence[float], ry: float) -> List[List[float]]:
    x, y, z = float(location[0]), float(location[1]), float(location[2])
    h, w, l = float(dims[0]), float(dims[1]), float(dims[2])
    cos_r, sin_r = math.cos(float(ry)), math.sin(float(ry))
    corners = []
    for dx in (-l / 2.0, l / 2.0):
        for dy in (-h, 0.0):
            for dz in (-w / 2.0, w / 2.0):
                rx = dx * cos_r + dz * sin_r
                rz = -dx * sin_r + dz * cos_r
                corners.append([x + rx, y + dy, z + rz])
    return corners


def _parse_kitti_line(parts: Sequence[str]) -> Optional[Dict[str, Any]]:
    if len(parts) < 15:
        return None
    try:
        return {
            "type": parts[0],
            "truncated": float(parts[1]),
            "occluded": int(float(parts[2])),
            "alpha": float(parts[3]),
            "bbox": [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])],
            "dimensions": [float(parts[8]), float(parts[9]), float(parts[10])],  # h,w,l
            "location": [float(parts[11]), float(parts[12]), float(parts[13])],
            "rotation_y": float(parts[14]),
            "score": float(parts[15]) if len(parts) > 15 and parts[15] not in ("", "-1") else None,
        }
    except (TypeError, ValueError):
        return None


class KittiImporter(BaseImporter):
    key = "kitti_2d"
    display_name = "KITTI 2D Detection (label_2)"
    extensions = [".txt"]
    media = "both"
    description = "KITTI object detection labels and image_2 frames; 3D fields preserved as attributes."
    mode = "2d"

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        root = path if os.path.isdir(path) else os.path.dirname(path)
        label_dir, label_name = _find_label_dir(root)
        if label_dir is None:
            label_dir = root
        label_files = []
        for dirpath, _dirs, files in os.walk(label_dir):
            for name in files:
                if name.lower().endswith(".txt") and name.lower() not in ("classes.txt", "readme.txt"):
                    label_files.append(os.path.join(dirpath, name))
        label_files.sort(key=lambda p: natural_key(os.path.relpath(p, label_dir)))
        if not label_files:
            raise ValueError(f"No KITTI label_2 .txt files found under {root}")
        frames: List[ImportedFrame] = []
        classes = set()
        is_3d = self.mode == "3d"
        for index, label_path in enumerate(label_files):
            stem = os.path.splitext(os.path.basename(label_path))[0]
            try:
                frame_number = int(stem)
            except ValueError:
                frame_number = index
            image_path = _image_candidates(root, stem)
            frame = ImportedFrame(frame_number=frame_number, image_path=image_path)
            p2 = _load_calib_p2(root, stem) if is_3d else None
            with open(label_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    parsed = _parse_kitti_line(parts)
                    if not parsed:
                        continue
                    label = parsed["type"]
                    if label.lower() in ("dontcare", "misc", "void"):
                        continue
                    classes.add(label)
                    h, w, l = parsed["dimensions"]
                    location = parsed["location"]
                    ry = parsed["rotation_y"]
                    base_attrs = {
                        "truncated": parsed["truncated"],
                        "occlusion": parsed["occluded"],
                        "alpha": parsed["alpha"],
                        "kitti_type": label,
                        "dimensions_hwl": parsed["dimensions"],
                        "location_xyz": location,
                        "rotation_y": ry,
                    }
                    if is_3d:
                        points = []
                        if p2:
                            points = _project_box(_kitti_corners(location, [h, w, l], ry), p2)
                        obj = ImportedObject(
                            type="cuboid", label=label, bbox=parsed["bbox"],
                            points=points,
                            cuboid={
                                "center": location,
                                "dimensions": [l, w, h],
                                "rotation_y": ry,
                                "calib": {"P2": p2} if p2 else {},
                                "coordinate_system": "camera",
                            },
                            attributes=base_attrs,
                            score=parsed["score"],
                            occluded=parsed["occluded"] > 0,
                        )
                    else:
                        obj = ImportedObject(
                            type="bbox", label=label, bbox=parsed["bbox"],
                            attributes=base_attrs, score=parsed["score"],
                            occluded=parsed["occluded"] > 0,
                        )
                    frame.objects.append(obj)
            frames.append(frame)
        frames.sort(key=lambda f: f.frame_number)
        class_list = sorted(classes)
        sequence = ImportedSequence(
            name=options.get("name") or os.path.basename(os.path.abspath(root)),
            frames=frames,
            width=next((_img_size(f.image_path)[0] for f in frames if f.image_path), 0),
            height=next((_img_size(f.image_path)[1] for f in frames if f.image_path), 0),
            annotation_type="mixed" if is_3d else "detection",
            labels=class_list,
        )
        return ImportBundle(
            format_key=self.key, sequences=[sequence], classes=class_list,
            metadata={"label_dir": label_dir, "label_name": label_name,
                      "mode": self.mode, "frame_count": len(frames)},
        )


class Kitti3DImporter(KittiImporter):
    key = "kitti_3d"
    display_name = "KITTI 3D Detection (label_2 + calib)"
    mode = "3d"


class KittiTrackingImporter(BaseImporter):
    key = "kitti_tracking"
    display_name = "KITTI Tracking (label_02 / image_02)"
    extensions = [".txt"]
    media = "both"
    description = "KITTI multi-object tracking sequences with track ids and 3D boxes."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        root = path if os.path.isdir(path) else os.path.dirname(path)
        label_root = None
        for rel in ("label_02", "label_2", "labels", "label"):
            if os.path.isdir(os.path.join(root, rel)):
                label_root = os.path.join(root, rel)
                break
        if label_root is None:
            label_root = root
        sequences = []
        all_classes = set()
        for dirpath, _dirs, files in os.walk(label_root):
            for name in sorted(files, key=natural_key):
                if not name.endswith(".txt"):
                    continue
                sequence_name = os.path.splitext(name)[0]
                frames: Dict[int, ImportedFrame] = {}
                with open(os.path.join(dirpath, name), "r", encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.strip().split()
                        if len(parts) < 17:
                            continue
                        try:
                            frame_number = int(parts[0])
                            track_id = int(parts[1])
                            label = parts[2]
                            bbox = [float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])]
                            dims = [float(parts[10]), float(parts[11]), float(parts[12])]
                            location = [float(parts[13]), float(parts[14]), float(parts[15])]
                            ry = float(parts[16])
                        except (TypeError, ValueError):
                            continue
                        if label.lower() in ("dontcare", "misc"):
                            continue
                        all_classes.add(label)
                        frame = frames.setdefault(frame_number, ImportedFrame(frame_number=frame_number))
                        frame.objects.append(ImportedObject(
                            type="cuboid", label=label, bbox=bbox,
                            cuboid={"center": location, "dimensions": [dims[2], dims[1], dims[0]],
                                    "rotation_y": ry, "coordinate_system": "camera"},
                            attributes={"kitti_type": label, "dimensions_hwl": [dims[0], dims[1], dims[2]],
                                        "truncated": float(parts[3]) if len(parts) > 3 else 0.0,
                                        "occlusion": int(float(parts[4])) if len(parts) > 4 else 0},
                            track_id=track_id,
                            occluded=(int(float(parts[4])) > 0) if len(parts) > 4 else False,
                        ))
                if not frames:
                    continue
                for number in range(max(frames) + 1):
                    frames.setdefault(number, ImportedFrame(frame_number=number))
                image_paths = []
                for sub in ("image_02", "image_2", "images"):
                    base = os.path.join(root, sub, sequence_name)
                    if os.path.isdir(base):
                        image_paths = sorted(
                            [os.path.join(base, f) for f in os.listdir(base) if f.lower().endswith((".png", ".jpg"))],
                            key=natural_key)
                        break
                for i, ipath in enumerate(image_paths):
                    frames.setdefault(i, ImportedFrame(frame_number=i)).image_path = ipath
                width, height = _img_size(image_paths[0]) if image_paths else (0, 0)
                sequences.append(ImportedSequence(
                    name=sequence_name, frames=[frames[k] for k in sorted(frames)],
                    width=width, height=height, annotation_type="mixed",
                    labels=sorted({o.label for f in frames.values() for o in f.objects}),
                ))
        if not sequences:
            raise ValueError(f"No KITTI tracking labels found under {root}")
        class_list = sorted(all_classes)
        return ImportBundle(
            format_key=self.key, sequences=sequences, classes=class_list,
            metadata={"label_root": label_root, "sequence_count": len(sequences)},
        )


def _img_size(path: Optional[str]) -> Tuple[int, int]:
    if not path or not os.path.exists(path):
        return 0, 0
    try:
        import cv2
        img = cv2.imread(path)
        if img is not None:
            return int(img.shape[1]), int(img.shape[0])
    except Exception:
        pass
    return 0, 0


_KITTI_KEPT_ATTRS = ("truncated", "occlusion", "alpha", "rotation_y",
                     "location_xyz", "dimensions_hwl")


def _note_kitti_degradation(exporter, obj, frame_number, mode,
                            class_list) -> None:
    example = export_loss_example(obj, frame_number)
    if class_list and obj.label not in class_list:
        note_export_loss(
            exporter, "KITTI",
            "exported object label not in the class list "
            "(not declared in classes.txt)",
            obj_type=obj.type, example=example)
    if mode == "3d" and obj.type != "cuboid":
        note_export_loss(
            exporter, "KITTI",
            "exported zero 3D dimensions/location for a "
            "non-cuboid object (geometry reduced to its bbox)",
            obj_type=obj.type, example=example)
    elif obj.type != "bbox" and not (mode == "3d"
                                     and obj.type == "cuboid"):
        note_export_loss(
            exporter, "KITTI",
            "reduced object geometry to its bounding box",
            obj_type=obj.type, example=example)
    if mode != "3d" and obj.type == "cuboid" and obj.cuboid and any(
            obj.cuboid.get(k) is not None for k in
            ("center", "location", "dimensions", "scale", "size",
             "rotation", "rotation_y")):
        note_export_loss(
            exporter, "KITTI",
            "dropped 3D cuboid data in 2D mode; "
            "only the bounding box exported",
            obj_type=obj.type, example=example)
    if obj.holes:
        note_export_loss(exporter, "KITTI", "dropped polygon holes",
                         obj_type=obj.type, example=example)
    cuboid_ry = bool(obj.cuboid and (
        obj.cuboid.get("rotation_y") is not None
        or obj.cuboid.get("rotation") is not None))
    if obj.rotation and not cuboid_ry and not (
            obj.attributes or {}).get("rotation_y"):
        note_export_loss(exporter, "KITTI", "dropped rotation",
                         obj_type=obj.type, example=example)
    if obj.type == "keypoint" and obj.keypoints and any(
            isinstance(kp, dict) and (kp.get("name") or "v" in kp)
            for kp in obj.keypoints):
        note_export_loss(
            exporter, "KITTI",
            "dropped keypoint names and visibility (v)",
            obj_type=obj.type, example=example)
    extra_attrs = [n for n in (obj.attributes or {})
                   if n not in _KITTI_KEPT_ATTRS]
    if extra_attrs:
        note_export_loss(
            exporter, "KITTI",
            "dropped object attributes (only truncated/occlusion/"
            "alpha/rotation_y/location/dimensions are kept)",
            obj_type=obj.type,
            example=export_loss_example(
                obj, frame_number,
                "fields=" + ",".join(extra_attrs)))
    note_object_metadata_loss(
        exporter, "KITTI", obj,
        preserved=("attributes", "occluded"),
        frame_number=frame_number)


class KittiExporter(BaseFormatExporter):
    key = "kitti_2d"
    display_name = "KITTI 2D Detection (label_2 + image_2)"
    media = "images"
    mode = "2d"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        from annotation_model import AnnotationData
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        allocator = UniqueNameAllocator()
        media_copied = 0
        label_dir = os.path.join(export_dir, "label_2")
        image_dir = os.path.join(export_dir, "image_2")
        os.makedirs(label_dir, exist_ok=True)
        save_media = resolve_save_media(options)
        if save_media:
            os.makedirs(image_dir, exist_ok=True)
        max_frame = 0
        label_pairs = []
        for idx, frame_info in enumerate(frames_data):
            frame_number = int(frame_info.get("frame_number", idx))
            max_frame = max(max_frame, idx if multi else frame_number)
            stem, _filename = frame_image_name(
                allocator, frame_info, idx, multi_video=multi,
                save_media=save_media, options=options,
                locked_ext=".png", prefix="")
            lines = []
            ann = frame_info.get("annotations")
            if isinstance(ann, dict):
                ann = AnnotationData.from_dict(ann)
            if isinstance(ann, AnnotationData):
                if ann.classifications:
                    note_export_loss(
                        self, "KITTI", "dropped frame classifications",
                        example=export_loss_example(
                            None, frame_number,
                            "labels=" + ",".join(ann.classifications)))
                note_frame_metadata_loss(
                    self, "KITTI", ann, frame_number,
                    preserved=("classifications",))
                for obj in ann.sorted_objects():
                    safe_label, label_changed = space_delimited_label(obj.label)
                    label_pairs.append((obj.label, safe_label))
                    if label_changed:
                        warn_label_whitespace(self, obj.label, safe_label,
                                              "KITTI")
                    line = _object_to_kitti_line(obj, self.mode, self)
                    if line:
                        _note_kitti_degradation(
                            self, obj, frame_number, self.mode,
                            class_list)
                        lines.append(line)
                    else:
                        # Never drop silently (e.g. cuboid with unknown
                        # dimensions and no bbox/points to export).
                        # Aggregated by (reason, type): 100 dropped
                        # objects are one warning, not 100.
                        supported = obj.type in (
                            "bbox", "polygon", "polyline", "points",
                            "ellipse", "cuboid", "obb", "keypoint")
                        note_export_loss(
                            self, "KITTI",
                            "dropped object with empty or invalid "
                            "geometry (no usable bbox/geometry)"
                            if supported else
                            "dropped unsupported object type",
                            obj_type=obj.type,
                            example=export_loss_example(
                                obj, frame_number))
            with open(os.path.join(label_dir, f"{stem}.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines))
            if save_media:
                image_path = resolve_frame_image_path(frame_info, save_media, frame_number)
                if image_path and os.path.exists(image_path):
                    # KITTI image_2 is PNG by specification: transcode for
                    # real instead of dropping JPEG bytes into image_2.
                    copy_image_as(image_path,
                                  os.path.join(image_dir, f"{stem}.png"))
                    media_copied += 1
                else:
                    note_missing_source_image(self, frame_info,
                                              f"image_2/{stem}.png")
        safe_classes = []
        for name in class_list:
            safe_name, name_changed = space_delimited_label(name)
            label_pairs.append((name, safe_name))
            if name_changed:
                warn_label_whitespace(self, name, safe_name, "KITTI")
            safe_classes.append(safe_name)
        warn_label_rename_collisions(self, label_pairs, "KITTI")
        with open(os.path.join(export_dir, "classes.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(safe_classes))
        if options.get("attribute_schemas"):
            note_export_loss(
                self, "KITTI",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "KITTI")
        flush_missing_source_image_warnings(self, "KITTI")
        warn_locked_image_format(self, options, ".png", "KITTI", media_copied)


class Kitti3DExporter(KittiExporter):
    key = "kitti_3d"
    display_name = "KITTI 3D Detection (label_2 3D boxes + calib)"
    mode = "3d"


def _object_to_kitti_line(obj, mode: str, exporter=None) -> Optional[str]:
    bbox = obj.get_bbox()
    if not bbox or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        attrs = obj.attributes or {}
        # Numeric attributes may carry inf/nan (float or string form):
        # fall back to the field defaults with a warning instead of
        # dropping the whole object or crashing on int(inf).
        trunc = finite_float(attrs.get("truncated") or 0.0, 0.0,
                             exporter, "truncated", "KITTI")
        occ = finite_int(
            attrs.get("occlusion", 1 if obj.occluded else 0) or 0,
            1 if obj.occluded else 0, exporter, "occlusion", "KITTI")
        alpha = finite_float(attrs.get("alpha"), -10.0,
                             exporter, "alpha", "KITTI")
        cuboid = obj.cuboid or {}
        ry = cuboid_rotation_y(cuboid)
        if ry is None:
            ry = finite_float(attrs.get("rotation_y"), 0.0,
                              exporter, "rotation_y", "KITTI")
            if cuboid.get("rotation_y") is not None \
                    and attrs.get("rotation_y") is None:
                finite_float(cuboid.get("rotation_y"), 0.0,
                             exporter, "rotation_y", "KITTI")
        if mode == "3d" and obj.type == "cuboid":
            # Canonical center/dimensions, honoring the location /
            # scale / size aliases; a malformed center (missing dict
            # key, short list, None) drops with a warning upstream
            # instead of crashing or exporting a fabricated origin.
            loc = cuboid_center(cuboid)
            if loc is None and attrs.get("location_xyz") is not None:
                loc = cuboid_center({"center": attrs["location_xyz"]})
            if loc is None:
                if any(cuboid.get(k) is not None
                       for k in ("center", "location")) \
                        or attrs.get("location_xyz") is not None:
                    return None
                loc = [0.0, 0.0, 0.0]
            dims = cuboid_dimensions(cuboid)
            if dims is not None and all(math.isfinite(v) for v in dims):
                l, w, h = dims
            elif isinstance(attrs.get("dimensions_hwl"), (list, tuple)) \
                    and len(attrs["dimensions_hwl"]) >= 3:
                h, w, l = (
                    finite_float(attrs["dimensions_hwl"][i], 0.0,
                                 exporter, "dimensions_hwl", "KITTI")
                    for i in range(3))
            else:
                if dims is not None or attrs.get("dimensions_hwl"):
                    finite_float(float("inf"), 0.0, exporter,
                                 "dimensions", "KITTI")
                h, w, l = 0.0, 0.0, 0.0
            x, y, z = loc
            if not all(math.isfinite(v) for v in (h, w, l, x, y, z)):
                return None
            return (f"{space_delimited_label(obj.label)[0]} {trunc:.2f} {occ} {alpha:.2f} "
                    f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                    f"{h:.2f} {w:.2f} {l:.2f} {x:.2f} {y:.2f} {z:.2f} {ry:.2f}")
        return (f"{space_delimited_label(obj.label)[0]} {trunc:.2f} {occ} {alpha:.2f} "
                f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} 0.00 0.00 0.00 0.00 0.00 0.00 0.00")
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        return None
