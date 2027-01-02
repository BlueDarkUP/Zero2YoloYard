"""Datumaro bridge — the same format layer CVAT uses for industrial formats.

Z2YY keeps a native CVAT XML/JSON implementation (for ellipse/cuboid/rotation
and full attribute fidelity) and delegates the long tail of 40+ industry
formats to Datumaro, converting to/from the Z2YY annotation model.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from annotation_model import (
    AnnotationData,
    AnnotationObject,
    cuboid_center,
    cuboid_dimensions,
    ellipse_from_points,
    ellipse_to_polygon,
)

from .base import (
    resolve_frame_image_path,
    resolve_save_media,
    BaseFormatExporter,
    BaseImporter,
    ImportBundle,
    ImportedFrame,
    ImportedObject,
    ImportedSequence,
    UniqueNameAllocator,
    clean_numeric_attributes,
    copy_image_as,
    exif_orientation,
    exported_image_size,
    finite_float,
    export_loss_example,
    finite_int,
    flush_export_loss_warnings,
    guess_annotation_type,
    image_size,
    natural_key,
    note_export_loss,
    note_frame_metadata_loss,
    note_object_metadata_loss,
    parse_bool_option,
    space_delimited_label,
    warn_datumaro_image_format,
    warn_label_rename_collisions,
    warn_label_whitespace,
)

try:
    import datumaro as dm
    from datumaro.components.annotation import (
        AnnotationType,
        Bbox,
        Caption,
        Cuboid2D,
        Cuboid3d,
        Ellipse,
        Label,
        LabelCategories,
        Mask,
        Points,
        Polygon,
        PolyLine,
        RotatedBbox,
    )
    from datumaro.components.dataset import Dataset
    from datumaro.components.media import Image, PointCloud
    DATUMARO_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    DATUMARO_AVAILABLE = False
    _DATUMARO_IMPORT_ERROR = exc


def _ensure_datumaro_image_backend():
    """Ensure Datumaro's IMAGE_BACKEND ContextVar is initialized in the current thread."""
    try:
        from datumaro.util.image import IMAGE_BACKEND, ImageBackend
        try:
            IMAGE_BACKEND.get()
        except LookupError:
            try:
                import cv2  # noqa: F401
                IMAGE_BACKEND.set(ImageBackend.cv2)
            except Exception:
                IMAGE_BACKEND.set(ImageBackend.PIL)
    except Exception:
        pass


def _require_datumaro():
    if not DATUMARO_AVAILABLE:
        raise RuntimeError(f"Datumaro is not available: {_DATUMARO_IMPORT_ERROR}")
    _ensure_datumaro_image_backend()


def _label_name(label_cat, label_id) -> str:
    if label_id is None:
        return ""
    try:
        return label_cat[label_id].name
    except Exception:
        return str(label_id)


def _flat(points) -> List[float]:
    result = []
    for p in points or []:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            result.extend([float(p[0]), float(p[1])])
        else:
            result.append(float(p))
    return result


def _point_pairs(points) -> List[List[float]]:
    flat = _flat(points)
    return [[round(flat[i], 2), round(flat[i + 1], 2)] for i in range(0, len(flat) - 1, 2)]


def _mask_to_polygon(ann):
    try:
        from annotation_model import mask_to_polygon_and_holes
        image = ann.image
        mask = image if isinstance(image, np.ndarray) else np.array(image)
        poly, holes = mask_to_polygon_and_holes(mask)
        if len(poly) >= 3:
            return poly, holes
    except Exception:
        pass
    return [], []


def datumaro_annotation_to_object(ann, label_cat) -> Optional[ImportedObject]:
    """Convert one Datumaro annotation into a Z2YY ImportedObject."""
    label = _label_name(label_cat, getattr(ann, "label", None))
    attrs = dict(getattr(ann, "attributes", {}) or {})
    z_order = int(getattr(ann, "z_order", 0) or 0)
    group = int(getattr(ann, "group", 0) or 0)
    occluded = bool(attrs.pop("occluded", False))
    outside = bool(attrs.pop("outside", False))
    track_id = attrs.pop("track_id", None)
    rotation = float(attrs.pop("rotation", 0.0) or 0.0)
    score = attrs.pop("score", None)

    if isinstance(ann, Bbox):
        x, y, w, h = float(ann.x), float(ann.y), float(ann.w), float(ann.h)
        return ImportedObject(type="bbox", label=label, bbox=[x, y, x + w, y + h],
                              attributes=attrs, z_order=z_order, occluded=occluded,
                              outside=outside, group=group, track_id=track_id,
                              rotation=rotation, score=score)
    if isinstance(ann, RotatedBbox):
        cx, cy, w, h, r = float(ann.cx), float(ann.cy), float(ann.w), float(ann.h), float(ann.r)
        import math
        theta = math.radians(r)
        ex, ey = w / 2.0, h / 2.0
        corners = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            dx, dy = sx * ex, sy * ey
            corners.append([round(cx + dx * math.cos(theta) - dy * math.sin(theta), 2),
                            round(cy + dx * math.sin(theta) + dy * math.cos(theta), 2)])
        return ImportedObject(type="obb", label=label, points=corners,
                              attributes=attrs, z_order=z_order, occluded=occluded,
                              outside=outside, group=group, track_id=track_id,
                              rotation=r, score=score)
    if isinstance(ann, Polygon):
        points = _point_pairs(ann.points)
        return ImportedObject(type="polygon", label=label, points=points,
                              attributes=attrs, z_order=z_order, occluded=occluded,
                              outside=outside, group=group, track_id=track_id, score=score)
    if isinstance(ann, PolyLine):
        return ImportedObject(type="polyline", label=label, points=_point_pairs(ann.points),
                              attributes=attrs, z_order=z_order, occluded=occluded,
                              outside=outside, group=group, track_id=track_id, score=score)
    if isinstance(ann, Points):
        return ImportedObject(type="points", label=label, points=_point_pairs(ann.points),
                              attributes=attrs, z_order=z_order, occluded=occluded,
                              outside=outside, group=group, track_id=track_id, score=score)
    if isinstance(ann, Ellipse):
        x1, y1, x2, y2 = float(ann.x1), float(ann.y1), float(ann.x2), float(ann.y2)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = abs(x2 - x1) / 2.0, abs(y2 - y1) / 2.0
        return ImportedObject(type="ellipse", label=label,
                              ellipse=ellipse_from_points(cx, cy, rx, ry, rotation),
                              points=[[round(cx, 2), round(cy, 2)]],
                              attributes=attrs, z_order=z_order, occluded=occluded,
                              outside=outside, group=group, track_id=track_id,
                              rotation=rotation, score=score)
    if isinstance(ann, Cuboid3d):
        position = list(getattr(ann, "position", []) or [])
        scale = list(getattr(ann, "scale", []) or [1, 1, 1])
        rot = list(getattr(ann, "rotation", [0, 0, 0]) or [0, 0, 0])
        ry = float(rot[1]) if len(rot) > 1 else 0.0
        return ImportedObject(type="cuboid", label=label,
                              cuboid={
                                  "center": position,
                                  "dimensions": scale,
                                  "rotation": rot,
                                  "rotation_y": ry,
                              },
                              attributes=attrs, z_order=z_order, occluded=occluded,
                              outside=outside, group=group, track_id=track_id,
                              rotation=ry, score=score)
    if isinstance(ann, Cuboid2D):
        pts = [[float(p[0]), float(p[1])] for p in ann.points]
        return ImportedObject(type="cuboid", label=label, points=pts,
                              cuboid={"points": pts}, attributes=attrs,
                              z_order=z_order, occluded=occluded, outside=outside,
                              group=group, track_id=track_id, score=score)
    if isinstance(ann, Mask):
        poly, holes = _mask_to_polygon(ann)
        if poly:
            return ImportedObject(type="polygon", label=label, points=poly, holes=holes,
                                  attributes=attrs, z_order=z_order, occluded=occluded,
                                  outside=outside, group=group, track_id=track_id, score=score)
        return None
    if isinstance(ann, (Label, Caption)):
        return None
    return None


class DatumaroImporter(BaseImporter):
    """Generic importer backed by a Datumaro extractor."""

    def __init__(self, key: str, display_name: str, datumaro_key: str,
                 *, extensions: Optional[List[str]] = None,
                 media: str = "both", description: str = "",
                 importer_options: Optional[Dict[str, Any]] = None,
                 frame_offset: Optional[int] = None, labels: Optional[List[str]] = None):
        self.key = key
        self.display_name = display_name
        self.datumaro_key = datumaro_key
        self.extensions = extensions or []
        self.media = media
        self.description = description
        self.importer_options = importer_options or {}
        self.frame_offset = frame_offset
        self.labels = labels or []

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        _require_datumaro()
        options = options or {}
        importer_opts = dict(self.importer_options)
        importer_opts.update(options.get("datumaro_options", {}) or {})
        dataset = Dataset.import_from(path, self.datumaro_key, **importer_opts)
        label_cat = dataset.categories().get(AnnotationType.label)
        class_names = [c.name for c in label_cat] if label_cat is not None else list(self.labels)
        if self.labels and not class_names:
            class_names = list(self.labels)

        warnings: List[str] = []
        items = list(dataset)
        # Numeric item ids are frame numbers in video-oriented formats.
        numeric_items = []
        numeric_ids = []
        for item in items:
            try:
                numeric_items.append((int(str(item.id).split(':')[-1]), item))
                numeric_ids.append(int(str(item.id).split(':')[-1]))
            except (TypeError, ValueError):
                numeric_items = []
                numeric_ids = []
                break
        if numeric_items:
            numeric_items.sort(key=lambda pair: pair[0])
            items = [item for _num, item in numeric_items]
            numeric_ids = [num for num, _item in numeric_items]
        all_objects: List[ImportedObject] = []
        frames: List[ImportedFrame] = []
        video_path = None
        for order, item in enumerate(items):
            if numeric_ids:
                frame_number = numeric_ids[order]
            else:
                frame_number = order
            if self.frame_offset is not None:
                frame_number += int(self.frame_offset)
            objects = []
            classifications = []
            for ann in item.annotations:
                obj = datumaro_annotation_to_object(ann, label_cat)
                if obj is not None:
                    objects.append(obj)
                    all_objects.append(obj)
                elif isinstance(ann, Caption):
                    text = getattr(ann, "caption", None) or getattr(ann, "text", None)
                    if text:
                        classifications.append(str(text))
                elif isinstance(ann, Label) and getattr(ann, "label", None) is not None:
                    cls = _label_name(label_cat, ann.label)
                    if cls:
                        classifications.append(cls)
            image_path = None
            image_bytes = None
            point_cloud_path = None
            media = item.media
            if media is not None:
                if isinstance(media, PointCloud):
                    point_cloud_path = getattr(media, "path", None)
                else:
                    image_path = getattr(media, "path", None)
                    if image_path is None:
                        if hasattr(media, "video") and getattr(media, "video", None) is not None:
                            video_path = getattr(media.video, "path", None)
                        else:
                            try:
                                image_bytes = media.bytes()
                            except Exception:
                                image_bytes = None
            width, height = image_size(image_path) if image_path else (0, 0)
            frames.append(ImportedFrame(
                frame_number=frame_number, objects=objects,
                classifications=classifications, image_path=image_path,
                image_bytes=image_bytes, width=width, height=height,
                point_cloud_path=point_cloud_path,
            ))
        frames.sort(key=lambda f: f.frame_number)
        annotation_type = guess_annotation_type(all_objects)
        sequence = ImportedSequence(
            name=os.path.basename(os.path.abspath(path)) or self.key,
            frames=frames,
            video_path=video_path,
            width=frames[0].width if frames else 0,
            height=frames[0].height if frames else 0,
            annotation_type=annotation_type,
            labels=class_names,
        )
        if not class_names:
            class_names = sorted(
                {o.label for o in all_objects if o.label}
                | {c for f in frames for c in f.classifications if c}
            )
        return ImportBundle(
            format_key=self.key,
            sequences=[sequence],
            classes=class_names,
            warnings=warnings,
            metadata={"datumaro_format": self.datumaro_key, "item_count": len(items)},
        )


def _category_attributes(frames_data: Sequence[Dict[str, Any]],
                         class_list: Sequence[str],
                         schemas: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Dict[str, set]:
    attrs: Dict[str, set] = {name: set() for name in class_list}
    attrs.setdefault("__global__", set())
    for name, specs in (schemas or {}).items():
        attrs.setdefault(name, set())
        for spec in specs:
            if spec.get("name"):
                attrs[name].add(spec["name"])
    for frame in frames_data:
        ann = frame.get("annotations")
        if isinstance(ann, dict):
            ann = AnnotationData.from_dict(ann)
        if not isinstance(ann, AnnotationData):
            continue
        for obj in ann.objects:
            if obj.label in attrs:
                attrs[obj.label].update(obj.attributes.keys())
                if obj.occluded:
                    attrs[obj.label].add("occluded")
                if obj.outside:
                    attrs[obj.label].add("outside")
                if obj.track_id is not None:
                    attrs[obj.label].add("track_id")
    return attrs


def _note_datumaro_degradation(exporter, format_name, obj,
                               convert_rotated_to_polygon=False) -> None:
    """Degradations of a successfully converted general-mode object.

    Only called on the conversion path; whole-object drops are noted
    by the caller, which knows whether the type is unsupported or the
    geometry is empty/invalid.
    """
    example = export_loss_example(obj)
    has_geometry = bool(
        (obj.type == "bbox" and obj.bbox)
        or (obj.type in ("polygon", "polyline", "points") and obj.points)
        or (obj.type == "ellipse" and obj.ellipse)
        or (obj.type == "keypoint" and obj.keypoints)
        or (obj.type == "obb" and (
            (obj.points and len(obj.points) >= 4)
            or (isinstance(obj.obb, dict) and (
                obj.obb.get("corners")
                or all(k in obj.obb for k in ("cx", "cy", "w", "h"))))))
        or (obj.type == "cuboid" and (
            (obj.points and len(obj.points) >= 8)
            or (obj.cuboid and cuboid_center(obj.cuboid) is not None))))
    if not has_geometry:
        return
    if obj.type == "keypoint" and any(
            isinstance(kp, dict) and (kp.get("name") or "v" in kp)
            for kp in obj.keypoints or []):
        note_export_loss(
            exporter, format_name,
            "degraded keypoint object to points; "
            "keypoint names and visibility (v) dropped",
            obj_type=obj.type, example=example)
    if obj.holes:
        note_export_loss(
            exporter, format_name,
            "joined polygon holes into the outer ring "
            "via a keyhole seam (hole topology degraded)",
            obj_type=obj.type, example=example)
    if obj.rotation and obj.type not in ("ellipse", "obb"):
        note_export_loss(exporter, format_name, "dropped rotation",
                         obj_type=obj.type, example=example)
    if obj.type == "polygon" and obj.points and len(obj.points) < 3:
        note_export_loss(
            exporter, format_name,
            "exported object with insufficient points for its type",
            obj_type=obj.type, example=example)
    if obj.type == "cuboid" and obj.points and len(obj.points) > 8:
        note_export_loss(
            exporter, format_name,
            "truncated cuboid points to the first 8 corners",
            obj_type=obj.type, example=example)
    if obj.type == "cuboid" and obj.points and len(obj.points) >= 8 \
            and obj.cuboid and any(
                obj.cuboid.get(k) is not None for k in
                ("center", "location", "dimensions", "scale", "size",
                 "rotation", "rotation_y")):
        note_export_loss(
            exporter, format_name,
            "dropped 3D cuboid data (center/dimensions/rotation); "
            "only projected points exported",
            obj_type=obj.type, example=example)
    if obj.type == "cuboid" and not (
            obj.points and len(obj.points) >= 8) and obj.cuboid and (
            obj.cuboid.get("rotation") is not None
            or obj.cuboid.get("rotation_y") is not None):
        note_export_loss(
            exporter, format_name,
            "dropped cuboid rotation (only center/dimensions exported)",
            obj_type=obj.type, example=example)
    if obj.type == "obb" and obj.points and len(obj.points) > 4:
        note_export_loss(
            exporter, format_name,
            "truncated obb points to the first 4 corners",
            obj_type=obj.type, example=example)
    note_object_metadata_loss(
        exporter, format_name, obj,
        preserved=("attributes", "z_order", "occluded", "outside",
                   "group", "track_id"))


def annotation_object_to_datumaro(obj: AnnotationObject, label_id: int,
                                  annotation_type: str = "detection",
                                  convert_rotated_to_polygon: bool = False,
                                  exporter=None, format_name: str = "Datumaro"):
    attrs = clean_numeric_attributes(obj.attributes, exporter, format_name)
    if obj.occluded:
        attrs["occluded"] = True
    if obj.outside:
        attrs["outside"] = True
    if obj.track_id is not None:
        track_id = obj.track_id
        if isinstance(track_id, float):
            import math
            if not math.isfinite(track_id):
                finite_float(track_id, 0.0, exporter, "track_id",
                             format_name)
                track_id = None
        if track_id is not None:
            attrs["track_id"] = track_id
    common = dict(label=label_id, attributes=attrs,
                  group=finite_int(obj.group or 0, 0, exporter, "group",
                                   format_name),
                  z_order=finite_int(obj.z_order or 0, 0, exporter,
                                     "z_order", format_name))
    if exporter is not None:
        _note_datumaro_degradation(exporter, format_name, obj,
                                   convert_rotated_to_polygon)
    if obj.type == "bbox" and obj.bbox:
        x1, y1, x2, y2 = obj.bbox
        return Bbox(float(x1), float(y1), float(x2) - float(x1), float(y2) - float(y1), **common)
    if obj.type == "polygon" and obj.points:
        return Polygon(_flat(obj.get_effective_polygon()), **common)
    if obj.type == "polyline" and obj.points:
        return PolyLine(_flat(obj.points), **common)
    if obj.type == "points" and obj.points:
        return Points(_flat(obj.points), **common)
    if obj.type == "ellipse" and obj.ellipse:
        cx = float(obj.ellipse.get("cx", 0)); cy = float(obj.ellipse.get("cy", 0))
        rx = float(obj.ellipse.get("rx", 0)); ry = float(obj.ellipse.get("ry", 0))
        if obj.ellipse.get("rotation"):
            attrs["rotation"] = finite_float(
                obj.ellipse["rotation"], 0.0, exporter, "rotation",
                format_name)
        return Ellipse(cx - rx, cy - ry, cx + rx, cy + ry, **common)
    if obj.type == "obb":
        import math
        def _valid_pts_4(raw_pts):
            if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 4:
                return None
            out = []
            for p in raw_pts[:4]:
                if not isinstance(p, (list, tuple)) or len(p) < 2:
                    return None
                try:
                    x, y = float(p[0]), float(p[1])
                except (TypeError, ValueError):
                    return None
                if not (math.isfinite(x) and math.isfinite(y)):
                    return None
                out.append([x, y])
            return out

        obb_points = _valid_pts_4(obj.points) if obj.points else None
        if (
            not obb_points
            and isinstance(getattr(obj, "obb", None), dict)
            and "corners" in obj.obb
        ):
            obb_points = _valid_pts_4(obj.obb.get("corners"))
        if (
            not obb_points
            and isinstance(getattr(obj, "obb", None), dict)
            and all(k in obj.obb for k in ("cx", "cy", "w", "h"))
        ):
            import cv2
            try:
                rect = (
                    (float(obj.obb["cx"]), float(obj.obb["cy"])),
                    (float(obj.obb["w"]), float(obj.obb["h"])),
                    float(obj.obb.get("angle_deg", obj.angle_deg or 0.0)),
                )
                if not all(math.isfinite(v) for v in (rect[0][0], rect[0][1], rect[1][0], rect[1][1], rect[2])):
                    return None
                box_pts = cv2.boxPoints(rect)
                obb_points = [[float(p[0]), float(p[1])] for p in box_pts]
            except (TypeError, ValueError):
                return None
        if not obb_points or len(obb_points) < 4:
            return None
        pts = obb_points[:4]
        obb_meta = obj.obb if isinstance(obj.obb, dict) else {}
        if obb_meta.get("cx") is not None and obb_meta.get("cy") is not None:
            cx, cy = float(obb_meta["cx"]), float(obb_meta["cy"])
        else:
            cx = sum(float(p[0]) for p in pts) / 4.0
            cy = sum(float(p[1]) for p in pts) / 4.0
        has_explicit_angle = (
            (obj.angle_deg is not None)
            or ("angle_deg" in obb_meta)
            or (obj.rotation is not None and abs(float(obj.rotation)) > 1e-6)
        )
        explicit_angle = obj.angle_deg if obj.angle_deg is not None else obb_meta.get("angle_deg", obj.rotation)
        e0x, e0y = float(pts[1][0]) - float(pts[0][0]), float(pts[1][1]) - float(pts[0][1])
        e1x, e1y = float(pts[2][0]) - float(pts[1][0]), float(pts[2][1]) - float(pts[1][1])
        len0 = math.hypot(e0x, e0y)
        len1 = math.hypot(e1x, e1y)
        if obb_meta.get("w") is not None and obb_meta.get("h") is not None:
            w, h = float(obb_meta["w"]), float(obb_meta["h"])
            r = float(explicit_angle or 0.0)
        elif has_explicit_angle and explicit_angle is not None:
            r = float(explicit_angle)
            rad = math.radians(r)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            align0 = abs(e0x * cos_r + e0y * sin_r) / max(len0, 1e-9)
            align1 = abs(e1x * cos_r + e1y * sin_r) / max(len1, 1e-9)
            if max(align0, align1) >= 0.985:
                if align1 > align0:
                    w, h = len1, len0
                else:
                    w, h = len0, len1
            else:
                w, h = len0, len1
                r = math.degrees(math.atan2(e0y, e0x))
        else:
            w, h = len0, len1
            r = math.degrees(math.atan2(e0y, e0x))
        if convert_rotated_to_polygon:
            if exporter is not None:
                note_export_loss(
                    exporter, format_name,
                    "converted obb to a polygon "
                    "(angle kept only as an attribute)",
                    obj_type=obj.type,
                    example=export_loss_example(obj))
            attrs["angle_deg"] = r
            attrs["rotation"] = r
            attrs["original_type"] = "obb"
            return Polygon(_flat(pts), **dict(common, attributes=attrs))
        return RotatedBbox(cx, cy, w, h, r, **common)
    if obj.type == "cuboid":
        pts = obj.points if obj.points and len(obj.points) >= 8 else []
        if pts:
            return Cuboid2D([tuple(p) for p in pts[:8]], **common)
        if obj.cuboid:
            center = cuboid_center(obj.cuboid)
            if center is None:
                return None  # malformed center: counted as skipped upstream
            scale = cuboid_dimensions(obj.cuboid) or [1, 1, 1]
            return Cuboid3d(center, scale=scale, **common)
    if obj.type == "keypoint" and obj.keypoints:
        flat = []
        for point in obj.keypoints:
            flat.extend([float(point.get("x", 0)), float(point.get("y", 0))])
        return Points(flat, **common)
    return None


class DatumaroExporter(BaseFormatExporter):
    """Generic exporter backed by a Datumaro exporter."""

    def __init__(self, key: str, display_name: str, datumaro_key: str,
                 *, media: str = "images", description: str = "",
                 exporter_options: Optional[Dict[str, Any]] = None,
                 caption_mode: bool = False, mask_mode: bool = False,
                 classification_mode: bool = False, require_val: bool = False,
                 media_is_label: bool = False):
        self.key = key
        self.display_name = display_name
        self.datumaro_key = datumaro_key
        self.media = media
        self.description = description
        self.exporter_options = exporter_options or {}
        self.caption_mode = caption_mode
        self.mask_mode = mask_mode
        self.classification_mode = classification_mode
        self.require_val = require_val
        self.media_is_label = media_is_label

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        _require_datumaro()
        os.makedirs(export_dir, exist_ok=True)
        schemas = options.get("attribute_schemas") or {}
        cat = LabelCategories()
        attrs_by_class = _category_attributes(frames_data, class_list, schemas)
        # DOTA label files are space-delimited
        # (x1 y1 ... x4 y4 label difficulty): a class name with
        # spaces would shift the difficulty field and truncate the
        # label on re-import, so rename like KITTI/ImageNet TXT and
        # warn; distinct labels renaming to the same name merge into
        # one category, explicitly.
        is_dota = self.datumaro_key == "dota"
        label_pairs = []
        exported_names: List[str] = []
        exported_index: Dict[str, int] = {}
        label_index: Dict[str, int] = {}
        for name in class_list:
            exported = name
            if is_dota:
                exported, changed = space_delimited_label(name)
                label_pairs.append((name, exported))
                if changed:
                    warn_label_whitespace(self, name, exported, "DOTA")
            if exported not in exported_index:
                exported_index[exported] = len(exported_names)
                exported_names.append(exported)
            label_index[name] = exported_index[exported]
        if is_dota:
            warn_label_rename_collisions(self, label_pairs, "DOTA")
        for exported in exported_names:
            declared = set()
            for name in class_list:
                if label_index[name] == exported_index[exported]:
                    declared.update(attrs_by_class.get(name, set()))
            declared.update({"occluded", "outside", "track_id"})
            cat.add(exported, attributes=declared)
        annotation_type = options.get("annotation_type", "detection")
        save_media = resolve_save_media(options)
        split = parse_bool_option(options.get("split"), True)
        from exporters.base import partition_dataset_frames
        eval_percent = float(options.get("eval_percent", 0) or 0)
        test_percent = float(options.get("test_percent", 0) or 0)
        if split and (eval_percent > 0 or test_percent > 0):
            train, val, test = partition_dataset_frames(
                frames_data, eval_percent, test_percent,
                options.get("split_strategy", "group_by_video"))
        else:
            train, val, test = list(frames_data), [], []
        subset_map = {id(f): "train" for f in train}
        subset_map.update({id(f): "val" for f in val})
        subset_map.update({id(f): "test" for f in test})
        if self.require_val and not val and len(frames_data) > 1:
            moved = frames_data[-1]
            subset_map[id(moved)] = "val"
        effective_classification = self.classification_mode or annotation_type == "classification"

        id_allocator = UniqueNameAllocator()
        items = []
        real_media_count = 0
        missing_media_count = 0
        skipped_no_size_count = 0
        # EXIF orientation must be baked into the exported pixels:
        # annotation coordinates are display-orientation, but Datumaro
        # reads/copies the stored pixels and reports the stored size,
        # so a rotated source would export sideways media with
        # mismatched metadata.  Pre-transcode rotated sources to a
        # temp file (same basename/extension) and hand Datumaro that;
        # the temp dir lives until dataset.export() has consumed the
        # media.  This applies with save_media=False too, since the
        # media size still lands in the annotation metadata.
        exif_temp_dir: Optional[str] = None
        exif_baked: Dict[str, str] = {}
        exif_failed: set = set()

        def _media_path(image_path: str) -> str:
            nonlocal exif_temp_dir
            if exif_orientation(image_path) in (0, 1):
                return image_path
            if image_path in exif_baked:
                return exif_baked[image_path]
            if image_path in exif_failed:
                return image_path
            try:
                if exif_temp_dir is None:
                    exif_temp_dir = tempfile.mkdtemp(
                        prefix="z2yy-datumaro-exif-")
                slot = os.path.join(exif_temp_dir,
                                    str(len(exif_baked)))
                os.makedirs(slot, exist_ok=True)
                basename = os.path.basename(image_path) or "frame.jpg"
                if not os.path.splitext(basename)[1]:
                    basename += ".jpg"
                baked_path = os.path.join(slot, basename)
                copy_image_as(image_path, baked_path)
            except Exception:
                exif_failed.add(image_path)
                return image_path
            exif_baked[image_path] = baked_path
            return baked_path
        try:
            for frame in frames_data:
                ann = frame.get("annotations")
                if isinstance(ann, dict):
                    ann = AnnotationData.from_dict(ann)
                if not isinstance(ann, AnnotationData):
                    ann = AnnotationData.empty()
                dropped_non_finite = ann.sanitize_non_finite()
                if dropped_non_finite:
                    note_export_loss(
                        self, self.datumaro_key,
                        "dropped object with empty or invalid geometry "
                        "(non-finite numeric values)",
                        count=dropped_non_finite,
                        example=export_loss_example(
                            None, frame.get("frame_number")))
                image_path = _frame_image_path(frame, save_media)
                media_obj = None
                if image_path and os.path.exists(image_path):
                    try:
                        media_obj = Image.from_file(
                            path=_media_path(image_path))
                        real_media_count += 1
                    except Exception:
                        media_obj = None
                if media_obj is None:
                    if save_media:
                        missing_media_count += 1
                        continue
                    # Labels-only: size the synthetic media from the
                    # frame metadata / peeked source display size.
                    # Never fabricate 640x480 -- that would write
                    # wrong dimensions into every annotation file.
                    # A frame with no known size is skipped and
                    # counted for one aggregated warning instead.
                    width, height = exported_image_size(
                        frame,
                        image_path if image_path
                        and os.path.exists(image_path) else None)
                    if width <= 0 or height <= 0:
                        skipped_no_size_count += 1
                        continue
                    media_obj = Image.from_numpy(
                        np.zeros((height, width, 3), dtype=np.uint8))
                annotations = []
                frame_number = frame.get("frame_number")
                if not self.caption_mode and not effective_classification \
                        and ann.classifications:
                    note_export_loss(
                        self, self.datumaro_key,
                        "dropped frame classifications",
                        example=export_loss_example(
                            None, frame_number,
                            "labels=" + ",".join(ann.classifications)))
                note_frame_metadata_loss(
                    self, self.datumaro_key, ann, frame_number,
                    preserved=("classifications",))
                if effective_classification:
                    labels = list(ann.classifications)
                    objects = ann.sorted_objects()
                    if not labels:
                        object_labels = [o.label for o in objects
                                         if o.label]
                        labels = object_labels[:1]
                        # Distinct labels only: several objects of
                        # the same class truncate nothing.
                        if len(set(object_labels)) > 1:
                            note_export_loss(
                                self, self.datumaro_key,
                                "truncated multiple object labels to "
                                "the first label in classification mode",
                                example=export_loss_example(
                                    None, frame_number,
                                    "labels=" + ",".join(object_labels)))
                    elif len(set(labels)) > 1 and self.key not in (
                            "coco_labels", "kaggle_image_csv"):
                        # Single-label classification formats keep
                        # only the first label; say so instead of
                        # letting Datumaro drop or choke silently.
                        note_export_loss(
                            self, self.datumaro_key,
                            "truncated multiple classification labels "
                            "to the first label in classification mode",
                            example=export_loss_example(
                                None, frame_number,
                                "labels=" + ",".join(labels)))
                        labels = labels[:1]
                    for obj in objects:
                        note_export_loss(
                            self, self.datumaro_key,
                            "dropped object geometry in "
                            "classification mode (only the frame "
                            "label is exported)",
                            obj_type=obj.type,
                            example=export_loss_example(
                                obj, frame_number))
                    for cls in labels:
                        if cls in label_index:
                            annotations.append(Label(label_index[cls]))
                        else:
                            note_export_loss(
                                self, self.datumaro_key,
                                "dropped classification label not in "
                                "the class list",
                                example=export_loss_example(
                                    None, frame_number,
                                    f"label={cls!r}"))
                elif self.mask_mode:
                    import cv2
                    mask_width, mask_height = exported_image_size(
                        frame, image_path)
                    mask_height = mask_height or media_obj.height
                    mask_width = mask_width or media_obj.width
                    if not mask_width or not mask_height:
                        skipped_no_size_count += 1
                        continue
                    mask = np.zeros((mask_height, mask_width),
                                    dtype=np.uint8)
                    for obj in ann.sorted_objects():
                        label_id = label_index.get(obj.label)
                        if label_id is None:
                            note_export_loss(
                                self, self.datumaro_key,
                                "dropped object whose label is not "
                                "in the class list",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                            continue
                        layer = np.zeros_like(mask)
                        if obj.type == "polygon" and obj.points:
                            pts = np.array(obj.get_effective_polygon(), dtype=np.int32)
                            cv2.fillPoly(layer, [pts], 1)
                        elif obj.type == "bbox" and obj.bbox:
                            x1, y1, x2, y2 = [int(v) for v in obj.bbox]
                            layer[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 1
                        elif obj.type == "ellipse" and obj.ellipse:
                            cv2.ellipse(layer, (int(obj.ellipse.get("cx", 0)), int(obj.ellipse.get("cy", 0))),
                                        (max(1, int(obj.ellipse.get("rx", 1))), max(1, int(obj.ellipse.get("ry", 1)))),
                                        finite_float(obj.ellipse.get("rotation", 0) or 0, 0.0, self, "rotation", self.datumaro_key), 0, 360, 1, -1)
                        elif obj.type == "cuboid" and obj.points and len(obj.points) >= 8:
                            pts = np.array(obj.points[:8], dtype=np.int32)
                            cv2.fillPoly(layer, [pts], 1)
                        if not layer.any():
                            supported = obj.type in (
                                "polygon", "bbox", "ellipse", "cuboid")
                            note_export_loss(
                                self, self.datumaro_key,
                                "dropped object with empty or invalid "
                                "geometry (mask mode supports polygon/"
                                "bbox/ellipse/cuboid with 8 points)"
                                if supported else
                                "dropped unsupported object type "
                                "in mask mode",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                            continue
                        if obj.type != "polygon":
                            note_export_loss(
                                self, self.datumaro_key,
                                "rasterized object geometry to a mask",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                        if obj.holes:
                            note_export_loss(
                                self, self.datumaro_key,
                                "joined polygon holes into the outer "
                                "ring via a keyhole seam "
                                "(hole topology degraded)",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                        if obj.rotation and obj.type != "ellipse":
                            note_export_loss(
                                self, self.datumaro_key,
                                "dropped rotation",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                        note_object_metadata_loss(
                            self, self.datumaro_key, obj,
                            preserved=("attributes", "z_order"),
                            frame_number=frame_number)
                        if layer.any():
                            mask[layer > 0] = 1
                            annotations.append(Mask(
                                layer.astype(bool), label=label_id,
                                attributes=clean_numeric_attributes(
                                    obj.attributes, self,
                                    self.datumaro_key),
                                z_order=finite_int(
                                    obj.z_order or 0, 0, self, "z_order",
                                    self.datumaro_key)))
                else:
                    for obj in ann.sorted_objects():
                        label_id = label_index.get(obj.label)
                        if label_id is None:
                            note_export_loss(
                                self, self.datumaro_key,
                                "dropped object whose label is not "
                                "in the class list",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                            continue
                        dm_ann = annotation_object_to_datumaro(
                            obj, label_id, annotation_type,
                            convert_rotated_to_polygon=(self.datumaro_key in ("arrow", "datumaro")),
                            exporter=self, format_name=self.datumaro_key,
                        )
                        if dm_ann is not None:
                            annotations.append(dm_ann)
                        else:
                            supported = obj.type in (
                                "bbox", "polygon", "polyline", "points",
                                "ellipse", "obb", "cuboid", "keypoint")
                            if obj.type in ("obb", "cuboid"):
                                reason = (
                                    "dropped object with empty or "
                                    "invalid geometry "
                                    "(incomplete/malformed "
                                    f"{obj.type})")
                            elif supported:
                                reason = (
                                    "dropped object with empty or "
                                    "invalid geometry")
                            else:
                                reason = "dropped unsupported object type"
                            note_export_loss(
                                self, self.datumaro_key, reason,
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                    if self.caption_mode:
                        for cls in ann.classifications:
                            annotations.append(Caption(cls))
                # Duplicate frame numbers (e.g. same-stem images from one
                # sequence) would collide as Datumaro item ids / media
                # names; suffix later collisions like native exporters do.
                item_id, _ = id_allocator.claim(
                    str(frame.get("frame_number", 0)), "")
                items.append(dm.DatasetItem(
                    id=item_id,
                    subset=subset_map.get(id(frame), "train"),
                    media=media_obj,
                    annotations=annotations,
                ))
            if save_media and frames_data and real_media_count == 0:
                raise ValueError(f"No valid frame images found on disk for '{self.datumaro_key}' export.")
            if missing_media_count > 0:
                self.last_warnings.append(
                    f"Skipped {missing_media_count} frame(s) with missing image on disk during '{self.datumaro_key}' export."
                )
            if skipped_no_size_count > 0:
                self.last_warnings.append(
                    f"Skipped {skipped_no_size_count} frame(s) with "
                    f"unknown image size during '{self.datumaro_key}' "
                    f"export; no dimensions were fabricated for them.")
            if frames_data and not items:
                raise ValueError(
                    f"'{self.datumaro_key}' export produced no items: "
                    f"every frame was skipped (missing media or "
                    f"unknown image size).")
            if exif_failed:
                self.last_warnings.append(
                    f"EXIF orientation could not be baked into "
                    f"{len(exif_failed)} image(s) during "
                    f"'{self.datumaro_key}' export; the exported media "
                    f"may display rotated relative to the annotations "
                    f"and its declared size may be the stored size.")
            if schemas:
                note_export_loss(
                    self, self.datumaro_key,
                    "dropped metadata the format cannot represent",
                    example="fields=attribute_schema_specs "
                            "(only attribute names are declared)")
            flush_export_loss_warnings(self, self.datumaro_key)
            dataset = Dataset.from_iterable(items, categories={AnnotationType.label: cat})
            export_opts = dict(self.exporter_options)
            export_opts.update(options.get("datumaro_options", {}) or {})
            dataset.export(export_dir, self.datumaro_key, save_media=save_media, **export_opts)
            warn_datumaro_image_format(
                self, options, self.key,
                real_media_count if save_media else 0)

        finally:
            if exif_temp_dir is not None:
                import shutil
                shutil.rmtree(exif_temp_dir, ignore_errors=True)


def _frame_image_path(frame: Dict[str, Any],
                      save_media: bool = True) -> Optional[str]:
    # An explicit image_path always wins (even when missing on disk:
    # silently substituting the GOP frame would export a different
    # image than the caller named).  Without one, save_media=False
    # peeks only, so no GOP frame is decoded into frames/ for a
    # labels-only export; the caller sizes synthetic media from the
    # frame metadata / peeked display size.
    return resolve_frame_image_path(frame, save_media)
