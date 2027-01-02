"""Native CVAT for images / CVAT for video importer & exporter.

CVAT's own Datumaro adapter does not import ellipse/cuboid shapes.  This module
implements the complete CVAT 1.1 XML and JSON schemas directly, including
ellipse/cuboid, rotation, occluded/outside, z_order, group ids, track ids,
custom attribute specs and per-shape attribute values.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annotation_model import (
    AnnotationData,
    AnnotationObject,
    ellipse_from_points,
    normalize_attribute_schema,
)

from .base import (
    resolve_frame_image_path,
    resolve_save_media,
    BaseFormatExporter,
    BaseImporter,
    UniqueNameAllocator,
    clean_numeric_attributes,
    copy_image_as,
    exported_image_size,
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
    warn_invalid_image_format,
    ImportBundle,
    ImportedFrame,
    ImportedObject,
    ImportedSequence,
    guess_annotation_type,
    natural_key,
)

CVAT_SHAPE_TAGS = ("box", "polygon", "polyline", "points", "ellipse", "cuboid", "mask")
TAG_TO_TYPE = {
    "box": "bbox",
    "polygon": "polygon",
    "polyline": "polyline",
    "points": "points",
    "ellipse": "ellipse",
    "cuboid": "cuboid",
}
TYPE_TO_TAG = {v: k for k, v in TAG_TO_TYPE.items()}
TYPE_TO_TAG["keypoint"] = "points"


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _parse_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _points_from_str(value: Optional[str]) -> List[List[float]]:
    if not value:
        return []
    points = []
    for pair in value.strip().split(";"):
        if not pair.strip():
            continue
        parts = pair.split(",")
        if len(parts) >= 2:
            try:
                points.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue
    return points


def _points_to_str(points: Sequence[Sequence[float]]) -> str:
    return ";".join(f"{float(p[0]):.2f},{float(p[1]):.2f}" for p in points)


def _attribute_dict(elem: ET.Element) -> Dict[str, Any]:
    attrs = {}
    for attr in elem.findall("attribute"):
        name = attr.get("name")
        if not name:
            continue
        val = (attr.text or "").strip()
        lowered = val.lower()
        if lowered in ("true", "false"):
            attrs[name] = lowered == "true"
        else:
            try:
                attrs[name] = int(val)
            except ValueError:
                try:
                    attrs[name] = float(val)
                except ValueError:
                    attrs[name] = val
    return attrs


def _shape_to_object(elem: ET.Element, label: str, track_attrs=None,
                     track_id=None, group_default=0) -> Optional[ImportedObject]:
    tag = elem.tag
    if tag not in TYPE_TO_TYPE_SAFE:
        return None
    shape_type = TYPE_TO_TYPE_SAFE[tag]
    attrs = dict(track_attrs or {})
    attrs.update(_attribute_dict(elem))
    for builtin in ("occluded", "outside", "z_order", "rotation", "track_id", "keyframe"):
        attrs.pop(builtin, None)
    z_order = _parse_int(elem.get("z_order"), 0)
    occluded = _parse_bool(elem.get("occluded"))
    outside = _parse_bool(elem.get("outside"))
    rotation = _parse_float(elem.get("rotation"), 0.0)
    group = _parse_int(elem.get("group_id"), group_default)

    obj = ImportedObject(
        type=shape_type, label=label, attributes=attrs, z_order=z_order,
        occluded=occluded, outside=outside, rotation=rotation, group=group,
        track_id=track_id if track_id is not None else (
            _parse_int(elem.get("track_id")) if elem.get("track_id") else None),
    )
    if tag == "box":
        x1 = _parse_float(elem.get("xtl")); y1 = _parse_float(elem.get("ytl"))
        x2 = _parse_float(elem.get("xbr")); y2 = _parse_float(elem.get("ybr"))
        obj.bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    elif tag == "ellipse":
        cx = _parse_float(elem.get("cx")); cy = _parse_float(elem.get("cy"))
        rx = _parse_float(elem.get("rx")); ry = _parse_float(elem.get("ry"))
        obj.ellipse = ellipse_from_points(cx, cy, rx, ry, rotation)
        obj.points = [[cx, cy]]
    elif tag == "cuboid":
        pts = _points_from_str(elem.get("points"))
        if len(pts) >= 8:
            obj.points = pts[:8]
            obj.cuboid = {"points": pts[:8]}
        else:
            return None
    else:
        obj.points = _points_from_str(elem.get("points"))
        if tag == "polygon":
            obj.type = "polygon"
        elif tag == "polyline":
            obj.type = "polyline"
        elif tag == "points":
            obj.type = "points"
    obj.source = elem.get("source") or ""
    obj.score = _parse_float(elem.get("score")) if elem.get("score") not in (None, "") else None
    return obj


TYPE_TO_TYPE_SAFE = dict(TAG_TO_TYPE)


def _parse_meta_labels(meta_root: Optional[ET.Element]):
    labels = []
    schemas = {}
    if meta_root is None:
        return labels, schemas
    labels_elem = meta_root.find("./task/labels")
    if labels_elem is None:
        labels_elem = meta_root.find(".//labels")
    if labels_elem is None:
        return labels, schemas
    for label_elem in labels_elem.findall("label"):
        name = (label_elem.findtext("name") or "").strip()
        if not name:
            continue
        labels.append(name)
        specs = []
        for attr in label_elem.findall("attribute"):
            values = []
            raw_values = attr.findtext("values")
            if raw_values:
                values = [v.strip() for v in raw_values.split(",") if v.strip()]
            specs.append({
                "name": (attr.findtext("name") or attr.get("name") or "").strip(),
                "label": (attr.findtext("name") or attr.get("name") or "").strip(),
                "input_type": (attr.findtext("input_type") or "text").strip(),
                "default_value": (attr.findtext("default_value") or "").strip(),
                "values": values,
                "mutable": _parse_bool(attr.findtext("mutable"), True),
            })
        schemas[name] = normalize_attribute_schema(specs)
    return labels, schemas


class CvatXmlImporter(BaseImporter):
    key = "cvat_xml"
    display_name = "CVAT for Images / Video 1.1 (XML)"
    extensions = [".xml"]
    media = "both"
    description = "CVAT 1.1 XML with rectangle, polygon, polyline, points, ellipse, cuboid, attributes and z_order."

    def _find_xml(self, path: str) -> Tuple[str, str]:
        if os.path.isfile(path):
            return path, os.path.dirname(path)
        candidates = []
        for dirpath, _dirs, files in os.walk(path):
            for name in files:
                if name.lower().endswith(".xml"):
                    candidates.append(os.path.join(dirpath, name))
        if not candidates:
            raise ValueError(f"No CVAT XML found under {path}")
        # Prefer annotations.xml / default.xml
        candidates.sort(key=lambda p: (0 if os.path.basename(p).lower() in ("annotations.xml", "default.xml") else 1,
                                       natural_key(p)))
        chosen = candidates[0]
        return chosen, os.path.dirname(chosen)

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        xml_path, base_dir = self._find_xml(path)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        if root.tag != "annotations":
            raise ValueError("CVAT XML must have an <annotations> root element")
        meta_root = root.find("meta")
        labels, schemas = _parse_meta_labels(meta_root)
        mode = (meta_root.findtext("./task/mode") if meta_root is not None else "") or "annotation"
        task_size = _parse_int(meta_root.findtext("./task/size"), 0) if meta_root is not None else 0
        warnings = []
        frames: Dict[int, ImportedFrame] = {}
        if options.get("image_root"):
            base_dir = options["image_root"]

        def ensure_frame(number: int) -> ImportedFrame:
            if number not in frames:
                frames[number] = ImportedFrame(frame_number=number)
            return frames[number]

        # CVAT for video: tracks with shapes carrying frame numbers.
        tracks = root.findall("track")
        for track in tracks:
            label = track.get("label") or ""
            track_id = _parse_int(track.get("id"))
            track_attrs = _attribute_dict(track)
            group_default = _parse_int(track.get("group_id"), 0)
            for child in list(track):
                if child.tag not in TYPE_TO_TYPE_SAFE:
                    continue
                frame_number = _parse_int(child.get("frame"), 0)
                obj = _shape_to_object(child, label, track_attrs, track_id=track_id,
                                       group_default=group_default)
                if obj is not None:
                    ensure_frame(frame_number).objects.append(obj)

        # CVAT for images: <image> elements with static shapes/tags.
        images = root.findall("image")
        for image in images:
            frame_number = _parse_int(image.get("id"), len(frames))
            frame = ensure_frame(frame_number)
            frame.width = _parse_int(image.get("width"), 0)
            frame.height = _parse_int(image.get("height"), 0)
            name = image.get("name") or ""
            if name:
                candidates = [os.path.join(base_dir, name),
                              os.path.join(base_dir, "images", name),
                              os.path.join(base_dir, "images", os.path.basename(name)),
                              os.path.join(base_dir, os.path.basename(name))]
                for candidate in candidates:
                    if os.path.exists(candidate):
                        frame.image_path = candidate
                        break
                else:
                    frame.image_path = candidates[1]
            for child in list(image):
                if child.tag in TYPE_TO_TYPE_SAFE:
                    label = child.get("label") or ""
                    obj = _shape_to_object(child, label)
                    if obj is not None:
                        frame.objects.append(obj)
                elif child.tag == "tag":
                    tag_label = child.get("label")
                    if tag_label:
                        frame.classifications.append(tag_label)

        if not frames:
            # Tracks may have no shapes, still provide the declared frame range.
            frame_count = int(options.get("frame_count") or task_size or 0)
            frames = {i: ImportedFrame(frame_number=i) for i in range(frame_count)}

        all_objects = [o for f in frames.values() for o in f.objects]
        if not labels:
            labels = sorted({o.label for o in all_objects if o.label})
        for label in labels:
            schemas.setdefault(label, normalize_attribute_schema([]))
        video_path = None
        if not any(f.image_path for f in frames.values()):
            for name in sorted(os.listdir(base_dir)):
                if os.path.splitext(name)[1].lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                    video_path = os.path.join(base_dir, name)
                    break
        sequence = ImportedSequence(
            name=(meta_root.findtext("./task/name") if meta_root is not None else "") or
                 os.path.splitext(os.path.basename(xml_path))[0],
            frames=[frames[k] for k in sorted(frames)],
            video_path=video_path,
            width=next((f.width for f in frames.values() if f.width), 0),
            height=next((f.height for f in frames.values() if f.height), 0),
            annotation_type=guess_annotation_type(all_objects),
            labels=labels,
        )
        if not sequence.frames or all(not f.objects for f in sequence.frames):
            warnings.append("CVAT XML contains no supported shape annotations")
        if root.findall(".//mask"):
            warnings.append("CVAT mask shapes are not converted to polygons by the native CVAT importer")
        return ImportBundle(
            format_key=self.key, sequences=[sequence], classes=labels,
            attribute_schemas=schemas, warnings=warnings,
            metadata={"xml_path": xml_path, "mode": mode, "task_size": task_size},
        )


class CvatJsonImporter(BaseImporter):
    key = "cvat_json"
    display_name = "CVAT for Video / Images 1.1 (JSON)"
    extensions = [".json"]
    media = "both"
    description = "CVAT 1.1 JSON (native Z2YY/CVAT dialect with full attribute metadata)."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        json_path = path
        base_dir = os.path.dirname(os.path.abspath(path)) if os.path.isfile(path) else path
        if os.path.isdir(path):
            candidates = []
            for dirpath, _dirs, files in os.walk(path):
                for name in files:
                    if name.lower().endswith(".json") and ("annotation" in name.lower() or name in ("default.json",)):
                        candidates.append(os.path.join(dirpath, name))
            if not candidates:
                for dirpath, _dirs, files in os.walk(path):
                    for name in files:
                        if name.lower().endswith(".json"):
                            candidates.append(os.path.join(dirpath, name))
            if not candidates:
                raise ValueError(f"No CVAT JSON found under {path}")
            candidates.sort(key=natural_key)
            json_path = candidates[0]
            base_dir = os.path.dirname(json_path)
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            # Bare list of frame annotations
            data = {"shapes": data}
        labels = []
        schemas = {}
        for raw in data.get("labels", []) or data.get("categories", []):
            if isinstance(raw, str):
                labels.append(raw)
                schemas[raw] = normalize_attribute_schema([])
            elif isinstance(raw, dict):
                name = raw.get("name")
                if name:
                    labels.append(name)
                    specs = raw.get("attributes") or raw.get("attribute_schema") or []
                    schemas[name] = normalize_attribute_schema(specs)
        label_map = data.get("label_map") or {}
        warnings = []
        frames: Dict[int, ImportedFrame] = {}

        def label_for(entry: Dict[str, Any]) -> str:
            if entry.get("label"):
                return str(entry["label"])
            lid = entry.get("label_id")
            if lid is not None:
                key = str(lid)
                if key in label_map:
                    return str(label_map[key])
                if 0 <= _parse_int(lid) < len(labels):
                    return labels[_parse_int(lid)]
                return f"class_{lid}"
            return "object"

        def ensure_frame(number: int) -> ImportedFrame:
            if number not in frames:
                frames[number] = ImportedFrame(frame_number=number)
            return frames[number]

        def add_shape(shape: Dict[str, Any], track_attrs=None, track_id=None,
                      group_default=0, default_frame=0):
            frame_number = _parse_int(shape.get("frame"), default_frame)
            stype = str(shape.get("type") or "rectangle").lower()
            obj_type = {
                "rectangle": "bbox", "box": "bbox", "rotated_bbox": "obb",
                "oriented_bbox": "obb",
            }.get(stype, stype)
            if obj_type not in ("bbox", "polygon", "polyline", "points", "ellipse", "cuboid", "obb"):
                return
            attrs = dict(track_attrs or {})
            raw_attrs = shape.get("attributes") or {}
            if isinstance(raw_attrs, list):
                for a in raw_attrs:
                    if isinstance(a, dict):
                        name = a.get("name", a.get("spec_id"))
                        if name is not None:
                            attrs[str(name)] = a.get("value")
            elif isinstance(raw_attrs, dict):
                attrs.update(raw_attrs)
            for builtin in ("occluded", "outside", "z_order", "rotation", "track_id", "keyframe"):
                attrs.pop(builtin, None)
            pts = shape.get("points") or []
            if pts and not isinstance(pts[0], (list, tuple)):
                pts = [[float(pts[i]), float(pts[i + 1])] for i in range(0, len(pts) - 1, 2)]
            else:
                pts = [[float(p[0]), float(p[1])] for p in pts if len(p) >= 2]
            obj = ImportedObject(
                type=obj_type, label=label_for(shape), attributes=attrs,
                z_order=_parse_int(shape.get("z_order"), 0),
                occluded=_parse_bool(shape.get("occluded")),
                outside=_parse_bool(shape.get("outside")),
                rotation=_parse_float(shape.get("rotation"), 0.0),
                group=_parse_int(shape.get("group", shape.get("group_id")), group_default),
                track_id=track_id,
                source=str(shape.get("source") or ""),
                score=shape.get("score"),
            )
            if obj_type == "bbox":
                if stype in ("rectangle", "box"):
                    if len(pts) >= 2:
                        obj.bbox = [min(pts[0][0], pts[1][0]), min(pts[0][1], pts[1][1]),
                                    max(pts[0][0], pts[1][0]), max(pts[0][1], pts[1][1])]
                elif shape.get("bbox"):
                    obj.bbox = [float(v) for v in shape["bbox"][:4]]
            elif obj_type == "ellipse":
                ellipse = shape.get("ellipse")
                if isinstance(ellipse, dict):
                    obj.ellipse = {k: float(ellipse.get(k, 0)) for k in ("cx", "cy", "rx", "ry", "rotation")}
                elif "cx" in shape and "rx" in shape:
                    obj.ellipse = {
                        "cx": float(shape.get("cx", 0)),
                        "cy": float(shape.get("cy", 0)),
                        "rx": float(shape.get("rx", 0)),
                        "ry": float(shape.get("ry", 0)),
                        "rotation": float(shape.get("rotation", obj.rotation or 0)),
                    }
                else:
                    cx, cy, rx, ry = (float(pts[0][0]), float(pts[0][1]), float(pts[1][0]), float(pts[1][1])) \
                        if len(pts) >= 2 else (0, 0, 0, 0)
                    obj.ellipse = ellipse_from_points(cx, cy, rx, ry, obj.rotation)
                obj.points = [[obj.ellipse.get("cx", 0), obj.ellipse.get("cy", 0)]]
            elif obj_type == "cuboid":
                cuboid = shape.get("cuboid")
                if isinstance(cuboid, dict):
                    obj.cuboid = cuboid
                    if cuboid.get("points"):
                        obj.points = [[float(p[0]), float(p[1])] for p in cuboid["points"][:8]]
                if not obj.points and len(pts) >= 8:
                    obj.points = pts[:8]
                    obj.cuboid = {"points": pts[:8]}
            else:
                obj.points = pts
                if shape.get("holes"):
                    obj.holes = shape["holes"]
            ensure_frame(frame_number).objects.append(obj)

        # Tracks (video)
        for track in data.get("tracks", []) or []:
            track_attrs = {}
            if isinstance(track.get("attributes"), dict):
                track_attrs = dict(track["attributes"])
            elif isinstance(track.get("attributes"), list):
                for a in track["attributes"]:
                    if isinstance(a, dict):
                        track_attrs[str(a.get("name", a.get("spec_id")))] = a.get("value")
            track_id = track.get("id", track.get("track_id"))
            group_default = _parse_int(track.get("group", track.get("group_id")), 0)
            for shape in track.get("shapes", []) or []:
                add_shape(shape, track_attrs, track_id=track_id,
                          group_default=group_default,
                          default_frame=_parse_int(track.get("frame"), 0))
            if track.get("shapes") is None and track.get("type"):
                add_shape(track, track_attrs, track_id=track_id, group_default=group_default)

        # Shapes (images / flat annotations)
        for shape in data.get("shapes", []) or []:
            add_shape(shape)

        # Tags
        for tag in data.get("tags", []) or []:
            frame_number = _parse_int(tag.get("frame"), 0)
            label = label_for(tag)
            if label:
                ensure_frame(frame_number).classifications.append(label)

        # Images may declare dimensions / paths.
        for image in data.get("images", []) or []:
            frame_number = _parse_int(image.get("id", image.get("frame")), 0)
            frame = ensure_frame(frame_number)
            frame.width = _parse_int(image.get("width"), 0)
            frame.height = _parse_int(image.get("height"), 0)
            name = image.get("name") or image.get("file_name")
            if name:
                for candidate in (os.path.join(base_dir, name),
                                  os.path.join(base_dir, "images", name),
                                  os.path.join(base_dir, os.path.basename(name))):
                    if os.path.exists(candidate):
                        frame.image_path = candidate
                        break

        if not frames:
            frame_count = _parse_int(data.get("frame_count") or data.get("size"), 0)
            frames = {i: ImportedFrame(frame_number=i) for i in range(frame_count)}
        all_objects = [o for f in frames.values() for o in f.objects]
        if not labels:
            labels = sorted({o.label for o in all_objects if o.label})
        for label in labels:
            schemas.setdefault(label, normalize_attribute_schema([]))
        sequence = ImportedSequence(
            name=data.get("name") or os.path.splitext(os.path.basename(json_path))[0],
            frames=[frames[k] for k in sorted(frames)],
            width=next((f.width for f in frames.values() if f.width), 0),
            height=next((f.height for f in frames.values() if f.height), 0),
            annotation_type=guess_annotation_type(all_objects),
            labels=labels,
        )
        return ImportBundle(
            format_key=self.key, sequences=[sequence], classes=labels,
            attribute_schemas=schemas, warnings=warnings,
            metadata={"json_path": json_path, "version": data.get("version", "1.1")},
        )


def _safe_attr_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _serialize_attributes(parent: ET.Element, attrs: Dict[str, Any],
                          exporter=None):
    for name, value in clean_numeric_attributes(
            attrs, exporter, "CVAT XML").items():
        if value is None:
            continue
        child = ET.SubElement(parent, "attribute", {"name": str(name)})
        child.text = _safe_attr_value(value)


def _object_to_xml_element(obj: AnnotationObject, attrs: Optional[Dict[str, Any]] = None,
                           include_frame: Optional[int] = None,
                           exporter=None) -> Optional[ET.Element]:
    tag = TYPE_TO_TAG.get(obj.type)
    if not tag:
        return None
    common = {
        "label": str(obj.label),
        "occluded": "1" if obj.occluded else "0",
        "z_order": str(finite_int(obj.z_order or 0, 0, exporter,
                                  "z_order", "CVAT XML")),
        "group_id": str(finite_int(obj.group or 0, 0, exporter,
                                   "group", "CVAT XML")),
        "source": obj.source or "manual",
    }
    if include_frame is not None:
        common["frame"] = str(int(include_frame))
    if obj.outside:
        common["outside"] = "1"
    if obj.score is not None:
        score = finite_float(obj.score, float("nan"), exporter,
                             "score", "CVAT XML",
                             warn_default="(omitted)")
        if math.isfinite(score):
            common["score"] = f"{score:.4f}"
    elem = ET.Element(tag, common)
    if tag == "box":
        if not obj.bbox:
            return None
        x1, y1, x2, y2 = obj.bbox
        elem.attrib.update({"xtl": f"{min(x1, x2):.2f}", "ytl": f"{min(y1, y2):.2f}",
                            "xbr": f"{max(x1, x2):.2f}", "ybr": f"{max(y1, y2):.2f}"})
    elif tag == "ellipse":
        if not obj.ellipse:
            return None
        elem.attrib.update({
            "cx": f"{float(obj.ellipse.get('cx', 0)):.2f}",
            "cy": f"{float(obj.ellipse.get('cy', 0)):.2f}",
            "rx": f"{abs(float(obj.ellipse.get('rx', 0))):.2f}",
            "ry": f"{abs(float(obj.ellipse.get('ry', 0))):.2f}",
            "rotation": f"{finite_float(obj.ellipse.get('rotation', obj.rotation or 0), 0.0, exporter, 'rotation', 'CVAT XML'):.2f}",
        })
    elif tag == "cuboid":
        pts = obj.points if obj.points and len(obj.points) >= 8 else []
        if not pts:
            return None
        elem.attrib["points"] = _points_to_str(pts[:8])
    elif obj.type == "keypoint" and obj.keypoints:
        kpts = []
        for kp in obj.keypoints:
            if not isinstance(kp, dict):
                continue
            try:
                kx = float(kp.get("x"))
                ky = float(kp.get("y"))
                if not (math.isfinite(kx) and math.isfinite(ky)):
                    return None
                kpts.append([kx, ky])
            except (TypeError, ValueError):
                return None
        if not kpts:
            return None
        elem.attrib["points"] = _points_to_str(kpts)
    else:
        if not obj.points:
            return None
        elem.attrib["points"] = _points_to_str(obj.points)
    merged_attrs = dict(obj.attributes or {})
    if attrs:
        merged_attrs = {**attrs, **merged_attrs}
    _serialize_attributes(elem, merged_attrs, exporter)
    return elem


def _unique_frame_ids(frames_data: List[Dict[str, Any]],
                      multi_video: bool) -> Tuple[List[int], bool]:
    """Image ids for one export: frame numbers, uniquified by sequence.

    Duplicate frame numbers would emit duplicate CVAT image ids (and
    shape/tag frame references pointing at both).  When any duplicate
    exists (or frames span multiple videos), every id becomes its
    sequence index instead; otherwise ids keep the frame numbers.
    Returns (ids, had_duplicates).
    """
    numbers = [int(f.get("frame_number", i))
               for i, f in enumerate(frames_data)]
    had_duplicates = len(set(numbers)) != len(numbers)
    if multi_video or had_duplicates:
        return list(range(len(frames_data))), had_duplicates
    return numbers, False


def _copy_video_media(exporter, frames_data, images_dir, options,
                      multi_video: bool) -> int:
    """Copy frame media for CVAT video mode when save_media is on.

    Video-mode annotations reference frames by id, not by filename,
    but save_media=True must not silently produce an export without
    the media the user asked to include: frames land in images/
    under the same unique names image mode would use, and missing
    sources aggregate into the usual missing-source warning.
    """
    allocator = UniqueNameAllocator()
    copied = 0
    for idx, frame_info in enumerate(frames_data):
        image_path = _frame_path(frame_info)
        _stem, name = frame_image_name(
            allocator, frame_info, idx, multi_video=multi_video,
            image_path=image_path, save_media=True,
            options=options, use_source_stem=True)
        if image_path and os.path.exists(image_path):
            copy_image_as(image_path, os.path.join(images_dir, name))
            copied += 1
        else:
            note_missing_source_image(exporter, frame_info, name)
    return copied


_CVAT_XML_SUPPORTED = ("bbox", "polygon", "polyline", "points",
                       "ellipse", "cuboid", "keypoint")
_CVAT_JSON_SUPPORTED = _CVAT_XML_SUPPORTED + ("obb",)


def _note_cvat_drop(exporter, fmt, obj, frame_number) -> None:
    supported = _CVAT_XML_SUPPORTED if fmt == "CVAT XML" \
        else _CVAT_JSON_SUPPORTED
    if obj.type == "cuboid" and obj.cuboid:
        reason = ("dropped cuboid without 8 projected points "
                  "(3D cuboid data cannot be represented)")
    elif obj.type == "obb" and fmt == "CVAT JSON":
        reason = ("dropped obb without corner points "
                  "(dict-only obb cannot be represented)")
    elif obj.type in supported:
        reason = "dropped object with empty or invalid geometry"
    else:
        reason = "dropped unsupported object type"
    note_export_loss(exporter, fmt, reason, obj_type=obj.type,
                     example=export_loss_example(obj, frame_number))


def _note_cvat_frame(exporter, fmt, frame_info, frame_number,
                     video_mode) -> None:
    ann = frame_info.get("annotations")
    if isinstance(ann, dict):
        ann = AnnotationData.from_dict(ann)
    if not isinstance(ann, AnnotationData):
        return
    if video_mode and ann.classifications:
        note_export_loss(
            exporter, fmt,
            "dropped frame classifications (video mode has no tags)",
            example=export_loss_example(
                None, frame_number,
                "labels=" + ",".join(ann.classifications)))
    note_frame_metadata_loss(exporter, fmt, ann, frame_number,
                             preserved=("classifications",))


def _note_cvat_degradation(exporter, fmt, obj, frame_number,
                           video_mode, class_list) -> None:
    example = export_loss_example(obj, frame_number)
    if class_list and obj.label not in class_list:
        note_export_loss(
            exporter, fmt,
            "exported object label not in the class list "
            "(not declared in format metadata)",
            example=example)
    if obj.type == "keypoint" and obj.keypoints:
        if any(isinstance(kp, dict) and (kp.get("name") or "v" in kp)
               for kp in obj.keypoints):
            note_export_loss(
                exporter, fmt,
                "degraded keypoint object to points; "
                "keypoint names and visibility (v) dropped",
                obj_type=obj.type, example=example)
        if any(not isinstance(kp, dict) for kp in obj.keypoints):
            note_export_loss(
                exporter, fmt, "dropped invalid keypoint entries",
                obj_type=obj.type, example=example)
    if fmt == "CVAT XML":
        if obj.holes:
            note_export_loss(exporter, fmt, "dropped polygon holes",
                             obj_type=obj.type, example=example)
        if obj.type != "ellipse" and obj.rotation:
            note_export_loss(exporter, fmt, "dropped rotation",
                             obj_type=obj.type, example=example)
        if obj.type == "cuboid" and obj.cuboid and any(
                obj.cuboid.get(k) is not None for k in
                ("center", "location", "dimensions", "scale", "size",
                 "rotation", "rotation_y")):
            note_export_loss(
                exporter, fmt,
                "dropped 3D cuboid data (center/dimensions/rotation); "
                "only projected points exported",
                obj_type=obj.type, example=example)
        none_attrs = [n for n, v in (obj.attributes or {}).items()
                      if v is None]
        if none_attrs:
            note_export_loss(
                exporter, fmt, "dropped null (None) object attributes",
                obj_type=obj.type,
                example=export_loss_example(
                    obj, frame_number,
                    "fields=" + ",".join(none_attrs)))
        nested_attrs = [n for n, v in (obj.attributes or {}).items()
                        if isinstance(v, (dict, list, tuple))]
        if nested_attrs:
            note_export_loss(
                exporter, fmt,
                "stringified nested object attributes "
                "(not reversibly recoverable)",
                obj_type=obj.type,
                example=export_loss_example(
                    obj, frame_number,
                    "fields=" + ",".join(nested_attrs)))
        if obj.type == "ellipse" and obj.ellipse and (
                float(obj.ellipse.get("rx", 0) or 0) < 0
                or float(obj.ellipse.get("ry", 0) or 0) < 0):
            note_export_loss(
                exporter, fmt,
                "exported absolute ellipse radii (sign dropped)",
                obj_type=obj.type, example=example)
        if not video_mode and obj.track_id is not None:
            note_export_loss(
                exporter, fmt,
                "dropped track_id (image mode has no tracks)",
                obj_type=obj.type, example=example)
    else:  # CVAT JSON keeps holes/rotation/attributes/track_id
        if obj.type == "obb" and isinstance(obj.obb, dict) and obj.obb:
            note_export_loss(
                exporter, fmt,
                "dropped obb parameter dict (cx/cy/w/h/angle); "
                "only corner points and rotation exported",
                obj_type=obj.type, example=example)
    if obj.type in ("polygon", "polyline") and obj.points:
        minimum = 3 if obj.type == "polygon" else 2
        if len(obj.points) < minimum:
            note_export_loss(
                exporter, fmt,
                "exported object with insufficient points for its type",
                obj_type=obj.type, example=example)
    if obj.type == "cuboid" and obj.points and len(obj.points) > 8:
        note_export_loss(
            exporter, fmt,
            "truncated cuboid points to the first 8 corners",
            obj_type=obj.type, example=example)
    note_object_metadata_loss(
        exporter, fmt, obj,
        preserved=("attributes", "z_order", "occluded", "outside",
                   "group", "source", "score", "track_id"),
        frame_number=frame_number)


def _note_cvat_track_attrs(exporter, fmt, first_attrs, key, obj,
                           frame_number) -> None:
    """Track-level attributes come from the first frame only; warn
    when a later frame of the same track carries different ones."""
    current = dict(obj.attributes or {})
    if key not in first_attrs:
        first_attrs[key] = current
    elif current != first_attrs[key]:
        note_export_loss(
            exporter, fmt,
            "track attributes differ across frames; track-level "
            "attributes were taken from the first frame",
            obj_type=obj.type,
            example=export_loss_example(obj, frame_number))


class CvatXmlExporter(BaseFormatExporter):
    key = "cvat_xml"
    display_name = "CVAT for Images / Video 1.1 (XML)"
    media = "both"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        os.makedirs(export_dir, exist_ok=True)
        mode = options.get("cvat_mode") or "auto"
        video_mode = mode == "video"
        if mode == "auto":
            video_mode = any(
                obj.track_id is not None
                for frame in frames_data
                for obj in _objects(frame)
            )
        schemas = options.get("attribute_schemas") or {}
        save_media = resolve_save_media(options)
        images_dir = os.path.join(export_dir, "images")
        if save_media:
            os.makedirs(images_dir, exist_ok=True)
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        frame_ids, had_dup_frames = _unique_frame_ids(frames_data, multi)
        uniquified = multi or had_dup_frames
        if video_mode and uniquified:
            # Video mode has one frame axis: frames from several
            # videos (or duplicate frame numbers) would otherwise
            # land on the same frame and tracks sharing a track_id
            # across videos would silently merge into one track.
            self.last_warnings.append(
                "Multiple videos or duplicate frame numbers in CVAT "
                "video export; frame ids were uniquified by sequence "
                "index instead of frame number and tracks are "
                "distinguished per video.")
        elif had_dup_frames:
            self.last_warnings.append(
                "Duplicate frame numbers in export; CVAT image ids were "
                "uniquified by sequence index instead of frame number.")
        if uniquified:
            # Ids became sequence indices 0..n-1; size/stop_frame
            # must match them, not the largest source frame number.
            effective_frame_count = len(frames_data)
        else:
            effective_frame_count = _frame_count(frames_data)
            if frame_ids:
                effective_frame_count = max(effective_frame_count,
                                            max(frame_ids) + 1)
        root = ET.Element("annotations")
        ET.SubElement(root, "version").text = "1.1"
        meta = ET.SubElement(root, "meta")
        task = ET.SubElement(meta, "task")
        ET.SubElement(task, "id").text = "0"
        ET.SubElement(task, "name").text = options.get("name") or "z2yy_export"
        ET.SubElement(task, "size").text = str(max(1, effective_frame_count))
        ET.SubElement(task, "mode").text = "interpolation" if video_mode else "annotation"
        ET.SubElement(task, "start_frame").text = "0"
        ET.SubElement(task, "stop_frame").text = str(max(0, effective_frame_count - 1))
        ET.SubElement(task, "frame_filter").text = ""
        labels_elem = ET.SubElement(task, "labels")
        for label in class_list:
            label_elem = ET.SubElement(labels_elem, "label")
            ET.SubElement(label_elem, "name").text = str(label)
            ET.SubElement(label_elem, "color").text = ""
            ET.SubElement(label_elem, "type").text = "any"
            for spec in schemas.get(label, []) or []:
                attr_elem = ET.SubElement(label_elem, "attribute")
                ET.SubElement(attr_elem, "name").text = str(spec.get("name", ""))
                ET.SubElement(attr_elem, "mutable").text = "true" if spec.get("mutable", True) else "false"
                ET.SubElement(attr_elem, "input_type").text = str(spec.get("input_type", "text"))
                ET.SubElement(attr_elem, "default_value").text = _safe_attr_value(spec.get("default_value", ""))
                ET.SubElement(attr_elem, "values").text = ",".join(str(v) for v in spec.get("values", []))

        media_copied = 0
        if video_mode:
            if save_media:
                media_copied = _copy_video_media(
                    self, frames_data, images_dir, options, multi)
            tracks: Dict[Any, ET.Element] = {}
            # Output track ids must be unique per exported track: the
            # first track claiming a source track_id keeps it, a
            # distinct track reusing the same id (another video, or
            # another label) gets a fresh allocated id instead of
            # merging into / duplicating the first track element.
            claimed_track_ids = set()
            next_generated_track = 1
            track_first_attrs: Dict[Any, Dict[str, Any]] = {}

            def allocate_track_id(preferred=None):
                nonlocal next_generated_track
                if preferred is not None \
                        and preferred not in claimed_track_ids:
                    claimed_track_ids.add(preferred)
                    return preferred
                while next_generated_track in claimed_track_ids:
                    next_generated_track += 1
                value = next_generated_track
                claimed_track_ids.add(value)
                next_generated_track += 1
                return value

            for idx, frame_info in enumerate(frames_data):
                out_frame_id = frame_ids[idx]
                _note_cvat_frame(self, "CVAT XML", frame_info,
                                 out_frame_id, video_mode=True)
                video_key = str(frame_info.get("video_uuid") or "")
                for obj in _objects(frame_info):
                    if obj.track_id is not None:
                        track_key = (video_key, str(obj.track_id),
                                     str(obj.label))
                    else:
                        track_key = (video_key, f"{obj.label}:{obj.id}")
                    track = tracks.get(track_key)
                    if track is None:
                        try:
                            preferred = int(obj.track_id) \
                                if obj.track_id is not None else None
                        except (TypeError, ValueError, OverflowError):
                            preferred = None
                        track_id = allocate_track_id(preferred)
                        track = ET.SubElement(root, "track", {
                            "id": str(track_id), "label": str(obj.label),
                            "group_id": str(finite_int(obj.group or 0, 0, self, "group", "CVAT XML")), "source": obj.source or "manual",
                        })
                        _serialize_attributes(track, obj.attributes, self)
                        tracks[track_key] = track
                    shape_elem = _object_to_xml_element(
                        obj, include_frame=out_frame_id, exporter=self)
                    if shape_elem is not None:
                        _note_cvat_track_attrs(
                            self, "CVAT XML", track_first_attrs,
                            track_key, obj, out_frame_id)
                        _note_cvat_degradation(
                            self, "CVAT XML", obj, out_frame_id,
                            video_mode=True, class_list=class_list)
                        track.append(shape_elem)
                    else:
                        _note_cvat_drop(self, "CVAT XML", obj,
                                        out_frame_id)
        else:
            allocator = UniqueNameAllocator()
            for idx, frame_info in enumerate(frames_data):
                frame_number = int(frame_info.get("frame_number", idx))
                image_path = _frame_path(frame_info, save_media)
                sized = dict(frame_info)
                if not sized.get("width"):
                    sized["width"] = options.get("width") or 0
                if not sized.get("height"):
                    sized["height"] = options.get("height") or 0
                width, height = exported_image_size(sized, image_path)
                _stem, name = frame_image_name(
                    allocator, frame_info, idx, multi_video=multi,
                    image_path=image_path, save_media=save_media,
                    options=options, use_source_stem=True)
                image_elem = ET.SubElement(root, "image", {
                    "id": str(frame_ids[idx]), "name": name,
                    "width": str(width or 0), "height": str(height or 0),
                })
                if save_media and image_path and os.path.exists(image_path):
                    copy_image_as(image_path, os.path.join(images_dir, name))
                    media_copied += 1
                elif save_media:
                    note_missing_source_image(self, frame_info, name)
                _note_cvat_frame(self, "CVAT XML", frame_info,
                                 frame_number, video_mode=False)
                for obj in _objects(frame_info):
                    elem = _object_to_xml_element(obj, exporter=self)
                    if elem is not None:
                        _note_cvat_degradation(
                            self, "CVAT XML", obj, frame_number,
                            video_mode=False, class_list=class_list)
                        image_elem.append(elem)
                    else:
                        _note_cvat_drop(self, "CVAT XML", obj,
                                        frame_number)
                ann = frame_info.get("annotations")
                if isinstance(ann, dict):
                    ann = AnnotationData.from_dict(ann)
                if isinstance(ann, AnnotationData):
                    for cls in ann.classifications:
                        ET.SubElement(image_elem, "tag", {"label": str(cls)})
        tree = ET.ElementTree(root)
        try:
            ET.indent(tree, space="  ")
        except AttributeError:
            pass
        tree.write(os.path.join(export_dir, "annotations.xml"), encoding="utf-8", xml_declaration=True)
        flush_export_loss_warnings(self, "CVAT XML")
        flush_missing_source_image_warnings(self, "CVAT XML")
        warn_invalid_image_format(self, options, media_copied)


class CvatJsonExporter(BaseFormatExporter):
    key = "cvat_json"
    display_name = "CVAT for Video / Images 1.1 (JSON)"
    media = "both"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        os.makedirs(export_dir, exist_ok=True)
        mode = options.get("cvat_mode") or "auto"
        video_mode = mode == "video" or (mode == "auto" and any(
            obj.track_id is not None for frame in frames_data for obj in _objects(frame)))
        schemas = options.get("attribute_schemas") or {}
        save_media = resolve_save_media(options)
        images_dir = os.path.join(export_dir, "images")
        if save_media:
            os.makedirs(images_dir, exist_ok=True)
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        frame_ids, had_dup_frames = _unique_frame_ids(frames_data, multi)
        uniquified = multi or had_dup_frames
        if video_mode and uniquified:
            self.last_warnings.append(
                "Multiple videos or duplicate frame numbers in CVAT "
                "video export; frame ids were uniquified by sequence "
                "index instead of frame number and tracks are "
                "distinguished per video.")
        elif had_dup_frames:
            self.last_warnings.append(
                "Duplicate frame numbers in export; CVAT image ids were "
                "uniquified by sequence index instead of frame number.")
        if uniquified:
            effective_frame_count = len(frames_data)
        else:
            effective_frame_count = _frame_count(frames_data)
            if frame_ids:
                effective_frame_count = max(effective_frame_count,
                                            max(frame_ids) + 1)
        payload: Dict[str, Any] = {
            "version": "1.1",
            "name": options.get("name") or "z2yy_export",
            "frame_count": effective_frame_count,
            "mode": "interpolation" if video_mode else "annotation",
            "labels": [
                {"name": str(label), "attributes": schemas.get(label, []) or []}
                for label in class_list
            ],
            "tags": [],
            "shapes": [],
            "tracks": [],
            "images": [],
        }
        media_copied = 0
        if video_mode:
            if save_media:
                media_copied = _copy_video_media(
                    self, frames_data, images_dir, options, multi)
            tracks: Dict[Any, Dict[str, Any]] = {}
            track_first_attrs = {}
            for idx, frame_info in enumerate(frames_data):
                out_frame_id = frame_ids[idx]
                _note_cvat_frame(self, "CVAT JSON", frame_info,
                                 out_frame_id, video_mode=True)
                video_key = str(frame_info.get("video_uuid") or "")
                for obj in _objects(frame_info):
                    if obj.track_id is not None:
                        key = (video_key, str(obj.track_id), str(obj.label))
                    else:
                        key = (video_key, f"{obj.label}:{obj.id}")
                    track = tracks.get(key)
                    if track is None:
                        track = {"id": len(tracks) + 1, "label": obj.label,
                                 "group": finite_int(obj.group or 0, 0, self, "group", "CVAT JSON"),
                                 "attributes": clean_numeric_attributes(obj.attributes, self, "CVAT JSON"),
                                 "shapes": []}
                        tracks[key] = track
                    shape = _object_to_json(obj, self)
                    if shape is not None:
                        _note_cvat_track_attrs(
                            self, "CVAT JSON", track_first_attrs, key,
                            obj, out_frame_id)
                        _note_cvat_degradation(
                            self, "CVAT JSON", obj, out_frame_id,
                            video_mode=True, class_list=class_list)
                        shape["frame"] = out_frame_id
                        # The exported track id, not the source one:
                        # the same source track_id in another video
                        # is a different exported track.
                        shape["track_id"] = track["id"]
                        track["shapes"].append(shape)
                    else:
                        _note_cvat_drop(self, "CVAT JSON", obj,
                                        out_frame_id)
            payload["tracks"] = list(tracks.values())
        else:
            allocator = UniqueNameAllocator()
            for idx, frame_info in enumerate(frames_data):
                frame_number = int(frame_info.get("frame_number", idx))
                out_frame_id = frame_ids[idx]
                image_path = _frame_path(frame_info, save_media)
                width, height = exported_image_size(frame_info, image_path)
                _stem, name = frame_image_name(
                    allocator, frame_info, idx, multi_video=multi,
                    image_path=image_path, save_media=save_media,
                    options=options, use_source_stem=True)
                if save_media and image_path and os.path.exists(image_path):
                    copy_image_as(image_path, os.path.join(images_dir, name))
                    media_copied += 1
                elif save_media:
                    note_missing_source_image(self, frame_info, name)
                payload["images"].append({
                    "id": out_frame_id,
                    "name": name,
                    "width": width, "height": height,
                })
                _note_cvat_frame(self, "CVAT JSON", frame_info,
                                 out_frame_id, video_mode=False)
                for obj in _objects(frame_info):
                    shape = _object_to_json(obj, self)
                    if shape is not None:
                        _note_cvat_degradation(
                            self, "CVAT JSON", obj, out_frame_id,
                            video_mode=False, class_list=class_list)
                        shape["frame"] = out_frame_id
                        payload["shapes"].append(shape)
                    else:
                        _note_cvat_drop(self, "CVAT JSON", obj,
                                        out_frame_id)
                ann = frame_info.get("annotations")
                if isinstance(ann, dict):
                    ann = AnnotationData.from_dict(ann)
                if isinstance(ann, AnnotationData):
                    for cls in ann.classifications:
                        payload["tags"].append({"label": cls, "frame": out_frame_id})
        # allow_nan=False: nested attribute inf/nan is already cleaned
        # above; anything else non-finite must fail loudly here rather
        # than write invalid Infinity/NaN JSON.  Serialize first so a
        # failure does not truncate a previous export.
        text = json.dumps(payload, indent=2, ensure_ascii=False,
                          allow_nan=False)
        with open(os.path.join(export_dir, "annotations.json"), "w", encoding="utf-8") as fh:
            fh.write(text)
        flush_export_loss_warnings(self, "CVAT JSON")
        flush_missing_source_image_warnings(self, "CVAT JSON")
        warn_invalid_image_format(self, options, media_copied)


def _clean_non_finite_deep(value: Any, exporter, field: str) -> Any:
    """Replace non-finite floats nested in a payload with 0.0 + warning.

    A retained malformed cuboid (bad dimensions next to 8 projected
    points) can still carry inf/nan into the JSON payload, where it
    would serialize as invalid ``Infinity``/``NaN`` tokens.
    """
    if isinstance(value, float) and not math.isfinite(value):
        finite_float(value, 0.0, exporter, field, "CVAT JSON")
        return 0.0
    if isinstance(value, dict):
        return {k: _clean_non_finite_deep(v, exporter, field)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_non_finite_deep(v, exporter, field)
                for v in value]
    return value


def _object_to_json(obj: AnnotationObject,
                    exporter=None) -> Optional[Dict[str, Any]]:
    json_types = {"bbox": "rectangle", "polygon": "polygon", "polyline": "polyline",
                  "points": "points", "ellipse": "ellipse", "cuboid": "cuboid",
                  "obb": "rotated_bbox", "keypoint": "points"}
    if obj.type not in json_types:
        return None
    payload = {
        "type": json_types.get(obj.type, TYPE_TO_TAG.get(obj.type, obj.type)),
        "label": obj.label,
        "occluded": bool(obj.occluded),
        "outside": bool(obj.outside),
        "z_order": finite_int(obj.z_order or 0, 0, exporter,
                              "z_order", "CVAT JSON"),
        "rotation": finite_float(
            obj.rotation if obj.rotation else (
                getattr(obj, "angle_deg", None)
                or (obj.obb or {}).get("angle_deg") if isinstance(getattr(obj, "obb", None), dict) else None)
            or 0, 0.0, exporter, "rotation", "CVAT JSON"),
        "group": finite_int(obj.group or 0, 0, exporter,
                            "group", "CVAT JSON"),
        "source": obj.source or "manual",
        "attributes": clean_numeric_attributes(
            obj.attributes, exporter, "CVAT JSON"),
    }
    if obj.score is not None:
        score = finite_float(obj.score, float("nan"), exporter,
                             "score", "CVAT JSON",
                             warn_default="(omitted)")
        if math.isfinite(score):
            payload["score"] = score
    if obj.type == "bbox" and obj.bbox:
        x1, y1, x2, y2 = obj.bbox
        payload["points"] = [[float(x1), float(y1)], [float(x2), float(y2)]]
        payload["bbox"] = [float(x1), float(y1), float(x2), float(y2)]
    elif obj.type == "ellipse" and obj.ellipse:
        payload["ellipse"] = _clean_non_finite_deep(
            obj.ellipse, exporter, "ellipse")
        payload["points"] = [[float(obj.ellipse.get("cx", 0)), float(obj.ellipse.get("cy", 0))]]
    elif obj.type == "cuboid":
        if obj.cuboid:
            payload["cuboid"] = _clean_non_finite_deep(
                obj.cuboid, exporter, "cuboid")
        if obj.points:
            payload["points"] = obj.points[:8]
        if not payload.get("cuboid") and not payload.get("points"):
            return None
    elif obj.type == "keypoint" and obj.keypoints:
        kpts = []
        for kp in obj.keypoints:
            if not isinstance(kp, dict):
                continue
            try:
                kx = float(kp.get("x"))
                ky = float(kp.get("y"))
                if not (math.isfinite(kx) and math.isfinite(ky)):
                    return None
                kpts.append([kx, ky])
            except (TypeError, ValueError):
                return None
        if not kpts:
            return None
        payload["points"] = kpts
    elif obj.points:
        payload["points"] = obj.points
    else:
        return None
    if obj.track_id is not None:
        if isinstance(obj.track_id, float) \
                and not math.isfinite(obj.track_id):
            finite_float(obj.track_id, 0.0, exporter, "track_id",
                         "CVAT JSON", warn_default="(omitted)")
        else:
            payload["track_id"] = obj.track_id
    if obj.holes:
        payload["holes"] = obj.holes
    return payload


def _objects(frame_info: Dict[str, Any]) -> List[AnnotationObject]:
    ann = frame_info.get("annotations")
    if isinstance(ann, dict):
        ann = AnnotationData.from_dict(ann)
    if isinstance(ann, AnnotationData):
        return ann.sorted_objects()
    return []


def _frame_path(frame_info: Dict[str, Any],
                save_media: bool = True) -> Optional[str]:
    # save_media=False must not materialize GOP frames just to name
    # or size the reference; resolve peeks the path instead.
    return resolve_frame_image_path(frame_info, save_media)


def _frame_count(frames_data: List[Dict[str, Any]]) -> int:
    if not frames_data:
        return 0
    return max(int(f.get("frame_number", i)) for i, f in enumerate(frames_data)) + 1
