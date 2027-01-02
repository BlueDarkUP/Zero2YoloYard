"""Community / generic annotation formats: VIA, Supervisely, Label Studio, CSV, Z2YY JSON."""

from __future__ import annotations

import csv
import json
import os
import shutil
from typing import Any, Dict, List, Optional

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
    image_size,
    natural_key,
)


def _image_index(root: str, filename: str) -> Optional[str]:
    candidates = [os.path.join(root, filename), os.path.join(root, "images", filename),
                  os.path.join(root, "img", filename), os.path.join(root, os.path.basename(filename))]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    base = os.path.basename(filename)
    for dirpath, _dirs, files in os.walk(root):
        if base in files:
            return os.path.join(dirpath, base)
    return None


class ViaImporter(BaseImporter):
    key = "via"
    display_name = "VGG Image Annotator (VIA JSON)"
    extensions = [".json"]
    media = "images"
    description = "VIA 2.x/3.x JSON with rectangles, polygons, polylines, points, circles and ellipses."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        root = path if os.path.isdir(path) else os.path.dirname(path)
        json_path = path
        if os.path.isdir(path):
            candidates = [os.path.join(path, n) for n in os.listdir(path) if n.lower().endswith(".json")]
            if not candidates:
                raise ValueError(f"No VIA JSON found under {path}")
            json_path = sorted(candidates, key=natural_key)[0]
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        entries = data.get("_via_img_metadata") or data.get("images") or data
        if isinstance(entries, dict):
            entries = list(entries.values())
        entries = sorted(entries, key=lambda e: natural_key(e.get("filename", "")))
        frames = []
        classes = set()
        for index, entry in enumerate(entries):
            filename = entry.get("filename") or entry.get("file_name") or ""
            image_path = _image_index(root, filename) if filename else None
            width, height = image_size(image_path) if image_path else (0, 0)
            frame = ImportedFrame(frame_number=index, image_path=image_path,
                                  width=width, height=height)
            for region in entry.get("regions", []) or []:
                shape = region.get("shape_attributes") or {}
                sname = str(shape.get("name") or "").lower()
                rattrs = region.get("region_attributes") or {}
                label = ""
                attrs = {}
                for key in ("label", "name", "class", "category", "type"):
                    if key in rattrs and rattrs[key]:
                        label = str(rattrs[key])
                        break
                for key, value in rattrs.items():
                    if str(value) != label:
                        attrs[key] = value
                if not label:
                    label = options.get("default_label") or "object"
                classes.add(label)
                obj = None
                if sname in ("rect", "rectangle"):
                    x, y = float(shape.get("x", 0)), float(shape.get("y", 0))
                    w, h = float(shape.get("width", 0)), float(shape.get("height", 0))
                    obj = ImportedObject(type="bbox", label=label, bbox=[x, y, x + w, y + h])
                elif sname in ("polygon", "polyline"):
                    xs = shape.get("all_points_x") or []
                    ys = shape.get("all_points_y") or []
                    pts = [[float(xs[i]), float(ys[i])] for i in range(min(len(xs), len(ys)))]
                    if len(pts) >= (3 if sname == "polygon" else 2):
                        obj = ImportedObject(type="polygon" if sname == "polygon" else "polyline",
                                             label=label, points=pts)
                elif sname in ("point",):
                    obj = ImportedObject(type="points", label=label,
                                         points=[[float(shape.get("cx", 0)), float(shape.get("cy", 0))]])
                elif sname in ("ellipse", "circle"):
                    cx, cy = float(shape.get("cx", 0)), float(shape.get("cy", 0))
                    rx = float(shape.get("rx", shape.get("r", 0)))
                    ry = float(shape.get("ry", shape.get("r", rx)))
                    theta = float(shape.get("theta", 0))
                    rotation = theta * 180.0 / 3.141592653589793 if abs(theta) <= 6.3 else theta
                    obj = ImportedObject(type="ellipse", label=label,
                                         ellipse=ellipse_from_points(cx, cy, rx, ry, rotation),
                                         points=[[cx, cy]], rotation=rotation)
                if obj is not None:
                    obj.attributes = attrs
                    frame.objects.append(obj)
            frames.append(frame)
        class_list = sorted(classes)
        sequence = ImportedSequence(
            name=os.path.splitext(os.path.basename(json_path))[0],
            frames=frames, width=frames[0].width if frames else 0,
            height=frames[0].height if frames else 0,
            annotation_type=guess_annotation_type([o for f in frames for o in f.objects]),
            labels=class_list,
        )
        return ImportBundle(format_key=self.key, sequences=[sequence], classes=class_list,
                            metadata={"json_path": json_path, "image_count": len(frames)})


class ViaExporter(BaseFormatExporter):
    key = "via"
    display_name = "VGG Image Annotator (VIA JSON)"
    media = "images"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        os.makedirs(export_dir, exist_ok=True)
        save_media = resolve_save_media(options)
        if save_media:
            os.makedirs(os.path.join(export_dir, "images"), exist_ok=True)
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        metadata = {}
        allocator = UniqueNameAllocator()
        media_copied = 0
        for idx, frame_info in enumerate(frames_data):
            frame_number = int(frame_info.get("frame_number", idx))
            image_path = resolve_frame_image_path(frame_info, save_media, frame_number)
            _stem, filename = frame_image_name(
                allocator, frame_info, idx, multi_video=multi,
                image_path=image_path, save_media=save_media,
                options=options, use_source_stem=True)
            dest = os.path.join(export_dir, "images", filename)
            if save_media and image_path and os.path.exists(image_path):
                copy_image_as(image_path, dest)
                media_copied += 1
            elif save_media:
                note_missing_source_image(self, frame_info, filename)
            regions = []
            ann = frame_info.get("annotations")
            if isinstance(ann, dict):
                ann = AnnotationData.from_dict(ann)
            if isinstance(ann, AnnotationData):
                if ann.classifications:
                    note_export_loss(
                        self, "VIA", "dropped frame classifications",
                        example=export_loss_example(
                            None, frame_number,
                            "labels=" + ",".join(ann.classifications)))
                note_frame_metadata_loss(
                    self, "VIA", ann, frame_number,
                    preserved=("classifications",))
                for obj in ann.sorted_objects():
                    shape = _object_to_via_shape(obj, self)
                    if shape is None:
                        supported = obj.type in (
                            "bbox", "polygon", "polyline", "points",
                            "ellipse")
                        note_export_loss(
                            self, "VIA",
                            "dropped object with empty or invalid geometry"
                            if supported else
                            "dropped unsupported object type",
                            obj_type=obj.type,
                            example=export_loss_example(obj, frame_number))
                        continue
                    _note_via_degradation(self, obj, frame_number)
                    region_attrs = {"label": obj.label}
                    region_attrs.update(clean_numeric_attributes(
                        obj.attributes, self, "VIA"))
                    regions.append({
                        "shape_attributes": shape,
                        "region_attributes": region_attrs,
                    })
            width = int(frame_info.get("width") or 0)
            height = int(frame_info.get("height") or 0)
            if image_path and (not width or not height):
                width, height = image_size(image_path)
            # VIA keys entries by filename+size; after transcoding the size
            # must be the exported file's size, not the source's.
            if save_media and os.path.exists(dest):
                file_size = os.path.getsize(dest)
            elif image_path and os.path.exists(image_path):
                file_size = os.path.getsize(image_path)
            else:
                file_size = 0
            key = f"{filename}{file_size}"
            metadata[key] = {
                "filename": filename,
                "size": file_size,
                "regions": regions,
                "file_attributes": {},
            }
        payload = {
            "_via_settings": {"ui": {"annotation_editor_height": 25}},
            "_via_img_metadata": metadata,
            "_via_attributes": {"region": {}, "file": {}},
        }
        # allow_nan=False: nested attribute inf/nan is already cleaned
        # above; anything else non-finite must fail loudly here rather
        # than write invalid Infinity/NaN JSON.  Serialize first so a
        # failure does not truncate a previous export.
        text = json.dumps(payload, indent=2, ensure_ascii=False,
                          allow_nan=False)
        with open(os.path.join(export_dir, "via_annotations.json"), "w", encoding="utf-8") as fh:
            fh.write(text)
        if options.get("attribute_schemas"):
            note_export_loss(
                self, "VIA",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "VIA")
        flush_missing_source_image_warnings(self, "VIA")
        warn_invalid_image_format(self, options, media_copied)


def _note_via_degradation(exporter, obj, frame_number) -> None:
    example = export_loss_example(obj, frame_number)
    if obj.type == "points" and obj.points and len(obj.points) > 1:
        note_export_loss(
            exporter, "VIA",
            "exported only the first point; remaining points dropped",
            obj_type=obj.type, example=example)
    if obj.type in ("polygon", "polyline") and obj.points:
        minimum = 3 if obj.type == "polygon" else 2
        if len(obj.points) < minimum:
            note_export_loss(
                exporter, "VIA",
                "exported object with insufficient points for its type",
                obj_type=obj.type, example=example)
    if obj.holes:
        note_export_loss(exporter, "VIA", "dropped polygon holes",
                         obj_type=obj.type, example=example)
    if obj.type != "ellipse" and obj.rotation:
        note_export_loss(exporter, "VIA", "dropped rotation",
                         obj_type=obj.type, example=example)
    if obj.attributes and "label" in obj.attributes:
        note_export_loss(
            exporter, "VIA",
            "object attribute named 'label' overwrote the exported label",
            obj_type=obj.type, example=example)
    note_object_metadata_loss(exporter, "VIA", obj,
                              preserved=("attributes",),
                              frame_number=frame_number)


def _object_to_via_shape(obj: AnnotationObject,
                         exporter=None) -> Optional[Dict[str, Any]]:
    if obj.type == "bbox" and obj.bbox:
        x1, y1, x2, y2 = obj.bbox
        return {"name": "rect", "x": float(x1), "y": float(y1),
                "width": float(x2) - float(x1), "height": float(y2) - float(y1)}
    if obj.type in ("polygon", "polyline") and obj.points:
        return {"name": "polygon" if obj.type == "polygon" else "polyline",
                "all_points_x": [float(p[0]) for p in obj.points],
                "all_points_y": [float(p[1]) for p in obj.points]}
    if obj.type == "points" and obj.points:
        p = obj.points[0] if len(obj.points) == 1 else obj.points
        if isinstance(p, list) and p and isinstance(p[0], list):
            p = p[0]
        return {"name": "point", "cx": float(p[0]), "cy": float(p[1])}
    if obj.type == "ellipse" and obj.ellipse:
        return {"name": "ellipse", "cx": float(obj.ellipse.get("cx", 0)),
                "cy": float(obj.ellipse.get("cy", 0)),
                "rx": float(obj.ellipse.get("rx", 0)),
                "ry": float(obj.ellipse.get("ry", 0)),
                "theta": finite_float(obj.ellipse.get("rotation", 0), 0.0, exporter, "rotation", "VIA") * 3.141592653589793 / 180.0}
    return None


class SuperviselyImporter(BaseImporter):
    key = "supervisely"
    display_name = "Supervisely 2D JSON (img + ann + meta.json)"
    extensions = [".json"]
    media = "images"
    description = "Supervisely project layout with meta.json and per-image annotation JSON."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        root = path if os.path.isdir(path) else os.path.dirname(path)
        ann_dir = None
        img_dir = None
        for candidate in ("ann", "annotations"):
            if os.path.isdir(os.path.join(root, candidate)):
                ann_dir = os.path.join(root, candidate)
                break
        for candidate in ("img", "images", "image"):
            if os.path.isdir(os.path.join(root, candidate)):
                img_dir = os.path.join(root, candidate)
                break
        if ann_dir is None:
            # Single annotation JSON
            if os.path.isfile(path):
                ann_files = [path]
            else:
                raise ValueError(f"No Supervisely ann/ directory under {root}")
        else:
            ann_files = sorted([os.path.join(ann_dir, n) for n in os.listdir(ann_dir)
                                if n.lower().endswith(".json")], key=natural_key)
        classes_meta = {}
        meta_path = os.path.join(root, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            for cls in meta.get("classes", []) or []:
                if isinstance(cls, dict) and cls.get("title"):
                    classes_meta[cls["title"]] = cls
        frames = []
        classes = set()
        for index, ann_path in enumerate(ann_files):
            with open(ann_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            stem = os.path.splitext(os.path.basename(ann_path))[0]
            image_path = None
            if img_dir:
                for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
                    candidate = os.path.join(img_dir, stem + ext)
                    if os.path.exists(candidate):
                        image_path = candidate
                        break
            width = int((data.get("size") or {}).get("width") or 0)
            height = int((data.get("size") or {}).get("height") or 0)
            frame = ImportedFrame(frame_number=index, image_path=image_path,
                                  width=width, height=height)
            for obj in data.get("objects", []) or []:
                label = str(obj.get("classTitle") or obj.get("class_title") or "")
                if not label:
                    continue
                classes.add(label)
                gtype = str(obj.get("geometryType") or obj.get("geometry_type") or "").lower()
                geom = obj.get("points") or {}
                exterior = geom.get("exterior") or []
                pts = [[float(p[0]), float(p[1])] for p in exterior if len(p) >= 2]
                attrs = (obj.get("geometry") or {}).get("attributes") or obj.get("attributes") or {}
                if gtype in ("rectangle", "bbox") and len(pts) >= 2:
                    x1, y1 = min(pts[0][0], pts[1][0]), min(pts[0][1], pts[1][1])
                    x2, y2 = max(pts[0][0], pts[1][0]), max(pts[0][1], pts[1][1])
                    frame.objects.append(ImportedObject(type="bbox", label=label,
                                                        bbox=[x1, y1, x2, y2], attributes=attrs))
                elif gtype == "polygon" and len(pts) >= 3:
                    frame.objects.append(ImportedObject(type="polygon", label=label,
                                                        points=pts, attributes=attrs))
                elif gtype == "polyline" and len(pts) >= 2:
                    frame.objects.append(ImportedObject(type="polyline", label=label,
                                                        points=pts, attributes=attrs))
                elif gtype in ("point", "points") and pts:
                    frame.objects.append(ImportedObject(type="points", label=label,
                                                        points=pts, attributes=attrs))
                elif gtype == "ellipse" and len(pts) >= 2:
                    cx, cy = pts[0]
                    rx, ry = abs(pts[1][0] - cx) / 2.0, abs(pts[1][1] - cy) / 2.0
                    frame.objects.append(ImportedObject(type="ellipse", label=label,
                                                        ellipse=ellipse_from_points(cx, cy, rx, ry),
                                                        points=[[cx, cy]], attributes=attrs))
            frames.append(frame)
        class_list = sorted(classes or set(classes_meta))
        schemas = {}
        for name, info in classes_meta.items():
            specs = []
            for key, val in (info.get("attributes") or {}).items():
                specs.append({"name": key, "input_type": "text", "default_value": ""})
            schemas[name] = normalize_attribute_schema(specs)
        sequence = ImportedSequence(
            name=os.path.basename(os.path.abspath(root)), frames=frames,
            width=frames[0].width if frames else 0, height=frames[0].height if frames else 0,
            annotation_type=guess_annotation_type([o for f in frames for o in f.objects]),
            labels=class_list,
        )
        return ImportBundle(format_key=self.key, sequences=[sequence], classes=class_list,
                            attribute_schemas=schemas,
                            metadata={"ann_count": len(ann_files)})


class SuperviselyExporter(BaseFormatExporter):
    key = "supervisely"
    display_name = "Supervisely 2D JSON (img + ann + meta.json)"
    media = "images"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        img_dir = os.path.join(export_dir, "img")
        ann_dir = os.path.join(export_dir, "ann")
        os.makedirs(ann_dir, exist_ok=True)
        save_media = resolve_save_media(options)
        if save_media:
            os.makedirs(img_dir, exist_ok=True)
        with open(os.path.join(export_dir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"classes": [{"title": name, "shape": "any"} for name in class_list]},
                      fh, indent=2)
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        schema = options.get("attribute_schemas") or {}
        allocator = UniqueNameAllocator()
        media_copied = 0
        for idx, frame_info in enumerate(frames_data):
            frame_number = int(frame_info.get("frame_number", idx))
            image_path = resolve_frame_image_path(frame_info, save_media, frame_number)
            # ann/<stem>.json pairs with img/<filename> by stem, so the
            # stem itself must be unique (case-insensitive) even when
            # save_media=False keeps a.jpg and a.png side by side.
            stem, filename = frame_image_name(
                allocator, frame_info, idx, multi_video=multi,
                image_path=image_path, save_media=save_media,
                options=options, prefix="", unique_stem=True)
            if save_media and image_path and os.path.exists(image_path):
                # Always overwrite: an exists-guard would silently keep a
                # stale image from a previous export into the same dir.
                copy_image_as(image_path, os.path.join(img_dir, filename))
                media_copied += 1
            elif save_media:
                note_missing_source_image(self, frame_info, filename)
            width, height = exported_image_size(frame_info, image_path)
            objects = []
            ann = frame_info.get("annotations")
            if isinstance(ann, dict):
                ann = AnnotationData.from_dict(ann)
            if isinstance(ann, AnnotationData):
                if ann.classifications:
                    note_export_loss(
                        self, "Supervisely",
                        "dropped frame classifications",
                        example=export_loss_example(
                            None, frame_number,
                            "labels=" + ",".join(ann.classifications)))
                note_frame_metadata_loss(
                    self, "Supervisely", ann, frame_number,
                    preserved=("classifications",))
                for obj in ann.sorted_objects():
                    geom = _object_to_supervisely(obj, self)
                    if geom is None:
                        supported = obj.type in (
                            "bbox", "polygon", "polyline", "points",
                            "ellipse")
                        note_export_loss(
                            self, "Supervisely",
                            "dropped object with empty or invalid geometry"
                            if supported else
                            "dropped unsupported object type",
                            obj_type=obj.type,
                            example=export_loss_example(obj, frame_number))
                        continue
                    if class_list and obj.label not in class_list:
                        note_export_loss(
                            self, "Supervisely",
                            "exported object label not in the class "
                            "list (not declared in meta.json)",
                            example=export_loss_example(
                                obj, frame_number))
                    _note_supervisely_degradation(self, obj, frame_number)
                    objects.append(geom)
            payload = {
                "size": {"width": width, "height": height},
                "objects": objects,
            }
            with open(os.path.join(ann_dir, stem + ".json"), "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
        if schema:
            note_export_loss(
                self, "Supervisely",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "Supervisely")
        flush_missing_source_image_warnings(self, "Supervisely")
        warn_invalid_image_format(self, options, media_copied)


def _note_supervisely_degradation(exporter, obj, frame_number) -> None:
    example = export_loss_example(obj, frame_number)
    if obj.type in ("polygon", "polyline") and obj.points:
        minimum = 3 if obj.type == "polygon" else 2
        if len(obj.points) < minimum:
            note_export_loss(
                exporter, "Supervisely",
                "exported object with insufficient points for its type",
                obj_type=obj.type, example=example)
    if obj.holes:
        note_export_loss(exporter, "Supervisely",
                         "dropped polygon holes (interior rings)",
                         obj_type=obj.type, example=example)
    if obj.rotation:
        note_export_loss(exporter, "Supervisely", "dropped rotation",
                         obj_type=obj.type, example=example)
    nested = [name for name, value in (obj.attributes or {}).items()
              if isinstance(value, (dict, list))]
    if nested:
        note_export_loss(
            exporter, "Supervisely",
            "dropped nested (dict/list) object attributes",
            obj_type=obj.type,
            example=export_loss_example(
                obj, frame_number, "fields=" + ",".join(nested)))
    # Scalar attributes survive; nested ones are noted above, so the
    # attributes field itself is not double-counted as metadata.
    note_object_metadata_loss(exporter, "Supervisely", obj,
                              preserved=("attributes",),
                              frame_number=frame_number)


def _object_to_supervisely(obj: AnnotationObject,
                           exporter=None) -> Optional[Dict[str, Any]]:
    attrs = {k: v for k, v in clean_numeric_attributes(
        obj.attributes, exporter, "Supervisely").items()
        if not isinstance(v, (dict, list))}
    base = {"classTitle": obj.label, "geometry": {"attributes": attrs}}
    if obj.type == "bbox" and obj.bbox:
        x1, y1, x2, y2 = obj.bbox
        return {**base, "geometryType": "rectangle",
                "points": {"exterior": [[float(x1), float(y1)], [float(x2), float(y2)]],
                           "interior": []}}
    if obj.type in ("polygon", "polyline") and obj.points:
        return {**base, "geometryType": obj.type,
                "points": {"exterior": [[float(p[0]), float(p[1])] for p in obj.points],
                           "interior": []}}
    if obj.type == "points" and obj.points:
        return {**base, "geometryType": "points",
                "points": {"exterior": [[float(p[0]), float(p[1])] for p in obj.points]}}
    if obj.type == "ellipse" and obj.ellipse:
        cx, cy = float(obj.ellipse.get("cx", 0)), float(obj.ellipse.get("cy", 0))
        rx, ry = float(obj.ellipse.get("rx", 0)), float(obj.ellipse.get("ry", 0))
        return {**base, "geometryType": "ellipse",
                "points": {"exterior": [[cx - rx, cy - ry], [cx + rx, cy + ry]]}}
    return None


class CsvImporter(BaseImporter):
    key = "generic_csv"
    display_name = "Generic CSV (image,label,x1,y1,x2,y2)"
    extensions = [".csv", ".txt"]
    media = "images"
    description = "Flat CSV/TSV with image path, label, box or polygon points."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        root = path if os.path.isdir(path) else os.path.dirname(path)
        csv_path = path
        if os.path.isdir(path):
            candidates = [os.path.join(path, n) for n in os.listdir(path)
                          if n.lower().endswith((".csv", ".txt"))]
            if not candidates:
                raise ValueError(f"No CSV found under {path}")
            csv_path = sorted(candidates, key=natural_key)[0]
        rows = []
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
            sample = fh.read(2048)
            fh.seek(0)
            delimiter = "\t" if "\t" in sample and "," not in sample.splitlines()[0] else ","
            rows = list(csv.DictReader(fh, delimiter=delimiter))
        frames: Dict[Any, ImportedFrame] = {}
        classes = set()
        for index, row in enumerate(rows):
            normalized = {str(k).strip().lower(): v for k, v in row.items() if k}
            image = normalized.get("image") or normalized.get("filename") or normalized.get("file") or ""
            label = normalized.get("label") or normalized.get("class") or normalized.get("category") or "object"
            frame_key = normalized.get("frame") or normalized.get("frame_number") or image or index
            try:
                frame_number = int(float(frame_key))
            except (TypeError, ValueError):
                frame_number = index
            frame = frames.setdefault(frame_key, ImportedFrame(frame_number=frame_number))
            if not frame.image_path and image:
                frame.image_path = _image_index(root, image)
            classes.add(label)
            if all(k in normalized for k in ("x1", "y1", "x2", "y2")):
                try:
                    bbox = [float(normalized["x1"]), float(normalized["y1"]),
                            float(normalized["x2"]), float(normalized["y2"])]
                except (TypeError, ValueError):
                    continue
                frame.objects.append(ImportedObject(type="bbox", label=label, bbox=bbox))
            elif normalized.get("points"):
                try:
                    raw = json.loads(normalized["points"])
                    pts = [[float(p[0]), float(p[1])] for p in raw]
                except Exception:
                    continue
                frame.objects.append(ImportedObject(type="polygon", label=label, points=pts))
        ordered = list(frames.values())
        ordered.sort(key=lambda f: f.frame_number)
        classes = sorted(classes)
        sequence = ImportedSequence(name=os.path.basename(os.path.abspath(root)), frames=ordered,
                                    annotation_type=guess_annotation_type([o for f in ordered for o in f.objects]),
                                    labels=classes)
        return ImportBundle(format_key=self.key, sequences=[sequence], classes=classes,
                            metadata={"csv_path": csv_path, "row_count": len(rows)})


def _note_csv_degradation(exporter, obj, frame_number,
                          points_only: bool = False) -> None:
    example = export_loss_example(obj, frame_number)
    if points_only:
        note_export_loss(
            exporter, "generic CSV",
            "exported points without the object type or other geometry",
            obj_type=obj.type, example=example)
    elif obj.type != "bbox":
        note_export_loss(
            exporter, "generic CSV",
            "reduced object geometry to its bounding box",
            obj_type=obj.type, example=example)
    if obj.holes:
        note_export_loss(exporter, "generic CSV",
                         "dropped polygon holes",
                         obj_type=obj.type, example=example)
    if obj.rotation:
        note_export_loss(exporter, "generic CSV", "dropped rotation",
                         obj_type=obj.type, example=example)
    if obj.type == "keypoint" and obj.keypoints and any(
            isinstance(kp, dict) and (kp.get("name") or "v" in kp)
            for kp in obj.keypoints):
        note_export_loss(
            exporter, "generic CSV",
            "dropped keypoint names and visibility (v)",
            obj_type=obj.type, example=example)
    if obj.attributes:
        note_export_loss(exporter, "generic CSV",
                         "dropped object attributes",
                         obj_type=obj.type, example=example)
    note_object_metadata_loss(
        exporter, "generic CSV", obj,
        preserved=("attributes", "z_order", "occluded"),
        frame_number=frame_number)


class CsvExporter(BaseFormatExporter):
    key = "generic_csv"
    display_name = "Generic CSV (image,label,x1,y1,x2,y2)"
    media = "images"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        os.makedirs(export_dir, exist_ok=True)
        save_media = resolve_save_media(options)
        if save_media:
            os.makedirs(os.path.join(export_dir, "images"), exist_ok=True)
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        rows = []
        allocator = UniqueNameAllocator()
        media_copied = 0
        for idx, frame_info in enumerate(frames_data):
            frame_number = int(frame_info.get("frame_number", idx))
            image_path = resolve_frame_image_path(frame_info, save_media, frame_number)
            _stem, name = frame_image_name(
                allocator, frame_info, idx, multi_video=multi,
                image_path=image_path, save_media=save_media,
                options=options, use_source_stem=True)
            if save_media and image_path and os.path.exists(image_path):
                copy_image_as(image_path,
                              os.path.join(export_dir, "images", name))
                media_copied += 1
            elif save_media:
                note_missing_source_image(self, frame_info, name)
            ann = frame_info.get("annotations")
            if isinstance(ann, dict):
                ann = AnnotationData.from_dict(ann)
            if isinstance(ann, AnnotationData):
                if ann.classifications:
                    note_export_loss(
                        self, "generic CSV",
                        "dropped frame classifications",
                        example=export_loss_example(
                            None, frame_number,
                            "labels=" + ",".join(ann.classifications)))
                note_frame_metadata_loss(
                    self, "generic CSV", ann, frame_number,
                    preserved=("classifications",))
                for obj in ann.sorted_objects():
                    bbox = obj.get_bbox()
                    z_order = finite_int(obj.z_order or 0, 0, self,
                                         "z_order", "generic CSV")
                    if bbox:
                        import math
                        if not all(math.isfinite(float(v)) for v in bbox):
                            note_export_loss(
                                self, "generic CSV",
                                "dropped object with empty or invalid "
                                "geometry (non-finite bbox coordinates)",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_number))
                            continue
                        _note_csv_degradation(self, obj, frame_number)
                        rows.append([name, obj.label, bbox[0], bbox[1], bbox[2], bbox[3],
                                     z_order, 1 if obj.occluded else 0])
                    elif obj.points:
                        _note_csv_degradation(self, obj, frame_number,
                                              points_only=True)
                        rows.append([name, obj.label, "", "", "", "",
                                     z_order, 1 if obj.occluded else 0,
                                     json.dumps(obj.points)])
                    else:
                        supported = obj.type in (
                            "bbox", "polygon", "polyline", "points",
                            "ellipse", "cuboid", "obb", "keypoint")
                        note_export_loss(
                            self, "generic CSV",
                            "dropped object with empty or invalid geometry"
                            if supported else
                            "dropped unsupported object type",
                            obj_type=obj.type,
                            example=export_loss_example(obj, frame_number))
        with open(os.path.join(export_dir, "annotations.csv"), "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image", "label", "x1", "y1", "x2", "y2", "z_order", "occluded", "points"])
            writer.writerows(rows)
        if options.get("attribute_schemas"):
            note_export_loss(
                self, "generic CSV",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "generic CSV")
        flush_missing_source_image_warnings(self, "generic CSV")
        warn_invalid_image_format(self, options, media_copied)


class Z2YYJsonImporter(BaseImporter):
    key = "z2yy_json"
    display_name = "Z2YY Native JSON (full fidelity)"
    extensions = [".json"]
    media = "both"
    description = "Lossless Z2YY annotation export (all shapes, attributes, z_order, cuboids)."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        root = path if os.path.isdir(path) else os.path.dirname(path)
        json_path = path
        if os.path.isdir(path):
            candidates = [os.path.join(path, n) for n in os.listdir(path) if n.lower().endswith(".json")]
            if not candidates:
                raise ValueError(f"No Z2YY JSON found under {path}")
            json_path = sorted(candidates, key=natural_key)[0]
        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        schemas = {name: normalize_attribute_schema(specs)
                   for name, specs in (payload.get("attribute_schemas") or {}).items()}
        frames = []
        classes = set(payload.get("classes") or [])
        for index, raw in enumerate(payload.get("frames", []) or []):
            frame_number = int(raw.get("frame_number", index))
            ann = AnnotationData.from_dict(raw.get("annotations") or {})
            objects = []
            for obj in ann.objects:
                objects.append(ImportedObject(
                    type=obj.type, label=obj.label, bbox=obj.bbox, points=obj.points or [],
                    ellipse=obj.ellipse, cuboid=obj.cuboid, keypoints=obj.keypoints,
                    attributes=obj.attributes, z_order=obj.z_order or 0,
                    occluded=obj.occluded, outside=obj.outside, rotation=obj.rotation,
                    group=obj.group, source=obj.source, score=obj.score,
                    track_id=obj.track_id, holes=obj.holes, point_cloud=obj.point_cloud,
                ))
                classes.add(obj.label)
            image = raw.get("image")
            image_path = os.path.join(root, image) if image else None
            if image_path and not os.path.exists(image_path):
                image_path = _image_index(root, image)
            frames.append(ImportedFrame(
                frame_number=frame_number, objects=objects,
                classifications=ann.classifications,
                image_path=image_path,
                width=int(raw.get("width") or 0), height=int(raw.get("height") or 0),
            ))
        all_objects = [o for f in frames for o in f.objects]
        sequence = ImportedSequence(
            name=payload.get("name") or os.path.splitext(os.path.basename(json_path))[0],
            frames=frames, width=frames[0].width if frames else 0,
            height=frames[0].height if frames else 0,
            annotation_type=payload.get("annotation_type") or guess_annotation_type(all_objects),
            labels=sorted(classes),
        )
        return ImportBundle(format_key=self.key, sequences=[sequence],
                            classes=sorted(classes), attribute_schemas=schemas,
                            metadata={"json_path": json_path, "frame_count": len(frames)})


def _clean_z2yy_value(value: Any, exporter: Any, name: str) -> Any:
    """Copy ``value`` without non-finite floats, warning once per name.

    clean_numeric_attributes is dict-shaped (attribute name -> value);
    a dict is cleaned directly so warnings name the actual attribute /
    schema class, anything else (a schema list, a mutated non-dict
    attributes field) is wrapped under ``name`` so nested inf/nan is
    still replaced with null instead of reaching the JSON writer.
    """
    if isinstance(value, dict):
        return clean_numeric_attributes(value, exporter, "Z2YY JSON")
    return clean_numeric_attributes(
        {name: value}, exporter, "Z2YY JSON").get(name)


class Z2YYJsonExporter(BaseFormatExporter):
    key = "z2yy_json"
    display_name = "Z2YY Native JSON (full fidelity)"
    media = "both"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        os.makedirs(export_dir, exist_ok=True)
        save_media = resolve_save_media(options)
        images_dir = os.path.join(export_dir, "images")
        if save_media:
            os.makedirs(images_dir, exist_ok=True)
        payload = {
            "format": "z2yy_json",
            "version": 1,
            "name": options.get("name") or "z2yy_export",
            "classes": class_list,
            # Schemas are free-form (a spec default_value can carry
            # inf/nan); clean a copy so the caller's options are not
            # mutated and no Infinity/NaN token reaches the file.
            "attribute_schemas": _clean_z2yy_value(
                options.get("attribute_schemas") or {}, self,
                "attribute_schemas"),
            "frames": [],
        }
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        allocator = UniqueNameAllocator()
        media_copied = 0
        for idx, frame_info in enumerate(frames_data):
            frame_number = int(frame_info.get("frame_number", idx))
            ann = frame_info.get("annotations")
            if isinstance(ann, dict):
                ann = AnnotationData.from_dict(ann)
            if not isinstance(ann, AnnotationData):
                ann = AnnotationData.empty()
            image_name = None
            image_path = resolve_frame_image_path(frame_info, save_media, frame_number)
            if image_path and (os.path.exists(image_path) or not save_media):
                # save_media=False keeps the source filename/extension:
                # nothing was transcoded, so the reference must name the
                # original file the user still has.
                _stem, filename = frame_image_name(
                    allocator, frame_info, idx, multi_video=multi,
                    image_path=image_path, save_media=save_media,
                    options=options, prefix="")
                image_name = f"images/{filename}"
                if save_media:
                    copy_image_as(image_path,
                                  os.path.join(export_dir, image_name))
                    media_copied += 1
            else:
                note_missing_source_image(self, frame_info)
            frame_width, frame_height = exported_image_size(
                frame_info, image_path)
            # to_dict shares the attribute dicts with the live
            # annotation; replace them on the copy with cleaned ones
            # (object attributes and frame_attributes, the latter
            # under "attributes") so non-finite values are dropped /
            # nulled with a warning, never written as Infinity/NaN,
            # and the source annotation is not mutated.
            ann_dict = ann.to_dict()
            for obj_dict in ann_dict.get("objects") or []:
                if isinstance(obj_dict, dict) and obj_dict.get("attributes"):
                    obj_dict["attributes"] = _clean_z2yy_value(
                        obj_dict["attributes"], self, "attributes")
            if ann_dict.get("attributes"):
                ann_dict["attributes"] = _clean_z2yy_value(
                    ann_dict["attributes"], self, "attributes")
            payload["frames"].append({
                "frame_number": idx if multi else frame_number,
                "source_frame_number": frame_number,
                "video_uuid": frame_info.get("video_uuid"),
                "width": frame_width,
                "height": frame_height,
                "image": image_name,
                "annotations": ann_dict,
            })
        # allow_nan=False: attributes / frame_attributes / schemas are
        # cleaned above; anything else non-finite (coordinates, score)
        # must fail loudly here rather than write invalid
        # Infinity/NaN JSON.  Serialize first so a failure does not
        # truncate a previous export.
        text = json.dumps(payload, indent=2, ensure_ascii=False,
                          allow_nan=False)
        with open(os.path.join(export_dir, "annotations.json"), "w", encoding="utf-8") as fh:
            fh.write(text)
        flush_missing_source_image_warnings(
            self, "Z2YY JSON",
            detail="frames were exported without an image reference")
        warn_invalid_image_format(self, options, media_copied)
