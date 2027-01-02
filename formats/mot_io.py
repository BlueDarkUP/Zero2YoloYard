"""MOTChallenge / MOT CSV importer & exporter."""

from __future__ import annotations

import configparser
import csv
import os
import shutil
from typing import Any, Dict, List, Optional

from .base import (
    resolve_frame_image_path,
    resolve_save_media,
    BaseFormatExporter,
    BaseImporter,
    copy_image_as,
    exported_image_size,
    finite_float,
    finite_int,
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
    natural_key,
)


def _read_seqinfo(root: str) -> Dict[str, Any]:
    info = {}
    ini = os.path.join(root, "seqinfo.ini")
    if os.path.exists(ini):
        parser = configparser.ConfigParser()
        parser.read(ini)
        if parser.has_section("Sequence"):
            section = parser["Sequence"]
            info = {
                "name": section.get("name"),
                "frame_count": section.getint("seqLength", fallback=0),
                "width": section.getint("imWidth", fallback=0),
                "height": section.getint("imHeight", fallback=0),
                "fps": float(section.get("frameRate", fallback=0) or 0),
            }
    return info


def _find_gt_file(root: str) -> Optional[str]:
    candidates = [
        os.path.join(root, "gt", "gt.txt"),
        os.path.join(root, "gt.txt"),
        os.path.join(root, "groundtruth.txt"),
        os.path.join(root, "gt", "gt.csv"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if name.lower() in ("gt.txt", "groundtruth.txt", "gt.csv"):
                return os.path.join(dirpath, name)
    return None


def _load_classes(root: str, options: Dict[str, Any]) -> Dict[int, str]:
    classes = {}
    if options.get("classes"):
        raw = options["classes"]
        if isinstance(raw, list):
            classes = {i + 1: str(name) for i, name in enumerate(raw)}
        elif isinstance(raw, dict):
            classes = {int(k): str(v) for k, v in raw.items()}
    if classes:
        return classes
    for rel in ("det/classes.txt", "classes.txt", "labels.txt", "class_labels.txt"):
        path = os.path.join(root, rel)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                names = [line.strip() for line in fh if line.strip()]
            return {i + 1: name for i, name in enumerate(names)}
    return {}


class MotImporter(BaseImporter):
    key = "mot"
    display_name = "MOTChallenge (MOT15/16/17/20, gt.txt)"
    extensions = [".txt", ".csv"]
    media = "both"
    description = "MOTChallenge ground-truth sequences: frame, id, x, y, w, h, conf, class, visibility."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        root = path if os.path.isdir(path) else os.path.dirname(path)
        gt_path = path if os.path.isfile(path) and path.lower().endswith((".txt", ".csv")) else _find_gt_file(root)
        if not gt_path:
            raise ValueError(f"No MOT ground-truth file found under {path}")
        info = _read_seqinfo(root)
        class_map = _load_classes(root, options)
        default_label = str(options.get("default_label") or "object")
        frame_offset = int(options.get("frame_offset", -1))
        frames: Dict[int, ImportedFrame] = {}
        classes = set()
        warnings = []
        is_csv = gt_path.lower().endswith(".csv")
        with open(gt_path, "r", encoding="utf-8-sig", newline="") as fh:
            if is_csv:
                rows = list(csv.reader(fh))
                if rows and any(c.strip().lower() in ("frame", "frame_id") for c in rows[0]):
                    rows = rows[1:]
            else:
                rows = []
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    rows.append([part.strip() for part in line.replace("\t", ",").split(",")])
        for parts in rows:
            if len(parts) < 6:
                continue
            try:
                source_frame = int(float(parts[0]))
                track_id = int(float(parts[1]))
                x, y, w, h = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
                confidence = float(parts[6]) if len(parts) > 6 and parts[6] not in ("", "-1") else 1.0
                class_id = int(float(parts[7])) if len(parts) > 7 and parts[7] not in ("", "-1") else 0
                visibility = float(parts[8]) if len(parts) > 8 and parts[8] != "" else 1.0
            except (TypeError, ValueError, OverflowError):
                continue
            import math
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                continue
            if not math.isfinite(confidence):
                confidence = 1.0
            if not math.isfinite(visibility):
                visibility = 1.0
            frame_number = source_frame + frame_offset
            if class_map:
                label = class_map.get(class_id) or options.get("class_name") or default_label
            elif class_id > 0:
                label = options.get("class_name") or f"class_{class_id}"
            else:
                label = options.get("class_name") or default_label
            if class_map:
                classes.add(label)
            frame = frames.setdefault(frame_number, ImportedFrame(frame_number=frame_number))
            frame.objects.append(ImportedObject(
                type="bbox", label=label, bbox=[x, y, x + w, y + h],
                track_id=track_id, score=confidence,
                attributes={
                    "mot_class_id": class_id,
                    "visibility": visibility,
                    "confidence": confidence,
                },
            ))
            image_path = os.path.join(root, "img1", f"{source_frame:06d}.jpg")
            if os.path.exists(image_path):
                frame.image_path = image_path
        if not frames:
            raise ValueError("MOT file contains no parsable annotations")
        frame_count = max(info.get("frame_count") or 0, max(frames) + 1)
        for number in range(frame_count):
            frames.setdefault(number, ImportedFrame(frame_number=number))
        image_dir = os.path.join(root, "img1")
        if os.path.isdir(image_dir):
            for name in sorted(os.listdir(image_dir), key=natural_key):
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    try:
                        source_frame = int(os.path.splitext(name)[0])
                    except ValueError:
                        continue
                    number = source_frame + frame_offset
                    if number in frames:
                        frames[number].image_path = os.path.join(image_dir, name)
        else:
            warnings.append("MOT sequence has no img1/ image directory; annotations can only be attached to an existing video")
        if not classes:
            classes = {o.label for f in frames.values() for o in f.objects if o.label}
        classes = sorted(classes)
        if not class_map:
            warnings.append("MOT class ids were not mapped to names; using default label/class_N")
        sequence = ImportedSequence(
            name=options.get("name") or info.get("name") or os.path.basename(os.path.abspath(root)),
            frames=[frames[k] for k in sorted(frames)],
            width=int(info.get("width") or 0), height=int(info.get("height") or 0),
            fps=float(info.get("fps") or 0), frame_count=frame_count,
            annotation_type="detection", labels=classes,
        )
        return ImportBundle(
            format_key=self.key, sequences=[sequence], classes=classes,
            warnings=warnings,
            metadata={"gt_path": gt_path, "frame_offset": frame_offset,
                      "csv": is_csv, "sequence_info": info},
        )


def _note_mot_degradation(exporter, obj, frame_number,
                          class_index) -> None:
    example = export_loss_example(obj, frame_number)
    if obj.type != "bbox":
        note_export_loss(
            exporter, "MOTChallenge",
            "reduced object geometry to its bounding box",
            obj_type=obj.type, example=example)
    if obj.holes:
        note_export_loss(exporter, "MOTChallenge",
                         "dropped polygon holes",
                         obj_type=obj.type, example=example)
    if obj.rotation:
        note_export_loss(exporter, "MOTChallenge", "dropped rotation",
                         obj_type=obj.type, example=example)
    if obj.label not in class_index:
        note_export_loss(
            exporter, "MOTChallenge",
            "exported object label not in the class list as class_id 0",
            obj_type=obj.type, example=example)
    if obj.track_id is None:
        note_export_loss(
            exporter, "MOTChallenge",
            "assigned a synthetic track_id (object had none)",
            obj_type=obj.type, example=example)
    extra_attrs = [n for n in (obj.attributes or {})
                   if n != "visibility"]
    if extra_attrs:
        note_export_loss(
            exporter, "MOTChallenge",
            "dropped object attributes (only visibility is kept)",
            obj_type=obj.type,
            example=export_loss_example(
                obj, frame_number,
                "fields=" + ",".join(extra_attrs)))
    note_object_metadata_loss(
        exporter, "MOTChallenge", obj,
        preserved=("attributes", "score", "track_id"),
        frame_number=frame_number)


class MotExporter(BaseFormatExporter):
    key = "mot"
    display_name = "MOTChallenge (gt/gt.txt + img1)"
    media = "images"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        media_copied = 0
        os.makedirs(os.path.join(export_dir, "gt"), exist_ok=True)
        save_media = resolve_save_media(options)
        if save_media:
            os.makedirs(os.path.join(export_dir, "img1"), exist_ok=True)
        from .base import is_multi_video
        multi = is_multi_video(frames_data)
        class_index = {name: i + 1 for i, name in enumerate(class_list)}
        rows = []
        max_frame = 0
        # Duplicate frame numbers would overwrite img1/<frame>.jpg and
        # merge both frames' gt rows into one frame.  Keep the first
        # occurrence (and every non-duplicate) at its original number;
        # later duplicates get fresh numbers past the maximum, so gt
        # rows and images stay one-to-one.  (Multi-video already uses
        # the sequence index.)
        out_frame_nums: List[int] = []
        if multi:
            out_frame_nums = list(range(len(frames_data)))
        else:
            numbers = [int(f.get("frame_number", i))
                       for i, f in enumerate(frames_data)]
            next_fresh = max(numbers, default=-1) + 1
            seen_numbers = set()
            for number in numbers:
                if number in seen_numbers:
                    out_frame_nums.append(next_fresh)
                    next_fresh += 1
                else:
                    seen_numbers.add(number)
                    out_frame_nums.append(number)
            if len(seen_numbers) != len(numbers):
                self.last_warnings.append(
                    "Duplicate frame numbers in export; later duplicates "
                    "were assigned fresh MOT frame numbers past the "
                    "maximum so gt rows and img1 images do not merge or "
                    "overwrite each other.")
        for idx, frame_info in enumerate(frames_data):
            frame_number = int(frame_info.get("frame_number", idx))
            out_frame_num = out_frame_nums[idx]
            max_frame = max(max_frame, out_frame_num)
            ann = frame_info.get("annotations")
            from annotation_model import AnnotationData
            if isinstance(ann, dict):
                ann = AnnotationData.from_dict(ann)
            if not isinstance(ann, AnnotationData):
                continue
            if ann.classifications:
                note_export_loss(
                    self, "MOTChallenge", "dropped frame classifications",
                    example=export_loss_example(
                        None, frame_number,
                        "labels=" + ",".join(ann.classifications)))
            note_frame_metadata_loss(
                self, "MOTChallenge", ann, frame_number,
                preserved=("classifications",))
            objects = []
            for obj in ann.sorted_objects():
                if obj.type in ("bbox", "obb", "cuboid", "ellipse",
                                "polygon"):
                    objects.append(obj)
                else:
                    note_export_loss(
                        self, "MOTChallenge",
                        "dropped unsupported object type",
                        obj_type=obj.type,
                        example=export_loss_example(obj, frame_number))
            for oi, obj in enumerate(objects):
                bbox = obj.get_bbox()
                if not bbox:
                    note_export_loss(
                        self, "MOTChallenge",
                        "dropped object with empty or invalid geometry",
                        obj_type=obj.type,
                        example=export_loss_example(obj, frame_number))
                    continue
                x1, y1, x2, y2 = bbox
                import math
                if not all(math.isfinite(float(v))
                           for v in (x1, y1, x2, y2)):
                    note_export_loss(
                        self, "MOTChallenge",
                        "dropped object with empty or invalid geometry "
                        "(non-finite bbox coordinates)",
                        obj_type=obj.type,
                        example=export_loss_example(obj, frame_number))
                    continue
                _note_mot_degradation(self, obj, frame_number,
                                      class_index)
                track_id = obj.track_id
                if track_id is None:
                    try:
                        track_id = int(str(obj.id).split("_")[-1])
                    except (TypeError, ValueError):
                        track_id = oi + 1
                class_id = class_index.get(obj.label, 0)
                # Numeric attributes may carry inf/nan as floats or as
                # strings ('inf', '1e999'); fall back to the defaults
                # with a warning instead of writing inf/nan tokens
                # (or crashing on int(inf) for track_id).
                conf = finite_float(obj.score, 1.0, self, "score",
                                    "MOTChallenge")
                visibility = finite_float(
                    (obj.attributes or {}).get("visibility", 1.0), 1.0,
                    self, "visibility", "MOTChallenge")
                rows.append((out_frame_num + 1,
                             finite_int(track_id, oi + 1, self,
                                        "track_id", "MOTChallenge"),
                             x1, y1,
                             float(x2) - float(x1), float(y2) - float(y1),
                             conf, class_id, visibility))
            if save_media:
                image_path = resolve_frame_image_path(frame_info, save_media, frame_number)
                if image_path and os.path.exists(image_path):
                    # MOT img1 is JPEG by specification (seqinfo imExt=.jpg):
                    # transcode for real instead of copying other bytes in.
                    copy_image_as(
                        image_path,
                        os.path.join(export_dir, "img1",
                                     f"{out_frame_num + 1:06d}.jpg"))
                    media_copied += 1
                else:
                    note_missing_source_image(
                        self, frame_info,
                        f"img1/{out_frame_num + 1:06d}.jpg")
        rows.sort(key=lambda r: (r[0], r[1]))
        with open(os.path.join(export_dir, "gt", "gt.txt"), "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            for row in rows:
                writer.writerow([
                    row[0], row[1], f"{row[2]:.2f}", f"{row[3]:.2f}",
                    f"{row[4]:.2f}", f"{row[5]:.2f}", f"{row[6]:.2f}",
                    row[7], f"{row[8]:.4f}", -1, -1, -1,
                ])
        width = 0
        height = 0
        for frame in frames_data:
            # Peek (labels-only) or ensure (media) for the display
            # size; missing recorded dimensions fall back to the
            # source image instead of a fabricated 1920x1080.
            image_path = resolve_frame_image_path(
                frame, save_media, int(frame.get("frame_number", 0)))
            width, height = exported_image_size(
                frame,
                image_path if image_path and os.path.exists(image_path)
                else None)
            if width and height:
                break
        with open(os.path.join(export_dir, "seqinfo.ini"), "w", encoding="utf-8") as fh:
            fh.write("[Sequence]\n")
            fh.write(f"name={options.get('name') or 'z2yy_mot'}\n")
            fh.write(f"imDir=img1\n")
            fh.write(f"frameRate={int(options.get('fps') or 30)}\n")
            fh.write(f"seqLength={max_frame + 1}\n")
            fh.write(f"imWidth={width}\nimHeight={height}\n")
            fh.write("imExt=.jpg\n")
        with open(os.path.join(export_dir, "classes.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(class_list))
        if options.get("attribute_schemas"):
            note_export_loss(
                self, "MOTChallenge",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "MOTChallenge")
        flush_missing_source_image_warnings(self, "MOTChallenge")
        warn_locked_image_format(self, options, ".jpg", "MOTChallenge",
                                 media_copied)
