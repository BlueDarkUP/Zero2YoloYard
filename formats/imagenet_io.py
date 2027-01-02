"""ImageNet classification folder / TXT importer & exporter."""

from __future__ import annotations

import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    resolve_frame_image_path,
    resolve_save_media,
    BaseFormatExporter,
    BaseImporter,
    UniqueNameAllocator,
    copy_image_as,
    export_loss_example,
    flush_export_loss_warnings,
    flush_missing_source_image_warnings,
    frame_image_name,
    note_export_loss,
    note_frame_metadata_loss,
    note_missing_source_image,
    space_delimited_label,
    warn_label_rename_collisions,
    warn_label_whitespace,
    warn_invalid_image_format,
    ImportBundle,
    ImportedFrame,
    ImportedSequence,
    image_size,
    natural_key,
)


def _load_synset_words(root: str) -> Dict[str, str]:
    mapping = {}
    candidates = [os.path.join(root, "synset_words.txt"),
                  os.path.join(root, "LOC_synset_mapping.txt"),
                  os.path.join(root, "classes.txt")]
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 1)
                if len(parts) == 2:
                    code, description = parts
                    name = description.split(",")[0].strip().replace(" ", "_")
                    mapping[code] = name or code
                else:
                    mapping[parts[0]] = parts[0]
        break
    return mapping


class ImageNetImporter(BaseImporter):
    key = "imagenet"
    display_name = "ImageNet (class folders / synset dirs)"
    extensions = [".jpg", ".jpeg", ".png", ".JPEG"]
    media = "images"
    description = "ImageNet-style classification folders (optionally with synset_words.txt)."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        options = options or {}
        root = path if os.path.isdir(path) else os.path.dirname(path)
        mapping = _load_synset_words(root)
        max_images = int(options.get("max_images") or 0)
        extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jpeg")
        images = []
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if name.lower().endswith(extensions):
                    images.append(os.path.join(dirpath, name))
        images.sort(key=lambda p: natural_key(os.path.relpath(p, root)))
        if not images:
            raise ValueError(f"No ImageNet images found under {root}")
        if max_images:
            images = images[:max_images]
        frames = []
        class_names = []
        for index, image_path in enumerate(images):
            rel = os.path.relpath(image_path, root).replace("\\", "/")
            parts = rel.split("/")
            raw_class = parts[-2] if len(parts) >= 2 else os.path.splitext(os.path.basename(image_path))[0]
            class_name = mapping.get(raw_class, raw_class)
            if class_name not in class_names:
                class_names.append(class_name)
            width, height = image_size(image_path)
            frames.append(ImportedFrame(
                frame_number=index, image_path=image_path,
                classifications=[class_name], width=width, height=height,
            ))
        class_names = sorted(class_names)
        sequence = ImportedSequence(
            name=options.get("name") or os.path.basename(os.path.abspath(root)),
            frames=frames, width=frames[0].width if frames else 0,
            height=frames[0].height if frames else 0,
            annotation_type="classification", labels=class_names,
        )
        return ImportBundle(format_key=self.key, sequences=[sequence], classes=class_names,
                            metadata={"image_count": len(images), "root": root})


class ImageNetTxtImporter(BaseImporter):
    key = "imagenet_txt"
    display_name = "ImageNet TXT labels (path class)"
    extensions = [".txt", ".csv"]
    media = "images"
    description = "ImageNet TXT file with one 'path class' pair per line."

    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        root = path if os.path.isdir(path) else os.path.dirname(path)
        txt_path = path
        if os.path.isdir(path):
            candidates = [os.path.join(path, "labels.txt"), os.path.join(path, "imagenet_txt.txt")]
            txt_path = next((c for c in candidates if os.path.exists(c)), None)
            if txt_path is None:
                for dirpath, _dirs, files in os.walk(path):
                    for name in files:
                        if name.lower().endswith(".txt"):
                            txt_path = os.path.join(dirpath, name)
                            break
                    if txt_path:
                        break
        if not txt_path or not os.path.exists(txt_path):
            raise ValueError(f"No ImageNet TXT labels found under {path}")
        frames = []
        classes = []
        with open(txt_path, "r", encoding="utf-8") as fh:
            for index, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                rel_path, class_name = parts
                image_path = os.path.join(root, rel_path)
                if not os.path.exists(image_path):
                    image_path = os.path.join(root, "images", rel_path)
                if class_name not in classes:
                    classes.append(class_name)
                width, height = image_size(image_path)
                frames.append(ImportedFrame(
                    frame_number=index, image_path=image_path if os.path.exists(image_path) else None,
                    classifications=[class_name], width=width, height=height,
                ))
        classes = sorted(classes)
        sequence = ImportedSequence(
            name=os.path.basename(os.path.abspath(root)),
            frames=frames, annotation_type="classification", labels=classes,
            width=frames[0].width if frames else 0, height=frames[0].height if frames else 0,
        )
        return ImportBundle(format_key=self.key, sequences=[sequence], classes=classes,
                            metadata={"txt_path": txt_path, "image_count": len(frames)})


def _frame_class(frame: Dict[str, Any]) -> Tuple[Optional[str], bool, bool]:
    """(class, multilabel_truncated, multilabel_skipped) for a frame.

    ImageNet folder/TXT carries exactly one class per image, so a
    multi-label frame is exported under its first classification and
    the rest are dropped -- the caller counts that truncation and
    warns instead of losing labels silently.  With no classification
    and several distinct object labels there is no single class to
    pick; the frame is skipped, likewise counted for a warning.
    """
    from annotation_model import AnnotationData
    ann = frame.get("annotations")
    if isinstance(ann, dict):
        ann = AnnotationData.from_dict(ann)
    if isinstance(ann, AnnotationData):
        classifications = [c for c in ann.classifications if c]
        if classifications:
            return classifications[0], len(classifications) > 1, False
        labels = [o.label for o in ann.objects if o.label]
        if len(set(labels)) == 1:
            return labels[0], False, False
        if len(set(labels)) > 1:
            return None, False, True
    return None, False, False


def _note_imagenet_frame_loss(exporter, frame, format_name) -> None:
    from annotation_model import AnnotationData
    ann = frame.get("annotations")
    if isinstance(ann, dict):
        ann = AnnotationData.from_dict(ann)
    if not isinstance(ann, AnnotationData):
        return
    frame_number = frame.get("frame_number")
    note_frame_metadata_loss(exporter, format_name, ann, frame_number,
                             preserved=("classifications",))
    for obj in ann.objects:
        note_export_loss(
            exporter, format_name,
            "dropped object geometry in classification mode "
            "(only the frame label is exported)",
            obj_type=obj.type,
            example=export_loss_example(obj, frame_number))


def _warn_multilabel(exporter: Any, truncated: int, skipped: int,
                     format_name: str) -> None:
    if truncated > 0:
        exporter.last_warnings.append(
            f"{truncated} multi-label frame(s) exported under only "
            f"their first label during {format_name} export; other "
            f"labels were dropped.")
    if skipped > 0:
        exporter.last_warnings.append(
            f"Skipped {skipped} multi-label frame(s) during "
            f"{format_name} export: multiple distinct object labels "
            f"and no classification label, so no single class could "
            f"be chosen.")


def _safe_path_segment(name: str, fallback: str = "unknown") -> str:
    cleaned = str(name or "").replace("\\", "_").replace("/", "_").replace(":", "_").replace("\x00", "")
    cleaned = cleaned.replace("..", "_").strip(" .")
    return cleaned or fallback


def _safe_join_under(base_dir: str, *parts: str) -> str:
    abs_base = os.path.abspath(base_dir)
    target = os.path.abspath(os.path.join(abs_base, *parts))
    if os.path.commonpath([abs_base, target]) != abs_base:
        raise ValueError(f"Path traversal blocked: {parts!r}")
    return target


class ImageNetExporter(BaseFormatExporter):
    key = "imagenet"
    display_name = "ImageNet (class folders)"
    media = "images"
    # The class folder containing each image is the label.
    media_is_label = True

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        from .base import is_multi_video
        save_media = resolve_save_media(options)
        os.makedirs(export_dir, exist_ok=True)
        multi = is_multi_video(frames_data)
        classes_used = set()
        label_pairs = []
        allocators: Dict[str, UniqueNameAllocator] = {}
        media_copied = 0
        multilabel_truncated = 0
        multilabel_skipped = 0
        skipped_unlabeled = 0
        for idx, frame_info in enumerate(frames_data):
            cls, truncated, skipped = _frame_class(frame_info)
            multilabel_truncated += truncated
            multilabel_skipped += skipped
            if not cls:
                # skipped=True is the multi-label case counted above;
                # anything else with no class is simply unlabeled.
                if not skipped:
                    skipped_unlabeled += 1
                continue
            _note_imagenet_frame_loss(self, frame_info, "ImageNet")
            safe_cls = _safe_path_segment(cls)
            label_pairs.append((cls, safe_cls))
            classes_used.add(safe_cls)
            target_dir = _safe_join_under(export_dir, safe_cls)
            os.makedirs(target_dir, exist_ok=True)
            if not save_media:
                continue
            image_path = resolve_frame_image_path(
                frame_info, save_media, int(frame_info.get("frame_number", idx)))
            if image_path and os.path.exists(image_path):
                # Uniquify per class folder: same stem in another class
                # folder is a different path and needs no suffix.
                allocator = allocators.setdefault(safe_cls,
                                                  UniqueNameAllocator())
                _stem, filename = frame_image_name(
                    allocator, frame_info, idx, multi_video=multi,
                    image_path=image_path, save_media=save_media,
                    options=options, pad=8, prefix="")
                copy_image_as(image_path,
                              _safe_join_under(target_dir, filename))
                media_copied += 1
            else:
                note_missing_source_image(self, frame_info,
                                          f"{safe_cls}/")
        _warn_multilabel(self, multilabel_truncated,
                         multilabel_skipped, "ImageNet")
        if skipped_unlabeled > 0:
            self.last_warnings.append(
                f"Skipped {skipped_unlabeled} unlabeled frame(s) during "
                f"ImageNet export (no classification label).")
        warn_label_rename_collisions(self, label_pairs, "ImageNet")
        with open(_safe_join_under(export_dir, "class_names.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(sorted(classes_used)))
        if options.get("attribute_schemas"):
            note_export_loss(
                self, "ImageNet",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "ImageNet")
        flush_missing_source_image_warnings(
            self, "ImageNet",
            detail="class folders were written but no image was copied")
        warn_invalid_image_format(self, options, media_copied)


class ImageNetTxtExporter(BaseFormatExporter):
    key = "imagenet_txt"
    display_name = "ImageNet TXT labels (path class)"
    media = "images"

    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        self.last_warnings: List[str] = []
        from .base import is_multi_video
        save_media = resolve_save_media(options)
        os.makedirs(export_dir, exist_ok=True)
        images_dir = _safe_join_under(export_dir, "images")
        if save_media:
            os.makedirs(images_dir, exist_ok=True)
        multi = is_multi_video(frames_data)
        allocator = UniqueNameAllocator()
        media_copied = 0
        lines = []
        classes = []
        label_pairs = []
        multilabel_truncated = 0
        multilabel_skipped = 0
        skipped_unlabeled = 0
        for idx, frame_info in enumerate(frames_data):
            cls, truncated, skipped = _frame_class(frame_info)
            multilabel_truncated += truncated
            multilabel_skipped += skipped
            if not cls:
                # skipped=True is the multi-label case counted above;
                # anything else with no class is simply unlabeled.
                if not skipped:
                    skipped_unlabeled += 1
                continue
            # labels.txt is "path class" split on whitespace by the
            # importer (rsplit), so a spaced class name would be
            # truncated to its last word and corrupt the path.
            _note_imagenet_frame_loss(self, frame_info, "ImageNet TXT")
            safe_cls, cls_changed = space_delimited_label(cls)
            label_pairs.append((cls, safe_cls))
            if cls_changed:
                warn_label_whitespace(self, cls, safe_cls, "ImageNet TXT")
            cls = safe_cls
            if cls not in classes:
                classes.append(cls)
            image_path = resolve_frame_image_path(
                frame_info, save_media, int(frame_info.get("frame_number", idx)))
            _stem, filename = frame_image_name(
                allocator, frame_info, idx, multi_video=multi,
                image_path=image_path, save_media=save_media,
                options=options, pad=8, prefix="")
            rel = f"images/{filename}"
            if save_media and image_path and os.path.exists(image_path):
                # Always overwrite: an exists-guard would silently keep a
                # stale image from a previous export into the same dir.
                copy_image_as(image_path,
                              _safe_join_under(export_dir, "images", filename))
                media_copied += 1
            elif save_media:
                note_missing_source_image(self, frame_info, rel)
            lines.append(f"{rel} {cls}")
        _warn_multilabel(self, multilabel_truncated,
                         multilabel_skipped, "ImageNet TXT")
        if skipped_unlabeled > 0:
            self.last_warnings.append(
                f"Skipped {skipped_unlabeled} unlabeled frame(s) during "
                f"ImageNet TXT export (no classification label).")
        warn_label_rename_collisions(self, label_pairs, "ImageNet TXT")
        with open(_safe_join_under(export_dir, "labels.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        if options.get("attribute_schemas"):
            note_export_loss(
                self, "ImageNet TXT",
                "dropped metadata the format cannot represent",
                example="fields=attribute_schemas")
        flush_export_loss_warnings(self, "ImageNet TXT")
        flush_missing_source_image_warnings(self, "ImageNet TXT")
        warn_invalid_image_format(self, options, media_copied)
