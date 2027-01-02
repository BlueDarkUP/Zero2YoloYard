import os
import re
import shutil
import random
from ..base import (BaseExporter, partition_dataset_frames,
                    export_image_extension, copy_export_image,
                    write_export_image, warn_class_folder_collisions)
from .. import ExporterRegistry
from annotation_model import AnnotationData
import file_storage
import settings_manager


def _sanitize_class_name(name: str) -> str:
    """清洗类别名称，防止路径穿越攻击（如 '../../etc/passwd'）。"""
    name = name.replace('/', '_').replace('\\', '_')
    name = re.sub(r'\.{2,}', '_', name)
    name = re.sub(r'[^\w\s\-+]', '_', name)
    return name.strip() or '_unknown'

@ExporterRegistry.register
class FolderClassificationExporter(BaseExporter):
    key = "folder_classification"
    display_name = "Image Classification (Folder Structure)"
    annotation_types = ["classification"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        eval_percent = options.get("eval_percent", 20.0)
        test_percent = options.get("test_percent", 10.0)

        # Multi-label export strategy: 'first' (default), 'composite', 'skip', 'duplicate'
        multilabel_strategy = options.get("multilabel_strategy")
        if not multilabel_strategy:
            export_opts = options.get("export_options") or {}
            multilabel_strategy = export_opts.get("multilabel_strategy", "first")
        if multilabel_strategy not in ["first", "composite", "skip", "duplicate"]:
            multilabel_strategy = "first"

        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        settings = settings_manager.load_settings()
        split_strategy = settings.get("dataset_split_strategy", "group_by_video")
        train_data, val_data, test_data = partition_dataset_frames(
            frames_data, eval_percent=eval_percent, test_percent=test_percent, split_strategy=split_strategy
        )

        splits = [('train', train_data), ('val', val_data), ('test', test_data)]

        export_opts = options.get("export_options") or {}
        include_unlabeled = bool(options.get("include_unlabeled", export_opts.get("include_unlabeled", False)))
        skipped_missing = 0
        skipped_unlabeled = 0
        multilabel_truncated = 0
        multilabel_skipped = 0
        duplicate_overwrites = 0
        written_paths = set()
        renamed_classes = set()
        unknown_classes = set()
        # (original, folder) for every folder actually created; see
        # warn_class_folder_collisions.
        folder_pairs = [(name, _sanitize_class_name(name))
                        for name in (class_list or [])]
        known_classes = set(class_list or [])

        def _copy(src, dst):
            nonlocal duplicate_overwrites
            if dst in written_paths:
                duplicate_overwrites += 1
            written_paths.add(dst)
            copy_export_image(src, dst)

        def _target_cls(tag, record_folder=True):
            sanitized = _sanitize_class_name(tag)
            if sanitized != tag:
                renamed_classes.add(f"{tag} -> {sanitized}")
            if known_classes and tag not in known_classes:
                unknown_classes.add(tag)
            if record_folder:
                folder_pairs.append((tag, sanitized))
            return sanitized

        for split_name, split_frames in splits:
            split_dir = os.path.join(export_dir, split_name)
            for class_name in class_list:
                os.makedirs(os.path.join(split_dir, _sanitize_class_name(class_name)), exist_ok=True)
            if include_unlabeled:
                os.makedirs(os.path.join(split_dir, "_unlabeled"), exist_ok=True)
                folder_pairs.append(("(unlabeled frames)", "_unlabeled"))

            for frame_info in split_frames:
                base_name = f"{frame_info['video_uuid']}_{frame_info['frame_number']:05d}" + export_image_extension(options)
                src_img_path = file_storage.ensure_frame_image(frame_info['video_uuid'], frame_info['frame_number'])

                if not os.path.exists(src_img_path):
                    skipped_missing += 1
                    continue

                annotations: AnnotationData = frame_info["annotations"]
                tags = annotations.classifications if annotations.classifications else []

                if not tags:
                    if include_unlabeled:
                        _copy(src_img_path, os.path.join(split_dir, "_unlabeled", base_name))
                    else:
                        skipped_unlabeled += 1
                        continue
                elif len(tags) == 1:
                    target_cls = _target_cls(tags[0])
                    target_dir = os.path.join(split_dir, target_cls)
                    os.makedirs(target_dir, exist_ok=True)
                    _copy(src_img_path, os.path.join(target_dir, base_name))
                else:
                    # Multi-label (>1 tags)
                    if multilabel_strategy == "first":
                        multilabel_truncated += 1
                        target_cls = _target_cls(tags[0])
                        target_dir = os.path.join(split_dir, target_cls)
                        os.makedirs(target_dir, exist_ok=True)
                        _copy(src_img_path, os.path.join(target_dir, base_name))
                    elif multilabel_strategy == "composite":
                        sorted_tags = sorted(tags)
                        composite_cls = "+".join(
                            _target_cls(t, record_folder=False)
                            for t in sorted_tags)
                        # repr, not "+".join: ['a+b', 'c'] and
                        # ['a', 'b+c'] both join to 'a+b+c', so a joined
                        # original would look identical to the collision
                        # check and the merge would stay silent.
                        folder_pairs.append((f"{sorted_tags!r} (composite)",
                                             composite_cls))
                        target_dir = os.path.join(split_dir, composite_cls)
                        os.makedirs(target_dir, exist_ok=True)
                        _copy(src_img_path, os.path.join(target_dir, base_name))
                    elif multilabel_strategy == "skip":
                        # Skip image with multiple labels entirely
                        multilabel_skipped += 1
                        continue
                    elif multilabel_strategy == "duplicate":
                        # Legacy behavior: copy into each label directory
                        for tag in tags:
                            target_dir = os.path.join(split_dir, _target_cls(tag))
                            os.makedirs(target_dir, exist_ok=True)
                            _copy(src_img_path, os.path.join(target_dir, base_name))

        # Only remove completely empty split directories; keep all class subdirs inside
        # non-empty splits so class-to-index mapping stays aligned across train/val/test.
        for split_name, _ in splits:
            split_dir = os.path.join(export_dir, split_name)
            if os.path.exists(split_dir):
                has_files = any(bool(files) for _r, _d, files in os.walk(split_dir))
                if not has_files:
                    shutil.rmtree(split_dir, ignore_errors=True)
        self.last_warnings = []
        if skipped_missing > 0:
            self.last_warnings.append(
                f"Skipped {skipped_missing} frame(s) with missing image files during folder_classification export."
            )
        if skipped_unlabeled > 0:
            self.last_warnings.append(
                f"Skipped {skipped_unlabeled} unlabeled frame(s) during folder_classification export "
                "(include_unlabeled is off)."
            )
        if multilabel_truncated > 0:
            self.last_warnings.append(
                f"{multilabel_truncated} multi-label frame(s) exported under only their first label "
                "during folder_classification export (multilabel_strategy='first'); other labels were dropped."
            )
        if multilabel_skipped > 0:
            self.last_warnings.append(
                f"Skipped {multilabel_skipped} multi-label frame(s) during folder_classification export "
                "(multilabel_strategy='skip')."
            )
        if duplicate_overwrites > 0:
            self.last_warnings.append(
                f"{duplicate_overwrites} duplicate frame(s) overwrote an earlier exported file "
                "during folder_classification export."
            )
        if renamed_classes:
            self.last_warnings.append(
                "Class name(s) sanitized for folder names during folder_classification export: "
                + ", ".join(sorted(renamed_classes)) + "."
            )
        warn_class_folder_collisions(self, folder_pairs,
                                     "folder_classification")
        if unknown_classes:
            self.last_warnings.append(
                "Class label(s) not in the export class list were exported to their own folder(s) "
                "during folder_classification export: " + ", ".join(sorted(unknown_classes)) + "."
            )
