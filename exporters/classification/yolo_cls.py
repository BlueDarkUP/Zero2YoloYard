import os
import re
import shutil
import random
from ..base import (
    BaseExporter, partition_dataset_frames, export_image_extension,
    copy_export_image, write_export_image, note_missing_source_image,
    flush_missing_source_image_warnings, warn_class_folder_collisions,
)
from .. import ExporterRegistry
from annotation_model import AnnotationData
import file_storage
import settings_manager


def _sanitize_class_name(name: str) -> str:
    """清洗类别名称，防止路径穿越攻击（如 '../../etc/passwd'）。"""
    # 移除路径分隔符及连续点（防止目录穿越）
    name = name.replace('/', '_').replace('\\', '_')
    name = re.sub(r'\.{2,}', '_', name)
    # 只保留字母、数字、空格、下划线、连字符、加号
    name = re.sub(r'[^\w\s\-+]', '_', name)
    return name.strip() or '_unknown'

@ExporterRegistry.register
class YoloClassificationExporter(BaseExporter):
    key = "yolo_cls"
    display_name = "YOLO Classification (Folder Structure)"
    annotation_types = ["classification"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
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
        # (original, folder) for every folder actually created, so
        # sanitization collisions that merge distinct classes into
        # one folder can be warned about instead of staying silent.
        folder_pairs = [(name, _sanitize_class_name(name))
                        for name in (class_list or [])]

        export_opts = options.get("export_options") or {}
        include_unlabeled = bool(options.get("include_unlabeled", export_opts.get("include_unlabeled", False)))
        # Same drop accounting as folder_classification: unlabeled
        # frames, multi-label truncation ('first') and multi-label
        # skips ('skip') must warn, not silently lose labels/frames.
        skipped_unlabeled = 0
        multilabel_truncated = 0
        multilabel_skipped = 0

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
                    note_missing_source_image(self, frame_info, base_name)
                    continue

                annotations: AnnotationData = frame_info["annotations"]
                tags = annotations.classifications if annotations.classifications else []

                if not tags:
                    if include_unlabeled:
                        copy_export_image(src_img_path, os.path.join(split_dir, "_unlabeled", base_name))
                    else:
                        skipped_unlabeled += 1
                        continue
                elif len(tags) == 1:
                    target_cls = _sanitize_class_name(tags[0])
                    folder_pairs.append((tags[0], target_cls))
                    target_dir = os.path.join(split_dir, target_cls)
                    os.makedirs(target_dir, exist_ok=True)
                    copy_export_image(src_img_path, os.path.join(target_dir, base_name))
                else:
                    # Multi-label (>1 tags)
                    if multilabel_strategy == "first":
                        multilabel_truncated += 1
                        target_cls = _sanitize_class_name(tags[0])
                        folder_pairs.append((tags[0], target_cls))
                        target_dir = os.path.join(split_dir, target_cls)
                        os.makedirs(target_dir, exist_ok=True)
                        copy_export_image(src_img_path, os.path.join(target_dir, base_name))
                    elif multilabel_strategy == "composite":
                        sorted_tags = sorted(tags)
                        composite_cls = "+".join(_sanitize_class_name(t) for t in sorted_tags)
                        # repr, not "+".join: ['a+b', 'c'] and
                        # ['a', 'b+c'] both join to 'a+b+c', so a joined
                        # original would look identical to the collision
                        # check and the merge would stay silent.
                        folder_pairs.append((f"{sorted_tags!r} (composite)",
                                             composite_cls))
                        target_dir = os.path.join(split_dir, composite_cls)
                        os.makedirs(target_dir, exist_ok=True)
                        copy_export_image(src_img_path, os.path.join(target_dir, base_name))
                    elif multilabel_strategy == "skip":
                        # Skip image with multiple labels entirely
                        multilabel_skipped += 1
                        continue
                    elif multilabel_strategy == "duplicate":
                        # Legacy behavior: copy into each label directory
                        for target_cls in tags:
                            folder_pairs.append(
                                (target_cls,
                                 _sanitize_class_name(target_cls)))
                            target_dir = os.path.join(split_dir, _sanitize_class_name(target_cls))
                            os.makedirs(target_dir, exist_ok=True)
                            copy_export_image(src_img_path, os.path.join(target_dir, base_name))

        flush_missing_source_image_warnings(
            self, "YOLO classification",
            detail="no image was copied (frame skipped)")
        if skipped_unlabeled > 0:
            self.last_warnings.append(
                f"Skipped {skipped_unlabeled} unlabeled frame(s) during YOLO classification export "
                "(include_unlabeled is off).")
        if multilabel_truncated > 0:
            self.last_warnings.append(
                f"{multilabel_truncated} multi-label frame(s) exported under only their first label "
                "during YOLO classification export (multilabel_strategy='first'); other labels were dropped.")
        if multilabel_skipped > 0:
            self.last_warnings.append(
                f"Skipped {multilabel_skipped} multi-label frame(s) during YOLO classification export "
                "(multilabel_strategy='skip').")
        warn_class_folder_collisions(self, folder_pairs,
                                     "YOLO classification")
        # Only remove completely empty split directories; keep all class subdirs inside
        # non-empty splits so class-to-index mapping stays aligned across train/val/test.
        for split_name, _ in splits:
            split_dir = os.path.join(export_dir, split_name)
            if os.path.exists(split_dir):
                has_files = any(bool(files) for _r, _d, files in os.walk(split_dir))
                if not has_files:
                    shutil.rmtree(split_dir, ignore_errors=True)
