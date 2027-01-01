import os
import re
import shutil
import random
from ..base import BaseExporter, partition_dataset_frames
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

        for split_name, split_frames in splits:
            split_dir = os.path.join(export_dir, split_name)
            for class_name in class_list:
                os.makedirs(os.path.join(split_dir, _sanitize_class_name(class_name)), exist_ok=True)
            if include_unlabeled:
                os.makedirs(os.path.join(split_dir, "_unlabeled"), exist_ok=True)

            for frame_info in split_frames:
                base_name = f"{frame_info['video_uuid']}_{frame_info['frame_number']:05d}.jpg"
                src_img_path = file_storage.get_frame_path(frame_info['video_uuid'], frame_info['frame_number'])

                if not os.path.exists(src_img_path):
                    skipped_missing += 1
                    continue

                annotations: AnnotationData = frame_info["annotations"]
                tags = annotations.classifications if annotations.classifications else []

                if not tags:
                    if include_unlabeled:
                        shutil.copy(src_img_path, os.path.join(split_dir, "_unlabeled", base_name))
                    else:
                        continue
                elif len(tags) == 1:
                    target_cls = _sanitize_class_name(tags[0])
                    target_dir = os.path.join(split_dir, target_cls)
                    os.makedirs(target_dir, exist_ok=True)
                    shutil.copy(src_img_path, os.path.join(target_dir, base_name))
                else:
                    # Multi-label (>1 tags)
                    if multilabel_strategy == "first":
                        target_cls = _sanitize_class_name(tags[0])
                        target_dir = os.path.join(split_dir, target_cls)
                        os.makedirs(target_dir, exist_ok=True)
                        shutil.copy(src_img_path, os.path.join(target_dir, base_name))
                    elif multilabel_strategy == "composite":
                        sorted_tags = sorted(tags)
                        composite_cls = "+".join(_sanitize_class_name(t) for t in sorted_tags)
                        target_dir = os.path.join(split_dir, composite_cls)
                        os.makedirs(target_dir, exist_ok=True)
                        shutil.copy(src_img_path, os.path.join(target_dir, base_name))
                    elif multilabel_strategy == "skip":
                        # Skip image with multiple labels entirely
                        continue
                    elif multilabel_strategy == "duplicate":
                        # Legacy behavior: copy into each label directory
                        for target_cls in tags:
                            target_dir = os.path.join(split_dir, _sanitize_class_name(target_cls))
                            os.makedirs(target_dir, exist_ok=True)
                            shutil.copy(src_img_path, os.path.join(target_dir, base_name))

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
