import os
import shutil
import cv2
import yaml
import json
import numpy as np
from ..base import (BaseExporter, partition_dataset_frames,
                    export_image_extension, copy_export_image,
                    write_export_image, note_missing_source_image,
                    flush_missing_source_image_warnings,
                    exported_frame_size, resolve_frame_image_path,
                    validate_save_media_options, note_export_loss,
                    flush_export_loss_warnings, export_loss_example,
                    note_task_object_degradation,
                    note_task_frame_degradation, native_frame_stem)
from .. import ExporterRegistry
from annotation_model import AnnotationData, COCO_POSE_17_SCHEMA
import file_storage
import settings_manager

@ExporterRegistry.register
class YOLOPoseExporter(BaseExporter):
    key = "yolo_pose"
    display_name = "YOLOv8 / YOLOv11 Pose (TXT Format)"
    annotation_types = ["pose"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        save_media = validate_save_media_options(options, "YOLO pose")
        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        images_dir = os.path.join(export_dir, "images")
        labels_dir = os.path.join(export_dir, "labels")

        for split in ['train', 'val', 'test']:
            if save_media:
                os.makedirs(os.path.join(images_dir, split), exist_ok=True)
            os.makedirs(os.path.join(labels_dir, split), exist_ok=True)

        class_map = {name: i for i, name in enumerate(class_list)}
        if not class_map:
            class_map = {"person": 0}

        # Determine actual max keypoints count from frames_data
        max_kpts_count = 0
        for frame_info in frames_data:
            ann: AnnotationData = frame_info.get("annotations")
            if ann:
                for obj in ann.get_keypoints():
                    if obj.keypoints:
                        max_kpts_count = max(max_kpts_count, len(obj.keypoints))
        if max_kpts_count == 0:
            max_kpts_count = 17

        eval_percent = options.get('eval_percent', 20.0)
        test_percent = options.get('test_percent', 10.0)
        settings = settings_manager.load_settings()
        split_strategy = settings.get("dataset_split_strategy", "group_by_video")
        train_data, val_data, test_data = partition_dataset_frames(
            frames_data, eval_percent=eval_percent, test_percent=test_percent, split_strategy=split_strategy
        )

        split_groups = [('val', val_data), ('test', test_data), ('train', train_data)]

        for split, split_frames in split_groups:
            for frame_info in split_frames:
                frame_num = frame_info.get('frame_number', 0)

                base_name = native_frame_stem(frame_info)
                img_filename = f"{base_name}" + export_image_extension(options)
                txt_filename = f"{base_name}.txt"

                src_img_path = resolve_frame_image_path(frame_info, save_media)
                # Normalize by the display size the exported image is
                # baked to, not possibly stored-orientation recorded
                # dimensions.
                width, height = exported_frame_size(
                    frame_info,
                    src_img_path if src_img_path
                    and os.path.exists(src_img_path) else None)
                width = width or int(frame_info.get('width') or 0)
                height = height or int(frame_info.get('height') or 0)
                dst_img_path = os.path.join(images_dir, split, img_filename)
                dst_txt_path = os.path.join(labels_dir, split, txt_filename)

                if save_media and src_img_path and os.path.exists(src_img_path):
                    copy_export_image(src_img_path, dst_img_path)
                elif save_media:
                    note_missing_source_image(self, frame_info,
                                              img_filename)

                annotations: AnnotationData = frame_info["annotations"]
                dropped = annotations.sanitize_non_finite()
                if dropped:
                    note_export_loss(
                        self, "YOLO pose",
                        "dropped object with empty or invalid "
                        "geometry (non-finite numeric values)",
                        count=dropped,
                        example=export_loss_example(None, frame_num))
                lines = []
                if not width or not height:
                    # Cannot normalize without a size; skip with an
                    # aggregated warning instead of dividing by zero
                    # or fabricating dimensions.
                    note_export_loss(
                        self, "YOLO pose",
                        "skipped frame with unknown image size "
                        "(cannot normalize pose labels)",
                        example=export_loss_example(None, frame_num))
                    with open(dst_txt_path, 'w', encoding='utf-8') as f:
                        f.write("")
                    continue
                note_task_frame_degradation(
                    self, "YOLO pose", annotations, frame_num)
                for obj in annotations.objects:
                    if obj.type != "keypoint":
                        note_export_loss(
                            self, "YOLO pose",
                            "dropped unsupported object type",
                            obj_type=obj.type,
                            example=export_loss_example(
                                obj, frame_num))
                for obj in annotations.get_keypoints():
                    if obj.label not in class_map:
                        note_export_loss(
                            self, "YOLO pose",
                            "dropped object whose label is not in "
                            "the class list", obj_type=obj.type,
                            example=export_loss_example(obj, frame_num))
                        continue
                    if not obj.keypoints:
                        note_export_loss(
                            self, "YOLO pose",
                            "dropped object with empty or invalid "
                            "geometry", obj_type=obj.type,
                            example=export_loss_example(obj, frame_num))
                        continue
                    note_task_object_degradation(
                        self, "YOLO pose", obj, frame_num,
                        preserved=("keypoint_visibility",))
                    if any(float(kp.get('x', 0)) < 0
                           or float(kp.get('x', 0)) > width
                           or float(kp.get('y', 0)) < 0
                           or float(kp.get('y', 0)) > height
                           for kp in obj.keypoints):
                        note_export_loss(
                            self, "YOLO pose",
                            "clamped keypoint coordinates outside "
                            "the image to the image bounds",
                            obj_type=obj.type,
                            example=export_loss_example(obj, frame_num))
                    cls_id = class_map[obj.label]
                    
                    # Get or compute bbox
                    if obj.bbox and len(obj.bbox) == 4:
                        x1, y1, x2, y2 = obj.bbox
                    else:
                        # Compute bbox from visible keypoints
                        v_kpts = [k for k in obj.keypoints if k.get('v', 2) > 0]
                        pts = v_kpts if v_kpts else obj.keypoints
                        if not pts:
                            note_export_loss(
                                self, "YOLO pose",
                                "dropped object with empty or "
                                "invalid geometry",
                                obj_type=obj.type,
                                example=export_loss_example(
                                    obj, frame_num))
                            continue
                        min_x = min(p['x'] for p in pts)
                        max_x = max(p['x'] for p in pts)
                        min_y = min(p['y'] for p in pts)
                        max_y = max(p['y'] for p in pts)
                        pad = 10
                        x1, y1, x2, y2 = max(0, min_x - pad), max(0, min_y - pad), min(width, max_x + pad), min(height, max_y + pad)

                    bw = max(1, x2 - x1)
                    bh = max(1, y2 - y1)
                    cx = (x1 + x2) / 2.0 / width
                    cy = (y1 + y2) / 2.0 / height
                    nw = bw / width
                    nh = bh / height

                    # Format keypoints up to max_kpts_count
                    kpt_str_list = []
                    kps = obj.keypoints or []
                    for kp_idx in range(max_kpts_count):
                        if kp_idx < len(kps):
                            kp = kps[kp_idx]
                            kx = max(0.0, min(1.0, kp.get('x', 0) / width))
                            ky = max(0.0, min(1.0, kp.get('y', 0) / height))
                            kv = int(kp.get('v', 2))
                        else:
                            kx, ky, kv = 0.0, 0.0, 0
                        kpt_str_list.extend([f"{kx:.6f}", f"{ky:.6f}", str(kv)])

                    lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} " + " ".join(kpt_str_list))

                with open(dst_txt_path, 'w', encoding='utf-8') as f:
                    f.write("\n".join(lines))

        flush_export_loss_warnings(self, "YOLO pose")
        flush_missing_source_image_warnings(self, "YOLO pose")
        # Generate data.yaml
        yaml_content = {
            'path': '.',
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'kpt_shape': [max_kpts_count, 3],
            'names': {i: name for i, name in enumerate(class_list)} if class_list else {0: 'person'}
        }

        with open(os.path.join(export_dir, "data.yaml"), 'w', encoding='utf-8') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)
