import os
import shutil
import cv2
import yaml
import logging
import random
import traceback
import numpy as np
from multiprocessing import Pool, cpu_count
from ..base import (
    BaseExporter, partition_dataset_frames, export_image_extension,
    copy_export_image, write_export_image, exported_frame_size,
    missing_source_result, unreadable_source_result, worker_error_result,
    note_worker_skip, verify_worker_export, parse_bool_option,
    resolve_frame_image_path, validate_save_media_options,
    add_export_loss_count, serialize_export_loss_counts,
    note_export_loss_counts, flush_export_loss_warnings,
    export_loss_example, resolve_augmentation,
    augmentation_multiply_factor, is_valid_path_worker_result,
    note_malformed_worker_results, native_frame_stem,
)
from .. import ExporterRegistry
from annotation_model import AnnotationData, AnnotationObject
from ..detection.yolo_detect import build_augmentation_pipeline_for_keypoints
import file_storage
import database
import settings_manager

try:
    import albumentations as A
except ImportError:
    A = None


def process_seg_frame_worker(args):
    frame_info = {}
    try:
        frame_info, target_img_dir, target_lbl_dir, class_map, augmentation_options = args[:5]
        _image_format = args[5] if len(args) > 5 else None
        save_media = parse_bool_option(args[6], True) if len(args) > 6 else True
        if not save_media and frame_info.get("type") == "augmented":
            raise ValueError(
                "Augmentation requires save_media=True: augmented images "
                "cannot be produced by a labels-only export.")

        is_augmented = frame_info.get("type") == "augmented"
        augment_pipeline = None
        if is_augmented:
            if parse_bool_option(
                    (augmentation_options or {}).get("enabled"), False):
                augment_pipeline = \
                    build_augmentation_pipeline_for_keypoints(
                        augmentation_options)
            if augment_pipeline is None:
                raise ValueError(
                    "Augmented frame has no augmentation pipeline "
                    "(augmentation disabled, albumentations missing, "
                    "or no transforms enabled); duplicate not written.")

        base_filename = native_frame_stem(frame_info)
        if is_augmented:
            base_filename = frame_info["augmented_id"]

        # Labels-only: peek, never materialize/decode the GOP frame.
        src_img_path = resolve_frame_image_path(frame_info, save_media)
        if save_media and (not src_img_path
                           or not os.path.exists(src_img_path)):
            logging.warning(f"Source file not found, skipping: {src_img_path}")
            return missing_source_result(frame_info)

        dst_img_path = os.path.join(target_img_dir, f"{base_filename}" + export_image_extension({"export_image_format": _image_format} if _image_format else None))
        txt_filename = f"{base_filename}.txt"
        dst_lbl_path = os.path.join(target_lbl_dir, txt_filename)

        image_rgb = None
        if save_media:
            image_bgr = cv2.imread(src_img_path)
            if image_bgr is None:
                logging.warning(f"Failed to read image at {src_img_path}")
                return unreadable_source_result(frame_info)
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Normalize by the display size the exported image is baked
        # to, not possibly stored-orientation recorded dimensions.
        width, height = exported_frame_size(
            frame_info,
            src_img_path if src_img_path
            and os.path.exists(src_img_path) else None)
        width = width or (image_rgb.shape[1] if image_rgb is not None else 0)
        height = height or (image_rgb.shape[0] if image_rgb is not None else 0)
        if not width or not height:
            raise ValueError(
                "Frame width/height are required for a labels-only "
                "YOLO segmentation export (no image is decoded).")

        annotations: AnnotationData = frame_info["annotations"]
        # Loss counts return to the main process for aggregation;
        # augmented copies do not recount the source loss.
        loss_counts = {}
        def note_loss(reason, obj=None, detail=None):
            if not is_augmented:
                add_export_loss_count(
                    loss_counts, reason,
                    getattr(obj, "type", None),
                    export_loss_example(
                        obj, frame_info.get("frame_number"), detail))
        if annotations.classifications:
            note_loss("dropped frame classifications", detail=(
                "labels=" + ",".join(annotations.classifications)))
        frame_fields = []
        if annotations.frame_attributes:
            frame_fields.append("frame_attributes")
        if annotations.is_ambiguous:
            frame_fields.append("is_ambiguous")
        if frame_fields:
            note_loss("dropped metadata the format cannot represent",
                      detail="fields=" + ",".join(frame_fields))
        dropped_non_finite = annotations.sanitize_non_finite()
        if dropped_non_finite:
            note_loss(
                "dropped object with empty or invalid geometry "
                "(non-finite numeric values)")
            # note_loss adds one; add the rest without recounting.
            if not is_augmented and dropped_non_finite > 1:
                add_export_loss_count(
                    loss_counts,
                    "dropped object with empty or invalid geometry "
                    "(non-finite numeric values)", None,
                    export_loss_example(
                        None, frame_info.get("frame_number")),
                    count=dropped_non_finite - 1)
        polygons_data = []
        for obj in annotations.objects:
            if obj.label not in class_map:
                note_loss("dropped object whose label is not in "
                          "the class list", obj)
                continue
            if obj.type == "polygon" and obj.polygon \
                    and len(obj.polygon) >= 3:
                polygons_data.append(obj)
            elif obj.type == "bbox" and obj.bbox:
                x1, y1, x2, y2 = obj.bbox
                poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                polygons_data.append(AnnotationObject(id=obj.id, type="polygon", label=obj.label, points=poly))
                note_loss("converted bbox to a rectangle polygon", obj)
            elif obj.type in ("polygon", "bbox"):
                note_loss("dropped object with empty or invalid "
                          "geometry", obj)
                continue
            else:
                note_loss("dropped unsupported object type", obj)
                continue
            if obj.holes:
                note_loss("joined polygon holes into the outer ring "
                          "via a keyhole seam "
                          "(hole topology degraded)", obj)
            if obj.rotation:
                note_loss("dropped rotation", obj)
            if obj.attributes:
                note_loss("dropped object attributes", obj)
            meta_fields = [name for name, present in (
                ("z_order", obj.z_order not in (None, 0)),
                ("occluded", bool(obj.occluded)),
                ("outside", bool(obj.outside)),
                ("group", obj.group not in (None, 0)),
                ("source", bool(obj.source)
                 and obj.source != "manual"),
                ("score", obj.score is not None),
                ("track_id", obj.track_id is not None),
                ("point_cloud", bool(obj.point_cloud)),
            ) if present]
            if meta_fields:
                note_loss("dropped metadata the format cannot "
                          "represent", obj,
                          "fields=" + ",".join(meta_fields))
            pts = obj.polygon if obj.type == "polygon" else [
                [obj.bbox[0], obj.bbox[1]], [obj.bbox[2], obj.bbox[1]]]
            if any(float(p[0]) < 0 or float(p[0]) > width
                   or float(p[1]) < 0 or float(p[1]) > height
                   for p in pts):
                note_loss("clamped coordinates outside the image "
                          "to the image bounds", obj)

        if is_augmented and augment_pipeline:
            flat_kpts = []
            kpt_labels = []
            poly_info = []
            for poly_idx, obj in enumerate(polygons_data):
                poly_pts = obj.get_effective_polygon() if hasattr(obj, 'get_effective_polygon') else obj.polygon
                poly_info.append((class_map[obj.label], len(poly_pts)))
                for pt in poly_pts:
                    flat_kpts.append([float(pt[0]), float(pt[1])])
                    kpt_labels.append(poly_idx)

            transformed = augment_pipeline(image=image_rgb, keypoints=flat_kpts, keypoint_labels=kpt_labels)
            aug_image_rgb = transformed['image']
            aug_kpts = transformed['keypoints']
            aug_kpt_labels = transformed['keypoint_labels']

            aug_h, aug_w, _ = aug_image_rgb.shape
            final_image_bgr = cv2.cvtColor(aug_image_rgb, cv2.COLOR_RGB2BGR)
            write_export_image(dst_img_path, final_image_bgr)

            lines = []
            for poly_idx, (cls_idx, count) in enumerate(poly_info):
                pts = [aug_kpts[idx] for idx, l_idx in enumerate(aug_kpt_labels) if l_idx == poly_idx]
                if len(pts) < 3:
                    add_export_loss_count(
                        loss_counts,
                        "dropped augmented polygon with fewer "
                        "than 3 points after augmentation",
                        "polygon",
                        export_loss_example(
                            None, frame_info.get("frame_number")))
                if len(pts) >= 3:
                    poly_coords = []
                    for pt in pts:
                        px = max(0.0, min(1.0, pt[0] / aug_w))
                        py = max(0.0, min(1.0, pt[1] / aug_h))
                        poly_coords.extend([f"{px:.6f}", f"{py:.6f}"])
                    lines.append(f"{cls_idx} " + " ".join(poly_coords))

            with open(dst_lbl_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))
        else:
            if save_media:
                copy_export_image(src_img_path, dst_img_path)
            lines = []
            for obj in polygons_data:
                cls_idx = class_map[obj.label]
                poly_coords = []
                poly_pts = obj.get_effective_polygon() if hasattr(obj, 'get_effective_polygon') else obj.polygon
                if len(poly_pts) >= 3:
                    for pt in poly_pts:
                        px = max(0.0, min(1.0, pt[0] / width))
                        py = max(0.0, min(1.0, pt[1] / height))
                        poly_coords.extend([f"{px:.6f}", f"{py:.6f}"])
                    if poly_coords:
                        lines.append(f"{cls_idx} " + " ".join(poly_coords))

            with open(dst_lbl_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))

        # Labels-only reports the label path; loss counts ride along
        # either way for main-process aggregation.
        return (dst_img_path if save_media else dst_lbl_path,
                serialize_export_loss_counts(loss_counts))

    except Exception as e:
        ref = frame_info if isinstance(frame_info, dict) else {}
        logging.error(f"Error processing seg frame {ref.get('frame_number')}: {e}")
        logging.error(traceback.format_exc())
        return worker_error_result(frame_info, e)


@ExporterRegistry.register
class YoloSegmentationExporter(BaseExporter):
    key = "yolo_segmentation"
    display_name = "YOLOv8 / YOLOv11 Segmentation (Polygons)"
    annotation_types = ["segmentation", "detection"]
    supports_augmentation = True

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        save_media = validate_save_media_options(options, "YOLO segmentation")
        dataset_uuid = options.get("dataset_uuid")
        eval_percent = options.get("eval_percent", 20.0)
        test_percent = options.get("test_percent", 10.0)
        class_map = {name: i for i, name in enumerate(class_list)}

        is_aug_enabled, augmentation_options = resolve_augmentation(
            self, options, "YOLO segmentation",
            build_augmentation_pipeline_for_keypoints, A is not None)
        multiplication_factor = 1
        if is_aug_enabled:
            multiplication_factor = augmentation_multiply_factor(
                self, augmentation_options, "YOLO segmentation")
            if multiplication_factor < 2:
                is_aug_enabled = False

        settings = settings_manager.load_settings()
        split_strategy = settings.get("dataset_split_strategy", "group_by_video")
        raw_train, raw_val, raw_test = partition_dataset_frames(
            frames_data, eval_percent=eval_percent, test_percent=test_percent, split_strategy=split_strategy
        )

        val_data = [{"type": "original", **f} for f in raw_val]
        test_data = [{"type": "original", **f} for f in raw_test]

        train_data = []
        for frame_info in raw_train:
            train_data.append({"type": "original", **frame_info})
            if is_aug_enabled and multiplication_factor > 1:
                for i in range(multiplication_factor - 1):
                    aug_id = f"aug_{i}_{native_frame_stem(frame_info)}"
                    train_data.append({"type": "augmented", "augmented_id": aug_id, **frame_info})

        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        dir_map = {
            'train': (os.path.join(export_dir, 'images', 'train'), os.path.join(export_dir, 'labels', 'train')),
            'val': (os.path.join(export_dir, 'images', 'val'), os.path.join(export_dir, 'labels', 'val')),
            'test': (os.path.join(export_dir, 'images', 'test'), os.path.join(export_dir, 'labels', 'test')),
        }
        for img_dir, lbl_dir in dir_map.values():
            if save_media:
                os.makedirs(img_dir, exist_ok=True)
            os.makedirs(lbl_dir, exist_ok=True)

        all_tasks = []
        for split_name, split_data in [('train', train_data), ('val', val_data), ('test', test_data)]:
            img_dir, lbl_dir = dir_map[split_name]
            for frame_info in split_data:
                all_tasks.append((frame_info, img_dir, lbl_dir, class_map, augmentation_options, export_image_extension(options)[1:], save_media))

        settings = settings_manager.load_settings()
        max_workers_setting = min(int(settings.get('max_workers', 8) if str(settings.get('max_workers', 8)).isdigit() else 8), int(settings.get('export_safe_workers', 4) or 4))
        if max_workers_setting == 'auto':
            safe_workers = min(4, max(1, cpu_count() // 2))
        else:
            safe_workers = min(int(max_workers_setting), max(1, cpu_count()))

        if dataset_uuid:
            database.update_dataset_status(
                dataset_uuid,
                status="PROCESSING",
                message=f"Processing {len(all_tasks)} segmentation images across {safe_workers} CPU cores..."
            )

        processed_count = 0
        skipped_count = 0
        malformed_count = 0
        skipped_seen = set()
        with Pool(processes=safe_workers) as pool:
            for result in pool.imap_unordered(process_seg_frame_worker, all_tasks):
                if note_worker_skip(self, result, skipped_seen):
                    skipped_count += 1
                    continue
                if is_valid_path_worker_result(result):
                    note_export_loss_counts(
                        self, "YOLO segmentation", result[1])
                    processed_count += 1
                    if processed_count % 50 == 0 and dataset_uuid:
                        progress_msg = f"Processed {processed_count}/{len(all_tasks)} segmentation images..."
                        database.update_dataset_status(dataset_uuid, status="PROCESSING", message=progress_msg)
                else:
                    malformed_count += 1
        note_malformed_worker_results(
            self, "YOLO segmentation", malformed_count)
        flush_export_loss_warnings(self, "YOLO segmentation")
        verify_worker_export(self, "YOLO segmentation", len(all_tasks),
                             processed_count, skipped_count)

        if yaml:
            yaml_content = {
                'path': f"../datasets/{os.path.basename(export_dir)}",
                'train': 'images/train',
                'val': 'images/val',
                'test': 'images/test',
                'nc': len(class_list),
                'names': class_list
            }
            with open(os.path.join(export_dir, 'data.yaml'), 'w', encoding='utf-8') as f:
                yaml.dump(yaml_content, f, sort_keys=False)
