import os
import shutil
import cv2
import yaml
import zipfile
import traceback
import logging
import random
from multiprocessing import Pool, cpu_count
import numpy as np

try:
    import albumentations as A
except ImportError:
    A = None

from ..base import (
    BaseExporter, partition_dataset_frames, export_image_extension,
    copy_export_image, write_export_image, exported_frame_size,
    missing_source_result, unreadable_source_result, worker_error_result,
    note_worker_skip, verify_worker_export, parse_bool_option,
    resolve_frame_image_path, validate_save_media_options,
    add_export_loss_count, serialize_export_loss_counts,
    note_export_loss_counts, flush_export_loss_warnings,
    export_loss_example, add_task_object_loss_counts,
    add_task_frame_loss_counts, aug_transform_enabled,
    resolve_augmentation, augmentation_multiply_factor,
    is_valid_path_worker_result, note_malformed_worker_results,
    native_frame_stem,
)
from .. import ExporterRegistry
from annotation_model import AnnotationData
import file_storage
import database
import config
import settings_manager

def tight_fit_bbox(orig_yolos, aug_yolos, orig_ids=None, aug_ids=None):
    """Shrink augmented bboxes back toward the original area.

    Geometric transforms (rotate / shift-scale-rotate / affine)
    inflate axis-aligned boxes; when the augmented area grows by
    more than 2%, scale width/height down proportionally.
    """
    if not orig_yolos or not aug_yolos:
        return aug_yolos

    corrected = []
    
    if orig_ids is not None and aug_ids is not None:
        orig_map = {oid: bbox for oid, bbox in zip(orig_ids, orig_yolos)}
        for aid, aug in zip(aug_ids, aug_yolos):
            if aid in orig_map:
                orig = orig_map[aid]
                orig_w, orig_h = orig[2], orig[3]
                aug_cx, aug_cy, aug_w, aug_h = aug[0], aug[1], aug[2], aug[3]
                orig_area = orig_w * orig_h
                aug_area = aug_w * aug_h

                if orig_area > 0 and aug_area > orig_area * 1.02:
                    scale_factor = float(np.sqrt(orig_area / aug_area))
                    new_w = max(0.002, aug_w * scale_factor)
                    new_h = max(0.002, aug_h * scale_factor)
                    corrected.append([aug_cx, aug_cy, new_w, new_h])
                else:
                    corrected.append([aug_cx, aug_cy, aug_w, aug_h])
            else:
                corrected.append(aug)
    else:
        if len(orig_yolos) != len(aug_yolos):
            return aug_yolos
        for orig, aug in zip(orig_yolos, aug_yolos):
            orig_w, orig_h = orig[2], orig[3]
            aug_cx, aug_cy, aug_w, aug_h = aug[0], aug[1], aug[2], aug[3]

            orig_area = orig_w * orig_h
            aug_area = aug_w * aug_h

            if orig_area > 0 and aug_area > orig_area * 1.02:
                scale_factor = float(np.sqrt(orig_area / aug_area))
                new_w = max(0.002, aug_w * scale_factor)
                new_h = max(0.002, aug_h * scale_factor)
                corrected.append([aug_cx, aug_cy, new_w, new_h])
            else:
                corrected.append([aug_cx, aug_cy, aug_w, aug_h])

    return corrected


if A is not None:
    class BboxSafeCoarseDropout(A.CoarseDropout):
        def apply_to_bbox(self, bbox, **params):
            return bbox

        def apply_to_keypoint(self, keypoint, **params):
            return keypoint
else:
    class BboxSafeCoarseDropout:
        pass


def build_augmentation_pipeline(options):
    if A is None: return None
    transforms = []
    if aug_transform_enabled(options, 'hflip'):
        transforms.append(A.HorizontalFlip(p=float(options['hflip'].get('p', 0.5))))
    if aug_transform_enabled(options, 'vflip'):
        transforms.append(A.VerticalFlip(p=float(options['vflip'].get('p', 0.5))))
    if aug_transform_enabled(options, 'rotate90'):
        transforms.append(A.RandomRotate90(p=float(options['rotate90'].get('p', 0.5))))
    if aug_transform_enabled(options, 'rotate'):
        transforms.append(
            A.Rotate(limit=int(options['rotate'].get('limit', 15)), p=float(options['rotate'].get('p', 0.5)), border_mode=cv2.BORDER_CONSTANT,
                     value=0))
    if aug_transform_enabled(options, 'ssr'):
        transforms.append(A.ShiftScaleRotate(shift_limit=float(options['ssr'].get('shift', 0.0625)), scale_limit=float(options['ssr'].get('scale', 0.1)),
                                             rotate_limit=int(options['ssr'].get('rotate', 15)), p=float(options['ssr'].get('p', 0.5)),
                                             border_mode=cv2.BORDER_CONSTANT, value=0))
    if aug_transform_enabled(options, 'affine'):
        limit = int(options['affine'].get('shear', 10))
        transforms.append(
            A.Affine(shear={'x': (-limit, limit), 'y': (-limit, limit)}, p=float(options['affine'].get('p', 0.5)), cval=0))
    if aug_transform_enabled(options, 'crop'):
        transforms.append(A.CropAndPad(percent=(-0.15, 0.0), pad_mode=cv2.BORDER_CONSTANT, p=float(options['crop'].get('p', 0.5))))

    if aug_transform_enabled(options, 'grayscale'):
        transforms.append(A.ToGray(p=float(options['grayscale'].get('p', 0.5))))
    if aug_transform_enabled(options, 'hsv'):
        transforms.append(A.HueSaturationValue(hue_shift_limit=int(options['hsv'].get('h', 20)), sat_shift_limit=int(options['hsv'].get('s', 30)),
                                               val_shift_limit=int(options['hsv'].get('v', 20)), p=float(options['hsv'].get('p', 0.5))))
    if aug_transform_enabled(options, 'bc'):
        transforms.append(
            A.RandomBrightnessContrast(brightness_limit=float(options['bc'].get('b', 0.2)), contrast_limit=float(options['bc'].get('c', 0.2)),
                                       p=float(options['bc'].get('p', 0.5))))

    if aug_transform_enabled(options, 'blur'):
        transforms.append(A.GaussianBlur(blur_limit=(3, int(options['blur'].get('limit', 7))), p=float(options['blur'].get('p', 0.5))))
    if aug_transform_enabled(options, 'noise'):
        transforms.append(A.GaussNoise(var_limit=(10.0, float(options['noise'].get('limit', 50.0))), p=float(options['noise'].get('p', 0.5))))

    if aug_transform_enabled(options, 'cutout'):
        cutout_cfg = options['cutout']
        max_size = int(cutout_cfg.get('size', 64))
        min_size = max(1, max_size // 2)
        holes = int(cutout_cfg.get('holes', 1))
        p = float(cutout_cfg.get('p', 0.5))
        transforms.append(
            BboxSafeCoarseDropout(
                max_holes=holes,
                min_holes=1,
                max_height=max_size,
                max_width=max_size,
                min_height=min_size,
                min_width=min_size,
                p=p
            )
        )

    if not transforms: return None
    return A.Compose(transforms,
                     bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels', 'track_ids'], min_visibility=0.1))

def build_augmentation_pipeline_for_keypoints(options):
    if A is None: return None
    transforms = []
    if aug_transform_enabled(options, 'hflip'):
        transforms.append(A.HorizontalFlip(p=float(options['hflip'].get('p', 0.5))))
    if aug_transform_enabled(options, 'vflip'):
        transforms.append(A.VerticalFlip(p=float(options['vflip'].get('p', 0.5))))
    if aug_transform_enabled(options, 'rotate90'):
        transforms.append(A.RandomRotate90(p=float(options['rotate90'].get('p', 0.5))))
    if aug_transform_enabled(options, 'rotate'):
        transforms.append(
            A.Rotate(limit=int(options['rotate'].get('limit', 15)), p=float(options['rotate'].get('p', 0.5)), border_mode=cv2.BORDER_CONSTANT,
                     value=0))
    if aug_transform_enabled(options, 'ssr'):
        transforms.append(A.ShiftScaleRotate(shift_limit=float(options['ssr'].get('shift', 0.0625)), scale_limit=float(options['ssr'].get('scale', 0.1)),
                                             rotate_limit=int(options['ssr'].get('rotate', 15)), p=float(options['ssr'].get('p', 0.5)),
                                             border_mode=cv2.BORDER_CONSTANT, value=0))
    if aug_transform_enabled(options, 'affine'):
        limit = int(options['affine'].get('shear', 10))
        transforms.append(
            A.Affine(shear={'x': (-limit, limit), 'y': (-limit, limit)}, p=float(options['affine'].get('p', 0.5)), cval=0))
    if aug_transform_enabled(options, 'crop'):
        transforms.append(A.CropAndPad(percent=(-0.15, 0.0), pad_mode=cv2.BORDER_CONSTANT, p=float(options['crop'].get('p', 0.5))))

    if aug_transform_enabled(options, 'grayscale'):
        transforms.append(A.ToGray(p=float(options['grayscale'].get('p', 0.5))))
    if aug_transform_enabled(options, 'hsv'):
        transforms.append(A.HueSaturationValue(hue_shift_limit=int(options['hsv'].get('h', 20)), sat_shift_limit=int(options['hsv'].get('s', 30)),
                                               val_shift_limit=int(options['hsv'].get('v', 20)), p=float(options['hsv'].get('p', 0.5))))
    if aug_transform_enabled(options, 'bc'):
        transforms.append(
            A.RandomBrightnessContrast(brightness_limit=float(options['bc'].get('b', 0.2)), contrast_limit=float(options['bc'].get('c', 0.2)),
                                       p=float(options['bc'].get('p', 0.5))))

    if aug_transform_enabled(options, 'blur'):
        transforms.append(A.GaussianBlur(blur_limit=(3, int(options['blur'].get('limit', 7))), p=float(options['blur'].get('p', 0.5))))
    if aug_transform_enabled(options, 'noise'):
        transforms.append(A.GaussNoise(var_limit=(10.0, float(options['noise'].get('limit', 50.0))), p=float(options['noise'].get('p', 0.5))))

    if aug_transform_enabled(options, 'cutout'):
        cutout_cfg = options['cutout']
        max_size = int(cutout_cfg.get('size', 64))
        min_size = max(1, max_size // 2)
        holes = int(cutout_cfg.get('holes', 1))
        p = float(cutout_cfg.get('p', 0.5))
        transforms.append(
            BboxSafeCoarseDropout(
                max_holes=holes,
                min_holes=1,
                max_height=max_size,
                max_width=max_size,
                min_height=min_size,
                min_width=min_size,
                p=p
            )
        )

    if not transforms: return None
    return A.Compose(transforms, keypoint_params=A.KeypointParams(format='xy', label_fields=['keypoint_labels'], remove_invisible=False))

def process_frame_worker(args):
    frame_info = {}
    try:
        frame_info, target_img_dir, target_lbl_dir, class_map, augmentation_options = args[:5]
        _image_format = args[5] if len(args) > 5 else None
        save_media = parse_bool_option(args[6], True) if len(args) > 6 else True
        if not save_media and frame_info.get("type") == "augmented":
            raise ValueError(
                "Augmentation requires save_media=True: augmented images "
                "cannot be produced by a labels-only export.")

        augment_pipeline = None
        is_augmented = frame_info.get("type") == "augmented"
        if is_augmented:
            if parse_bool_option(
                    (augmentation_options or {}).get("enabled"), False):
                augment_pipeline = build_augmentation_pipeline(
                    augmentation_options)
            if augment_pipeline is None:
                # Never write a duplicate of the original under an
                # augmented name.
                raise ValueError(
                    "Augmented frame has no augmentation pipeline "
                    "(augmentation disabled, albumentations missing, "
                    "or no transforms enabled); duplicate not written.")

        if is_augmented:
            base_filename = frame_info["augmented_id"]
        else:
            base_filename = native_frame_stem(frame_info)

        # Labels-only: peek, never materialize/decode the GOP frame.
        src_img_path = resolve_frame_image_path(frame_info, save_media)
        image = None
        if save_media:
            if not src_img_path or not os.path.exists(src_img_path):
                logging.warning(f"Source file not found, skipping: {src_img_path}")
                return missing_source_result(frame_info)
            image = cv2.imread(src_img_path)
            if image is None:
                logging.warning(f"Failed to read image at {src_img_path}")
                return unreadable_source_result(frame_info)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process annotations
        annotations: AnnotationData = frame_info["annotations"]
        loss_counts = {}
        def note_loss(reason, obj=None, detail=None):
            if not is_augmented:
                add_export_loss_count(
                    loss_counts, reason,
                    getattr(obj, "type", None),
                    export_loss_example(
                        obj, frame_info.get("frame_number"), detail))
        dropped_non_finite = annotations.sanitize_non_finite()
        if dropped_non_finite and not is_augmented:
            add_export_loss_count(
                loss_counts,
                "dropped object with empty or invalid geometry "
                "(non-finite numeric values)", None,
                export_loss_example(
                    None, frame_info.get("frame_number")),
                count=dropped_non_finite)
        if not is_augmented:
            add_task_frame_loss_counts(
                loss_counts, annotations,
                frame_info.get("frame_number"))
        # Coordinates are display-orientation and the exported image
        # is baked to display size, so normalize by the display size
        # (exported_image_size), not the possibly stored-orientation
        # recorded frame dimensions.
        disp_w, disp_h = exported_frame_size(
            frame_info,
            src_img_path if src_img_path
            and os.path.exists(src_img_path) else None)
        img_w = float(disp_w or (image.shape[1] if image is not None else 0))
        img_h = float(disp_h or (image.shape[0] if image is not None else 0))
        if img_w <= 0 or img_h <= 0:
            raise ValueError(
                "Frame width/height are required for a labels-only "
                "YOLO detection export (no image is decoded).")
        
        yolo_bboxes = []
        class_indices = []
        track_ids = []
        for i, obj in enumerate(annotations.objects):
            if getattr(obj, 'type', None) in ('keypoint', 'mask', 'tag'):
                note_loss("dropped unsupported object type", obj)
                continue
            if obj.label not in class_map:
                note_loss("dropped object whose label is not in "
                          "the class list", obj)
                continue
            if True:
                bbox = obj.get_bbox()
                if not bbox or len(bbox) != 4:
                    note_loss("dropped object with empty or invalid "
                              "geometry", obj)
                    continue
                x1, y1, x2, y2 = bbox
                x_min, x_max = min(float(x1), float(x2)), max(float(x1), float(x2))
                y_min, y_max = min(float(y1), float(y2)), max(float(y1), float(y2))

                # Normalize and clamp safely to [0.002, 0.998] to prevent Albumentations 1.0.0 integer +1 pixel overflow
                norm_x1 = max(0.002, min(0.998, x_min / img_w))
                norm_y1 = max(0.002, min(0.998, y_min / img_h))
                norm_x2 = max(0.002, min(0.998, x_max / img_w))
                norm_y2 = max(0.002, min(0.998, y_max / img_h))

                w = norm_x2 - norm_x1
                h = norm_y2 - norm_y1
                if w <= 0.001 or h <= 0.001:
                    note_loss("dropped object with empty or invalid "
                              "geometry (degenerate or outside "
                              "the image after clamping)", obj)
                    continue
                if not is_augmented:
                    add_task_object_loss_counts(
                        loss_counts, obj,
                        frame_info.get("frame_number"),
                        geometry_reason=(
                            "reduced object geometry to its "
                            "bounding box"
                            if obj.type != "bbox" else None))
                    if x_min < 0 or y_min < 0 or x_max > img_w \
                            or y_max > img_h:
                        note_loss("clamped coordinates outside "
                                  "the image to the image bounds",
                                  obj)

                cx = norm_x1 + w / 2.0
                cy = norm_y1 + h / 2.0

                yolo_bboxes.append([cx, cy, w, h])
                class_indices.append(class_map[obj.label])
                track_ids.append(i)

        if not yolo_bboxes and not is_augmented:
            # We can still export images without labels for background, but typical YOLO requires at least one bbox or an empty txt
            pass # Keep it for empty label file

        if is_augmented and augment_pipeline:
            transformed = augment_pipeline(image=image, bboxes=yolo_bboxes, class_labels=class_indices, track_ids=track_ids)
            image_aug_rgb = transformed['image']
            bboxes_aug_yolo_tuples = transformed['bboxes']
            labels_aug_indices = transformed['class_labels']
            aug_track_ids = transformed['track_ids']

            for _ in range(max(0, len(yolo_bboxes)
                               - len(labels_aug_indices))):
                add_export_loss_count(
                    loss_counts,
                    "dropped bbox during augmentation "
                    "(below visibility threshold)", "bbox",
                    export_loss_example(
                        None, frame_info.get("frame_number")))
            corrected_tuples = tight_fit_bbox(yolo_bboxes, bboxes_aug_yolo_tuples, orig_ids=track_ids, aug_ids=aug_track_ids)
            bboxes_aug_yolo = [(labels_aug_indices[i], *box) for i, box in enumerate(corrected_tuples)]
        else:
            image_aug_rgb = image
            bboxes_aug_yolo = [(class_indices[i], *box) for i, box in enumerate(yolo_bboxes)]

        output_image_path = os.path.join(target_img_dir, base_filename + export_image_extension({"export_image_format": _image_format} if _image_format else None))
        if save_media:
            final_image_bgr = cv2.cvtColor(image_aug_rgb, cv2.COLOR_RGB2BGR)
            write_export_image(output_image_path, final_image_bgr)

        yolo_content_lines = [f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for class_id, x, y, w, h in bboxes_aug_yolo]
        output_label_path = os.path.join(target_lbl_dir, base_filename + '.txt')
        with open(output_label_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(yolo_content_lines))

        # Labels-only reports the label path; loss counts ride along
        # either way for main-process aggregation.
        return (output_image_path if save_media else output_label_path,
                serialize_export_loss_counts(loss_counts))

    except Exception as e:
        ref = frame_info if isinstance(frame_info, dict) else {}
        logging.error(f"Error processing frame {ref.get('augmented_id') or ref.get('frame_number')}: {e}")
        logging.error(traceback.format_exc())
        return worker_error_result(frame_info, e)

@ExporterRegistry.register
class YoloDetectionExporter(BaseExporter):
    key = "yolo_v8_detect"
    display_name = "YOLO Detection (v5/v7/v8/v9/v11)"
    annotation_types = ["detection"]
    supports_augmentation = True

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        save_media = validate_save_media_options(options, "YOLO detection")
        dataset_uuid = options.get("dataset_uuid")
        eval_percent = options.get("eval_percent", 20.0)
        test_percent = options.get("test_percent", 10.0)
        class_map = {name: i for i, name in enumerate(class_list)}

        is_aug_enabled, augmentation_options = resolve_augmentation(
            self, options, "YOLO detection",
            build_augmentation_pipeline, A is not None)
        multiplication_factor = 1
        if is_aug_enabled:
            multiplication_factor = augmentation_multiply_factor(
                self, augmentation_options, "YOLO detection")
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

        if os.path.exists(export_dir): shutil.rmtree(export_dir)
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
            database.update_dataset_status(dataset_uuid, status="PROCESSING",
                                           message=f"Processing {len(all_tasks)} images across {safe_workers} CPU cores...")
        
        processed_count = 0
        skipped_count = 0
        malformed_count = 0
        skipped_seen = set()
        with Pool(processes=safe_workers) as pool:
            for result in pool.imap_unordered(process_frame_worker, all_tasks):
                if note_worker_skip(self, result, skipped_seen):
                    skipped_count += 1
                    continue
                if is_valid_path_worker_result(result):
                    note_export_loss_counts(
                        self, "YOLO detection", result[1])
                    processed_count += 1
                    if processed_count % 50 == 0 and dataset_uuid:
                        progress_msg = f"Processed {processed_count}/{len(all_tasks)} images..."
                        database.update_dataset_status(dataset_uuid, status="PROCESSING", message=progress_msg)
                else:
                    malformed_count += 1
        note_malformed_worker_results(
            self, "YOLO detection", malformed_count)
        # Raises on unaccounted results or when every frame failed,
        # before data.yaml marks the export as successful.
        flush_export_loss_warnings(self, "YOLO detection")
        verify_worker_export(self, "YOLO detection", len(all_tasks),
                             processed_count, skipped_count)

        if yaml:
            yaml_content = {'path': f"../datasets/{os.path.basename(export_dir)}", 'train': 'images/train', 'val': 'images/val',
                            'test': 'images/test', 'nc': len(class_list), 'names': class_list}
            with open(os.path.join(export_dir, 'data.yaml'), 'w', encoding='utf-8') as f:
                yaml.dump(yaml_content, f, sort_keys=False)
        
