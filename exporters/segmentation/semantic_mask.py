import os
import cv2
import numpy as np
import shutil
import logging
import traceback
import random
from concurrent.futures import ThreadPoolExecutor

try:
    import albumentations as A
except ImportError:
    A = None

from ..base import (
    BaseExporter, partition_dataset_frames, export_image_extension,
    copy_export_image, write_export_image, missing_source_result,
    unreadable_source_result, worker_error_result, note_worker_skip,
    verify_worker_export,
)
from .. import ExporterRegistry
from annotation_model import AnnotationData
import file_storage
import settings_manager


def build_semantic_aug_pipeline(options):
    if A is None:
        return None
    transforms = []
    if options.get('hflip', {}).get('enabled'):
        transforms.append(A.HorizontalFlip(p=options['hflip']['p']))
    if options.get('vflip', {}).get('enabled'):
        transforms.append(A.VerticalFlip(p=options['vflip']['p']))
    if options.get('rotate90', {}).get('enabled'):
        transforms.append(A.RandomRotate90(p=options['rotate90']['p']))
    if options.get('rotate', {}).get('enabled'):
        transforms.append(
            A.Rotate(limit=options['rotate']['limit'], p=options['rotate']['p'], border_mode=cv2.BORDER_CONSTANT, value=0)
        )
    if options.get('ssr', {}).get('enabled'):
        transforms.append(
            A.ShiftScaleRotate(
                shift_limit=options['ssr']['shift'],
                scale_limit=options['ssr']['scale'],
                rotate_limit=options['ssr']['rotate'],
                p=options['ssr']['p'],
                border_mode=cv2.BORDER_CONSTANT,
                value=0
            )
        )
    if options.get('affine', {}).get('enabled'):
        limit = options['affine']['shear']
        transforms.append(
            A.Affine(shear={'x': (-limit, limit), 'y': (-limit, limit)}, p=options['affine']['p'], cval=0)
        )
    if options.get('crop', {}).get('enabled'):
        transforms.append(A.CropAndPad(percent=(-0.15, 0.0), pad_mode=cv2.BORDER_CONSTANT, p=options['crop']['p']))

    if options.get('grayscale', {}).get('enabled'):
        transforms.append(A.ToGray(p=options['grayscale']['p']))
    if options.get('hsv', {}).get('enabled'):
        transforms.append(
            A.HueSaturationValue(
                hue_shift_limit=options['hsv']['h'],
                sat_shift_limit=options['hsv']['s'],
                val_shift_limit=options['hsv']['v'],
                p=options['hsv']['p']
            )
        )
    if options.get('bc', {}).get('enabled'):
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=options['bc']['b'],
                contrast_limit=options['bc']['c'],
                p=options['bc']['p']
            )
        )

    if options.get('blur', {}).get('enabled'):
        transforms.append(A.GaussianBlur(blur_limit=(3, options['blur']['limit']), p=options['blur']['p']))
    if options.get('noise', {}).get('enabled'):
        transforms.append(A.GaussNoise(var_limit=(10.0, options['noise']['limit']), p=options['noise']['p']))

    if options.get('cutout', {}).get('enabled'):
        cutout_cfg = options['cutout']
        max_size = int(cutout_cfg.get('size', 64))
        min_size = max(1, max_size // 2)
        holes = int(cutout_cfg.get('holes', 1))
        p = float(cutout_cfg.get('p', 0.5))
        transforms.append(
            A.CoarseDropout(
                max_holes=holes,
                min_holes=1,
                max_height=max_size,
                max_width=max_size,
                min_height=min_size,
                min_width=min_size,
                p=p
            )
        )

    if not transforms:
        return None
    return A.Compose(transforms)


def process_semantic_frame_worker(args):
    frame_info = {}
    try:
        frame_info, target_img_dir, target_mask_dir, class_map, augmentation_options = args[:5]
        _image_format = args[5] if len(args) > 5 else None
        is_augmented = frame_info.get("type") == "augmented"
        base_filename = (
            frame_info["augmented_id"]
            if is_augmented
            else f"{frame_info['video_uuid']}_{frame_info['frame_number']:05d}"
        )

        dst_img_path = os.path.join(target_img_dir, base_filename + export_image_extension({"export_image_format": _image_format} if _image_format else None))
        dst_mask_path = os.path.join(target_mask_dir, base_filename + '.png')

        src_img_path = file_storage.ensure_frame_image(frame_info['video_uuid'], frame_info['frame_number'])
        if not os.path.exists(src_img_path):
            logging.warning(f"Source frame not found: {src_img_path}")
            return missing_source_result(frame_info)

        image = cv2.imread(src_img_path)
        if image is None:
            logging.warning(f"Failed to read image at {src_img_path}")
            return unreadable_source_result(frame_info)
        
        height, width = image.shape[:2]
        # Background is 0, class IDs are 1..N
        mask = np.zeros((height, width), dtype=np.uint8)

        annotations: AnnotationData = frame_info["annotations"]
        polygons_data = annotations.get_polygons()
        bboxes_data = annotations.get_bboxes()

        if bboxes_data:
            # Render bboxes first so polygon annotations take precedence when overlapping
            for obj in bboxes_data:
                if obj.label in class_map and obj.bbox and len(obj.bbox) == 4:
                    cls_val = class_map[obj.label] + 1
                    x1, y1, x2, y2 = [int(v) for v in obj.bbox]
                    cv2.rectangle(mask, (x1, y1), (x2, y2), color=int(cls_val), thickness=-1)
        if polygons_data:
            for obj in polygons_data:
                if obj.label in class_map and obj.polygon and len(obj.polygon) >= 3:
                    cls_val = class_map[obj.label] + 1  # 0 is Background
                    effective_poly = obj.get_effective_polygon() if hasattr(obj, 'get_effective_polygon') else obj.polygon
                    if effective_poly and len(effective_poly) >= 3:
                        pts = np.array(effective_poly, dtype=np.int32)
                        cv2.fillPoly(mask, [pts], color=int(cls_val))

        if is_augmented and A is not None and augmentation_options.get("enabled", False):
            pipeline = build_semantic_aug_pipeline(augmentation_options)
            if pipeline:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                transformed = pipeline(image=image_rgb, mask=mask)
                image_aug = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)
                mask_aug = transformed['mask']
            else:
                image_aug = image
                mask_aug = mask
        else:
            image_aug = image
            mask_aug = mask

        write_export_image(dst_img_path, image_aug)
        cv2.imwrite(dst_mask_path, mask_aug)
        return dst_img_path

    except Exception as e:
        ref = frame_info if isinstance(frame_info, dict) else {}
        logging.error(f"Error processing semantic frame {ref.get('frame_number')}: {e}")
        logging.error(traceback.format_exc())
        return worker_error_result(frame_info, e)


@ExporterRegistry.register
class SemanticMaskExporter(BaseExporter):
    key = "semantic_mask"
    display_name = "Semantic Segmentation Mask (PNG 8-bit Indexed)"
    annotation_types = ["segmentation", "detection"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        eval_percent = options.get("eval_percent", 20.0)
        test_percent = options.get("test_percent", 10.0)
        augmentation_options = options.get("augmentation_options", {})

        class_map = {name: i for i, name in enumerate(class_list)}

        is_aug_enabled = A is not None and augmentation_options.get("enabled", False)
        multiplication_factor = int(augmentation_options.get("multiply_factor", 1)) if is_aug_enabled else 1

        settings = settings_manager.load_settings()
        split_strategy = options.get("split_strategy") or settings.get("dataset_split_strategy", "group_by_video")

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
                    aug_id = f"aug_{i}_{frame_info['video_uuid']}_{frame_info['frame_number']:05d}"
                    train_data.append({"type": "augmented", "augmented_id": aug_id, **frame_info})

        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        dir_map = {
            'train': (os.path.join(export_dir, 'images', 'train'), os.path.join(export_dir, 'masks', 'train')),
            'val': (os.path.join(export_dir, 'images', 'val'), os.path.join(export_dir, 'masks', 'val')),
            'test': (os.path.join(export_dir, 'images', 'test'), os.path.join(export_dir, 'masks', 'test')),
        }
        for img_dir, mask_dir in dir_map.values():
            os.makedirs(img_dir, exist_ok=True)
            os.makedirs(mask_dir, exist_ok=True)

        all_tasks = []
        for split_name, split_data in [('train', train_data), ('val', val_data), ('test', test_data)]:
            img_dir, mask_dir = dir_map[split_name]
            for frame_info in split_data:
                all_tasks.append((frame_info, img_dir, mask_dir, class_map, augmentation_options, export_image_extension(options)[1:]))

        settings = settings_manager.load_settings()
        max_workers = int(settings.get('export_safe_workers', os.cpu_count() or 4))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(
                process_semantic_frame_worker, all_tasks))
        skipped_seen = set()
        skipped_count = 0
        processed_count = 0
        for result in results:
            if note_worker_skip(self, result, skipped_seen):
                skipped_count += 1
            elif result:
                processed_count += 1
        verify_worker_export(self, "semantic mask", len(all_tasks),
                             processed_count, skipped_count)

        # Write classes.txt
        classes_txt_path = os.path.join(export_dir, 'classes.txt')
        with open(classes_txt_path, 'w', encoding='utf-8') as f:
            f.write("0: background\n")
            for idx, name in enumerate(class_list):
                f.write(f"{idx + 1}: {name}\n")
