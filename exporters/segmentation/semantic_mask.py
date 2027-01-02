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
    verify_worker_export, parse_bool_option, resolve_frame_image_path,
    validate_save_media_options, add_export_loss_count,
    serialize_export_loss_counts, note_export_loss_counts,
    flush_export_loss_warnings, export_loss_example,
    aug_transform_enabled, resolve_augmentation,
    augmentation_multiply_factor, is_valid_path_worker_result,
    note_malformed_worker_results, native_frame_stem,
    exported_frame_size,
)
from .. import ExporterRegistry
from annotation_model import AnnotationData
import file_storage
import settings_manager


def build_semantic_aug_pipeline(options):
    if A is None:
        return None
    transforms = []
    if aug_transform_enabled(options, 'hflip'):
        transforms.append(A.HorizontalFlip(p=(options.get('hflip') or {}).get('p', 0.5)))
    if aug_transform_enabled(options, 'vflip'):
        transforms.append(A.VerticalFlip(p=(options.get('vflip') or {}).get('p', 0.5)))
    if aug_transform_enabled(options, 'rotate90'):
        transforms.append(A.RandomRotate90(p=(options.get('rotate90') or {}).get('p', 0.5)))
    if aug_transform_enabled(options, 'rotate'):
        transforms.append(
            A.Rotate(limit=(options.get('rotate') or {}).get('limit', 15), p=(options.get('rotate') or {}).get('p', 0.5), border_mode=cv2.BORDER_CONSTANT, value=0)
        )
    if aug_transform_enabled(options, 'ssr'):
        transforms.append(
            A.ShiftScaleRotate(
                shift_limit=(options.get('ssr') or {}).get('shift', 0.0625),
                scale_limit=(options.get('ssr') or {}).get('scale', 0.1),
                rotate_limit=(options.get('ssr') or {}).get('rotate', 15),
                p=(options.get('ssr') or {}).get('p', 0.5),
                border_mode=cv2.BORDER_CONSTANT,
                value=0
            )
        )
    if aug_transform_enabled(options, 'affine'):
        limit = (options.get('affine') or {}).get('shear', 10)
        transforms.append(
            A.Affine(shear={'x': (-limit, limit), 'y': (-limit, limit)}, p=(options.get('affine') or {}).get('p', 0.5), cval=0)
        )
    if aug_transform_enabled(options, 'crop'):
        transforms.append(A.CropAndPad(percent=(-0.15, 0.0), pad_mode=cv2.BORDER_CONSTANT, p=(options.get('crop') or {}).get('p', 0.5)))

    if aug_transform_enabled(options, 'grayscale'):
        transforms.append(A.ToGray(p=(options.get('grayscale') or {}).get('p', 0.5)))
    if aug_transform_enabled(options, 'hsv'):
        transforms.append(
            A.HueSaturationValue(
                hue_shift_limit=(options.get('hsv') or {}).get('h', 20),
                sat_shift_limit=(options.get('hsv') or {}).get('s', 30),
                val_shift_limit=(options.get('hsv') or {}).get('v', 20),
                p=(options.get('hsv') or {}).get('p', 0.5)
            )
        )
    if aug_transform_enabled(options, 'bc'):
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=(options.get('bc') or {}).get('b', 0.2),
                contrast_limit=(options.get('bc') or {}).get('c', 0.2),
                p=(options.get('bc') or {}).get('p', 0.5)
            )
        )

    if aug_transform_enabled(options, 'blur'):
        transforms.append(A.GaussianBlur(blur_limit=(3, (options.get('blur') or {}).get('limit', 7)), p=(options.get('blur') or {}).get('p', 0.5)))
    if aug_transform_enabled(options, 'noise'):
        transforms.append(A.GaussNoise(var_limit=(10.0, (options.get('noise') or {}).get('limit', 50.0)), p=(options.get('noise') or {}).get('p', 0.5)))

    if aug_transform_enabled(options, 'cutout'):
        cutout_cfg = options.get('cutout') or {}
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
                augment_pipeline = build_semantic_aug_pipeline(
                    augmentation_options)
            if augment_pipeline is None:
                raise ValueError(
                    "Augmented frame has no augmentation pipeline "
                    "(augmentation disabled, albumentations missing, "
                    "or no transforms enabled); duplicate not written.")
        base_filename = (
            frame_info["augmented_id"]
            if is_augmented
            else native_frame_stem(frame_info)
        )

        dst_img_path = os.path.join(target_img_dir, base_filename + export_image_extension({"export_image_format": _image_format} if _image_format else None))
        dst_mask_path = os.path.join(target_mask_dir, base_filename + '.png')

        # Labels-only: masks are the labels; peek, never materialize
        # or decode the GOP frame just to size the mask.
        src_img_path = resolve_frame_image_path(frame_info, save_media)
        image = None
        if save_media:
            if not src_img_path or not os.path.exists(src_img_path):
                logging.warning(f"Source frame not found: {src_img_path}")
                return missing_source_result(frame_info)
            image = cv2.imread(src_img_path)
            if image is None:
                logging.warning(f"Failed to read image at {src_img_path}")
                return unreadable_source_result(frame_info)
        # Mask size is the display size annotations use: EXIF-rotated
        # sources declare display dimensions, and missing recorded
        # width/height fall back to the peeked source image header
        # (labels-only never materializes/decodes the GOP frame).
        width, height = exported_frame_size(
            frame_info,
            src_img_path if src_img_path
            and os.path.exists(src_img_path) else None)
        if (not width or not height) and image is not None:
            height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError(
                "Frame width/height are required for a semantic "
                "mask export when the source image size is unknown.")
        if image is not None and image.shape[:2] != (height, width):
            # Stored-orientation pixels vs display-size mask: bake
            # the orientation so image and mask stay aligned.
            from formats.base import copy_image_as
            import tempfile
            with tempfile.TemporaryDirectory() as tmp_dir:
                baked = os.path.join(
                    tmp_dir,
                    "frame" + (os.path.splitext(src_img_path)[1]
                               or ".jpg"))
                copy_image_as(src_img_path, baked)
                baked_image = cv2.imread(baked)
            if baked_image is not None:
                image = baked_image
        # Background is 0, class IDs are 1..N
        mask = np.zeros((height, width), dtype=np.uint8)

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
        # Every object is accounted for: only bbox/polygon render,
        # anything else (or a label outside the class list, or empty
        # geometry) is a counted drop, never a silent skip.
        renderable = []
        for obj in annotations.objects:
            if obj.label not in class_map:
                note_loss("dropped object whose label is not in "
                          "the class list", obj)
            elif obj.type == "bbox" and obj.bbox \
                    and len(obj.bbox) == 4:
                renderable.append(obj)
            elif obj.type == "polygon" and obj.polygon \
                    and len(obj.polygon) >= 3:
                renderable.append(obj)
            elif obj.type in ("bbox", "polygon"):
                note_loss("dropped object with empty or invalid "
                          "geometry", obj)
            else:
                note_loss("dropped unsupported object type", obj)
        # Render bboxes first so polygon annotations take precedence
        # when overlapping; overwritten overlap is counted.
        ordered = ([o for o in renderable if o.type == "bbox"]
                   + [o for o in renderable if o.type == "polygon"])
        for obj in ordered:
            cls_val = class_map[obj.label] + 1  # 0 is Background
            layer = np.zeros((height, width), dtype=np.uint8)
            if obj.type == "bbox":
                x1, y1, x2, y2 = [int(v) for v in obj.bbox]
                cv2.rectangle(layer, (x1, y1), (x2, y2),
                              color=int(cls_val), thickness=-1)
                note_loss("rendered bbox as a filled rectangle mask",
                          obj)
            else:
                effective_poly = obj.get_effective_polygon() \
                    if hasattr(obj, 'get_effective_polygon') \
                    else obj.polygon
                pts = np.array(effective_poly, dtype=np.int32)
                cv2.fillPoly(layer, [pts], color=int(cls_val))
            if not layer.any():
                note_loss("dropped object with empty or invalid "
                          "geometry (nothing rasterized inside "
                          "the image)", obj)
                continue
            overlap = (layer > 0) & (mask > 0) & (mask != cls_val)
            if overlap.any():
                note_loss("overwrote earlier mask pixels where "
                          "objects overlap (semantic mask keeps "
                          "one class per pixel)", obj)
            mask[layer > 0] = cls_val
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

        if is_augmented:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            transformed = augment_pipeline(image=image_rgb, mask=mask)
            image_aug = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)
            mask_aug = transformed['mask']
        else:
            image_aug = image
            mask_aug = mask

        if save_media:
            write_export_image(dst_img_path, image_aug)
        cv2.imwrite(dst_mask_path, mask_aug)
        # Labels-only reports the mask path; loss counts ride along
        # either way for main-process aggregation.
        return (dst_img_path if save_media else dst_mask_path,
                serialize_export_loss_counts(loss_counts))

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
    supports_augmentation = True

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        save_media = validate_save_media_options(options, "semantic mask")
        eval_percent = options.get("eval_percent", 20.0)
        test_percent = options.get("test_percent", 10.0)
        class_map = {name: i for i, name in enumerate(class_list)}

        is_aug_enabled, augmentation_options = resolve_augmentation(
            self, options, "semantic mask",
            build_semantic_aug_pipeline, A is not None)
        multiplication_factor = 1
        if is_aug_enabled:
            multiplication_factor = augmentation_multiply_factor(
                self, augmentation_options, "semantic mask")
            if multiplication_factor < 2:
                is_aug_enabled = False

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
                    aug_id = f"aug_{i}_{native_frame_stem(frame_info)}"
                    train_data.append({"type": "augmented", "augmented_id": aug_id, **frame_info})

        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        dir_map = {
            'train': (os.path.join(export_dir, 'images', 'train'), os.path.join(export_dir, 'masks', 'train')),
            'val': (os.path.join(export_dir, 'images', 'val'), os.path.join(export_dir, 'masks', 'val')),
            'test': (os.path.join(export_dir, 'images', 'test'), os.path.join(export_dir, 'masks', 'test')),
        }
        for img_dir, mask_dir in dir_map.values():
            if save_media:
                os.makedirs(img_dir, exist_ok=True)
            os.makedirs(mask_dir, exist_ok=True)

        all_tasks = []
        for split_name, split_data in [('train', train_data), ('val', val_data), ('test', test_data)]:
            img_dir, mask_dir = dir_map[split_name]
            for frame_info in split_data:
                all_tasks.append((frame_info, img_dir, mask_dir, class_map, augmentation_options, export_image_extension(options)[1:], save_media))

        settings = settings_manager.load_settings()
        max_workers = int(settings.get('export_safe_workers', os.cpu_count() or 4))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(
                process_semantic_frame_worker, all_tasks))
        skipped_seen = set()
        skipped_count = 0
        processed_count = 0
        malformed_count = 0
        for result in results:
            if note_worker_skip(self, result, skipped_seen):
                skipped_count += 1
            elif is_valid_path_worker_result(result):
                note_export_loss_counts(
                    self, "semantic mask", result[1])
                processed_count += 1
            else:
                malformed_count += 1
        note_malformed_worker_results(
            self, "semantic mask", malformed_count)
        flush_export_loss_warnings(self, "semantic mask")
        verify_worker_export(self, "semantic mask", len(all_tasks),
                             processed_count, skipped_count)

        # Write classes.txt
        classes_txt_path = os.path.join(export_dir, 'classes.txt')
        with open(classes_txt_path, 'w', encoding='utf-8') as f:
            f.write("0: background\n")
            for idx, name in enumerate(class_list):
                f.write(f"{idx + 1}: {name}\n")
