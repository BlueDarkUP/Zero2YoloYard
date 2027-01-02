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
    copy_export_image, write_export_image, missing_source_result,
    unreadable_source_result, worker_error_result, note_worker_skip,
    verify_worker_export, parse_bool_option, resolve_frame_image_path,
    validate_save_media_options, add_export_loss_count,
    serialize_export_loss_counts, note_export_loss_counts,
    flush_export_loss_warnings, export_loss_example,
    add_task_object_loss_counts, add_task_frame_loss_counts,
    resolve_augmentation, augmentation_multiply_factor,
    is_valid_obb_worker_result, note_malformed_worker_results,
    native_frame_stem, exported_frame_size,
)
from .. import ExporterRegistry
from annotation_model import AnnotationData, AnnotationObject, obb_to_normalized_yolo
from ..detection.yolo_detect import build_augmentation_pipeline_for_keypoints
import file_storage
import database
import settings_manager

try:
    import albumentations as A
except ImportError:
    A = None


def process_obb_frame_worker(args):
    """Worker function for processing a single OBB frame (original or augmented)."""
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
                # Pipeline None used to fall through to copying the
                # original image+labels under the augmented name.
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
        # Normalize by the display size annotations use: EXIF-rotated
        # sources declare display dimensions, and missing recorded
        # width/height fall back to the peeked source image header
        # (labels-only never materializes/decodes the GOP frame).
        im_w, im_h = exported_frame_size(
            frame_info,
            src_img_path if src_img_path
            and os.path.exists(src_img_path) else None)
        if (not im_w or not im_h) and image_rgb is not None:
            im_h, im_w = image_rgb.shape[:2]
        if im_w <= 0 or im_h <= 0:
            raise ValueError(
                "Frame width/height are required for a YOLO OBB "
                "export when the source image size is unknown.")
        if image_rgb is not None and image_rgb.shape[:2] != (im_h, im_w):
            from formats.base import copy_image_as
            import tempfile
            with tempfile.TemporaryDirectory() as tmp_dir:
                baked = os.path.join(
                    tmp_dir,
                    "frame" + (os.path.splitext(src_img_path)[1]
                               or ".jpg"))
                copy_image_as(src_img_path, baked)
                baked_bgr = cv2.imread(baked)
            if baked_bgr is not None:
                image_rgb = cv2.cvtColor(baked_bgr, cv2.COLOR_BGR2RGB)

        annotations: AnnotationData = frame_info["annotations"]
        obb_objects = []
        skipped_invalid = 0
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

        def _valid_obb_pts(raw_pts):
            if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 4:
                return None
            out = []
            for p in raw_pts[:4]:
                if not isinstance(p, (list, tuple)) or len(p) < 2:
                    return None
                try:
                    x, y = float(p[0]), float(p[1])
                except (TypeError, ValueError):
                    return None
                if not (np.isfinite(x) and np.isfinite(y)):
                    return None
                out.append([x, y])
            return out

        for obj in annotations.objects:
            if obj.label not in class_map:
                note_loss("dropped object whose label is not in "
                          "the class list", obj)
                continue
            if obj.type == "obb":
                pts_ok = _valid_obb_pts(obj.points) if obj.points else None
                if not pts_ok and isinstance(getattr(obj, "obb", None), dict):
                    om = obj.obb
                    if "corners" in om:
                        pts_ok = _valid_obb_pts(om.get("corners"))
                    elif all(k in om for k in ("cx", "cy", "w", "h")):
                        try:
                            rect = ((float(om["cx"]), float(om["cy"])), (float(om["w"]), float(om["h"])), float(om.get("angle_deg", obj.angle_deg or 0.0)))
                            if all(np.isfinite(v) for v in (rect[0][0], rect[0][1], rect[1][0], rect[1][1], rect[2])):
                                pts_ok = cv2.boxPoints(rect).tolist()
                        except (TypeError, ValueError):
                            pts_ok = None
                if pts_ok:
                    obb_objects.append(AnnotationObject(id=obj.id, type="obb", label=obj.label, points=pts_ok))
                    if not is_augmented:
                        add_task_object_loss_counts(
                            loss_counts, obj,
                            frame_info.get("frame_number"),
                            preserved=("rotation",),
                            geometry_reason=(
                                "truncated obb points to the "
                                "first 4 corners"
                                if obj.points and len(obj.points) > 4
                                else None))
                else:
                    skipped_invalid += 1
                    note_loss("dropped object with empty or invalid "
                              "geometry (incomplete/malformed obb)",
                              obj)
            elif obj.type == "bbox" and obj.bbox and len(obj.bbox) == 4:
                # Convert axis-aligned bbox to 4 corners
                x1, y1, x2, y2 = obj.bbox
                corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                obb_objects.append(AnnotationObject(id=obj.id, type="obb", label=obj.label, points=corners))
                if not is_augmented:
                    add_task_object_loss_counts(
                        loss_counts, obj,
                        frame_info.get("frame_number"),
                        geometry_reason="converted bbox to an "
                                        "axis-aligned obb")
            elif obj.type == "polygon" and obj.points and len(obj.points) >= 3:
                # Fit minAreaRect from polygon vertices
                poly_np = np.array(obj.points, dtype=np.float32)
                rect = cv2.minAreaRect(poly_np)
                box_pts = cv2.boxPoints(rect).tolist()
                obb_objects.append(AnnotationObject(id=obj.id, type="obb", label=obj.label, points=box_pts))
                if not is_augmented:
                    add_task_object_loss_counts(
                        loss_counts, obj,
                        frame_info.get("frame_number"),
                        geometry_reason="fitted a minimum-area "
                                        "rotated rectangle to the "
                                        "polygon (exact outline lost)")
            elif obj.type in ("bbox", "polygon"):
                note_loss("dropped object with empty or invalid "
                          "geometry", obj)
            else:
                note_loss("dropped unsupported object type", obj)

        if is_augmented and augment_pipeline:
            flat_kpts = []
            kpt_labels = []
            obb_info = []

            for obb_idx, obj in enumerate(obb_objects):
                corners = obj.points[:4]
                obb_info.append(class_map[obj.label])
                for pt in corners:
                    flat_kpts.append([float(pt[0]), float(pt[1])])
                    kpt_labels.append(obb_idx)

            transformed = augment_pipeline(image=image_rgb, keypoints=flat_kpts, keypoint_labels=kpt_labels)
            aug_image_rgb = transformed['image']
            aug_kpts = transformed['keypoints']
            aug_kpt_labels = transformed['keypoint_labels']

            aug_h, aug_w = aug_image_rgb.shape[:2]
            final_image_bgr = cv2.cvtColor(aug_image_rgb, cv2.COLOR_RGB2BGR)
            write_export_image(dst_img_path, final_image_bgr)

            lines = []
            for obb_idx, cls_idx in enumerate(obb_info):
                pts = [aug_kpts[idx] for idx, l_idx in enumerate(aug_kpt_labels) if l_idx == obb_idx]
                if len(pts) < 4:
                    add_export_loss_count(
                        loss_counts,
                        "dropped augmented obb with fewer than "
                        "4 corners after augmentation", "obb",
                        export_loss_example(
                            None, frame_info.get("frame_number")))
                if len(pts) >= 4:
                    coords = obb_to_normalized_yolo(pts[:4], aug_w, aug_h)
                    coord_str = " ".join(f"{c:.6f}" for c in coords)
                    lines.append(f"{cls_idx} {coord_str}")

            with open(dst_lbl_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))

            return (len(lines), skipped_invalid,
                    serialize_export_loss_counts(loss_counts))

        else:
            if save_media:
                copy_export_image(src_img_path, dst_img_path)

            lines = []
            for obj in obb_objects:
                cls_idx = class_map[obj.label]
                coords = obb_to_normalized_yolo(obj.points[:4], im_w, im_h)
                coord_str = " ".join(f"{c:.6f}" for c in coords)
                lines.append(f"{cls_idx} {coord_str}")

            with open(dst_lbl_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))

            return (len(lines), skipped_invalid,
                    serialize_export_loss_counts(loss_counts))

    except Exception as e:
        logging.error(f"Error processing OBB frame: {e}", exc_info=True)
        return worker_error_result(frame_info, e)


@ExporterRegistry.register
class YoloObbExporter(BaseExporter):
    key = "yolo_obb"
    display_name = "Ultralytics YOLO OBB (v8/v11)"
    annotation_types = ["obb"]
    supports_augmentation = True

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        """
        Exports dataset into Ultralytics YOLO-OBB format.
        Labels format: class_idx x1 y1 x2 y2 x3 y3 x4 y4 (normalized to [0, 1])
        """
        logging.info(f"Starting YOLO-OBB dataset export to: {export_dir}")
        self.last_warnings = []
        save_media = validate_save_media_options(options, "YOLO OBB")
        dataset_uuid = options.get("dataset_uuid")
        eval_percent = options.get("eval_percent", 20.0)
        test_percent = options.get("test_percent", 10.0)
        export_options = options.get("export_options") or {}
        split_strategy = export_options.get("split_strategy", "group_by_video")

        if not class_list:
            raise ValueError("Cannot export YOLO-OBB dataset with empty class list.")
        class_map = {name: idx for idx, name in enumerate(class_list)}

        # Clear stale images/labels so previous exports never pollute this dataset.
        for subdir in ("images", "labels"):
            sub_path = os.path.join(export_dir, subdir)
            if os.path.exists(sub_path):
                shutil.rmtree(sub_path)

        splits = ["train", "val", "test"]
        dirs = {}
        for s in splits:
            img_dir = os.path.join(export_dir, "images", s)
            lbl_dir = os.path.join(export_dir, "labels", s)
            if save_media:
                os.makedirs(img_dir, exist_ok=True)
            os.makedirs(lbl_dir, exist_ok=True)
            dirs[s] = (img_dir, lbl_dir)

        # 1. Split frames
        raw_train, raw_val, raw_test = partition_dataset_frames(
            frames_data, eval_percent, test_percent, split_strategy=split_strategy
        )

        # 2. Augment train frames if enabled
        train_tasks = []
        for f in raw_train:
            train_tasks.append((f, dirs["train"][0], dirs["train"][1], class_map, None, export_image_extension(options)[1:], save_media))

        is_aug_enabled, augmentation_options = resolve_augmentation(
            self, options, "YOLO-OBB",
            build_augmentation_pipeline_for_keypoints, A is not None)
        if is_aug_enabled:
            # OBB multiply_factor counts augmented copies per frame.
            mult = augmentation_multiply_factor(
                self, augmentation_options, "YOLO-OBB",
                default=3, minimum=1)
            mult = max(0, min(mult, 20))
            if mult:
                logging.info(f"YOLO-OBB Augmentation enabled: multiply_factor = {mult}")
            for f in raw_train:
                for aug_i in range(1, mult + 1):
                    aug_frame_info = dict(f)
                    aug_frame_info["type"] = "augmented"
                    aug_frame_info["augmented_id"] = f"{native_frame_stem(f)}_aug_{aug_i}"
                    train_tasks.append((aug_frame_info, dirs["train"][0], dirs["train"][1], class_map, augmentation_options, export_image_extension(options)[1:], save_media))

        val_tasks = [(f, dirs["val"][0], dirs["val"][1], class_map, None, export_image_extension(options)[1:], save_media) for f in raw_val]
        test_tasks = [(f, dirs["test"][0], dirs["test"][1], class_map, None, export_image_extension(options)[1:], save_media) for f in raw_test]

        all_tasks = train_tasks + val_tasks + test_tasks
        total_tasks = len(all_tasks)
        logging.info(f"Total OBB tasks to execute: {total_tasks} (Train: {len(train_tasks)}, Val: {len(val_tasks)}, Test: {len(test_tasks)})")

        settings = settings_manager.load_settings()
        workers = min(int(settings.get("export_safe_workers", max(1, cpu_count() - 1))), 8)

        # Process frames
        if workers > 1 and total_tasks > 4:
            with Pool(processes=workers) as pool:
                results = pool.map(process_obb_frame_worker, all_tasks)
        else:
            results = [process_obb_frame_worker(t) for t in all_tasks]

        skipped_seen = set()
        ok_results = []
        skipped_count = 0
        malformed_count = 0
        for r in results:
            if note_worker_skip(self, r, skipped_seen):
                skipped_count += 1
            elif is_valid_obb_worker_result(r):
                ok_results.append(r)
            else:
                malformed_count += 1
        note_malformed_worker_results(self, "YOLO-OBB", malformed_count)
        processed_count = len(ok_results)
        for r in ok_results:
            note_export_loss_counts(self, "YOLO-OBB", r[2])
        flush_export_loss_warnings(self, "YOLO-OBB")
        # Raises on unaccounted results or when every frame failed,
        # before data.yaml/classes.txt mark the export successful.
        verify_worker_export(self, "YOLO-OBB", total_tasks,
                             processed_count, skipped_count)
        total_obb_written = sum(r[0] for r in ok_results if isinstance(r, tuple) and isinstance(r[0], int) and r[0] > 0)
        logging.info(f"Successfully processed {processed_count}/{total_tasks} OBB frame items ({total_obb_written} OBB labels).")
        if total_tasks > 0 and (processed_count == 0 or total_obb_written == 0):
            warn_suffix = f" ({'; '.join(self.last_warnings)})" if self.last_warnings else ""
            raise ValueError(f"YOLO-OBB export produced no valid OBB labels.{warn_suffix}")

        # 3. Generate data.yaml
        yaml_content = {
            "path": export_dir,
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {idx: name for idx, name in enumerate(class_list)}
        }
        yaml_path = os.path.join(export_dir, "data.yaml")
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)

        # 4. Generate classes.txt
        classes_path = os.path.join(export_dir, "classes.txt")
        with open(classes_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(class_list))

        logging.info("YOLO-OBB dataset export completed successfully.")
