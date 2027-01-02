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
    verify_worker_export,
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

        is_augmented = frame_info.get("type") == "augmented"
        augment_pipeline = None
        if is_augmented and augmentation_options and augmentation_options.get("enabled", False):
            augment_pipeline = build_augmentation_pipeline_for_keypoints(augmentation_options)

        base_filename = f"{frame_info['video_uuid']}_{frame_info['frame_number']:05d}"
        if is_augmented:
            base_filename = frame_info["augmented_id"]

        src_img_path = file_storage.ensure_frame_image(frame_info['video_uuid'], frame_info['frame_number'])
        if not os.path.exists(src_img_path):
            logging.warning(f"Source file not found, skipping: {src_img_path}")
            return missing_source_result(frame_info)

        dst_img_path = os.path.join(target_img_dir, f"{base_filename}" + export_image_extension({"export_image_format": _image_format} if _image_format else None))
        txt_filename = f"{base_filename}.txt"
        dst_lbl_path = os.path.join(target_lbl_dir, txt_filename)

        image_bgr = cv2.imread(src_img_path)
        if image_bgr is None:
            logging.warning(f"Failed to read image at {src_img_path}")
            return unreadable_source_result(frame_info)

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        im_h, im_w = image_rgb.shape[:2]

        annotations: AnnotationData = frame_info["annotations"]
        obb_objects = []
        skipped_invalid = 0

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
                else:
                    skipped_invalid += 1
            elif obj.type == "bbox" and obj.bbox and len(obj.bbox) == 4:
                # Convert axis-aligned bbox to 4 corners
                x1, y1, x2, y2 = obj.bbox
                corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                obb_objects.append(AnnotationObject(id=obj.id, type="obb", label=obj.label, points=corners))
            elif obj.type == "polygon" and obj.points and len(obj.points) >= 3:
                # Fit minAreaRect from polygon vertices
                poly_np = np.array(obj.points, dtype=np.float32)
                rect = cv2.minAreaRect(poly_np)
                box_pts = cv2.boxPoints(rect).tolist()
                obb_objects.append(AnnotationObject(id=obj.id, type="obb", label=obj.label, points=box_pts))

        if is_augmented and augment_pipeline and obb_objects:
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
                if len(pts) >= 4:
                    coords = obb_to_normalized_yolo(pts[:4], aug_w, aug_h)
                    coord_str = " ".join(f"{c:.6f}" for c in coords)
                    lines.append(f"{cls_idx} {coord_str}")

            with open(dst_lbl_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))

            return (len(lines), skipped_invalid)

        else:
            # Copy original image
            copy_export_image(src_img_path, dst_img_path)

            lines = []
            for obj in obb_objects:
                cls_idx = class_map[obj.label]
                coords = obb_to_normalized_yolo(obj.points[:4], im_w, im_h)
                coord_str = " ".join(f"{c:.6f}" for c in coords)
                lines.append(f"{cls_idx} {coord_str}")

            with open(dst_lbl_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))

            return (len(lines), skipped_invalid)

    except Exception as e:
        logging.error(f"Error processing OBB frame: {e}", exc_info=True)
        return worker_error_result(frame_info, e)


@ExporterRegistry.register
class YoloObbExporter(BaseExporter):
    key = "yolo_obb"
    display_name = "Ultralytics YOLO OBB (v8/v11)"
    annotation_types = ["obb"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        """
        Exports dataset into Ultralytics YOLO-OBB format.
        Labels format: class_idx x1 y1 x2 y2 x3 y3 x4 y4 (normalized to [0, 1])
        """
        logging.info(f"Starting YOLO-OBB dataset export to: {export_dir}")
        self.last_warnings = []
        dataset_uuid = options.get("dataset_uuid")
        eval_percent = options.get("eval_percent", 20.0)
        test_percent = options.get("test_percent", 10.0)
        augmentation_options = options.get("augmentation_options", {})
        export_options = options.get("export_options", {})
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
            train_tasks.append((f, dirs["train"][0], dirs["train"][1], class_map, None, export_image_extension(options)[1:]))

        if augmentation_options and augmentation_options.get("enabled", False):
            mult = int(augmentation_options.get("multiply_factor", 3))
            mult = max(1, min(mult, 20))
            logging.info(f"YOLO-OBB Augmentation enabled: multiply_factor = {mult}")
            for f in raw_train:
                for aug_i in range(1, mult + 1):
                    aug_frame_info = dict(f)
                    aug_frame_info["type"] = "augmented"
                    aug_frame_info["augmented_id"] = f"{f['video_uuid']}_{f['frame_number']:05d}_aug_{aug_i}"
                    train_tasks.append((aug_frame_info, dirs["train"][0], dirs["train"][1], class_map, augmentation_options, export_image_extension(options)[1:]))

        val_tasks = [(f, dirs["val"][0], dirs["val"][1], class_map, None, export_image_extension(options)[1:]) for f in raw_val]
        test_tasks = [(f, dirs["test"][0], dirs["test"][1], class_map, None, export_image_extension(options)[1:]) for f in raw_test]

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
        for r in results:
            if note_worker_skip(self, r, skipped_seen):
                skipped_count += 1
            elif r is not None:
                ok_results.append(r)
        processed_count = len(ok_results)
        # Raises on unaccounted results or when every frame failed,
        # before data.yaml/classes.txt mark the export successful.
        verify_worker_export(self, "YOLO-OBB", total_tasks,
                             processed_count, skipped_count)
        total_obb_written = sum(r[0] for r in ok_results if isinstance(r, tuple) and isinstance(r[0], int) and r[0] > 0)
        skipped_invalid_total = sum(r[1] for r in ok_results if isinstance(r, tuple) and len(r) > 1 and isinstance(r[1], int) and r[1] > 0)
        if skipped_invalid_total > 0:
            self.last_warnings.append(
                f"Skipped {skipped_invalid_total} incomplete/malformed OBB object(s) during YOLO-OBB export."
            )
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
