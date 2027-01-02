import os
import json
import shutil
import cv2
import logging
from ..base import (BaseExporter, export_image_extension, copy_export_image,
                    write_export_image, note_missing_source_image,
                    flush_missing_source_image_warnings, exported_frame_size,
                    resolve_frame_image_path, validate_save_media_options,
                    note_export_loss, flush_export_loss_warnings,
                    export_loss_example, note_task_object_degradation,
                    note_task_frame_degradation,
                    reference_image_filename)
from .. import ExporterRegistry
from annotation_model import AnnotationData
import file_storage

@ExporterRegistry.register
class COCODetectionExporter(BaseExporter):
    key = "coco_detection"
    display_name = "COCO JSON (Object Detection)"
    annotation_types = ["detection"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        save_media = validate_save_media_options(options, "COCO detection")
        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        images_dir = os.path.join(export_dir, "images")
        if save_media:
            os.makedirs(images_dir, exist_ok=True)
        else:
            os.makedirs(export_dir, exist_ok=True)

        categories = [{"id": i + 1, "name": name, "supercategory": "object"} for i, name in enumerate(class_list)]
        class_map = {name: i + 1 for i, name in enumerate(class_list)}

        coco_data = {
            "info": {"description": "Exported from Zero2YoloYard"},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": categories
        }

        ann_id = 1
        for img_id, frame_info in enumerate(frames_data, start=1):
            src_img_path = resolve_frame_image_path(frame_info, save_media)
            file_name = reference_image_filename(
                frame_info, src_img_path, save_media, options)
            dst_img_path = os.path.join(images_dir, file_name)

            if save_media and src_img_path and os.path.exists(src_img_path):
                copy_export_image(src_img_path, dst_img_path)
            elif save_media:
                note_missing_source_image(self, frame_info, file_name)

            width, height = exported_frame_size(
                frame_info,
                src_img_path if src_img_path
                and os.path.exists(src_img_path) else None)

            coco_data["images"].append({
                "id": img_id,
                "file_name": file_name,
                "width": width,
                "height": height
            })

            annotations: AnnotationData = frame_info["annotations"]
            dropped = annotations.sanitize_non_finite()
            if dropped:
                note_export_loss(
                    self, "COCO detection",
                    "dropped object with empty or invalid geometry "
                    "(non-finite numeric values)",
                    count=dropped,
                    example=export_loss_example(
                        None, frame_info.get("frame_number")))
            note_task_frame_degradation(
                self, "COCO detection", annotations,
                frame_info.get("frame_number"))
            for obj in annotations.objects:
                if obj.label not in class_map:
                    note_export_loss(
                        self, "COCO detection",
                        "dropped object whose label is not in "
                        "the class list", obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                elif obj.type in ("mask", "tag"):
                    note_export_loss(
                        self, "COCO detection",
                        "dropped unsupported object type",
                        obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                else:
                    bbox = obj.get_bbox()
                    if not bbox or len(bbox) != 4:
                        note_export_loss(
                            self, "COCO detection",
                            "dropped object with empty or invalid "
                            "geometry", obj_type=obj.type,
                            example=export_loss_example(
                                obj, frame_info.get("frame_number")))
                        continue
                    x1, y1, x2, y2 = bbox
                    x_min, x_max = min(float(x1), float(x2)), max(float(x1), float(x2))
                    y_min, y_max = min(float(y1), float(y2)), max(float(y1), float(y2))
                    w = x_max - x_min
                    h = y_max - y_min
                    if w <= 0 or h <= 0:
                        note_export_loss(
                            self, "COCO detection",
                            "dropped object with empty or invalid "
                            "geometry (degenerate bbox)",
                            obj_type=obj.type,
                            example=export_loss_example(
                                obj, frame_info.get("frame_number")))
                        continue
                    note_task_object_degradation(
                        self, "COCO detection", obj,
                        frame_info.get("frame_number"),
                        geometry_reason=(
                            "reduced object geometry to its "
                            "bounding box (empty segmentation)"
                            if obj.type != "bbox" else None))
                    area = w * h
                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": class_map[obj.label],
                        "bbox": [round(x_min, 2), round(y_min, 2), round(w, 2), round(h, 2)],
                        "area": round(area, 2),
                        "iscrowd": 0,
                        "segmentation": []
                    })
                    ann_id += 1

        flush_export_loss_warnings(self, "COCO detection")
        flush_missing_source_image_warnings(self, "COCO detection")
        annotations_json_path = os.path.join(export_dir, "annotations.json")
        with open(annotations_json_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False, allow_nan=False)
