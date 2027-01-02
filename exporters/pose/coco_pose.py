import os
import json
import shutil
from ..base import (BaseExporter, export_image_extension, copy_export_image,
                    write_export_image, note_missing_source_image,
                    flush_missing_source_image_warnings, exported_frame_size,
                    resolve_frame_image_path, validate_save_media_options,
                    note_export_loss, flush_export_loss_warnings,
                    export_loss_example, note_task_object_degradation,
                    note_task_frame_degradation,
                    reference_image_filename)
from .. import ExporterRegistry
from annotation_model import AnnotationData, COCO_POSE_17_SCHEMA
import file_storage

@ExporterRegistry.register
class COCOPoseExporter(BaseExporter):
    key = "coco_pose"
    display_name = "COCO Keypoints / Pose (17 Skeleton Joints JSON)"
    annotation_types = ["pose"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        save_media = validate_save_media_options(options, "COCO pose")
        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        images_dir = os.path.join(export_dir, "images")
        if save_media:
            os.makedirs(images_dir, exist_ok=True)
        else:
            os.makedirs(export_dir, exist_ok=True)

        effective_classes = class_list if class_list else ["person"]
        category_map = {name: idx + 1 for idx, name in enumerate(effective_classes)}
        # Collect keypoint names per class from annotations
        class_kpt_names = {}
        for frame_info in frames_data:
            ann: AnnotationData = frame_info.get("annotations")
            if ann:
                for obj in ann.get_keypoints():
                    if obj.label not in class_kpt_names and obj.keypoints:
                        class_kpt_names[obj.label] = [kp.get("name", f"pt_{i}") for i, kp in enumerate(obj.keypoints)]

        categories = []
        for idx, name in enumerate(effective_classes):
            if name in class_kpt_names and class_kpt_names[name]:
                kpts = class_kpt_names[name]
                skel = COCO_POSE_17_SCHEMA["skeleton"] if len(kpts) == 17 else []
            else:
                kpts = COCO_POSE_17_SCHEMA["keypoints"]
                skel = COCO_POSE_17_SCHEMA["skeleton"]
            categories.append({
                "id": idx + 1,
                "name": name,
                "supercategory": name,
                "keypoints": kpts,
                "skeleton": skel
            })

        coco_pose_data = {
            "info": {"description": "COCO Keypoints Export from Zero2YoloYard"},
            "categories": categories,
            "images": [],
            "annotations": []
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

            coco_pose_data["images"].append({
                "id": img_id,
                "file_name": file_name,
                "width": width,
                "height": height
            })

            annotations: AnnotationData = frame_info["annotations"]
            dropped = annotations.sanitize_non_finite()
            if dropped:
                note_export_loss(
                    self, "COCO pose",
                    "dropped object with empty or invalid geometry "
                    "(non-finite numeric values)",
                    count=dropped,
                    example=export_loss_example(
                        None, frame_info.get("frame_number")))
            note_task_frame_degradation(
                self, "COCO pose", annotations,
                frame_info.get("frame_number"))
            for obj in annotations.objects:
                if obj.type != "keypoint":
                    note_export_loss(
                        self, "COCO pose",
                        "dropped unsupported object type",
                        obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
            for obj in annotations.get_keypoints():
                if obj.label not in category_map:
                    note_export_loss(
                        self, "COCO pose",
                        "dropped object whose label is not in "
                        "the class list", obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                    continue
                if not obj.keypoints:
                    note_export_loss(
                        self, "COCO pose",
                        "dropped object with empty or invalid geometry",
                        obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                    continue
                note_task_object_degradation(
                    self, "COCO pose", obj,
                    frame_info.get("frame_number"),
                    preserved=("keypoint_names", "keypoint_visibility"))
                declared = class_kpt_names.get(obj.label)
                names = [kp.get("name", f"pt_{i}")
                         for i, kp in enumerate(obj.keypoints)]
                if declared and names != declared:
                    note_export_loss(
                        self, "COCO pose",
                        "keypoint names/count differ from the "
                        "category declaration (taken from the "
                        "first object of the class)",
                        obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                if not obj.bbox:
                    note_export_loss(
                        self, "COCO pose",
                        "exported a full-image bbox for a keypoint "
                        "object without a bbox",
                        obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                cls_id = category_map[obj.label]
                x1, y1, x2, y2 = obj.bbox if obj.bbox else (0, 0, width, height)
                w, h = max(0, x2 - x1), max(0, y2 - y1)

                keypoints_flat = []
                num_keypoints = 0
                for kp in obj.keypoints:
                    px, py, v = kp.get("x", 0), kp.get("y", 0), kp.get("v", 0)
                    if v > 0:
                        num_keypoints += 1
                    keypoints_flat.extend([round(px, 2), round(py, 2), v])

                coco_pose_data["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "keypoints": keypoints_flat,
                    "num_keypoints": num_keypoints,
                    "iscrowd": 0
                })
                ann_id += 1

        flush_export_loss_warnings(self, "COCO pose")
        flush_missing_source_image_warnings(self, "COCO pose")
        with open(os.path.join(export_dir, "person_keypoints.json"), 'w', encoding='utf-8') as f:
            json.dump(coco_pose_data, f, indent=2, ensure_ascii=False)
