import os
import json
import shutil
from ..base import (BaseExporter, export_image_extension, copy_export_image,
                    write_export_image, note_missing_source_image,
                    flush_missing_source_image_warnings, exported_frame_size)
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
        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        images_dir = os.path.join(export_dir, "images")
        os.makedirs(images_dir, exist_ok=True)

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
            file_name = f"{frame_info['video_uuid']}_{frame_info['frame_number']:05d}" + export_image_extension(options)
            src_img_path = file_storage.ensure_frame_image(frame_info['video_uuid'], frame_info['frame_number'])
            dst_img_path = os.path.join(images_dir, file_name)

            if os.path.exists(src_img_path):
                copy_export_image(src_img_path, dst_img_path)
            else:
                note_missing_source_image(self, frame_info, file_name)

            width, height = exported_frame_size(frame_info, src_img_path)

            coco_pose_data["images"].append({
                "id": img_id,
                "file_name": file_name,
                "width": width,
                "height": height
            })

            annotations: AnnotationData = frame_info["annotations"]
            for obj in annotations.get_keypoints():
                if obj.label not in category_map:
                    continue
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

        flush_missing_source_image_warnings(self, "COCO pose")
        with open(os.path.join(export_dir, "person_keypoints.json"), 'w', encoding='utf-8') as f:
            json.dump(coco_pose_data, f, indent=2, ensure_ascii=False)
