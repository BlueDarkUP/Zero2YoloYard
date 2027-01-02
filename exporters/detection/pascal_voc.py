import os
import shutil
import xml.etree.ElementTree as ET
from xml.dom import minidom
from ..base import (BaseExporter, export_image_extension, copy_export_image,
                    write_export_image, note_missing_source_image,
                    flush_missing_source_image_warnings, exported_frame_size,
                    resolve_frame_image_path, validate_save_media_options,
                    note_export_loss, flush_export_loss_warnings,
                    export_loss_example, note_task_object_degradation,
                    note_task_frame_degradation, native_frame_stem,
                    reference_image_filename)
from .. import ExporterRegistry
from annotation_model import AnnotationData
import file_storage

@ExporterRegistry.register
class PascalVOCExporter(BaseExporter):
    key = "pascal_voc_detection"
    display_name = "Pascal VOC XML (Object Detection)"
    annotation_types = ["detection"]

    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        self.last_warnings = []
        save_media = validate_save_media_options(options, "Pascal VOC")
        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        images_dir = os.path.join(export_dir, "JPEGImages")
        annotations_dir = os.path.join(export_dir, "Annotations")
        if save_media:
            os.makedirs(images_dir, exist_ok=True)
        os.makedirs(annotations_dir, exist_ok=True)

        for frame_info in frames_data:
            base_name = native_frame_stem(frame_info)
            xml_filename = f"{base_name}.xml"

            src_img_path = resolve_frame_image_path(frame_info, save_media)
            img_filename = reference_image_filename(
                frame_info, src_img_path, save_media, options)
            dst_img_path = os.path.join(images_dir, img_filename)
            if save_media and src_img_path and os.path.exists(src_img_path):
                copy_export_image(src_img_path, dst_img_path)
            elif save_media:
                note_missing_source_image(self, frame_info, img_filename)

            annotation_elem = ET.Element("annotation")
            ET.SubElement(annotation_elem, "filename").text = img_filename

            img_width, img_height = exported_frame_size(
                frame_info,
                src_img_path if src_img_path
                and os.path.exists(src_img_path) else None)
            size_elem = ET.SubElement(annotation_elem, "size")
            ET.SubElement(size_elem, "width").text = str(img_width)
            ET.SubElement(size_elem, "height").text = str(img_height)
            ET.SubElement(size_elem, "depth").text = "3"

            annotations: AnnotationData = frame_info["annotations"]
            dropped = annotations.sanitize_non_finite()
            if dropped:
                note_export_loss(
                    self, "Pascal VOC",
                    "dropped object with empty or invalid geometry "
                    "(non-finite numeric values)",
                    count=dropped,
                    example=export_loss_example(
                        None, frame_info.get("frame_number")))
            note_task_frame_degradation(
                self, "Pascal VOC", annotations,
                frame_info.get("frame_number"))
            for obj in annotations.objects:
                if class_list and obj.label not in class_list:
                    note_export_loss(
                        self, "Pascal VOC",
                        "dropped object whose label is not in "
                        "the class list", obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                    continue
                if obj.type in ("mask", "tag"):
                    note_export_loss(
                        self, "Pascal VOC",
                        "dropped unsupported object type",
                        obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                    continue
                bbox = obj.get_bbox()
                if not bbox or len(bbox) != 4:
                    note_export_loss(
                        self, "Pascal VOC",
                        "dropped object with empty or invalid geometry",
                        obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))
                    continue
                note_task_object_degradation(
                    self, "Pascal VOC", obj,
                    frame_info.get("frame_number"),
                    geometry_reason=(
                        "reduced object geometry to its bounding box"
                        if obj.type != "bbox" else None))
                if (min(float(bbox[0]), float(bbox[2])) < 0
                        or min(float(bbox[1]), float(bbox[3])) < 0
                        or max(float(bbox[0]), float(bbox[2])) > img_width
                        or max(float(bbox[1]), float(bbox[3])) > img_height):
                    note_export_loss(
                        self, "Pascal VOC",
                        "clamped coordinates outside the image "
                        "to the image bounds", obj_type=obj.type,
                        example=export_loss_example(
                            obj, frame_info.get("frame_number")))

                object_elem = ET.SubElement(annotation_elem, "object")
                ET.SubElement(object_elem, "name").text = obj.label
                ET.SubElement(object_elem, "pose").text = "Unspecified"
                ET.SubElement(object_elem, "truncated").text = "0"
                ET.SubElement(object_elem, "difficult").text = "0"

                bndbox = ET.SubElement(object_elem, "bndbox")
                x1, y1, x2, y2 = bbox
                x_min, x_max = min(float(x1), float(x2)), max(float(x1), float(x2))
                y_min, y_max = min(float(y1), float(y2)), max(float(y1), float(y2))
                x1_c = max(0, min(img_width, int(x_min)))
                y1_c = max(0, min(img_height, int(y_min)))
                x2_c = max(0, min(img_width, int(x_max)))
                y2_c = max(0, min(img_height, int(y_max)))

                ET.SubElement(bndbox, "xmin").text = str(x1_c)
                ET.SubElement(bndbox, "ymin").text = str(y1_c)
                ET.SubElement(bndbox, "xmax").text = str(x2_c)
                ET.SubElement(bndbox, "ymax").text = str(y2_c)

            xml_str = minidom.parseString(ET.tostring(annotation_elem)).toprettyxml(indent="  ")
            with open(os.path.join(annotations_dir, xml_filename), "w", encoding="utf-8") as f:
                f.write(xml_str)
        flush_export_loss_warnings(self, "Pascal VOC")
        flush_missing_source_image_warnings(self, "Pascal VOC")
