import os
import shutil
import xml.etree.ElementTree as ET
from xml.dom import minidom
from ..base import (BaseExporter, export_image_extension, copy_export_image,
                    write_export_image, note_missing_source_image,
                    flush_missing_source_image_warnings, exported_frame_size)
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
        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)

        images_dir = os.path.join(export_dir, "JPEGImages")
        annotations_dir = os.path.join(export_dir, "Annotations")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(annotations_dir, exist_ok=True)

        for frame_info in frames_data:
            base_name = f"{frame_info['video_uuid']}_{frame_info['frame_number']:05d}"
            img_filename = f"{base_name}" + export_image_extension(options)
            xml_filename = f"{base_name}.xml"

            src_img_path = file_storage.ensure_frame_image(frame_info['video_uuid'], frame_info['frame_number'])
            dst_img_path = os.path.join(images_dir, img_filename)
            if os.path.exists(src_img_path):
                copy_export_image(src_img_path, dst_img_path)
            else:
                note_missing_source_image(self, frame_info, img_filename)

            annotation_elem = ET.Element("annotation")
            ET.SubElement(annotation_elem, "filename").text = img_filename

            img_width, img_height = exported_frame_size(
                frame_info, src_img_path)
            size_elem = ET.SubElement(annotation_elem, "size")
            ET.SubElement(size_elem, "width").text = str(img_width)
            ET.SubElement(size_elem, "height").text = str(img_height)
            ET.SubElement(size_elem, "depth").text = "3"

            annotations: AnnotationData = frame_info["annotations"]
            annotations.sanitize_non_finite()
            for obj in annotations.objects:
                if class_list and obj.label not in class_list:
                    continue
                bbox = obj.get_bbox()
                if not bbox or len(bbox) != 4:
                    continue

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
        flush_missing_source_image_warnings(self, "Pascal VOC")
