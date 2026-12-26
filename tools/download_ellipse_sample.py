"""Download 15 ellipse sample images with precise ground-truth ellipse annotations.

Dataset: HC18 Fetal Head Circumference Grand Challenge (Ultrasound)
Format:
  - images/*.png
  - annotations.xml (CVAT XML 1.1 native ellipse format)
  - annotations.json (CVAT JSON native ellipse format)
  - annotations_z2yy.json (Zero2YoloYard lossless JSON format)
"""

import os
import io
import json
import xml.etree.ElementTree as ET
from xml.dom import minidom
import cv2
import numpy as np
import pandas as pd
from PIL import Image

def download_ellipse_dataset(num_samples: int = 15, output_dir: str = "sample_datasets/hc18_ellipse_sample"):
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "masks"), exist_ok=True)

    print(f"Downloading HC18 dataset metadata and first {num_samples} samples...")
    url = "https://huggingface.co/datasets/MedOtter/HC18/resolve/main/data/train-00000-of-00001.parquet"
    df = pd.read_parquet(url)

    items = []
    print(f"Loaded parquet table with {len(df)} total rows. Extracting {num_samples} samples...")

    for i in range(min(num_samples, len(df))):
        row = df.iloc[i]
        filename = row["filename"]
        raw_img_bytes = row["image"]["bytes"]
        outline_bytes = row["outline"]["bytes"]
        mask_bytes = row["mask"]["bytes"]
        circ_mm = float(row.get("head_circumference_mm", 0.0) or 0.0)
        pixel_size = float(row.get("pixel_size_mm", 0.0) or 0.0)

        # Save image
        img_path = os.path.join(output_dir, "images", filename)
        with open(img_path, "wb") as f:
            f.write(raw_img_bytes)

        # Save outline/mask
        mask_path = os.path.join(output_dir, "masks", filename)
        with open(mask_path, "wb") as f:
            f.write(mask_bytes)

        # Compute ground truth ellipse parameters from 1-pixel outline
        outline_img = np.array(Image.open(io.BytesIO(outline_bytes)))
        h, w = outline_img.shape[:2]

        pts = np.column_stack(np.where(outline_img > 0))
        if len(pts) >= 5:
            # OpenCV fitEllipse expects (x, y) coordinates
            pts_xy = pts[:, [1, 0]].astype(np.float32)
            (cx, cy), (d1, d2), angle_deg = cv2.fitEllipse(pts_xy)
            rx = round(float(d1) / 2.0, 2)
            ry = round(float(d2) / 2.0, 2)
            cx = round(float(cx), 2)
            cy = round(float(cy), 2)
            angle_deg = round(float(angle_deg), 2)
        else:
            cx, cy, rx, ry, angle_deg = w / 2.0, h / 2.0, 50.0, 50.0, 0.0

        items.append({
            "id": i,
            "filename": filename,
            "width": w,
            "height": h,
            "cx": cx,
            "cy": cy,
            "rx": rx,
            "ry": ry,
            "rotation": angle_deg,
            "head_circumference_mm": round(circ_mm, 2),
            "pixel_size_mm": round(pixel_size, 4)
        })

        print(f"[{i+1}/{num_samples}] {filename} -> cx={cx}, cy={cy}, rx={rx}, ry={ry}, rot={angle_deg}deg (circ={circ_mm:.1f}mm)")

    # 1. Generate CVAT XML 1.1 format
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "1"
    ET.SubElement(task, "name").text = "hc18_fetal_head_ellipse"
    ET.SubElement(task, "size").text = str(len(items))
    ET.SubElement(task, "mode").text = "annotation"
    labels = ET.SubElement(task, "labels")
    lbl = ET.SubElement(labels, "label")
    ET.SubElement(lbl, "name").text = "fetal_head"
    ET.SubElement(lbl, "color").text = "#38bdf8"
    attrs = ET.SubElement(lbl, "attributes")
    attr = ET.SubElement(attrs, "attribute")
    ET.SubElement(attr, "name").text = "circumference_mm"
    ET.SubElement(attr, "mutable").text = "False"
    ET.SubElement(attr, "input_type").text = "number"
    ET.SubElement(attr, "default_value").text = "0"
    ET.SubElement(attr, "values").text = "0"

    for it in items:
        img_el = ET.SubElement(root, "image", {
            "id": str(it["id"]),
            "name": it["filename"],
            "width": str(it["width"]),
            "height": str(it["height"])
        })
        ell_el = ET.SubElement(img_el, "ellipse", {
            "label": "fetal_head",
            "source": "manual",
            "occluded": "0",
            "cx": str(it["cx"]),
            "cy": str(it["cy"]),
            "rx": str(it["rx"]),
            "ry": str(it["ry"]),
            "rotation": str(it["rotation"]),
            "z_order": "0"
        })
        a_el = ET.SubElement(ell_el, "attribute", {"name": "circumference_mm"})
        a_el.text = str(it["head_circumference_mm"])

    xml_str = minidom.parseString(ET.tostring(root, encoding="utf-8")).toprettyxml(indent="  ")
    xml_path = os.path.join(output_dir, "annotations.xml")
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write(xml_str)

    # 2. Generate CVAT 1.1 JSON format
    cvat_json = {
        "version": "1.1",
        "name": "hc18_fetal_head_ellipse",
        "frame_count": len(items),
        "mode": "annotation",
        "labels": [
            {
                "name": "fetal_head",
                "attributes": [
                    {
                        "name": "circumference_mm",
                        "mutable": False,
                        "input_type": "number",
                        "default_value": "0",
                        "values": ["0"]
                    }
                ]
            }
        ],
        "tags": [],
        "tracks": [],
        "shapes": [],
        "images": []
    }
    for it in items:
        cvat_json["images"].append({
            "id": it["id"],
            "name": it["filename"],
            "width": it["width"],
            "height": it["height"]
        })
        cvat_json["shapes"].append({
            "type": "ellipse",
            "label": "fetal_head",
            "frame": it["id"],
            "occluded": False,
            "z_order": 0,
            "group": 0,
            "source": "manual",
            "cx": it["cx"],
            "cy": it["cy"],
            "rx": it["rx"],
            "ry": it["ry"],
            "rotation": it["rotation"],
            "ellipse": {
                "cx": it["cx"],
                "cy": it["cy"],
                "rx": it["rx"],
                "ry": it["ry"],
                "rotation": it["rotation"]
            },
            "points": [[it["cx"], it["cy"]]],
            "attributes": {"circumference_mm": it["head_circumference_mm"]}
        })
    json_path = os.path.join(output_dir, "annotations.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(cvat_json, f, indent=2)

    # 3. Generate Z2YY Lossless JSON format
    z2yy_json = {
        "format": "z2yy_json",
        "version": 1,
        "name": "hc18_fetal_head_ellipse",
        "classes": ["fetal_head"],
        "attribute_schemas": {
            "fetal_head": [
                {
                    "name": "circumference_mm",
                    "type": "number",
                    "default": 0,
                    "mutable": False
                }
            ]
        },
        "frames": []
    }
    for idx, it in enumerate(items):
        z2yy_json["frames"].append({
            "frame_number": idx,
            "image": it["filename"],
            "width": it["width"],
            "height": it["height"],
            "annotations": {
                "objects": [
                    {
                        "id": f"ellipse_{idx}_0",
                        "type": "ellipse",
                        "label": "fetal_head",
                        "points": [[it["cx"], it["cy"]]],
                        "ellipse": {
                            "cx": it["cx"],
                            "cy": it["cy"],
                            "rx": it["rx"],
                            "ry": it["ry"],
                            "rotation": it["rotation"]
                        },
                        "attributes": {"circumference_mm": it["head_circumference_mm"]},
                        "z_order": 0,
                        "occluded": False,
                        "outside": False,
                        "rotation": it["rotation"],
                        "source": "manual"
                    }
                ]
            }
        })
    z2yy_path = os.path.join(output_dir, "annotations_z2yy.json")
    with open(z2yy_path, "w", encoding="utf-8") as f:
        json.dump(z2yy_json, f, indent=2)

    print(f"\nSuccessfully downloaded and generated ellipse dataset at: {output_dir}")
    print(f"  - Images: {len(items)} files in {os.path.join(output_dir, 'images')}")
    print(f"  - CVAT XML: {xml_path}")
    print(f"  - CVAT JSON: {json_path}")
    print(f"  - Z2YY JSON: {z2yy_path}")
    return items

if __name__ == "__main__":
    download_ellipse_dataset(15)
