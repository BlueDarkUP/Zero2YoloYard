import logging
import numpy as np
import config


def __convert_bbox_to_text(bbox, scale, x_max, y_max):
    p0 = bbox[:2].astype(float)
    p1 = p0 + bbox[2:].astype(float)
    size = p1 - p0
    center = p0 + (size / 2)
    new_size = scale * size
    p0 = center - new_size / 2
    p1 = center + new_size / 2
    scaled_bbox = np.array([p0, p1 - p0]).reshape(-1)
    p0 = scaled_bbox[:2]
    size = scaled_bbox[2:]
    p1 = p0 + size
    return "%d,%d,%d,%d" % (
        int(max(p0[0], 0)),
        int(max(p0[1], 0)),
        int(min(p1[0], x_max)),
        int(min(p1[1], y_max)))


def __convert_bboxes_and_labels_to_text(bboxes, scale, max_x, max_y, labels):
    assert (len(bboxes) == len(labels))
    lines = []
    for i in range(len(bboxes)):
        bbox = bboxes[i]
        label = labels[i]
        if bbox is None or label is None:
            continue
        lines.append("%s,%s" % (__convert_bbox_to_text(bbox, scale, max_x, max_y), label))
    return "\n".join(lines) + ("\n" if lines else "")



def __convert_rects_to_bboxes(rects):
    bboxes = []
    for rect in rects:
        p0 = rect[:2]
        p1 = rect[2:]
        size = p1 - p0
        bbox = np.array([p0, size]).reshape(-1)
        bboxes.append(bbox)
    return bboxes


def validate_bboxes_text(s):
    if s is None:
        return ""
    lines = s.split("\n")
    for line in lines:
        line_s = line.strip()
        if len(line_s) > 0:
            try:
                raw_parts = line_s.split(',', 5)
                if len(raw_parts) >= 5:
                    rx1, ry1, rx2, ry2 = (float(raw_parts[0]), float(raw_parts[1]), float(raw_parts[2]), float(raw_parts[3]))
                    if not all(np.isfinite([rx1, ry1, rx2, ry2])):
                        raise ValueError("Non-finite coordinates are not allowed.")
                    if rx1 < 0 or ry1 < 0 or rx2 <= rx1 or ry2 <= ry1:
                        raise ValueError("BBox must have non-negative coordinates and positive area (x2 > x1, y2 > y1).")
                    if not str(raw_parts[4] or "").strip():
                        raise ValueError("BBox label cannot be empty.")
                rects, labels, _ = convert_text_to_rects_and_labels(line_s)
                if not rects or not labels:
                    raise ValueError("Line does not have valid rect coordinates and label.")
                x1, y1, x2, y2 = rects[0]
                if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                    raise ValueError("BBox must have non-negative coordinates and positive area (x2 > x1, y2 > y1).")
                if not str(labels[0] or "").strip():
                    raise ValueError("BBox label cannot be empty.")
            except Exception as e:
                message = f"Error: Line '{line}' is not a valid bbox format. Details: {e}"
                logging.critical(message)
                raise ValueError(message)
    return s


def convert_text_to_rects_and_labels(bboxes_text):
    rects = []
    labels = []
    object_ids = []
    if not bboxes_text:
        return rects, labels, object_ids

    lines = [line for line in bboxes_text.split('\n') if line.strip()]
    for line in lines:
        try:
            parts = line.strip().split(',', 5)
            if len(parts) < 5:
                sp = line.strip().split()
                if len(sp) >= 5:
                    try:
                        float(sp[0])
                        parts = [sp[0], sp[1], sp[2], sp[3], sp[4]]
                        if len(sp) > 5:
                            parts.append(sp[5])
                    except ValueError:
                        parts = [sp[1], sp[2], sp[3], sp[4], sp[0]]
                        if len(sp) > 5:
                            parts.append(sp[5])
            if len(parts) < 5:
                logging.warning(f"Skipping malformed bbox line (not enough parts): '{line}'")
                continue

            rect_str = parts[:4]
            label = parts[4].strip() if isinstance(parts[4], str) else parts[4]
            object_id = parts[5] if len(parts) > 5 else None

            coords_float = np.array(rect_str, dtype=float)
            if not np.all(np.isfinite(coords_float)):
                logging.warning(f"Skipping non-finite bbox line: '{line}'")
                continue
            coords = coords_float.astype(int)
            x1, y1, x2, y2 = coords
            rect = np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])

            rects.append(rect)
            labels.append(label)
            object_ids.append(object_id)
        except (ValueError, IndexError) as e:
            logging.warning(f"Skipping malformed bbox line (parsing error): '{line}'. Error: {e}")
            continue
    return rects, labels, object_ids


def count_boxes(bboxes_text):
    if not bboxes_text:
        return 0
    return len([line for line in bboxes_text.split('\n') if line.strip()])


def __convert_text_to_bboxes_and_labels(bboxes_text):
    rects, labels, _ = convert_text_to_rects_and_labels(bboxes_text)
    bboxes = __convert_rects_to_bboxes(rects)
    return bboxes, labels


def __scale_bboxes(bboxes, scale):
    scaled_bboxes = []
    for bbox in bboxes:
        if bbox is None:
            scaled_bboxes.append(None)
        else:
            p0 = bbox[:2].astype(float)
            p1 = p0 + bbox[2:].astype(float)
            size = p1 - p0
            center = p0 + (size / 2)
            new_size = scale * size
            p0 = center - new_size / 2
            p1 = center + new_size / 2
            scaled_bboxes.append(np.array([p0, p1 - p0]).reshape(-1))
    return scaled_bboxes


def parse_bboxes_text(bboxes_text, scale=1):
    bboxes_, labels = __convert_text_to_bboxes_and_labels(bboxes_text)
    bboxes = __scale_bboxes(bboxes_, scale)
    return bboxes, labels


def extract_labels(bboxes_text):
    _, labels, _ = convert_text_to_rects_and_labels(bboxes_text)
    return labels


def format_bboxes_text(bboxes, labels, scale, max_x, max_y):
    scale_inv = 1.0 / max(1e-6, float(scale))
    return __convert_bboxes_and_labels_to_text(bboxes, scale_inv, max_x, max_y, labels)


def convert_to_yolo_format(bboxes_text, class_map, image_width, image_height):
    if not image_width or not image_height:
        return ""
    rects, labels, _ = convert_text_to_rects_and_labels(bboxes_text)
    yolo_lines = []
    for i, rect in enumerate(rects):
        label = labels[i]
        if label not in class_map: continue
        class_id = class_map[label]
        x1, y1, x2, y2 = rect
        box_width = float(x2 - x1)
        box_height = float(y2 - y1)
        x_center = float(x1) + (box_width / 2)
        y_center = float(y1) + (box_height / 2)
        x_center_norm = max(0.0, min(1.0, x_center / float(image_width)))
        y_center_norm = max(0.0, min(1.0, y_center / float(image_height)))
        width_norm = max(0.0, min(1.0, box_width / float(image_width)))
        height_norm = max(0.0, min(1.0, box_height / float(image_height)))
        yolo_lines.append(f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}")
    return "\n".join(yolo_lines)