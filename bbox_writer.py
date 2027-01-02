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
    if not np.all(np.isfinite([p0[0], p0[1], p1[0], p1[1]])):
        return None
    # Round (not truncate) after clamping, then apply the unified
    # degenerate rule: a tracked box squeezed to zero width/height at
    # the frame edge or by scaling is dropped, never written.
    x1 = int(round(max(p0[0], 0)))
    y1 = int(round(max(p0[1], 0)))
    x2 = int(round(min(p1[0], x_max)))
    y2 = int(round(min(p1[1], y_max)))
    if (x2 - x1) < 1 or (y2 - y1) < 1:
        return None
    return "%d,%d,%d,%d" % (x1, y1, x2, y2)


def __convert_bboxes_and_labels_to_text(bboxes, scale, max_x, max_y, labels, object_ids=None, report=None):
    assert (len(bboxes) == len(labels))
    lines = []
    for i in range(len(bboxes)):
        bbox = bboxes[i]
        label = labels[i]
        if bbox is None or label is None:
            continue
        text = __convert_bbox_to_text(bbox, scale, max_x, max_y)
        if text is None:
            logging.warning(f"Skipping degenerate tracked bbox for label '{label}'.")
            if report is not None:
                report['skipped_degenerate'] = report.get('skipped_degenerate', 0) + 1
            continue
        line = "%s,%s" % (text, label)
        oid = object_ids[i] if object_ids and i < len(object_ids) else None
        if oid is not None and str(oid).strip():
            line = "%s,%s" % (line, str(oid).strip())
        lines.append(line)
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


def parse_bbox_line(line):
    """Parse one bboxes_text line.

    Canonical grammar: ``x1,y1,x2,y2,label[,object_id[,extra]]`` where
    ``extra`` is an opaque suffix (SAM tracking appends OBB corners as
    ``x;y|x;y|x;y|x;y|angle``; suggestion rows append polygon/holes).
    Splitting with maxsplit=6 keeps the object id in field 6 and the
    suffix separate: a plain split (or maxsplit=5) folds the suffix into
    the id, so the id never matches the stored object again.

    Returns a dict {rect, label, object_id, extra} or None if malformed.
    ``rect`` is [x1, y1, x2, y2] floats in file order (not normalized);
    callers that need a normalized rect do it themselves so validators
    can still reject reversed coordinates.
    """
    if line is None:
        return None
    text = str(line).strip()
    if not text:
        return None
    parts = text.split(',', 6)
    if len(parts) < 5:
        sp = text.split()
        if len(sp) >= 5:
            try:
                float(sp[0])
                parts = [sp[0], sp[1], sp[2], sp[3], sp[4]]
                if len(sp) > 5:
                    parts.append(sp[5])
                if len(sp) > 6:
                    parts.append(' '.join(sp[6:]))
            except ValueError:
                parts = [sp[1], sp[2], sp[3], sp[4], sp[0]]
                if len(sp) > 5:
                    parts.append(sp[5])
                if len(sp) > 6:
                    parts.append(' '.join(sp[6:]))
    if len(parts) < 5:
        return None
    try:
        coords = [float(parts[i]) for i in range(4)]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(coords)):
        return None
    label = str(parts[4] or '').strip()
    object_id = str(parts[5]).strip() if len(parts) > 5 else ''
    extra = str(parts[6]).strip() if len(parts) > 6 else ''
    return {
        'rect': coords,
        'label': label,
        'object_id': object_id or None,
        'extra': extra or None,
    }


def validate_bboxes_text(s):
    if s is None:
        return ""
    seen_ids = {}
    for line in str(s).split("\n"):
        line_s = line.strip()
        if not line_s:
            continue
        try:
            parsed = parse_bbox_line(line_s)
            if parsed is None:
                raise ValueError("Line does not have valid rect coordinates and label.")
            rx1, ry1, rx2, ry2 = parsed['rect']
            if not all(np.isfinite([rx1, ry1, rx2, ry2])):
                raise ValueError("BBox coordinates must be finite (no nan/inf).")
            if rx1 < 0 or ry1 < 0 or rx2 - rx1 < 1 or ry2 - ry1 < 1:
                raise ValueError("BBox must have non-negative coordinates and width/height of at least 1 pixel.")
            if not parsed['label']:
                raise ValueError("BBox label cannot be empty.")
            try:
                _label_num = float(parsed['label'])
            except ValueError:
                _label_num = None
            if _label_num is not None and not np.isfinite(_label_num):
                raise ValueError("BBox label must not be a non-finite numeric literal.")
            oid = parsed['object_id']
            if oid:
                if oid in seen_ids:
                    raise ValueError(f"Duplicate object id '{oid}'.")
                seen_ids[oid] = True
        except Exception as e:
            message = f"Error: Line '{line}' is not a valid bbox format. Details: {e}"
            logging.critical(message)
            raise ValueError(message)
    return s


def convert_text_to_rects_labels_ids_extras(bboxes_text):
    """Like convert_text_to_rects_and_labels, plus the per-line extra suffix."""
    rects = []
    labels = []
    object_ids = []
    extras = []
    if not bboxes_text:
        return rects, labels, object_ids, extras
    for line in str(bboxes_text).split('\n'):
        if not line.strip():
            continue
        parsed = parse_bbox_line(line)
        if parsed is None:
            logging.warning(f"Skipping malformed bbox line: '{line}'")
            continue
        # Round instead of truncating: truncation manufactured
        # zero-width rects out of sub-pixel float boxes, which then
        # seeded trackers / synced annotations as degenerate boxes.
        # parse_bbox_line already rejected non-finite coordinates.
        coords = np.rint(np.array(parsed['rect'], dtype=float)).astype(int)
        x1, y1, x2, y2 = coords
        rect = np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
        if (rect[2] - rect[0]) < 1 or (rect[3] - rect[1]) < 1:
            logging.warning(f"Skipping degenerate bbox line: '{line}'")
            continue
        rects.append(rect)
        labels.append(parsed['label'])
        object_ids.append(parsed['object_id'])
        extras.append(parsed['extra'])
    return rects, labels, object_ids, extras


def convert_text_to_rects_and_labels(bboxes_text):
    rects, labels, object_ids, _extras = convert_text_to_rects_labels_ids_extras(bboxes_text)
    return rects, labels, object_ids


def count_boxes(bboxes_text):
    if not bboxes_text:
        return 0
    rects, _labels, _ids = convert_text_to_rects_and_labels(bboxes_text)
    return len(rects)


def __convert_text_to_bboxes_and_labels(bboxes_text):
    rects, labels, object_ids = convert_text_to_rects_and_labels(bboxes_text)
    bboxes = __convert_rects_to_bboxes(rects)
    return bboxes, labels, object_ids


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


def parse_bboxes_text(bboxes_text, scale=1, return_ids=False):
    """Classic tracking parse: rects -> (x, y, w, h) bboxes + labels.

    With return_ids=True the object ids ride along so format_bboxes_text
    can write them back; dropping them churned object identity on every
    classic-tracking frame.
    """
    bboxes_, labels, object_ids = __convert_text_to_bboxes_and_labels(bboxes_text)
    bboxes = __scale_bboxes(bboxes_, scale)
    if return_ids:
        return bboxes, labels, object_ids
    return bboxes, labels


def extract_labels(bboxes_text):
    _, labels, _ = convert_text_to_rects_and_labels(bboxes_text)
    return labels


def format_bboxes_text(bboxes, labels, scale, max_x, max_y, object_ids=None, report=None):
    scale_inv = 1.0 / max(1e-6, float(scale))
    return __convert_bboxes_and_labels_to_text(bboxes, scale_inv, max_x, max_y, labels, object_ids, report=report)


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
