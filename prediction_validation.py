"""Unified degenerate-geometry rules for AI predictions.

Every AI source (SAM3 query, SAM2 point click, GKDT pose, YOLO/TFLite
pre-annotation, tracking, suggestion conversion) and every consumer
(frontend pools, background direct writes) must agree on what counts as a
usable prediction, otherwise a zero-width box / collinear polygon /
all-absent pose slips through one layer and materializes as a ghost
object at the origin in another.

Rules (mirrored in templates/labelVideo.html):
- coordinates must be finite numbers (no bool / None / NaN / Inf);
- box: width >= 1 and height >= 1 (signed, so x2 > x1 and y2 > y1);
- polygon: >= 3 points, >= 3 distinct points, |area| > 0.01;
- obb: convex-hull area > 0.01 and w >= 1 and h >= 1;
- points centroid: only from a valid polygon or a valid box;
- pose: at least one keypoint with v > 0 at finite coordinates.

This module is pure stdlib so it can be imported from any layer
(including database.py) without dragging in torch/cv2.
"""

import math

MIN_BOX_SIDE = 1.0
MIN_POLYGON_AREA = 0.01
MIN_OBB_AREA = 0.01


class PredictionList(list):
    """A list of predictions carrying how many degenerate ones were dropped.

    Behaves exactly like a list (JSON-serializes as an array); callers that
    surface counts read ``getattr(results, 'skipped_degenerate', 0)``.
    """

    def __init__(self, items=(), skipped_degenerate=0, skipped_errors=0):
        super().__init__(items)
        self.skipped_degenerate = int(skipped_degenerate or 0)
        # Non-degenerate failures (model exceptions etc.) are counted
        # separately: an exception is not a degenerate prediction.
        self.skipped_errors = int(skipped_errors or 0)

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if isinstance(index, slice):
            return PredictionList(
                result, skipped_degenerate=self.skipped_degenerate,
                skipped_errors=self.skipped_errors)
        return result


def errors_of(results):
    try:
        return int(getattr(results, 'skipped_errors', 0) or 0)
    except (TypeError, ValueError):
        return 0


def skipped_of(results):
    try:
        return int(getattr(results, 'skipped_degenerate', 0) or 0)
    except (TypeError, ValueError):
        return 0


def finite_number(value):
    """Return float(value) for a real finite number, else None.

    Bools, None, empty strings and non-numeric values are rejected;
    numeric strings are accepted (suggestion text round-trips).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _point(value):
    if isinstance(value, dict):
        x = finite_number(value.get('x'))
        y = finite_number(value.get('y'))
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x = finite_number(value[0])
        y = finite_number(value[1])
    else:
        return None
    if x is None or y is None:
        return None
    return (x, y)


def parse_points(points):
    """Return [(x, y), ...] if every entry is a finite point, else None."""
    if not isinstance(points, (list, tuple)):
        return None
    parsed = []
    for entry in points:
        pt = _point(entry)
        if pt is None:
            return None
        parsed.append(pt)
    return parsed


def box_coords(box):
    """Normalize [x1,y1,x2,y2] / {x1,y1,x2,y2} to floats, else None."""
    if isinstance(box, dict):
        values = [box.get('x1'), box.get('y1'), box.get('x2'), box.get('y2')]
    elif isinstance(box, (list, tuple)) and len(box) >= 4:
        values = list(box[:4])
    else:
        return None
    coords = [finite_number(v) for v in values]
    if any(c is None for c in coords):
        return None
    return coords


def is_valid_box(box):
    coords = box_coords(box)
    if coords is None:
        return False
    x1, y1, x2, y2 = coords
    return (x2 - x1) >= MIN_BOX_SIDE and (y2 - y1) >= MIN_BOX_SIDE


def polygon_area(points):
    """Absolute shoelace area; None when points are not finite pairs."""
    parsed = parse_points(points)
    if parsed is None or len(parsed) < 3:
        return None
    total = 0.0
    for i in range(len(parsed)):
        x1, y1 = parsed[i]
        x2, y2 = parsed[(i + 1) % len(parsed)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _segments_cross(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    return ((o1 > 0) != (o2 > 0)) and ((o3 > 0) != (o4 > 0)) \
        and o1 != 0 and o2 != 0 and o3 != 0 and o4 != 0


def ring_self_intersects(parsed):
    ring = list(parsed)
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    n = len(ring)
    if n < 4:
        return False
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            c, d = ring[j], ring[(j + 1) % n]
            if _segments_cross(a, b, c, d):
                return True
    return False


def is_valid_label(label):
    """Mirror annotation_model.is_valid_class_label without importing it."""
    if not isinstance(label, str) or not label.strip():
        return False
    if any(ch in label for ch in (',', '\n', '\r')):
        return False
    try:
        return math.isfinite(float(label.strip()))
    except ValueError:
        return True


def is_valid_polygon(points):
    parsed = parse_points(points)
    if parsed is None or len(parsed) < 3:
        return False
    if len(set(parsed)) < 3:
        return False
    # Align with AnnotationObject.validate: a bowtie ring is invalid
    # even when its shoelace area happens to be non-trivial.
    if ring_self_intersects(parsed):
        return False
    area = polygon_area(parsed)
    return area is not None and area > MIN_POLYGON_AREA


def valid_holes(holes):
    """Keep only non-degenerate hole rings."""
    if not isinstance(holes, (list, tuple)):
        return []
    return [h for h in holes if is_valid_polygon(h)]


def _convex_hull(points):
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def is_valid_obb(corners, w=None, h=None):
    parsed = parse_points(corners)
    if parsed is None or len(parsed) < 4 or len(set(parsed)) < 3:
        return False
    hull = _convex_hull(parsed)
    if len(hull) < 3:
        return False
    area = polygon_area(hull)
    if area is None or area <= MIN_OBB_AREA:
        return False
    width = finite_number(w)
    height = finite_number(h)
    if width is None or height is None:
        if len(parsed) == 4:
            # Corners arrive in ring order: adjacent sides are w and h.
            width = math.hypot(parsed[1][0] - parsed[0][0],
                               parsed[1][1] - parsed[0][1])
            height = math.hypot(parsed[2][0] - parsed[1][0],
                                parsed[2][1] - parsed[1][1])
        else:
            xs = [p[0] for p in hull]
            ys = [p[1] for p in hull]
            width = max(xs) - min(xs)
            height = max(ys) - min(ys)
    return width >= MIN_BOX_SIDE and height >= MIN_BOX_SIDE


def is_valid_obb_dict(obb):
    if not isinstance(obb, dict):
        return False
    return is_valid_obb(obb.get('corners'), obb.get('w'), obb.get('h'))


def prediction_box(pred):
    """Box of a prediction dict in any of the shapes producers emit."""
    if not isinstance(pred, dict):
        return None
    if pred.get('box') is not None:
        return pred.get('box')
    bbox = pred.get('bbox')
    if isinstance(bbox, dict) and bbox.get('x1') is not None:
        return [bbox.get('x1'), bbox.get('y1'), bbox.get('x2'), bbox.get('y2')]
    if isinstance(bbox, (list, tuple)):
        return bbox
    return None


def prediction_polygon(pred):
    if not isinstance(pred, dict):
        return None
    if pred.get('polygon') is not None:
        return pred.get('polygon')
    bbox = pred.get('bbox')
    if isinstance(bbox, dict):
        return bbox.get('polygon')
    return None


def prediction_centroid(pred):
    """Centroid from a *valid* source only; degenerate geometry gives None.

    A collinear/zero-area polygon must not be averaged into a plausible
    looking point, and a zero-size box must not become an origin point.
    """
    poly = prediction_polygon(pred)
    if is_valid_polygon(poly):
        parsed = parse_points(poly)
        area2 = 0.0
        ax = 0.0
        ay = 0.0
        for i in range(len(parsed)):
            x1, y1 = parsed[i]
            x2, y2 = parsed[(i + 1) % len(parsed)]
            cross = x1 * y2 - x2 * y1
            area2 += cross
            ax += (x1 + x2) * cross
            ay += (y1 + y2) * cross
        if abs(area2) > 2 * MIN_POLYGON_AREA:
            cx = ax / (3.0 * area2)
            cy = ay / (3.0 * area2)
            if math.isfinite(cx) and math.isfinite(cy):
                return [round(cx), round(cy)]
    box = prediction_box(pred)
    if is_valid_box(box):
        x1, y1, x2, y2 = box_coords(box)
        return [round((x1 + x2) / 2.0), round((y1 + y2) / 2.0)]
    return None


def is_valid_pose_object(obj):
    """At least one keypoint with v > 0 at finite coordinates."""
    if not isinstance(obj, dict):
        keypoints = getattr(obj, 'keypoints', None)
        if keypoints is None:
            return False
    else:
        keypoints = obj.get('keypoints')
    if not isinstance(keypoints, (list, tuple)) or not keypoints:
        return False
    for kp in keypoints:
        if isinstance(kp, dict):
            v = kp.get('v', 2)
            x = finite_number(kp.get('x'))
            y = finite_number(kp.get('y'))
        else:
            v = getattr(kp, 'v', 2)
            x = finite_number(getattr(kp, 'x', None))
            y = finite_number(getattr(kp, 'y', None))
        v_num = finite_number(v)
        if v_num is not None and v_num > 0 and x is not None and y is not None:
            return True
    return False


def is_valid_prediction(pred, target_type=None):
    """Whether a prediction can materialize as ``target_type``.

    Without a target type, any one valid geometry source is enough
    (preview-pool admission). With a type, the geometry that type would
    actually be built from must be valid (a valid box may stand in for a
    degenerate polygon and vice versa, matching the builders' fallbacks).
    """
    if not isinstance(pred, dict):
        return False
    if 'label' in pred and pred.get('label') is not None \
            and not is_valid_label(pred.get('label')):
        return False
    box = prediction_box(pred)
    poly = prediction_polygon(pred)
    obb = pred.get('obb')
    if target_type == 'obb':
        return is_valid_obb_dict(obb) or is_valid_box(box)
    if target_type == 'points':
        return prediction_centroid(pred) is not None
    if target_type == 'bbox':
        if is_valid_box(box):
            return True
        if is_valid_polygon(poly):
            parsed = parse_points(poly)
            xs = [p[0] for p in parsed]
            ys = [p[1] for p in parsed]
            return is_valid_box([min(xs), min(ys), max(xs), max(ys)])
        return False
    if target_type == 'polygon':
        return is_valid_polygon(poly) or is_valid_box(box)
    if target_type in ('keypoint', 'pose'):
        return is_valid_pose_object(pred)
    return (is_valid_box(box) or is_valid_polygon(poly)
            or is_valid_obb_dict(obb) or is_valid_pose_object(pred))


def partition_predictions(predictions, target_type=None):
    """Split into (valid PredictionList, skipped_count)."""
    valid = []
    skipped = 0
    for pred in predictions or []:
        if is_valid_prediction(pred, target_type):
            valid.append(pred)
        else:
            skipped += 1
    return PredictionList(valid, skipped_degenerate=skipped), skipped


def rounded_box(box):
    """Round to int coords and re-validate; None when rounding degenerates."""
    coords = box_coords(box)
    if coords is None:
        return None
    rounded = [int(round(c)) for c in coords]
    return rounded if is_valid_box(rounded) else None
