import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def parse_strict_expected_version(raw: Any, required: bool = True) -> Optional[int]:
    """Strictly parse expected_version: must be a real int (no bool/float/str/full-width/Inf) >= 1."""
    if raw is None:
        if required:
            raise ValueError("expected_version is required to prevent overwriting concurrent edits.")
        return None
    if isinstance(raw, bool):
        raise ValueError("Invalid expected_version: boolean is not allowed.")
    if isinstance(raw, float):
        raise ValueError("Invalid expected_version: float is not allowed.")
    if not isinstance(raw, int):
        raise ValueError("Invalid expected_version: must be an integer.")
    if raw < 1:
        raise ValueError("Invalid expected_version: must be >= 1.")
    return raw


def is_valid_class_label(label: Any) -> bool:
    """A class label must be a non-blank string and not a non-finite numeric
    literal ('1e999', '-1e999', 'nan', 'inf', 'Infinity', ...). Such labels
    silently become inf/NaN when parsed downstream (exports, bboxes_text).
    Free-text attributes (OCR text etc.) are not labels and are not checked
    this way."""
    if not isinstance(label, str) or not label.strip():
        return False
    try:
        return math.isfinite(float(label.strip()))
    except ValueError:
        return True


def _cuboid_checked_items(cuboid: Dict[str, Any],
                          has_points: bool = False) -> List[Tuple[str, Any]]:
    """Cuboid entries that validation should actually judge.

    Only the canonical value exporters use is checked: ``center`` wins
    over the ``location`` alias, and dimensions are the first of
    dimensions/scale/size that normalizes (``cuboid_dimensions``).  A
    stale, malformed alias sitting next to a good canonical value must
    not reject the object.  With 8 projected points the points carry
    the geometry, so center/dimensions are not judged at all.
    """
    center_key = "center" if cuboid.get("center") is not None else "location"
    dims_key = None
    for key in ("dimensions", "scale", "size"):
        if cuboid.get(key) is not None:
            if dims_key is None:
                dims_key = key
            if _normalize_cuboid_dims(cuboid[key]) is not None:
                dims_key = key
                break
    items = []
    for key, value in cuboid.items():
        if key in ("center", "location") and (has_points or key != center_key):
            continue
        if key in ("dimensions", "scale", "size") and (
                has_points or key != dims_key):
            continue
        items.append((key, value))
    return items


def _object_has_cuboid_points(obj: Dict[str, Any]) -> bool:
    points = obj.get("points") or obj.get("polygon")
    if isinstance(points, (list, tuple)) and len(points) >= 8:
        return True
    cuboid = obj.get("cuboid")
    if isinstance(cuboid, dict):
        for key in ("points", "corners_2d", "points2d"):
            pts = cuboid.get(key)
            if isinstance(pts, (list, tuple)) and len(pts) >= 8:
                return True
    return False


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def strict_json_loads(raw: Any) -> Any:
    """Parse JSON while rejecting NaN, Infinity, and -Infinity constants."""
    if not isinstance(raw, (str, bytes, bytearray)):
        raise TypeError("Expected JSON string or bytes.")
    return json.loads(raw, parse_constant=_reject_non_finite)


def is_finite_bbox(bbox: Any) -> bool:
    """Return True if bbox is a 4-element sequence of finite numbers."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    try:
        return all(math.isfinite(float(v)) for v in bbox)
    except (TypeError, ValueError):
        return False


def assert_no_bool_numbers(obj: Any, path: str = "$") -> None:
    """Reject boolean values passed in numeric coordinate/geometry fields."""
    if not isinstance(obj, dict):
        return

    def _check_val(root: Any, root_path: str,
                   cuboid_has_points: Optional[bool] = None) -> None:
        # Iterative: deeply nested holes/geometry must not blow the stack.
        # cuboid_has_points is set only for the cuboid dict itself: its
        # stale aliases / point-carried center+dims are not judged.
        stack = [(root, root_path, cuboid_has_points)]
        seen_containers = set()
        while stack:
            val, p, cuboid_ctx = stack.pop()
            if isinstance(val, bool):
                raise ValueError(f"Boolean is not allowed as a numeric coordinate at {p}.")
            if isinstance(val, str):
                low = val.strip().lower()
                if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
                    raise ValueError(f"Non-finite numeric string '{val}' is not allowed at {p}.")
                try:
                    fval = float(val)
                    if not math.isfinite(fval):
                        raise ValueError(f"Non-finite numeric string '{val}' is not allowed at {p}.")
                except ValueError as ve:
                    if "Non-finite" in str(ve):
                        raise
                continue
            if isinstance(val, (list, tuple, dict)):
                if id(val) in seen_containers:
                    continue
                seen_containers.add(id(val))
            if isinstance(val, (list, tuple)):
                for idx in range(len(val) - 1, -1, -1):
                    stack.append((val[idx], f"{p}[{idx}]", None))
            elif isinstance(val, dict):
                items = (_cuboid_checked_items(val, bool(cuboid_ctx))
                         if cuboid_ctx is not None else val.items())
                children = [
                    (v, f"{p}.{k}", None) for k, v in items
                    if k in ("cx", "cy", "rx", "ry", "x", "y", "w", "h", "v",
                             "rotation", "rotation_y", "angle_deg", "score",
                             "points", "corners", "corners_2d", "points2d",
                             "center", "location", "dimensions", "scale",
                             "size")]
                stack.extend(reversed(children))

    for field in ("bbox", "points", "polygon", "holes", "angle_deg", "rotation", "score", "ellipse", "cuboid", "obb", "keypoints"):
        if field in obj:
            if field == "cuboid" and isinstance(obj[field], dict):
                _check_val(obj[field], f"{path}.{field}",
                           cuboid_has_points=_object_has_cuboid_points(obj))
            else:
                _check_val(obj[field], f"{path}.{field}")

    def _check_attr_strings(root: Any, root_path: str) -> None:
        stack = [(root, root_path)]
        seen_containers = set()
        while stack:
            val, p = stack.pop()
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Non-finite float (NaN/Infinity) is not allowed at {p}.")
            if isinstance(val, str):
                # Attribute values are text (OCR text, plate numbers,
                # ...): 'inf' / 'Infinity' / '1e999' as strings are
                # legitimate text, not numbers.  Only actual non-finite
                # floats (above) are rejected here; numeric-string
                # checks belong to numeric geometry fields.
                continue
            if isinstance(val, (list, tuple, dict)):
                if id(val) in seen_containers:
                    continue
                seen_containers.add(id(val))
            if isinstance(val, dict):
                stack.extend(reversed(
                    [(v, f"{p}.{k}") for k, v in val.items()]))
            elif isinstance(val, (list, tuple)):
                for idx in range(len(val) - 1, -1, -1):
                    stack.append((val[idx], f"{p}[{idx}]"))

    if "attributes" in obj and obj["attributes"] is not None:
        _check_attr_strings(obj["attributes"], f"{path}.attributes")
    if "frame_attributes" in obj and obj["frame_attributes"] is not None:
        _check_attr_strings(obj["frame_attributes"], f"{path}.frame_attributes")


def assert_finite_numbers(obj: Any, path: str = "$") -> None:
    """Verify that no float in obj is NaN or infinite (iteratively, so
    deeply nested structures such as holes cannot blow the stack)."""
    stack = [(obj, path)]
    seen_containers = set()
    while stack:
        val, p = stack.pop()
        if isinstance(val, bool):
            continue
        if isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(
                    f"Non-finite float (NaN/Infinity) is not allowed at {p}.")
            continue
        if isinstance(val, (list, tuple, dict)):
            if id(val) in seen_containers:
                continue
            seen_containers.add(id(val))
        if isinstance(val, dict):
            children = []
            for k, v in val.items():
                if k == "cuboid" and isinstance(v, dict) and \
                        normalize_object_type(val.get("type")) == "cuboid":
                    # Judge only the canonical center/dimensions the
                    # exporters use (and neither when 8 projected
                    # points carry the geometry): a stale alias holding
                    # 1e999 must not reject an otherwise valid cuboid.
                    v = dict(_cuboid_checked_items(
                        v, _object_has_cuboid_points(val)))
                children.append((v, f"{p}.{k}"))
            stack.extend(reversed(children))
        elif isinstance(val, (list, tuple)):
            for idx in range(len(val) - 1, -1, -1):
                stack.append((val[idx], f"{p}[{idx}]"))

COCO_POSE_17_SCHEMA = {
    "name": "COCO-Pose-17",
    "keypoints": ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
                  "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                  "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle"],
    "points": ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
               "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
               "left_wrist", "right_wrist", "left_hip", "right_hip",
               "left_knee", "right_knee", "left_ankle", "right_ankle"],
    "skeleton": [
        [15, 13], [13, 11], [16, 14], [14, 12], [11, 12],
        [5, 11], [6, 12], [5, 6], [5, 7], [6, 8],
        [7, 9], [8, 10], [1, 2], [0, 1], [0, 2],
        [1, 3], [2, 4]
    ],
    "edges": [
        ["right_ankle", "right_knee"], ["right_knee", "right_hip"], ["left_ankle", "left_knee"],
        ["left_knee", "left_hip"], ["right_hip", "left_hip"], ["right_shoulder", "right_hip"],
        ["left_shoulder", "left_hip"], ["right_shoulder", "left_shoulder"], ["right_shoulder", "right_elbow"],
        ["left_shoulder", "left_elbow"], ["right_elbow", "right_wrist"], ["left_elbow", "left_wrist"],
        ["right_eye", "left_eye"], ["nose", "right_eye"], ["nose", "left_eye"],
        ["right_eye", "right_ear"], ["left_eye", "left_ear"]
    ],
    "flip_map": [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16]]
}

# CVAT-compatible shape vocabulary.  "bbox" is the historical Z2YY name for
# CVAT's "rectangle"; aliases are accepted on input and normalized.
SUPPORTED_OBJECT_TYPES = (
    "bbox", "polygon", "polyline", "points", "ellipse", "cuboid",
    "keypoint", "obb", "mask", "tag",
)
TYPE_ALIASES = {
    "rectangle": "bbox",
    "rect": "bbox",
    "box": "bbox",
    "bounding_box": "bbox",
    "poly_line": "polyline",
    "line": "polyline",
    "polyline2d": "polyline",
    "polyline": "polyline",
    "point": "points",
    "points": "points",
    "ellipse2d": "ellipse",
    "ellipse": "ellipse",
    "cuboid3d": "cuboid",
    "cuboid_3d": "cuboid",
    "cuboid3d_2d": "cuboid",
    "cuboid2d": "cuboid",
    "cuboid": "cuboid",
    "keypoints": "keypoint",
    "skeleton": "keypoint",
    "orientated_bbox": "obb",
    "rotated_bbox": "obb",
    "obb": "obb",
    "mask": "mask",
    "tag": "tag",
    "label": "tag",
}

# CVAT attribute input types
ATTRIBUTE_INPUT_TYPES = ("checkbox", "radio", "number", "text", "select")

# The built-in occluded flag is always available on objects.  Custom per-class
# attribute specs (e.g. OCR text, colour, number plate) are stored on
# class_labels.attribute_schema.  The schema below is used when a class has no
# explicit schema, matching CVAT's "any label can have attributes" behaviour.
DEFAULT_ATTRIBUTE_SCHEMA = [
    {
        "name": "ocr_text",
        "label": "OCR Text",
        "input_type": "text",
        "default_value": "",
        "values": [],
        "mutable": True,
    }
]


def normalize_object_type(value: Optional[str]) -> str:
    if not value:
        return "bbox"
    key = str(value).strip().lower().replace("-", "_")
    return TYPE_ALIASES.get(key, key)


def normalize_attribute_schema(schema: Any) -> List[Dict[str, Any]]:
    """Normalize an attribute schema into CVAT AttributeSpec-compatible dicts."""
    if schema is None:
        return json.loads(json.dumps(DEFAULT_ATTRIBUTE_SCHEMA))
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except (TypeError, ValueError):
            return json.loads(json.dumps(DEFAULT_ATTRIBUTE_SCHEMA))
    if isinstance(schema, dict):
        schema = schema.get("attributes", schema.get("specs", []))
    if not isinstance(schema, list):
        return json.loads(json.dumps(DEFAULT_ATTRIBUTE_SCHEMA))

    normalized = []
    seen = set()
    for raw in schema:
        if isinstance(raw, str):
            raw = {"name": raw}
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or raw.get("key") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        input_type = str(raw.get("input_type") or raw.get("type") or "text").strip().lower()
        if input_type not in ATTRIBUTE_INPUT_TYPES:
            input_type = "text"
        values = raw.get("values", [])
        if isinstance(values, str):
            values = [v.strip() for v in values.split(",") if v.strip()]
        if not isinstance(values, list):
            values = []
        spec = {
            "name": name,
            "label": str(raw.get("label") or name),
            "input_type": input_type,
            "default_value": raw.get("default_value", raw.get("default", "")),
            "values": [str(v) for v in values],
            "mutable": bool(raw.get("mutable", True)),
        }
        if spec["default_value"] is None:
            spec["default_value"] = ""
        if input_type == "checkbox":
            spec["default_value"] = str(spec["default_value"]).strip().lower() in ("1", "true", "yes", "on")
        normalized.append(spec)
    return normalized


def normalize_attributes(values: Any) -> Dict[str, Any]:
    """Normalize CVAT attribute values to a name -> scalar dict.

    CVAT serializes attributes as [{"name": ..., "value": ...}] (or spec_id).
    Z2YY stores them as a compact dict; both are accepted.
    """
    if not values:
        return {}
    if isinstance(values, str):
        try:
            values = json.loads(values)
        except (TypeError, ValueError):
            return {}
    if isinstance(values, dict):
        return {str(k): _coerce_attribute_value(v) for k, v in values.items()}
    if isinstance(values, list):
        result = {}
        for item in values:
            if not isinstance(item, dict):
                continue
            key = item.get("name", item.get("spec_id"))
            if key is None:
                continue
            result[str(key)] = _coerce_attribute_value(item.get("value"))
        return result
    return {}


def _coerce_attribute_value(value: Any) -> Any:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "false"):
            return lowered == "true"
    return value


def ellipse_bbox(cx: float, cy: float, rx: float, ry: float, rotation_deg: float = 0.0) -> List[float]:
    """Axis-aligned bounds of a rotated ellipse (pixel coordinates)."""
    rx = abs(float(rx))
    ry = abs(float(ry))
    theta = math.radians(float(rotation_deg or 0.0))
    cos_t, sin_t = abs(math.cos(theta)), abs(math.sin(theta))
    half_w = math.sqrt((rx * cos_t) ** 2 + (ry * sin_t) ** 2)
    half_h = math.sqrt((rx * sin_t) ** 2 + (ry * cos_t) ** 2)
    return [
        round(float(cx) - half_w, 2), round(float(cy) - half_h, 2),
        round(float(cx) + half_w, 2), round(float(cy) + half_h, 2),
    ]


def ellipse_to_polygon(ellipse: Dict[str, Any], segments: int = 48) -> List[List[float]]:
    """Sample a rotated ellipse into a closed polygon."""
    cx = float(ellipse.get("cx", ellipse.get("x", 0.0)))
    cy = float(ellipse.get("cy", ellipse.get("y", 0.0)))
    rx = abs(float(ellipse.get("rx", ellipse.get("width", 0.0) or 0.0)))
    ry = abs(float(ellipse.get("ry", ellipse.get("height", 0.0) or 0.0)))
    theta = math.radians(float(ellipse.get("rotation", ellipse.get("rotation_deg", 0.0)) or 0.0))
    segments = max(6, int(segments))
    points = []
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        px, py = rx * math.cos(angle), ry * math.sin(angle)
        points.append([round(cx + px * cos_t - py * sin_t, 2),
                       round(cy + px * sin_t + py * cos_t, 2)])
    return points


def ellipse_from_points(cx: float, cy: float, rx: float, ry: float,
                        rotation: float = 0.0) -> Dict[str, float]:
    return {"cx": float(cx), "cy": float(cy), "rx": float(rx),
            "ry": float(ry), "rotation": float(rotation or 0.0)}


def polyline_length(points: Sequence[Sequence[float]], closed: bool = False) -> float:
    if not points:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        dx = float(points[i][0]) - float(points[i - 1][0])
        dy = float(points[i][1]) - float(points[i - 1][1])
        total += math.hypot(dx, dy)
    if closed and len(points) > 2:
        total += math.hypot(float(points[0][0]) - float(points[-1][0]),
                            float(points[0][1]) - float(points[-1][1]))
    return round(total, 2)


def _normalize_cuboid_dims(dims: Any) -> Optional[List[float]]:
    """Normalize cuboid dimensions to [l, w, h] floats, or None if malformed.

    Accepts a 3-sequence, a 2-sequence ([l, h] image-space style, depth
    defaults to h), a 1-sequence (cube), or a dict with l/w/h (or
    length/width/height, or x/y/z) keys.  Booleans and non-numeric
    values are malformed; sign/finiteness are judged by the caller
    (all-non-positive is the KITTI "unknown size" convention).
    """
    if isinstance(dims, dict):
        values = []
        for keys in (("l", "length", "x"), ("w", "width", "y"),
                     ("h", "height", "z")):
            value = next((dims[k] for k in keys if k in dims), None)
            if value is None:
                return None
            values.append(value)
        dims = values
    if not isinstance(dims, (list, tuple)) or not dims:
        return None
    if any(isinstance(v, bool) for v in dims[:3]):
        return None
    try:
        values = [float(v) for v in dims[:3]]
    except (TypeError, ValueError):
        return None
    if len(values) == 1:
        values = values * 3
    elif len(values) == 2:
        values = [values[0], values[1], values[1]]
    return values


def _parse_cuboid_center(raw: Any) -> Optional[List[float]]:
    """Parse a cuboid center/location to [x, y, z] floats, or None.

    Accepts a 3-sequence or an {x, y, z} dict.  Missing keys, short
    sequences, None/bool/non-numeric/non-finite values are malformed
    (None) so callers can report/skip instead of crashing.
    """
    if isinstance(raw, dict):
        if not all(k in raw for k in ("x", "y", "z")):
            return None
        raw = [raw["x"], raw["y"], raw["z"]]
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return None
    values = []
    for value in raw[:3]:
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        values.append(number)
    return values


def cuboid_center(cuboid: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    """Canonical cuboid center [x, y, z] from center/location, or None."""
    if not isinstance(cuboid, dict):
        return None
    raw = cuboid.get("center")
    if raw is None:
        raw = cuboid.get("location")
    return _parse_cuboid_center(raw)


def cuboid_dimensions(cuboid: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    """Canonical cuboid dimensions [l, w, h] from dimensions/scale/size."""
    if not isinstance(cuboid, dict):
        return None
    for key in ("dimensions", "scale", "size"):
        if cuboid.get(key) is not None:
            dims = _normalize_cuboid_dims(cuboid[key])
            if dims is not None:
                return dims
    return None


def _finite_number_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool) \
            or isinstance(value, (list, tuple, dict)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def cuboid_rotation_y(cuboid: Optional[Dict[str, Any]]) -> Optional[float]:
    """Canonical cuboid yaw, or None when no usable value is present.

    ``rotation_y`` itself must be a plain finite number (validate()
    rejects a list there); the Euler ``rotation`` alias stays a list
    for compatibility (Datumaro Cuboid3d), and its [1] component is
    the yaw.  An invalid rotation_y falls back to that Euler yaw so
    legacy/imported objects do not crash downstream consumers.
    """
    if not isinstance(cuboid, dict):
        return None
    yaw = _finite_number_or_none(cuboid.get("rotation_y"))
    if yaw is not None:
        return yaw
    rotation = cuboid.get("rotation")
    if isinstance(rotation, (list, tuple)):
        if len(rotation) > 1:
            return _finite_number_or_none(rotation[1])
        if len(rotation) == 1:
            return _finite_number_or_none(rotation[0])
        return None
    return _finite_number_or_none(rotation)


def cuboid3d_corners(cuboid: Dict[str, Any]) -> List[List[float]]:
    """Return the 8 projected 2D corners of a cuboid.

    Supports the CVAT 2D representation (8 [x, y] points), KITTI-style
    location/dimensions/rotation_y with optional camera intrinsics, and a
    simple image-space fallback.
    """
    if not cuboid:
        return []
    def _point2d(p):
        raw = None
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            raw = (p[0], p[1])
        elif isinstance(p, dict) and "x" in p and "y" in p:
            raw = (p["x"], p["y"])
        if raw is None or any(v is None or isinstance(v, bool) for v in raw):
            return None
        try:
            return [float(raw[0]), float(raw[1])]
        except (TypeError, ValueError):
            return None

    if isinstance(cuboid, (list, tuple)) and len(cuboid) >= 8:
        pts = [_point2d(p) for p in cuboid[:8]]
        if all(p is not None for p in pts):
            return pts

    pts = cuboid.get("points") or cuboid.get("corners_2d") or cuboid.get("points2d")
    if isinstance(pts, (list, tuple)) and len(pts) >= 8:
        out = [_point2d(p) for p in pts[:8]]
        if all(p is not None for p in out):
            return out

    # Try KITTI-style 3D -> 2D projection.  A malformed center (dict
    # missing a key, short list, None/non-numeric value) yields no
    # corners instead of crashing; validate() reports it.
    center = cuboid_center(cuboid)
    dims = cuboid_dimensions(cuboid)
    # Unknown (all-non-positive, KITTI convention) or mixed-sign dims have
    # no meaningful projection; returning degenerate corners would make
    # validation reject an otherwise legitimate unknown-size cuboid.
    if dims is not None and not all(math.isfinite(v) and v > 0 for v in dims):
        dims = None
    if center and dims:
        x, y, z = center
        l, w, h = (float(dims[0]), float(dims[1]), float(dims[2]))
        ry = cuboid_rotation_y(cuboid)
        if ry is None:
            if cuboid.get("rotation_y") is not None \
                    or cuboid.get("rotation") is not None:
                return []  # present but unusable: validate() reports it
            ry = 0.0
        try:
            cam = cuboid.get("calib") or cuboid.get("camera") or {}
            if not isinstance(cam, dict):
                cam = {}
            fx = float(cam.get("fx", 721.5377)); fy = float(cam.get("fy", 721.5377))
            cx0 = float(cam.get("cx", 609.5593)); cy0 = float(cam.get("cy", 172.854))
        except (TypeError, ValueError):
            return []
        if not all(math.isfinite(v) for v in (ry, fx, fy, cx0, cy0)):
            return []
        if z <= 0.05:
            return []
        cos_r, sin_r = math.cos(ry), math.sin(ry)
        corners3d = []
        for sx in (-0.5, 0.5):
            for sy in (-1.0, 0.0):
                for sz in (-0.5, 0.5):
                    dx, dy, dz = sx * l, sy * h, sz * w
                    rx = dx * cos_r + dz * sin_r
                    rz = -dx * sin_r + dz * cos_r
                    corners3d.append((x + rx, y + dy, z + rz))
        projected = []
        for px, py, pz in corners3d:
            if pz <= 0.05:
                return []
            projected.append([round(fx * px / pz + cx0, 2), round(fy * py / pz + cy0, 2)])
        return projected

    # Image-space fallback: centre and dimensions (l -> x-extent, h -> y-extent).
    if center and dims and len(center) >= 2:
        cx, cy = float(center[0]), float(center[1])
        l = float(dims[0]); h = float(dims[2] if len(dims) > 2 else dims[1])
        w = float(dims[1] if len(dims) > 1 else l)
        return [
            [cx - l / 2, cy - h / 2], [cx + l / 2, cy - h / 2],
            [cx + l / 2, cy + h / 2], [cx - l / 2, cy + h / 2],
            [cx - l / 2 + w * 0.35, cy - h / 2 - w * 0.25],
            [cx + l / 2 + w * 0.35, cy - h / 2 - w * 0.25],
            [cx + l / 2 + w * 0.35, cy + h / 2 - w * 0.25],
            [cx - l / 2 + w * 0.35, cy + h / 2 - w * 0.25],
        ]
    return []


def _parse_ring(points: Any) -> Optional[List[Tuple[float, float]]]:
    """Parse a point ring into finite (x, y) tuples, or None if malformed."""
    if not isinstance(points, (list, tuple)):
        return None
    ring = []
    for point in points:
        if isinstance(point, dict):
            raw = (point.get("x"), point.get("y"))
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            raw = (point[0], point[1])
        else:
            return None
        if any(isinstance(v, bool) for v in raw):
            return None
        try:
            x, y = float(raw[0]), float(raw[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        ring.append((x, y))
    return ring


def _clean_ring(ring: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Drop consecutive duplicates and a repeated closing point.

    Historical rings may carry either; they do not change the shape, so
    validation judges the effective ring instead of rejecting on sight.
    """
    cleaned = []
    for point in ring:
        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _ring_is_degenerate(ring: List[Tuple[float, float]]) -> bool:
    """True when the ring encloses (numerically) zero area."""
    if len(ring) < 3:
        return True
    area2 = 0.0
    for i in range(len(ring)):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % len(ring)]
        area2 += x1 * y2 - x2 * y1
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    diag2 = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    return abs(area2) <= 1e-9 * max(1.0, diag2)


def _hull_area_is_degenerate(points: List[Tuple[float, float]]) -> bool:
    """True when the points' convex hull encloses (numerically) zero area.

    Order-independent, unlike shoelace on the stored sequence: cuboid/OBB
    corner order varies by producer (CVAT front face vs KITTI projection
    loops), and a crossed ordering would cancel real area.
    """
    unique = sorted(set(points))
    if len(unique) < 3:
        return True

    def _cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return True
    area2 = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        area2 += x1 * y2 - x2 * y1
    xs = [p[0] for p in unique]
    ys = [p[1] for p in unique]
    diag2 = (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
    return abs(area2) <= 1e-9 * max(1.0, diag2)


def _orientation(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(p1, p2, p3, p4) -> bool:
    eps = 1e-9
    d1 = _orientation(p3, p4, p1)
    d2 = _orientation(p3, p4, p2)
    d3 = _orientation(p1, p2, p3)
    d4 = _orientation(p1, p2, p4)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
            ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True

    def _on_segment(a, b, c) -> bool:  # b collinear with a-c: within bounds?
        return (min(a[0], c[0]) - eps <= b[0] <= max(a[0], c[0]) + eps and
                min(a[1], c[1]) - eps <= b[1] <= max(a[1], c[1]) + eps)

    return ((abs(d1) <= eps and _on_segment(p3, p1, p4)) or
            (abs(d2) <= eps and _on_segment(p3, p2, p4)) or
            (abs(d3) <= eps and _on_segment(p1, p3, p2)) or
            (abs(d4) <= eps and _on_segment(p1, p4, p2)))


def _segments_cross(p1, p2, p3, p4) -> bool:
    """True when segments intersect beyond a shared endpoint vertex.

    A pinch ring (two lobes touching at one repeated vertex) has
    non-adjacent segments sharing that vertex; that is a legitimate
    weakly-simple ring, not a self-intersection.  Proper crossings,
    T-touches and collinear overlaps still count.
    """
    shared = {p1, p2} & {p3, p4}
    if not shared:
        return _segments_intersect(p1, p2, p3, p4)
    # Collinear overlap past the shared vertex is still degenerate.
    if abs(_orientation(p1, p2, p3)) <= 1e-9 and \
            abs(_orientation(p1, p2, p4)) <= 1e-9:
        axis = 0 if abs(p2[0] - p1[0]) >= abs(p2[1] - p1[1]) else 1
        lo = max(min(p1[axis], p2[axis]), min(p3[axis], p4[axis]))
        hi = min(max(p1[axis], p2[axis]), max(p3[axis], p4[axis]))
        return hi - lo > 1e-9
    return False


def _ring_self_intersects(ring: List[Tuple[float, float]]) -> bool:
    n = len(ring)
    segments = [(ring[i], ring[(i + 1) % n]) for i in range(n)]
    boxes = [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
             for a, b in segments]

    def _pair_crosses(i: int, j: int) -> bool:
        if j == i + 1 or (i == 0 and j == n - 1):
            return False  # adjacent segments legitimately share a vertex
        bi, bj = boxes[i], boxes[j]
        if bi[2] < bj[0] or bj[2] < bi[0] or bi[3] < bj[1] or bj[3] < bi[1]:
            return False
        return _segments_cross(segments[i][0], segments[i][1],
                               segments[j][0], segments[j][1])

    if n <= 500:
        return any(_pair_crosses(i, j)
                   for i in range(n) for j in range(i + 1, n))
    # Large ring: uniform-grid coarse screen instead of O(n^2) pairs.
    # Segments are bucketed into every grid cell their bbox covers;
    # only pairs sharing a cell get the exact test.  Segments spanning
    # too many cells go to a short "big" list tested against all others
    # (bbox reject keeps that cheap).  Exactness is preserved: crossing
    # segments' bboxes overlap, hence share a cell (or one is "big").
    min_x = min(b[0] for b in boxes)
    min_y = min(b[1] for b in boxes)
    span = max(max(b[2] for b in boxes) - min_x,
               max(b[3] for b in boxes) - min_y, 1e-12)
    cell = span / max(1, int(math.sqrt(n)))
    grid: Dict[Tuple[int, int], List[int]] = {}
    big: List[int] = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cx1, cx2 = int((x1 - min_x) / cell), int((x2 - min_x) / cell)
        cy1, cy2 = int((y1 - min_y) / cell), int((y2 - min_y) / cell)
        if (cx2 - cx1 + 1) * (cy2 - cy1 + 1) > 16:
            big.append(i)
            continue
        for cx in range(cx1, cx2 + 1):
            for cy in range(cy1, cy2 + 1):
                grid.setdefault((cx, cy), []).append(i)
    # Long thin segments (zigzag/scribble rings) defeat the grid: most
    # segments land in "big" or cells hold hundreds of members.  Estimate
    # candidate pairs and fall back to a sweep line on the axis where
    # segments are thinnest, which expires them fastest.  Both screens
    # are exact (crossing bboxes overlap on both axes).
    estimate = sum(len(m) * (len(m) - 1) // 2 for m in grid.values()) \
        + len(big) * n
    if estimate > 40 * n:
        axis = 0 if sum(b[2] - b[0] for b in boxes) \
            <= sum(b[3] - b[1] for b in boxes) else 1
        active: List[int] = []
        for i in sorted(range(n), key=lambda k: boxes[k][axis]):
            lo = boxes[i][axis]
            active = [j for j in active if boxes[j][axis + 2] >= lo]
            for j in active:
                if _pair_crosses(min(i, j), max(i, j)):
                    return True
            active.append(i)
        return False
    seen = set()
    for members in grid.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                i, j = members[a], members[b]
                if i > j:
                    i, j = j, i
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                if _pair_crosses(i, j):
                    return True
    big_set = set(big)
    for i in big:
        for j in range(n):
            if j == i or (j in big_set and j < i):
                continue
            if _pair_crosses(min(i, j), max(i, j)):
                return True
    return False


def _ring_effective_area2(ring: List[Tuple[float, float]]) -> float:
    """Twice the enclosed area, summing pinch lobes by absolute value.

    A pinch ring's lobes may wind in opposite directions, cancelling in
    a plain shoelace sum; splitting at repeated vertices and summing
    |area| per lobe judges the shape the user actually drew.
    """
    # Iterative lobe splitting: a ring pinched at many repeated
    # vertices would otherwise recurse once per lobe and blow the stack.
    total = 0.0
    stack = [ring]
    while stack:
        current = stack.pop()
        first_seen: Dict[Tuple[float, float], int] = {}
        split = None
        for index, point in enumerate(current):
            if point in first_seen:
                split = (first_seen[point], index)
                break
            first_seen[point] = index
        if split is not None:
            start, index = split
            stack.append(current[start:index])
            stack.append(current[index:] + current[:start])
            continue
        area2 = 0.0
        for i in range(len(current)):
            x1, y1 = current[i]
            x2, y2 = current[(i + 1) % len(current)]
            area2 += x1 * y2 - x2 * y1
        total += abs(area2)
    return total


def _is_number_like(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        try:
            float(value)
            return True
        except ValueError:
            return False
    return False


def _is_point_like(value: Any) -> bool:
    if isinstance(value, dict):
        return "x" in value and "y" in value
    if not (isinstance(value, (list, tuple)) and len(value) >= 2
            and _is_number_like(value[0]) and _is_number_like(value[1])):
        return False
    if len(value) <= 3:
        # [x, y] or a 3-coordinate point [x, y, z] (z dropped for the
        # 2D ring).  A 3-number flat ring would be malformed anyway.
        return True
    # A longer all-numeric sequence is a flat ring, not a point.
    return not all(_is_number_like(v) for v in value)


def _canonical_point(point: Any) -> Any:
    if isinstance(point, dict) and "x" in point and "y" in point:
        raw = (point["x"], point["y"])
    elif isinstance(point, (list, tuple)) and len(point) >= 2:
        raw = (point[0], point[1])
    else:
        return point
    if any(isinstance(v, bool) for v in raw):
        return [raw[0], raw[1]]  # keep for validation to reject
    try:
        return [float(raw[0]), float(raw[1])]
    except (TypeError, ValueError):
        return [raw[0], raw[1]]


def _canonical_ring(ring: Any) -> Any:
    """Canonicalize one ring (flat / point list / dict form) if possible."""
    # Iteratively unwrap nested dict forms: deep nesting must not
    # recurse (and a self-referential dict must not loop forever).
    seen_ids = set()
    while isinstance(ring, dict):
        if id(ring) in seen_ids:
            return ring
        seen_ids.add(id(ring))
        for key in ("points", "ring", "polygon", "exterior"):
            if key in ring:
                ring = ring[key]
                break
        else:
            return ring
    if isinstance(ring, (list, tuple)):
        if ring and all(_is_number_like(v) for v in ring):
            if len(ring) % 2:
                return list(ring)  # malformed: validation reports it
            return [_canonical_point([ring[i], ring[i + 1]])
                    for i in range(0, len(ring), 2)]
        return [_canonical_point(p) if _is_point_like(p) else p
                for p in ring]
    return ring


def normalize_holes(holes: Any) -> Any:
    """Normalize holes to a list of point rings, accepting common shapes.

    Canonical form is [[[x, y], ...], ...].  Also accepted: a single
    un-nested ring ([[x, y], ...] or flat [x, y, x, y, ...] or a list
    of {x, y} points), a dict wrapping rings ({"interior": [...]},
    {"holes": [...]}) or one ring ({"points": [...]}), and per-ring
    dicts/flat rings inside the list.  Anything unrecognizable is
    returned unchanged so validation can report it instead of the
    shape being silently dropped.
    """
    if holes is None:
        return []
    # Iteratively unwrap nested dict wrappers ({"holes": {"holes": ...}})
    # so deep nesting cannot blow the stack; bail out on a cycle.
    seen_ids = set()
    while isinstance(holes, dict):
        if id(holes) in seen_ids:
            return holes
        seen_ids.add(id(holes))
        for key in ("interior", "holes", "rings"):
            if key in holes:
                holes = holes[key]
                break
        else:
            if any(k in holes
                   for k in ("points", "ring", "polygon", "exterior")):
                return [_canonical_ring(holes)]
            return holes
    if holes is None:
        return []
    if isinstance(holes, (list, tuple)):
        if not holes:
            return []
        if all(_is_number_like(v) for v in holes):
            return [_canonical_ring(list(holes))]
        if all(_is_point_like(v) for v in holes):
            return [_canonical_ring(list(holes))]
        return [_canonical_ring(ring) for ring in holes]
    return holes


def _validate_holes(holes: Any) -> List[str]:
    """Structural hole validation: the minimum safe set.

    Rejects only what is unambiguously broken (not a list of rings, a ring
    with fewer than 3 effective points, non-finite/non-numeric coordinates,
    zero area, self-intersection).  Relations between a hole and the outer
    ring (or other holes) are deliberately not checked: historical frames
    may carry such holes, and rejecting them would make the whole frame
    unsavable instead of letting the user repair the shape.
    """
    errors = []
    holes = normalize_holes(holes)
    if not isinstance(holes, (list, tuple)):
        return ["holes must be a list of point rings"]
    for index, hole in enumerate(holes):
        ring = _parse_ring(hole)
        if ring is None:
            errors.append(f"hole {index} must be a list of finite numeric points")
            continue
        ring = _clean_ring(ring)
        if len(ring) < 3:
            errors.append(f"hole {index} requires at least 3 points")
        elif _ring_self_intersects(ring):
            errors.append(f"hole {index} must not self-intersect")
        elif _ring_effective_area2(ring) <= 1e-9 * max(
                1.0,
                (max(p[0] for p in ring) - min(p[0] for p in ring)) ** 2
                + (max(p[1] for p in ring) - min(p[1] for p in ring)) ** 2):
            errors.append(f"hole {index} must have positive area")
    return errors


class AnnotationObject:
    def __init__(self, id: str, type: str, label: str, bbox: Optional[List[float]] = None,
                 points: Optional[List[List[float]]] = None, polygon: Optional[List[List[float]]] = None,
                 keypoints: Optional[List[Dict[str, Any]]] = None,
                 holes: Optional[List[List[List[float]]]] = None,
                 obb: Optional[Dict[str, Any]] = None,
                 angle_deg: Optional[float] = None,
                 attributes: Optional[Any] = None,
                 z_order: Optional[int] = None,
                 ellipse: Optional[Dict[str, Any]] = None,
                 cuboid: Optional[Any] = None,
                 point_cloud: Optional[Dict[str, Any]] = None,
                 occluded: bool = False,
                 outside: bool = False,
                 rotation: Optional[float] = None,
                 group: int = 0,
                 source: str = "",
                 score: Optional[float] = None,
                 track_id: Optional[Any] = None):
        self.id = id
        self.type = normalize_object_type(type)
        # Canonicalize: ' car ' and 'car' are the same class (add_class_label
        # strips, classifications sanitize strips). Storing the whitespace
        # variant made exporters' exact class_map match silently drop it.
        self.label = label.strip() if isinstance(label, str) else label
        self._bool_coord_error: Optional[str] = None
        if bbox is not None and any(isinstance(v, bool) for v in (bbox if isinstance(bbox, (list, tuple)) else [])):
            self._bool_coord_error = "Boolean is not allowed as a numeric coordinate at $.bbox."
        self.bbox = [float(v) for v in bbox] if bbox is not None else None
        self.points = polygon if polygon is not None else points
        if self.points is not None:
            self.points = _normalize_points(self.points)
        self.keypoints = keypoints
        self.holes = normalize_holes(holes) if holes is not None else []
        self.obb = obb or {}
        self.attributes = normalize_attributes(attributes)
        self.z_order = _to_int_or_none(z_order)
        self.occluded = bool(occluded)
        self.outside = bool(outside)
        self.group = _to_int_or_none(group) or 0
        self.source = str(source or "")
        self.score = _to_float_or_none(score)
        self.track_id = track_id

        # Ellipse: CVAT stores (cx, cy, rx, ry, rotation).  Accept a dict or a
        # four-element flat list.
        if ellipse is None and self.type == "ellipse" and self.points:
            ellipse = _ellipse_from_legacy_points(self.points, rotation)
        if isinstance(ellipse, (list, tuple)) and len(ellipse) >= 4:
            try:
                ellipse = ellipse_from_points(
                    ellipse[0], ellipse[1], ellipse[2], ellipse[3],
                    rotation if rotation is not None else 0.0)
            except (TypeError, ValueError):
                # Keep the raw values; validate() reports them instead
                # of construction raising TypeError/ValueError.
                ellipse = {"cx": ellipse[0], "cy": ellipse[1],
                           "rx": ellipse[2], "ry": ellipse[3],
                           "rotation": rotation if rotation is not None else 0.0}
        self.ellipse = dict(ellipse) if isinstance(ellipse, dict) else None
        if self.ellipse is not None and self.type == "ellipse":
            self.ellipse.setdefault("cx", 0.0)
            self.ellipse.setdefault("cy", 0.0)
            self.ellipse.setdefault("rx", 0.0)
            self.ellipse.setdefault("ry", 0.0)
            if rotation is not None:
                self.ellipse["rotation"] = rotation
            for _k in ("cx", "cy", "rx", "ry", "rotation"):
                if _k in self.ellipse and self.ellipse[_k] is not None:
                    if isinstance(self.ellipse[_k], bool):
                        self._bool_coord_error = f"Boolean is not allowed as a numeric coordinate at $.ellipse.{_k}."
                    else:
                        try:
                            self.ellipse[_k] = float(self.ellipse[_k])
                        except (TypeError, ValueError):
                            pass  # validate() reports the raw value

        if self.obb and isinstance(self.obb, dict):
            self.obb = dict(self.obb)
            for _k in ("cx", "cy", "w", "h", "angle_deg"):
                if _k in self.obb and self.obb[_k] is not None:
                    if isinstance(self.obb[_k], bool):
                        self._bool_coord_error = f"Boolean is not allowed as a numeric coordinate at $.obb.{_k}."
                    else:
                        try:
                            self.obb[_k] = float(self.obb[_k])
                        except (TypeError, ValueError):
                            pass  # validate()/exporters guard raw values

        if cuboid is None and self.type == "cuboid":
            cuboid = {"points": self.points} if self.points and len(self.points) >= 8 else {}
        if isinstance(cuboid, (list, tuple)):
            cuboid = {"points": cuboid}
        self.cuboid = dict(cuboid) if isinstance(cuboid, dict) else None
        if self.cuboid is not None:
            # Accept dict-form center/dimensions and 2-element dims,
            # canonicalizing to lists; malformed values stay as-is so
            # validate() can report them (construction must not crash
            # on a missing dict key, short list, or None coordinate).
            for _k in ("center", "location"):
                if isinstance(self.cuboid.get(_k), dict):
                    _c = self.cuboid[_k]
                    if all(k in _c and _c[k] is not None
                           for k in ("x", "y", "z")):
                        self.cuboid[_k] = [_c["x"], _c["y"], _c["z"]]
            for _k in ("dimensions", "scale", "size"):
                if _k in self.cuboid and self.cuboid[_k] is not None:
                    _dims = _normalize_cuboid_dims(self.cuboid[_k])
                    if _dims is not None:
                        self.cuboid[_k] = _dims
            # Canonicalize alias fields so consumers that only read
            # center/dimensions (KITTI export) do not silently lose a
            # cuboid given as location/scale/size.  Aliases are kept.
            if self.cuboid.get("center") is None \
                    and self.cuboid.get("location") is not None:
                _loc = self.cuboid["location"]
                self.cuboid["center"] = list(_loc) \
                    if isinstance(_loc, (list, tuple)) else _loc
            if self.cuboid.get("dimensions") is None:
                for _k in ("scale", "size"):
                    if self.cuboid.get(_k) is not None:
                        _dims = _normalize_cuboid_dims(self.cuboid[_k])
                        if _dims is not None:
                            self.cuboid["dimensions"] = _dims
                            break
            for _k in ("center", "location", "dimensions", "scale", "size", "rotation"):
                if isinstance(self.cuboid.get(_k), (list, tuple)):
                    _coerced = []
                    for _v in self.cuboid[_k]:
                        if isinstance(_v, bool):
                            self._bool_coord_error = f"Boolean is not allowed as a numeric coordinate at $.cuboid.{_k}."
                            _coerced.append(float(_v))
                            continue
                        try:
                            _coerced.append(float(_v))
                        except (TypeError, ValueError):
                            _coerced.append(_v)  # validate() reports it
                    self.cuboid[_k] = _coerced
            if self.cuboid.get("rotation_y") is not None:
                if isinstance(self.cuboid["rotation_y"], bool):
                    self._bool_coord_error = "Boolean is not allowed as a numeric coordinate at $.cuboid.rotation_y."
                else:
                    try:
                        self.cuboid["rotation_y"] = float(self.cuboid["rotation_y"])
                    except (TypeError, ValueError):
                        pass  # validate()/exporters guard non-numeric ry
            # Canonicalize a malformed dimensions value that validation
            # tolerates (a good scale/size alias carries the size, or
            # 8 projected points carry the geometry): direct readers of
            # cuboid["dimensions"] (merge signature, JSON payloads) must
            # see the canonical value, not crash on the retained bad
            # one.  Without points and without a good alias the bad
            # value stays so validate() still rejects it.
            _has_points = bool(self.points and len(self.points) >= 8) or \
                _object_has_cuboid_points({"cuboid": self.cuboid})
            _finite_dims = None
            for _k in ("dimensions", "scale", "size"):
                if self.cuboid.get(_k) is not None:
                    _cand = _normalize_cuboid_dims(self.cuboid[_k])
                    if _cand is not None and all(
                            math.isfinite(_v) for _v in _cand):
                        _finite_dims = _cand
                        break
            _dims_norm = _normalize_cuboid_dims(
                self.cuboid.get("dimensions"))
            _dims_bad = self.cuboid.get("dimensions") is not None and (
                _dims_norm is None
                or not all(math.isfinite(_v) for _v in _dims_norm))
            if _finite_dims is not None and (
                    self.cuboid.get("dimensions") is None
                    or _dims_norm is None
                    or (_has_points and _dims_bad)):
                self.cuboid["dimensions"] = _finite_dims
            elif _finite_dims is None and _has_points and any(
                    self.cuboid.get(_k) is not None
                    for _k in ("dimensions", "scale", "size")):
                # No usable size anywhere: the KITTI unknown-size
                # convention, matching cuboid_dimensions() consumers.
                self.cuboid["dimensions"] = [0.0, 0.0, 0.0]
            if _has_points and self.cuboid.get("center") is not None \
                    and _parse_cuboid_center(
                        self.cuboid["center"]) is None:
                _loc = _parse_cuboid_center(self.cuboid.get("location"))
                if _loc is not None:
                    self.cuboid["center"] = _loc
                else:
                    del self.cuboid["center"]
        self.point_cloud = dict(point_cloud) if isinstance(point_cloud, dict) else None

        def _safe_float(value, default=None):
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        if angle_deg is not None:
            self.angle_deg = _safe_float(angle_deg)
        elif obb and 'angle_deg' in obb:
            self.angle_deg = _safe_float(obb['angle_deg'])
        elif rotation is not None:
            self.angle_deg = _safe_float(rotation)
        else:
            self.angle_deg = None
        if rotation is not None:
            self.rotation = _safe_float(rotation, 0.0)
        elif self.ellipse and "rotation" in self.ellipse:
            self.rotation = _safe_float(self.ellipse.get("rotation") or 0.0, 0.0)
        else:
            self.rotation = 0.0

        # CVAT cuboids are 8 projected 2D points.  Keep them in `points` so
        # existing renderers/selection helpers work unchanged.
        if self.type == "cuboid" and (not self.points or len(self.points) < 8) and self.cuboid:
            corners = cuboid3d_corners(self.cuboid)
            if len(corners) == 8:
                self.points = corners

    @property
    def polygon(self) -> Optional[List[List[float]]]:
        return self.points

    @polygon.setter
    def polygon(self, value: Optional[List[List[float]]]):
        self.points = _normalize_points(value) if value is not None else None

    @property
    def point_count(self) -> int:
        return len(self.points or [])

    def get_bbox(self) -> Optional[List[float]]:
        """Returns [x1, y1, x2, y2] representing the bounding box."""
        if self.bbox and len(self.bbox) == 4:
            return self.bbox
        if self.type == "ellipse" and self.ellipse:
            try:
                return ellipse_bbox(
                    float(self.ellipse.get("cx", 0.0)), float(self.ellipse.get("cy", 0.0)),
                    float(self.ellipse.get("rx", 0.0)), float(self.ellipse.get("ry", 0.0)),
                    float(self.ellipse.get("rotation", 0.0) or 0.0))
            except (TypeError, ValueError):
                return None
        if self.type == "cuboid":
            corners = self.points or cuboid3d_corners(self.cuboid or {})
            if corners and len(corners) >= 4:
                xs = [pt[0] for pt in corners]
                ys = [pt[1] for pt in corners]
                if xs and ys:
                    return [min(xs), min(ys), max(xs), max(ys)]
            if self.cuboid:
                loc = cuboid_center(self.cuboid)
                dims = cuboid_dimensions(self.cuboid)
                if loc and dims and all(
                        math.isfinite(v) and v > 0 for v in dims):
                    return [loc[0] - dims[0] / 2,
                            loc[1] - dims[2] / 2,
                            loc[0] + dims[0] / 2,
                            loc[1] + dims[2] / 2]
        if self.points:
            xs = [pt[0] for pt in self.points]
            ys = [pt[1] for pt in self.points]
            if xs and ys:
                return [min(xs), min(ys), max(xs), max(ys)]
        if self.keypoints:
            v_pts = [p for p in self.keypoints if p.get('v', 2) > 0]
            pts = v_pts if v_pts else self.keypoints
            if pts:
                return [min(p['x'] for p in pts), min(p['y'] for p in pts), max(p['x'] for p in pts), max(p['y'] for p in pts)]
        return None

    def get_effective_polygon(self) -> List[List[float]]:
        """
        Returns the polygon boundary with any interior holes connected via keyhole seams.
        If no holes exist, returns self.points directly.
        """
        if self.type == "ellipse" and self.ellipse:
            return ellipse_to_polygon(self.ellipse)
        if not self.points:
            return []
        if self.holes:
            return join_polygon_with_holes(self.points, self.holes)
        return self.points

    def validate(self) -> List[str]:
        """Validate shape allocation following CVAT's ShapeSerializer rules."""
        errors = []
        if getattr(self, "_bool_coord_error", None):
            errors.append(self._bool_coord_error)
        t = self.type
        if t not in SUPPORTED_OBJECT_TYPES:
            errors.append(f"unknown object type: {t!r}")
        try:
            assert_finite_numbers(self.to_dict())
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        if t == "bbox":
            if not self.bbox or len(self.bbox) != 4:
                errors.append("bbox requires 4 coordinates")
            elif is_finite_bbox(self.bbox):
                x1, y1, x2, y2 = (float(v) for v in self.bbox)
                if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                    # Same >= 1px side rule as prediction_validation
                    # and bboxes_text: a sub-pixel box degenerates to
                    # zero width/height in every integer projection.
                    errors.append("bbox must have width and height of at least 1 pixel")
        elif t == "ellipse":
            if not self.ellipse:
                errors.append("ellipse requires cx, cy, rx, ry")
            else:
                # Never raise here: a non-numeric/None radius is a
                # validation error, not a TypeError.  Negative radii
                # are accepted via abs(), matching the exporters
                # (CVAT writes abs(rx)/abs(ry)).
                values = {}
                for _k in ("cx", "cy", "rx", "ry", "rotation"):
                    raw = self.ellipse.get(_k, 0.0 if _k == "rotation" else None)
                    if isinstance(raw, bool) or raw is None:
                        values[_k] = None
                        continue
                    try:
                        values[_k] = float(raw)
                    except (TypeError, ValueError):
                        values[_k] = None
                if any(values[_k] is None or not math.isfinite(values[_k])
                       for _k in ("cx", "cy", "rx", "ry")):
                    errors.append(
                        "ellipse cx, cy, rx, ry must be finite numbers")
                elif abs(values["rx"]) < 0.5 or abs(values["ry"]) < 0.5:
                    errors.append("ellipse radii must be at least 0.5 pixel")
                if values["rotation"] is None or \
                        not math.isfinite(values["rotation"]):
                    errors.append("ellipse rotation must be a finite number")
        elif t == "polygon":
            if not self.points or len(self.points) < 3:
                errors.append("polygon requires at least 3 points")
            else:
                # Outer ring, same structural bar as holes: only
                # clearly-illegal rings are rejected (bowtie
                # self-intersection, collinear/zero-area), judged on
                # the effective ring after dropping consecutive
                # duplicates and a repeated closing point, so
                # historical frames with benign quirks (pinch lobes,
                # duplicate vertices) stay savable.
                ring = _parse_ring(self.points)
                if ring is None:
                    errors.append(
                        "polygon points must be finite numeric coordinates")
                else:
                    ring = _clean_ring(ring)
                    if len(ring) < 3:
                        errors.append("polygon requires at least 3 points")
                    elif _ring_self_intersects(ring):
                        errors.append("polygon must not self-intersect")
                    elif _ring_effective_area2(ring) <= 1e-9 * max(
                            1.0,
                            (max(p[0] for p in ring)
                             - min(p[0] for p in ring)) ** 2
                            + (max(p[1] for p in ring)
                               - min(p[1] for p in ring)) ** 2):
                        errors.append("polygon must have positive area")
            if self.holes is not None and self.holes != []:
                errors.extend(_validate_holes(self.holes))
        elif t == "polyline":
            if not self.points or len(self.points) < 2:
                errors.append("polyline requires at least 2 points")
        elif t == "points":
            if not self.points or len(self.points) < 1:
                errors.append("points requires at least 1 point")
        elif t == "cuboid":
            cuboid = self.cuboid if isinstance(self.cuboid, dict) else {}
            has_points = bool(self.points and len(self.points) >= 8) or \
                _object_has_cuboid_points({"cuboid": cuboid})
            # Center integrity, canonical value only: exporters read
            # center, falling back to location only when center is
            # absent (cuboid_center), so a stale malformed alias next
            # to a good canonical value must not reject the object.
            # With 8 projected points the points carry the geometry
            # and a bad center does not reject either.
            center_key = "center" if cuboid.get("center") is not None \
                else "location"
            center_present = cuboid.get(center_key) is not None
            if center_present and not has_points \
                    and _parse_cuboid_center(cuboid[center_key]) is None:
                errors.append(
                    f"cuboid {center_key} must be three finite numbers "
                    f"([x, y, z] or {{x, y, z}})")
            # rotation_y is read by the 3D exporters whenever present
            # and must itself be a plain finite number: a list there
            # (e.g. an Euler triple pasted into the wrong field) is a
            # validation error, not a silent drop at export time.  The
            # Euler rotation alias stays a list for compatibility
            # (Datumaro Cuboid3d) and is only judged when rotation_y
            # is absent (cuboid_rotation_y's fallback); its elements
            # must still be finite numbers.
            if cuboid.get("rotation_y") is not None:
                if _finite_number_or_none(cuboid["rotation_y"]) is None:
                    errors.append(
                        "cuboid rotation_y must be a finite number")
            elif cuboid.get("rotation") is not None:
                rotation_raw = cuboid["rotation"]
                if isinstance(rotation_raw, (list, tuple)):
                    if not rotation_raw or any(
                            _finite_number_or_none(v) is None
                            for v in rotation_raw):
                        errors.append(
                            "cuboid rotation must be a finite number or "
                            "a list of finite Euler angles")
                elif _finite_number_or_none(rotation_raw) is None:
                    errors.append(
                        "cuboid rotation must be a finite number")
            if not has_points and not center_present:
                errors.append("cuboid requires 8 projected points or 3D location/dimensions")
            if has_points:
                ring_source = self.points if self.points \
                    and len(self.points) >= 8 else next(
                        (cuboid[k] for k in ("points", "corners_2d",
                                             "points2d")
                         if isinstance(cuboid.get(k), (list, tuple))
                         and len(cuboid[k]) >= 8), [])
                ring = _parse_ring(ring_source[:8])
                if ring is None:
                    errors.append("cuboid points must be finite numeric coordinates")
                elif len(set(ring)) < 3 or _hull_area_is_degenerate(ring):
                    # Judge all 8 corners, not just the front face: an
                    # edge-on front face (degenerate first 4) is fine
                    # when the cuboid as a whole encloses area.
                    errors.append("cuboid must have positive area")
            # Dimensions, canonical value only: cuboid_dimensions()
            # returns the first of dimensions/scale/size that
            # normalizes, skipping malformed aliases, so validation
            # judges exactly that value.  With 8 projected points a
            # bad dimensions value does not reject the object.
            dims_present = any(cuboid.get(k) not in (None, [], {})
                               for k in ("dimensions", "scale", "size"))
            normalized = cuboid_dimensions(cuboid)
            if dims_present and not has_points:
                if normalized is None or not all(
                        math.isfinite(v) for v in normalized):
                    errors.append(
                        "cuboid dimensions must be three finite numbers")
                elif any(v > 0 for v in normalized) and \
                        any(v <= 0 for v in normalized):
                    # Mixed positive/non-positive is corrupt.  All
                    # non-positive (0 or -1) is the KITTI unknown-size
                    # convention and is accepted as unknown.
                    errors.append(
                        "cuboid dimensions must be all positive, or all "
                        "zero/negative for unknown size")
            # Unknown/missing dimensions are only exportable when a
            # bbox or the 8 projected points carry the geometry;
            # otherwise exporters would silently drop the object.
            unknown_dims = normalized is None or all(
                v <= 0 for v in normalized)
            usable_bbox = bool(
                self.bbox and len(self.bbox) == 4
                and is_finite_bbox(self.bbox)
                and float(self.bbox[2]) > float(self.bbox[0])
                and float(self.bbox[3]) > float(self.bbox[1]))
            if unknown_dims and not usable_bbox and not has_points \
                    and center_present:
                errors.append(
                    "cuboid with unknown dimensions requires a bbox or "
                    "8 projected points")
        elif t == "obb":
            if not self.points or len(self.points) < 4:
                errors.append("obb requires 4 corners")
            else:
                ring = _parse_ring(self.points[:4])
                if ring is None:
                    errors.append("obb corners must be finite numeric coordinates")
                elif len(set(ring)) < 4 or _hull_area_is_degenerate(ring):
                    errors.append("obb must have positive area")
                elif min(math.hypot(ring[1][0] - ring[0][0],
                                    ring[1][1] - ring[0][1]),
                         math.hypot(ring[2][0] - ring[1][0],
                                    ring[2][1] - ring[1][1])) < 1.0:
                    errors.append("obb sides must be at least 1 pixel")
        if any(ch in str(self.label or "") for ch in (",", "\n", "\r")):
            # bboxes_text is comma/newline delimited; such a label
            # cannot round-trip through the projection.
            errors.append("label must not contain commas or newlines")
        if any(ch in str(self.id or "") for ch in (",", "\n", "\r")):
            errors.append("object id must not contain commas or newlines")
        if not str(self.label or "").strip():
            errors.append("label is required")
        elif not is_valid_class_label(self.label):
            errors.append(f"invalid label {self.label!r}: non-finite numeric labels are not allowed")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "type": self.type,
            "label": self.label
        }
        if self.bbox is not None:
            d["bbox"] = self.bbox
        if self.points is not None:
            d["points"] = self.points
            d["polygon"] = self.points
        if self.type == "polygon" and self.holes:
            d["holes"] = self.holes
        if self.type in ("obb", "cuboid") or self.obb:
            if self.obb:
                d["obb"] = self.obb
            if self.angle_deg is not None:
                d["angle_deg"] = self.angle_deg
        if self.type == "ellipse" and self.ellipse:
            d["ellipse"] = self.ellipse
        if self.type == "cuboid" and self.cuboid:
            d["cuboid"] = self.cuboid
        if self.keypoints is not None:
            d["keypoints"] = self.keypoints
        if self.attributes:
            d["attributes"] = self.attributes
        if self.z_order is not None:
            d["z_order"] = self.z_order
        if self.occluded:
            d["occluded"] = True
        if self.outside:
            d["outside"] = True
        if self.rotation:
            d["rotation"] = self.rotation
        if self.group:
            d["group"] = self.group
        if self.source:
            d["source"] = self.source
        if self.score is not None:
            d["score"] = self.score
        if self.track_id is not None:
            d["track_id"] = self.track_id
        if self.point_cloud:
            d["point_cloud"] = self.point_cloud
        if self.type == "points":
            d["point_count"] = len(self.points or [])
        return d

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'AnnotationObject':
        points_val = data.get("points")
        if points_val is None:
            points_val = data.get("polygon")
        holes_val = data.get("holes")
        if holes_val is None:
            holes_val = []
        ellipse_val = data.get("ellipse")
        if ellipse_val is None and data.get("type") in ("ellipse", "ellipse2d"):
            # Some importers put (cx, cy, rx, ry) in points.
            pts = _normalize_points(points_val or [])
            if len(pts) >= 4:
                ellipse_val = ellipse_from_points(pts[0][0], pts[0][1], pts[1][0], pts[1][1],
                                                  data.get("rotation", 0.0))
            elif len(pts) == 2:
                ellipse_val = ellipse_from_points(pts[0][0], pts[0][1], pts[1][0], pts[1][1],
                                                  data.get("rotation", 0.0))
        cuboid_val = data.get("cuboid")
        bool_err = None
        try:
            assert_no_bool_numbers(data, "$")
        except ValueError as exc:
            bool_err = str(exc)
        obj = AnnotationObject(
            id=data.get("id", ""),
            type=data.get("type", "bbox"),
            label=data.get("label", ""),
            bbox=data.get("bbox"),
            points=points_val,
            polygon=data.get("polygon"),
            keypoints=data.get("keypoints"),
            holes=holes_val,
            obb=data.get("obb"),
            angle_deg=data.get("angle_deg"),
            attributes=data.get("attributes"),
            z_order=data.get("z_order"),
            ellipse=ellipse_val,
            cuboid=cuboid_val,
            point_cloud=data.get("point_cloud"),
            occluded=bool(data.get("occluded", False)),
            outside=bool(data.get("outside", False)),
            rotation=data.get("rotation"),
            group=data.get("group", 0) or 0,
            source=data.get("source", "") or "",
            score=data.get("score"),
            track_id=data.get("track_id"),
        )
        if bool_err:
            obj._bool_coord_error = bool_err
        return obj


def _normalize_points(points: Any) -> List[Any]:
    if not isinstance(points, (list, tuple)):
        return []
    if not points:
        return []
    # Flat CVAT-style [x1, y1, x2, y2, ...]
    if all(isinstance(v, (int, float)) for v in points):
        if len(points) % 2 != 0:
            return []
        return [[float(points[i]), float(points[i + 1])] for i in range(0, len(points), 2)]
    out = []
    for p in points:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            out.append([float(p[0]), float(p[1])])
        elif isinstance(p, dict) and "x" in p and "y" in p:
            out.append([float(p["x"]), float(p["y"])])
    return out


def _ellipse_from_legacy_points(points: List[List[float]], rotation: Optional[float]) -> Dict[str, float]:
    if len(points) >= 4:
        # CVAT flat representation decoded as 2 points: (cx, cy), (rx, ry)
        return ellipse_from_points(points[0][0], points[0][1], points[1][0], points[1][1],
                                   rotation or 0.0)
    if len(points) == 2:
        return ellipse_from_points(points[0][0], points[0][1], points[1][0], points[1][1],
                                   rotation or 0.0)
    return {}


def _to_int_or_none(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # int(inf) raises OverflowError; int(nan) ValueError.
        return None


def _to_float_or_none(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _finite_pt(pt: Any) -> Optional[List[float]]:
    try:
        x, y = float(pt[0]), float(pt[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if isinstance(pt[0], bool) or isinstance(pt[1], bool):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return [x, y]


def _pts_aabb(points: Any) -> Optional[List[float]]:
    pts = [p for p in (_finite_pt(p) for p in (points or [])) if p is not None]
    if not pts:
        return None
    return [min(p[0] for p in pts), min(p[1] for p in pts),
            max(p[0] for p in pts), max(p[1] for p in pts)]


def geometry_aabb(obj: "AnnotationObject") -> Optional[List[float]]:
    """Axis-aligned bounds of the object's own geometry, IGNORING the
    derived ``bbox`` field.

    get_bbox() prefers the stored bbox field, so a stale field (tracking
    moved the AABB seed but not the shape) masks where the geometry
    really is. Anything computing a translation delta or re-syncing the
    derived field must measure the geometry itself.
    """
    t = getattr(obj, 'type', None)
    if t == "ellipse" and getattr(obj, 'ellipse', None):
        try:
            return ellipse_bbox(
                float(obj.ellipse.get("cx", 0.0)), float(obj.ellipse.get("cy", 0.0)),
                float(obj.ellipse.get("rx", 0.0)), float(obj.ellipse.get("ry", 0.0)),
                float(obj.ellipse.get("rotation", 0.0) or 0.0))
        except (TypeError, ValueError):
            return None
    if t == "cuboid":
        aabb = _pts_aabb(getattr(obj, 'points', None))
        if aabb is not None:
            return aabb
        cuboid = getattr(obj, 'cuboid', None) or {}
        for key in ("points", "corners_2d", "points2d"):
            aabb = _pts_aabb(cuboid.get(key))
            if aabb is not None:
                return aabb
        corners = cuboid3d_corners(cuboid)
        aabb = _pts_aabb(corners)
        if aabb is not None:
            return aabb
        loc = cuboid_center(cuboid)
        dims = cuboid_dimensions(cuboid)
        if loc and dims and all(math.isfinite(v) and v > 0 for v in dims):
            return [loc[0] - dims[0] / 2, loc[1] - dims[2] / 2,
                    loc[0] + dims[0] / 2, loc[1] + dims[2] / 2]
        return None
    if t == "keypoint" or (getattr(obj, 'keypoints', None) and not getattr(obj, 'points', None)):
        kpts = getattr(obj, 'keypoints', None) or []
        visible = [p for p in kpts if isinstance(p, dict) and (p.get('v', 2) or 0) > 0]
        chosen = visible if visible else [p for p in kpts if isinstance(p, dict)]
        pts = []
        for p in chosen:
            pt = _finite_pt([p.get('x'), p.get('y')])
            if pt is not None:
                pts.append(pt)
        if pts:
            return _pts_aabb(pts)
    aabb = _pts_aabb(getattr(obj, 'points', None))
    if aabb is not None:
        return aabb
    if t == "obb" and getattr(obj, 'obb', None):
        aabb = _pts_aabb(obj.obb.get("corners"))
        if aabb is not None:
            return aabb
        try:
            cx, cy = float(obj.obb["cx"]), float(obj.obb["cy"])
            w, h = abs(float(obj.obb["w"])), abs(float(obj.obb["h"]))
            return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        except (KeyError, TypeError, ValueError):
            return None
    bbox = getattr(obj, 'bbox', None)
    if bbox and len(bbox) == 4:
        try:
            vals = [float(v) for v in bbox]
        except (TypeError, ValueError):
            return None
        if all(math.isfinite(v) for v in vals):
            return [min(vals[0], vals[2]), min(vals[1], vals[3]),
                    max(vals[0], vals[2]), max(vals[1], vals[3])]
    return None


def _translate_points_in_place(points: Any, dx: float, dy: float,
                               _seen: Optional[set] = None) -> None:
    if not isinstance(points, list):
        return
    if _seen is not None:
        if id(points) in _seen:
            return
        _seen.add(id(points))
    for i, pt in enumerate(points):
        parsed = _finite_pt(pt) if isinstance(pt, (list, tuple)) else None
        if parsed is not None:
            points[i] = [parsed[0] + dx, parsed[1] + dy]


def translate_object_geometry(obj: "AnnotationObject", dx: float, dy: float) -> None:
    """Rigidly translate every coordinate of an object by (dx, dy).

    Tracking moves an object's AABB seed; the shape itself must follow or
    rendering/export keep drawing it at the old place while get_bbox()
    (which prefers the derived bbox field) claims it moved. The derived
    ``bbox`` field is NOT touched here except for bbox objects (where it
    is the geometry): callers re-sync it from geometry_aabb() after.
    """
    if dx == 0 and dy == 0:
        return
    seen: set = set()
    t = getattr(obj, 'type', None)

    if t == "bbox" and getattr(obj, 'bbox', None) and len(obj.bbox) == 4:
        obj.bbox = [float(obj.bbox[0]) + dx, float(obj.bbox[1]) + dy,
                    float(obj.bbox[2]) + dx, float(obj.bbox[3]) + dy]

    # Ellipse legacy points: [(cx, cy), (rx, ry)] - only the center moves;
    # the second pair is radii, not a point. A longer points list is a
    # sampled outline and translates whole.
    ellipse_legacy_points = (
        t == "ellipse" and isinstance(getattr(obj, 'points', None), list)
        and len(obj.points) == 2 and getattr(obj, 'ellipse', None))
    if ellipse_legacy_points:
        center = _finite_pt(obj.points[0])
        if center is not None:
            obj.points = [[center[0] + dx, center[1] + dy], obj.points[1]]
        seen.add(id(obj.points))
    else:
        _translate_points_in_place(getattr(obj, 'points', None), dx, dy, seen)

    for hole in getattr(obj, 'holes', None) or []:
        _translate_points_in_place(hole, dx, dy, seen)

    # Keypoints move including v=0 (occluded/absent) points: their stored
    # position is still part of the pose and must stay registered with it.
    for kp in getattr(obj, 'keypoints', None) or []:
        if isinstance(kp, dict):
            for key, delta in (('x', dx), ('y', dy)):
                val = kp.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool) \
                        and math.isfinite(float(val)):
                    kp[key] = float(val) + delta

    if getattr(obj, 'ellipse', None) and isinstance(obj.ellipse, dict):
        for key, delta in (('cx', dx), ('cy', dy), ('x', dx), ('y', dy)):
            val = obj.ellipse.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) \
                    and math.isfinite(float(val)):
                obj.ellipse[key] = float(val) + delta

    if getattr(obj, 'obb', None) and isinstance(obj.obb, dict):
        for key in ("corners", "polygon", "semantic_polygon", "orientation_axis"):
            _translate_points_in_place(obj.obb.get(key), dx, dy, seen)
        for key, delta in (('cx', dx), ('cy', dy)):
            val = obj.obb.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) \
                    and math.isfinite(float(val)):
                obj.obb[key] = float(val) + delta

    if getattr(obj, 'cuboid', None) and isinstance(obj.cuboid, dict):
        for key in ("points", "corners_2d", "points2d"):
            _translate_points_in_place(obj.cuboid.get(key), dx, dy, seen)
        # center/location are aliases for one center: move each stored
        # representation exactly once (a shared list object must not be
        # shifted twice; distinct copies both end up shifted, agreeing).
        moved_lists: set = set()
        for key in ("center", "location"):
            val = obj.cuboid.get(key)
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                if id(val) in moved_lists:
                    continue
                moved_lists.add(id(val))
                xy = _finite_pt([val[0], val[1]])
                if xy is None:
                    continue
                new_val = [xy[0] + dx, xy[1] + dy] + list(val[2:])
                obj.cuboid[key] = new_val
                moved_lists.add(id(new_val))
            elif isinstance(val, dict):
                for axis, delta in (('x', dx), ('y', dy)):
                    axis_val = val.get(axis)
                    if isinstance(axis_val, (int, float)) \
                            and not isinstance(axis_val, bool) \
                            and math.isfinite(float(axis_val)):
                        val[axis] = float(axis_val) + delta


def _map_points_in_place(points, fn, _seen=None):
    if not isinstance(points, list):
        return
    if _seen is not None:
        if id(points) in _seen:
            return
        _seen.add(id(points))
    for i, pt in enumerate(points):
        parsed = _finite_pt(pt) if isinstance(pt, (list, tuple)) else None
        if parsed is not None:
            points[i] = fn(parsed[0], parsed[1])


def affine_object_geometry(obj, src_aabb, dst_aabb) -> None:
    """Map geometry from src AABB to dst AABB (center + size follow).

    Tracking commands carry the object's new AABB; when the tracked
    box also changes size, a rigid translation would leave the shape
    at the old size inside a new box.  Positive per-axis scales keep
    simple rings simple.  The derived bbox field is left to callers
    (except bbox objects, where it is the geometry)."""
    if not src_aabb or not dst_aabb:
        return
    sx1, sy1, sx2, sy2 = (float(v) for v in src_aabb)
    dx1, dy1, dx2, dy2 = (float(v) for v in dst_aabb)
    sw, sh = sx2 - sx1, sy2 - sy1
    if sw <= 0 or sh <= 0 or dx2 - dx1 <= 0 or dy2 - dy1 <= 0:
        translate_object_geometry(obj, dx1 - sx1, dy1 - sy1)
        return
    scale_x = (dx2 - dx1) / sw
    scale_y = (dy2 - dy1) / sh
    if scale_x == 1.0 and scale_y == 1.0:
        translate_object_geometry(obj, dx1 - sx1, dy1 - sy1)
        return

    def fn(x, y):
        return [dx1 + (x - sx1) * scale_x, dy1 + (y - sy1) * scale_y]

    seen = set()
    t = getattr(obj, 'type', None)
    if t == "bbox" and getattr(obj, 'bbox', None) and len(obj.bbox) == 4:
        obj.bbox = [dx1, dy1, dx2, dy2]
    ellipse_legacy = (
        t == "ellipse" and isinstance(getattr(obj, 'points', None), list)
        and len(obj.points) == 2 and getattr(obj, 'ellipse', None))
    if ellipse_legacy:
        center = _finite_pt(obj.points[0])
        radii = _finite_pt(obj.points[1])
        if center is not None and radii is not None:
            obj.points = [fn(center[0], center[1]),
                          [radii[0] * scale_x, radii[1] * scale_y]]
        seen.add(id(obj.points))
    else:
        _map_points_in_place(getattr(obj, 'points', None), fn, seen)
    for hole in getattr(obj, 'holes', None) or []:
        _map_points_in_place(hole, fn, seen)
    for kp in getattr(obj, 'keypoints', None) or []:
        if isinstance(kp, dict):
            pt = _finite_pt([kp.get('x'), kp.get('y')])
            if pt is not None:
                kp['x'], kp['y'] = fn(pt[0], pt[1])
    if getattr(obj, 'ellipse', None) and isinstance(obj.ellipse, dict):
        e = obj.ellipse
        cx = e.get('cx', e.get('x'))
        cy = e.get('cy', e.get('y'))
        pt = _finite_pt([cx, cy])
        if pt is not None:
            ncx, ncy = fn(pt[0], pt[1])
            if 'cx' in e or 'x' not in e:
                e['cx'] = ncx
            if 'x' in e:
                e['x'] = ncx
            if 'cy' in e or 'y' not in e:
                e['cy'] = ncy
            if 'y' in e:
                e['y'] = ncy
        for key, scale in (('rx', scale_x), ('width', scale_x),
                           ('ry', scale_y), ('height', scale_y)):
            val = e.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) \
                    and math.isfinite(float(val)):
                e[key] = float(val) * scale
    if getattr(obj, 'obb', None) and isinstance(obj.obb, dict):
        for key in ("corners", "polygon", "semantic_polygon",
                    "orientation_axis"):
            _map_points_in_place(obj.obb.get(key), fn, seen)
        pt = _finite_pt([obj.obb.get('cx'), obj.obb.get('cy')])
        if pt is not None:
            obj.obb['cx'], obj.obb['cy'] = fn(pt[0], pt[1])
        # w/h are along the rotated axes; scale by the mean axis
        # scale as the least-wrong scalar (corners are exact).
        mean_scale = (scale_x + scale_y) / 2.0
        for key in ('w', 'h'):
            val = obj.obb.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) \
                    and math.isfinite(float(val)):
                obj.obb[key] = float(val) * mean_scale
    if getattr(obj, 'cuboid', None) and isinstance(obj.cuboid, dict):
        for key in ("points", "corners_2d", "points2d"):
            _map_points_in_place(obj.cuboid.get(key), fn, seen)
        moved = set()
        for key in ("center", "location"):
            val = obj.cuboid.get(key)
            if isinstance(val, (list, tuple)) and len(val) >= 2 \
                    and id(val) not in moved:
                moved.add(id(val))
                pt = _finite_pt([val[0], val[1]])
                if pt is not None:
                    new_val = fn(pt[0], pt[1]) + list(val[2:])
                    obj.cuboid[key] = new_val
                    moved.add(id(new_val))
            elif isinstance(val, dict):
                pt = _finite_pt([val.get('x'), val.get('y')])
                if pt is not None:
                    val['x'], val['y'] = fn(pt[0], pt[1])



class AnnotationData:
    def __init__(self, version: int = 1, objects: Optional[List[AnnotationObject]] = None,
                 classifications: Optional[List[str]] = None, is_ambiguous: bool = False,
                 frame_attributes: Optional[Dict[str, Any]] = None):
        self.version = version
        self.objects = objects if objects is not None else []
        self.classifications = classifications if classifications is not None else []
        self.is_ambiguous = is_ambiguous
        self.frame_attributes = normalize_attributes(frame_attributes)
        self.sanitize_classifications()

    def sanitize_classifications(self) -> None:
        cleaned = []
        for cls in self.classifications:
            if isinstance(cls, str):
                c = cls.strip()
                if c and c not in cleaned:
                    cleaned.append(c)
        self.classifications = cleaned

    def assign_z_orders(self) -> None:
        """Ensure every object has a stable z_order (CVAT semantics)."""
        next_order = 0
        for obj in self.objects:
            if obj.z_order is not None:
                next_order = max(next_order, obj.z_order + 1)
        for obj in self.objects:
            if obj.z_order is None:
                obj.z_order = next_order
                next_order += 1

    def sorted_objects(self) -> List[AnnotationObject]:
        return sorted(self.objects, key=lambda o: (o.z_order if o.z_order is not None else 0))

    def validate(self) -> List[Dict[str, Any]]:
        result = []
        for cls in self.classifications or []:
            if not is_valid_class_label(cls):
                result.append({"index": -1, "id": None,
                               "errors": [f"invalid classification label {cls!r}: non-finite numeric labels are not allowed"]})
        # Non-empty object ids are identity within a frame (tracking,
        # interpolation and the bboxes_text projection all key on them):
        # two objects sharing one id make every id-keyed lookup ambiguous.
        # Empty ids are tolerated here (some importers mint them later);
        # the import/restore normalization assigns real ids instead.
        seen_ids: Dict[str, int] = {}
        for idx, obj in enumerate(self.objects):
            oid = str(getattr(obj, 'id', '') or '').strip()
            if oid:
                if oid in seen_ids:
                    result.append({"index": idx, "id": obj.id,
                                   "errors": [f"duplicate object id {oid!r} "
                                              f"(first used by object #{seen_ids[oid]})"]})
                else:
                    seen_ids[oid] = idx
        for idx, obj in enumerate(self.objects):
            errors = obj.validate()
            if errors:
                result.append({"index": idx, "id": obj.id, "errors": errors})
        return result

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'AnnotationData':
        if not data or not isinstance(data, dict):
            return AnnotationData.empty()
        raw_objects = data.get("objects")
        if raw_objects is None:
            raw_objects = []
        if not isinstance(raw_objects, list):
            raise ValueError("Field 'objects' must be a list.")
        raw_cls = data.get("classifications")
        if raw_cls is None:
            raw_cls = []
        if not isinstance(raw_cls, list):
            raise ValueError("Field 'classifications' must be a list.")
        objects = [AnnotationObject.from_dict(obj) for obj in raw_objects if isinstance(obj, dict)]
        return AnnotationData(
            version=data.get("version", 1),
            objects=objects,
            classifications=raw_cls,
            is_ambiguous=bool(data.get("is_ambiguous", False)),
            frame_attributes=data.get("attributes")
        )

    @staticmethod
    def from_json(json_str: str) -> 'AnnotationData':
        if not json_str or json_str.strip() == "":
            return AnnotationData.empty()

        try:
            data = json.loads(json_str)
            return AnnotationData.from_dict(data)
        except (json.JSONDecodeError, TypeError):
            return AnnotationData.empty()

    @staticmethod
    def empty() -> 'AnnotationData':
        return AnnotationData(version=1, objects=[], classifications=[], is_ambiguous=False)

    def to_json(self) -> str:
        self.sanitize_classifications()
        payload = {
            "version": self.version,
            "objects": [obj.to_dict() for obj in self.objects],
            "classifications": self.classifications,
            "is_ambiguous": self.is_ambiguous
        }
        if self.frame_attributes:
            payload["attributes"] = self.frame_attributes
        return json.dumps(payload, allow_nan=False)

    def sanitize_non_finite(self) -> int:
        """Drop objects containing any NaN/Infinity numeric values; returns count dropped."""
        import logging
        kept = []
        dropped = 0
        for obj in self.objects:
            try:
                assert_finite_numbers(obj.to_dict())
                kept.append(obj)
            except (TypeError, ValueError) as exc:
                dropped += 1
                logging.warning(f"Dropping annotation object '{getattr(obj, 'id', '')}' with non-finite value: {exc}")
        self.objects = kept
        return dropped

    def to_dict(self) -> Dict[str, Any]:
        self.sanitize_classifications()
        payload = {
            "version": self.version,
            "objects": [obj.to_dict() for obj in self.objects],
            "classifications": list(self.classifications),
            "is_ambiguous": self.is_ambiguous,
        }
        if self.frame_attributes:
            payload["attributes"] = dict(self.frame_attributes)
        return payload

    def get_bboxes(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "bbox"]

    def get_polygons(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "polygon"]

    def get_polylines(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "polyline"]

    def get_points(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "points"]

    def get_ellipses(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "ellipse"]

    def get_cuboids(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "cuboid"]

    def get_keypoints(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "keypoint"]

    def get_obbs(self) -> List[AnnotationObject]:
        return [obj for obj in self.objects if obj.type == "obb"]

    def get_unique_labels(self) -> set[str]:
        labels = set()
        for obj in self.objects:
            if obj.label and str(obj.label).strip():
                labels.add(str(obj.label).strip())
        for cls in self.classifications:
            if cls and str(cls).strip():
                labels.add(str(cls).strip())
        return labels

    def get_attribute_keys(self) -> set[str]:
        keys = set()
        for obj in self.objects:
            keys.update(obj.attributes.keys())
        return keys


def bbox_to_polygon(bbox: List[float]) -> List[List[float]]:
    """Convert [x1, y1, x2, y2] to [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]"""
    x1, y1, x2, y2 = bbox
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def polygon_to_bbox(polygon: List[List[float]]) -> Optional[List[float]]:
    """Convert [[x, y], ...] to [x1, y1, x2, y2] tight bounding box."""
    if not polygon or len(polygon) < 3:
        return None
    xs = [pt[0] for pt in polygon]
    ys = [pt[1] for pt in polygon]
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def obb_corners_to_bbox(corners: List[List[float]]) -> Optional[List[float]]:
    """Convert 4 corners [[x1, y1], [x2, y2], [x3, y3], [x4, y4]] to tight axis-aligned bbox."""
    if not corners or len(corners) < 4:
        return None
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def obb_to_normalized_yolo(corners: List[List[float]], img_w: float, img_h: float) -> List[float]:
    """Convert pixel corners to 8 normalized floats [x1, y1, x2, y2, x3, y3, x4, y4] in [0, 1]."""
    coords = []
    w = max(float(img_w), 1.0)
    h = max(float(img_h), 1.0)
    for pt in corners[:4]:
        coords.append(round(max(0.0, min(1.0, float(pt[0]) / w)), 6))
        coords.append(round(max(0.0, min(1.0, float(pt[1]) / h)), 6))
    return coords


def normalized_yolo_to_obb(coords: List[float], img_w: float, img_h: float) -> List[List[float]]:
    """Convert 8 normalized floats to pixel corners [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]."""
    if len(coords) < 8:
        return []
    corners = []
    w = float(img_w)
    h = float(img_h)
    for i in range(0, 8, 2):
        corners.append([round(coords[i] * w, 2), round(coords[i + 1] * h, 2)])
    return corners


def simplify_polygon(polygon: List[List[float]], tolerance: float = 2.0, allow_collapse: bool = False) -> List[List[float]]:
    """
    Douglas-Peucker polygon vertex reduction algorithm.
    Preserves polygon shape and area while reducing high-density vertices.
    """
    if not polygon or len(polygon) < 3:
        return [] if allow_collapse else polygon
    try:
        import cv2
        import numpy as np
        pts = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
        approx = cv2.approxPolyDP(pts, epsilon=float(tolerance), closed=True)
        simplified = [[round(float(p[0][0]), 2), round(float(p[0][1]), 2)] for p in approx]
        if len(simplified) >= 3:
            return simplified
        if allow_collapse:
            return []
    except Exception:
        pass
    return [] if allow_collapse else polygon


def join_polygon_with_holes(polygon: List[List[float]], holes: Optional[List[List[List[float]]]] = None) -> List[List[float]]:
    """
    Connect an outer polygon boundary with interior holes using keyhole seam cuts.
    Produces a single continuous polygon that preserves internal hollow regions when filled.
    """
    if not holes or not polygon:
        return polygon

    current_poly = [list(pt) for pt in polygon]
    for hole in holes:
        if not hole or len(hole) < 3:
            continue
        # Find closest pair of vertices (outer vertex, hole vertex)
        best_dist = float('inf')
        best_p_idx = 0
        best_h_idx = 0
        for p_idx, p in enumerate(current_poly):
            for h_idx, h in enumerate(hole):
                dist = (p[0] - h[0]) ** 2 + (p[1] - h[1]) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_p_idx = p_idx
                    best_h_idx = h_idx

        # Order the hole starting from best_h_idx, wrapping around back to best_h_idx
        ordered_hole = [hole[(best_h_idx + k) % len(hole)] for k in range(len(hole))]
        ordered_hole.append(hole[best_h_idx])  # bridge back to seam entry

        # Insert seam cut into current_poly:
        # up to best_p_idx, into hole, and return to best_p_idx
        new_poly = (
            current_poly[:best_p_idx + 1]
            + ordered_hole
            + [current_poly[best_p_idx]]
            + current_poly[best_p_idx + 1:]
        )
        current_poly = new_poly

    return current_poly


def simplify_polygon_with_holes(
    polygon: List[List[float]],
    holes: Optional[List[List[List[float]]]] = None,
    tolerance: float = 2.0
) -> tuple[List[List[float]], List[List[List[float]]]]:
    """
    Simplifies both the exterior ring and interior hole rings using Douglas-Peucker.
    """
    simplified_poly = simplify_polygon(polygon, tolerance=tolerance, allow_collapse=False)
    simplified_holes = []
    if holes:
        for h in holes:
            sh = simplify_polygon(h, tolerance=tolerance, allow_collapse=True)
            if len(sh) >= 3:
                simplified_holes.append(sh)
    return simplified_poly, simplified_holes


def mask_to_polygon_and_holes(
    mask_np: Any,
    epsilon_factor: float = 0.004,
    min_hole_area: float = 4.0
) -> tuple[List[List[float]], List[List[List[float]]]]:
    """
    Hierarchy-aware contour extraction using cv2.RETR_CCOMP to preserve internal holes.
    Returns:
        (polygon, holes):
            polygon: [[x, y], ...] exterior ring coordinates.
            holes: [[[x, y], ...], ...] list of interior hole rings.
    """
    if mask_np is None:
        return [], []
    import cv2
    import numpy as np

    mask_u8 = (mask_np > 0).astype(np.uint8) if isinstance(mask_np, np.ndarray) else np.array(mask_np, dtype=np.uint8)
    if mask_u8.size == 0 or not np.any(mask_u8):
        return [], []

    cnts, hier = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts or hier is None:
        return [], []

    hier = hier[0]
    external_indices = [i for i in range(len(cnts)) if hier[i][3] == -1]
    if not external_indices:
        return [], []

    best_idx = max(external_indices, key=lambda idx: cv2.contourArea(cnts[idx]))
    c = cnts[best_idx]
    eps = epsilon_factor * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, max(eps, 0.5), True)
    polygon = approx.reshape(-1, 2).tolist() if len(approx) >= 3 else []
    if not polygon:
        return [], []

    holes = []
    child_idx = hier[best_idx][2]
    while child_idx != -1:
        hole_c = cnts[child_idx]
        if cv2.contourArea(hole_c) >= min_hole_area:
            eps_h = epsilon_factor * cv2.arcLength(hole_c, True)
            approx_h = cv2.approxPolyDP(hole_c, max(eps_h, 0.5), True)
            if len(approx_h) >= 3:
                holes.append(approx_h.reshape(-1, 2).tolist())
        child_idx = hier[child_idx][0]

    return polygon, holes
