"""Shared annotation-object interpolation core.

Every interpolation entry point (manual bbox interpolation, pose keypoint
interpolation, CVAT-style track-gap filling, and the agent-hub tools) goes
through :func:`interpolate_object` so geometry handling cannot drift
between implementations again.

Contract
--------
``interpolate_object(obj1, obj2, t) -> (obj_or_None, warnings)``

* ``obj1`` / ``obj2`` are annotation object dicts (or ``AnnotationObject``).
* ``t`` is the position between the keyframes, ``0 <= t <= 1``.
* The result is a plain object dict whose geometry mirrors (``bbox``,
  ``points``/``polygon``, ``obb.corners``, ``angle_deg``, cuboid aliases,
  ...) are all rebuilt from the interpolated geometry.  A result never
  pairs frozen geometry with a moving ``bbox``: ``bbox`` is always the
  bounds of the result geometry (for ``bbox`` objects it *is* the
  geometry), and stale derived fields are dropped or resynced.
* ``warnings`` is a list of human-readable English strings describing
  every degradation, conversion, resampling, unmatched part, or skip.
  Messages are ``t``-independent so callers can aggregate/dedupe them
  across the frames of one operation.
* ``None`` is returned (with a warning) only when the object must be
  skipped entirely: ``mask``/``tag`` tracks and endpoints carrying no
  usable geometry at all.

Discrete fields (label, occluded, outside, attributes, z_order, group,
source, track_id, unknown metadata) switch at the midpoint; numeric
``score`` is lerped.  Cross-type pairs interpolate in the richer common
representation when one exists (bbox<->polygon/obb/ellipse,
obb<->polygon, ellipse<->polygon, ...); otherwise the nearer endpoint
shape is kept whole and switches at the midpoint, with a warning.
"""

import copy
import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annotation_model import (
    AnnotationData,
    AnnotationObject,
    bbox_to_polygon,
    cuboid3d_corners,
    cuboid_center,
    cuboid_dimensions,
    cuboid_rotation_y,
    ellipse_bbox,
    ellipse_to_polygon,
    normalize_holes,
    normalize_object_type,
    _ring_self_intersects,
    _segments_cross,
)

__all__ = [
    "interpolate_object",
    "aggregate_warnings",
    "merge_response_warnings",
    "coerce_object_dict",
    "plan_track_gap_updates",
    "pair_pose_objects",
    "MAX_TRACK_GAP",
    "MAX_MANUAL_GAP",
]

MAX_TRACK_GAP = 200
# Hard cap for explicitly requested manual/pose interpolation ranges:
# beyond this a single request would build an unbounded update batch.
MAX_MANUAL_GAP = 2000
_WARNING_CAP = 50

_GEOMETRY_KEYS = {
    "bbox", "points", "polygon", "holes", "obb", "angle_deg", "ellipse",
    "cuboid", "keypoints", "rotation", "point_count",
    "x1", "y1", "x2", "y2", "mask", "rle", "segmentation",
}
# Derived OBB metadata that describes the endpoint mask/axis, not the
# interpolated box: carrying it over would be stale, so it is dropped.
_OBB_STALE_KEYS = {
    "semantic_polygon", "mask_area", "orientation_axis", "polygon",
    "points", "bbox", "x", "y", "width", "height", "angle", "rotation",
}
_ELLIPSE_ALIAS_KEYS = {"x", "y", "width", "height", "rotation_deg"}
_CUBOID_KNOWN_KEYS = {
    "center", "location", "dimensions", "scale", "size", "rotation_y",
    "rotation", "points", "corners_2d", "points2d", "coordinate_system",
}
# KITTI import mirrors cuboid params into attributes; keep them in sync
# (or drop them) so exporters never read a stale location/size.
_CUBOID_ATTR_KEYS = {"dimensions_hwl", "location_xyz", "rotation_y"}


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _r2(value: float) -> float:
    return round(float(value), 2)


def _r6(value: float) -> float:
    return round(float(value), 6)


def _pt(raw: Any) -> Optional[List[float]]:
    if isinstance(raw, dict):
        x, y = _num(raw.get("x")), _num(raw.get("y"))
    elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
        x, y = _num(raw[0]), _num(raw[1])
    else:
        return None
    if x is None or y is None:
        return None
    return [x, y]


def _pts(raw: Any) -> Optional[List[List[float]]]:
    """Parse a point list (pair list, {x,y} list, or flat CVAT list)."""
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    if all(_num(v) is not None for v in raw):
        if len(raw) % 2:
            return None
        return [[float(raw[i]), float(raw[i + 1])]
                for i in range(0, len(raw), 2)]
    out = []
    for item in raw:
        point = _pt(item)
        if point is None:
            return None
        out.append(point)
    return out or None


def _bounds(points: Sequence[Sequence[float]]) -> List[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [_r2(min(xs)), _r2(min(ys)), _r2(max(xs)), _r2(max(ys))]


def _centroid(points: Sequence[Sequence[float]]) -> List[float]:
    return [sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points)]


def _dist2(a: Sequence[float], b: Sequence[float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _wrap_delta(delta: float, period: float) -> float:
    """Shortest signed arc for ``delta`` modulo ``period``."""
    return (delta + period / 2.0) % period - period / 2.0


def aggregate_warnings(*warning_lists: Sequence[str],
                       cap: int = _WARNING_CAP) -> List[str]:
    """Dedupe warnings preserving order; cap with an explicit summary."""
    seen = set()
    out: List[str] = []
    for warnings in warning_lists:
        for warning in warnings or []:
            text = str(warning)
            if text and text not in seen:
                seen.add(text)
                out.append(text)
    if len(out) > cap:
        extra = len(out) - cap
        out = out[:cap] + [
            f"... and {extra} more interpolation warning(s) not shown."]
    return out


def merge_response_warnings(response: Dict[str, Any],
                            interp_warnings: Sequence[str]) -> Dict[str, Any]:
    """Merge interpolation warnings into a response dict's ``warnings``."""
    merged = aggregate_warnings(response.get("warnings") or [],
                                  list(interp_warnings or []))
    if merged:
        response["warnings"] = merged
    return response


# ---------------------------------------------------------------------------
# Endpoint canonicalization
# ---------------------------------------------------------------------------

def coerce_object_dict(raw: Any, default_id: str = "",
                       default_label: str = "") -> Optional[Dict[str, Any]]:
    """Coerce an endpoint payload into an annotation object dict.

    Accepts a full object dict, the manual-interpolation ``{x1, y1, x2,
    y2, label, ...}`` shape, or ``{"bbox": [x1, y1, x2, y2]}``.  Returns
    ``None`` when the payload is not an object dict at all.
    """
    if isinstance(raw, AnnotationObject):
        return raw.to_dict()
    if not isinstance(raw, dict):
        return None
    obj = copy.deepcopy(raw)
    if obj.get("bbox") is None and all(
            _num(obj.get(k)) is not None for k in ("x1", "y1", "x2", "y2")):
        obj["bbox"] = [float(obj["x1"]), float(obj["y1"]),
                       float(obj["x2"]), float(obj["y2"])]
    for key in ("x1", "y1", "x2", "y2"):
        obj.pop(key, None)
    if not obj.get("id") and default_id:
        obj["id"] = default_id
    if not obj.get("label") and default_label:
        obj["label"] = default_label
    obj["type"] = normalize_object_type(obj.get("type"))
    if isinstance(obj.get("label"), str):
        obj["label"] = obj["label"].strip()
    return obj


def _canonical(raw: Any) -> Dict[str, Any]:
    obj = coerce_object_dict(raw)
    return obj if obj is not None else {"type": "bbox", "label": ""}


def _model_dict(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Geometry view normalized by the annotation model (legacy ellipse
    points, cuboid aliases, ...).  Falls back to the raw dict when the
    model cannot construct the object; extraction below is guarded."""
    try:
        return AnnotationObject.from_dict(copy.deepcopy(obj)).to_dict()
    except Exception:
        return copy.deepcopy(obj)


def _obj_points(obj: Dict[str, Any]) -> Optional[List[List[float]]]:
    """The object's point list; a short stale mirror must not shadow the
    real ring (polygon mirror wins ties for polygons, as in the model)."""
    candidates = []
    for key in ("points", "polygon"):
        parsed = _pts(obj.get(key))
        if parsed:
            candidates.append((key, parsed))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0][1]
    (k1, p1), (k2, p2) = candidates
    if len(p1) != len(p2):
        return p1 if len(p1) > len(p2) else p2
    if obj.get("type") == "polygon":
        return p2 if k2 == "polygon" else p1
    return p1


def _obj_bbox(obj: Dict[str, Any]) -> Optional[List[float]]:
    raw = obj.get("bbox")
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        values = [_num(v) for v in raw]
        if all(v is not None for v in values):
            x1, y1, x2, y2 = values
            return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    points = _obj_points(obj)
    if points:
        return _bounds(points)
    keypoints = _obj_keypoints(obj)
    if keypoints:
        return _bounds([[k["x"], k["y"]] for k in keypoints])
    ellipse = _ellipse_params(obj)
    if ellipse:
        return ellipse_bbox(ellipse["cx"], ellipse["cy"], ellipse["rx"],
                            ellipse["ry"], ellipse["rotation"])
    return None


def _obj_keypoints(obj: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    raw = obj.get("keypoints")
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    out = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        x, y = _num(item.get("x")), _num(item.get("y"))
        if x is None or y is None:
            return None
        kp = copy.deepcopy(item)
        kp["x"], kp["y"] = x, y
        out.append(kp)
    return out


def _ellipse_params(obj: Dict[str, Any]) -> Optional[Dict[str, float]]:
    raw = obj.get("ellipse")
    if not isinstance(raw, dict):
        return None
    cx = _num(raw.get("cx", raw.get("x")))
    cy = _num(raw.get("cy", raw.get("y")))
    rx = _num(raw.get("rx", raw.get("width")))
    ry = _num(raw.get("ry", raw.get("height")))
    rotation = _num(raw.get("rotation", raw.get("rotation_deg")))
    if rotation is None:
        rotation = _num(obj.get("rotation")) or 0.0
    if None in (cx, cy, rx, ry) or rx == 0 or ry == 0:
        return None
    return {"cx": cx, "cy": cy, "rx": abs(rx), "ry": abs(ry),
            "rotation": rotation}


# ---------------------------------------------------------------------------
# Assignment (points / holes / keypoint matching)
# ---------------------------------------------------------------------------

def _assign(cost: List[List[float]]) -> List[Tuple[int, int]]:
    """Min-cost bipartite matching for a rectangular cost matrix.

    The exact DP runs over subsets of the *smaller* side only, so a
    2x30 (or 30x2) matrix costs 30 * 2**2 states, never 2**30: the
    dimension that drives memory is min(n, m), not max(n, m).
    """
    n = len(cost)
    m = len(cost[0]) if n else 0
    if not n or not m:
        return []
    if min(n, m) <= 12:
        # Iterate the larger side, mask over the smaller side.
        # transposed: iterate columns, mask rows (m >= n).
        transposed = m >= n
        rows = m if transposed else n      # larger side count
        cols = n if transposed else m      # smaller side count
        def cell(r, c):
            return cost[c][r] if transposed else cost[r][c]
        # Layered DP with per-layer parent history: a single shared
        # parent array would be overwritten by later layers and the
        # reconstructed chain could reuse a larger-side item.
        dp = {0: 0.0}
        history = []
        for r in range(rows):
            nxt_dp = dict(dp)
            layer_parent = {}
            for mask, value in dp.items():
                for c in range(cols):
                    if mask & (1 << c):
                        continue
                    nxt = mask | (1 << c)
                    cand = value + cell(r, c)
                    if cand < nxt_dp.get(nxt, math.inf):
                        nxt_dp[nxt] = cand
                        layer_parent[nxt] = (mask, c)
            history.append(layer_parent)
            dp = nxt_dp
        pairs = []
        mask = (1 << cols) - 1
        for r in range(rows - 1, -1, -1):
            step = history[r].get(mask)
            if step is None:
                continue
            prev, c = step
            pairs.append((c, r) if transposed else (r, c))
            mask = prev
            if not mask:
                break
        return sorted(pairs)
    # Greedy for large sets: cheapest pair first.
    order = sorted((cost[i][j], i, j) for i in range(n) for j in range(m))
    used_rows, used_cols, pairs = set(), set(), []
    for _c, i, j in order:
        if i not in used_rows and j not in used_cols:
            used_rows.add(i)
            used_cols.add(j)
            pairs.append((i, j))
            if len(pairs) == min(n, m):
                break
    return sorted(pairs)


def _match_points(p1: List[List[float]], p2: List[List[float]]
                  ) -> List[Tuple[int, int]]:
    return _assign([[_dist2(a, b) for b in p2] for a in p1])


# ---------------------------------------------------------------------------
# Ring / polyline resampling and alignment
# ---------------------------------------------------------------------------

def _clean_ring(ring: List[List[float]]) -> List[List[float]]:
    cleaned: List[List[float]] = []
    for point in ring:
        if not cleaned or point != cleaned[-1]:
            cleaned.append(list(point))
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _signed_area2(ring: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for i in range(len(ring)):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % len(ring)]
        total += x1 * y2 - x2 * y1
    return total


def _resample(points: List[List[float]], count: int,
              closed: bool) -> List[List[float]]:
    """Arc-length resampling to ``count`` points (endpoints preserved
    for open polylines; the closing segment counts for rings)."""
    if count <= 0:
        return []
    if len(points) == count:
        return [list(p) for p in points]
    segments = []
    total = 0.0
    limit = len(points) if closed else len(points) - 1
    for i in range(limit):
        a, b = points[i], points[(i + 1) % len(points)]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        segments.append((a, b, length))
        total += length
    if total <= 0:
        return [list(points[0]) for _ in range(count)]
    out = []
    seg_index = 0
    seg_start = 0.0
    for k in range(count):
        if closed:
            target = total * k / count
        else:
            target = total * k / (count - 1) if count > 1 else 0.0
        while seg_index < len(segments) - 1 and \
                seg_start + segments[seg_index][2] < target:
            seg_start += segments[seg_index][2]
            seg_index += 1
        a, b, length = segments[seg_index]
        frac = 0.0 if length <= 0 else min(
            1.0, max(0.0, (target - seg_start) / length))
        out.append([_lerp(a[0], b[0], frac), _lerp(a[1], b[1], frac)])
    if not closed and count > 1:
        out[0] = list(points[0])
        out[-1] = list(points[-1])
    return out


@lru_cache(maxsize=256)
def _aligned_rings(r1: Tuple[Tuple[float, float], ...],
                   r2: Tuple[Tuple[float, float], ...]
                   ) -> Tuple[Tuple[Tuple[float, float], ...],
                              Tuple[Tuple[float, float], ...], bool]:
    """Align two rings: winding, arc-length resample on count mismatch,
    and rotation offset minimizing total squared vertex travel.

    Cached: entry points call this once per intermediate frame with the
    same endpoints."""
    ring1 = _clean_ring([list(p) for p in r1])
    ring2 = _clean_ring([list(p) for p in r2])
    area1, area2 = _signed_area2(ring1), _signed_area2(ring2)
    if area1 and area2 and (area1 > 0) != (area2 > 0):
        ring2 = [ring2[0]] + list(reversed(ring2[1:]))
    resampled = len(ring1) != len(ring2)
    if resampled:
        count = max(len(ring1), len(ring2))
        ring1 = _resample(ring1, count, closed=True)
        ring2 = _resample(ring2, count, closed=True)
    n = len(ring1)
    if n == 0:
        return ((), (), resampled)

    def cost(offset: int) -> float:
        return sum(_dist2(ring1[i], ring2[(i + offset) % n])
                   for i in range(n))

    if n <= 200:
        offsets = range(n)
    else:
        # Candidate offsets only: identity, nearest matches for ring1[0],
        # and the farthest-from-centroid anchor match.
        candidates = {0}
        nearest = sorted(range(n), key=lambda j: _dist2(ring1[0], ring2[j]))
        candidates.update(nearest[:8])
        c1, c2 = _centroid(ring1), _centroid(ring2)
        anchor1 = max(range(n), key=lambda i: _dist2(ring1[i], c1))
        anchor2 = max(range(n), key=lambda j: _dist2(ring2[j], c2))
        candidates.add((anchor2 - anchor1) % n)
        offsets = sorted(candidates)
    best = min(offsets, key=cost)
    aligned2 = [ring2[(i + best) % n] for i in range(n)]
    return (tuple(tuple(p) for p in ring1),
            tuple(tuple(p) for p in aligned2), resampled)


def _ring_lerp(r1: List[List[float]], r2: List[List[float]], t: float
               ) -> Tuple[List[List[float]], bool]:
    a1, a2, resampled = _aligned_rings(
        tuple(tuple(p) for p in r1), tuple(tuple(p) for p in r2))
    ring = [[_r2(_lerp(p[0], q[0], t)), _r2(_lerp(p[1], q[1], t))]
            for p, q in zip(a1, a2)]
    return ring, resampled


@lru_cache(maxsize=512)
def _ring_is_valid_cached(ring_key: Tuple[Tuple[float, float], ...]) -> bool:
    ring = [list(p) for p in ring_key]
    cleaned = _clean_ring(ring)
    if len(cleaned) < 3:
        return False
    bounds = _bounds(cleaned)
    diag2 = (bounds[2] - bounds[0]) ** 2 + (bounds[3] - bounds[1]) ** 2
    if abs(_signed_area2(cleaned)) <= 1e-9 * max(1.0, diag2):
        return False
    return not _ring_self_intersects([tuple(p) for p in cleaned])


def _ring_is_valid(ring: List[List[float]]) -> bool:
    """Cached ring validity: interpolation re-checks the same endpoint
    rings for every intermediate frame."""
    try:
        key = tuple((float(p[0]), float(p[1])) for p in ring)
    except (TypeError, ValueError, IndexError):
        return False
    return _ring_is_valid_cached(key)


def _affine_map(points: List[List[float]], src_bounds: List[float],
                dst_bounds: List[float]) -> List[List[float]]:
    """Map points from one bounds box to another (translate + scale).
    Positive scales keep a simple ring simple."""
    src_w = src_bounds[2] - src_bounds[0]
    src_h = src_bounds[3] - src_bounds[1]
    dst_w = dst_bounds[2] - dst_bounds[0]
    dst_h = dst_bounds[3] - dst_bounds[1]
    sx = dst_w / src_w if src_w > 0 else 1.0
    sy = dst_h / src_h if src_h > 0 else 1.0
    return [[_r2(dst_bounds[0] + (p[0] - src_bounds[0]) * sx),
             _r2(dst_bounds[1] + (p[1] - src_bounds[1]) * sy)]
            for p in points]


def _point_in_ring(point: Sequence[float],
                   ring: List[List[float]]) -> bool:
    """Ray casting; boundary counts as inside."""
    x, y = point
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-9 and \
                min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and \
                min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            x_hit = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x_hit > x:
                inside = not inside
    return inside


def _hole_inside_outer(hole: List[List[float]],
                       outer: List[List[float]]) -> bool:
    if not all(_point_in_ring(p, outer) for p in hole):
        return False
    # No hole edge may cross the outer ring, and the hole must not
    # swallow an outer vertex (hole larger than the outer ring).
    for i in range(len(hole)):
        a, b = tuple(hole[i]), tuple(hole[(i + 1) % len(hole)])
        for j in range(len(outer)):
            c, d = tuple(outer[j]), tuple(outer[(j + 1) % len(outer)])
            if _segments_cross(a, b, c, d):
                return False
    return not any(_point_in_ring(p, hole) and
                   not any(p == q for q in hole) for p in outer)


# ---------------------------------------------------------------------------
# Metadata merge
# ---------------------------------------------------------------------------

def _merge_metadata(o1: Dict[str, Any], o2: Dict[str, Any], t: float,
                    warnings: List[str], oid: str) -> Dict[str, Any]:
    nearer, farther = (o1, o2) if t < 0.5 else (o2, o1)
    result: Dict[str, Any] = {}
    skip = _GEOMETRY_KEYS | {"id", "type", "label", "occluded", "outside",
                             "attributes", "score"}
    for key in sorted(set(o1) | set(o2)):
        if key in skip:
            continue
        if key in nearer:
            result[key] = copy.deepcopy(nearer[key])
        # Keys present only on the far side appear at the midpoint.
    label1 = o1.get("label") if isinstance(o1.get("label"), str) else ""
    label2 = o2.get("label") if isinstance(o2.get("label"), str) else ""
    if label1 and label2 and label1 != label2:
        warnings.append(
            f"Object {oid}: label changes '{label1}' -> '{label2}'; "
            "switching at the midpoint frame.")
    result["label"] = (label1 if t < 0.5 else label2) or label1 or label2
    if not result["label"]:
        warnings.append(f"Object {oid}: endpoints have no label.")
    if bool(o1.get("occluded")) != bool(o2.get("occluded")):
        warnings.append(
            f"Object {oid}: occluded flag differs between keyframes; "
            "switching at the midpoint frame.")
    if nearer.get("occluded"):
        result["occluded"] = True
    if nearer.get("outside"):
        result["outside"] = True
    attrs1 = o1.get("attributes") if isinstance(o1.get("attributes"), dict) else {}
    attrs2 = o2.get("attributes") if isinstance(o2.get("attributes"), dict) else {}
    near_attrs = attrs1 if t < 0.5 else attrs2
    attributes = {k: copy.deepcopy(v) for k, v in near_attrs.items()}
    if attributes:
        result["attributes"] = attributes
    score1, score2 = _num(o1.get("score")), _num(o2.get("score"))
    if score1 is not None and score2 is not None:
        result["score"] = _r6(_lerp(score1, score2, t))
    elif nearer.get("score") is not None and _num(nearer.get("score")) is not None:
        result["score"] = nearer["score"]
    return result


# ---------------------------------------------------------------------------
# Geometry extraction per representation
# ---------------------------------------------------------------------------

def _as_bbox(obj: Dict[str, Any]) -> Optional[List[float]]:
    return _obj_bbox(obj)


def _angular_ring(points: List[List[float]]) -> Optional[List[List[float]]]:
    if len(points) < 3:
        return None
    center = _centroid(points)
    ring = sorted(points,
                  key=lambda p: math.atan2(p[1] - center[1],
                                           p[0] - center[0]))
    return ring if abs(_signed_area2(ring)) > 1e-9 else None


def _as_ring(obj: Dict[str, Any]) -> Optional[List[List[float]]]:
    """Outer ring in a polygon representation, or None."""
    obj_type = obj.get("type")
    if obj_type == "polygon":
        points = _obj_points(obj)
        return _clean_ring(points) if points and len(points) >= 3 else None
    if obj_type == "bbox":
        bbox = _obj_bbox(obj)
        return bbox_to_polygon(bbox) if bbox else None
    if obj_type == "obb":
        corners = _obb_corners(obj)
        return corners
    if obj_type == "ellipse":
        params = _ellipse_params(obj)
        return ellipse_to_polygon(params) if params else None
    if obj_type == "polyline":
        points = _obj_points(obj)
        return _clean_ring(points) if points and len(points) >= 3 else None
    if obj_type == "points":
        points = _obj_points(obj)
        return _angular_ring(points) if points else None
    return None


def _obj_holes(obj: Dict[str, Any], warnings: List[str],
               oid: str) -> List[List[List[float]]]:
    if obj.get("type") != "polygon":
        return []
    holes = []
    for raw in normalize_holes(obj.get("holes")) or []:
        ring = _pts(raw)
        if ring and len(_clean_ring(ring)) >= 3:
            holes.append(_clean_ring(ring))
        else:
            warnings.append(
                f"Object {oid}: a malformed hole ring was dropped "
                "during interpolation.")
    return holes


def _obb_corners(obj: Dict[str, Any]) -> Optional[List[List[float]]]:
    points = _obj_points(obj)
    if points and len(points) >= 4:
        return [list(p) for p in points[:4]]
    obb = obj.get("obb") if isinstance(obj.get("obb"), dict) else {}
    corners = _pts(obb.get("corners"))
    if corners and len(corners) >= 4:
        return [list(p) for p in corners[:4]]
    params = _obb_params_from_dict(obj)
    if params:
        return _obb_build_corners(params)
    return None


def _obb_params_from_dict(obj: Dict[str, Any]) -> Optional[Dict[str, float]]:
    obb = obj.get("obb") if isinstance(obj.get("obb"), dict) else {}
    cx, cy = _num(obb.get("cx")), _num(obb.get("cy"))
    w, h = _num(obb.get("w")), _num(obb.get("h"))
    angle = _num(obb.get("angle_deg"))
    if angle is None:
        angle = _num(obj.get("angle_deg"))
    if angle is None:
        angle = _num(obj.get("rotation")) or 0.0
    if None in (cx, cy, w, h) or w == 0 or h == 0:
        return None
    return {"cx": cx, "cy": cy, "w": abs(w), "h": abs(h), "angle": angle}


def _obb_params(obj: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Parametric OBB (cx, cy, w, h, angle_deg).  Corners are the
    rendered truth; the obb dict is a mirror and may be stale."""
    if obj.get("type") == "bbox":
        bbox = _obj_bbox(obj)
        if not bbox:
            return None
        return {"cx": (bbox[0] + bbox[2]) / 2.0,
                "cy": (bbox[1] + bbox[3]) / 2.0,
                "w": abs(bbox[2] - bbox[0]), "h": abs(bbox[3] - bbox[1]),
                "angle": 0.0}
    corners = None
    points = _obj_points(obj)
    if points and len(points) >= 4:
        corners = points[:4]
    else:
        obb = obj.get("obb") if isinstance(obj.get("obb"), dict) else {}
        parsed = _pts(obb.get("corners"))
        if parsed and len(parsed) >= 4:
            corners = parsed[:4]
    if corners:
        p0, p1, p2, p3 = corners
        e0 = [p1[0] - p0[0], p1[1] - p0[1]]
        e1 = [p2[0] - p1[0], p2[1] - p1[1]]
        if e0[0] * e1[1] - e0[1] * e1[0] < 0:
            # Reversed winding: canonical corner order has positive
            # cross product (see buildObbCorners in the frontend).
            p1, p3 = p3, p1
            e0 = [p1[0] - p0[0], p1[1] - p0[1]]
        w = math.hypot(e0[0], e0[1])
        h = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
        if w <= 0 or h <= 0:
            return _obb_params_from_dict(obj)
        center = _centroid([p0, p1, p2, p3])
        return {"cx": center[0], "cy": center[1], "w": w, "h": h,
                "angle": math.degrees(math.atan2(e0[1], e0[0]))}
    return _obb_params_from_dict(obj)


def _obb_build_corners(params: Dict[str, float]) -> List[List[float]]:
    rad = math.radians(params["angle"])
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    hw, hh = params["w"] / 2.0, params["h"] / 2.0
    cx, cy = params["cx"], params["cy"]
    return [[_r2(cx + sx * hw * ux + sy * hh * vx),
             _r2(cy + sx * hw * uy + sy * hh * vy)]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _as_ellipse(obj: Dict[str, Any]) -> Optional[Dict[str, float]]:
    if obj.get("type") == "ellipse":
        return _ellipse_params(obj)
    if obj.get("type") == "bbox":
        bbox = _obj_bbox(obj)
        if not bbox or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None
        return {"cx": (bbox[0] + bbox[2]) / 2.0,
                "cy": (bbox[1] + bbox[3]) / 2.0,
                "rx": (bbox[2] - bbox[0]) / 2.0,
                "ry": (bbox[3] - bbox[1]) / 2.0, "rotation": 0.0}
    return None


# ---------------------------------------------------------------------------
# Per-type geometry interpolation
# ---------------------------------------------------------------------------

def _interp_bbox(o1, o2, t, warnings, oid):
    b1, b2 = _as_bbox(o1), _as_bbox(o2)
    if not b1 or not b2:
        return None
    return {"bbox": [_r2(_lerp(b1[i], b2[i], t)) for i in range(4)]}


def _interp_holes(holes1, holes2, outer1, outer2, outer_result, t,
                  warnings, oid):
    if not holes1 and not holes2:
        return []
    if len(holes1) != len(holes2):
        warnings.append(
            f"Object {oid}: hole count changes {len(holes1)} -> "
            f"{len(holes2)}; unmatched holes grow/shrink in place.")
    pairs = _assign([[_dist2(_centroid(a), _centroid(b)) for b in holes2]
                     for a in holes1]) if holes1 and holes2 else []
    matched1 = {i for i, _j in pairs}
    matched2 = {j for _i, j in pairs}
    bounds1, bounds2 = _bounds(outer1), _bounds(outer2)
    bounds_result = _bounds(outer_result)
    # (hole, source hole for affine fallback, source outer bounds)
    candidates = []
    for i, j in pairs:
        hole, resampled = _ring_lerp(holes1[i], holes2[j], t)
        if resampled:
            warnings.append(
                f"Object {oid}: hole vertex counts differ; holes were "
                "arc-length resampled before interpolation.")
        nearer_hole = holes1[i] if t < 0.5 else holes2[j]
        nearer_bounds = bounds1 if t < 0.5 else bounds2
        candidates.append((hole, nearer_hole, nearer_bounds))
    for j, hole2 in enumerate(holes2):
        if j in matched2:
            continue
        # Appearing hole: grow from its corresponding spot in frame 1.
        center2 = _centroid(hole2)
        anchor1 = _affine_map([center2], bounds2, bounds1)[0]
        center = [_lerp(anchor1[0], center2[0], t),
                  _lerp(anchor1[1], center2[1], t)]
        scale = max(t, 1e-3)
        hole = [[_r2(center[0] + (p[0] - center2[0]) * scale),
                 _r2(center[1] + (p[1] - center2[1]) * scale)]
                for p in hole2]
        candidates.append((hole, hole2, bounds2))
    for i, hole1 in enumerate(holes1):
        if i in matched1:
            continue
        center1 = _centroid(hole1)
        anchor2 = _affine_map([center1], bounds1, bounds2)[0]
        center = [_lerp(center1[0], anchor2[0], t),
                  _lerp(center1[1], anchor2[1], t)]
        scale = max(1.0 - t, 1e-3)
        hole = [[_r2(center[0] + (p[0] - center1[0]) * scale),
                 _r2(center[1] + (p[1] - center1[1]) * scale)]
                for p in hole1]
        candidates.append((hole, hole1, bounds1))

    result = []
    for hole, source_hole, source_bounds in candidates:
        if _ring_is_valid(hole) and _hole_inside_outer(hole, outer_result):
            result.append(hole)
            continue
        # Affine-follow fallback: carry the nearer keyframe hole along
        # with the outer ring's bounds instead of emitting a hole that
        # escapes the polygon (which would make the frame unsavable).
        followed = _affine_map(source_hole, source_bounds, bounds_result)
        if _ring_is_valid(followed) and \
                _hole_inside_outer(followed, outer_result):
            warnings.append(
                f"Object {oid}: an interpolated hole escaped the outer "
                "ring; it was re-anchored to follow the outer ring.")
            result.append(followed)
        else:
            warnings.append(
                f"Object {oid}: a hole could not be kept inside the "
                "interpolated outer ring and was dropped.")
    return result


def _interp_polygon(o1, o2, t, warnings, oid):
    # polygon <-> points: match the unordered set onto ring vertices.
    if {o1.get("type"), o2.get("type")} == {"polygon", "points"}:
        return _interp_ring_with_points(o1, o2, t, warnings, oid)
    ring1, ring2 = _as_ring(o1), _as_ring(o2)
    if not ring1 or not ring2:
        return None
    ring, resampled = _ring_lerp(ring1, ring2, t)
    if resampled:
        warnings.append(
            f"Object {oid}: polygon vertex counts differ "
            f"({len(ring1)} -> {len(ring2)}); rings were arc-length "
            "resampled before interpolation.")
    if not _ring_is_valid(ring):
        bounds_result = [_r2(_lerp(a, b, t)) for a, b in
                         zip(_bounds(ring1), _bounds(ring2))]
        nearer_ring = ring1 if t < 0.5 else ring2
        nearer_bounds = _bounds(nearer_ring)
        followed = _affine_map(nearer_ring, nearer_bounds, bounds_result)
        if _ring_is_valid(followed):
            warnings.append(
                f"Object {oid}: the interpolated polygon outline "
                "self-intersected; it was re-anchored to follow the "
                "nearer keyframe outline.")
            ring = followed
        else:
            warnings.append(
                f"Object {oid}: the polygon outline could not be "
                "interpolated; intermediate frames use its bounding "
                "rectangle.")
            ring = bbox_to_polygon(bounds_result)
    holes = _interp_holes(_obj_holes(o1, warnings, oid),
                          _obj_holes(o2, warnings, oid),
                          ring1, ring2, ring, t, warnings, oid)
    geometry = {"points": ring, "polygon": [list(p) for p in ring],
                "bbox": _bounds(ring)}
    if holes:
        geometry["holes"] = holes
    return geometry


def _interp_ring_with_points(o1, o2, t, warnings, oid):
    poly_obj, pts_obj = (o1, o2) if o1.get("type") == "polygon" else (o2, o1)
    ring = _as_ring(poly_obj)
    points = _obj_points(pts_obj)
    if not ring or not points:
        return None
    # Work in o1 -> o2 direction regardless of which side is points.
    ordered1 = ring if o1.get("type") == "polygon" else None
    ordered2 = ring if o2.get("type") == "polygon" else None
    set1 = points if o1.get("type") == "points" else None
    set2 = points if o2.get("type") == "points" else None
    base_ring = ordered1 or ordered2
    point_set = set1 or set2
    pairs = _match_points(base_ring, point_set)
    matched_ring = {i for i, _j in pairs}
    matched_pts = {j for _i, j in pairs}
    if len(base_ring) != len(point_set):
        warnings.append(
            f"Object {oid}: polygon vertex count and point count "
            "differ; unmatched vertices grow/shrink from the centroid.")
    ring_center = _centroid(base_ring)
    pts_center = _centroid(point_set)
    result: List[Optional[List[float]]] = [None] * len(base_ring)
    for i, j in pairs:
        a = base_ring[i] if ordered1 else point_set[j]
        b = point_set[j] if ordered1 else base_ring[i]
        result[i] = [_r2(_lerp(a[0], b[0], t)), _r2(_lerp(a[1], b[1], t))]
    for i in range(len(base_ring)):
        if i not in matched_ring:
            a = base_ring[i] if ordered1 else pts_center
            b = pts_center if ordered1 else base_ring[i]
            result[i] = [_r2(_lerp(a[0], b[0], t)),
                         _r2(_lerp(a[1], b[1], t))]
    ring_result = [p for p in result if p is not None]
    for j in range(len(point_set)):
        if j not in matched_pts:
            a = ring_center if ordered1 else point_set[j]
            b = point_set[j] if ordered1 else ring_center
            ring_result.append([_r2(_lerp(a[0], b[0], t)),
                                _r2(_lerp(a[1], b[1], t))])
    if not _ring_is_valid(ring_result):
        bounds_result = _bounds(ring_result)
        followed = _affine_map(base_ring, _bounds(base_ring), bounds_result)
        warnings.append(
            f"Object {oid}: the interpolated polygon outline "
            "self-intersected; it was re-anchored to follow the "
            "keyframe outline.")
        ring_result = followed if _ring_is_valid(followed) \
            else bbox_to_polygon(bounds_result)
    holes = _interp_holes(_obj_holes(o1, warnings, oid),
                          _obj_holes(o2, warnings, oid),
                          _as_ring(o1) or base_ring,
                          _as_ring(o2) or base_ring,
                          ring_result, t, warnings, oid)
    geometry = {"points": ring_result,
                "polygon": [list(p) for p in ring_result],
                "bbox": _bounds(ring_result)}
    if holes:
        geometry["holes"] = holes
    return geometry


def _interp_polyline(o1, o2, t, warnings, oid):
    if {o1.get("type"), o2.get("type")} == {"polyline", "points"}:
        line_obj = o1 if o1.get("type") == "polyline" else o2
        pts_obj = o2 if line_obj is o1 else o1
        line = _obj_points(line_obj)
        points = _obj_points(pts_obj)
        if not line or not points:
            return None
        pairs = _match_points(line, points)
        matched_line = {i for i, _j in pairs}
        matched_pts = {j for _i, j in pairs}
        if len(line) != len(points):
            warnings.append(
                f"Object {oid}: polyline vertex count and point count "
                "differ; unmatched vertices grow/shrink from the centroid.")
        line_center, pts_center = _centroid(line), _centroid(points)
        forward = line_obj is o1
        result: List[Optional[List[float]]] = [None] * len(line)
        for i, j in pairs:
            a, b = (line[i], points[j]) if forward else (points[j], line[i])
            result[i] = [_r2(_lerp(a[0], b[0], t)),
                         _r2(_lerp(a[1], b[1], t))]
        for i in range(len(line)):
            if i not in matched_line:
                a, b = (line[i], pts_center) if forward \
                    else (pts_center, line[i])
                result[i] = [_r2(_lerp(a[0], b[0], t)),
                             _r2(_lerp(a[1], b[1], t))]
        out = [p for p in result if p is not None]
        for j in range(len(points)):
            if j not in matched_pts:
                a, b = (line_center, points[j]) if forward \
                    else (points[j], line_center)
                out.append([_r2(_lerp(a[0], b[0], t)),
                            _r2(_lerp(a[1], b[1], t))])
        geometry = {"points": out, "polygon": [list(p) for p in out]}
        if o1.get("bbox") is not None or o2.get("bbox") is not None:
            geometry["bbox"] = _bounds(out)
        return geometry

    p1, p2 = _obj_points(o1), _obj_points(o2)
    if not p1 or not p2 or len(p1) < 2 or len(p2) < 2:
        return None
    # A reversed polyline must not morph through itself.
    direct = _dist2(p1[0], p2[0]) + _dist2(p1[-1], p2[-1])
    reversed_cost = _dist2(p1[0], p2[-1]) + _dist2(p1[-1], p2[0])
    if reversed_cost < direct:
        p2 = list(reversed(p2))
        warnings.append(
            f"Object {oid}: the end polyline runs in the opposite "
            "direction; it was reversed to align with the start polyline.")
    if len(p1) != len(p2):
        warnings.append(
            f"Object {oid}: polyline vertex counts differ "
            f"({len(p1)} -> {len(p2)}); lines were arc-length "
            "resampled before interpolation.")
        count = max(len(p1), len(p2))
        p1 = _resample(p1, count, closed=False)
        p2 = _resample(p2, count, closed=False)
    out = [[_r2(_lerp(a[0], b[0], t)), _r2(_lerp(a[1], b[1], t))]
           for a, b in zip(p1, p2)]
    geometry = {"points": out, "polygon": [list(p) for p in out]}
    if o1.get("bbox") is not None or o2.get("bbox") is not None:
        geometry["bbox"] = _bounds(out)
    return geometry


def _interp_points(o1, o2, t, warnings, oid):
    def point_set(obj):
        if obj.get("type") == "bbox":
            bbox = _obj_bbox(obj)
            return bbox_to_polygon(bbox) if bbox else None
        return _obj_points(obj)

    p1, p2 = point_set(o1), point_set(o2)
    if not p1 or not p2:
        return None
    pairs = _match_points(p1, p2)
    matched1 = {i for i, _j in pairs}
    matched2 = {j for _i, j in pairs}
    if len(p1) != len(p2):
        warnings.append(
            f"Object {oid}: point count changes {len(p1)} -> {len(p2)}; "
            "points were matched by proximity and unmatched points "
            "grow/shrink from the centroid.")
    elif any(i != j for i, j in pairs):
        warnings.append(
            f"Object {oid}: points are an unordered set; they were "
            "matched by proximity between keyframes.")
    center1, center2 = _centroid(p1), _centroid(p2)
    out: List[Optional[List[float]]] = [None] * len(p1)
    for i, j in pairs:
        out[i] = [_r2(_lerp(p1[i][0], p2[j][0], t)),
                  _r2(_lerp(p1[i][1], p2[j][1], t))]
    for i in range(len(p1)):
        if i not in matched1:
            out[i] = [_r2(_lerp(p1[i][0], center2[0], t)),
                      _r2(_lerp(p1[i][1], center2[1], t))]
    result = [p for p in out if p is not None]
    for j in range(len(p2)):
        if j not in matched2:
            result.append([_r2(_lerp(center1[0], p2[j][0], t)),
                           _r2(_lerp(center1[1], p2[j][1], t))])
    geometry = {"points": result, "polygon": [list(p) for p in result],
                "point_count": len(result)}
    if o1.get("bbox") is not None or o2.get("bbox") is not None:
        geometry["bbox"] = _bounds(result)
    return geometry


def _angle_lerp_equivalent(a1: float, size1: Tuple[float, float],
                           a2: float, size2: Tuple[float, float],
                           period: float = 180.0):
    """Pick the equivalent representation of endpoint 2 nearest to
    endpoint 1: (w, h, a) == (h, w, a + 90) == (w, h, a + 180).
    Returns (size2_chosen, angle_delta) with the delta on the shortest
    arc of the chosen representation."""
    candidates = []
    for swapped, (w2, h2), angle2 in (
            (False, size2, a2),
            (True, (size2[1], size2[0]), a2 + period / 2.0)):
        delta = _wrap_delta(angle2 - a1, period)
        # Prefer the unswapped representation on ties.
        candidates.append((abs(delta), 1 if swapped else 0,
                           (w2, h2), delta))
    _abs, _swap, chosen_size, delta = min(candidates)
    return chosen_size, delta


def _interp_obb(o1, o2, t, warnings, oid):
    p1, p2 = _obb_params(o1), _obb_params(o2)
    if not p1 or not p2:
        return None
    (w2, h2), delta = _angle_lerp_equivalent(
        p1["angle"], (p1["w"], p1["h"]), p2["angle"], (p2["w"], p2["h"]))
    angle = (p1["angle"] + delta * t) % 180.0
    params = {"cx": _lerp(p1["cx"], p2["cx"], t),
              "cy": _lerp(p1["cy"], p2["cy"], t),
              "w": _lerp(p1["w"], w2, t),
              "h": _lerp(p1["h"], h2, t),
              "angle": angle}
    corners = _obb_build_corners(params)
    nearer = o1 if t < 0.5 else o2
    obb_extra = {}
    for obj in (o2, o1) if t < 0.5 else (o1, o2):
        raw = obj.get("obb") if isinstance(obj.get("obb"), dict) else {}
        for key, value in raw.items():
            if key not in _OBB_STALE_KEYS and key not in (
                    "corners", "cx", "cy", "w", "h", "angle_deg",
                    "long_edge_angle_deg"):
                obb_extra[key] = copy.deepcopy(value)
    obb = dict(obb_extra)
    obb.update({"corners": [list(p) for p in corners],
                "cx": _r2(params["cx"]), "cy": _r2(params["cy"]),
                "w": _r2(params["w"]), "h": _r2(params["h"]),
                "angle_deg": _r2(angle)})
    if any(isinstance(o.get("obb"), dict) and
           "long_edge_angle_deg" in o["obb"] for o in (o1, o2)):
        obb["long_edge_angle_deg"] = _r2(
            angle if params["w"] >= params["h"] else (angle + 90.0) % 180.0)
    geometry = {"points": corners, "polygon": [list(p) for p in corners],
                "obb": obb, "angle_deg": _r2(angle),
                "bbox": _bounds(corners)}
    if nearer.get("rotation") is not None or \
            o1.get("rotation") is not None or o2.get("rotation") is not None:
        geometry["rotation"] = _r2(angle)
    return geometry


def _interp_ellipse(o1, o2, t, warnings, oid):
    p1, p2 = _as_ellipse(o1), _as_ellipse(o2)
    if not p1 or not p2:
        return None
    (rx2, ry2), delta = _angle_lerp_equivalent(
        p1["rotation"], (p1["rx"], p1["ry"]),
        p2["rotation"], (p2["rx"], p2["ry"]))
    rotation = (p1["rotation"] + delta * t) % 180.0
    params = {"cx": _r2(_lerp(p1["cx"], p2["cx"], t)),
              "cy": _r2(_lerp(p1["cy"], p2["cy"], t)),
              "rx": _r2(_lerp(p1["rx"], rx2, t)),
              "ry": _r2(_lerp(p1["ry"], ry2, t)),
              "rotation": _r2(rotation)}
    nearer = o1 if t < 0.5 else o2
    ellipse_extra = {}
    for obj in (o2, o1) if t < 0.5 else (o1, o2):
        raw = obj.get("ellipse") if isinstance(obj.get("ellipse"), dict) else {}
        for key, value in raw.items():
            if key not in _ELLIPSE_ALIAS_KEYS and key not in params:
                ellipse_extra[key] = copy.deepcopy(value)
    ellipse = dict(ellipse_extra)
    ellipse.update(params)
    # Resync alias mirrors that either endpoint carried.
    for obj in (o1, o2):
        raw = obj.get("ellipse") if isinstance(obj.get("ellipse"), dict) else {}
        if "x" in raw:
            ellipse["x"] = params["cx"]
        if "y" in raw:
            ellipse["y"] = params["cy"]
        if "width" in raw:
            ellipse["width"] = params["rx"]
        if "height" in raw:
            ellipse["height"] = params["ry"]
        if "rotation_deg" in raw:
            ellipse["rotation_deg"] = params["rotation"]
    geometry = {"ellipse": ellipse, "rotation": params["rotation"],
                "bbox": ellipse_bbox(params["cx"], params["cy"],
                                     params["rx"], params["ry"],
                                     params["rotation"])}
    if _obj_points(o1) or _obj_points(o2):
        center = [[params["cx"], params["cy"]]]
        geometry["points"] = center
        geometry["polygon"] = [list(center[0])]
    return geometry


def _cuboid_corners(obj: Dict[str, Any]) -> Optional[List[List[float]]]:
    points = _obj_points(obj)
    if points and len(points) >= 8:
        return [list(p) for p in points[:8]]
    cuboid = obj.get("cuboid") if isinstance(obj.get("cuboid"), dict) else {}
    for key in ("points", "corners_2d", "points2d"):
        parsed = _pts(cuboid.get(key))
        if parsed and len(parsed) >= 8:
            return [list(p) for p in parsed[:8]]
    derived = cuboid3d_corners(cuboid)
    if derived and len(derived) == 8:
        return [list(p) for p in derived]
    return None


def _dims_known(dims: Optional[List[float]]) -> bool:
    return bool(dims) and all(math.isfinite(v) and v > 0 for v in dims)


def _interp_cuboid(o1, o2, t, warnings, oid):
    c1 = o1.get("cuboid") if isinstance(o1.get("cuboid"), dict) else {}
    c2 = o2.get("cuboid") if isinstance(o2.get("cuboid"), dict) else {}
    corners1, corners2 = _cuboid_corners(o1), _cuboid_corners(o2)
    nearer_obj = o1 if t < 0.5 else o2
    nearer_cuboid = c1 if t < 0.5 else c2

    corners = None
    if corners1 and corners2:
        corners = [[_r2(_lerp(a[0], b[0], t)), _r2(_lerp(a[1], b[1], t))]
                   for a, b in zip(corners1, corners2)]
    elif corners1 or corners2:
        warnings.append(
            f"Object {oid}: only one keyframe carries cuboid corner "
            "points; the projected corners switch at the midpoint frame.")
        corners = [list(p) for p in (corners1 if t < 0.5 else corners2)
                   ] if (corners1 if t < 0.5 else corners2) else None

    system1 = str(c1.get("coordinate_system") or "").strip().lower() or None
    system2 = str(c2.get("coordinate_system") or "").strip().lower() or None
    center1, center2 = cuboid_center(c1), cuboid_center(c2)
    dims1, dims2 = cuboid_dimensions(c1), cuboid_dimensions(c2)
    ry1, ry2 = cuboid_rotation_y(c1), cuboid_rotation_y(c2)

    cuboid: Dict[str, Any] = {}
    # Non-geometry extras (calib/camera/...): nearer side wins.
    for source in (c2, c1) if t < 0.5 else (c1, c2):
        for key, value in source.items():
            if key not in _CUBOID_KNOWN_KEYS:
                cuboid[key] = copy.deepcopy(value)

    center = dims = ry = None
    system = None
    if system1 and system2 and system1 != system2:
        # Never lerp metres against pixels: parameters switch whole at
        # the midpoint while the 2D corners keep moving.
        warnings.append(
            f"Object {oid}: cuboid coordinate systems differ "
            f"('{system1}' -> '{system2}'); center/dimensions/rotation "
            "switch at the midpoint frame instead of interpolating "
            "across systems.")
        center = cuboid_center(nearer_cuboid)
        dims = cuboid_dimensions(nearer_cuboid)
        ry = cuboid_rotation_y(nearer_cuboid)
        system = system1 if t < 0.5 else system2
    else:
        system = system1 or system2
        if bool(system1) != bool(system2) and (center1 or center2):
            warnings.append(
                f"Object {oid}: cuboid coordinate_system is missing on "
                "one keyframe; center/dimensions were interpolated "
                "assuming a shared coordinate system.")
        if center1 and center2:
            center = [_r6(_lerp(center1[i], center2[i], t))
                      for i in range(3)]
        elif center1 or center2:
            warnings.append(
                f"Object {oid}: cuboid center exists on only one "
                "keyframe; it switches at the midpoint frame and is "
                "never derived from the bounding box.")
            center = list(center1) if (t < 0.5 and center1) else \
                (list(center2) if (t >= 0.5 and center2) else None)
        known1, known2 = _dims_known(dims1), _dims_known(dims2)
        if known1 and known2:
            dims = [_r6(_lerp(dims1[i], dims2[i], t)) for i in range(3)]
        elif known1 or known2:
            # [0, 0, 0] is "unknown size", not a size to shrink toward.
            warnings.append(
                f"Object {oid}: cuboid dimensions are unknown on one "
                "keyframe; the known dimensions are carried across "
                "instead of interpolating toward zero.")
            dims = list(dims1 if known1 else dims2)
        elif dims1 is not None or dims2 is not None:
            dims = [0.0, 0.0, 0.0]
        if ry1 is not None and ry2 is not None:
            ry = _r6(ry1 + _wrap_delta(ry2 - ry1, 2.0 * math.pi) * t)
        elif ry1 is not None or ry2 is not None:
            warnings.append(
                f"Object {oid}: cuboid rotation_y exists on only one "
                "keyframe; it switches at the midpoint frame.")
            ry = ry1 if (t < 0.5 and ry1 is not None) else \
                (ry2 if (t >= 0.5 and ry2 is not None) else None)

    if system:
        cuboid["coordinate_system"] = system
    if center is not None:
        cuboid["center"] = [_r6(v) for v in center]
        if "location" in c1 or "location" in c2:
            cuboid["location"] = list(cuboid["center"])
    if dims is not None:
        cuboid["dimensions"] = [_r6(v) for v in dims]
        for alias in ("scale", "size"):
            if alias in c1 or alias in c2:
                cuboid[alias] = list(cuboid["dimensions"])
    if ry is not None:
        cuboid["rotation_y"] = _r6(ry)
    # Euler rotation alias: keep [rx, ry, rz] in sync when either side
    # carries a list; a scalar alias mirrors rotation_y.
    rot1 = c1.get("rotation") if isinstance(c1.get("rotation"), (list, tuple)) else None
    rot2 = c2.get("rotation") if isinstance(c2.get("rotation"), (list, tuple)) else None
    if rot1 or rot2:
        def _euler(rot, index):
            if rot and len(rot) > index:
                return _num(rot[index])
            return None
        euler = []
        for index in range(3):
            if index == 1 and ry is not None:
                euler.append(_r6(ry))
                continue
            a, b = _euler(rot1, index), _euler(rot2, index)
            if a is not None and b is not None:
                euler.append(_r6(a + _wrap_delta(b - a, 2.0 * math.pi) * t))
            elif a is not None or b is not None:
                nearer_value = a if t < 0.5 else b
                euler.append(_r6(nearer_value) if nearer_value is not None
                             else 0.0)
            else:
                euler.append(0.0)
        cuboid["rotation"] = euler
    elif ("rotation" in c1 or "rotation" in c2) and ry is not None:
        cuboid["rotation"] = _r6(ry)
    if corners:
        for alias in ("points", "corners_2d", "points2d"):
            if alias in c1 or alias in c2:
                cuboid[alias] = [list(p) for p in corners]
        if "points" not in cuboid and (c1 or c2):
            cuboid["points"] = [list(p) for p in corners]

    geometry: Dict[str, Any] = {"cuboid": cuboid}
    if corners:
        geometry["points"] = corners
        geometry["polygon"] = [list(p) for p in corners]
        geometry["bbox"] = _bounds(corners)
    elif o1.get("bbox") is not None or o2.get("bbox") is not None:
        bbox_geometry = _interp_bbox(o1, o2, t, warnings, oid)
        if bbox_geometry:
            geometry["bbox"] = bbox_geometry["bbox"]
    if not corners and center is None and dims is None:
        return None
    # Sync KITTI attribute mirrors handled by the caller via geometry.
    geometry["_cuboid_attr_sync"] = {
        "center": cuboid.get("center"),
        "dimensions": cuboid.get("dimensions"),
        "rotation_y": cuboid.get("rotation_y"),
    }
    return geometry


def _interp_keypoints(o1, o2, t, warnings, oid):
    def keypoint_set(obj):
        if obj.get("type") == "points":
            points = _obj_points(obj)
            if not points:
                return None
            return [{"name": f"pt_{i}", "x": p[0], "y": p[1], "v": 2}
                    for i, p in enumerate(points)]
        return _obj_keypoints(obj)

    kps1, kps2 = keypoint_set(o1), keypoint_set(o2)
    if not kps1 or not kps2:
        return None
    # Match by name (queues handle duplicate names); leftovers fall back
    # to proximity so a renamed point is not silently dropped.
    by_name: Dict[str, List[int]] = {}
    for j, kp in enumerate(kps2):
        by_name.setdefault(str(kp.get("name") or f"pt_{j}"), []).append(j)
    pairs: List[Tuple[int, int]] = []
    used2 = set()
    for i, kp in enumerate(kps1):
        queue = by_name.get(str(kp.get("name") or f"pt_{i}")) or []
        while queue and queue[0] in used2:
            queue.pop(0)
        if queue:
            j = queue.pop(0)
            used2.add(j)
            pairs.append((i, j))
    matched1 = {i for i, _j in pairs}
    leftover1 = [i for i in range(len(kps1)) if i not in matched1]
    leftover2 = [j for j in range(len(kps2)) if j not in used2]
    if leftover1 and leftover2 and \
            {o1.get("type"), o2.get("type")} == {"keypoint", "points"}:
        # Points have no names: proximity is the only correspondence.
        sub = _assign([[_dist2([kps1[i]["x"], kps1[i]["y"]],
                                [kps2[j]["x"], kps2[j]["y"]])
                        for j in leftover2] for i in leftover1])
        for a, b in sub:
            pairs.append((leftover1[a], leftover2[b]))
            used2.add(leftover2[b])
        matched1 = {i for i, _j in pairs}
        leftover1 = [i for i in range(len(kps1)) if i not in matched1]
        leftover2 = [j for j in range(len(kps2)) if j not in used2]

    def anchor(kps, matched_indices):
        chosen = [kps[i] for i in sorted(matched_indices)] or kps
        return _centroid([[k["x"], k["y"]] for k in chosen])

    anchor1 = anchor(kps1, matched1)
    anchor2 = anchor(kps2, used2)
    if leftover1 or leftover2:
        names = [str(kps1[i].get("name") or f"pt_{i}") for i in leftover1]
        names += [str(kps2[j].get("name") or f"pt_{j}") for j in leftover2]
        warnings.append(
            f"Object {oid}: keypoint(s) {', '.join(names)} exist on only "
            "one keyframe; they grow/shrink from the pose centroid "
            "instead of being dropped or frozen.")

    def merge_kp(a, b, x, y):
        nearer, farther = (a, b) if t < 0.5 else (b, a)
        kp: Dict[str, Any] = {}
        for source in (farther, nearer):
            for key, value in source.items():
                if key not in ("x", "y", "v"):
                    kp[key] = copy.deepcopy(value)
        score1, score2 = _num(a.get("score")), _num(b.get("score"))
        if score1 is not None and score2 is not None:
            kp["score"] = _r6(_lerp(score1, score2, t))
        kp["x"], kp["y"] = _r2(x), _r2(y)
        v1 = a.get("v", 2)
        v2 = b.get("v", 2)
        v1 = int(v1) if _num(v1) is not None else 2
        v2 = int(v2) if _num(v2) is not None else 2
        if v1 == v2:
            kp["v"] = v1
        elif v1 == 1 or v2 == 1:
            kp["v"] = 1
        else:
            kp["v"] = v1 if t < 0.5 else v2
        return kp

    result: List[Optional[Dict[str, Any]]] = [None] * len(kps1)
    for i, j in pairs:
        a, b = kps1[i], kps2[j]
        result[i] = merge_kp(a, b, _lerp(a["x"], b["x"], t),
                             _lerp(a["y"], b["y"], t))
    for i in leftover1:
        a = kps1[i]
        ghost = dict(a)
        result[i] = merge_kp(a, ghost,
                             _lerp(a["x"], anchor2[0], t),
                             _lerp(a["y"], anchor2[1], t))
    out = [kp for kp in result if kp is not None]
    for j in leftover2:
        b = kps2[j]
        ghost = dict(b)
        out.append(merge_kp(ghost, b,
                            _lerp(anchor1[0], b["x"], t),
                            _lerp(anchor1[1], b["y"], t)))
    geometry: Dict[str, Any] = {"keypoints": out}
    if o1.get("bbox") is not None or o2.get("bbox") is not None:
        visible = [kp for kp in out if int(kp.get("v", 2)) > 0] or out
        geometry["bbox"] = _bounds([[kp["x"], kp["y"]] for kp in visible])
    if _obj_points(o1) or _obj_points(o2):
        points = [[kp["x"], kp["y"]] for kp in out]
        geometry["points"] = points
        geometry["polygon"] = [list(p) for p in points]
    return geometry


_GEOMETRY_BUILDERS = {
    "bbox": _interp_bbox,
    "polygon": _interp_polygon,
    "polyline": _interp_polyline,
    "points": _interp_points,
    "obb": _interp_obb,
    "ellipse": _interp_ellipse,
    "cuboid": _interp_cuboid,
    "keypoint": _interp_keypoints,
}

# Richer common representation for cross-type pairs.  Pairs absent here
# have no faithful common geometry and switch whole at the midpoint.
_COMMON_TYPE = {
    frozenset(("bbox", "polygon")): "polygon",
    frozenset(("bbox", "obb")): "obb",
    frozenset(("bbox", "ellipse")): "ellipse",
    frozenset(("bbox", "polyline")): "polygon",
    frozenset(("bbox", "points")): "points",
    frozenset(("polygon", "obb")): "polygon",
    frozenset(("polygon", "ellipse")): "polygon",
    frozenset(("polygon", "polyline")): "polygon",
    frozenset(("polygon", "points")): "polygon",
    frozenset(("polyline", "points")): "polyline",
    frozenset(("polyline", "ellipse")): "polygon",
    frozenset(("polyline", "obb")): "polygon",
    frozenset(("points", "ellipse")): "polygon",
    frozenset(("points", "obb")): "polygon",
    frozenset(("points", "keypoint")): "keypoint",
    frozenset(("ellipse", "obb")): "polygon",
}


def _midpoint_switch(o1, o2, t, warnings, oid, reason):
    nearer = o1 if t < 0.5 else o2
    warnings.append(
        f"Object {oid}: {reason}; the nearer keyframe shape is kept "
        "whole and switches at the midpoint frame.")
    # Rebuild the kept shape through its own geometry builder (the
    # object interpolated with itself) so every mirror field is
    # resynced and cannot contradict the geometry it describes.
    builder = _GEOMETRY_BUILDERS.get(nearer.get("type"))
    geometry = builder(nearer, nearer, 0.0, [], oid) if builder else None
    if geometry is None:
        geometry = {k: copy.deepcopy(v) for k, v in nearer.items()
                    if k in _GEOMETRY_KEYS}
        points = _obj_points(nearer)
        if nearer.get("type") in ("polygon", "obb", "cuboid") and points:
            geometry["bbox"] = _bounds(points)
            geometry["points"] = points
            geometry["polygon"] = [list(p) for p in points]
    return nearer.get("type"), geometry


def interpolate_object(obj1: Any, obj2: Any, t: float
                       ) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Interpolate one annotation object between two keyframes.

    See the module docstring for the contract."""
    t_value = _num(t)
    if t_value is None or not 0.0 <= t_value <= 1.0:
        raise ValueError("t must be a finite number in [0, 1].")
    t = float(t_value)
    raw1, raw2 = _canonical(obj1), _canonical(obj2)
    o1, o2 = _model_dict(raw1), _model_dict(raw2)
    # Metadata comes from the raw dicts so unknown fields survive;
    # geometry extraction uses the model-normalized views.  Types and
    # labels must agree between the two views.
    for raw, model in ((raw1, o1), (raw2, o2)):
        model["type"] = raw["type"]
        if raw.get("label"):
            model["label"] = raw["label"]
    oid = str(raw1.get("id") or raw2.get("id") or "(no id)")
    type1, type2 = raw1["type"], raw2["type"]
    warnings: List[str] = []

    if type1 == type2 and type1 in ("mask", "tag"):
        return None, [
            f"Object {oid}: {type1} objects cannot be interpolated; "
            "intermediate frames were skipped for this object."]

    if type1 == type2:
        result_type = type1
    else:
        result_type = _COMMON_TYPE.get(frozenset((type1, type2)))
        if result_type:
            warnings.append(
                f"Object {oid}: shape type changes {type1} -> {type2}; "
                f"intermediate frames are interpolated as {result_type}.")

    geometry = None
    if result_type and result_type in _GEOMETRY_BUILDERS:
        geometry = _GEOMETRY_BUILDERS[result_type](o1, o2, t, warnings, oid)
    if geometry is None and result_type is None:
        # No common representation: keep the nearer shape whole.
        reason = (f"shape type changes {type1} -> {type2} with no "
                  "common representation")
        result_type, geometry = _midpoint_switch(
            o1, o2, t, warnings, oid, reason)
    if geometry is None:
        # Planned geometry could not be built from the endpoints:
        # degrade explicitly, never freeze one shape under a moving bbox.
        if _as_bbox(o1) and _as_bbox(o2) and \
                type1 not in ("mask", "tag") and type2 not in ("mask", "tag"):
            warnings.append(
                f"Object {oid}: {type1} -> {type2} geometry could not "
                "be interpolated; intermediate frames degrade to "
                "bounding boxes.")
            result_type = "bbox"
            geometry = _interp_bbox(o1, o2, t, warnings, oid)
        elif _as_bbox(o1) or _as_bbox(o2) or _obj_points(o1) or \
                _obj_points(o2) or _obj_keypoints(o1) or _obj_keypoints(o2):
            reason = (f"shape type changes {type1} -> {type2} with no "
                      "common representation")
            result_type, geometry = _midpoint_switch(
                o1, o2, t, warnings, oid, reason)
        else:
            return None, warnings + [
                f"Object {oid}: endpoints carry no usable geometry; "
                "intermediate frames were skipped for this object."]

    cuboid_attr_sync = geometry.pop("_cuboid_attr_sync", None)
    result = _merge_metadata(raw1, raw2, t, warnings, oid)
    result["id"] = raw1.get("id") or raw2.get("id") or ""
    result["type"] = result_type
    result.update(geometry)
    if cuboid_attr_sync is not None:
        attributes = result.get("attributes")
        if isinstance(attributes, dict) and \
                any(k in attributes for k in _CUBOID_ATTR_KEYS):
            center = cuboid_attr_sync.get("center")
            dims = cuboid_attr_sync.get("dimensions")
            ry = cuboid_attr_sync.get("rotation_y")
            if center is not None:
                attributes["location_xyz"] = list(center)
            else:
                attributes.pop("location_xyz", None)
            if dims is not None:
                attributes["dimensions_hwl"] = [dims[2], dims[1], dims[0]]
            else:
                attributes.pop("dimensions_hwl", None)
            if ry is not None:
                attributes["rotation_y"] = ry
            else:
                attributes.pop("rotation_y", None)
            if not attributes:
                result.pop("attributes", None)

    # Safety net: an interpolated object must stay savable.  If model
    # validation rejects it but its bounds are a usable box, degrade to
    # that box with a warning instead of failing the whole batch.
    try:
        errors = AnnotationObject.from_dict(
            copy.deepcopy(result)).validate()
    except Exception as exc:  # construction itself failed
        errors = [str(exc)]
    if errors:
        bounds = result.get("bbox")
        degraded = None
        if isinstance(bounds, (list, tuple)) and len(bounds) == 4:
            try:
                bx1, by1, bx2, by2 = (float(v) for v in bounds)
            except (TypeError, ValueError):
                bx1 = by1 = bx2 = by2 = 0.0
            # A usable fallback box needs the same >= 1px sides every
            # other layer requires; a sub-pixel/degenerate bounds box
            # is not a repair.
            if bx2 - bx1 >= 1.0 and by2 - by1 >= 1.0 and \
                    all(math.isfinite(v) for v in (bx1, by1, bx2, by2)):
                candidate = {k: v for k, v in result.items()
                             if k not in _GEOMETRY_KEYS}
                candidate["type"] = "bbox"
                candidate["bbox"] = [bx1, by1, bx2, by2]
                try:
                    cand_errors = AnnotationObject.from_dict(
                        copy.deepcopy(candidate)).validate()
                except Exception as exc:
                    cand_errors = [str(exc)]
                if not cand_errors:
                    degraded = candidate
        if degraded is not None and result_type != "bbox":
            warnings.append(
                f"Object {oid}: interpolated {result_type} was invalid "
                f"({'; '.join(errors)}); intermediate frames degrade "
                "to bounding boxes.")
            result = degraded
        elif degraded is not None:
            result = degraded
        else:
            # Never hand back an object validate() rejects (degenerate
            # bbox/ellipse, illegal label, ...): one bad object must
            # not poison the whole batch save, so drop just this
            # object for this frame and say so.
            warnings.append(
                f"Object {oid}: interpolated object was invalid "
                f"({'; '.join(errors)}) and was dropped for this frame.")
            return None, aggregate_warnings(warnings)
    return result, aggregate_warnings(warnings)


# ---------------------------------------------------------------------------
# Track-gap planning shared by the HTTP route and the agent tool
# ---------------------------------------------------------------------------

def plan_track_gap_updates(frames: Sequence[Dict[str, Any]],
                           object_id: Optional[str] = None,
                           max_gap: int = MAX_TRACK_GAP) -> Dict[str, Any]:
    """Plan track-gap interpolation over stored frames.

    ``frames`` are frame-row dicts with ``frame_number`` and optional
    ``annotations_json`` / ``bboxes_text``.  Returns ``planned`` as a
    list of ``(frame_number, object_id, object_dict)``, aggregated
    ``warnings``, ``tracks_touched`` and whether ``object_id`` was found.
    Parse failures, over-long gaps and mask/tag skips are warnings, not
    silent drops."""
    warnings: List[str] = []
    track_map: Dict[str, Dict[int, Dict[str, Any]]] = {}
    malformed_lines = 0
    ghost_bt_lines = 0
    for frame in frames:
        fn = int(frame["frame_number"])
        raw_json = frame.get("annotations_json")
        aj_present = bool(raw_json and str(raw_json).strip())
        aj_ids = set()
        aj_corrupt = False
        if aj_present:
            try:
                # Strict shape check: AnnotationData.from_json swallows
                # corruption into an empty frame, which would let the
                # legacy text below resurrect ghost keyframes.
                import json as _json
                parsed = _json.loads(raw_json) if isinstance(
                    raw_json, str) else raw_json
                if not isinstance(parsed, dict):
                    raise ValueError("annotations_json is not a JSON object")
                objects = parsed.get("objects")
                if objects is not None and (
                        not isinstance(objects, list)
                        or any(not isinstance(o, dict) for o in objects)):
                    raise ValueError(
                        "annotations_json 'objects' must be a list of objects")
                ann = AnnotationData.from_dict(parsed)
            except Exception as exc:
                warnings.append(
                    f"Frame #{fn}: stored annotations_json is corrupt "
                    f"({exc}); the frame was skipped as an interpolation "
                    "keyframe and its legacy bbox text was not used.")
                ann = None
                aj_corrupt = True
            if ann is not None:
                for obj in ann.objects:
                    if not obj.id:
                        warnings.append(
                            f"Frame #{fn}: an object without an id "
                            "cannot take part in track interpolation.")
                        continue
                    aj_ids.add(obj.id)
                    slot = track_map.setdefault(obj.id, {})
                    if fn in slot:
                        warnings.append(
                            f"Frame #{fn}: duplicate object id "
                            f"'{obj.id}'; only the first copy is used "
                            "as a keyframe.")
                        continue
                    slot[fn] = obj.to_dict()
        raw_text = frame.get("bboxes_text")
        if raw_text and aj_present:
            # annotations_json is the source of truth: legacy text on
            # the same frame is a projection (or ghost residue), never
            # a second keyframe source.  Count what was ignored.
            for line in str(raw_text).strip().split("\n"):
                if not line.strip():
                    continue
                parts = line.strip().split(",")
                bt_id = parts[5].strip() if len(parts) >= 6 else ""
                if bt_id and bt_id in aj_ids:
                    continue  # projection of a real object
                ghost_bt_lines += 1
            continue
        if raw_text and not aj_corrupt:
            for line in str(raw_text).strip().split("\n"):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                parsed = None
                if len(parts) >= 6:
                    coords = [_num(parts[i]) for i in range(4)]
                    oid = parts[5].strip()
                    if all(v is not None for v in coords) and oid:
                        parsed = (oid, coords, parts[4].strip())
                if parsed is None:
                    malformed_lines += 1
                    continue
                oid, coords, label = parsed
                if oid in aj_ids:
                    ghost_bt_lines += 1
                    continue
                slot = track_map.setdefault(oid, {})
                if fn not in slot:
                    slot[fn] = {"id": oid, "type": "bbox", "label": label,
                                "bbox": coords}
    if ghost_bt_lines:
        warnings.append(
            f"{ghost_bt_lines} legacy bbox line(s) on frames with "
            "annotations_json were ignored as ghost residue; "
            "annotations_json is authoritative.")
    if malformed_lines:
        warnings.append(
            f"{malformed_lines} legacy bbox line(s) could not be parsed "
            "and were skipped as interpolation keyframes.")

    found = object_id is None or object_id in track_map
    if object_id:
        target_tracks = {object_id: track_map[object_id]} if found else {}
    else:
        target_tracks = track_map

    planned: List[Tuple[int, str, Dict[str, Any]]] = []
    tracks_touched = set()
    skipped_gaps = 0
    for oid, keyframes in target_tracks.items():
        sorted_fns = sorted(keyframes)
        for index in range(len(sorted_fns) - 1):
            f1, f2 = sorted_fns[index], sorted_fns[index + 1]
            gap = f2 - f1
            if gap <= 1:
                continue
            if gap > max_gap:
                warnings.append(
                    f"Object {oid}: keyframe gap #{f1} -> #{f2} is "
                    f"{gap} frames (limit {max_gap}); the gap was "
                    "skipped.")
                skipped_gaps += 1
                continue
            planned_before = len(planned)
            for step in range(1, gap):
                result, step_warnings = interpolate_object(
                    keyframes[f1], keyframes[f2], step / float(gap))
                warnings.extend(step_warnings)
                if result is None:
                    continue
                result["id"] = oid
                planned.append((f1 + step, oid, result))
                tracks_touched.add(oid)
            if len(planned) == planned_before:
                # Every step was refused (mask/tag, no common geometry,
                # degenerate endpoints): count the gap as skipped so
                # callers can report it instead of claiming success.
                skipped_gaps += 1
    return {"planned": planned,
            "warnings": aggregate_warnings(warnings),
            "tracks_touched": tracks_touched,
            "skipped_gaps": skipped_gaps,
            "found": found}


def pair_pose_objects(start_objects: Sequence[Dict[str, Any]],
                      end_objects: Sequence[Dict[str, Any]],
                      object_id: Optional[str] = None
                      ) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]],
                                 List[str]]:
    """Pair pose objects across keyframes by id, then by unique label.

    Unmatched and ambiguous objects produce warnings instead of being
    silently dropped or double-paired."""
    warnings: List[str] = []
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    used_end = set()
    if object_id:
        start = next((o for o in start_objects
                      if o.get("id") == object_id), None)
        end = next((o for o in end_objects
                    if o.get("id") == object_id), None)
        if start is not None and end is not None:
            return [(start, end)], warnings
        return [], warnings
    end_by_id = {o.get("id"): o for o in end_objects if o.get("id")}
    remaining_start = []
    for start in start_objects:
        end = end_by_id.get(start.get("id"))
        if end is not None and id(end) not in used_end:
            used_end.add(id(end))
            pairs.append((start, end))
        else:
            remaining_start.append(start)
    for start in remaining_start:
        candidates = [o for o in end_objects
                      if id(o) not in used_end
                      and o.get("label") == start.get("label")]
        if not candidates:
            warnings.append(
                f"Object {start.get('id') or '(no id)'}: no matching "
                "pose object in the end frame; it was not interpolated.")
            continue
        if len(candidates) > 1:
            warnings.append(
                f"Object {start.get('id') or '(no id)'}: multiple end "
                f"pose objects share label '{start.get('label')}'; the "
                "nearest one was paired.")
            start_bbox = _obj_bbox(start) or [0, 0, 0, 0]
            start_center = [(start_bbox[0] + start_bbox[2]) / 2.0,
                            (start_bbox[1] + start_bbox[3]) / 2.0]
            candidates.sort(
                key=lambda o: _dist2(
                    start_center,
                    [((_obj_bbox(o) or [0, 0, 0, 0])[0] +
                      (_obj_bbox(o) or [0, 0, 0, 0])[2]) / 2.0,
                     ((_obj_bbox(o) or [0, 0, 0, 0])[1] +
                      (_obj_bbox(o) or [0, 0, 0, 0])[3]) / 2.0]))
        end = candidates[0]
        used_end.add(id(end))
        pairs.append((start, end))
    for end in end_objects:
        if id(end) not in used_end:
            warnings.append(
                f"Object {end.get('id') or '(no id)'}: pose object "
                "exists only in the end frame; it was not interpolated.")
    return pairs, warnings
