"""Shape adapters: AI prediction -> target annotation shape.

Single backend implementation shared by every assisted-annotation entry
point (SAM point / LAM / Smart Select / True LAM single-frame results,
batch apply-to-dataset, local-model pre-annotation, SAM2 tracking).

A prediction is the dict produced by ``sam3_query_frame`` and friends::

    {"box": [x1, y1, x2, y2], "polygon": [[x, y], ...],
     "holes": [[[x, y], ...], ...], "score": float,
     "obb": {"corners": [[x, y] x4], "cx": .., "cy": .., "w": ..,
             "h": .., "angle_deg": .., "method_used": str}}   # optional

``polygon`` may be a box-rectangle fallback when mask extraction failed;
producers mark that with ``polygon_source == "box_fallback"`` so the
adapter can lower ``fit_quality`` instead of silently presenting a
rectangle as a segmentation polygon.

Targets covered here: ``bbox``, ``polygon``, ``obb``, ``points``.
``polyline`` / ``ellipse`` / ``cuboid`` have no honest adapter yet and
raise :class:`UnsupportedShapeError` -- callers must surface that error,
never fall back to writing a bounding box.  ``classification`` and
``pose`` keep their dedicated pipelines and also raise here.

Degenerate predictions (non-finite / zero-area box, <3 polygon points
where a polygon is required, missing OBB corners where an OBB is
required) raise :class:`DegeneratePredictionError` so callers skip and
count them instead of persisting origin fake points/boxes.
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annotation_model import AnnotationObject

SUPPORTED_TARGETS = ("bbox", "polygon", "obb", "points")
UNSUPPORTED_TARGETS = ("polyline", "ellipse", "cuboid", "classification", "pose", "keypoint")

# annotation_type (project type) -> adapter target shape.
# mixed defaults to bbox objects for batch-style entry points that have
# no per-tool target; single-frame mixed entry points pass the active
# tool's shape explicitly.
PROJECT_TYPE_TO_TARGET = {
    "detection": "bbox",
    "segmentation": "polygon",
    "obb": "obb",
    "points": "points",
    "mixed": "bbox",
}


class UnsupportedShapeError(ValueError):
    """Target shape has no honest adapter; caller must refuse explicitly."""


class DegeneratePredictionError(ValueError):
    """Prediction geometry is unusable; caller should skip + count it."""


def target_for_project_type(annotation_type: Optional[str]) -> str:
    """Map a project annotation_type to an adapter target or raise."""
    key = str(annotation_type or "detection").strip().lower()
    if key in PROJECT_TYPE_TO_TARGET:
        return PROJECT_TYPE_TO_TARGET[key]
    raise UnsupportedShapeError(
        "AI assisted annotation is not supported for '%s' projects yet; "
        "no annotations were written." % key
    )


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clean_box(pred: Dict[str, Any]) -> Optional[List[float]]:
    box = pred.get("box") or pred.get("bbox")
    if isinstance(box, dict):
        box = [box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2")]
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    vals = [_finite(v) for v in box[:4]]
    if any(v is None for v in vals):
        return None
    x1, y1, x2, y2 = vals
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return [x1, y1, x2, y2]


def _clean_ring(raw: Any) -> List[List[float]]:
    pts: List[List[float]] = []
    if not isinstance(raw, (list, tuple)):
        return pts
    for p in raw:
        if isinstance(p, dict):
            x, y = _finite(p.get("x")), _finite(p.get("y"))
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            x, y = _finite(p[0]), _finite(p[1])
        else:
            continue
        if x is None or y is None:
            continue
        if pts and abs(pts[-1][0] - x) < 1e-6 and abs(pts[-1][1] - y) < 1e-6:
            continue
        pts.append([x, y])
    if len(pts) >= 2 and abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
        pts.pop()
    return pts


def _ring_area(pts: Sequence[Sequence[float]]) -> float:
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _polygon_is_box_rectangle(pts: List[List[float]], box: Optional[List[float]]) -> bool:
    if box is None or len(pts) != 4:
        return False
    xs = sorted({round(p[0], 3) for p in pts})
    ys = sorted({round(p[1], 3) for p in pts})
    if len(xs) != 2 or len(ys) != 2:
        return False
    return (abs(xs[0] - box[0]) < 1.5 and abs(xs[1] - box[2]) < 1.5
            and abs(ys[0] - box[1]) < 1.5 and abs(ys[1] - box[3]) < 1.5)


def polygon_peak_point(pts: List[List[float]],
                       holes: Optional[List[List[List[float]]]] = None) -> Tuple[List[float], float]:
    """Point deepest inside the polygon (distance-transform peak).

    Returns ``(point, fit_quality)``.  Falls back to the vertex centroid
    with low quality when cv2 is unavailable or rasterisation fails;
    the centroid of a concave instance can lie outside it, hence the
    low quality mark.
    """
    if not pts:
        raise DegeneratePredictionError("empty polygon")
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    try:
        import cv2
        import numpy as np
    except Exception:
        return [round(cx, 2), round(cy, 2)], 0.4
    try:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad = 2
        ox, oy = math.floor(min(xs)) - pad, math.floor(min(ys)) - pad
        w = int(math.ceil(max(xs))) - ox + pad + 1
        h = int(math.ceil(max(ys))) - oy + pad + 1
        if w < 3 or h < 3 or w > 8192 or h > 8192:
            return [round(cx, 2), round(cy, 2)], 0.4
        mask = np.zeros((h, w), dtype=np.uint8)
        ring = np.array([[int(round(x - ox)), int(round(y - oy))] for x, y in pts], dtype=np.int32)
        cv2.fillPoly(mask, [ring], 1)
        for hole in holes or []:
            hring = _clean_ring(hole)
            if len(hring) >= 3:
                harr = np.array([[int(round(x - ox)), int(round(y - oy))] for x, y in hring],
                                dtype=np.int32)
                cv2.fillPoly(mask, [harr], 0)
        if not mask.any():
            return [round(cx, 2), round(cy, 2)], 0.4
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        _, peak, _, loc = cv2.minMaxLoc(dist)
        if peak <= 0:
            return [round(cx, 2), round(cy, 2)], 0.4
        return [round(loc[0] + ox, 2), round(loc[1] + oy, 2)], 1.0
    except Exception:
        return [round(cx, 2), round(cy, 2)], 0.4


def _new_id(prefix: str) -> str:
    return "%s_%d_%s" % (prefix, int(time.time() * 1000), uuid.uuid4().hex[:6])


def adapt_prediction(pred: Dict[str, Any], target_type: str, label: str,
                     object_id: Optional[str] = None,
                     source: str = "ai") -> Tuple[AnnotationObject, float]:
    """Convert one prediction to ``target_type``.

    Returns ``(AnnotationObject, fit_quality)`` where fit_quality is
    1.0 for an exact-shape prediction and lower for derived geometry
    (box-rectangle polygon, box-centre point, ...).  Raises
    UnsupportedShapeError / DegeneratePredictionError; never invents
    fallback geometry silently.
    """
    if not isinstance(pred, dict):
        raise DegeneratePredictionError("prediction is not an object")
    target = str(target_type or "").strip().lower()
    if target in UNSUPPORTED_TARGETS or target not in SUPPORTED_TARGETS:
        raise UnsupportedShapeError(
            "AI assisted annotation cannot produce '%s' shapes yet; "
            "no annotation was written." % (target or "?"))
    label = str(label or "").strip()
    if not label:
        raise DegeneratePredictionError("prediction has no label")
    score = _finite(pred.get("score", pred.get("confidence")))
    box = _clean_box(pred)
    polygon = _clean_ring(pred.get("polygon") or pred.get("points"))
    holes = [_clean_ring(h) for h in (pred.get("holes") or [])]
    holes = [h for h in holes if len(h) >= 3 and _ring_area(h) > 0]
    polygon_source = str(pred.get("polygon_source") or "")
    rect_fallback = polygon_source == "box_fallback" or _polygon_is_box_rectangle(polygon, box)

    if target == "bbox":
        if box is None and len(polygon) >= 3:
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            box = [min(xs), min(ys), max(xs), max(ys)]
            if box[2] - box[0] < 1.0 or box[3] - box[1] < 1.0:
                raise DegeneratePredictionError("degenerate bounding box")
            quality = 0.9
        elif box is not None:
            quality = 1.0
        else:
            raise DegeneratePredictionError("prediction has no usable box")
        obj = AnnotationObject(id=object_id or _new_id("bbox"), type="bbox",
                               label=label, bbox=[round(v, 2) for v in box],
                               score=score, source=source)
        return obj, quality

    if target == "polygon":
        if len(polygon) < 3 or _ring_area(polygon) <= 0:
            raise DegeneratePredictionError(
                "prediction has no usable polygon (mask extraction failed); "
                "refusing to write a rectangle as a segmentation polygon")
        if polygon_source == "box_fallback":
            raise DegeneratePredictionError(
                "prediction polygon is a box-rectangle fallback (mask "
                "extraction failed); refusing to write it as a "
                "segmentation polygon")
        quality = 0.35 if rect_fallback else 1.0
        obj = AnnotationObject(id=object_id or _new_id("poly"), type="polygon",
                               label=label, points=polygon, holes=holes,
                               score=score, source=source)
        return obj, quality

    if target == "obb":
        obb = pred.get("obb") if isinstance(pred.get("obb"), dict) else None
        corners = _clean_ring((obb or {}).get("corners"))
        derived_quality = 1.0
        if len(corners) < 4 or _ring_area(corners[:4]) <= 0:
            # A real mask polygon can honestly yield an OBB via
            # minAreaRect; a box alone cannot (angle would be invented).
            if len(polygon) >= 3 and _ring_area(polygon) > 0 and not rect_fallback:
                try:
                    import cv2
                    import numpy as np
                    rect = cv2.minAreaRect(np.array(polygon, dtype=np.float32))
                    corners = [[float(x), float(y)] for x, y in cv2.boxPoints(rect)]
                    obb = {"corners": corners, "cx": float(rect[0][0]),
                           "cy": float(rect[0][1]), "w": float(rect[1][0]),
                           "h": float(rect[1][1]),
                           "angle_deg": float(rect[2]) % 180.0,
                           "method_used": "MIN_AREA_RECT"}
                    derived_quality = 0.8
                except Exception:
                    corners = []
            if len(corners) < 4 or _ring_area(corners[:4]) <= 0:
                raise DegeneratePredictionError(
                    "prediction has no oriented-box geometry; refusing to write "
                    "an axis-aligned rectangle as an OBB")
        corners = corners[:4]
        angle = _finite((obb or {}).get("angle_deg"))
        if angle is None:
            angle = math.degrees(math.atan2(corners[1][1] - corners[0][1],
                                            corners[1][0] - corners[0][0])) % 180.0
        cx = _finite((obb or {}).get("cx"))
        cy = _finite((obb or {}).get("cy"))
        if cx is None or cy is None:
            cx = sum(p[0] for p in corners) / 4.0
            cy = sum(p[1] for p in corners) / 4.0
        w = _finite((obb or {}).get("w"))
        h = _finite((obb or {}).get("h"))
        if w is None or h is None or w <= 0 or h <= 0:
            w = math.hypot(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1])
            h = math.hypot(corners[3][0] - corners[0][0], corners[3][1] - corners[0][1])
        method = str((obb or {}).get("method_used") or "AI")
        if method == "BBOX_FALLBACK":
            raise DegeneratePredictionError(
                "prediction OBB is an axis-aligned fallback; refusing to "
                "write it as an oriented box")
        obb_dict = {"corners": corners, "cx": round(cx, 2), "cy": round(cy, 2),
                    "w": round(w, 2), "h": round(h, 2),
                    "angle_deg": round(angle % 180.0, 4), "method_used": method}
        obj = AnnotationObject(id=object_id or _new_id("obb"), type="obb",
                               label=label, points=corners, obb=obb_dict,
                               angle_deg=obb_dict["angle_deg"],
                               score=score, source=source)
        return obj, derived_quality

    # target == "points": one counting point per instance.
    if len(polygon) >= 3 and _ring_area(polygon) > 0 and not rect_fallback:
        point, quality = polygon_peak_point(polygon, holes)
    elif box is not None:
        point = [round((box[0] + box[2]) / 2.0, 2), round((box[1] + box[3]) / 2.0, 2)]
        quality = 0.5
    elif len(polygon) >= 3 and _ring_area(polygon) > 0:
        point, quality = polygon_peak_point(polygon, holes)
        quality = min(quality, 0.5)
    else:
        raise DegeneratePredictionError("prediction has no usable geometry for a point")
    obj = AnnotationObject(id=object_id or _new_id("points"), type="points",
                           label=label, points=[point], score=score, source=source)
    return obj, quality


def _obj_box(obj: AnnotationObject) -> Optional[List[float]]:
    try:
        box = obj.get_bbox()
    except Exception:
        box = None
    if not box or len(box) < 4:
        return None
    vals = [_finite(v) for v in box[:4]]
    if any(v is None for v in vals):
        return None
    return vals  # type: ignore[return-value]


def _iou(a: List[float], b: List[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def is_near_duplicate(existing: AnnotationObject, candidate: AnnotationObject,
                      iou_threshold: float = 0.9, point_distance: float = 4.0) -> bool:
    """Same label+type and (near-)identical geometry.

    Used when appending AI results so re-running a batch does not stack
    duplicate objects on every frame.
    """
    if existing.type != candidate.type or existing.label != candidate.label:
        return False
    if candidate.type == "points":
        e_pts = existing.points or []
        c_pts = candidate.points or []
        if len(e_pts) == 1 and len(c_pts) == 1:
            return math.hypot(e_pts[0][0] - c_pts[0][0],
                              e_pts[0][1] - c_pts[0][1]) <= point_distance
        return False
    e_box, c_box = _obj_box(existing), _obj_box(candidate)
    if e_box is None or c_box is None:
        return False
    return _iou(e_box, c_box) >= iou_threshold


def append_dedup(objects: List[AnnotationObject],
                 candidates: Sequence[AnnotationObject]) -> Tuple[int, int]:
    """Append candidates that are not near-duplicates. Returns (added, skipped)."""
    added = skipped = 0
    for cand in candidates:
        if any(is_near_duplicate(o, cand) for o in objects):
            skipped += 1
            continue
        objects.append(cand)
        added += 1
    return added, skipped



def interpolate_object(a: AnnotationObject, b: AnnotationObject, t: float) -> AnnotationObject:
    """Type-preserving interpolation between two keyframe objects.

    Geometry is delegated to the shared ``interpolation`` core (the
    single implementation used by the HTTP routes and agent tools);
    this adapter keeps the strict P0 contract on top of it: a type
    mismatch raises UnsupportedShapeError, and a core result that
    would degrade to another shape (or no result at all) raises
    DegeneratePredictionError, so callers skip + count instead of
    writing a downgraded shape.
    """
    if a.type != b.type:
        raise UnsupportedShapeError(
            "cannot interpolate between '%s' and '%s' objects" % (a.type, b.type))
    if a.type in ("mask", "tag", "classification"):
        raise UnsupportedShapeError(
            "interpolation is not supported for '%s' objects" % a.type)
    from interpolation import interpolate_object as _core_interpolate
    result, warnings = _core_interpolate(
        a.to_dict(), b.to_dict(), max(0.0, min(1.0, float(t))))
    if result is None:
        raise DegeneratePredictionError(
            "; ".join(warnings) or
            "keyframe geometry cannot be interpolated")
    if result.get("type") != a.type:
        raise DegeneratePredictionError(
            "interpolated '%s' would degrade to '%s'; refusing to write "
            "the downgraded shape" % (a.type, result.get("type")))
    result["id"] = a.id
    return AnnotationObject.from_dict(result)
