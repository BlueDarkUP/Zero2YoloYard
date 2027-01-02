"""Apply an ImportBundle to Z2YY projects (attach to a video or create one)."""

from __future__ import annotations

import logging
import math
import os
import shutil
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

import config
import database
import file_storage
from annotation_model import (
    AnnotationData,
    AnnotationObject,
    DEFAULT_ATTRIBUTE_SCHEMA,
    cuboid_center,
    cuboid_dimensions,
    cuboid_rotation_y,
    ellipse_from_points,
    normalize_attribute_schema,
)

from .base import ImportBundle, ImportedFrame, ImportedObject, ImportedSequence, image_size


def _unique_description(base: str) -> str:
    existing = {v.get("description") for v in database.get_all_video_list()}
    base = (base or "imported_dataset").strip()[: config.MAX_DESCRIPTION_LENGTH] or "imported_dataset"
    if base not in existing:
        return base
    for i in range(1, 10000):
        suffix = f"_{i}"
        candidate = base[: config.MAX_DESCRIPTION_LENGTH - len(suffix)] + suffix
        if candidate not in existing:
            return candidate
    return f"import_{uuid.uuid4().hex[:8]}"


def _object_signature(obj: AnnotationObject) -> Tuple[Any, ...]:
    """Build a deterministic geometric+label signature for merge-mode deduplication."""
    def _rnd_pts(pts):
        return tuple((round(float(p[0]), 2), round(float(p[1]), 2)) for p in (pts or []) if isinstance(p, (list, tuple)) and len(p) >= 2)
    bbox = tuple(round(float(v), 2) for v in obj.bbox) if obj.bbox else ()
    def _safe_round(value):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return round(number, 2) if math.isfinite(number) else 0.0
    ell = tuple(_safe_round(obj.ellipse.get(k, 0)) for k in ("cx", "cy", "rx", "ry", "rotation")) if isinstance(obj.ellipse, dict) else ()
    cub = ()
    if isinstance(obj.cuboid, dict):
        # Canonical readers only: a retained malformed center/
        # dimensions/rotation_y (tolerated when 8 projected points
        # carry the geometry) must not crash merge deduplication.
        center = cuboid_center(obj.cuboid) or ()
        dims = cuboid_dimensions(obj.cuboid) or ()
        if dims and not all(math.isfinite(v) for v in dims):
            dims = ()
        cub = (tuple(_safe_round(v) for v in center),
               tuple(_safe_round(v) for v in dims),
               _safe_round(cuboid_rotation_y(obj.cuboid) or 0))
    return (obj.type, obj.label, bbox, _rnd_pts(obj.points), ell, cub)


def imported_object_to_annotation(obj: ImportedObject) -> AnnotationObject:
    object_id = f"imp_{uuid.uuid4().hex[:12]}"
    angle_deg = obj.rotation
    obb_meta = None
    if obj.type == "obb" and obj.points and len(obj.points) >= 4:
        pts = [[float(p[0]), float(p[1])] for p in obj.points[:4]]
        dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
        computed_angle = round(math.degrees(math.atan2(dy, dx)) % 180.0, 2)
        if angle_deg is None or float(angle_deg) == 0.0:
            angle_deg = computed_angle
        else:
            angle_deg = round(float(angle_deg) % 180.0, 2)
        w = round(math.hypot(dx, dy), 2)
        h = round(math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]), 2)
        cx = round(sum(p[0] for p in pts) / 4.0, 2)
        cy = round(sum(p[1] for p in pts) / 4.0, 2)
        obb_meta = {
            "corners": pts,
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "angle_deg": angle_deg,
        }
    annotation = AnnotationObject(
        id=object_id,
        type=obj.type,
        label=obj.label,
        bbox=obj.bbox,
        points=obj.points or None,
        ellipse=obj.ellipse,
        cuboid=obj.cuboid,
        obb=obb_meta,
        angle_deg=angle_deg if obj.type == "obb" else None,
        keypoints=obj.keypoints,
        holes=obj.holes or None,
        attributes=obj.attributes,
        z_order=obj.z_order,
        occluded=obj.occluded,
        outside=obj.outside,
        rotation=angle_deg if obj.type == "obb" else obj.rotation,
        group=obj.group,
        source=obj.source or "import",
        score=obj.score,
        track_id=obj.track_id,
        point_cloud=obj.point_cloud,
    )
    return annotation


def _apply_schemas(video_uuid: str, bundle: ImportBundle,
                   class_names: Iterable[str]) -> None:
    for label in class_names:
        schema = bundle.attribute_schemas.get(label)
        if schema is None:
            schema = normalize_attribute_schema(DEFAULT_ATTRIBUTE_SCHEMA)
        try:
            database.set_class_attribute_schema(label, schema, video_uuid=video_uuid)
        except Exception as exc:
            logging.warning(f"Failed to store attribute schema for {label}: {exc}")


def _attach_pointcloud(video_uuid: str, frame_number: int,
                       imported: ImportedFrame) -> Optional[str]:
    source = imported.point_cloud_path
    if not source or not os.path.exists(source):
        return None
    ext = os.path.splitext(source)[1].lower() or ".pcd"
    dest = file_storage.get_pointcloud_path(video_uuid, frame_number, ext)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.abspath(source) != os.path.abspath(dest):
        shutil.copy2(source, dest)
    database.set_frame_pointcloud_path(video_uuid, frame_number, dest)
    return dest


def attach_to_video(bundle: ImportBundle, video_uuid: str,
                    *, merge_mode: str = "replace", frame_offset: int = 0,
                    max_frames: int = 0) -> Dict[str, Any]:
    video = database.get_video_entity(video_uuid)
    if not video:
        raise ValueError(f"Target video not found: {video_uuid}")
    frame_count = int(video.get("frame_count") or 0)
    sequence = bundle.sequences[0] if bundle.sequences else None
    if sequence is None:
        raise ValueError("Import bundle contains no sequences")
    pending = []
    warnings: List[str] = []
    classes = set(bundle.classes)
    objects_count = 0
    imported_frames = 0
    for index, imported in enumerate(sequence.frames):
        if max_frames and imported_frames >= max_frames:
            warnings.append(f"Stopped at max_frames={max_frames}")
            break
        frame_number = int(imported.frame_number) + int(frame_offset)
        if frame_number < 0 or (frame_count and frame_number >= frame_count):
            warnings.append(f"Frame {frame_number} out of range (0..{frame_count - 1})")
            continue
        annotations = [imported_object_to_annotation(o) for o in imported.objects]
        objects_count += len(annotations)
        if merge_mode == "merge":
            existing = database.get_frame_annotations(video_uuid, frame_number)
            if existing:
                base = AnnotationData.from_dict(existing)
                seen_sigs = {_object_signature(o) for o in base.objects}
                for cand in annotations:
                    sig = _object_signature(cand)
                    if sig not in seen_sigs:
                        base.objects.append(cand)
                        seen_sigs.add(sig)
                for cls in imported.classifications:
                    if cls not in base.classifications:
                        base.classifications.append(cls)
                ann = base
            else:
                ann = AnnotationData(objects=annotations, classifications=imported.classifications)
        else:
            ann = AnnotationData(objects=annotations, classifications=imported.classifications)
        for obj in ann.objects:
            if obj.label:
                classes.add(obj.label)
        for cls in ann.classifications:
            classes.add(cls)
        ann.assign_z_orders()
        pending.append((frame_number, ann.to_json()))
        imported_frames += 1
        if imported.point_cloud_path:
            _attach_pointcloud(video_uuid, frame_number, imported)
    written = database.bulk_save_frame_annotations(video_uuid, pending, user="importer")
    _apply_schemas(video_uuid, bundle, sorted(classes))
    database.update_video_status(video_uuid, "READY")
    return {
        "video_uuid": video_uuid,
        "mode": "attach",
        "frames_imported": imported_frames,
        "frames_written": written,
        "objects": objects_count,
        "classes": sorted(classes),
        "warnings": bundle.warnings + warnings,
        "format": bundle.format_key,
    }


def _copy_or_link(src: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        return
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _infer_annotation_type_from_sequence(sequence: ImportedSequence) -> str:
    shape_types = set()
    has_cls = False
    for fr in sequence.frames:
        for obj in (fr.objects or []):
            t = getattr(obj, "type", None) or (obj.get("type") if isinstance(obj, dict) else None)
            if t:
                shape_types.add(str(t).lower())
        if getattr(fr, "classifications", None):
            has_cls = True
    if not shape_types:
        return "classification" if has_cls else (sequence.annotation_type or "mixed")
    if len(shape_types) > 1:
        return "mixed"
    only_type = next(iter(shape_types))
    mapping = {
        "bbox": "detection",
        "polygon": "segmentation",
        "obb": "obb",
        "keypoint": "pose",
        "polyline": "polyline",
        "points": "points",
        "ellipse": "ellipse",
        "cuboid": "cuboid",
    }
    return mapping.get(only_type, sequence.annotation_type or "mixed")


def _create_video_from_sequence(sequence: ImportedSequence, options: Dict[str, Any],
                                bundle: ImportBundle) -> Dict[str, Any]:
    description_base = options.get("project_name") or options.get("dataset_name") or sequence.name
    description = _unique_description(f"{description_base}_{sequence.name}" if description_base != sequence.name
                                      else sequence.name)
    annotation_type = options.get("annotation_type") or _infer_annotation_type_from_sequence(sequence)
    warnings: List[str] = []
    frames_sorted = sorted(sequence.frames, key=lambda f: f.frame_number)
    has_media = any(f.image_path or f.image_bytes for f in frames_sorted)
    if sequence.video_path and os.path.exists(sequence.video_path) and not has_media:
        # Video-backed project: raw video + GOP index.
        video_uuid = database.create_video_entry(
            description, os.path.basename(sequence.video_path),
            os.path.getsize(sequence.video_path), int(time.time() * 1000),
            annotation_type=annotation_type, storage_mode="video",
            source_filename=os.path.basename(sequence.video_path))
        dest_video = file_storage.get_video_path(video_uuid)
        os.makedirs(os.path.dirname(dest_video), exist_ok=True)
        shutil.copy2(sequence.video_path, dest_video)
        from video_index import get_video_index_service
        summary = get_video_index_service().finalize_indexed_video(video_uuid, video_path=dest_video)
        result = attach_to_video(bundle, video_uuid, merge_mode="replace",
                                 max_frames=int(options.get("max_frames") or 0))
        result.update({
            "mode": "video_indexed", "description": description,
            "frame_count": summary.get("frame_count"),
            "keyframe_count": summary.get("keyframe_count"),
        })
        return result

    if not has_media:
        raise ValueError(
            f"Sequence '{sequence.name}' contains annotations but no image/video media. "
            "Choose an existing target video for this format, or provide its media folder.")

    # Image-sequence project: store frames and annotations.
    video_uuid = database.create_video_entry(
        description, f"{sequence.name}.frames", 0, int(time.time() * 1000),
        annotation_type=annotation_type, storage_mode="frames",
        source_filename=sequence.name)
    frame_count = len(frames_sorted)
    width = int(sequence.width or 0)
    height = int(sequence.height or 0)
    pending = []
    classes = set(bundle.classes)
    objects_count = 0
    for index, imported in enumerate(frames_sorted):
        width = width or int(imported.width or 0)
        height = height or int(imported.height or 0)
        data = imported.image_bytes
        if not data and imported.image_path and os.path.exists(imported.image_path):
            ext = os.path.splitext(imported.image_path)[1].lower()
            dest = file_storage.get_frame_path(video_uuid, index)
            if ext not in (".jpg", ".jpeg"):
                # Normalize uncommon image formats to JPEG for the frame store.
                try:
                    import cv2
                    image = cv2.imread(imported.image_path)
                    if image is not None:
                        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        if ok:
                            file_storage.save_frame_image(video_uuid, index, buf.tobytes())
                except Exception:
                    _copy_or_link(imported.image_path, dest)
            else:
                _copy_or_link(imported.image_path, dest)
            if not width or not height:
                width, height = image_size(imported.image_path)
        elif data:
            file_storage.save_frame_image(video_uuid, index, data)
        annotations = [imported_object_to_annotation(o) for o in imported.objects]
        objects_count += len(annotations)
        for obj in annotations:
            if obj.label:
                classes.add(obj.label)
        for cls in imported.classifications:
            classes.add(cls)
        ann = AnnotationData(objects=annotations, classifications=imported.classifications,
                             is_ambiguous=bool(imported.attributes.get("is_ambiguous")))
        ann.assign_z_orders()
        pending.append((index, ann.to_json()))
        if imported.point_cloud_path:
            _attach_pointcloud(video_uuid, index, imported)

    database.bulk_insert_frame_rows(video_uuid, list(range(frame_count)))
    written = database.bulk_save_frame_annotations(video_uuid, pending, user="importer")
    # Actual frame files on disk, not the sequence length: frames
    # without media must not inflate the extracted count.
    database.recount_extracted_frame_count(video_uuid)
    with database.engine.begin() as conn:
        from sqlalchemy import text
        conn.execute(
            text("""UPDATE videos SET width=:w, height=:h, fps=:fps, status='READY',
                    frame_count=:fc, included_frame_count=:fc WHERE video_uuid=:u"""),
            {"w": width or 0, "h": height or 0, "fps": float(sequence.fps or 0),
             "fc": frame_count, "u": video_uuid}
        )
    _apply_schemas(video_uuid, bundle, sorted(classes))
    return {
        "video_uuid": video_uuid,
        "mode": "frames",
        "description": description,
        "frames_imported": frame_count,
        "frames_written": written,
        "objects": objects_count,
        "classes": sorted(classes),
        "warnings": bundle.warnings + warnings,
        "format": bundle.format_key,
    }


def apply_bundle(bundle: ImportBundle, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    options = options or {}
    target_video_uuid = options.get("target_video_uuid")
    merge_mode = str(options.get("merge_mode") or "replace").lower()
    frame_offset = int(options.get("frame_offset") or 0)
    max_frames = int(options.get("max_frames") or 0)
    if not bundle.sequences:
        raise ValueError("Import bundle contains no sequences")
    if target_video_uuid:
        result = attach_to_video(bundle, target_video_uuid, merge_mode=merge_mode,
                                 frame_offset=frame_offset, max_frames=max_frames)
        results = [result]
    else:
        results = []
        for sequence in bundle.sequences:
            results.append(_create_video_from_sequence(sequence, options, bundle))
    total_frames = sum(r.get("frames_imported", 0) for r in results)
    total_objects = sum(r.get("objects", 0) for r in results)
    return {
        "success": True,
        "format": bundle.format_key,
        "videos": results,
        "video_count": len(results),
        "frames_imported": total_frames,
        "objects": total_objects,
        "classes": bundle.classes,
        "warnings": bundle.warnings,
        "attribute_schemas": bundle.attribute_schemas,
    }


def import_from_source(format_key: str, source_path: str,
                       options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    options = options or {}
    from . import detect_format, get_importer
    if not format_key or format_key == "auto":
        format_key = detect_format(source_path)
    if not format_key:
        raise ValueError("Could not auto-detect annotation format; please select one explicitly")
    importer = get_importer(format_key)
    bundle = importer.parse(source_path, options)
    result = apply_bundle(bundle, options)
    result["resolved_format"] = format_key
    result["format_name"] = importer.display_name
    return result
