"""Task / Project Backup & Restore (CVAT-style bundle).

Bundle layout::

    manifest.json                 # format/version/checksums/entities summary
    entities.json                 # videos, tasks, datasets, class registries
    annotations.jsonl.gz          # one JSON row per non-empty frame
    data/videos/<uuid>.mp4
    data/frames/<uuid>/*.jpg
    data/video_index/<uuid>/{manifest.jsonl,index.json,gop_index.json.gz}
    data/pointclouds/<uuid>/*
    data/datasets/<uuid>.zip

Restore validates checksums, remaps UUIDs on collision, copies media back into
``local_storage`` and rebuilds derived label indexes.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
import shutil
import time
import uuid
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import config
import database
import file_storage

BACKUP_FORMAT = "z2yy_backup"
BACKUP_VERSION = 1
APP_VERSION = "2026.11"

COL_VIDEO_FIELDS = [
    "video_uuid", "description", "video_filename", "file_size", "create_time_ms",
    "status", "status_message", "width", "height", "fps", "frame_count",
    "extracted_frame_count", "included_frame_count", "labeled_frame_count",
    "last_pre_annotation_info", "annotation_type", "keypoint_schema",
    "storage_mode", "source_filename", "indexed_at_ms", "chunk_size", "index_status",
]
TASK_FIELDS = [
    "task_uuid", "video_uuid", "assigned_to", "description", "start_frame", "end_frame",
    "status", "create_time_ms", "reviewer", "review_status", "review_notes", "priority",
    "submitted_at", "reviewed_at",
]
DATASET_FIELDS = [
    "dataset_uuid", "description", "video_uuids", "create_time_ms", "status",
    "status_message", "zip_path", "sorted_label_list", "eval_percent", "test_percent",
    "export_format", "export_options", "augmentation_options",
]


def _sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _backup_path(backup_uuid: str) -> str:
    safe_uuid = file_storage.validate_safe_id(backup_uuid, "backup_uuid")
    return file_storage.safe_join(os.path.join(config.STORAGE_DIR, "backups"), f"{safe_uuid}.zip")


def _row_for_json(row: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def _unique_description(engine_or_conn, base: str) -> str:
    base = (base or "restored")[: config.MAX_DESCRIPTION_LENGTH]
    if hasattr(engine_or_conn, "connect"):
        with engine_or_conn.connect() as conn:
            existing = {r[0] for r in conn.execute(
                database.text("SELECT description FROM videos")).fetchall()}
    else:
        existing = {r[0] for r in engine_or_conn.execute(
            database.text("SELECT description FROM videos")).fetchall()}
    if base not in existing:
        return base
    for i in range(1, 10000):
        suffix = f"_r{i}"
        candidate = base[: config.MAX_DESCRIPTION_LENGTH - len(suffix)] + suffix
        if candidate not in existing:
            return candidate
    return f"restored_{uuid.uuid4().hex[:6]}"


def _unique_dataset_description(engine_or_conn, base: str) -> str:
    base = (base or "restored_dataset")[: config.MAX_DESCRIPTION_LENGTH]
    if hasattr(engine_or_conn, "connect"):
        with engine_or_conn.connect() as conn:
            existing = {r[0] for r in conn.execute(
                database.text("SELECT description FROM datasets")).fetchall()}
    else:
        existing = {r[0] for r in engine_or_conn.execute(
            database.text("SELECT description FROM datasets")).fetchall()}
    if base not in existing:
        return base
    for i in range(1, 10000):
        suffix = f"_r{i}"
        candidate = base[: config.MAX_DESCRIPTION_LENGTH - len(suffix)] + suffix
        if candidate not in existing:
            return candidate
    return f"restored_ds_{uuid.uuid4().hex[:6]}"


# ==================== EXPORT ====================

def _iter_frame_rows(video_uuid: str):
    with database.engine.connect() as conn:
        result = conn.execute(
            database.text("""
                SELECT frame_number, annotations_json, bboxes_text, tags,
                       pointcloud_path, include_frame_in_dataset, version,
                       updated_at_ms, last_modified_by
                FROM video_frames
                WHERE video_uuid = :u AND (
                    (annotations_json IS NOT NULL AND TRIM(annotations_json) != ''
                     AND annotations_json NOT LIKE '%"objects": [], "classifications": []%')
                    OR (bboxes_text IS NOT NULL AND TRIM(bboxes_text) != '')
                    OR (tags IS NOT NULL AND tags != '[]' AND TRIM(tags) != '')
                    OR pointcloud_path IS NOT NULL
                    OR include_frame_in_dataset = 0
                )
                ORDER BY frame_number ASC
            """),
            {"u": video_uuid}
        )
        for row in result:
            yield dict(row._mapping)


def _select_entities(scope: str, video_uuids: Optional[List[str]],
                     task_uuids: Optional[List[str]]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    videos = []
    explicit_videos = bool(video_uuids)
    explicit_tasks = bool(task_uuids)
    if video_uuids:
        for vu in video_uuids:
            v = database.get_video_entity(vu)
            if v:
                videos.append(v)
    if task_uuids:
        for tu in task_uuids:
            task = database.get_task_entity(tu)
            if task:
                v = database.get_video_entity(task["video_uuid"])
                if v and v["video_uuid"] not in {x["video_uuid"] for x in videos}:
                    videos.append(v)
    if not videos:
        if explicit_videos or explicit_tasks:
            raise ValueError("No matching videos/tasks found for specified backup scope.")
        videos = database.get_all_video_list()
    video_ids = {v["video_uuid"] for v in videos}

    tasks = [t for t in database.get_all_tasks() if t["video_uuid"] in video_ids]
    if task_uuids:
        wanted = set(task_uuids)
        matched_tasks = [t for t in tasks if t["task_uuid"] in wanted]
        if not matched_tasks:
            raise ValueError("No matching tasks found for specified task_uuids.")
        tasks = matched_tasks

    datasets = []
    for ds in database.get_dataset_list():
        try:
            refs = set(json.loads(ds.get("video_uuids") or "[]"))
        except Exception:
            refs = set()
        if refs & video_ids:
            datasets.append(ds)
    return videos, tasks, datasets


def export_backup(backup_uuid: str, scope: str = "project",
                  video_uuids: Optional[List[str]] = None,
                  task_uuids: Optional[List[str]] = None,
                  options: Optional[Dict[str, Any]] = None,
                  created_by: str = "system",
                  progress=None) -> Dict[str, Any]:
    options = options or {}
    media_mode = str(options.get("media_mode") or "full").lower()  # full | annotations | none
    include_dataset_archives = bool(options.get("include_dataset_archives", False))
    include_raw_videos = bool(options.get("include_raw_videos", True))
    videos, tasks, datasets = _select_entities(scope, video_uuids, task_uuids)
    if not videos:
        raise ValueError("No videos selected for backup")
    video_ids = {v["video_uuid"] for v in videos}

    def status(message):
        database.update_backup_archive(backup_uuid, status="RUNNING", message=message)
        if progress:
            progress(message)

    status(f"Packing {len(videos)} video(s)...")
    zip_path = _backup_path(backup_uuid)
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    tmp_zip = zip_path + ".tmp"
    checksums: Dict[str, str] = {}
    counters = {"videos": 0, "frames": 0, "media_files": 0, "bytes": 0}

    def add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes):
        zf.writestr(arcname, data)
        checksums[arcname] = _sha256_bytes(data)
        counters["bytes"] += len(data)

    storage_root_real = os.path.realpath(config.STORAGE_DIR)

    def _is_safe_storage_file(src: str) -> bool:
        if not src or os.path.islink(src) or not os.path.exists(src):
            return False
        real_src = os.path.realpath(src)
        try:
            return os.path.commonpath([storage_root_real, real_src]) == storage_root_real
        except ValueError:
            return False

    def add_file(zf: zipfile.ZipFile, arcname: str, src: str):
        if not _is_safe_storage_file(src):
            return False
        zf.write(src, arcname)
        checksums[arcname] = _sha256_file(src)
        counters["media_files"] += 1
        counters["bytes"] += os.path.getsize(src)
        return True

    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            entities = {
                "videos": [_row_for_json(v) for v in videos],
                "tasks": [{k: t.get(k) for k in TASK_FIELDS} for t in tasks],
                "datasets": [{k: ds.get(k) for k in DATASET_FIELDS} for ds in datasets],
                "review_logs": [],
                "class_labels": {},
            }
            for task in tasks:
                entities["review_logs"].extend(database.get_review_logs(task["task_uuid"], limit=10000))
            for video in videos:
                entities["class_labels"][video["video_uuid"]] = database.get_video_class_registry(video["video_uuid"])

            # --- media (raw videos, extracted frames, GOP indexes, point clouds)
            for video in videos:
                vu = video["video_uuid"]
                storage_mode = video.get("storage_mode") or "frames"
                if media_mode != "none":
                    if include_raw_videos:
                        video_path = file_storage.get_video_path(vu)
                        if os.path.exists(video_path):
                            add_file(zf, f"data/videos/{vu}.mp4", video_path)
                    index_dir = os.path.join(config.STORAGE_DIR, "video_index", vu)
                    if storage_mode == "video" and os.path.isdir(index_dir):
                        for name in ("manifest.jsonl", "index.json", "gop_index.json.gz"):
                            src = os.path.join(index_dir, name)
                            if os.path.exists(src):
                                add_file(zf, f"data/video_index/{vu}/{name}", src)
                    frame_dir = file_storage.get_frame_dir(vu)
                    if storage_mode != "video" and os.path.isdir(frame_dir) and not os.path.islink(frame_dir):
                        annotated_numbers = set()
                        if media_mode == "annotations":
                            annotated_numbers = {r["frame_number"] for r in _iter_frame_rows(vu)}
                        for name in sorted(os.listdir(frame_dir)):
                            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                                continue
                            if media_mode == "annotations" and annotated_numbers:
                                try:
                                    number = int("".join(ch for ch in name if ch.isdigit()) or -1)
                                except ValueError:
                                    number = -1
                                if number not in annotated_numbers:
                                    continue
                            add_file(zf, f"data/frames/{vu}/{name}",
                                     os.path.join(frame_dir, name))
                    # point cloud files
                    for pc in _iter_pointcloud_paths(vu):
                        if pc and os.path.exists(pc):
                            add_file(zf, f"data/pointclouds/{vu}/{os.path.basename(pc)}", pc)

            # --- annotations (non-empty frame rows)
            annotations_buffer = io.BytesIO()
            with gzip.GzipFile(fileobj=annotations_buffer, mode="wb", mtime=0) as gz:
                for video in videos:
                    vu = video["video_uuid"]
                    for row in _iter_frame_rows(vu):
                        row["video_uuid"] = vu
                        gz.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                        counters["frames"] += 1
            add_bytes(zf, "annotations.jsonl.gz", annotations_buffer.getvalue())

            # --- dataset archives
            if include_dataset_archives:
                for ds in datasets:
                    zip_src = ds.get("zip_path")
                    if zip_src and os.path.exists(zip_src):
                        add_file(zf, f"data/datasets/{ds['dataset_uuid']}.zip", zip_src)

            entities_bytes = json.dumps(entities, ensure_ascii=False, indent=2).encode("utf-8")
            add_bytes(zf, "entities.json", entities_bytes)

            manifest = {
                "format": BACKUP_FORMAT,
                "version": BACKUP_VERSION,
                "app_version": APP_VERSION,
                "scope": scope,
                "created_by": created_by,
                "created_at_ms": int(time.time() * 1000),
                "options": {
                    "media_mode": media_mode,
                    "include_raw_videos": include_raw_videos,
                    "include_dataset_archives": include_dataset_archives,
                },
                "summary": {
                    "videos": len(videos),
                    "tasks": len(tasks),
                    "datasets": len(datasets),
                    "annotated_frames": counters["frames"],
                    "media_files": counters["media_files"],
                    "bytes": counters["bytes"],
                },
                "entities": {
                    "video_uuids": [v["video_uuid"] for v in videos],
                    "task_uuids": [t["task_uuid"] for t in tasks],
                    "dataset_uuids": [d["dataset_uuid"] for d in datasets],
                },
                "checksums": checksums,
            }
            zf.writestr("manifest.json",
                        json.dumps(manifest, ensure_ascii=False, indent=2))
        os.replace(tmp_zip, zip_path)
        file_size = os.path.getsize(zip_path)
        database.update_backup_archive(
            backup_uuid, status="READY", message="Backup completed",
            file_path=zip_path, file_size=file_size,
            manifest_json=json.dumps(manifest, ensure_ascii=False))
        return {"backup_uuid": backup_uuid, "file_path": zip_path,
                "file_size": file_size, "manifest": manifest}
    except Exception:
        if os.path.exists(tmp_zip):
            os.remove(tmp_zip)
        raise


def _iter_pointcloud_paths(video_uuid: str):
    with database.engine.connect() as conn:
        rows = conn.execute(
            database.text("SELECT pointcloud_path FROM video_frames "
                          "WHERE video_uuid = :u AND pointcloud_path IS NOT NULL"),
            {"u": video_uuid}
        ).fetchall()
    for row in rows:
        if row[0]:
            yield row[0]


# ==================== INSPECT / VALIDATE ====================

def inspect_backup(zip_path: str) -> Dict[str, Any]:
    if not os.path.exists(zip_path):
        raise ValueError(f"Backup file not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            raise ValueError("Not a valid Z2YY backup: manifest.json is missing")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("format") != BACKUP_FORMAT:
            raise ValueError(f"Unsupported backup format: {manifest.get('format')}")
        if int(manifest.get("version", 0)) > BACKUP_VERSION:
            raise ValueError(f"Backup version {manifest.get('version')} is newer than supported {BACKUP_VERSION}")
        return {
            "manifest": manifest,
            "zip_path": zip_path,
            "file_size": os.path.getsize(zip_path),
            "entry_count": len(names),
            "has_annotations": "annotations.jsonl.gz" in names,
            "has_entities": "entities.json" in names,
        }


def validate_checksums(zip_path: str, manifest: Optional[Dict[str, Any]] = None,
                       progress=None) -> Dict[str, Any]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        if manifest is None:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        checksums = manifest.get("checksums")
        if not isinstance(checksums, dict) or not checksums:
            return {
                "ok": False,
                "checked": 0,
                "failures": [{"path": "manifest.json", "error": "missing_checksums"}],
            }
        failures = []
        checked = 0
        for arcname, expected in checksums.items():
            try:
                info = zf.getinfo(arcname)
            except KeyError:
                failures.append({"path": arcname, "error": "missing"})
                continue
            digest = hashlib.sha256()
            with zf.open(info, "r") as fh:
                while True:
                    block = fh.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
            actual = digest.hexdigest()
            checked += 1
            if actual != expected:
                failures.append({"path": arcname, "error": "checksum_mismatch",
                                 "expected": expected, "actual": actual})
            if progress and checked % 50 == 0:
                progress(f"Verified {checked}/{len(checksums)} files")
        archive_files = {
            info.filename
            for info in zf.infolist()
            if not info.is_dir() and info.filename != "manifest.json"
        }
        for arcname in sorted(archive_files - set(checksums.keys())):
            failures.append({"path": arcname, "error": "missing_from_checksums"})
        return {"ok": not failures, "checked": checked, "failures": failures}


# ==================== RESTORE ====================

def _map_uuid(old: str, policy: str, existing: Set[str]) -> Optional[str]:
    if old not in existing:
        return old
    if policy == "skip":
        return None
    if policy == "overwrite":
        return old
    return uuid.uuid4().hex


def _safe_arcname(name: str) -> bool:
    if not isinstance(name, str) or not name or "\x00" in name:
        return False
    if os.path.isabs(name):
        return False
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("\\"):
        return False
    parts = normalized.split("/")
    if ".." in parts:
        return False
    if parts and ":" in parts[0]:
        return False
    return True



def _atomic_write_bytes(dest: str, data: bytes) -> None:
    """Write media atomically (tmp in same dir + os.replace) so a
    concurrent reader/ensure never sees a half-written file."""
    import threading as _threading
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = f"{dest}.tmp{os.getpid()}-{_threading.get_ident()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dest)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _normalize_annotation_row(row: Dict[str, Any], annotation_type: Optional[str] = None):
    """Run a restored/preserved frame row through the dual-write
    normalization so a backup cannot reintroduce residue (duplicate ids,
    bbox shadows, stale projections). Returns (row, warning): row is
    None when the frame must be skipped whole (corrupt or invalid
    annotations_json); the caller records the warning."""
    try:
        ann_data, canon_aj, canon_bt, canon_tags, _report = database.normalize_frame_payload(
            row.get("annotations_json"), row.get("bboxes_text"), row.get("tags"),
            annotation_type)
    except database.CorruptAnnotationsError as exc:
        return None, f"corrupt annotations_json skipped: {exc}"
    errors = ann_data.validate()
    if errors:
        return None, f"invalid annotations skipped: {errors[0]}"
    normalized = dict(row)
    normalized["annotations_json"] = canon_aj
    normalized["bboxes_text"] = canon_bt
    normalized["tags"] = canon_tags
    return normalized, None

def restore_backup(backup_uuid: str, zip_path: Optional[str] = None,
                   options: Optional[Dict[str, Any]] = None,
                   progress=None) -> Dict[str, Any]:
    options = options or {}
    policy = str(options.get("conflict_policy") or "duplicate").lower()
    if policy not in ("duplicate", "overwrite", "skip"):
        policy = "duplicate"
    verify = bool(options.get("verify_checksums", True))
    restore_media = bool(options.get("restore_media", True))
    zip_path = zip_path or _backup_path(backup_uuid)

    def status(message):
        if backup_uuid:
            database.update_backup_archive(backup_uuid, status="RESTORING", message=message)
        if progress:
            progress(message)

    status("Validating backup bundle...")
    info = inspect_backup(zip_path)
    manifest = info["manifest"]
    if verify:
        checks = validate_checksums(zip_path, manifest)
        if not checks["ok"]:
            raise ValueError(f"Backup checksum validation failed: {checks['failures'][:5]}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if not _safe_arcname(name):
                raise ValueError(f"Unsafe path in backup archive: {name}")
        entities = json.loads(zf.read("entities.json").decode("utf-8")) if "entities.json" in zf.namelist() else {}
        source_videos = entities.get("videos", [])
        source_tasks = entities.get("tasks", [])
        source_datasets = entities.get("datasets", [])
        class_labels = entities.get("class_labels", {})
        review_logs = entities.get("review_logs", [])

        # Pre-validate and parse ALL annotation rows in memory BEFORE mutating DB or media
        parsed_annotations: List[Tuple[str, int, Dict[str, Any]]] = []
        if "annotations.jsonl.gz" in zf.namelist():
            raw_ann = zf.read("annotations.jsonl.gz")
            with gzip.GzipFile(fileobj=io.BytesIO(raw_ann), mode="rb") as gz:
                for line in gz:
                    if not line.strip():
                        continue
                    row = json.loads(line.decode("utf-8"))
                    if not isinstance(row, dict):
                        raise ValueError("Invalid annotation row in backup archive: expected JSON object.")
                    old_vu = row.pop("video_uuid", None)
                    fn = int(row.pop("frame_number", 0))
                    parsed_annotations.append((old_vu, fn, row))

        existing_video_ids = {v["video_uuid"] for v in database.get_all_video_list()}
        existing_task_ids = {t["task_uuid"] for t in database.get_all_tasks()}
        existing_dataset_ids = {d["dataset_uuid"] for d in database.get_dataset_list()}

        video_map: Dict[str, str] = {}
        skipped_videos: Set[str] = set()
        warnings: List[str] = []
        if not restore_media:
            warnings.append("restore_media=False: media files were not restored.")
        for video in source_videos:
            old = video.get("video_uuid")
            file_storage.validate_safe_id(old, "video_uuid")
            new = _map_uuid(old, policy, existing_video_ids)
            if new is None:
                skipped_videos.add(old)
                warnings.append(f"Skipped existing video {old} due to conflict_policy='skip'.")
                continue
            file_storage.validate_safe_id(new, "video_uuid")
            video_map[old] = new

        # Stage overwritten media so it can be restored if anything fails
        import tempfile as _tempfile
        rollback_dir = _tempfile.mkdtemp(prefix="z2yy_restore_rb_")
        staged_moves: List[Tuple[str, str]] = []
        created_paths: List[str] = []
        namelist = zf.namelist()
        namelist_set = set(namelist)

        def _stage_existing(path: str, tag: str) -> None:
            if os.path.exists(path) or os.path.islink(path):
                dst = os.path.join(rollback_dir, tag)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(path, dst)
                staged_moves.append((dst, path))

        # Hold the same per-video lock ensure/materialize/rebuild use
        # for the whole stage -> write -> commit sequence, so no frame
        # can be decoded from (or materialized into) a half-restored
        # video.  Released in the finally below, after invalidation.
        from video_index.service import get_video_index_service
        _index_service = get_video_index_service()
        _video_locks = [_index_service.video_lock(u)
                        for u in sorted(set(video_map.values()))]
        _acquired_locks = []
        source_replaced: Set[str] = set()
        # Which single-arc mismatches were staged away, per old uuid:
        # 'index' = video replaced without index, 'video' = index
        # replaced without video.  The stale counterpart must not
        # survive next to the new source.
        _source_mismatch: Dict[str, str] = {}
        try:
            for _lock in _video_locks:
                _lock.acquire()
                _acquired_locks.append(_lock)
            info_by_name = {info.filename: info for info in zf.infolist()}
            _img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif')
            for old, new in video_map.items():
                if policy == "overwrite" and old in existing_video_ids:
                    v_info = info_by_name.get(f"data/videos/{old}.mp4")
                    has_video_arc = restore_media and v_info is not None and not v_info.is_dir() and v_info.file_size > 0
                    has_frames_arc = restore_media and any(
                        n.startswith(f"data/frames/{old}/")
                        and not info_by_name[n].is_dir()
                        and info_by_name[n].file_size > 0
                        and n.lower().endswith(_img_exts)
                        for n in namelist
                    )
                    has_index_arc = restore_media and any(
                        n.startswith(f"data/video_index/{old}/")
                        and not info_by_name[n].is_dir()
                        and info_by_name[n].file_size > 0
                        for n in namelist
                    )
                    has_pc_arc = restore_media and any(
                        n.startswith(f"data/pointclouds/{old}/")
                        and not info_by_name[n].is_dir()
                        and info_by_name[n].file_size > 0
                        for n in namelist
                    )

                    orig_video = file_storage.get_video_path(old)
                    if has_video_arc:
                        _stage_existing(orig_video, f"videos/{old}.mp4")
                    elif os.path.exists(orig_video):
                        warnings.append(f"Backup contains no video file for {old}; preserved existing local video.")

                    if has_video_arc or has_index_arc:
                        source_replaced.add(old)
                    orig_frames = file_storage.get_frame_dir(old)
                    partial_frame_overwrite = False
                    if old in source_replaced:
                        # The video/index source is being replaced, so
                        # every local frames/ file is derived from the
                        # old source (or appended against it): stage
                        # the whole directory, never partially retain
                        # old frames next to the new source.  Only
                        # frame files actually in the backup return.
                        _stage_existing(orig_frames, f"frames/{old}")
                    elif has_frames_arc:
                        arc_frame_names = [
                            os.path.basename(n) for n in namelist
                            if n.startswith(f"data/frames/{old}/")
                            and not info_by_name[n].is_dir()
                            and info_by_name[n].file_size > 0
                            and n.lower().endswith(_img_exts)
                        ]
                        arc_frame_count = len(arc_frame_names)
                        if os.path.isdir(orig_frames):
                            local_frame_count = sum(
                                1 for fn_name in os.listdir(orig_frames)
                                if fn_name.lower().endswith(_img_exts)
                            )
                            if arc_frame_count < local_frame_count:
                                partial_frame_overwrite = True
                                warnings.append(
                                    f"Backup contains {arc_frame_count} frame image(s) for video {old}, "
                                    f"preserving {local_frame_count - arc_frame_count} existing local frame(s) not in backup."
                                )
                                for fname in arc_frame_names:
                                    fpath = file_storage.safe_join(orig_frames, fname)
                                    if os.path.exists(fpath):
                                        _stage_existing(fpath, f"frames/{old}/{fname}")
                        if not partial_frame_overwrite:
                            _stage_existing(orig_frames, f"frames/{old}")
                    elif os.path.isdir(orig_frames):
                        warnings.append(f"Backup contains no frame images for video {old}; preserved existing local frames.")

                    orig_idx = os.path.join(config.STORAGE_DIR, "video_index", old)
                    if has_index_arc:
                        _stage_existing(orig_idx, f"video_index/{old}")
                        if not has_video_arc and os.path.exists(orig_video):
                            # Index replaced but video not: the old
                            # video does not match the restored
                            # index; stage it away instead of leaving
                            # a mismatched pair.
                            _stage_existing(orig_video, f"videos/{old}.mp4")
                            _source_mismatch[old] = "video"
                            warnings.append(
                                f"Backup for {old} contains an index but no "
                                "video file; the existing local video was "
                                "removed to avoid an index/video mismatch.")
                    elif has_video_arc:
                        if os.path.isdir(orig_idx):
                            _stage_existing(orig_idx, f"video_index/{old}")
                        _source_mismatch[old] = "index"
                        warnings.append(
                            f"Backup for {old} contains a video but no "
                            "index files; the existing local index was "
                            "removed to avoid a video/index mismatch and "
                            "the index must be rebuilt.")
                    elif os.path.isdir(orig_idx):
                        warnings.append(f"Backup contains no index files for video {old}; preserved existing local index.")

                    orig_pc = file_storage.get_pointcloud_dir(old)
                    if has_pc_arc:
                        _stage_existing(orig_pc, f"pointclouds/{old}")
                    elif os.path.isdir(orig_pc):
                        warnings.append(f"Backup contains no pointclouds for video {old}; preserved existing local pointclouds.")

            status(f"Restoring {len(video_map)} video(s)...")
            annotation_count = 0
            task_map: Dict[str, str] = {}
            dataset_count = 0

            preserved_extra_rows: Dict[str, List[Dict[str, Any]]] = {}
            with database.engine.begin() as conn:
                # Delete overwritten DB rows inside the SAME transaction
                for old, new in video_map.items():
                    if policy == "overwrite" and old in existing_video_ids:
                        import re
                        arc_fn_nums = set()
                        for arcname in namelist:
                            if arcname.startswith(f"data/frames/{old}/"):
                                m_fn = re.search(r"(\d+)\.[^.]+$", os.path.basename(arcname))
                                if m_fn:
                                    arc_fn_nums.add(int(m_fn.group(1)))
                        if old in source_replaced:
                            # Old frame annotations belong to the old
                            # source; keeping them on the replaced
                            # source would misalign every label.
                            _old_rows = conn.execute(
                                database.text(
                                    "SELECT annotations_json, bboxes_text, tags "
                                    "FROM video_frames WHERE video_uuid = :u"),
                                {"u": old}).fetchall()
                            _annotated = sum(
                                1 for _aj, _bt, _tg in _old_rows
                                if database.frame_row_is_labeled(_aj, _bt, _tg))
                            if _annotated:
                                warnings.append(
                                    f"Source for {old} was replaced; "
                                    f"{_annotated} preserved local annotated "
                                    "frame(s) were dropped instead of being "
                                    "kept against the new source.")
                        elif arc_fn_nums:
                            extra_rows = conn.execute(
                                database.text(
                                    "SELECT frame_number, bboxes_text, suggested_bboxes_text, tags, annotations_json, "
                                    "include_frame_in_dataset, version, updated_at_ms, last_modified_by "
                                    "FROM video_frames WHERE video_uuid = :u"
                                ),
                                {"u": old}
                            ).fetchall()
                            kept = [dict(r._mapping) for r in extra_rows if int(r._mapping["frame_number"]) not in arc_fn_nums]
                            if kept:
                                preserved_extra_rows[old] = kept
                        conn.execute(database.text("DELETE FROM review_logs WHERE video_uuid = :u"), {"u": old})
                        conn.execute(database.text("DELETE FROM annotation_tasks WHERE video_uuid = :u"), {"u": old})
                        conn.execute(database.text(
                            "DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :u)"
                        ), {"u": old})
                        conn.execute(database.text("DELETE FROM video_frames WHERE video_uuid = :u"), {"u": old})
                        conn.execute(database.text("DELETE FROM class_labels WHERE video_uuid = :u"), {"u": old})
                        conn.execute(database.text("DELETE FROM videos WHERE video_uuid = :u"), {"u": old})

                for video in source_videos:
                    old = video["video_uuid"]
                    if old in skipped_videos:
                        continue
                    new = video_map[old]
                    row = {k: video.get(k) for k in COL_VIDEO_FIELDS if k in video}
                    row["video_uuid"] = new
                    desc_base = row.get("description") or "restored"
                    row["description"] = desc_base
                    suffix = 1
                    while conn.execute(
                        database.text("SELECT 1 FROM videos WHERE description = :d LIMIT 1"),
                        {"d": row["description"]}
                    ).fetchone():
                        row["description"] = f"{desc_base}_restored_{suffix}"
                        suffix += 1
                    if policy == "duplicate" and new != old:
                        row["status"] = row.get("status") or "READY"
                    columns = [c for c in COL_VIDEO_FIELDS if c in row]
                    placeholders = ", ".join(f":{c}" for c in columns)
                    conn.execute(
                        database.text(f"INSERT INTO videos ({', '.join(columns)}) VALUES ({placeholders})"),
                        {c: row.get(c) for c in columns}
                    )
                    frame_count = int(row.get("frame_count") or 0)
                    if frame_count > 0:
                        for start in range(0, frame_count, 5000):
                            end = min(frame_count, start + 5000)
                            batch = [
                                {"u": new, "fn": fn, "bt": "", "sb": "", "t": "", "aj": "", "inc": 1}
                                for fn in range(start, end)
                            ]
                            conn.execute(
                                database.text("""INSERT INTO video_frames
                                    (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags,
                                     annotations_json, include_frame_in_dataset)
                                    VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)"""),
                                batch
                            )
                    if old in preserved_extra_rows:
                        for er in preserved_extra_rows[old]:
                            _norm_er, _norm_warn = _normalize_annotation_row(
                                er, row.get("annotation_type"))
                            if _norm_er is not None:
                                er = _norm_er
                            elif _norm_warn:
                                warnings.append(
                                    f"Preserved local frame {old}#{er.get('frame_number')} "
                                    f"kept as-is ({_norm_warn}).")
                            fn_val = int(er["frame_number"])
                            exists_fn = conn.execute(
                                database.text("SELECT frame_id FROM video_frames WHERE video_uuid = :u AND frame_number = :fn"),
                                {"u": new, "fn": fn_val}
                            ).fetchone()
                            if exists_fn:
                                conn.execute(
                                    database.text(
                                        "UPDATE video_frames SET bboxes_text = :bt, suggested_bboxes_text = :sb, "
                                        "tags = :t, annotations_json = :aj, include_frame_in_dataset = :inc, "
                                        "version = :v, updated_at_ms = :um, last_modified_by = :lmb "
                                        "WHERE frame_id = :fid"
                                    ),
                                    {
                                        "bt": er.get("bboxes_text") or "",
                                        "sb": er.get("suggested_bboxes_text") or "",
                                        "t": er.get("tags") or "",
                                        "aj": er.get("annotations_json") or "",
                                        "inc": er.get("include_frame_in_dataset", 1),
                                        "v": er.get("version") or 1,
                                        "um": er.get("updated_at_ms") or 0,
                                        "lmb": er.get("last_modified_by") or "system",
                                        "fid": exists_fn[0],
                                    }
                                )
                            else:
                                conn.execute(
                                    database.text(
                                        "INSERT INTO video_frames (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, "
                                        "tags, annotations_json, include_frame_in_dataset, version, updated_at_ms, last_modified_by) "
                                        "VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc, :v, :um, :lmb)"
                                    ),
                                    {
                                        "u": new, "fn": fn_val,
                                        "bt": er.get("bboxes_text") or "",
                                        "sb": er.get("suggested_bboxes_text") or "",
                                        "t": er.get("tags") or "",
                                        "aj": er.get("annotations_json") or "",
                                        "inc": er.get("include_frame_in_dataset", 1),
                                        "v": er.get("version") or 1,
                                        "um": er.get("updated_at_ms") or 0,
                                        "lmb": er.get("last_modified_by") or "system",
                                    }
                                )
                        max_fn = max(int(er["frame_number"]) for er in preserved_extra_rows[old])
                        if max_fn + 1 > frame_count:
                            conn.execute(
                                database.text("UPDATE videos SET frame_count = :fc WHERE video_uuid = :u"),
                                {"fc": max_fn + 1, "u": new}
                            )
                    # class registry
                    for label_row in class_labels.get(old, []) or []:
                        conn.execute(
                            database.text("""INSERT INTO class_labels
                                (video_uuid, label_name, create_time_ms, sam3_prompt,
                                 keypoint_schema, attribute_schema)
                                VALUES (:vu, :ln, :c, :sp, :ks, :aschema)
                                ON CONFLICT(video_uuid, label_name) DO UPDATE SET
                                 sam3_prompt=:sp, keypoint_schema=:ks, attribute_schema=:aschema"""),
                            {"vu": new, "ln": label_row.get("label_name"),
                             "c": label_row.get("create_time_ms") or int(time.time() * 1000),
                             "sp": label_row.get("sam3_prompt"),
                             "ks": label_row.get("keypoint_schema"),
                             "aschema": label_row.get("attribute_schema")}
                        )
                    # media entries
                    if restore_media:
                        for arcname in namelist:
                            if arcname == f"data/videos/{old}.mp4":
                                dest = file_storage.get_video_path(new)
                                _atomic_write_bytes(dest, zf.read(arcname))
                                created_paths.append(dest)
                            elif arcname.startswith(f"data/frames/{old}/"):
                                fname = os.path.basename(arcname)
                                if not fname:
                                    continue
                                if not arcname.lower().endswith(_img_exts) or info_by_name[arcname].file_size == 0:
                                    warnings.append(f"Skipped non-image or empty backup frame entry: {arcname}")
                                    continue
                                dest = file_storage.safe_join(file_storage.get_frame_dir(new), fname)
                                _atomic_write_bytes(dest, zf.read(arcname))
                                created_paths.append(dest)
                            elif arcname.startswith(f"data/video_index/{old}/"):
                                fname = os.path.basename(arcname)
                                if not fname:
                                    continue
                                base_idx = file_storage.safe_join(os.path.join(config.STORAGE_DIR, "video_index"), new)
                                dest = file_storage.safe_join(base_idx, fname)
                                _atomic_write_bytes(dest, zf.read(arcname))
                                created_paths.append(dest)
                            elif arcname.startswith(f"data/pointclouds/{old}/"):
                                fname = os.path.basename(arcname)
                                if not fname:
                                    continue
                                dest = file_storage.safe_join(file_storage.get_pointcloud_dir(new), fname)
                                _atomic_write_bytes(dest, zf.read(arcname))
                                created_paths.append(dest)

                # annotations (all pre-parsed and validated)
                if progress:
                    progress("Restoring annotations...")
                _ann_type_by_old = {v.get("video_uuid"): v.get("annotation_type")
                                    for v in source_videos}
                for old, frame_number, row in parsed_annotations:
                    new = video_map.get(old)
                    if not new:
                        continue
                    if any(k in row for k in ("annotations_json", "bboxes_text", "tags")):
                        row, _norm_warn = _normalize_annotation_row(
                            row, _ann_type_by_old.get(old))
                    else:
                        _norm_warn = None
                    if row is None:
                        warnings.append(
                            f"Annotation for frame {old}#{frame_number} was skipped ({_norm_warn}).")
                        continue
                    updates = {k: row.get(k) for k in (
                        "annotations_json", "bboxes_text", "tags", "include_frame_in_dataset",
                        "version", "updated_at_ms", "last_modified_by") if k in row}
                    pc_old = row.get("pointcloud_path")
                    if pc_old:
                        updates["pointcloud_path"] = file_storage.safe_join(
                            file_storage.get_pointcloud_dir(new), os.path.basename(pc_old))
                    if not updates:
                        continue
                    sets = ", ".join(f"{k} = :{k}" for k in updates)
                    params = {**updates, "u": new, "fn": frame_number}
                    upd_res = conn.execute(
                        database.text(f"UPDATE video_frames SET {sets} "
                                      f"WHERE video_uuid = :u AND frame_number = :fn"),
                        params
                    )
                    if upd_res.rowcount > 0:
                        annotation_count += 1
                    else:
                        warnings.append(f"Annotation for missing frame {old}#{frame_number} was skipped.")

                # Rebuild derived labels/counts inside the same transaction
                for old, new in video_map.items():
                    _rebuild_video_derived_conn(conn, new)
                # Source-replaced overwrites: bump indexed_at_ms in
                # the same transaction (a rollback undoes it with
                # everything else).  Restored frame files were written
                # before this timestamp, so any derived cache among
                # them reads as stale to ensure_frame_image and is
                # re-decoded from the restored source instead of
                # being trusted on mtime alone.
                for old in source_replaced:
                    new = video_map[old]
                    prior = next((v.get("indexed_at_ms") for v in source_videos
                                  if v.get("video_uuid") == old), None)
                    bumped = max(int(time.time() * 1000),
                                 int(prior or 0) + 1)
                    conn.execute(
                        database.text("UPDATE videos SET indexed_at_ms = :t "
                                      "WHERE video_uuid = :u"),
                        {"t": bumped, "u": new})

                for old, _missing in _source_mismatch.items():
                    conn.execute(
                        database.text(
                            "UPDATE videos SET index_status = 'FAILED', "
                            "indexed_at_ms = :t WHERE video_uuid = :u"),
                        {"t": int(time.time() * 1000), "u": video_map[old]})
                # tasks + review logs
                if progress:
                    progress("Restoring tasks...")
                for task in source_tasks:
                    old_video = task.get("video_uuid")
                    if old_video not in video_map:
                        continue
                    old_task = task.get("task_uuid")
                    file_storage.validate_safe_id(old_task, "task_uuid")
                    new_task = _map_uuid(old_task, policy, existing_task_ids)
                    if new_task is None:
                        continue
                    file_storage.validate_safe_id(new_task, "task_uuid")
                    task_map[old_task] = new_task
                    row = {k: task.get(k) for k in TASK_FIELDS if k in task}
                    row["task_uuid"] = new_task
                    row["video_uuid"] = video_map[old_video]
                    columns = [c for c in TASK_FIELDS if c in row]
                    placeholders = ", ".join(f":{c}" for c in columns)
                    conn.execute(
                        database.text(f"INSERT OR REPLACE INTO annotation_tasks "
                                      f"({', '.join(columns)}) VALUES ({placeholders})"),
                        {c: row.get(c) for c in columns}
                    )
                for log in review_logs:
                    new_task = task_map.get(log.get("task_uuid"))
                    if not new_task:
                        continue
                    new_video = video_map.get(log.get("video_uuid"))
                    if not new_video:
                        continue
                    conn.execute(
                        database.text("""INSERT INTO review_logs
                            (task_uuid, video_uuid, action, operator, notes, timestamp_ms)
                            VALUES (:tu, :vu, :a, :op, :n, :t)"""),
                        {"tu": new_task, "vu": new_video, "a": log.get("action"),
                         "op": log.get("operator"), "n": log.get("notes"),
                         "t": log.get("timestamp_ms") or int(time.time() * 1000)}
                    )

                # datasets (metadata + optional archive)
                if progress:
                    progress("Restoring datasets...")
                for ds in source_datasets:
                    try:
                        refs = json.loads(ds.get("video_uuids") or "[]")
                    except Exception:
                        refs = []
                    mapped_refs = [video_map[r] for r in refs if r in video_map]
                    if not mapped_refs:
                        continue
                    old_uuid = ds.get("dataset_uuid")
                    new_uuid = _map_uuid(old_uuid, policy, existing_dataset_ids)
                    if new_uuid is None:
                        continue
                    row = {k: ds.get(k) for k in DATASET_FIELDS if k in ds}
                    row["dataset_uuid"] = new_uuid
                    row["video_uuids"] = json.dumps(mapped_refs)
                    for json_field in ("sorted_label_list", "export_options", "augmentation_options"):
                        value = row.get(json_field)
                        if isinstance(value, (dict, list)):
                            row[json_field] = json.dumps(value, ensure_ascii=False)
                    ds_desc_base = row.get("description") or "restored_dataset"
                    row["description"] = ds_desc_base
                    ds_suffix = 1
                    while conn.execute(
                        database.text("SELECT 1 FROM datasets WHERE description = :d LIMIT 1"),
                        {"d": row["description"]}
                    ).fetchone():
                        row["description"] = f"{ds_desc_base}_restored_{ds_suffix}"
                        ds_suffix += 1
                    archive_name = f"data/datasets/{old_uuid}.zip"
                    zip_dest = file_storage.get_dataset_zip_path(new_uuid)
                    if archive_name in namelist_set:
                        if policy == "overwrite" and os.path.exists(zip_dest):
                            _stage_existing(zip_dest, f"datasets/{new_uuid}.zip")
                        _atomic_write_bytes(zip_dest, zf.read(archive_name))
                        created_paths.append(zip_dest)
                        row["zip_path"] = zip_dest
                        row["status"] = "READY"
                    else:
                        row["zip_path"] = ""
                        row["status"] = "FAILED"
                        row["status_message"] = "Archive was not included in this backup"
                        warnings.append(f"Dataset {old_uuid} archive missing from backup; restored metadata only.")
                    columns = [c for c in DATASET_FIELDS if c in row]
                    placeholders = ", ".join(f":{c}" for c in columns)
                    conn.execute(
                        database.text(f"INSERT OR REPLACE INTO datasets "
                                      f"({', '.join(columns)}) VALUES ({placeholders})"),
                        {c: row.get(c) for c in columns}
                    )
                    dataset_count += 1
            # DB transaction has committed at this point.  Drop any
            # in-memory manifest / chunk caches for restored videos so
            # the next decode reads the restored index, not the old
            # one.  Best-effort: a failure here must not roll back
            # already-committed media.
            for _uuid in sorted(set(video_map.values())):
                try:
                    _index_service.invalidate(_uuid)
                except Exception as exc:
                    logging.warning(
                        "GOP cache invalidation after restore failed for %s: %s",
                        _uuid, exc)
        except Exception:
            # Remove newly written media and restore staged original media
            for p in reversed(created_paths):
                try:
                    if os.path.isfile(p) or os.path.islink(p):
                        os.remove(p)
                except OSError:
                    pass
            for staged_dst, orig_path in reversed(staged_moves):
                try:
                    if os.path.exists(orig_path):
                        if os.path.isdir(orig_path):
                            shutil.rmtree(orig_path, ignore_errors=True)
                        else:
                            os.remove(orig_path)
                    os.makedirs(os.path.dirname(orig_path), exist_ok=True)
                    shutil.move(staged_dst, orig_path)
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(rollback_dir, ignore_errors=True)
            for _lock in reversed(_acquired_locks):
                _lock.release()

    result = {
        "success": True,
        "backup_uuid": backup_uuid,
        "conflict_policy": policy,
        "videos_restored": len(video_map),
        "videos_skipped": len(skipped_videos),
        "tasks_restored": len(task_map),
        "datasets_restored": dataset_count,
        "annotated_frames_restored": annotation_count,
        "video_map": video_map,
        "task_map": task_map,
        "warnings": warnings,
    }
    if backup_uuid:
        database.update_backup_archive(
            backup_uuid, status="RESTORED", message="Restore completed",
            manifest_json=json.dumps(result, ensure_ascii=False))
    return result


def _rebuild_video_derived_conn(conn, video_uuid: str) -> None:
    """Rebuild frame_labels, class_labels and labeled_frame_count on an existing DB transaction."""
    rows = [
        dict(r._mapping) for r in conn.execute(
            database.text("SELECT frame_id, annotations_json, bboxes_text, tags FROM video_frames WHERE video_uuid = :u"),
            {"u": video_uuid}
        ).fetchall()
    ]
    label_rows = []
    classes = set()
    labeled = 0
    for frame in rows:
        # Labels come from annotations_json only: bboxes_text/tags are
        # projections, and reading labels back out of them resurrects
        # ghost labels (restored rows were normalized above, so pure
        # text frames already materialized into annotations_json).
        labels = set()
        has_content = False
        aj = frame.get("annotations_json")
        if aj and aj.strip():
            try:
                ann = database._parse_annotations_strict(aj)
                labels.update(ann.get_unique_labels())
                has_content = bool(ann.objects or ann.classifications)
            except database.CorruptAnnotationsError:
                pass
        if labels or has_content:
            labeled += 1
            classes.update(labels)
            label_rows.extend({"fid": frame["frame_id"], "ln": label} for label in labels)
    video_fids = [f["frame_id"] for f in rows]
    for start in range(0, len(video_fids), 900):
        chunk = video_fids[start:start + 900]
        if not chunk:
            continue
        placeholders = ",".join(str(int(x)) for x in chunk)
        conn.execute(database.text(f"DELETE FROM frame_labels WHERE frame_id IN ({placeholders})"))
    if label_rows:
        for start in range(0, len(label_rows), 5000):
            conn.execute(database.text("INSERT INTO frame_labels (frame_id, label_name) "
                                       "VALUES (:fid, :ln)"), label_rows[start:start + 5000])
    for label in classes:
        conn.execute(
            database.text("""INSERT INTO class_labels (video_uuid, label_name, create_time_ms)
                             VALUES (:vu, :ln, :c)
                             ON CONFLICT(video_uuid, label_name) DO NOTHING"""),
            {"vu": video_uuid, "ln": label, "c": int(time.time() * 1000)}
        )
    conn.execute(database.text("UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u"),
                 {"c": labeled, "u": video_uuid})
    # Same actual-files definition as startup calibration/materialize.
    database.recount_extracted_frame_count(video_uuid, conn=conn)
    conn.execute(database.text("""UPDATE videos SET
                    status = CASE WHEN status IN ('UPLOADING','EXTRACTING','INDEXING') THEN 'READY' ELSE status END,
                    index_status = CASE WHEN storage_mode = 'video' THEN COALESCE(index_status,'READY') ELSE index_status END
                    WHERE video_uuid = :u"""), {"u": video_uuid})


def _rebuild_video_derived(video_uuid: str) -> None:
    """Rebuild frame_labels, class_labels and labeled_frame_count for a video."""
    with database.engine.begin() as conn:
        _rebuild_video_derived_conn(conn, video_uuid)


# ==================== ASYNC WORKERS ====================

def backup_worker(backup_uuid: str, scope: str, video_uuids: Optional[List[str]],
                  task_uuids: Optional[List[str]], options: Dict[str, Any],
                  created_by: str) -> None:
    try:
        export_backup(backup_uuid, scope=scope, video_uuids=video_uuids,
                      task_uuids=task_uuids, options=options, created_by=created_by)
    except Exception as exc:
        logging.error(f"Backup {backup_uuid} failed: {exc}", exc_info=True)
        database.update_backup_archive(backup_uuid, status="FAILED", message=str(exc))


def restore_worker(backup_uuid: str, zip_path: str, options: Dict[str, Any]) -> None:
    try:
        restore_backup(backup_uuid, zip_path=zip_path, options=options)
    except Exception as exc:
        logging.error(f"Restore {backup_uuid} failed: {exc}", exc_info=True)
        database.update_backup_archive(backup_uuid, status="FAILED", message=str(exc))
