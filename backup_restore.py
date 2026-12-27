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

    def add_file(zf: zipfile.ZipFile, arcname: str, src: str):
        if not os.path.exists(src):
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
                    if storage_mode != "video" and os.path.isdir(frame_dir):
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

        existing_video_ids = {v["video_uuid"] for v in database.get_all_video_list()}
        existing_task_ids = {t["task_uuid"] for t in database.get_all_tasks()}
        existing_dataset_ids = {d["dataset_uuid"] for d in database.get_dataset_list()}

        video_map: Dict[str, str] = {}
        skipped_videos: Set[str] = set()
        for video in source_videos:
            old = video.get("video_uuid")
            file_storage.validate_safe_id(old, "video_uuid")
            new = _map_uuid(old, policy, existing_video_ids)
            if new is None:
                skipped_videos.add(old)
                continue
            file_storage.validate_safe_id(new, "video_uuid")
            video_map[old] = new

        # Remove overwritten videos first (DB + media).
        for old, new in video_map.items():
            if policy == "overwrite" and old in existing_video_ids:
                database.delete_video(old)
                file_storage.delete_video_files(old)

        status(f"Restoring {len(video_map)} video(s)...")
        archives_to_extract = []
        for video in source_videos:
            old = video["video_uuid"]
            if old in skipped_videos:
                continue
            new = video_map[old]
            row = {k: video.get(k) for k in COL_VIDEO_FIELDS if k in video}
            row["video_uuid"] = new
            row["description"] = _unique_description(database.engine, row.get("description") or "restored")
            if policy == "duplicate" and new != old:
                row["status"] = row.get("status") or "READY"
            with database.engine.begin() as conn:
                columns = [c for c in COL_VIDEO_FIELDS if c in row]
                placeholders = ", ".join(f":{c}" for c in columns)
                conn.execute(
                    database.text(f"INSERT INTO videos ({', '.join(columns)}) VALUES ({placeholders})"),
                    {c: row.get(c) for c in columns}
                )
            frame_count = int(row.get("frame_count") or 0)
            if frame_count > 0:
                database.bulk_create_video_frames(new, frame_count)
            # class registry
            for label_row in class_labels.get(old, []) or []:
                with database.engine.begin() as conn:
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
                for arcname in zf.namelist():
                    if arcname == f"data/videos/{old}.mp4":
                        dest = file_storage.get_video_path(new)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with open(dest, "wb") as fh:
                            fh.write(zf.read(arcname))
                    elif arcname.startswith(f"data/frames/{old}/"):
                        fname = os.path.basename(arcname)
                        if not fname:
                            continue
                        dest = file_storage.safe_join(file_storage.get_frame_dir(new), fname)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with open(dest, "wb") as fh:
                            fh.write(zf.read(arcname))
                    elif arcname.startswith(f"data/video_index/{old}/"):
                        fname = os.path.basename(arcname)
                        if not fname:
                            continue
                        base_idx = file_storage.safe_join(os.path.join(config.STORAGE_DIR, "video_index"), new)
                        dest = file_storage.safe_join(base_idx, fname)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with open(dest, "wb") as fh:
                            fh.write(zf.read(arcname))
                    elif arcname.startswith(f"data/pointclouds/{old}/"):
                        fname = os.path.basename(arcname)
                        if not fname:
                            continue
                        dest = file_storage.safe_join(file_storage.get_pointcloud_dir(new), fname)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with open(dest, "wb") as fh:
                            fh.write(zf.read(arcname))

        # annotations
        status("Restoring annotations...")
        annotation_count = 0
        if "annotations.jsonl.gz" in zf.namelist():
            raw = zf.read("annotations.jsonl.gz")
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
                for line in gz:
                    if not line.strip():
                        continue
                    row = json.loads(line.decode("utf-8"))
                    old = row.pop("video_uuid", None)
                    new = video_map.get(old)
                    if not new:
                        continue
                    frame_number = int(row.pop("frame_number", 0))
                    updates = {k: row.get(k) for k in (
                        "annotations_json", "bboxes_text", "tags", "include_frame_in_dataset",
                        "version", "updated_at_ms", "last_modified_by") if k in row}
                    pc_old = row.get("pointcloud_path")
                    if pc_old:
                        updates["pointcloud_path"] = file_storage.safe_join(
                            file_storage.get_pointcloud_dir(new), os.path.basename(pc_old))
                    sets = ", ".join(f"{k} = :{k}" for k in updates)
                    params = {**updates, "u": new, "fn": frame_number}
                    with database.engine.begin() as conn:
                        conn.execute(
                            database.text(f"UPDATE video_frames SET {sets} "
                                          f"WHERE video_uuid = :u AND frame_number = :fn"),
                            params
                        )
                    annotation_count += 1

        # Rebuild labels / labeled counts for each restored video.
        for old, new in video_map.items():
            _rebuild_video_derived(new)

        # tasks + review logs
        status("Restoring tasks...")
        task_map: Dict[str, str] = {}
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
            with database.engine.begin() as conn:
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
            with database.engine.begin() as conn:
                conn.execute(
                    database.text("""INSERT INTO review_logs
                        (task_uuid, video_uuid, action, operator, notes, timestamp_ms)
                        VALUES (:tu, :vu, :a, :op, :n, :t)"""),
                    {"tu": new_task, "vu": new_video, "a": log.get("action"),
                     "op": log.get("operator"), "n": log.get("notes"),
                     "t": log.get("timestamp_ms") or int(time.time() * 1000)}
                )

        # datasets (metadata + optional archive)
        status("Restoring datasets...")
        dataset_count = 0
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
            row["description"] = _unique_dataset_description(database.engine,
                                                              row.get("description") or "restored_dataset")
            archive_name = f"data/datasets/{old_uuid}.zip"
            zip_dest = file_storage.get_dataset_zip_path(new_uuid)
            if archive_name in zf.namelist():
                os.makedirs(os.path.dirname(zip_dest), exist_ok=True)
                with open(zip_dest, "wb") as fh:
                    fh.write(zf.read(archive_name))
                row["zip_path"] = zip_dest
                row["status"] = "READY"
            else:
                row["zip_path"] = ""
                row["status"] = "FAILED"
                row["status_message"] = "Archive was not included in this backup"
            with database.engine.begin() as conn:
                columns = [c for c in DATASET_FIELDS if c in row]
                placeholders = ", ".join(f":{c}" for c in columns)
                conn.execute(
                    database.text(f"INSERT OR REPLACE INTO datasets "
                                  f"({', '.join(columns)}) VALUES ({placeholders})"),
                    {c: row.get(c) for c in columns}
                )
            dataset_count += 1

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
        "warnings": [],
    }
    if backup_uuid:
        database.update_backup_archive(
            backup_uuid, status="RESTORED", message="Restore completed",
            manifest_json=json.dumps(result, ensure_ascii=False))
    return result


def _rebuild_video_derived(video_uuid: str) -> None:
    """Rebuild frame_labels, class_labels and labeled_frame_count for a video."""
    rows = database.get_video_frames(video_uuid)
    label_rows = []
    classes = set()
    labeled = 0
    for frame in rows:
        labels = set()
        aj = frame.get("annotations_json")
        if aj and aj.strip():
            try:
                from annotation_model import AnnotationData
                ann = AnnotationData.from_json(aj)
                labels.update(ann.get_unique_labels())
            except Exception:
                pass
        bt = frame.get("bboxes_text")
        if bt and bt.strip():
            from bbox_writer import extract_labels
            labels.update(extract_labels(bt))
        tags = frame.get("tags")
        if tags and tags.strip() and tags != "[]":
            try:
                labels.update(json.loads(tags))
            except Exception:
                pass
        if labels:
            labeled += 1
            classes.update(labels)
            label_rows.extend({"fid": frame["frame_id"], "ln": label} for label in labels)
    with database.engine.begin() as conn:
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
        frame_dir = file_storage.get_frame_dir(video_uuid)
        if os.path.isdir(frame_dir):
            actual = len([n for n in os.listdir(frame_dir)
                          if n.lower().endswith((".jpg", ".jpeg", ".png"))])
            conn.execute(database.text("UPDATE videos SET extracted_frame_count = :c WHERE video_uuid = :u"),
                         {"c": actual, "u": video_uuid})
        conn.execute(database.text("""UPDATE videos SET
                        status = CASE WHEN status IN ('UPLOADING','EXTRACTING','INDEXING') THEN 'READY' ELSE status END,
                        index_status = CASE WHEN storage_mode = 'video' THEN COALESCE(index_status,'READY') ELSE index_status END
                        WHERE video_uuid = :u"""), {"u": video_uuid})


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
