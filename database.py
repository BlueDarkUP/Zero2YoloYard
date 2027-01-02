import json
import logging
import threading
import time
import uuid
import functools
import config
import file_storage
from bbox_writer import extract_labels
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy import create_engine, text, event
from sqlalchemy.pool import QueuePool

db_url = f"sqlite:///{config.DATABASE_FILE}"

engine = create_engine(
    db_url,
    poolclass=QueuePool,
    pool_size=25,
    max_overflow=50,
    pool_timeout=60,
    connect_args={
        'check_same_thread': False,
        'timeout': 60
    }
)


@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=60000")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA cache_size=-64000")
    cursor.execute("PRAGMA temp_store=MEMORY")
    cursor.close()


def db_retry(max_attempts=5, initial_backoff=0.05):
    """
    Decorator that retries SQLite database transactions if write lock contention or busy status occurs.
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            delay = initial_backoff
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    err_msg = str(e).lower()
                    if ("database is locked" in err_msg or "busy" in err_msg or "lock" in err_msg) and attempt < max_attempts - 1:
                        logging.warning(f"[DB Retry] Lock contention in {fn.__name__} (attempt {attempt+1}/{max_attempts}): {e}. Retrying in {delay:.2f}s...")
                        time.sleep(delay)
                        delay *= 1.5
                        continue
                    raise
        return wrapper
    return decorator


def _to_dict(result_proxy):
    return [dict(row._mapping) for row in result_proxy]


def migrate_db():
    # Guard: historical suggestion rows must be defined even if an earlier
    # migration step raises before reading them.
    sug_rows = []
    with engine.begin() as conn:
        def column_exists(table, column):
            result = conn.execute(text(f"PRAGMA table_info({table})"))
            return any(row[1] == column for row in result)

        def add_column(table, column, col_type):
            if not column_exists(table, column):
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}"))
                logging.info(f"Added column '{column}' to table '{table}'.")

        add_column('datasets', 'eval_percent', 'REAL')
        add_column('datasets', 'test_percent', 'REAL')
        add_column('datasets', 'export_format', "TEXT DEFAULT 'yolo_v8_detect'")
        add_column('datasets', 'export_options', "TEXT DEFAULT '{}'")
        add_column('datasets', 'augmentation_options', "TEXT DEFAULT '{}'")

        add_column('models', 'label_filename', 'TEXT')
        add_column('models', 'model_type', 'TEXT')
        add_column('videos', 'last_pre_annotation_info', 'TEXT')
        add_column('video_frames', 'tags', 'TEXT')
        add_column('video_frames', 'suggested_bboxes_text', 'TEXT')
        add_column('class_labels', 'sam3_prompt', 'TEXT')
        add_column('class_labels', 'keypoint_schema', 'TEXT')

        if not column_exists('class_labels', 'video_uuid'):
            logging.info("Migrating class_labels table to per-dataset (video_uuid) isolation...")
            old_meta = {}
            try:
                old_rows = conn.execute(
                    text("SELECT label_name, create_time_ms, sam3_prompt, keypoint_schema FROM class_labels")
                ).fetchall()
                for r in old_rows:
                    old_meta[r[0]] = {"c": r[1], "sp": r[2], "ks": r[3]}
            except Exception as e:
                logging.warning(f"Failed reading old class_labels metadata during migration: {e}")

            conn.execute(text('''
                              CREATE TABLE IF NOT EXISTS class_labels_new
                              (
                                  label_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                                  video_uuid      TEXT NOT NULL DEFAULT '',
                                  label_name      TEXT NOT NULL,
                                  create_time_ms  INTEGER,
                                  sam3_prompt     TEXT,
                                  keypoint_schema TEXT,
                                  UNIQUE(video_uuid, label_name)
                              )
                              '''))

            now_ms_mig = int(time.time() * 1000)
            try:
                used_pairs = conn.execute(text('''
                    SELECT DISTINCT vf.video_uuid, fl.label_name
                    FROM frame_labels fl
                    INNER JOIN video_frames vf ON fl.frame_id = vf.frame_id
                ''')).fetchall()
                for vu, ln in used_pairs:
                    meta = old_meta.get(ln, {})
                    conn.execute(
                        text('''
                            INSERT INTO class_labels_new (video_uuid, label_name, create_time_ms, sam3_prompt, keypoint_schema)
                            VALUES (:vu, :ln, :c, :sp, :ks)
                            ON CONFLICT(video_uuid, label_name) DO NOTHING
                        '''),
                        {"vu": vu or '', "ln": ln, "c": meta.get("c") or now_ms_mig, "sp": meta.get("sp"), "ks": meta.get("ks")}
                    )
            except Exception as e:
                logging.warning(f"Failed migrating frame_labels pairs to class_labels_new: {e}")

            conn.execute(text("DROP TABLE class_labels"))
            conn.execute(text("ALTER TABLE class_labels_new RENAME TO class_labels"))
            logging.info("Successfully migrated class_labels table to per-dataset (video_uuid) isolation.")
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_class_labels_video_uuid ON class_labels (video_uuid)"))
        add_column('video_frames', 'annotations_json', 'TEXT')
        add_column('video_frames', 'version', "INTEGER DEFAULT 1")
        add_column('video_frames', 'updated_at_ms', "INTEGER DEFAULT 0")
        add_column('video_frames', 'last_modified_by', "TEXT")
        add_column('videos', 'annotation_type', 'TEXT')
        add_column('videos', 'keypoint_schema', 'TEXT')
        conn.execute(text("UPDATE videos SET annotation_type = 'detection' WHERE annotation_type IS NULL"))
        add_column('videos', 'storage_mode', "TEXT DEFAULT 'frames'")
        add_column('videos', 'source_filename', 'TEXT')
        add_column('videos', 'indexed_at_ms', 'INTEGER')
        add_column('videos', 'chunk_size', 'INTEGER DEFAULT 16')
        add_column('videos', 'index_status', 'TEXT')
        conn.execute(text("UPDATE videos SET storage_mode = 'frames' WHERE storage_mode IS NULL"))
        add_column('class_labels', 'attribute_schema', 'TEXT')
        add_column('video_frames', 'pointcloud_path', 'TEXT')

        add_column('annotation_tasks', 'reviewer', 'TEXT')
        add_column('annotation_tasks', 'review_status', "TEXT DEFAULT 'UNREVIEWED'")
        add_column('annotation_tasks', 'review_notes', 'TEXT')
        add_column('annotation_tasks', 'priority', "TEXT DEFAULT 'MEDIUM'")
        add_column('annotation_tasks', 'submitted_at', 'INTEGER')
        add_column('annotation_tasks', 'reviewed_at', 'INTEGER')

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS users
                          (
                              user_id              INTEGER PRIMARY KEY AUTOINCREMENT,
                              username             TEXT NOT NULL UNIQUE,
                              password_hash        TEXT NOT NULL,
                              display_name         TEXT,
                              role                 TEXT NOT NULL DEFAULT 'annotator',
                              email                TEXT,
                              is_active            INTEGER DEFAULT 1,
                              must_change_password INTEGER DEFAULT 0,
                              created_at           INTEGER
                          )
                          '''))
        add_column('users', 'must_change_password', 'INTEGER DEFAULT 0')
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_users_username ON users (username)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_users_role ON users (role)'))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS review_logs
                          (
                              log_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                              task_uuid      TEXT NOT NULL,
                              video_uuid     TEXT NOT NULL,
                              action         TEXT NOT NULL,
                              operator       TEXT NOT NULL,
                              notes          TEXT,
                              timestamp_ms   INTEGER NOT NULL,
                              FOREIGN KEY (task_uuid) REFERENCES annotation_tasks (task_uuid) ON DELETE CASCADE
                          )
                          '''))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_review_logs_task ON review_logs (task_uuid)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_tasks_assigned ON annotation_tasks (assigned_to)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_tasks_reviewer ON annotation_tasks (reviewer)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_tasks_review_status ON annotation_tasks (review_status)'))

        # ==================== CVAT-STYLE GOP INDEX / BACKUP / IMPORT JOBS ====================
        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS video_indexes
                          (
                              video_uuid       TEXT PRIMARY KEY,
                              manifest_path    TEXT,
                              index_path       TEXT,
                              frame_count      INTEGER,
                              keyframe_count   INTEGER,
                              duration_sec     REAL,
                              width            INTEGER,
                              height           INTEGER,
                              fps              REAL,
                              codec            TEXT,
                              size_bytes       INTEGER,
                              builder          TEXT,
                              built_at_ms      INTEGER,
                              status           TEXT DEFAULT 'READY',
                              error            TEXT,
                              FOREIGN KEY (video_uuid) REFERENCES videos (video_uuid) ON DELETE CASCADE
                          )
                          '''))
        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS backup_archives
                          (
                              backup_uuid      TEXT PRIMARY KEY,
                              scope            TEXT NOT NULL,
                              description      TEXT,
                              status           TEXT DEFAULT 'PENDING',
                              status_message   TEXT,
                              file_path        TEXT,
                              file_size        INTEGER DEFAULT 0,
                              manifest_json    TEXT,
                              created_by       TEXT,
                              create_time_ms   INTEGER,
                              completed_time_ms INTEGER
                          )
                          '''))
        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS import_jobs
                          (
                              job_uuid         TEXT PRIMARY KEY,
                              format_key       TEXT,
                              source_path      TEXT,
                              target_video_uuid TEXT,
                              status           TEXT DEFAULT 'PENDING',
                              status_message   TEXT,
                              result_json      TEXT,
                              warnings_json    TEXT,
                              created_by       TEXT,
                              create_time_ms   INTEGER,
                              completed_time_ms INTEGER
                          )
                          '''))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_video_indexes_status ON video_indexes (status)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_backup_archives_time ON backup_archives (create_time_ms)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_import_jobs_time ON import_jobs (create_time_ms)'))

        # Seed default commercial accounts if user table is fresh
        user_cnt = conn.execute(text("SELECT COUNT(*) FROM users")).scalar()
        if user_cnt == 0:
            now_ms = int(time.time() * 1000)
            default_users = [
                ('admin', generate_password_hash('admin123'), 'System Administrator', 'admin', 'admin@zero2yolo.local', 1, 1, now_ms),
                ('reviewer', generate_password_hash('reviewer123'), 'Senior QA Reviewer', 'reviewer', 'reviewer@zero2yolo.local', 1, 1, now_ms),
                ('annotator', generate_password_hash('annotator123'), 'Primary Annotator', 'annotator', 'annotator@zero2yolo.local', 1, 1, now_ms)
            ]
            for u in default_users:
                conn.execute(
                    text("INSERT INTO users (username, password_hash, display_name, role, email, is_active, must_change_password, created_at) VALUES (:u, :p, :d, :r, :e, :a, :mcp, :c)"),
                    {"u": u[0], "p": u[1], "d": u[2], "r": u[3], "e": u[4], "a": u[5], "mcp": u[6], "c": u[7]}
                )

        # Upgrade-safe migration: flag any legacy accounts still using factory default passwords
        _default_credentials = (
            ('admin', 'admin123'),
            ('reviewer', 'reviewer123'),
            ('annotator', 'annotator123'),
        )
        for def_user, def_pass in _default_credentials:
            u_row = conn.execute(
                text("SELECT user_id, password_hash, COALESCE(must_change_password, 0) FROM users WHERE username = :u"),
                {"u": def_user}
            ).fetchone()
            if u_row and u_row[2] == 0:
                try:
                    if check_password_hash(u_row[1], def_pass):
                        conn.execute(
                            text("UPDATE users SET must_change_password = 1 WHERE user_id = :id"),
                            {"id": u_row[0]}
                        )
                except Exception:
                    pass

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS frame_labels
                          (
                              frame_id   INTEGER NOT NULL,
                              label_name TEXT    NOT NULL,
                              FOREIGN KEY (frame_id) REFERENCES video_frames (frame_id) ON DELETE CASCADE
                          )
                          '''))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_frame_labels_name ON frame_labels (label_name)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_frame_labels_frame_id ON frame_labels (frame_id)'))
        conn.execute(
            text('CREATE INDEX IF NOT EXISTS idx_video_frames_uuid_frame ON video_frames (video_uuid, frame_number)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_video_frames_uuid ON video_frames (video_uuid)'))
        # Unique (video_uuid, frame_number): dedupe first, keeping the
        # row that carries annotations (then highest version, then
        # newest frame_id), so the constraint can actually be created
        # on historical databases with duplicate frame rows.
        try:
            dup_groups = conn.execute(text(
                'SELECT video_uuid, frame_number, COUNT(*) c FROM video_frames '
                'WHERE video_uuid IS NOT NULL AND frame_number IS NOT NULL '
                'GROUP BY video_uuid, frame_number HAVING c > 1')).fetchall()
            for dup_vu, dup_fn, _c in dup_groups:
                rows = conn.execute(text(
                    'SELECT frame_id, annotations_json, bboxes_text, tags, version '
                    'FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
                    {"u": dup_vu, "fn": dup_fn}).fetchall()
                def _keep_key(r):
                    has_ann = bool((r[1] or '').strip() or (r[2] or '').strip()
                                   or ((r[3] or '').strip() not in ('', '[]')))
                    return (has_ann, r[4] or 0, r[0])
                keep_id = max(rows, key=_keep_key)[0]
                for r in rows:
                    if r[0] != keep_id:
                        conn.execute(text(
                            'DELETE FROM frame_labels WHERE frame_id = :fid'),
                            {"fid": r[0]})
                        conn.execute(text(
                            'DELETE FROM video_frames WHERE frame_id = :fid'),
                            {"fid": r[0]})
            if dup_groups:
                logging.warning(
                    f"Deduped {len(dup_groups)} duplicate video_frames "
                    "(video_uuid, frame_number) group(s) before adding "
                    "the unique index.")
            conn.execute(text(
                'CREATE UNIQUE INDEX IF NOT EXISTS '
                'uq_video_frames_uuid_frame ON video_frames '
                '(video_uuid, frame_number)'))
        except Exception as exc:
            logging.warning(f"video_frames unique index migration failed: {exc}")

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS class_tags
                          (
                              tag_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                              tag_name       TEXT NOT NULL UNIQUE,
                              create_time_ms INTEGER
                          )
                          '''))

        try:
            from annotation_model import AnnotationData
            rows = conn.execute(text(
                "SELECT frame_id, video_uuid, annotations_json FROM video_frames WHERE annotations_json IS NOT NULL AND TRIM(annotations_json) != ''"
            )).fetchall()
            for r in rows:
                fid = r[0]
                vu = r[1] or ''
                aj_str = r[2]
                try:
                    ann_data = _parse_annotations_strict(aj_str)
                except CorruptAnnotationsError:
                    continue  # leave frame_labels untouched for corrupt frames
                unique_labels = ann_data.get_unique_labels()
                registered_rows = conn.execute(
                    text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                    {"vu": vu}
                ).fetchall()
                registered_set = {row[0] for row in registered_rows}
                allowed_labels = [label for label in unique_labels if label in registered_set]
                conn.execute(text('DELETE FROM frame_labels WHERE frame_id = :fid'), {"fid": fid})
                if allowed_labels:
                    labels_to_insert = [{"fid": fid, "ln": label} for label in allowed_labels]
                    conn.execute(text('INSERT INTO frame_labels (frame_id, label_name) VALUES (:fid, :ln)'), labels_to_insert)
            
            video_rows = conn.execute(text("SELECT video_uuid FROM videos")).fetchall()
            for (v_uuid,) in video_rows:
                count = conn.execute(
                    text("""
                        SELECT COUNT(DISTINCT vf.frame_id) FROM video_frames vf
                        WHERE vf.video_uuid = :u
                          AND (
                            vf.frame_id IN (SELECT DISTINCT frame_id FROM frame_labels)
                            OR (vf.bboxes_text IS NOT NULL AND TRIM(vf.bboxes_text) != '')
                            OR (vf.tags IS NOT NULL AND vf.tags != '[]' AND TRIM(vf.tags) != '')
                          )
                    """),
                    {"u": v_uuid}
                ).scalar()
                conn.execute(
                    text("UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u"),
                    {"c": count, "u": v_uuid}
                )
        except Exception as e:
            logging.error(f"Error syncing existing annotations_json labels during migration: {e}")

        sug_rows = []
        try:
            sug_rows = conn.execute(text(
                "SELECT video_uuid, frame_number, suggested_bboxes_text FROM video_frames WHERE suggested_bboxes_text IS NOT NULL AND TRIM(suggested_bboxes_text) != ''"
            )).fetchall()
        except Exception as e:
            sug_rows = []
            logging.error(f"Error reading historical suggested_bboxes_text: {e}")

    if sug_rows:
        try:
            for r in sug_rows:
                vu, fn, sb_text = r[0], r[1], r[2]
                convert_suggestions_to_formal_annotations(vu, fn, sb_text)
        except Exception as e:
            logging.error(f"Error migrating historical suggested_bboxes_text: {e}")

    try:
        migrate_dedupe_dual_write()
    except Exception as e:
        logging.error(f"Error in dual-write dedupe migration: {e}", exc_info=True)

    force_resync_all_dataset_labels()


def force_resync_all_dataset_labels():
    """强行重新扫描所有帧的真实标注数据，修复视频标注计数与索引表"""
    logging.info("=== 开始对所有视频执行标注数据全量校准与修复... ===")
    try:
        import os
        import cv2
        from annotation_model import AnnotationData
        with engine.begin() as conn:
            inter_statuses = ('EXTRACTING', 'PRE_ANNOTATING', 'APPLYING_CLASS', 'UPLOADING', 'CANCELLING')
            v_rows = conn.execute(text(
                "SELECT video_uuid, status, width, height, fps, frame_count, extracted_frame_count FROM videos"
            )).fetchall()

            for v_uuid, st, w, h, fps, fc, efc in v_rows:
                is_intermediate = (st in inter_statuses)
                needs_res = (w is None or h is None or w <= 0 or h <= 0)

                new_w, new_h = w, h
                new_fps, new_fc = fps, fc

                if is_intermediate or needs_res:
                    vid_path = file_storage.get_video_path(v_uuid)
                    if os.path.exists(vid_path):
                        cap = None
                        try:
                            cap = cv2.VideoCapture(vid_path)
                            if cap.isOpened():
                                cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                cap_fps = cap.get(cv2.CAP_PROP_FPS)
                                cap_fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                                if cap_w > 0 and cap_h > 0:
                                    new_w, new_h = cap_w, cap_h
                                if cap_fps > 0 and (new_fps is None or new_fps <= 0):
                                    new_fps = cap_fps
                                if cap_fc > 0 and (new_fc is None or new_fc <= 0):
                                    new_fc = cap_fc
                        except Exception as e:
                            logging.warning(f"Failed to read resolution from video [{v_uuid[:8]}]: {e}")
                        finally:
                            if cap is not None:
                                cap.release()

                    if new_w is None or new_h is None or new_w <= 0 or new_h <= 0:
                        frame_dir = file_storage.get_frame_dir(v_uuid)
                        if os.path.isdir(frame_dir):
                            for fname in os.listdir(frame_dir):
                                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                                    fpath = os.path.join(frame_dir, fname)
                                    try:
                                        img = cv2.imread(fpath)
                                        if img is not None:
                                            img_h, img_w = img.shape[:2]
                                            if img_w > 0 and img_h > 0:
                                                new_w, new_h = img_w, img_h
                                                break
                                    except Exception:
                                        pass

                    if new_w is not None and new_h is not None and new_w > 0 and new_h > 0:
                        target_st = 'READY' if is_intermediate else st
                        update_params = {
                            "w": new_w,
                            "h": new_h,
                            "st": target_st,
                            "u": v_uuid
                        }
                        sql_parts = ["width = :w", "height = :h", "status = :st", "status_message = ''"]
                        if new_fps is not None and new_fps > 0:
                            sql_parts.append("fps = :fps")
                            update_params["fps"] = new_fps
                        if new_fc is not None and new_fc > 0:
                            sql_parts.append("frame_count = :fc")
                            update_params["fc"] = new_fc

                        conn.execute(text(f"UPDATE videos SET {', '.join(sql_parts)} WHERE video_uuid = :u"), update_params)
                        logging.info(f"Video [{v_uuid[:8]}] calibrated: width={new_w}, height={new_h}, status={target_st}")
                    else:
                        conn.execute(text("""
                            UPDATE videos 
                            SET status = 'FAILED', status_message = 'Video upload or extraction incomplete (resolution width/height missing)' 
                            WHERE video_uuid = :u
                        """), {"u": v_uuid})
                        logging.warning(f"Video [{v_uuid[:8]}] missing resolution, set to FAILED")

                # extracted_frame_count means actual non-empty frame
                # files on disk; calibrate through the shared helper
                # (same definition as restore/materialize recounts).
                recount_extracted_frame_count(v_uuid, conn=conn)

            rows = conn.execute(
                text("SELECT frame_id, video_uuid, bboxes_text, tags, annotations_json FROM video_frames")).fetchall()
            for r in rows:
                fid, vu, bt, t_str, aj_str = r[0], r[1], r[2], r[3], r[4]
                # frame_labels derive from annotations_json only: the
                # text columns are projections, and reading labels back
                # out of them resurrects ghost labels. (Pure-text frames
                # were materialized by the dedupe migration above; a
                # corrupt payload contributes no labels.)
                unique_labels = set()
                if aj_str and aj_str.strip():
                    try:
                        ann_data = _parse_annotations_strict(aj_str)
                        unique_labels.update(ann_data.get_unique_labels())
                    except CorruptAnnotationsError:
                        pass

                registered_rows = conn.execute(
                    text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                    {"vu": vu or ''}
                ).fetchall()
                registered_set = {row[0] for row in registered_rows}
                allowed_labels = [lbl for lbl in unique_labels if lbl in registered_set]
                conn.execute(text("DELETE FROM frame_labels WHERE frame_id = :fid"), {"fid": fid})
                if allowed_labels:
                    conn.execute(
                        text("INSERT INTO frame_labels (frame_id, label_name) VALUES (:fid, :ln)"),
                        [{"fid": fid, "ln": lbl} for lbl in allowed_labels]
                    )

            video_rows = conn.execute(text("SELECT video_uuid FROM videos")).fetchall()
            for (v_uuid,) in video_rows:
                count = conn.execute(
                    text("""
                         SELECT COUNT(DISTINCT vf.frame_id)
                         FROM video_frames vf
                         WHERE vf.video_uuid = :u
                           AND (
                             vf.frame_id IN (SELECT DISTINCT frame_id FROM frame_labels)
                                 OR (vf.bboxes_text IS NOT NULL AND TRIM(vf.bboxes_text) != '')
                                 OR (vf.tags IS NOT NULL AND vf.tags != '[]' AND TRIM(vf.tags) != '')
                                 OR (vf.annotations_json IS NOT NULL AND TRIM(vf.annotations_json) != '' AND
                                     vf.annotations_json NOT LIKE '%"objects": [], "classifications": []%')
                             )
                         """),
                    {"u": v_uuid}
                ).scalar() or 0

                conn.execute(text("UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u"),
                             {"c": count, "u": v_uuid})
                logging.info(f"视频 [{v_uuid[:8]}] 标注校准完成，实际已标注帧数: {count}")

        logging.info("=== 数据库全量数据修复与同步完成！ ===")
    except Exception as e:
        logging.error(f"校准数据库标注状态失败: {e}", exc_info=True)

def init_db():
    with engine.begin() as conn:
        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS videos
                          (
                              video_uuid               TEXT PRIMARY KEY,
                              description              TEXT NOT NULL UNIQUE,
                              video_filename           TEXT,
                              file_size                INTEGER,
                              create_time_ms           INTEGER,
                              status                   TEXT,
                              status_message           TEXT,
                              width                    INTEGER,
                              height                   INTEGER,
                              fps                      REAL,
                              frame_count              INTEGER,
                              extracted_frame_count    INTEGER DEFAULT 0,
                              included_frame_count     INTEGER DEFAULT 0,
                              labeled_frame_count      INTEGER DEFAULT 0,
                              last_pre_annotation_info TEXT,
                              annotation_type          TEXT DEFAULT 'detection',
                              keypoint_schema          TEXT,
                              storage_mode             TEXT DEFAULT 'frames',
                              source_filename          TEXT,
                              indexed_at_ms            INTEGER,
                              chunk_size               INTEGER DEFAULT 16,
                              index_status             TEXT
                          )
                          '''))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS video_frames
                          (
                              frame_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                              video_uuid               TEXT,
                              frame_number             INTEGER,
                              bboxes_text              TEXT,
                              suggested_bboxes_text    TEXT,
                              tags                     TEXT,
                              include_frame_in_dataset INTEGER,
                              annotations_json         TEXT,
                              pointcloud_path          TEXT,
                              FOREIGN KEY (video_uuid) REFERENCES videos (video_uuid) ON DELETE CASCADE
                          )
                          '''))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS datasets
                          (
                              dataset_uuid      TEXT PRIMARY KEY,
                              description       TEXT NOT NULL UNIQUE,
                              video_uuids       TEXT,
                              create_time_ms    INTEGER,
                              status            TEXT,
                              status_message    TEXT,
                              zip_path          TEXT,
                              sorted_label_list TEXT,
                              eval_percent      REAL,
                              test_percent      REAL,
                              export_format     TEXT DEFAULT 'yolo_v8_detect',
                              export_options    TEXT DEFAULT '{}',
                              augmentation_options TEXT DEFAULT '{}'
                          )
                          '''))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS models
                          (
                              model_uuid     TEXT PRIMARY KEY,
                              description    TEXT NOT NULL UNIQUE,
                              create_time_ms INTEGER,
                              label_filename TEXT,
                              model_type     TEXT
                          )
                          '''))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS annotation_tasks
                          (
                              task_uuid      TEXT PRIMARY KEY,
                              video_uuid     TEXT    NOT NULL,
                              assigned_to    TEXT    NOT NULL,
                              description    TEXT,
                              start_frame    INTEGER NOT NULL,
                              end_frame      INTEGER NOT NULL,
                              status         TEXT,
                              create_time_ms INTEGER,
                              FOREIGN KEY (video_uuid) REFERENCES videos (video_uuid) ON DELETE CASCADE
                          )
                          '''))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS class_labels
                          (
                              label_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                              video_uuid      TEXT NOT NULL DEFAULT '',
                              label_name      TEXT NOT NULL,
                              create_time_ms  INTEGER,
                              sam3_prompt     TEXT,
                              keypoint_schema TEXT,
                              attribute_schema TEXT,
                              UNIQUE(video_uuid, label_name)
                          )
                          '''))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS class_tags
                          (
                              tag_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                              tag_name       TEXT NOT NULL UNIQUE,
                              create_time_ms INTEGER
                          )
                          '''))

        conn.execute(text('''
                          CREATE TABLE IF NOT EXISTS frame_labels
                          (
                              frame_id   INTEGER NOT NULL,
                              label_name TEXT    NOT NULL,
                              FOREIGN KEY (frame_id) REFERENCES video_frames (frame_id) ON DELETE CASCADE
                          )
                          '''))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_frame_labels_name ON frame_labels (label_name)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_frame_labels_frame_id ON frame_labels (frame_id)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_video_frames_uuid_frame ON video_frames (video_uuid, frame_number)'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS idx_video_frames_uuid ON video_frames (video_uuid)'))

    migrate_db()


def get_ready_videos_with_labels():
    with engine.connect() as conn:
        result = conn.execute(text(
            "SELECT * FROM videos WHERE status = 'READY' AND labeled_frame_count > 0 ORDER BY create_time_ms DESC"))
        return _to_dict(result)


def get_all_video_list():
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM videos ORDER BY create_time_ms DESC'))
        return _to_dict(result)


def get_video_entity(video_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM videos WHERE video_uuid = :u'), {"u": video_uuid}).fetchone()
        return dict(result._mapping) if result else None


def update_video_status(video_uuid, status, message=""):
    with engine.begin() as conn:
        conn.execute(text('UPDATE videos SET status = :s, status_message = :m WHERE video_uuid = :u'),
                     {"s": status, "m": message, "u": video_uuid})


def update_pre_annotation_info(video_uuid, model_uuid, model_desc):
    info = {"model_uuid": model_uuid, "model_desc": model_desc, "time_ms": int(time.time() * 1000)}
    with engine.begin() as conn:
        conn.execute(text('UPDATE videos SET last_pre_annotation_info = :i WHERE video_uuid = :u'),
                     {"i": json.dumps(info), "u": video_uuid})


def update_video_after_extraction_start(video_uuid, width, height, fps, frame_count, preserve_annotations=True):
    total = int(frame_count)
    if total < 0:
        raise ValueError("frame_count must be >= 0")
    with engine.begin() as conn:
        if preserve_annotations:
            conn.execute(
                text('DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :u AND frame_number >= :fc)'),
                {"u": video_uuid, "fc": total}
            )
            conn.execute(
                text('DELETE FROM video_frames WHERE video_uuid = :u AND frame_number >= :fc'),
                {"u": video_uuid, "fc": total}
            )
            existing = {
                int(r[0]) for r in conn.execute(
                    text('SELECT frame_number FROM video_frames WHERE video_uuid = :u'),
                    {"u": video_uuid}
                ).fetchall()
            }
            frames_to_insert = [
                {"u": video_uuid, "fn": i, "bt": "", "sb": "", "t": "", "aj": "", "inc": 1}
                for i in range(total) if i not in existing
            ]
        else:
            conn.execute(
                text('DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :u)'),
                {"u": video_uuid}
            )
            conn.execute(text('DELETE FROM video_frames WHERE video_uuid = :u'), {"u": video_uuid})
            frames_to_insert = [
                {"u": video_uuid, "fn": i, "bt": "", "sb": "", "t": "", "aj": "", "inc": 1}
                for i in range(total)
            ]

        if frames_to_insert:
            conn.execute(
                text('INSERT INTO video_frames (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags, annotations_json, include_frame_in_dataset) VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)'),
                frames_to_insert
            )
        new_labeled_count = _recompute_labeled_count(conn, video_uuid)
        conn.execute(
            text(
                "UPDATE videos SET width=:w, height=:h, fps=:f, frame_count=:fc, included_frame_count=:fc, labeled_frame_count=:lc, status=:st WHERE video_uuid=:u"),
            {"w": width, "h": height, "f": fps, "fc": total, "lc": new_labeled_count, "st": 'EXTRACTING', "u": video_uuid}
        )


def trim_video_frames_after(video_uuid, kept_count):
    """Remove orphan frame rows at or beyond kept_count and reconcile counts."""
    kept = max(0, int(kept_count))
    with engine.begin() as conn:
        conn.execute(
            text('DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :u AND frame_number >= :k)'),
            {"u": video_uuid, "k": kept}
        )
        conn.execute(
            text('DELETE FROM video_frames WHERE video_uuid = :u AND frame_number >= :k'),
            {"u": video_uuid, "k": kept}
        )
        new_labeled_count = _recompute_labeled_count(conn, video_uuid)
        conn.execute(
            text('UPDATE videos SET frame_count=:fc, extracted_frame_count=:fc, included_frame_count=:fc, labeled_frame_count=:lc WHERE video_uuid=:u'),
            {"fc": kept, "lc": new_labeled_count, "u": video_uuid}
        )
    return kept


def update_extracted_frame_count(video_uuid, count):
    with engine.begin() as conn:
        conn.execute(text('UPDATE videos SET extracted_frame_count = :c WHERE video_uuid = :u'),
                     {"c": count, "u": video_uuid})


def recount_extracted_frame_count(video_uuid, conn=None):
    """Reset extracted_frame_count to the actual frame files on disk.

    Single definition shared by startup calibration, backup restore,
    bulk frame-row creation, rebuild invalidation and cleanup: the
    number of non-empty frame files in frames/<uuid>/ (see
    file_storage.count_frame_files).  Pass an existing connection to
    recount inside the caller's transaction.  Returns the count.
    """
    actual = file_storage.count_frame_files(video_uuid)
    sql = text('UPDATE videos SET extracted_frame_count = :c WHERE video_uuid = :u')
    if conn is not None:
        conn.execute(sql, {"c": actual, "u": video_uuid})
    else:
        with engine.begin() as own_conn:
            own_conn.execute(sql, {"c": actual, "u": video_uuid})
    return actual


def note_materialized_frame_count(video_uuid, count=None):
    """Record materialized frames without ever lowering the count.

    Materializing a subset (one ensure, one export batch) must not
    overwrite the total with the subset size.  The noted value is the
    actual frame-file count (or an explicit actual count) and the
    stored value only grows via MAX, so concurrent materializers
    cannot clobber each other with a stale smaller total.  Paths that
    delete frame files use recount_extracted_frame_count instead.
    """
    actual = file_storage.count_frame_files(video_uuid) if count is None else max(0, int(count))
    with engine.begin() as conn:
        conn.execute(
            text('UPDATE videos SET extracted_frame_count = '
                 'MAX(COALESCE(extracted_frame_count, 0), :c) WHERE video_uuid = :u'),
            {"c": actual, "u": video_uuid})
    return actual


def delete_video(video_uuid):
    with engine.begin() as conn:
        conn.execute(text('DELETE FROM class_labels WHERE video_uuid = :u'), {"u": video_uuid})
        conn.execute(text('DELETE FROM videos WHERE video_uuid = :u'), {"u": video_uuid})


def get_video_frames(video_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM video_frames WHERE video_uuid = :u ORDER BY frame_number ASC'),
                              {"u": video_uuid})
        return _to_dict(result)


def get_frame_row(video_uuid, frame_number):
    with engine.connect() as conn:
        result = conn.execute(
            text('SELECT * FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": int(frame_number)}
        ).fetchone()
        return dict(result._mapping) if result else None


def get_annotated_video_frames(video_uuid):
    with engine.connect() as conn:
        result = conn.execute(
            text("""
                SELECT * FROM video_frames 
                WHERE video_uuid = :u 
                  AND (
                      frame_id IN (SELECT DISTINCT frame_id FROM frame_labels)
                      OR (bboxes_text IS NOT NULL AND TRIM(bboxes_text) != '')
                      OR (tags IS NOT NULL AND tags != '[]' AND TRIM(tags) != '')
                      OR (annotations_json IS NOT NULL AND TRIM(annotations_json) != '' AND
                          annotations_json NOT LIKE '%"objects": [], "classifications": []%')
                  ) 
                ORDER BY frame_number ASC
            """),
            {"u": video_uuid}
        )
        return _to_dict(result)


def frame_row_is_labeled(annotations_json, bboxes_text, tags,
                         has_frame_labels=False):
    """Single labeled-frame definition used by every count/cleanup.

    annotations_json, when present and parseable, is authoritative
    (objects or classifications); legacy bt/tags only count when aj
    is absent/empty.  Corrupt aj counts as labeled (unknown content
    must never be treated as empty and deleted/cleaned).  Frame
    attributes / ambiguity alone are annotations too.
    """
    import json as _json
    if has_frame_labels:
        return True
    aj = (annotations_json or '').strip() if isinstance(
        annotations_json, str) else annotations_json
    if aj:
        try:
            parsed = _json.loads(aj) if isinstance(aj, str) else aj
        except Exception:
            return True
        if isinstance(parsed, dict):
            return bool(parsed.get('objects')
                        or parsed.get('classifications')
                        or parsed.get('is_ambiguous')
                        or parsed.get('frame_attributes'))
        return True
    if bboxes_text and str(bboxes_text).strip():
        return True
    if tags and str(tags).strip() and str(tags).strip() != '[]':
        try:
            parsed_tags = _json.loads(tags) if isinstance(tags, str) else tags
            return isinstance(parsed_tags, list) and len(parsed_tags) > 0
        except Exception:
            return True
    return False


def delete_unlabeled_video_frames(video_uuid):
    with engine.begin() as conn:
        labeled_label_ids = {
            r[0] for r in conn.execute(
                text('SELECT DISTINCT frame_id FROM frame_labels')).fetchall()}
        rows = conn.execute(
            text('SELECT frame_id, annotations_json, bboxes_text, tags '
                 'FROM video_frames WHERE video_uuid = :u'),
            {"u": video_uuid}).fetchall()
        for fid, aj, bt, tg in rows:
            if not frame_row_is_labeled(aj, bt, tg, fid in labeled_label_ids):
                conn.execute(
                    text('DELETE FROM video_frames WHERE frame_id = :fid'),
                    {"fid": fid})
        new_total = conn.execute(
            text("SELECT COUNT(*) FROM video_frames WHERE video_uuid = :u"),
            {"u": video_uuid}
        ).scalar() or 0
        conn.execute(
            text("UPDATE videos SET frame_count = :fc WHERE video_uuid = :u"),
            {"fc": new_total, "u": video_uuid}
        )


def _recompute_labeled_count(conn, video_uuid):
    labeled_label_ids = {
        r[0] for r in conn.execute(
            text("SELECT DISTINCT fl.frame_id FROM frame_labels fl "
                 "INNER JOIN video_frames vf ON fl.frame_id = vf.frame_id "
                 "WHERE vf.video_uuid = :u"),
            {"u": video_uuid}
        ).fetchall()
    }
    rows = conn.execute(
        text("SELECT frame_id, bboxes_text, tags, annotations_json "
             "FROM video_frames WHERE video_uuid = :u"),
        {"u": video_uuid}
    ).fetchall()
    return sum(
        1 for fid, bt, tg, aj in rows
        if frame_row_is_labeled(aj, bt, tg, fid in labeled_label_ids))


def _format_coord(value):
    # Preserve sub-pixel precision: integer rounding turned a
    # 10.6..11.4 box into 11..11 (degenerate) in the projection.
    text = f"{float(value):.4f}".rstrip('0').rstrip('.')
    return text if text not in ('', '-0') else '0'


def _format_bbox_line(obj):
    bbox = obj.get_bbox() if hasattr(obj, 'get_bbox') else None
    if not bbox or len(bbox) != 4:
        return None
    try:
        coords = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    import math as _math
    if not all(_math.isfinite(v) for v in coords):
        return None
    if coords[2] - coords[0] < 1.0 or coords[3] - coords[1] < 1.0:
        return None
    label = str(getattr(obj, 'label', '') or '')
    obj_id = str(getattr(obj, 'id', '') or '')
    if any(ch in label + obj_id for ch in (',', '\n', '\r')):
        # Cannot round-trip through comma/newline-delimited text;
        # validate() rejects such label/id before save.
        return None
    x1, y1, x2, y2 = (_format_coord(v) for v in coords)
    return f"{x1},{y1},{x2},{y2},{label},{obj_id}" if obj_id else f"{x1},{y1},{x2},{y2},{label}"


def _norm_label_set(labels):
    """Strip-normalize a label collection: ' cat ' and 'cat' are the same
    class everywhere (add_class_label strips), so registration / skip-scan
    comparisons must not treat a whitespace variant as a different label."""
    return {str(x).strip() for x in (labels or []) if str(x).strip()}


# ---------------------------------------------------------------------------
# Dual-write invariant
#
# annotations_json is the single source of truth for a frame.
#   bboxes_text == _project_bboxes_text(ann_data)   (bbox objects only)
#   tags        == _project_tags(ann_data)          (classifications)
#   frame_labels == registered subset of ann_data labels
# No writer may store caller-supplied text in the projection columns:
# text input is parsed as a command, applied to ann_data, and the stored
# columns (and the response) carry the canonical projection. Storing the
# raw text is what left AABB seed rows of retained non-bbox objects,
# duplicate rows and no-id rows behind as residue that resurrected on
# reload while annotations_json said something else.
# ---------------------------------------------------------------------------

def _project_bboxes_text(ann_data):
    lines = []
    for obj in getattr(ann_data, 'objects', None) or []:
        if getattr(obj, 'type', None) == 'bbox':
            line = _format_bbox_line(obj)
            if line:
                lines.append(line)
    return "\n".join(lines)


def _project_tags(ann_data):
    classifications = list(getattr(ann_data, 'classifications', None) or [])
    return json.dumps(classifications, ensure_ascii=False) if classifications else ''


def _canonical_annotations_json(ann_data):
    if ann_data.objects or ann_data.classifications or ann_data.is_ambiguous \
            or getattr(ann_data, 'frame_attributes', None):
        return ann_data.to_json()
    return ''


class CorruptAnnotationsError(ValueError):
    """Stored annotations_json cannot be parsed; never overwrite it silently."""


def _parse_annotations_strict(raw):
    """Parse stored annotations_json or raise CorruptAnnotationsError.

    AnnotationData.from_json() swallows parse errors into an empty frame,
    which turned every read-modify-write on a corrupt frame into a silent
    wipe of whatever the payload still held.
    """
    from annotation_model import AnnotationData
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return AnnotationData()
    if isinstance(raw, dict):
        parsed = raw
    else:
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise CorruptAnnotationsError(f"annotations_json is not valid JSON: {exc}")
    if not isinstance(parsed, dict):
        raise CorruptAnnotationsError("annotations_json is not a JSON object.")
    objects = parsed.get('objects')
    if objects is not None and (not isinstance(objects, list)
                                 or any(not isinstance(o, dict) for o in objects)):
        raise CorruptAnnotationsError("annotations_json 'objects' must be a list of objects.")
    classifications = parsed.get('classifications')
    if classifications is not None and (not isinstance(classifications, list)
                                        or any(not isinstance(c, str) for c in classifications)):
        raise CorruptAnnotationsError("annotations_json 'classifications' must be a list of strings.")
    try:
        return AnnotationData.from_dict(parsed)
    except Exception as exc:
        raise CorruptAnnotationsError(f"annotations_json cannot be decoded: {exc}")


def _parse_extra_geometry(extra):
    """Parse a bboxes_text extra suffix into (kind, points, angle, holes).

    SAM tracking suffix: ``x;y|x;y|x;y|x;y|angle`` (4 OBB corners + angle
    token). Suggestion suffix: ``x;y|x;y|...`` polygon points, optionally
    followed by ``,hole|hole#hole`` after the first comma. Returns
    (None, [], None, []) when the suffix carries no usable geometry.
    """
    if not extra or '|' not in str(extra):
        return None, [], None, []
    text = str(extra).strip()
    holes = []
    if ',' in text:
        text, holes_text = text.split(',', 1)
        for hole_str in holes_text.split('#'):
            hole = []
            for token in hole_str.split('|'):
                if ';' in token:
                    try:
                        hole.append([float(token.split(';')[0]), float(token.split(';')[1])])
                    except (TypeError, ValueError):
                        hole = []
                        break
            if len(hole) >= 3:
                holes.append(hole)
    tokens = [t for t in text.split('|') if t.strip() != '']
    points = []
    angle = None
    for token in tokens:
        if ';' in token:
            try:
                points.append([float(token.split(';')[0]), float(token.split(';')[1])])
            except (TypeError, ValueError):
                return None, [], None, []
        else:
            try:
                angle = float(token)
            except (TypeError, ValueError):
                return None, [], None, []
    if len(points) == 4 and angle is not None:
        return 'obb', points, angle, holes
    if len(points) >= 3:
        return 'polygon', points, angle, holes
    return None, [], None, []


def _object_signature(obj):
    """Identity signature for exact-duplicate detection (z_order excluded:
    a re-appended copy differs only in stacking)."""
    try:
        data = obj.to_dict()
    except Exception:
        return None
    data.pop('z_order', None)
    return json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)


def normalize_annotation_data(ann_data, report=None):
    """Canonicalize object identity in place; returns the report dict.

    Import/restore/migration path (API saves reject duplicates instead):
    - empty id            -> assigned a fresh id
    - exact duplicate     -> extra copies dropped
    - bbox shadow         -> a bbox object sharing a non-bbox object's id
                             is the AABB seed residue; the bbox is dropped
    - distinct same id    -> later object keeps its geometry under a new id
    - stale derived bbox  -> non-bbox object's bbox field re-synced to its
                             geometry AABB (only when the field is present)
    """
    if report is None:
        report = {}
    for key in ('exact_duplicates_removed', 'bbox_shadows_removed',
                'ids_reassigned', 'empty_ids_assigned', 'bbox_fields_synced'):
        report.setdefault(key, 0)
    from annotation_model import geometry_aabb

    kept = []
    by_id = {}
    for obj in list(ann_data.objects or []):
        oid = str(getattr(obj, 'id', '') or '').strip()
        if not oid:
            obj.id = str(uuid.uuid4())
            report['empty_ids_assigned'] += 1
            kept.append(obj)
            by_id[obj.id] = obj
            continue
        obj.id = oid
        existing = by_id.get(oid)
        if existing is None:
            kept.append(obj)
            by_id[oid] = obj
            continue
        if _object_signature(existing) == _object_signature(obj):
            report['exact_duplicates_removed'] += 1
            continue
        existing_is_bbox = getattr(existing, 'type', None) == 'bbox'
        obj_is_bbox = getattr(obj, 'type', None) == 'bbox'
        if existing_is_bbox != obj_is_bbox:
            # One of them is the AABB seed of the other: keep the shape.
            report['bbox_shadows_removed'] += 1
            if existing_is_bbox:
                kept[kept.index(existing)] = obj
                by_id[oid] = obj
            continue
        obj.id = str(uuid.uuid4())
        report['ids_reassigned'] += 1
        kept.append(obj)
        by_id[obj.id] = obj
    ann_data.objects = kept

    for obj in ann_data.objects:
        if getattr(obj, 'type', None) != 'bbox' and getattr(obj, 'bbox', None):
            aabb = geometry_aabb(obj)
            if aabb is not None and [float(v) for v in obj.bbox] != [float(v) for v in aabb]:
                obj.bbox = [float(v) for v in aabb]
                report['bbox_fields_synced'] += 1
    ann_data.sanitize_classifications()
    return report


def _materialize_text_frame(bboxes_text, tags_text, annotation_type=None, report=None):
    """Build ann_data for a frame that only has legacy text columns.

    Pure bboxes_text/tags frames are materialized into annotations_json
    so the text columns become projections instead of a second truth.
    Malformed text lines are skipped (counted), never guessed.
    """
    from annotation_model import AnnotationData, AnnotationObject
    from bbox_writer import parse_bbox_line
    if report is None:
        report = {}
    report.setdefault('malformed_text_lines', 0)
    ann_data = AnnotationData()
    materialized = False
    if bboxes_text and str(bboxes_text).strip():
        for line in str(bboxes_text).split('\n'):
            if not line.strip():
                continue
            parsed = parse_bbox_line(line)
            if parsed is None or not parsed['label']:
                report['malformed_text_lines'] += 1
                continue
            x1, y1, x2, y2 = parsed['rect']
            rect = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                report['malformed_text_lines'] += 1
                continue
            oid = parsed['object_id'] or str(uuid.uuid4())
            if not parsed['object_id']:
                report['empty_ids_assigned'] = report.get('empty_ids_assigned', 0) + 1
            kind, points, angle, holes = _parse_extra_geometry(parsed['extra'])
            obj = None
            if kind == 'obb' and annotation_type in ('obb', 'mixed'):
                obj = _make_obb_object(oid, parsed['label'], points, angle)
            elif kind in ('obb', 'polygon') and annotation_type in ('segmentation', 'mixed'):
                obj = AnnotationObject(id=oid, type='polygon', label=parsed['label'],
                                       points=points, holes=holes, bbox=rect)
            if obj is None:
                obj = AnnotationObject(id=oid, type='bbox', label=parsed['label'], bbox=rect)
            ann_data.objects.append(obj)
            materialized = True
    if tags_text and str(tags_text).strip() and str(tags_text).strip() != '[]':
        try:
            parsed_tags = json.loads(tags_text)
        except (TypeError, ValueError):
            parsed_tags = None
            report['corrupt_tags'] = report.get('corrupt_tags', 0) + 1
        if isinstance(parsed_tags, list):
            ann_data.classifications = [str(t) for t in parsed_tags if str(t).strip()]
            ann_data.sanitize_classifications()
            if ann_data.classifications:
                materialized = True
    if materialized:
        report['pure_text_materialized'] = report.get('pure_text_materialized', 0) + 1
    return ann_data


def _make_obb_object(oid, label, corners, angle):
    import math as _math
    from annotation_model import AnnotationObject
    cx = sum(p[0] for p in corners) / len(corners)
    cy = sum(p[1] for p in corners) / len(corners)
    w = _math.hypot(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1])
    h = _math.hypot(corners[2][0] - corners[1][0], corners[2][1] - corners[1][1])
    aabb = [min(p[0] for p in corners), min(p[1] for p in corners),
            max(p[0] for p in corners), max(p[1] for p in corners)]
    return AnnotationObject(
        id=oid, type='obb', label=label, points=[list(p) for p in corners],
        bbox=aabb, angle_deg=angle,
        obb={'corners': [list(p) for p in corners], 'cx': cx, 'cy': cy,
             'w': w, 'h': h, 'angle_deg': angle})


def normalize_frame_payload(annotations_json, bboxes_text, tags,
                            annotation_type=None):
    """One normalization for import / restore / migration.

    Returns (ann_data, canonical_aj, canonical_bt, canonical_tags, report).
    Raises CorruptAnnotationsError for an unparseable annotations_json:
    the caller skips the whole frame instead of overwriting it.
    """
    report = {}
    if annotations_json and str(annotations_json).strip():
        ann_data = _parse_annotations_strict(annotations_json)
        # Merge classifications that only exist in the tags column
        # instead of silently dropping them when aj is non-empty.
        if tags and str(tags).strip() and str(tags).strip() != '[]':
            try:
                parsed_tags = json.loads(tags)
            except (TypeError, ValueError):
                parsed_tags = None
                report['corrupt_tags'] = report.get('corrupt_tags', 0) + 1
            if isinstance(parsed_tags, list):
                merged = 0
                for tag in parsed_tags:
                    tag = str(tag).strip()
                    if tag and tag not in ann_data.classifications:
                        ann_data.classifications.append(tag)
                        merged += 1
                if merged:
                    report['merged_tag_classifications'] = \
                        report.get('merged_tag_classifications', 0) + merged
                    ann_data.sanitize_classifications()
        # Legacy bbox lines not represented in aj are ghost residue:
        # never resurrect them, but count them in the report instead
        # of dropping them silently.
        if bboxes_text and str(bboxes_text).strip():
            aj_ids = {str(o.id) for o in ann_data.objects}
            ghost = 0
            for line in str(bboxes_text).split('\n'):
                if not line.strip():
                    continue
                from bbox_writer import parse_bbox_line
                parsed_line = parse_bbox_line(line)
                if parsed_line is None:
                    report['malformed_text_lines'] = \
                        report.get('malformed_text_lines', 0) + 1
                    continue
                oid = parsed_line['object_id']
                if oid and oid in aj_ids:
                    continue
                # An id-less line matching an aj bbox exactly is its
                # projection; anything else is residue.
                rect = parsed_line['rect']
                if not oid and any(
                        getattr(o, 'type', None) == 'bbox'
                        and o.bbox and len(o.bbox) == 4
                        and all(abs(float(o.bbox[i]) - float(rect[i])) <= 0.5
                                for i in range(4))
                        and str(o.label).strip() == parsed_line['label']
                        for o in ann_data.objects):
                    continue
                ghost += 1
            if ghost:
                report['bt_ghost_lines_dropped'] = \
                    report.get('bt_ghost_lines_dropped', 0) + ghost
    else:
        ann_data = _materialize_text_frame(bboxes_text, tags, annotation_type, report)
    normalize_annotation_data(ann_data, report)
    return (ann_data, _canonical_annotations_json(ann_data),
            _project_bboxes_text(ann_data), _project_tags(ann_data), report)


def load_frame_ann_data(video_uuid, frame_number, annotation_type=None):
    """Strict read-modify-write load for AI/background writers.

    Returns (ann_data, error_message).  Corrupt annotations_json is
    an error (never an empty frame to overwrite); pure bt/tags frames
    are materialized with the video's annotation_type so polygon/OBB
    shape suffixes survive.  Missing frame is an error too.
    """
    from annotation_model import AnnotationData
    with engine.connect() as conn:
        row = conn.execute(
            text('SELECT annotations_json, bboxes_text, tags FROM video_frames '
                 'WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": int(frame_number)}).fetchone()
        if row is None:
            return None, f"Frame #{frame_number} not found."
        aj, bt, tg = row[0], row[1], row[2]
        if annotation_type is None:
            at_row = conn.execute(
                text('SELECT annotation_type FROM videos WHERE video_uuid = :u'),
                {"u": video_uuid}).fetchone()
            annotation_type = at_row[0] if at_row and at_row[0] else None
    if aj and str(aj).strip():
        try:
            ann_data = _parse_annotations_strict(aj)
        except CorruptAnnotationsError as exc:
            return None, (f"Frame #{frame_number} has corrupt "
                          f"annotations_json and was not modified: {exc}")
        # Merge tags-only classifications (same rule as normalize).
        if tg and str(tg).strip() and str(tg).strip() != '[]':
            try:
                parsed_tags = json.loads(tg)
            except (TypeError, ValueError):
                parsed_tags = None
            if isinstance(parsed_tags, list):
                for tag in parsed_tags:
                    tag = str(tag).strip()
                    if tag and tag not in ann_data.classifications:
                        ann_data.classifications.append(tag)
                ann_data.sanitize_classifications()
        return ann_data, None
    return _materialize_text_frame(bt, tg, annotation_type), None


def _apply_retained_command(obj, rect, label, extra):
    """Apply a tracking AABB command to a retained non-bbox object.

    The command rect is the object's new AABB seed. With a geometry
    suffix (OBB corners / polygon points) the shape is replaced by the
    tracked geometry; without one the shape is rigidly translated by
    the AABB delta measured on the geometry itself (the derived bbox
    field may be stale and must not define the delta). Afterwards
    obj.bbox is the geometry AABB and the label matches the command.
    """
    import math as _math
    from annotation_model import geometry_aabb, translate_object_geometry
    kind, points, angle, holes = _parse_extra_geometry(extra)
    old_aabb = geometry_aabb(obj)
    old_holes = [ [list(p) for p in hole]
                  for hole in (getattr(obj, 'holes', None) or []) ]
    if kind == 'obb' and getattr(obj, 'type', None) == 'obb':
        old_center = None
        if old_aabb is not None:
            old_center = [(old_aabb[0] + old_aabb[2]) / 2, (old_aabb[1] + old_aabb[3]) / 2]
        obj.points = [list(p) for p in points]
        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        w = _math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
        h = _math.hypot(points[2][0] - points[1][0], points[2][1] - points[1][1])
        if not isinstance(getattr(obj, 'obb', None), dict):
            obj.obb = {}
        # Auxiliary point lists ride along by the centroid delta so they
        # do not keep pointing at the pre-tracking location.
        if old_center is not None:
            from annotation_model import _translate_points_in_place
            seen = set()
            for key in ("polygon", "semantic_polygon", "orientation_axis"):
                _translate_points_in_place(obj.obb.get(key),
                                           cx - old_center[0], cy - old_center[1], seen)
        obj.obb['corners'] = [list(p) for p in points]
        obj.obb['cx'] = cx
        obj.obb['cy'] = cy
        obj.obb['w'] = w
        obj.obb['h'] = h
        if angle is not None:
            obj.obb['angle_deg'] = angle
            obj.angle_deg = angle
    elif kind in ('obb', 'polygon') and getattr(obj, 'type', None) in ('polygon', 'mask'):
        obj.points = [list(p) for p in points]
        if holes:
            obj.holes = holes
        elif old_holes and old_aabb is not None:
            # Extra replaced the outer ring but carried no holes:
            # carry existing holes along by the same AABB affine map
            # instead of leaving them at the pre-tracking location.
            new_aabb = [min(p[0] for p in points), min(p[1] for p in points),
                        max(p[0] for p in points), max(p[1] for p in points)]
            sw = float(old_aabb[2]) - float(old_aabb[0])
            sh = float(old_aabb[3]) - float(old_aabb[1])
            if sw > 0 and sh > 0:
                sx = (new_aabb[2] - new_aabb[0]) / sw
                sy = (new_aabb[3] - new_aabb[1]) / sh
                obj.holes = [
                    [[new_aabb[0] + (float(p[0]) - float(old_aabb[0])) * sx,
                      new_aabb[1] + (float(p[1]) - float(old_aabb[1])) * sy]
                     for p in hole]
                    for hole in old_holes]
    else:
        if old_aabb is not None:
            # Follow center AND size: affine-map the shape from its
            # old AABB onto the tracked rect.
            from annotation_model import affine_object_geometry
            affine_object_geometry(
                obj, [float(v) for v in old_aabb],
                [float(v) for v in rect])
    obj.label = str(label).strip()
    new_aabb = geometry_aabb(obj)
    if new_aabb is not None:
        obj.bbox = [float(v) for v in new_aabb]
    else:
        obj.bbox = [float(v) for v in rect]


def _rebuild_frame_labels_conn(conn, frame_id, video_uuid, ann_data):
    """frame_labels from ann_data only (registered subset)."""
    conn.execute(text('DELETE FROM frame_labels WHERE frame_id = :fid'), {"fid": frame_id})
    unique_labels = _norm_label_set(ann_data.get_unique_labels())
    if not unique_labels:
        return unique_labels, set()
    reg_rows = conn.execute(
        text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
        {"vu": video_uuid}
    ).fetchall()
    reg_set = _norm_label_set(r[0] for r in reg_rows)
    allowed = [lbl for lbl in unique_labels if lbl in reg_set]
    if allowed:
        conn.execute(
            text('INSERT INTO frame_labels (frame_id, label_name) VALUES (:fid, :ln)'),
            [{"fid": frame_id, "ln": label} for label in allowed])
    return unique_labels, reg_set

DUAL_WRITE_MIGRATION_KEY = 'dual_write_dedupe_v1'


def migrate_dedupe_dual_write(dry_run=False, force=False):
    """One-time stock cleanup of dual-write residue.

    Every frame is run through normalize_frame_payload: exact duplicates
    and bbox shadows drop, distinct same-id objects keep geometry under
    a fresh id, empty ids mint, pure-text frames materialize into
    annotations_json, and bboxes_text/tags are regenerated as
    projections. Corrupt annotations_json frames are skipped whole
    (never overwritten) and frames whose normalized form still fails
    validation are left untouched; both are counted in the report.
    Changed frames get version+1 and rebuilt frame_labels. A marker row
    makes the migration one-time; dry_run reports without writing (and
    without setting the marker), force re-runs (idempotent: a second
    run changes nothing).
    """
    report = {
        'dry_run': bool(dry_run),
        'skipped_marker': False,
        'frames_scanned': 0,
        'frames_changed': 0,
        'corrupt_skipped': 0,
        'invalid_skipped': 0,
        'exact_duplicates_removed': 0,
        'bbox_shadows_removed': 0,
        'ids_reassigned': 0,
        'empty_ids_assigned': 0,
        'bbox_fields_synced': 0,
        'pure_text_materialized': 0,
        'malformed_text_lines': 0,
        'corrupt_tags': 0,
        'merged_tag_classifications': 0,
        'bt_ghost_lines_dropped': 0,
        'projection_residue_cleared': 0,
    }
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        conn.execute(text(
            'CREATE TABLE IF NOT EXISTS schema_migrations '
            '(migration_key TEXT PRIMARY KEY, applied_at_ms INTEGER, report_json TEXT)'))
        marker = conn.execute(
            text('SELECT migration_key FROM schema_migrations WHERE migration_key = :k'),
            {"k": DUAL_WRITE_MIGRATION_KEY}).fetchone()
        if marker and not force and not dry_run:
            report['skipped_marker'] = True
            return report

        rows = conn.execute(text(
            'SELECT vf.frame_id, vf.video_uuid, vf.frame_number, vf.annotations_json, '
            'vf.bboxes_text, vf.tags, v.annotation_type '
            'FROM video_frames vf LEFT JOIN videos v ON v.video_uuid = vf.video_uuid'
        )).fetchall()
        affected_videos = set()
        for row in rows:
            fid, vu, _fn, aj_raw, bt_raw, tags_raw, ann_type = row
            report['frames_scanned'] += 1
            try:
                ann_data, canon_aj, canon_bt, canon_tags, frame_report = \
                    normalize_frame_payload(aj_raw, bt_raw, tags_raw, ann_type)
            except CorruptAnnotationsError:
                report['corrupt_skipped'] += 1
                continue
            if ann_data.validate():
                report['invalid_skipped'] += 1
                continue
            for key in ('exact_duplicates_removed', 'bbox_shadows_removed',
                        'ids_reassigned', 'empty_ids_assigned',
                        'bbox_fields_synced', 'pure_text_materialized',
                        'malformed_text_lines', 'corrupt_tags',
                        'merged_tag_classifications',
                        'bt_ghost_lines_dropped'):
                report[key] += frame_report.get(key, 0)
            identity_changed = any(frame_report.get(k, 0) for k in (
                'exact_duplicates_removed', 'bbox_shadows_removed',
                'ids_reassigned', 'empty_ids_assigned',
                'bbox_fields_synced', 'pure_text_materialized',
                'merged_tag_classifications'))
            # Semantic projection comparison: trailing newline / '[]'
            # tags / NULL vs '' are the same projection, not residue.
            bt_stored = (bt_raw or '').strip()
            tags_stored = (tags_raw or '').strip()
            if tags_stored == '[]':
                tags_stored = ''
            projection_changed = (bt_stored != canon_bt.strip()
                                  or tags_stored != canon_tags.strip())
            if projection_changed:
                report['projection_residue_cleared'] += 1
            if not identity_changed and not projection_changed:
                continue
            report['frames_changed'] += 1
            if dry_run:
                continue
            conn.execute(
                text('UPDATE video_frames SET annotations_json = :aj, bboxes_text = :bt, '
                     'tags = :tg, version = COALESCE(version, 1) + 1, updated_at_ms = :t '
                     'WHERE frame_id = :fid'),
                {"aj": canon_aj, "bt": canon_bt, "tg": canon_tags,
                 "t": now_ms, "fid": fid})
            _rebuild_frame_labels_conn(conn, fid, vu, ann_data)
            if vu:
                affected_videos.add(vu)
        if not dry_run:
            for vu in affected_videos:
                conn.execute(
                    text('UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u'),
                    {"c": _recompute_labeled_count(conn, vu), "u": vu})
            conn.execute(
                text('INSERT INTO schema_migrations (migration_key, applied_at_ms, report_json) '
                     'VALUES (:k, :t, :r) ON CONFLICT(migration_key) DO UPDATE SET '
                     'applied_at_ms = :t, report_json = :r'),
                {"k": DUAL_WRITE_MIGRATION_KEY, "t": now_ms,
                 "r": json.dumps(report, ensure_ascii=False)})
    logging.info(f"Dual-write dedupe migration report: {report}")
    return report

def _decode_json_string_token(raw_token):
    """Decode a JSON string body (unicode/quote/backslash escapes)."""
    import json as _json
    try:
        return _json.loads('"' + raw_token + '"')
    except Exception:
        return raw_token.replace('\\"', '"').replace('\\\\', '\\')


def _escaped_key_pattern(word):
    """Regex for a JSON key whose letters may be unicode-escaped."""
    return ''.join(
        '(?:%s|\\\\u%04x)' % (ch, ord(ch)) for ch in word)


def _labels_from_corrupt_annotations(raw, _bare_list=True):
    """Best-effort label extraction from an unparseable annotations_json /
    tags payload. A truncated/escaped planted payload must not make its
    label invisible to the interpolation skip scan (laundering via
    corruption): unicode-escaped keys/values, escaped quotes inside the
    label, damaged classifications/tags lists, and bare damaged tags
    lists are all decoded strictly."""
    import re as _re
    labels = set()
    if not raw:
        return labels
    text_raw = str(raw)
    token = r'"((?:\\.|[^"\\])*)"'
    def _quote_is_escaped(pos):
        # A \"label\": fragment inside a JSON string value (e.g. an object
        # note) is free text, not a structured field; only an unescaped
        # key quote counts. Odd run of backslashes => escaped quote.
        n = 0
        i = pos - 1
        while i >= 0 and text_raw[i] == '\\':
            n += 1
            i -= 1
        return n % 2 == 1

    for m in _re.finditer(
            r'"' + _escaped_key_pattern('label') + r'"\s*:\s*' + token,
            text_raw, _re.IGNORECASE):
        if _quote_is_escaped(m.start()):
            continue
        val = _decode_json_string_token(m.group(1)).strip()
        if val:
            labels.add(val)
    for m in _re.finditer(r"'label'\s*:\s*'([^']+)'", text_raw):
        if m.group(1).strip():
            labels.add(m.group(1).strip())
    for key in ('classifications', 'tags'):
        for m in _re.finditer(
                r'"' + _escaped_key_pattern(key) + r'"\s*:\s*\[([^\]]*)',
                text_raw, _re.IGNORECASE):
            if _quote_is_escaped(m.start()):
                continue
            segment = m.group(1)
            for s in _re.finditer(token, segment):
                val = _decode_json_string_token(s.group(1)).strip()
                if val:
                    labels.add(val)
            for s in _re.finditer(r"'([^']+)'", segment):
                if s.group(1).strip():
                    labels.add(s.group(1).strip())
    stripped = text_raw.strip()
    if _bare_list and stripped.startswith('['):
        for s in _re.finditer(token, stripped):
            val = _decode_json_string_token(s.group(1)).strip()
            if val:
                labels.add(val)
        for s in _re.finditer(r"'([^']+)'", stripped):
            if s.group(1).strip():
                labels.add(s.group(1).strip())
    elif _bare_list and _re.fullmatch(r"[^\s\[\]{},:\"']+", stripped or ''):
        labels.add(stripped)
    return labels


_FREE_TEXT_KEYS = frozenset({
    'note', 'notes', 'comment', 'comments', 'text', 'description',
    'remark', 'remarks', 'caption',
})
_STRUCTURED_LABEL_KEYS = frozenset({
    'label', 'classifications', 'classification', 'tags', 'tag', 'objects',
})


def _labels_from_parsed_annotations(node, depth=0, _structured=False):
    """Recursively collect labels from structured label/classifications/
    tags/objects fields of parsed JSON of any shape (objects as
    dict/string, classifications as string, nested structures). Free
    text is never scanned: a label mentioned in an object note (plain
    text or an embedded '{"label": ...}' fragment) is not an existing
    label, so it neither blocks nor launders a later registration."""
    labels = set()
    if depth > 32:
        return labels
    if isinstance(node, dict):
        for key, value in node.items():
            lk = key.strip().lower() if isinstance(key, str) else ''
            if lk in _FREE_TEXT_KEYS:
                continue
            if lk == 'label' and isinstance(value, str) and value.strip():
                labels.add(value.strip())
            elif lk in ('classifications', 'classification', 'tags', 'tag'):
                if isinstance(value, str) and value.strip():
                    labels.add(value.strip())
                    labels.update(_labels_from_corrupt_annotations(
                        value, _bare_list=False))
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str) and item.strip():
                            labels.add(item.strip())
            elif lk == 'objects' and isinstance(value, str) and value.strip():
                found = _labels_from_corrupt_annotations(
                    value, _bare_list=False)
                labels.update(found)
                if not found and ' ' not in value.strip():
                    labels.add(value.strip())
            labels.update(_labels_from_parsed_annotations(
                value, depth + 1, lk in _STRUCTURED_LABEL_KEYS))
    elif isinstance(node, list):
        for item in node:
            labels.update(_labels_from_parsed_annotations(
                item, depth + 1, _structured))
    elif isinstance(node, str) and _structured:
        low = node.lower()
        if 'label' in low or 'classifications' in low or '"tags"' in low:
            labels.update(_labels_from_corrupt_annotations(
                node, _bare_list=False))
    return labels


def _labels_from_annotations_raw(raw):
    """Labels in a stored annotations_json, including corrupt payloads and
    valid-JSON-but-wrong-shape payloads (objects non-list etc.):
    AnnotationData.from_json swallows errors and returns empty, so walk
    the parsed structure strictly and fall back to text extraction."""
    import json as _json
    from annotation_model import AnnotationData
    try:
        parsed = _json.loads(str(raw))
    except Exception:
        return _labels_from_corrupt_annotations(raw)
    labels = _labels_from_parsed_annotations(parsed)
    try:
        labels.update(AnnotationData.from_json(str(raw)).get_unique_labels())
    except Exception:
        pass
    return {str(x).strip() for x in labels if str(x).strip()}


# ---- warning noise dedupe ----------------------------------------------
# A skipped-unregistered warning is reported once per (user, video, frame,
# label); repeats by the same user on the same frame are noise (unrelated
# ops re-reporting the same ghost). A different user still gets warned,
# and registration/removal clears the entry so a re-plant warns again.
_warned_skipped_lock = threading.Lock()
_warned_skipped = set()


def _filter_unwarned_skipped(user, video_uuid, frame_number, labels):
    """Labels not yet warned about for this user/frame (does not mark)."""
    with _warned_skipped_lock:
        return [lbl for lbl in labels
                if (user, video_uuid, frame_number, lbl) not in _warned_skipped]


def _mark_skipped_warned(user, video_uuid, frame_number, labels):
    with _warned_skipped_lock:
        if len(_warned_skipped) > 10000:
            _warned_skipped.clear()
        for lbl in labels:
            _warned_skipped.add((user, video_uuid, frame_number, lbl))


def _forget_skipped_warnings(video_uuid, labels=None, frame_number=None):
    with _warned_skipped_lock:
        _warned_skipped.difference_update({
            entry for entry in _warned_skipped
            if entry[1] == video_uuid
            and (labels is None or entry[3] in labels)
            and (frame_number is None or entry[2] == frame_number)
        })


def _label_counts(ann_data):
    """Occurrences per label (objects + classifications), strip-normalized.
    Appending another object with an already-warned ghost label is a new
    introduction and must warn again; an identical re-save must not."""
    counts = {}
    for obj in getattr(ann_data, 'objects', None) or []:
        lbl = str(getattr(obj, 'label', '') or '').strip()
        if lbl:
            counts[lbl] = counts.get(lbl, 0) + 1
    for lbl in getattr(ann_data, 'classifications', None) or []:
        lbl = str(lbl or '').strip()
        if lbl:
            counts[lbl] = counts.get(lbl, 0) + 1
    return counts


def _skipped_to_warn(user, video_uuid, frame_number, skipped,
                     pre_counts=None, new_counts=None, always=False):
    if always:
        return list(skipped)
    unwarned = set(_filter_unwarned_skipped(
        user, video_uuid, frame_number, skipped))
    pre_counts = pre_counts or {}
    new_counts = new_counts or {}
    return [lbl for lbl in skipped
            if lbl in unwarned
            or new_counts.get(lbl, 0) > pre_counts.get(lbl, 0)]


def _class_registration_warning_fields(newly_registered, skipped_unregistered=()):
    """Response fields so class auto-registration / blocked registration is
    never silent: explicit admin introduction creates the class (warn, it may
    be a typo); interpolation of an endpoint-only unregistered class does not
    register it (warn, exports will drop it until it is registered)."""
    fields = {}
    warnings = []
    newly = sorted({str(x) for x in (newly_registered or []) if str(x).strip()})
    skipped = sorted({str(x) for x in (skipped_unregistered or []) if str(x).strip()})
    if newly:
        fields['newly_registered_classes'] = newly
        warnings.append(
            "Auto-registered new class label(s): " + ", ".join(newly) +
            ". If this was a typo, rename or delete the class."
        )
    if skipped:
        fields['skipped_unregistered_classes'] = skipped
        warnings.append(
            "Class label(s) not registered (this operation did not register "
            "them): " + ", ".join(skipped) +
            ". Register the class explicitly or exports will drop it."
        )
    if warnings:
        fields['warnings'] = warnings
    return fields


@db_retry()
def save_frame_annotations(video_uuid, frame_number, annotations_json_str, expected_version=None, user=None, auto_register_classes=False):
    # Validate JSON shape strictly before touching the database
    import json as _json
    from annotation_model import AnnotationData, assert_finite_numbers, assert_no_bool_numbers, strict_json_loads
    if annotations_json_str is not None and str(annotations_json_str).strip() != '':
        if isinstance(annotations_json_str, dict):
            parsed = annotations_json_str
            try:
                assert_finite_numbers(parsed)
                for idx, o in enumerate(parsed.get('objects') or [] if isinstance(parsed.get('objects'), list) else []):
                    if isinstance(o, dict):
                        assert_no_bool_numbers(o, f'$.objects[{idx}]')
                annotations_json_str = _json.dumps(parsed, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                return {"success": False, "message": f"Invalid annotations_json: {exc}"}
        else:
            try:
                parsed = strict_json_loads(annotations_json_str)
                assert_finite_numbers(parsed)
            except (TypeError, ValueError) as exc:
                return {"success": False, "message": f"Invalid annotations_json: {exc}"}
            if not isinstance(parsed, dict):
                return {"success": False, "message": "Invalid annotations_json: expected a JSON object."}
            if 'objects' in parsed:
                if not isinstance(parsed['objects'], list):
                    return {"success": False, "message": "Invalid annotations_json: 'objects' must be a list."}
                if any(not isinstance(o, dict) for o in parsed['objects']):
                    return {"success": False, "message": "Invalid annotations_json: every item in 'objects' must be a JSON object."}
                try:
                    for idx, o in enumerate(parsed['objects']):
                        assert_no_bool_numbers(o, f'$.objects[{idx}]')
                except ValueError as exc:
                    return {"success": False, "message": f"Invalid annotations_json: {exc}"}
            if 'classifications' in parsed:
                if not isinstance(parsed['classifications'], list):
                    return {"success": False, "message": "Invalid annotations_json: 'classifications' must be a list."}
                if any(not isinstance(c, str) or not c.strip() for c in parsed['classifications']):
                    return {"success": False, "message": "Invalid annotations_json: every item in 'classifications' must be a non-empty string."}
        try:
            ann_data = AnnotationData.from_dict(parsed)
            val_errors = ann_data.validate()
            if val_errors:
                return {"success": False, "message": f"Invalid annotation object(s): {val_errors[0]}", "errors": val_errors}
            assert_finite_numbers(ann_data.to_dict())
            annotations_json_str = _json.dumps(ann_data.to_dict(), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            return {"success": False, "message": f"Invalid annotations_json: {exc}"}
    else:
        ann_data = AnnotationData.empty()
        annotations_json_str = ''

    # Projection columns are derived from ann_data, never caller text.
    synced_tags = _project_tags(ann_data)
    synced_bboxes_text = _project_bboxes_text(ann_data)

    now_ms = int(time.time() * 1000)
    _warn_pending = []
    _newly_registered_done = []
    _removed_labels = set()
    with engine.begin() as conn:
        frame = conn.execute(
            text('SELECT frame_id, version, last_modified_by, updated_at_ms, annotations_json, bboxes_text, tags FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": frame_number}
        ).fetchone()

        if not frame:
            logging.error(f"Failed to find frame_id for video {video_uuid}, frame {frame_number}")
            return {"success": False, "not_found": True, "message": "Frame not found."}

        frame_id = frame._mapping['frame_id']
        curr_ver = frame._mapping.get('version')
        if curr_ver is None:
            curr_ver = 1
        curr_user = frame._mapping.get('last_modified_by') or 'unknown'

        if expected_version is not None:
            if int(expected_version) != int(curr_ver):
                return {
                    "success": False,
                    "conflict": True,
                    "current_version": curr_ver,
                    "last_modified_by": curr_user,
                    "message": f"Conflict detected: Frame #{frame_number} was modified by {curr_user} (version {curr_ver}). Your version {expected_version} is outdated."
                }
            # Atomic conditional update
            res = conn.execute(
                text("""
                    UPDATE video_frames 
                    SET annotations_json = :aj,
                        bboxes_text = :bt,
                        tags = :tg,
                        version = COALESCE(version, 1) + 1, 
                        updated_at_ms = :t, 
                        last_modified_by = :u 
                    WHERE frame_id = :fid 
                      AND (version = :exp OR (version IS NULL AND :exp = 1))
                """),
                {
                    "aj": annotations_json_str,
                    "bt": synced_bboxes_text,
                    "tg": synced_tags,
                    "t": now_ms,
                    "u": user or 'system',
                    "fid": frame_id,
                    "exp": int(expected_version)
                }
            )
            if res.rowcount == 0:
                latest = conn.execute(
                    text("SELECT version, last_modified_by FROM video_frames WHERE frame_id = :fid"),
                    {"fid": frame_id}
                ).fetchone()
                latest_v = (latest._mapping.get('version') if latest else None) or 1
                latest_u = (latest._mapping.get('last_modified_by') if latest else None) or 'unknown'
                return {
                    "success": False,
                    "conflict": True,
                    "current_version": latest_v,
                    "last_modified_by": latest_u,
                    "message": f"Conflict detected: Frame #{frame_number} was modified by {latest_u} (version {latest_v}). Your version {expected_version} is outdated."
                }
            new_version = int(expected_version) + 1
        else:
            new_version = curr_ver + 1
            conn.execute(
                text('UPDATE video_frames SET annotations_json = :aj, bboxes_text = :bt, tags = :tg, version = :v, updated_at_ms = :t, last_modified_by = :u WHERE frame_id = :fid'),
                {"aj": annotations_json_str, "bt": synced_bboxes_text, "tg": synced_tags, "v": new_version, "t": now_ms, "u": user or 'system', "fid": frame_id}
            )

        pre_labels = set()
        pre_counts = {}
        prev_aj = (frame._mapping.get('annotations_json') or '').strip()
        if prev_aj:
            pre_labels.update(_labels_from_annotations_raw(prev_aj))
            try:
                pre_counts = _label_counts(AnnotationData.from_json(prev_aj))
            except Exception:
                pre_counts = {}
        prev_bt = (frame._mapping.get('bboxes_text') or '').strip()
        if prev_bt:
            pre_labels.update(extract_labels(prev_bt))

        conn.execute(text('DELETE FROM frame_labels WHERE frame_id = :fid'), {"fid": frame_id})
        pre_labels = _norm_label_set(pre_labels)
        unique_labels = _norm_label_set(ann_data.get_unique_labels())
        newly_registered = []
        skipped_unregistered = []
        if unique_labels:
            reg_rows = conn.execute(
                text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                {"vu": video_uuid}
            ).fetchall()
            reg_set = _norm_label_set(r[0] for r in reg_rows)
            if auto_register_classes:
                newly_introduced = [lbl for lbl in unique_labels if lbl not in pre_labels]
                newly_registered = [lbl for lbl in newly_introduced if lbl not in reg_set]
                for label in newly_introduced:
                    conn.execute(
                        text(
                            'INSERT INTO class_labels (video_uuid, label_name, create_time_ms) VALUES (:vu, :ln, :c) ON CONFLICT(video_uuid, label_name) DO NOTHING'),
                        {"vu": video_uuid, "ln": label, "c": int(time.time() * 1000)}
                    )
                    reg_set.add(label)
            allowed_labels = [lbl for lbl in unique_labels if lbl in reg_set]
            # Warn for every role: a non-admin save of an unregistered label
            # is not registered and exports drop it; that must not be silent.
            # Dedupe repeats for the same user/frame/label (noise).
            _skipped_all = [lbl for lbl in unique_labels if lbl not in reg_set]
            # Dedupe identical re-saves, but appending another object with
            # the same ghost label warns again (count increased).
            skipped_unregistered = _skipped_to_warn(
                user or 'system', video_uuid, frame_number, _skipped_all,
                pre_counts, _label_counts(ann_data))
            _warn_pending = list(skipped_unregistered)
            _newly_registered_done = list(newly_registered)
            _removed_labels = pre_labels - unique_labels
            if allowed_labels:
                labels_to_insert = [{"fid": frame_id, "ln": label} for label in allowed_labels]
                conn.execute(text('INSERT INTO frame_labels (frame_id, label_name) VALUES (:fid, :ln)'), labels_to_insert)

        new_labeled_count = _recompute_labeled_count(conn, video_uuid)
        conn.execute(text('UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u'),
                     {"c": new_labeled_count, "u": video_uuid})

        _result = {
            "success": True,
            "version": new_version,
            "last_modified_by": user or 'system',
            "bboxes_text": synced_bboxes_text,
            "tags": synced_tags,
            **_class_registration_warning_fields(newly_registered, skipped_unregistered),
        }
    _mark_skipped_warned(user or 'system', video_uuid, frame_number, _warn_pending)
    if _newly_registered_done:
        _forget_skipped_warnings(video_uuid, labels=set(_newly_registered_done))
    if _removed_labels:
        _forget_skipped_warnings(video_uuid, labels=_removed_labels,
                                 frame_number=frame_number)
    return _result


class _AtomicBatchAbort(Exception):
    def __init__(self, payload: dict):
        self.payload = payload


@db_retry()
def apply_atomic_frame_updates(updates, user='system', auto_register_classes=False, skip_existing_unregistered_in_video=False, always_report_skipped=False):
    """
    Atomically read-modify-write multiple frames in a single DB transaction with
    optimistic concurrency control (expected_version).
    updates: iterable of (video_uuid, frame_number, expected_version, mutator_fn)
    mutator_fn(ann_data) -> AnnotationData (or None to skip update without bumping).
    If any frame is missing, has a version conflict, or fails validation, the
    entire transaction is rolled back.
    """
    import json as _json
    from annotation_model import AnnotationData, assert_finite_numbers

    now_ms = int(time.time() * 1000)
    updated_count = 0
    versions = {}
    affected_videos = set()
    newly_registered_all = set()
    skipped_unregistered_all = set()
    _warn_pending = []  # (video_uuid, frame_number, label) marked on success
    _removed_by_frame = []
    _ann_type_cache = {}
    # skip_existing scan is per-video, not per-frame: cache the label
    # set so a batch touching N frames does not full-scan the video
    # N times.
    _other_labels_cache = {}

    # Group mutators by (video_uuid, frame_number) so multi-object/multi-track edits on
    # the same frame inside one batch never self-conflict with their own CAS bump.
    grouped = {}
    order = []
    for vu, fn, exp_ver, mutator_fn in updates:
        key = (vu, int(fn))
        if key not in grouped:
            grouped[key] = {"exp_ver": exp_ver, "mutators": [mutator_fn]}
            order.append(key)
        else:
            prev_exp = grouped[key]["exp_ver"]
            if exp_ver is not None:
                if prev_exp is None:
                    grouped[key]["exp_ver"] = exp_ver
                elif int(prev_exp) != int(exp_ver):
                    return {
                        "success": False,
                        "conflict": True,
                        "video_uuid": vu,
                        "frame_number": int(fn),
                        "message": f"Conflicting expected_version values ({prev_exp} vs {exp_ver}) for frame #{fn}."
                    }
            grouped[key]["mutators"].append(mutator_fn)

    try:
        with engine.begin() as conn:
            for vu, fn in order:
                exp_ver = grouped[(vu, fn)]["exp_ver"]
                mutators = grouped[(vu, fn)]["mutators"]
                row = conn.execute(
                    text('SELECT frame_id, annotations_json, bboxes_text, tags, version, last_modified_by '
                         'FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
                    {"u": vu, "fn": fn}
                ).fetchone()
                if not row:
                    raise _AtomicBatchAbort({
                        "success": False,
                        "not_found": True,
                        "video_uuid": vu,
                        "frame_number": fn,
                        "message": f"Frame {fn} of video {vu} not found."
                    })
                m = row._mapping
                fid = m['frame_id']
                curr_ver = m.get('version')
                if curr_ver is None:
                    curr_ver = 1
                curr_user = m.get('last_modified_by') or 'unknown'

                if exp_ver is not None and int(exp_ver) != int(curr_ver):
                    raise _AtomicBatchAbort({
                        "success": False,
                        "conflict": True,
                        "video_uuid": vu,
                        "frame_number": fn,
                        "current_version": int(curr_ver),
                        "last_modified_by": curr_user,
                        "message": (
                            f"Conflict detected: Frame #{fn} was modified by {curr_user} "
                            f"(version {curr_ver}). Your version {exp_ver} is outdated."
                        )
                    })

                raw_aj = (m.get('annotations_json') or '').strip()
                if raw_aj:
                    try:
                        ann_data = _parse_annotations_strict(raw_aj)
                    except CorruptAnnotationsError as exc:
                        # Never let a mutator overwrite a corrupt payload
                        # it could not read: abort the whole batch.
                        raise _AtomicBatchAbort({
                            "success": False,
                            "corrupt": True,
                            "video_uuid": vu,
                            "frame_number": fn,
                            "message": f"Frame #{fn} has corrupt annotations_json and was not modified: {exc}",
                        })
                else:
                    # Legacy pure-text frame: materialize bboxes_text/tags
                    # (with the video's annotation_type, so polygon/OBB
                    # suffixes keep their shape) so the mutator (and
                    # the projection write) cannot silently wipe boxes
                    # that only exist as text.
                    if vu not in _ann_type_cache:
                        _at = conn.execute(
                            text('SELECT annotation_type FROM videos '
                                 'WHERE video_uuid = :u'),
                            {"u": vu}).fetchone()
                        _ann_type_cache[vu] = _at[0] if _at else None
                    ann_data = _materialize_text_frame(
                        m.get('bboxes_text'), m.get('tags'),
                        _ann_type_cache[vu])

                pre_labels = _norm_label_set(ann_data.get_unique_labels())
                if raw_aj:
                    pre_labels.update(_norm_label_set(
                        _labels_from_annotations_raw(raw_aj)))
                if m.get('bboxes_text') and str(m['bboxes_text']).strip():
                    pre_labels.update(_norm_label_set(
                        extract_labels(str(m['bboxes_text']))))
                _raw_tags = (m.get('tags') or '').strip()
                if _raw_tags and _raw_tags != '[]':
                    try:
                        _tl = _json.loads(_raw_tags)
                        if isinstance(_tl, list):
                            pre_labels.update(_norm_label_set(
                                str(x) for x in _tl if isinstance(x, str)))
                        else:
                            pre_labels.update(_norm_label_set(
                                _labels_from_corrupt_annotations(_raw_tags)))
                    except Exception:
                        pre_labels.update(_norm_label_set(
                            _labels_from_corrupt_annotations(_raw_tags)))
                pre_counts = _label_counts(ann_data)
                new_ann = ann_data
                any_changed = False
                for mutator_fn in mutators:
                    res_ann = mutator_fn(new_ann)
                    if res_ann is not None:
                        new_ann = res_ann
                        any_changed = True
                if not any_changed:
                    versions[(vu, fn)] = int(curr_ver)
                    # No-op (e.g. batchTag on an already-tagged frame) must
                    # still report unregistered labels already on the frame.
                    if pre_labels:
                        _reg_rows = conn.execute(
                            text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                            {"vu": vu}).fetchall()
                        _reg_set = _norm_label_set(r[0] for r in _reg_rows)
                        # batchTag (always_report_skipped) reports the
                        # ghost for every role, even if this user was
                        # already warned when the ghost was introduced.
                        _skipped = _skipped_to_warn(
                            user or 'system', vu, fn,
                            [lbl for lbl in pre_labels if lbl not in _reg_set],
                            always=always_report_skipped)
                        skipped_unregistered_all.update(_skipped)
                        _warn_pending.extend((vu, fn, lbl) for lbl in _skipped)
                    continue

                val_errors = new_ann.validate()
                if val_errors:
                    raise _AtomicBatchAbort({
                        "success": False,
                        "message": f"Invalid annotation object(s): {val_errors[0]}",
                        "errors": val_errors
                    })
                assert_finite_numbers(new_ann.to_dict())
                aj_str = _json.dumps(new_ann.to_dict(), ensure_ascii=False, allow_nan=False)
                synced_tags = _project_tags(new_ann)
                synced_bt = _project_bboxes_text(new_ann)

                if exp_ver is not None:
                    res = conn.execute(
                        text("""
                            UPDATE video_frames
                            SET annotations_json = :aj,
                                bboxes_text = :bt,
                                tags = :tg,
                                version = COALESCE(version, 1) + 1,
                                updated_at_ms = :t,
                                last_modified_by = :u
                            WHERE frame_id = :fid
                              AND (version = :exp OR (version IS NULL AND :exp = 1))
                        """),
                        {
                            "aj": aj_str, "bt": synced_bt, "tg": synced_tags,
                            "t": now_ms, "u": user or 'system',
                            "fid": fid, "exp": int(exp_ver)
                        }
                    )
                    if res.rowcount == 0:
                        raise _AtomicBatchAbort({
                            "success": False,
                            "conflict": True,
                            "video_uuid": vu,
                            "frame_number": int(fn),
                            "message": f"Conflict detected while updating frame #{fn}."
                        })
                    new_ver = int(exp_ver) + 1
                else:
                    new_ver = int(curr_ver) + 1
                    conn.execute(
                        text("""
                            UPDATE video_frames
                            SET annotations_json = :aj,
                                bboxes_text = :bt,
                                tags = :tg,
                                version = :v,
                                updated_at_ms = :t,
                                last_modified_by = :u
                            WHERE frame_id = :fid
                        """),
                        {
                            "aj": aj_str, "bt": synced_bt, "tg": synced_tags,
                            "v": new_ver, "t": now_ms, "u": user or 'system', "fid": fid
                        }
                    )

                conn.execute(text('DELETE FROM frame_labels WHERE frame_id = :fid'), {"fid": fid})
                unique_labels = _norm_label_set(new_ann.get_unique_labels())
                if unique_labels:
                    reg_rows = conn.execute(
                        text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                        {"vu": vu}
                    ).fetchall()
                    reg_set = _norm_label_set(r[0] for r in reg_rows)
                    if auto_register_classes:
                        newly_introduced = [lbl for lbl in unique_labels if lbl not in pre_labels]
                        if skip_existing_unregistered_in_video and newly_introduced:
                            if vu in _other_labels_cache:
                                other_labels = _other_labels_cache[vu]
                                kept = [lbl for lbl in newly_introduced if lbl in reg_set or lbl not in other_labels]
                                newly_introduced = kept
                            else:
                              other_rows = conn.execute(
                                text(
                                    "SELECT annotations_json, bboxes_text, tags FROM video_frames "
                                    "WHERE video_uuid = :vu AND frame_id != :fid"
                                ),
                                {"vu": vu, "fid": fid}
                              ).fetchall()
                              other_labels = set()
                              for o_aj, o_bt, o_tg in other_rows:
                                if o_aj and str(o_aj).strip():
                                    # Corrupt planted payload: its labels
                                    # still count as existing-unregistered.
                                    other_labels.update(_labels_from_annotations_raw(str(o_aj)))
                                if o_bt and str(o_bt).strip():
                                    other_labels.update(extract_labels(str(o_bt)))
                                if o_tg and str(o_tg).strip() and str(o_tg).strip() != '[]':
                                    try:
                                        tl = _json.loads(str(o_tg))
                                        if isinstance(tl, list):
                                            other_labels.update(str(x) for x in tl if isinstance(x, str) and x.strip())
                                    except Exception:
                                        other_labels.update(_labels_from_corrupt_annotations(str(o_tg)))
                            other_labels = _norm_label_set(other_labels)
                            _other_labels_cache.setdefault(vu, other_labels)
                            kept = [lbl for lbl in newly_introduced if lbl in reg_set or lbl not in other_labels]
                            newly_introduced = kept
                        newly_registered_all.update(
                            lbl for lbl in newly_introduced if lbl not in reg_set
                        )
                        for label in newly_introduced:
                            conn.execute(
                                text(
                                    'INSERT INTO class_labels (video_uuid, label_name, create_time_ms) '
                                    'VALUES (:vu, :ln, :c) ON CONFLICT(video_uuid, label_name) DO NOTHING'
                                ),
                                {"vu": vu, "ln": label, "c": now_ms}
                            )
                            reg_set.add(label)
                    allowed_labels = [lbl for lbl in unique_labels if lbl in reg_set]
                    # Warn for every role (see save_frame_annotations),
                    # deduped per user/frame/label.
                    _skipped = _skipped_to_warn(
                        user or 'system', vu, fn,
                        [lbl for lbl in unique_labels if lbl not in reg_set],
                        pre_counts, _label_counts(new_ann),
                        always=always_report_skipped)
                    skipped_unregistered_all.update(_skipped)
                    _warn_pending.extend((vu, fn, lbl) for lbl in _skipped)
                    _removed = pre_labels - unique_labels
                    if _removed:
                        _removed_by_frame.append((vu, fn, _removed))
                    if allowed_labels:
                        conn.execute(
                            text('INSERT INTO frame_labels (frame_id, label_name) VALUES (:fid, :ln)'),
                            [{"fid": fid, "ln": label} for label in allowed_labels]
                        )

                versions[(vu, int(fn))] = new_ver
                updated_count += 1
                affected_videos.add(vu)

            for vu in affected_videos:
                new_labeled_count = _recompute_labeled_count(conn, vu)
                conn.execute(
                    text('UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u'),
                    {"c": new_labeled_count, "u": vu}
                )
    except _AtomicBatchAbort as abort_exc:
        return abort_exc.payload

    for _vu, _fn, _lbl in _warn_pending:
        _mark_skipped_warned(user or 'system', _vu, _fn, [_lbl])
    if newly_registered_all:
        for _vu in affected_videos:
            _forget_skipped_warnings(_vu, labels=set(newly_registered_all))
    for _vu, _fn, _removed in _removed_by_frame:
        _forget_skipped_warnings(_vu, labels=_removed, frame_number=_fn)
    return {
        "success": True,
        "updated_count": updated_count,
        "versions": versions,
        "last_modified_by": user or 'system',
        **_class_registration_warning_fields(newly_registered_all, skipped_unregistered_all),
    }


def get_frame_annotations(video_uuid, frame_number):
    with engine.connect() as conn:
        result = conn.execute(
            text('SELECT annotations_json, version, last_modified_by, updated_at_ms FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": frame_number}
        ).fetchone()
        if result and result._mapping['annotations_json']:
            import json
            try:
                data = json.loads(result._mapping['annotations_json'])
                if isinstance(data, dict):
                    data['_version'] = result._mapping.get('version') or 1
                    data['_last_modified_by'] = result._mapping.get('last_modified_by')
                    data['_updated_at_ms'] = result._mapping.get('updated_at_ms') or 0
                return data
            except:
                pass
        return None


def get_frame_annotations_meta(video_uuid, frame_number):
    with engine.connect() as conn:
        result = conn.execute(
            text('SELECT version, last_modified_by, updated_at_ms FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": frame_number}
        ).fetchone()
        if result:
            return {
                "version": result._mapping.get('version') or 1,
                "last_modified_by": result._mapping.get('last_modified_by'),
                "updated_at_ms": result._mapping.get('updated_at_ms') or 0
            }
        return {"version": 1, "last_modified_by": None, "updated_at_ms": 0}

def set_video_annotation_type(video_uuid, annotation_type):
    with engine.begin() as conn:
        conn.execute(text('UPDATE videos SET annotation_type = :t WHERE video_uuid = :u'),
                     {"t": annotation_type, "u": video_uuid})

def get_video_annotation_type(video_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT annotation_type FROM videos WHERE video_uuid = :u'),
                              {"u": video_uuid}).fetchone()
        return result._mapping['annotation_type'] if result else 'detection'

def set_video_keypoint_schema(video_uuid, schema_json):
    with engine.begin() as conn:
        conn.execute(text('UPDATE videos SET keypoint_schema = :s WHERE video_uuid = :u'),
                     {"s": schema_json, "u": video_uuid})

def get_video_keypoint_schema(video_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT keypoint_schema FROM videos WHERE video_uuid = :u'),
                              {"u": video_uuid}).fetchone()
        return result._mapping['keypoint_schema'] if result else None


@db_retry()
def save_frame_bboxes(video_uuid, frame_number, bboxes_text, expected_version=None, user=None, auto_register_classes=False):
    """Apply a bboxes_text command to a frame.

    The text is a command, not a column value: lines are parsed, applied
    to annotations_json (the source of truth), and bboxes_text/tags are
    stored as canonical projections of the result. The response carries
    the canonical bboxes_text so client caches never keep the raw input
    (AABB seed rows of retained objects, duplicate rows, id-less rows).

    Command semantics per line ``x1,y1,x2,y2,label[,id[,extra]]``:
    - id matches a bbox object      -> update its rect/label in place
    - id matches a non-bbox object  -> retained: translate/replace its
                                       geometry to the tracked AABB
    - id is new                     -> create (obb/polygon from a geometry
                                       suffix on obb/segmentation/mixed
                                       videos, bbox otherwise)
    - no id                         -> reuse an unmatched bbox object with
                                       identical label+rect (identity does
                                       not churn on re-save), else create
                                       with a fresh id
    Bbox objects absent from the command are deleted; non-bbox objects
    absent from the command are kept untouched. Exact duplicate lines
    are deduplicated; the same id with different geometry/label, a
    malformed line, or a corrupt stored annotations_json rejects the
    save without writing anything.
    """
    from annotation_model import AnnotationData, AnnotationObject, is_valid_class_label
    from bbox_writer import parse_bbox_line

    if bboxes_text is not None and not isinstance(bboxes_text, str):
        return {"success": False, "message": "Invalid bboxes_text: must be a string."}
    commands = []
    seen_signatures = {}
    seen_idless = set()
    skipped_degenerate = 0
    for raw_line in str(bboxes_text or '').split('\n'):
        if not raw_line.strip():
            continue
        parsed = parse_bbox_line(raw_line)
        if parsed is None:
            return {"success": False,
                    "message": f"Invalid bbox line {raw_line.strip()!r}: expected x1,y1,x2,y2,label[,id[,extra]]."}
        x1, y1, x2, y2 = parsed['rect']
        rect = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        if rect[2] - rect[0] < 1 or rect[3] - rect[1] < 1:
            # Degenerate tracking rows are dropped and counted, not
            # allowed to fail (or silently shrink) the whole frame.
            skipped_degenerate += 1
            continue
        label = parsed['label']
        if not is_valid_class_label(label):
            return {"success": False,
                    "message": f"Invalid class label {label!r}: non-finite numeric labels are not allowed."}
        oid = parsed['object_id']
        if oid:
            signature = (tuple(rect), label, parsed['extra'])
            if oid in seen_signatures:
                if seen_signatures[oid] != signature:
                    return {"success": False,
                            "message": f"Duplicate object id '{oid}' with different geometry or label."}
                continue  # exact duplicate line: deduplicate
            seen_signatures[oid] = signature
        else:
            signature = (tuple(rect), label, parsed['extra'])
            if signature in seen_idless:
                continue  # id-less exact duplicate line
            seen_idless.add(signature)
        commands.append({'rect': rect, 'label': label, 'id': oid, 'extra': parsed['extra']})

    _warn_pending = []
    _newly_registered_done = []
    _removed_labels = set()
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        frame = conn.execute(
            text('SELECT frame_id, annotations_json, bboxes_text, tags, version, last_modified_by FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": frame_number}
        ).fetchone()
        if not frame:
            logging.error(f"Failed to find frame_id for video {video_uuid}, frame {frame_number}.")
            return {"success": False, "not_found": True, "message": "Frame not found."}

        curr_ver = frame._mapping.get('version') or 1
        curr_user = frame._mapping.get('last_modified_by') or 'unknown'
        if expected_version is not None and int(expected_version) != int(curr_ver):
            return {
                "success": False,
                "conflict": True,
                "current_version": int(curr_ver),
                "last_modified_by": curr_user,
                "message": f"Version conflict: expected v{expected_version}, current is v{curr_ver} (modified by {curr_user}).",
            }

        frame_id = frame._mapping['frame_id']
        if not commands and skipped_degenerate:
            # Every row was degenerate: leave existing annotations
            # untouched instead of applying an empty command (which
            # would delete bbox objects).
            return {"success": True, "version": int(curr_ver),
                    "skipped_degenerate": skipped_degenerate,
                    "warnings": [f"{skipped_degenerate} degenerate bbox "
                                 "row(s) were dropped; frame unchanged."],
                    "bboxes_text": frame._mapping.get('bboxes_text') or '',
                    "tags": frame._mapping.get('tags') or ''}
        aj = frame._mapping.get('annotations_json')
        if aj and str(aj).strip():
            try:
                ann_data = _parse_annotations_strict(aj)
            except CorruptAnnotationsError as exc:
                return {"success": False, "corrupt": True,
                        "message": f"Frame #{frame_number} has corrupt annotations_json and was not modified: {exc}"}
        else:
            # Legacy frame: classifications may live only in tags; keep
            # them (bboxes are replaced by the command below).
            ann_data = _materialize_text_frame(None, frame._mapping.get('tags'))

        pre_labels = _norm_label_set(ann_data.get_unique_labels())
        pre_counts = _label_counts(ann_data)
        prev_bt = (frame._mapping.get('bboxes_text') or '').strip()
        if prev_bt:
            pre_labels.update(extract_labels(prev_bt))

        existing_by_id = {}
        for obj in ann_data.objects:
            oid = str(getattr(obj, 'id', '') or '').strip()
            if oid and oid not in existing_by_id:
                existing_by_id[oid] = obj
        # Unmatched bbox objects available for id-less identity reuse.
        reusable = [o for o in ann_data.objects if getattr(o, 'type', None) == 'bbox']
        annotation_type = None
        original_objects = list(ann_data.objects)
        created_objects = []
        claimed = set()

        for cmd in commands:
            rect, label, oid, extra = cmd['rect'], cmd['label'], cmd['id'], cmd['extra']
            target = existing_by_id.get(oid) if oid else None
            if target is not None and id(target) in claimed:
                return {"success": False,
                        "message": f"Duplicate object id '{oid}'."}
            if target is not None and getattr(target, 'type', None) != 'bbox':
                _apply_retained_command(target, rect, label, extra)
                claimed.add(id(target))
                continue
            if target is None and not oid:
                # Tolerance match (<= 0.5px per coordinate, the
                # projection rounding bound) choosing the nearest
                # candidate, so identity/metadata do not churn when
                # a sub-pixel box round-trips through integer text.
                best = None
                best_err = None
                for candidate in reusable:
                    if id(candidate) in claimed:
                        continue
                    cand_bbox = getattr(candidate, 'bbox', None) or []
                    if str(getattr(candidate, 'label', '') or '').strip() != label \
                            or len(cand_bbox) != 4:
                        continue
                    try:
                        errs = [abs(float(cand_bbox[i]) - float(rect[i]))
                                for i in range(4)]
                    except (TypeError, ValueError):
                        continue
                    if max(errs) <= 0.5 and (best_err is None
                                             or sum(errs) < best_err):
                        best, best_err = candidate, sum(errs)
                target = best
            if target is not None:
                # In-place update: metadata bboxes_text cannot express
                # (attributes, occluded, z_order, track identity) is
                # preserved, so a geometry save never wipes
                # attribute-panel edits. Frame attributes likewise
                # survive via _canonical_annotations_json below.
                target.bbox = [float(v) for v in rect]
                target.label = label
                claimed.add(id(target))
                continue
            if annotation_type is None:
                _at_row = conn.execute(
                    text('SELECT annotation_type FROM videos WHERE video_uuid = :u'),
                    {"u": video_uuid}).fetchone()
                annotation_type = (_at_row[0] if _at_row and _at_row[0] else 'detection')
            kind, points, angle, holes = _parse_extra_geometry(extra)
            new_id = oid or str(uuid.uuid4())
            if kind == 'obb' and annotation_type in ('obb', 'mixed'):
                created_objects.append(_make_obb_object(new_id, label, points, angle))
            elif kind in ('obb', 'polygon') and annotation_type in ('segmentation', 'mixed'):
                created_objects.append(AnnotationObject(
                    id=new_id, type='polygon', label=label, points=points,
                    holes=holes, bbox=[float(v) for v in rect]))
            else:
                created_objects.append(AnnotationObject(
                    id=new_id, type='bbox', label=label,
                    bbox=[float(v) for v in rect]))

        # Original order for survivors (unclaimed non-bbox objects are
        # kept; unclaimed bbox objects are deleted by the command),
        # then newly created objects in command order.
        ann_data.objects = [
            o for o in original_objects
            if id(o) in claimed or getattr(o, 'type', None) != 'bbox'
        ] + created_objects
        val_errors = ann_data.validate()
        if val_errors:
            return {"success": False,
                    "message": f"Invalid annotation object(s): {val_errors[0]}",
                    "errors": val_errors}

        synced_aj = _canonical_annotations_json(ann_data)
        synced_bt = _project_bboxes_text(ann_data)
        synced_tags = _project_tags(ann_data)
        if expected_version is not None:
            upd_res = conn.execute(
                text(
                    'UPDATE video_frames SET bboxes_text = :bt, annotations_json = :aj, tags = :tg, suggested_bboxes_text = :sb, '
                    'version = COALESCE(version, 1) + 1, updated_at_ms = :t, last_modified_by = :u '
                    'WHERE frame_id = :fid AND (version = :exp OR (version IS NULL AND :exp = 1))'
                ),
                {"bt": synced_bt, "aj": synced_aj, "tg": synced_tags, "sb": '', "t": now_ms, "u": user or 'system', "fid": frame_id, "exp": int(expected_version)}
            )
            if upd_res.rowcount == 0:
                latest = conn.execute(
                    text("SELECT version, last_modified_by FROM video_frames WHERE frame_id = :fid"),
                    {"fid": frame_id}
                ).fetchone()
                l_ver = (latest._mapping.get('version') or 1) if latest else curr_ver
                l_user = (latest._mapping.get('last_modified_by') or 'unknown') if latest else curr_user
                return {
                    "success": False,
                    "conflict": True,
                    "current_version": int(l_ver),
                    "last_modified_by": l_user,
                    "message": f"Version conflict: expected v{expected_version}, current is v{l_ver} (modified by {l_user}).",
                }
        else:
            conn.execute(
                text('UPDATE video_frames SET bboxes_text = :bt, annotations_json = :aj, tags = :tg, suggested_bboxes_text = :sb, version = COALESCE(version, 1) + 1, updated_at_ms = :t, last_modified_by = :u WHERE frame_id = :fid'),
                {"bt": synced_bt, "aj": synced_aj, "tg": synced_tags, "sb": '', "t": now_ms, "u": user or 'system', "fid": frame_id}
            )

        # frame_labels only from ann_data: a retained object's label was
        # synced above, so no ghost label from the raw command text.
        unique_labels = _norm_label_set(ann_data.get_unique_labels())
        pre_labels = _norm_label_set(pre_labels)
        newly_registered = []
        skipped_unregistered = []
        conn.execute(text('DELETE FROM frame_labels WHERE frame_id = :fid'), {"fid": frame_id})
        if unique_labels:
            reg_rows = conn.execute(
                text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                {"vu": video_uuid}
            ).fetchall()
            reg_set = _norm_label_set(r[0] for r in reg_rows)
            if auto_register_classes:
                newly_introduced = [lbl for lbl in unique_labels if lbl not in pre_labels]
                newly_registered = [lbl for lbl in newly_introduced if lbl not in reg_set]
                for label in newly_introduced:
                    conn.execute(
                        text(
                            'INSERT INTO class_labels (video_uuid, label_name, create_time_ms) VALUES (:vu, :ln, :c) ON CONFLICT(video_uuid, label_name) DO NOTHING'),
                        {"vu": video_uuid, "ln": label, "c": now_ms}
                    )
                    reg_set.add(label)
            allowed_labels = [lbl for lbl in unique_labels if lbl in reg_set]
            _skipped_all = [lbl for lbl in unique_labels if lbl not in reg_set]
            skipped_unregistered = _skipped_to_warn(
                user or 'system', video_uuid, frame_number, _skipped_all,
                pre_counts, _label_counts(ann_data))
            _warn_pending = list(skipped_unregistered)
            _newly_registered_done = list(newly_registered)
            _removed_labels = pre_labels - unique_labels
            if allowed_labels:
                labels_to_insert = [{"fid": frame_id, "ln": label} for label in allowed_labels]
                conn.execute(text('INSERT INTO frame_labels (frame_id, label_name) VALUES (:fid, :ln)'), labels_to_insert)

        new_labeled_count = _recompute_labeled_count(conn, video_uuid)
        conn.execute(text('UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u'),
                     {"c": new_labeled_count, "u": video_uuid})

        _result = {"success": True, "version": int(curr_ver) + 1,
                   "labeled_count": new_labeled_count,
                   "bboxes_text": synced_bt, "tags": synced_tags,
                   **_class_registration_warning_fields(newly_registered, skipped_unregistered)}
        if skipped_degenerate:
            _result["skipped_degenerate"] = skipped_degenerate
            _result.setdefault("warnings", []).append(
                f"{skipped_degenerate} degenerate bbox row(s) were dropped.")
    _mark_skipped_warned(user or 'system', video_uuid, frame_number, _warn_pending)
    if _newly_registered_done:
        _forget_skipped_warnings(video_uuid, labels=set(_newly_registered_done))
    if _removed_labels:
        _forget_skipped_warnings(video_uuid, labels=_removed_labels,
                                 frame_number=frame_number)
    return _result

def convert_suggestions_to_formal_annotations(video_uuid, frame_number, suggested_bboxes_text):
    """Convert suggestion text to formal annotations without inventing geometry.

    Degenerate suggestions (non-finite coords, box w/h < 1 after
    rounding, collinear polygon, degenerate OBB) are skipped and
    counted, never materialized as a rectangle fallback.  Existing
    annotations are loaded strict/materialized first, so a corrupt
    frame, a pure bboxes_text frame, or a tags-only frame is never
    cleared by appending suggestions; on a corrupt frame the
    conversion fails and the suggestions are kept.

    Segmentation requires a real polygon payload, OBB requires real corners,
    points becomes a centre point object, detection/mixed become bbox objects.
    Polyline/ellipse/cuboid/pose/classification suggestions are skipped and
    counted (never downgraded to bbox text).  Existing objects and legacy
    bboxes_text-only boxes are preserved.  Returns a stats dict.
    """
    stats = {"success": True, "converted": 0, "added": 0,
             "skipped_unsupported": 0, "skipped_degenerate": 0,
             "skipped_duplicate": 0, "save_failed": False}
    if not suggested_bboxes_text or not suggested_bboxes_text.strip():
        return stats
    annotation_type = get_video_annotation_type(video_uuid)
    lines = [line.strip() for line in suggested_bboxes_text.strip().split('\n') if line.strip()]
    if not lines:
        return stats

    from prediction_validation import (
        finite_number, is_valid_obb, is_valid_polygon, rounded_box,
        valid_holes,
    )
    from annotation_model import AnnotationObject
    import uuid as _uuid

    def _parse_ring(text_value):
        pts = []
        for chunk in str(text_value or '').split('|'):
            if ';' not in chunk:
                continue
            a, b = chunk.split(';', 1)
            x, y = finite_number(a), finite_number(b)
            if x is None or y is None:
                return []
            pts.append([x, y])
        return pts

    ann_data, load_error = load_frame_ann_data(
        video_uuid, frame_number, annotation_type)
    if load_error:
        logging.warning(
            f"convert_suggestions {video_uuid}/{frame_number}: "
            f"{load_error} Suggestions kept.")
        stats.update({"success": False, "converted": 0,
                      "message": load_error})
        return stats

    def _is_dup(candidate):
        for o in ann_data.objects:
            if o.type != candidate.type or o.label != candidate.label:
                continue
            if candidate.type == 'points':
                op = (o.points or [[None, None]])[0]
                cp = (candidate.points or [[None, None]])[0]
                if (None not in op and None not in cp
                        and abs(op[0] - cp[0]) <= 4
                        and abs(op[1] - cp[1]) <= 4):
                    return True
                continue
            ob, cb = o.get_bbox(), candidate.get_bbox()
            if ob and cb and len(ob) == 4 and len(cb) == 4:
                ix = max(0.0, min(ob[2], cb[2]) - max(ob[0], cb[0]))
                iy = max(0.0, min(ob[3], cb[3]) - max(ob[1], cb[1]))
                inter = ix * iy
                union = ((ob[2] - ob[0]) * (ob[3] - ob[1])
                         + (cb[2] - cb[0]) * (cb[3] - cb[1]) - inter)
                if union > 0 and inter / union >= 0.9:
                    return True
        return False

    for idx, line in enumerate(lines):
        parts = line.split(',')
        if len(parts) < 5:
            stats["skipped_degenerate"] += 1
            continue
        label = parts[4].strip()
        if not label:
            stats["skipped_degenerate"] += 1
            continue
        box = rounded_box(parts[:4])
        payload = parts[6] if len(parts) >= 7 else ""
        stamp = int(time.time() * 1000)
        suffix = _uuid.uuid4().hex[:6]
        obj = None
        if annotation_type == 'segmentation':
            poly_pts = _parse_ring(payload) if payload else []
            if not is_valid_polygon(poly_pts):
                # No real polygon payload: never present the suggestion
                # box as a segmentation rectangle.
                stats["skipped_degenerate"] += 1
                continue
            holes_pts = []
            if len(parts) >= 8 and parts[7]:
                holes_pts = valid_holes(
                    [_parse_ring(h) for h in parts[7].split('#')])
            obj = AnnotationObject(
                id=f"poly_{stamp}_{idx}_{suffix}", type='polygon',
                label=label, points=poly_pts, holes=holes_pts)
        elif annotation_type == 'obb':
            corners = _parse_ring(payload) if payload else []
            angle_deg = 0.0
            if payload:
                tokens = payload.split('|')
                if tokens and ';' not in tokens[-1]:
                    parsed_angle = finite_number(tokens[-1])
                    if parsed_angle is not None:
                        angle_deg = parsed_angle
            corners = corners[:4]
            if not is_valid_obb(corners):
                # No real corners: never invent an axis-aligned OBB.
                stats["skipped_degenerate"] += 1
                continue
            import math as _math
            obb_info = {
                'corners': corners,
                'cx': round(sum(pt[0] for pt in corners) / len(corners), 2),
                'cy': round(sum(pt[1] for pt in corners) / len(corners), 2),
                'w': round(_math.hypot(corners[1][0] - corners[0][0],
                                       corners[1][1] - corners[0][1]), 2),
                'h': round(_math.hypot(corners[2][0] - corners[1][0],
                                       corners[2][1] - corners[1][1]), 2),
                'angle_deg': angle_deg,
            }
            obj = AnnotationObject(
                id=f"obb_{stamp}_{idx}_{suffix}", type='obb',
                label=label, points=corners, angle_deg=angle_deg,
                obb=obb_info)
        elif annotation_type == 'points':
            if box is None:
                stats["skipped_degenerate"] += 1
                continue
            obj = AnnotationObject(
                id=f"points_{stamp}_{idx}_{suffix}", type='points',
                label=label,
                points=[[(box[0] + box[2]) / 2.0,
                         (box[1] + box[3]) / 2.0]])
        elif annotation_type in ('detection', 'mixed'):
            if box is None:
                stats["skipped_degenerate"] += 1
                continue
            obj = AnnotationObject(
                id=f"bbox_{stamp}_{idx}_{suffix}", type='bbox',
                label=label, bbox=[float(v) for v in box])
        else:
            stats["skipped_unsupported"] += 1
            continue
        if _is_dup(obj):
            stats["skipped_duplicate"] += 1
            continue
        ann_data.objects.append(obj)
        stats["added"] += 1

    if stats["added"]:
        # Save only when something converted: with nothing added the
        # stored frame (legacy text / tags / existing objects) is left
        # exactly as it was instead of being rewritten.
        result = save_frame_annotations(
            video_uuid, frame_number, ann_data.to_json()) or {}
        if isinstance(result, dict) and result.get('success') is False:
            logging.warning(
                f"convert_suggestions {video_uuid}/{frame_number}: formal "
                f"save failed ({result.get('message')}); suggestions kept.")
            stats.update({"success": False, "converted": 0,
                          "save_failed": True,
                          "message": result.get('message', 'Save failed.')})
            return stats
    skipped_total = (stats["skipped_degenerate"]
                     + stats["skipped_unsupported"]
                     + stats["skipped_duplicate"])
    if skipped_total:
        logging.info(
            f"convert_suggestions {video_uuid}/{frame_number}: skipped "
            f"{skipped_total} suggestion(s), converted {stats['added']}.")
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE video_frames SET suggested_bboxes_text = '' WHERE video_uuid = :u AND frame_number = :fn"),
            {"u": video_uuid, "fn": frame_number}
        )
    stats["converted"] = stats["added"]
    return stats

def save_frame_suggestions(video_uuid, frame_number, suggested_bboxes_text):
    return convert_suggestions_to_formal_annotations(video_uuid, frame_number, suggested_bboxes_text)


def save_frame_tags(video_uuid, frame_number, tags_json_string):
    """Set classifications; tags/bboxes_text stay projections of ann_data."""
    import json as _json
    from annotation_model import is_valid_class_label
    tags_list = []
    if tags_json_string and str(tags_json_string).strip():
        try:
            parsed_tags = _json.loads(tags_json_string) if isinstance(tags_json_string, str) else tags_json_string
            if isinstance(parsed_tags, list):
                tags_list = [str(t).strip() for t in parsed_tags if str(t).strip()]
            else:
                return {"success": False, "message": "Invalid tags: expected a JSON array."}
        except (TypeError, ValueError) as exc:
            return {"success": False, "message": f"Invalid tags JSON: {exc}"}
    for tag in tags_list:
        if not is_valid_class_label(tag):
            return {"success": False, "message": f"Invalid class label {tag!r}: non-finite numeric labels are not allowed."}

    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        frame = conn.execute(
            text('SELECT frame_id, annotations_json, bboxes_text, version FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": frame_number}
        ).fetchone()
        if not frame:
            return {"success": False, "not_found": True, "message": "Frame not found."}
        frame_id = frame._mapping['frame_id']
        aj = frame._mapping.get('annotations_json')
        if aj and str(aj).strip():
            try:
                ann_data = _parse_annotations_strict(aj)
            except CorruptAnnotationsError as exc:
                return {"success": False, "corrupt": True,
                        "message": f"Frame #{frame_number} has corrupt annotations_json and was not modified: {exc}"}
        else:
            # Pure-text frame: materialize boxes (keeping polygon/OBB
            # shape from the suffix) so the projection write below
            # cannot wipe them.
            _at_row = conn.execute(
                text('SELECT annotation_type FROM videos WHERE video_uuid = :u'),
                {"u": video_uuid}).fetchone()
            ann_data = _materialize_text_frame(
                frame._mapping.get('bboxes_text'), None,
                _at_row[0] if _at_row else None)
        ann_data.classifications = tags_list
        ann_data.sanitize_classifications()
        val_errors = ann_data.validate()
        if val_errors:
            return {"success": False,
                    "message": f"Invalid annotation object(s): {val_errors[0]}",
                    "errors": val_errors}
        synced_aj = _canonical_annotations_json(ann_data)
        synced_bt = _project_bboxes_text(ann_data)
        synced_tags = _project_tags(ann_data)
        conn.execute(
            text('UPDATE video_frames SET tags = :t, bboxes_text = :bt, annotations_json = :aj, '
                 'version = COALESCE(version, 1) + 1, updated_at_ms = :um WHERE frame_id = :fid'),
            {"t": synced_tags, "bt": synced_bt, "aj": synced_aj, "um": now_ms, "fid": frame_id}
        )
        _rebuild_frame_labels_conn(conn, frame_id, video_uuid, ann_data)
        new_labeled_count = _recompute_labeled_count(conn, video_uuid)
        conn.execute(text('UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u'),
                     {"c": new_labeled_count, "u": video_uuid})
        return {"success": True, "labeled_count": new_labeled_count,
                "version": int(frame._mapping.get('version') or 1) + 1,
                "bboxes_text": synced_bt, "tags": synced_tags}

def get_next_safe_frame_number(video_uuid):
    with engine.connect() as conn:
        max_val = conn.execute(text('SELECT MAX(frame_number) FROM video_frames WHERE video_uuid = :u'),
                               {"u": video_uuid}).scalar()
        return (max_val + 1) if max_val is not None else 0


def add_frames_to_video(video_uuid, frames_data_list):
    if not frames_data_list: return 0

    with engine.begin() as conn:
        start_frame_number = conn.execute(text('SELECT MAX(frame_number) FROM video_frames WHERE video_uuid = :u'),
                                          {"u": video_uuid}).scalar()
        start_frame_number = (start_frame_number + 1) if start_frame_number is not None else 0

        db_rows_to_insert = []
        for i, image_bytes in enumerate(frames_data_list):
            new_frame_number = start_frame_number + i
            file_storage.save_frame_image(video_uuid, new_frame_number, image_bytes)
            db_rows_to_insert.append({"u": video_uuid, "fn": new_frame_number, "bt": "", "sb": "", "t": "", "aj": "", "inc": 1})

        if db_rows_to_insert:
            conn.execute(
                text(
                    'INSERT INTO video_frames (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags, annotations_json, include_frame_in_dataset) VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)'),
                db_rows_to_insert
            )

        final_count = conn.execute(text('SELECT COUNT(*) FROM video_frames WHERE video_uuid = :u'),
                                   {"u": video_uuid}).scalar()
        conn.execute(
            text(
                'UPDATE videos SET frame_count = :fc, extracted_frame_count = :fc, included_frame_count = :fc WHERE video_uuid = :u'),
            {"fc": final_count, "u": video_uuid}
        )
        return len(frames_data_list)


def add_frames_from_upload(video_uuid, frame_files):
    frames_data = [f.read() for f in frame_files]
    return add_frames_to_video(video_uuid, frames_data)


@db_retry()
def create_annotation_task(video_uuid, assigned_to, description, start_frame, end_frame, reviewer=None, priority='MEDIUM'):
    task_uuid = str(uuid.uuid4().hex)
    create_time_ms = int(time.time() * 1000)

    with engine.begin() as conn:
        existing_tasks = conn.execute(text('SELECT start_frame, end_frame FROM annotation_tasks WHERE video_uuid = :u'),
                                      {"u": video_uuid}).fetchall()
        for task in existing_tasks:
            if start_frame <= task._mapping['end_frame'] and end_frame >= task._mapping['start_frame']:
                raise ValueError(
                    f"Frame range overlaps with an existing task ({task._mapping['start_frame']}-{task._mapping['end_frame']}).")

        conn.execute(
            text(
                'INSERT INTO annotation_tasks (task_uuid, video_uuid, assigned_to, description, start_frame, end_frame, status, create_time_ms, reviewer, review_status, priority) VALUES (:tu, :u, :a, :d, :sf, :ef, :st, :c, :rev, :rst, :pri)'),
            {"tu": task_uuid, "u": video_uuid, "a": assigned_to, "d": description, "sf": start_frame, "ef": end_frame,
             "st": 'PENDING', "c": create_time_ms, "rev": reviewer, "rst": 'UNREVIEWED', "pri": priority or 'MEDIUM'}
        )
    return task_uuid


def get_tasks_for_video(video_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM annotation_tasks WHERE video_uuid = :u ORDER BY create_time_ms DESC'),
                              {"u": video_uuid})
        return _to_dict(result)


def get_task_entity(task_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM annotation_tasks WHERE task_uuid = :u'), {"u": task_uuid}).fetchone()
        return dict(result._mapping) if result else None


@db_retry()
def delete_task(task_uuid):
    with engine.begin() as conn:
        conn.execute(text('DELETE FROM annotation_tasks WHERE task_uuid = :u'), {"u": task_uuid})


VALID_TASK_STATUSES = {'PENDING', 'IN_PROGRESS', 'SUBMITTED', 'COMPLETED', 'REJECTED'}


@db_retry()
def update_task_status(task_uuid, status, operator_role=None):
    if status not in VALID_TASK_STATUSES:
        raise ValueError(f"Invalid task status: {status}")
    with engine.begin() as conn:
        task = conn.execute(
            text("SELECT task_uuid, status, review_status FROM annotation_tasks WHERE task_uuid = :u"),
            {"u": task_uuid}
        ).fetchone()
        if not task:
            raise ValueError("Task not found.")
        curr_review = (task._mapping.get('review_status') or '').upper()
        if curr_review == 'APPROVED' and operator_role != 'admin':
            raise PermissionError("Approved task status cannot be modified.")
        if status == 'COMPLETED' and operator_role is not None and operator_role not in ('admin', 'reviewer'):
            raise PermissionError("Annotators cannot mark tasks COMPLETED directly; submit for QA review instead.")
        conn.execute(text('UPDATE annotation_tasks SET status = :s WHERE task_uuid = :u'),
                     {"s": status, "u": task_uuid})


@db_retry()
def update_task_details(task_uuid, assigned_to=None, reviewer=None, priority=None, status=None, description=None):
    with engine.begin() as conn:
        updates = []
        params = {"tu": task_uuid}
        if assigned_to is not None:
            updates.append("assigned_to = :a")
            params["a"] = assigned_to
        if reviewer is not None:
            updates.append("reviewer = :rev")
            params["rev"] = reviewer
        if priority is not None:
            updates.append("priority = :pri")
            params["pri"] = priority
        if status is not None:
            updates.append("status = :st")
            params["st"] = status
        if description is not None:
            updates.append("description = :d")
            params["d"] = description
        if updates:
            conn.execute(text(f"UPDATE annotation_tasks SET {', '.join(updates)} WHERE task_uuid = :tu"), params)


@db_retry()
def submit_task_for_review(task_uuid, operator='annotator', notes=None):
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        task = conn.execute(
            text("SELECT task_uuid, video_uuid, status, review_status, assigned_to FROM annotation_tasks WHERE task_uuid = :tu"),
            {"tu": task_uuid}
        ).fetchone()
        if not task:
            raise ValueError("Task not found.")
        m = task._mapping
        curr_status = (m.get('status') or '').upper()
        curr_review = (m.get('review_status') or '').upper()
        assigned_to = (m.get('assigned_to') or '').strip()
        if curr_review == 'APPROVED' or curr_status == 'COMPLETED':
            raise ValueError("Approved/completed task cannot be re-submitted.")
        if curr_status == 'SUBMITTED' or curr_review == 'PENDING_REVIEW':
            raise ValueError("Task is already submitted for review.")
        if assigned_to and operator != assigned_to:
            op_row = conn.execute(text("SELECT role FROM users WHERE username = :u"), {"u": operator}).fetchone()
            op_role = op_row[0] if op_row else None
            if op_role != 'admin':
                raise PermissionError("Only the assigned annotator or an admin can submit this task.")
        video_uuid = m['video_uuid']
        conn.execute(
            text("UPDATE annotation_tasks SET status = 'SUBMITTED', review_status = 'PENDING_REVIEW', submitted_at = :now WHERE task_uuid = :tu"),
            {"now": now_ms, "tu": task_uuid}
        )
        conn.execute(
            text("INSERT INTO review_logs (task_uuid, video_uuid, action, operator, notes, timestamp_ms) VALUES (:tu, :vu, 'SUBMITTED', :op, :notes, :now)"),
            {"tu": task_uuid, "vu": video_uuid, "op": operator, "notes": notes or 'Submitted for QA review', "now": now_ms}
        )
    return True


@db_retry()
def review_task(task_uuid, operator, decision, notes=None):
    decision = (decision or '').upper()
    if decision not in ('APPROVED', 'REJECTED'):
        raise ValueError("Review decision must be either 'APPROVED' or 'REJECTED'.")
    now_ms = int(time.time() * 1000)
    new_task_status = 'COMPLETED' if decision == 'APPROVED' else 'REJECTED'

    with engine.begin() as conn:
        task = conn.execute(
            text("SELECT task_uuid, video_uuid, status, review_status, assigned_to FROM annotation_tasks WHERE task_uuid = :tu"),
            {"tu": task_uuid}
        ).fetchone()
        if not task:
            raise ValueError("Task not found.")
        m = task._mapping
        curr_status = (m.get('status') or '').upper()
        curr_review = (m.get('review_status') or '').upper()
        assigned_to = (m.get('assigned_to') or '').strip()

        if curr_review == 'APPROVED' or curr_status == 'COMPLETED':
            raise ValueError("Task is already approved and finalized.")
        if curr_status != 'SUBMITTED' and curr_review != 'PENDING_REVIEW':
            raise ValueError("Task must be submitted for review before it can be approved or rejected.")
        op_row = conn.execute(text("SELECT role FROM users WHERE username = :u"), {"u": operator}).fetchone()
        op_role = op_row[0] if op_row else None
        # Admin may review own task (single-user installs would otherwise
        # deadlock: implicit quick-annotate tasks are assigned to admin).
        if assigned_to and operator == assigned_to and op_role != 'admin':
            raise PermissionError("Self-review is not allowed. Ask another reviewer or use an admin account.")
        if op_row and op_row[0] not in ('admin', 'reviewer'):
            raise PermissionError("Only reviewers or admins can review tasks.")

        video_uuid = m['video_uuid']
        conn.execute(
            text("UPDATE annotation_tasks SET status = :st, review_status = :rst, reviewer = :rev, review_notes = :notes, reviewed_at = :now WHERE task_uuid = :tu"),
            {"st": new_task_status, "rst": decision, "rev": operator, "notes": notes or '', "now": now_ms, "tu": task_uuid}
        )
        conn.execute(
            text("INSERT INTO review_logs (task_uuid, video_uuid, action, operator, notes, timestamp_ms) VALUES (:tu, :vu, :act, :op, :notes, :now)"),
            {"tu": task_uuid, "vu": video_uuid, "act": decision, "op": operator, "notes": notes or '', "now": now_ms}
        )
    return True


def get_all_tasks(filters=None):
    filters = filters or {}
    query_parts = ["SELECT t.*, v.description AS video_description, v.frame_count AS video_frame_count FROM annotation_tasks t LEFT JOIN videos v ON t.video_uuid = v.video_uuid WHERE 1=1"]
    params = {}

    if filters.get('video_uuid'):
        query_parts.append("AND t.video_uuid = :vu")
        params['vu'] = filters['video_uuid']
    if filters.get('assigned_to'):
        query_parts.append("AND t.assigned_to = :at")
        params['at'] = filters['assigned_to']
    if filters.get('reviewer'):
        query_parts.append("AND t.reviewer = :rev")
        params['rev'] = filters['reviewer']
    if filters.get('status'):
        query_parts.append("AND t.status = :st")
        params['st'] = filters['status']
    if filters.get('review_status'):
        query_parts.append("AND t.review_status = :rst")
        params['rst'] = filters['review_status']

    query_parts.append("ORDER BY t.create_time_ms DESC")
    with engine.connect() as conn:
        result = conn.execute(text(" ".join(query_parts)), params)
        return _to_dict(result)


def get_review_logs(task_uuid=None, limit=100):
    with engine.connect() as conn:
        if task_uuid:
            res = conn.execute(
                text("SELECT * FROM review_logs WHERE task_uuid = :tu ORDER BY timestamp_ms DESC LIMIT :lim"),
                {"tu": task_uuid, "lim": limit}
            )
        else:
            res = conn.execute(
                text("SELECT l.*, t.assigned_to, v.description AS video_description FROM review_logs l LEFT JOIN annotation_tasks t ON l.task_uuid = t.task_uuid LEFT JOIN videos v ON l.video_uuid = v.video_uuid ORDER BY l.timestamp_ms DESC LIMIT :lim"),
                {"lim": limit}
            )
        return _to_dict(res)


def get_qa_statistics():
    with engine.connect() as conn:
        total_tasks = conn.execute(text("SELECT COUNT(*) FROM annotation_tasks")).scalar() or 0
        pending_count = conn.execute(text("SELECT COUNT(*) FROM annotation_tasks WHERE status = 'PENDING'")).scalar() or 0
        in_progress_count = conn.execute(text("SELECT COUNT(*) FROM annotation_tasks WHERE status = 'IN_PROGRESS'")).scalar() or 0
        submitted_count = conn.execute(text("SELECT COUNT(*) FROM annotation_tasks WHERE status = 'SUBMITTED' OR review_status = 'PENDING_REVIEW'")).scalar() or 0
        approved_count = conn.execute(text("SELECT COUNT(*) FROM annotation_tasks WHERE review_status = 'APPROVED'")).scalar() or 0
        rejected_count = conn.execute(text("SELECT COUNT(*) FROM annotation_tasks WHERE review_status = 'REJECTED'")).scalar() or 0

        total_reviewed = approved_count + rejected_count
        pass_rate = round((approved_count / total_reviewed * 100), 1) if total_reviewed > 0 else 100.0

        # Annotator breakdown
        annotators_rows = conn.execute(text("""
            SELECT 
                assigned_to,
                COUNT(*) AS total_assigned,
                SUM(CASE WHEN review_status = 'APPROVED' THEN 1 ELSE 0 END) AS approved,
                SUM(CASE WHEN review_status = 'REJECTED' THEN 1 ELSE 0 END) AS rejected,
                SUM(CASE WHEN review_status = 'PENDING_REVIEW' OR status = 'SUBMITTED' THEN 1 ELSE 0 END) AS pending_review,
                SUM(CASE WHEN status = 'IN_PROGRESS' THEN 1 ELSE 0 END) AS in_progress
            FROM annotation_tasks
            GROUP BY assigned_to
            ORDER BY total_assigned DESC
        """)).fetchall()

        annotator_stats = []
        for r in annotators_rows:
            m = r._mapping
            rev_cnt = (m['approved'] or 0) + (m['rejected'] or 0)
            ann_pass_rate = round(((m['approved'] or 0) / rev_cnt * 100), 1) if rev_cnt > 0 else 100.0
            annotator_stats.append({
                'username': m['assigned_to'],
                'total_assigned': m['total_assigned'],
                'approved': m['approved'] or 0,
                'rejected': m['rejected'] or 0,
                'pending_review': m['pending_review'] or 0,
                'in_progress': m['in_progress'] or 0,
                'pass_rate': ann_pass_rate
            })

        return {
            'total_tasks': total_tasks,
            'pending_count': pending_count,
            'in_progress_count': in_progress_count,
            'submitted_count': submitted_count,
            'approved_count': approved_count,
            'rejected_count': rejected_count,
            'pass_rate': pass_rate,
            'annotator_stats': annotator_stats
        }


# ==================== RBAC & USER MANAGEMENT ====================

@db_retry()
def create_user(username, password, display_name=None, role='annotator', email=None):
    valid_roles = ('admin', 'reviewer', 'annotator')
    if role not in valid_roles:
        raise ValueError(f"Invalid role '{role}'. Must be one of {valid_roles}")
    if not username or len(username.strip()) < 2:
        raise ValueError("Username must be at least 2 characters long.")
    if not password or len(password) < 4:
        raise ValueError("Password must be at least 4 characters long.")

    username = username.strip()
    display_name = (display_name or username).strip()
    pw_hash = generate_password_hash(password)
    now_ms = int(time.time() * 1000)

    with engine.begin() as conn:
        existing = conn.execute(text("SELECT user_id FROM users WHERE username = :u"), {"u": username}).fetchone()
        if existing:
            raise ValueError(f"Username '{username}' already exists.")
        res = conn.execute(
            text("INSERT INTO users (username, password_hash, display_name, role, email, is_active, created_at) VALUES (:u, :p, :d, :r, :e, 1, :c)"),
            {"u": username, "p": pw_hash, "d": display_name, "r": role, "e": email or '', "c": now_ms}
        )
        return res.lastrowid


def authenticate_user(username, password):
    if not username or not password:
        return None
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT user_id, username, password_hash, display_name, role, email, is_active, COALESCE(must_change_password, 0) AS must_change_password, created_at FROM users WHERE username = :u"),
            {"u": username.strip()}
        ).fetchone()
        if not row:
            return None
        user_dict = dict(row._mapping)
        if not user_dict.get('is_active', 1):
            return None
        if check_password_hash(user_dict['password_hash'], password):
            user_dict.pop('password_hash', None)
            return user_dict
        return None


def get_user_with_hash_by_username(username):
    """Internal helper for auth token verification; never expose directly in API responses."""
    if not username:
        return None
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT user_id, username, password_hash, display_name, role, email, is_active, COALESCE(must_change_password, 0) AS must_change_password, created_at FROM users WHERE username = :u"),
            {"u": username}
        ).fetchone()
        return dict(row._mapping) if row else None


def get_user_by_username(username):
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT user_id, username, display_name, role, email, is_active, COALESCE(must_change_password, 0) AS must_change_password, created_at FROM users WHERE username = :u"),
            {"u": username}
        ).fetchone()
        return dict(row._mapping) if row else None


def get_user_by_id(user_id):
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT user_id, username, display_name, role, email, is_active, COALESCE(must_change_password, 0) AS must_change_password, created_at FROM users WHERE user_id = :id"),
            {"id": user_id}
        ).fetchone()
        return dict(row._mapping) if row else None


def list_users():
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT user_id, username, display_name, role, email, is_active, COALESCE(must_change_password, 0) AS must_change_password, created_at FROM users ORDER BY user_id ASC")
        )
        return _to_dict(result)


@db_retry()
def update_user(user_id, display_name=None, role=None, email=None, is_active=None):
    valid_roles = ('admin', 'reviewer', 'annotator')
    if role is not None and role not in valid_roles:
        raise ValueError(f"Invalid role '{role}'. Must be one of {valid_roles}")

    with engine.begin() as conn:
        updates = []
        params = {"id": user_id}
        if display_name is not None:
            updates.append("display_name = :d")
            params["d"] = display_name
        if role is not None:
            updates.append("role = :r")
            params["r"] = role
        if email is not None:
            updates.append("email = :e")
            params["e"] = email
        target_user = conn.execute(
            text("SELECT role, COALESCE(is_active, 1) FROM users WHERE user_id = :id"),
            {"id": user_id}
        ).fetchone()
        if target_user and target_user[0] == 'admin' and target_user[1] == 1:
            losing_admin = (role is not None and role != 'admin') or (is_active is not None and int(is_active) == 0)
            if losing_admin:
                admin_count = conn.execute(
                    text("SELECT COUNT(*) FROM users WHERE role = 'admin' AND COALESCE(is_active, 1) = 1 AND user_id != :id"),
                    {"id": user_id}
                ).scalar()
                if admin_count == 0:
                    raise ValueError("Cannot demote or deactivate the last active administrator.")
        if is_active is not None:
            updates.append("is_active = :a")
            params["a"] = 1 if is_active else 0

        if updates:
            conn.execute(text(f"UPDATE users SET {', '.join(updates)} WHERE user_id = :id"), params)


@db_retry()
def change_user_password(user_id, new_password):
    if not new_password or not new_password.strip() or len(new_password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    pw_hash = generate_password_hash(new_password)
    with engine.begin() as conn:
        res = conn.execute(text("UPDATE users SET password_hash = :p, must_change_password = 0 WHERE user_id = :id"), {"p": pw_hash, "id": user_id})
        if res.rowcount == 0:
            raise ValueError("User account not found.")
    return True


@db_retry()
def change_self_password(user_id, old_password, new_password):
    if not old_password:
        raise ValueError("Current password is required.")
    if not new_password or not new_password.strip() or len(new_password) < 6:
        raise ValueError("New password must be at least 6 characters long.")
    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT password_hash FROM users WHERE user_id = :id"),
            {"id": user_id}
        ).fetchone()
        if not row:
            raise ValueError("User account not found.")
        current_hash = row[0]
        if not check_password_hash(current_hash, old_password):
            raise ValueError("Current password is incorrect.")
        pw_hash = generate_password_hash(new_password)
        conn.execute(
            text("UPDATE users SET password_hash = :p, must_change_password = 0 WHERE user_id = :id"),
            {"p": pw_hash, "id": user_id}
        )
    return True


@db_retry()
def delete_user(user_id):
    with engine.begin() as conn:
        target = conn.execute(text("SELECT role, COALESCE(is_active, 1) FROM users WHERE user_id = :id"), {"id": user_id}).fetchone()
        if target and target[0] == 'admin' and target[1] == 1:
            admin_count = conn.execute(
                text("SELECT COUNT(*) FROM users WHERE role = 'admin' AND COALESCE(is_active, 1) = 1 AND user_id != :id"),
                {"id": user_id}
            ).scalar()
            if admin_count == 0:
                raise ValueError("Cannot delete the last active administrator account.")
        conn.execute(text("DELETE FROM users WHERE user_id = :id"), {"id": user_id})



def add_class_label(label_name, video_uuid=None):
    from annotation_model import is_valid_class_label
    if not is_valid_class_label(label_name):
        raise ValueError(f"Invalid class label {label_name!r}: non-finite numeric labels are not allowed.")
    label_name = label_name.strip()
    vu = (video_uuid or '').strip()
    with engine.begin() as conn:
        conn.execute(
            text(
                'INSERT INTO class_labels (video_uuid, label_name, create_time_ms) VALUES (:vu, :ln, :c) '
                'ON CONFLICT(video_uuid, label_name) DO NOTHING'),
            {"vu": vu, "ln": label_name, "c": int(time.time() * 1000)}
        )
    _forget_skipped_warnings(vu, labels={label_name})


def get_all_class_labels(video_uuid=None):
    with engine.connect() as conn:
        if video_uuid:
            result = conn.execute(
                text('SELECT label_name FROM class_labels WHERE video_uuid = :vu ORDER BY label_name ASC'),
                {"vu": video_uuid}
            )
        else:
            result = conn.execute(text('SELECT DISTINCT label_name FROM class_labels ORDER BY label_name ASC'))
        return [row[0] for row in result]


def get_all_class_labels_with_prompts(video_uuid=None):
    with engine.connect() as conn:
        if video_uuid:
            result = conn.execute(
                text('SELECT label_name, sam3_prompt FROM class_labels WHERE video_uuid = :vu ORDER BY label_name ASC'),
                {"vu": video_uuid}
            )
        else:
            result = conn.execute(
                text('SELECT label_name, MAX(sam3_prompt) AS sam3_prompt FROM class_labels GROUP BY label_name ORDER BY label_name ASC')
            )
        return [{'label_name': row[0], 'sam3_prompt': row[1]} for row in result]


def get_video_class_registry(video_uuid):
    with engine.connect() as conn:
        rows = conn.execute(
            text('''SELECT video_uuid, label_name, create_time_ms, sam3_prompt,
                           keypoint_schema, attribute_schema
                    FROM class_labels WHERE video_uuid = :vu ORDER BY label_name ASC'''),
            {"vu": video_uuid}
        ).fetchall()
        return [dict(row._mapping) for row in rows]


def get_class_sam3_prompt(label_name, video_uuid=None):
    with engine.connect() as conn:
        if video_uuid:
            result = conn.execute(
                text('SELECT sam3_prompt FROM class_labels WHERE video_uuid = :vu AND label_name = :ln'),
                {"vu": video_uuid, "ln": label_name}
            )
        else:
            result = conn.execute(
                text('SELECT sam3_prompt FROM class_labels WHERE label_name = :ln AND sam3_prompt IS NOT NULL LIMIT 1'),
                {"ln": label_name}
            )
        row = result.fetchone()
        return row[0] if row else None


def set_class_sam3_prompt(label_name, sam3_prompt, video_uuid=None):
    from annotation_model import is_valid_class_label
    if not is_valid_class_label(label_name):
        raise ValueError(f"Invalid class label {label_name!r}: non-finite numeric labels are not allowed.")
    vu = (video_uuid or '').strip()
    cleaned = (sam3_prompt or '').strip() or None
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        conn.execute(
            text('INSERT INTO class_labels (video_uuid, label_name, sam3_prompt, create_time_ms) VALUES (:vu, :ln, :sp, :c) '
                 'ON CONFLICT(video_uuid, label_name) DO UPDATE SET sam3_prompt = :sp'),
            {"vu": vu, "sp": cleaned, "ln": label_name, "c": now_ms}
        )


def normalize_pose_schema(schema_input):
    if not schema_input:
        return schema_input
    data = schema_input
    if isinstance(schema_input, str):
        try:
            data = json.loads(schema_input)
        except Exception:
            return schema_input
    if not isinstance(data, dict):
        return data

    points = data.get("points") or data.get("keypoints") or []
    raw_edges = data.get("edges") or data.get("skeleton") or []

    name_edges = []
    idx_skeleton = []

    # Detect 1-based indexing if any numeric index is >= len(points)
    is_one_based = False
    for p in raw_edges:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            a, b = p[0], p[1]
            if isinstance(a, int) and isinstance(b, int) and points:
                if a >= len(points) or b >= len(points):
                    is_one_based = True
                    break

    for p in raw_edges:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            a, b = p[0], p[1]
            if isinstance(a, int) and isinstance(b, int) and points:
                idx_a = a - 1 if is_one_based else a
                idx_b = b - 1 if is_one_based else b
                if 0 <= idx_a < len(points) and 0 <= idx_b < len(points):
                    name_edges.append([points[idx_a], points[idx_b]])
                    idx_skeleton.append([idx_a, idx_b])
                else:
                    name_edges.append([str(a), str(b)])
                    idx_skeleton.append([idx_a, idx_b])
            elif isinstance(a, str) and isinstance(b, str):
                name_edges.append([a, b])
                ia = points.index(a) if a in points else -1
                ib = points.index(b) if b in points else -1
                if ia != -1 and ib != -1:
                    idx_skeleton.append([ia, ib])
                else:
                    idx_skeleton.append([a, b])

    data["points"] = points
    data["keypoints"] = points
    if name_edges:
        data["edges"] = name_edges
    if idx_skeleton:
        data["skeleton"] = idx_skeleton
    return data

def set_class_keypoint_schema(label_name, schema_json, video_uuid=None):
    from annotation_model import is_valid_class_label
    if not is_valid_class_label(label_name):
        raise ValueError(f"Invalid class label {label_name!r}: non-finite numeric labels are not allowed.")
    vu = (video_uuid or '').strip()
    normalized = normalize_pose_schema(schema_json)
    if isinstance(normalized, (dict, list)):
        schema_str = json.dumps(normalized)
    else:
        schema_str = str(normalized) if normalized else None
    cleaned = (schema_str or '').strip() or None
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        conn.execute(
            text('INSERT INTO class_labels (video_uuid, label_name, keypoint_schema, create_time_ms) VALUES (:vu, :ln, :ks, :c) '
                 'ON CONFLICT(video_uuid, label_name) DO UPDATE SET keypoint_schema = :ks'),
            {"vu": vu, "ks": cleaned, "ln": label_name, "c": now_ms}
        )


def get_class_keypoint_schema(label_name, video_uuid=None):
    with engine.connect() as conn:
        if video_uuid:
            res = conn.execute(
                text('SELECT keypoint_schema FROM class_labels WHERE video_uuid = :vu AND label_name = :ln'),
                {"vu": video_uuid, "ln": label_name}
            ).fetchone()
        else:
            res = conn.execute(
                text('SELECT keypoint_schema FROM class_labels WHERE label_name = :ln AND keypoint_schema IS NOT NULL LIMIT 1'),
                {"ln": label_name}
            ).fetchone()
        return res[0] if res else None


def get_all_class_keypoint_schemas(video_uuid=None):
    with engine.connect() as conn:
        if video_uuid:
            res = conn.execute(
                text('SELECT label_name, keypoint_schema FROM class_labels WHERE video_uuid = :vu'),
                {"vu": video_uuid}
            ).fetchall()
        else:
            res = conn.execute(
                text('SELECT label_name, keypoint_schema FROM class_labels WHERE keypoint_schema IS NOT NULL')
            ).fetchall()
        result_dict = {}
        for row in res:
            if row[1] and row[1].strip():
                try:
                    loaded = json.loads(row[1])
                    result_dict[row[0]] = normalize_pose_schema(loaded)
                except Exception:
                    result_dict[row[0]] = row[1]
        return result_dict


def delete_class_label(label_name, video_uuid=None):
    with engine.begin() as conn:
        if video_uuid:
            conn.execute(
                text('DELETE FROM class_labels WHERE video_uuid = :vu AND label_name = :ln'),
                {"vu": video_uuid, "ln": label_name}
            )
        else:
            conn.execute(text('DELETE FROM class_labels WHERE label_name = :ln'), {"ln": label_name})


def get_all_frames_with_class(class_name, video_uuid=None):
    if video_uuid:
        query = """
                SELECT T1.*, T2.width, T2.height
                FROM video_frames AS T1
                         INNER JOIN videos AS T2 ON T1.video_uuid = T2.video_uuid
                         INNER JOIN frame_labels AS T3 ON T1.frame_id = T3.frame_id
                WHERE T3.label_name = :ln AND T1.video_uuid = :vu
                """
        params = {"ln": class_name, "vu": video_uuid}
    else:
        query = """
                SELECT T1.*, T2.width, T2.height
                FROM video_frames AS T1
                         INNER JOIN videos AS T2 ON T1.video_uuid = T2.video_uuid
                         INNER JOIN frame_labels AS T3 ON T1.frame_id = T3.frame_id
                WHERE T3.label_name = :ln
                """
        params = {"ln": class_name}
    with engine.connect() as conn:
        result = conn.execute(text(query), params)
        return _to_dict(result)


def add_class_tag(tag_name):
    with engine.begin() as conn:
        conn.execute(
            text('INSERT INTO class_tags (tag_name, create_time_ms) VALUES (:tn, :c) ON CONFLICT(tag_name) DO NOTHING'),
            {"tn": tag_name, "c": int(time.time() * 1000)}
        )


def get_all_class_tags():
    with engine.connect() as conn:
        result = conn.execute(text('SELECT tag_name FROM class_tags ORDER BY tag_name ASC'))
        return [row[0] for row in result]


def delete_class_tag(tag_name):
    with engine.begin() as conn:
        conn.execute(text('DELETE FROM class_tags WHERE tag_name = :tn'), {"tn": tag_name})


def create_dataset_entry(description, video_uuids, create_time, eval_percent=20.0, test_percent=10.0, export_format='yolo_v8_detect', export_options=None, augmentation_options=None):
    dataset_uuid = str(uuid.uuid4())
    if isinstance(video_uuids, (list, tuple)):
        # De-duplicate (preserve order): a repeated video would otherwise
        # export every frame twice / leak across splits.
        video_uuids = list(dict.fromkeys(video_uuids))
    video_uuids_json = json.dumps(video_uuids)
    if export_options is None:
        export_options = {}
    export_options_json = json.dumps(export_options) if isinstance(export_options, dict) else str(export_options)
    if augmentation_options is None:
        augmentation_options = {}
    aug_options_json = json.dumps(augmentation_options) if isinstance(augmentation_options, dict) else str(augmentation_options)
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO datasets (dataset_uuid, description, video_uuids, create_time_ms, eval_percent, test_percent, export_format, export_options, augmentation_options, status)
                VALUES (:dataset_uuid, :description, :video_uuids, :create_time, :eval_percent, :test_percent, :export_format, :export_options, :augmentation_options, 'PENDING')
            """),
            {
                "dataset_uuid": dataset_uuid,
                "description": description,
                "video_uuids": video_uuids_json,
                "create_time": create_time,
                "eval_percent": eval_percent,
                "test_percent": test_percent,
                "export_format": export_format,
                "export_options": export_options_json,
                "augmentation_options": aug_options_json,
            }
        )
    return dataset_uuid


def update_dataset_augmentation_options(dataset_uuid, augmentation_options):
    if augmentation_options is None:
        augmentation_options = {}
    aug_json = json.dumps(augmentation_options) if isinstance(augmentation_options, dict) else str(augmentation_options)
    with engine.begin() as conn:
        conn.execute(
            text('UPDATE datasets SET augmentation_options = :ao WHERE dataset_uuid = :du'),
            {"ao": aug_json, "du": dataset_uuid}
        )


def update_dataset_status(dataset_uuid, status, message="", zip_path="", sorted_label_list=None):
    with engine.begin() as conn:
        if sorted_label_list is not None:
            conn.execute(
                text(
                    'UPDATE datasets SET status=:s, status_message=:m, zip_path=:z, sorted_label_list=:sl WHERE dataset_uuid=:du'),
                {"s": status, "m": message, "z": zip_path, "sl": json.dumps(sorted_label_list), "du": dataset_uuid}
            )
        else:
            conn.execute(
                text('UPDATE datasets SET status=:s, status_message=:m, zip_path=:z WHERE dataset_uuid=:du'),
                {"s": status, "m": message, "z": zip_path, "du": dataset_uuid}
            )


def get_dataset_list():
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM datasets ORDER BY create_time_ms DESC'))
        datasets = _to_dict(result)
        for d in datasets:
            if d.get('export_options') and isinstance(d['export_options'], str):
                try:
                    d['export_options'] = json.loads(d['export_options'])
                except Exception:
                    d['export_options'] = {}
            elif not d.get('export_options'):
                d['export_options'] = {}

            if d.get('augmentation_options') and isinstance(d['augmentation_options'], str):
                try:
                    d['augmentation_options'] = json.loads(d['augmentation_options'])
                except Exception:
                    d['augmentation_options'] = {}
            elif not d.get('augmentation_options'):
                d['augmentation_options'] = {}
        return datasets


get_all_datasets = get_dataset_list


def get_dataset_entity(dataset_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM datasets WHERE dataset_uuid = :du'), {"du": dataset_uuid}).fetchone()
        if not result:
            return None
        d = dict(result._mapping)
        if d.get('export_options') and isinstance(d['export_options'], str):
            try:
                d['export_options'] = json.loads(d['export_options'])
            except Exception:
                d['export_options'] = {}
        elif not d.get('export_options'):
            d['export_options'] = {}

        if d.get('augmentation_options') and isinstance(d['augmentation_options'], str):
            try:
                d['augmentation_options'] = json.loads(d['augmentation_options'])
            except Exception:
                d['augmentation_options'] = {}
        elif not d.get('augmentation_options'):
            d['augmentation_options'] = {}
        return d


def delete_dataset(dataset_uuid):
    with engine.begin() as conn:
        conn.execute(text('DELETE FROM datasets WHERE dataset_uuid = :du'), {"du": dataset_uuid})


ALLOWED_MODEL_TYPES = {
    'yolo_detect', 'yolo_seg', 'yolo_pose', 'yolo_obb', 'yolo_cls',
    'float32', 'float16', 'uint8', 'int8',
}


def import_model_metadata(description, label_filename, model_type, create_time_ms):
    if not isinstance(model_type, str) or model_type not in ALLOWED_MODEL_TYPES:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Allowed: {sorted(ALLOWED_MODEL_TYPES)}")
    model_uuid = str(uuid.uuid4().hex)
    with engine.begin() as conn:
        conn.execute(
            text(
                'INSERT INTO models (model_uuid, description, label_filename, model_type, create_time_ms) VALUES (:mu, :d, :lf, :mt, :c)'),
            {"mu": model_uuid, "d": description, "lf": label_filename, "mt": model_type, "c": create_time_ms}
        )
    return model_uuid


def get_model_list():
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM models ORDER BY create_time_ms DESC'))
        return _to_dict(result)


def get_model_entity(model_uuid):
    with engine.connect() as conn:
        result = conn.execute(text('SELECT * FROM models WHERE model_uuid = :mu'), {"mu": model_uuid}).fetchone()
        return dict(result._mapping) if result else None


def delete_model(model_uuid):
    with engine.begin() as conn:
        conn.execute(text('DELETE FROM models WHERE model_uuid = :mu'), {"mu": model_uuid})


def get_frame_numbers_for_video(video_uuid):
    with engine.connect() as conn:
        result = conn.execute(
            text('SELECT frame_number FROM video_frames WHERE video_uuid = :u ORDER BY frame_number ASC'),
            {"u": video_uuid})
        return [row[0] for row in result]

def get_frame_bboxes(video_uuid, frame_number):
    with engine.connect() as conn:
        result = conn.execute(
            text('SELECT bboxes_text FROM video_frames WHERE video_uuid = :u AND frame_number = :fn'),
            {"u": video_uuid, "fn": frame_number}
        ).fetchone()
        return dict(result._mapping) if result else None

def get_class_usage_count(label_name):
    try:
        with engine.connect() as conn:
            count = conn.execute(
                text('SELECT COUNT(DISTINCT frame_id) FROM frame_labels WHERE label_name = :ln'),
                {"ln": label_name}
            ).scalar()
            return count or 0
    except Exception as e:
        logging.error(f"Error counting class usage for {label_name}: {e}")
        return 0


def create_model_entry(description, filename_or_label, file_size=0, create_time_ms=None, label_filename=None, model_type='yolo_detect'):
    if create_time_ms is None:
        create_time_ms = int(time.time() * 1000)
    lbl = label_filename if label_filename is not None else filename_or_label
    return import_model_metadata(description, lbl, model_type, create_time_ms)


# Compatibility aliases for AgentHub & submodules
get_all_models = get_model_list
update_video_frame_count = update_extracted_frame_count
get_task = get_task_entity


# ==================== CVAT-STYLE EXTENDED DATA MODEL / VIDEO INDEX / BACKUP ====================

def create_video_entry(description, video_filename, file_size, create_time_ms,
                       annotation_type='detection', storage_mode='frames', source_filename=None):
    video_uuid = str(uuid.uuid4().hex)
    with engine.begin() as conn:
        conn.execute(
            text('''INSERT INTO videos
                    (video_uuid, description, video_filename, file_size, create_time_ms, status,
                     annotation_type, storage_mode, source_filename, chunk_size)
                    VALUES (:u, :d, :f, :s, :c, :st, :at, :sm, :sfn, 16)'''),
            {"u": video_uuid, "d": description, "f": video_filename, "s": file_size,
             "c": create_time_ms, "st": 'UPLOADING', "at": annotation_type,
             "sm": storage_mode or 'frames', "sfn": source_filename or video_filename}
        )
    return video_uuid


def get_video_storage_mode(video_uuid):
    with engine.connect() as conn:
        row = conn.execute(text("SELECT storage_mode FROM videos WHERE video_uuid = :u"),
                           {"u": video_uuid}).fetchone()
        return (row[0] if row and row[0] else 'frames')


def set_video_storage_mode(video_uuid, storage_mode, index_status=None):
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE videos SET storage_mode = :sm, index_status = COALESCE(:ist, index_status) WHERE video_uuid = :u"),
            {"sm": storage_mode, "ist": index_status, "u": video_uuid}
        )


def set_video_index_status(video_uuid, index_status, chunk_size=None):
    with engine.begin() as conn:
        if chunk_size is not None:
            conn.execute(text("UPDATE videos SET index_status = :ist, chunk_size = :cs WHERE video_uuid = :u"),
                         {"ist": index_status, "cs": int(chunk_size), "u": video_uuid})
        else:
            conn.execute(text("UPDATE videos SET index_status = :ist WHERE video_uuid = :u"),
                         {"ist": index_status, "u": video_uuid})


def bulk_create_video_frames(video_uuid, frame_count, batch_size=5000, preserve_annotations=False):
    """Create lightweight frame rows without extracting images (indexed video mode)."""
    total = int(frame_count)
    if total < 0:
        raise ValueError("frame_count must be >= 0")
    with engine.begin() as conn:
        if preserve_annotations:
            conn.execute(
                text("DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :u AND frame_number >= :fc)"),
                {"u": video_uuid, "fc": total}
            )
            conn.execute(
                text("DELETE FROM video_frames WHERE video_uuid = :u AND frame_number >= :fc"),
                {"u": video_uuid, "fc": total}
            )
            existing = {
                int(r[0]) for r in conn.execute(
                    text("SELECT frame_number FROM video_frames WHERE video_uuid = :u"),
                    {"u": video_uuid}
                ).fetchall()
            }
            missing = [i for i in range(total) if i not in existing]
            for start in range(0, len(missing), batch_size):
                rows = [{"u": video_uuid, "fn": i, "bt": "", "sb": "", "t": "", "aj": "", "inc": 1}
                        for i in missing[start:start + batch_size]]
                conn.execute(
                    text('''INSERT INTO video_frames
                            (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags,
                             annotations_json, include_frame_in_dataset)
                            VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)'''),
                    rows
                )
        else:
            conn.execute(
                text("DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :u)"),
                {"u": video_uuid}
            )
            conn.execute(text("DELETE FROM video_frames WHERE video_uuid = :u"), {"u": video_uuid})
            for start in range(0, total, batch_size):
                end = min(total, start + batch_size)
                rows = [{"u": video_uuid, "fn": i, "bt": "", "sb": "", "t": "", "aj": "", "inc": 1}
                        for i in range(start, end)]
                conn.execute(
                    text('''INSERT INTO video_frames
                            (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags,
                             annotations_json, include_frame_in_dataset)
                            VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)'''),
                    rows
                )
        new_labeled_count = _recompute_labeled_count(conn, video_uuid) if preserve_annotations else 0
        conn.execute(
            text('''UPDATE videos SET frame_count = :fc,
                    included_frame_count = :fc, labeled_frame_count = :lc WHERE video_uuid = :u'''),
            {"fc": total, "lc": new_labeled_count, "u": video_uuid}
        )
        # Frame rows are not frame files: keep the count at the actual
        # files on disk (appended imports / already materialized
        # frames survive row creation) instead of resetting to 0.
        recount_extracted_frame_count(video_uuid, conn=conn)
    return total


def bulk_insert_frame_rows(video_uuid, frame_numbers, batch_size=5000):
    """Insert explicit frame rows (used by image/frame importers)."""
    if not frame_numbers:
        return 0
    with engine.begin() as conn:
        for start in range(0, len(frame_numbers), batch_size):
            rows = [{"u": video_uuid, "fn": int(fn), "bt": "", "sb": "", "t": "", "aj": "", "inc": 1}
                    for fn in frame_numbers[start:start + batch_size]]
            conn.execute(
                text('''INSERT INTO video_frames
                        (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags,
                         annotations_json, include_frame_in_dataset)
                        VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)'''),
                rows
            )
        total = conn.execute(text("SELECT COUNT(*) FROM video_frames WHERE video_uuid = :u"),
                             {"u": video_uuid}).scalar() or 0
        conn.execute(text("UPDATE videos SET frame_count = :fc, included_frame_count = :fc WHERE video_uuid = :u"),
                     {"fc": total, "u": video_uuid})
    return len(frame_numbers)


@db_retry()
def bulk_save_frame_annotations(video_uuid, frame_annotations, user='importer', rebuild_labels=True):
    """Bulk write annotations for many frames in a single transaction.

    frame_annotations: iterable of (frame_number, annotations_json_str)
    Returns number of frames written.
    """
    import json as _json
    from annotation_model import AnnotationData, assert_finite_numbers, strict_json_loads
    now_ms = int(time.time() * 1000)
    items = []
    seen_fns = set()
    for raw_fn, aj in (frame_annotations or []):
        try:
            fn = int(raw_fn)
        except (TypeError, ValueError):
            continue
        if fn < 0:
            continue
        if aj is not None and str(aj).strip() != '':
            try:
                parsed = strict_json_loads(aj) if isinstance(aj, str) else aj
                if not isinstance(parsed, dict):
                    continue
                assert_finite_numbers(parsed)
            except (TypeError, ValueError):
                continue
            if 'objects' in parsed and (not isinstance(parsed['objects'], list) or any(not isinstance(o, dict) for o in parsed['objects'])):
                continue
            if 'classifications' in parsed and (not isinstance(parsed['classifications'], list) or any(not isinstance(c, str) or not c.strip() for c in parsed['classifications'])):
                continue
            try:
                from annotation_model import assert_no_bool_numbers
                for idx, o in enumerate(parsed.get('objects') or [] if isinstance(parsed.get('objects'), list) else []):
                    if isinstance(o, dict):
                        assert_no_bool_numbers(o, f'$.objects[{idx}]')
                ann_obj = AnnotationData.from_dict(parsed)
                # Import path normalizes identity instead of rejecting:
                # exact duplicates / bbox shadows drop, distinct same-id
                # objects keep geometry under a fresh id, empty ids mint.
                normalize_annotation_data(ann_obj)
                ann_obj.assign_z_orders()
                if ann_obj.validate():
                    continue
                assert_finite_numbers(ann_obj.to_dict())
                aj_str = _canonical_annotations_json(ann_obj)
                bt_str = _project_bboxes_text(ann_obj)
                tg_str = _project_tags(ann_obj)
                labels = ann_obj.get_unique_labels()
            except (TypeError, ValueError):
                continue
        else:
            aj_str = ''
            bt_str = ''
            tg_str = ''
            labels = set()
        if fn in seen_fns:
            # Keep latest entry per frame_number
            items = [item for item in items if item[0] != fn]
        seen_fns.add(fn)
        items.append((fn, aj_str, bt_str, tg_str, labels))
    if not items:
        return 0
    written = 0
    with engine.begin() as conn:
        existing = {
            row[0]: row[1]
            for row in conn.execute(
                text("SELECT frame_number, frame_id FROM video_frames WHERE video_uuid = :u"),
                {"u": video_uuid}
            ).fetchall()
        }
        missing = [fn for fn, *_rest in items if fn not in existing]
        for start in range(0, len(missing), 5000):
            rows = [{"u": video_uuid, "fn": fn, "bt": "", "sb": "", "t": "", "aj": "", "inc": 1}
                    for fn in missing[start:start + 5000]]
            conn.execute(
                text('''INSERT INTO video_frames
                        (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags,
                         annotations_json, include_frame_in_dataset)
                        VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)'''),
                rows
            )
        frame_ids = {
            row[0]: row[1]
            for row in conn.execute(
                text("SELECT frame_number, frame_id FROM video_frames WHERE video_uuid = :u"),
                {"u": video_uuid}
            ).fetchall()
        }

        label_cache = set()
        label_rows = []
        update_rows = []
        for fn, aj, bt, tg, labels in items:
            fid = frame_ids.get(fn)
            if fid is None:
                continue
            update_rows.append({"fid": fid, "aj": aj, "bt": bt, "tg": tg,
                                "t": now_ms, "u": user})
            for label in labels:
                if (fid, label) not in label_cache:
                    label_rows.append({"fid": fid, "ln": label})
                    label_cache.add((fid, label))
        if update_rows:
            for start in range(0, len(update_rows), 2000):
                conn.execute(
                    text('''UPDATE video_frames SET annotations_json = :aj,
                            bboxes_text = :bt, tags = :tg,
                            version = COALESCE(version, 1) + 1,
                            updated_at_ms = :t, last_modified_by = :u
                            WHERE frame_id = :fid'''),
                    update_rows[start:start + 2000]
                )
            written = len(update_rows)

        if update_rows:
            # frame_labels for written frames are always maintained
            # (stale rows would break the dual-write invariant);
            # rebuild_labels=False only skips registering new class
            # labels, so unregistered labels stay out of frame_labels.
            frame_ids_written = [r["fid"] for r in update_rows]
            for start in range(0, len(frame_ids_written), 900):
                chunk = frame_ids_written[start:start + 900]
                placeholders = ",".join(str(int(x)) for x in chunk)
                conn.execute(text(f"DELETE FROM frame_labels WHERE frame_id IN ({placeholders})"))
            rows_to_insert = label_rows
            if not rebuild_labels:
                reg_set = _norm_label_set(
                    r[0] for r in conn.execute(
                        text("SELECT label_name FROM class_labels WHERE "
                             "video_uuid = :vu OR video_uuid IS NULL "
                             "OR video_uuid = ''"),
                        {"vu": video_uuid}).fetchall())
                rows_to_insert = [r for r in label_rows
                                  if str(r["ln"]).strip() in reg_set]
            if rows_to_insert:
                for start in range(0, len(rows_to_insert), 5000):
                    conn.execute(
                        text("INSERT INTO frame_labels (frame_id, label_name) VALUES (:fid, :ln)"),
                        rows_to_insert[start:start + 5000]
                    )

            if rebuild_labels:
                # Sync per-video class registry inside the SAME transaction so uncommitted rows are visible.
                video_labels = [r[0] for r in conn.execute(
                    text('''SELECT DISTINCT fl.label_name FROM frame_labels fl
                            INNER JOIN video_frames vf ON vf.frame_id = fl.frame_id
                            WHERE vf.video_uuid = :u'''),
                    {"u": video_uuid}
                ).fetchall()]
                for label in video_labels:
                    conn.execute(
                        text('INSERT INTO class_labels (video_uuid, label_name, create_time_ms) VALUES (:vu, :ln, :c) '
                             'ON CONFLICT(video_uuid, label_name) DO NOTHING'),
                        {"vu": video_uuid, "ln": label, "c": now_ms}
                    )

            labeled_count = _recompute_labeled_count(conn, video_uuid)
            conn.execute(text("UPDATE videos SET labeled_frame_count = :c WHERE video_uuid = :u"),
                         {"c": labeled_count, "u": video_uuid})
    return written


def get_annotated_frames_meta(video_uuid, limit=None):
    with engine.connect() as conn:
        sql = """
            SELECT frame_number, version, updated_at_ms, last_modified_by
            FROM video_frames
            WHERE video_uuid = :u AND annotations_json IS NOT NULL AND TRIM(annotations_json) != ''
              AND annotations_json NOT LIKE '%"objects": [], "classifications": []%'
            ORDER BY frame_number ASC
        """
        if limit:
            sql += f" LIMIT {int(limit)}"
        return _to_dict(conn.execute(text(sql), {"u": video_uuid}))


def set_frame_pointcloud_path(video_uuid, frame_number, pointcloud_path):
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE video_frames SET pointcloud_path = :p WHERE video_uuid = :u AND frame_number = :fn"),
            {"p": pointcloud_path, "u": video_uuid, "fn": int(frame_number)}
        )


def get_frame_pointcloud_path(video_uuid, frame_number):
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT pointcloud_path FROM video_frames WHERE video_uuid = :u AND frame_number = :fn"),
            {"u": video_uuid, "fn": int(frame_number)}
        ).fetchone()
        return row[0] if row else None


# ---------- Class attribute schemas ----------

def set_class_attribute_schema(label_name, schema, video_uuid=None):
    import json as _json
    from annotation_model import is_valid_class_label, normalize_attribute_schema
    if not is_valid_class_label(label_name):
        raise ValueError(f"Invalid class label {label_name!r}: non-finite numeric labels are not allowed.")
    vu = (video_uuid or '').strip()
    normalized = normalize_attribute_schema(schema)
    payload = _json.dumps(normalized, ensure_ascii=False)
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        conn.execute(
            text('INSERT INTO class_labels (video_uuid, label_name, attribute_schema, create_time_ms) '
                 'VALUES (:vu, :ln, :schema, :c) '
                 'ON CONFLICT(video_uuid, label_name) DO UPDATE SET attribute_schema = :schema'),
            {"vu": vu, "ln": label_name, "schema": payload, "c": now_ms}
        )
    return normalized


def get_class_attribute_schema(label_name, video_uuid=None):
    import json as _json
    from annotation_model import normalize_attribute_schema, DEFAULT_ATTRIBUTE_SCHEMA
    with engine.connect() as conn:
        if video_uuid:
            row = conn.execute(
                text('SELECT attribute_schema FROM class_labels WHERE video_uuid = :vu AND label_name = :ln'),
                {"vu": video_uuid, "ln": label_name}
            ).fetchone()
        else:
            row = conn.execute(
                text('SELECT attribute_schema FROM class_labels WHERE label_name = :ln '
                     'AND attribute_schema IS NOT NULL LIMIT 1'),
                {"ln": label_name}
            ).fetchone()
    if row and row[0]:
        try:
            return normalize_attribute_schema(_json.loads(row[0]))
        except Exception:
            pass
    return normalize_attribute_schema(DEFAULT_ATTRIBUTE_SCHEMA)


def get_all_class_attribute_schemas(video_uuid=None):
    import json as _json
    from annotation_model import normalize_attribute_schema, DEFAULT_ATTRIBUTE_SCHEMA
    with engine.connect() as conn:
        if video_uuid:
            rows = conn.execute(
                text('SELECT label_name, attribute_schema FROM class_labels WHERE video_uuid = :vu'),
                {"vu": video_uuid}
            ).fetchall()
        else:
            rows = conn.execute(
                text('SELECT label_name, attribute_schema FROM class_labels WHERE attribute_schema IS NOT NULL')
            ).fetchall()
    result = {}
    for label, schema in rows:
        if schema:
            try:
                result[label] = normalize_attribute_schema(_json.loads(schema))
            except Exception:
                result[label] = normalize_attribute_schema(DEFAULT_ATTRIBUTE_SCHEMA)
        else:
            result[label] = normalize_attribute_schema(DEFAULT_ATTRIBUTE_SCHEMA)
    return result


# ---------- Video GOP indexes ----------

def upsert_video_index(video_uuid, manifest_path=None, index_path=None, frame_count=None,
                       keyframe_count=None, duration_sec=None, width=None, height=None,
                       fps=None, codec=None, size_bytes=None, builder='cvat-fast',
                       status='READY', error=None):
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        conn.execute(
            text('''INSERT INTO video_indexes
                    (video_uuid, manifest_path, index_path, frame_count, keyframe_count,
                     duration_sec, width, height, fps, codec, size_bytes, builder, built_at_ms, status, error)
                    VALUES (:vu, :mp, :ip, :fc, :kc, :dur, :w, :h, :fps, :codec, :size, :b, :t, :st, :err)
                    ON CONFLICT(video_uuid) DO UPDATE SET
                     manifest_path=:mp, index_path=:ip, frame_count=:fc, keyframe_count=:kc,
                     duration_sec=:dur, width=:w, height=:h, fps=:fps, codec=:codec,
                     size_bytes=:size, builder=:b, built_at_ms=:t, status=:st, error=:err'''),
            {"vu": video_uuid, "mp": manifest_path, "ip": index_path, "fc": frame_count,
             "kc": keyframe_count, "dur": duration_sec, "w": width, "h": height,
             "fps": fps, "codec": codec, "size": size_bytes, "b": builder,
             "t": now_ms, "st": status, "err": error}
        )


def get_video_index(video_uuid):
    with engine.connect() as conn:
        row = conn.execute(text("SELECT * FROM video_indexes WHERE video_uuid = :u"),
                           {"u": video_uuid}).fetchone()
        return dict(row._mapping) if row else None


def delete_video_index(video_uuid):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM video_indexes WHERE video_uuid = :u"), {"u": video_uuid})


# ---------- Backup archives ----------

def create_backup_archive(scope, description, created_by, file_path=None):
    backup_uuid = str(uuid.uuid4().hex)
    now_ms = int(time.time() * 1000)
    with engine.begin() as conn:
        conn.execute(
            text('''INSERT INTO backup_archives
                    (backup_uuid, scope, description, status, file_path, created_by, create_time_ms)
                    VALUES (:bu, :sc, :d, 'PENDING', :fp, :cb, :t)'''),
            {"bu": backup_uuid, "sc": scope, "d": description, "fp": file_path,
             "cb": created_by, "t": now_ms}
        )
    return backup_uuid


def update_backup_archive(backup_uuid, status=None, message=None, file_path=None,
                          file_size=None, manifest_json=None):
    with engine.begin() as conn:
        updates, params = [], {"bu": backup_uuid}
        if status is not None:
            updates.append("status = :st")
            params["st"] = status
            if status in ('READY', 'FAILED', 'RESTORED'):
                updates.append("completed_time_ms = :ct")
                params["ct"] = int(time.time() * 1000)
        if message is not None:
            updates.append("status_message = :msg")
            params["msg"] = message
        if file_path is not None:
            updates.append("file_path = :fp")
            params["fp"] = file_path
        if file_size is not None:
            updates.append("file_size = :fs")
            params["fs"] = int(file_size)
        if manifest_json is not None:
            updates.append("manifest_json = :mj")
            params["mj"] = manifest_json
        if updates:
            conn.execute(text(f"UPDATE backup_archives SET {', '.join(updates)} WHERE backup_uuid = :bu"), params)


def get_backup_archive(backup_uuid):
    with engine.connect() as conn:
        row = conn.execute(text("SELECT * FROM backup_archives WHERE backup_uuid = :u"),
                           {"u": backup_uuid}).fetchone()
        return dict(row._mapping) if row else None


def list_backup_archives(limit=100):
    with engine.connect() as conn:
        result = conn.execute(text("SELECT * FROM backup_archives ORDER BY create_time_ms DESC LIMIT :l"),
                              {"l": int(limit)})
        return _to_dict(result)


def delete_backup_archive(backup_uuid):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM backup_archives WHERE backup_uuid = :u"), {"u": backup_uuid})


# ---------- Import jobs ----------

def create_import_job(format_key, source_path, target_video_uuid=None, created_by=None):
    job_uuid = str(uuid.uuid4().hex)
    with engine.begin() as conn:
        conn.execute(
            text('''INSERT INTO import_jobs
                    (job_uuid, format_key, source_path, target_video_uuid, status, created_by, create_time_ms)
                    VALUES (:ju, :fk, :sp, :tv, 'PENDING', :cb, :t)'''),
            {"ju": job_uuid, "fk": format_key, "sp": source_path,
             "tv": target_video_uuid, "cb": created_by, "t": int(time.time() * 1000)}
        )
    return job_uuid


def update_import_job(job_uuid, status=None, message=None, result=None, warnings=None):
    import json as _json
    with engine.begin() as conn:
        updates, params = [], {"ju": job_uuid}
        if status is not None:
            updates.append("status = :st")
            params["st"] = status
            if status in ('COMPLETED', 'FAILED'):
                updates.append("completed_time_ms = :ct")
                params["ct"] = int(time.time() * 1000)
        if message is not None:
            updates.append("status_message = :msg")
            params["msg"] = message
        if result is not None:
            updates.append("result_json = :res")
            params["res"] = _json.dumps(result, ensure_ascii=False)
        if warnings is not None:
            updates.append("warnings_json = :warn")
            params["warn"] = _json.dumps(warnings, ensure_ascii=False)
        if updates:
            conn.execute(text(f"UPDATE import_jobs SET {', '.join(updates)} WHERE job_uuid = :ju"), params)


def get_import_job(job_uuid):
    import json as _json
    with engine.connect() as conn:
        row = conn.execute(text("SELECT * FROM import_jobs WHERE job_uuid = :u"),
                           {"u": job_uuid}).fetchone()
        if not row:
            return None
        d = dict(row._mapping)
        for src, dst in (("result_json", "result"), ("warnings_json", "warnings")):
            try:
                d[dst] = _json.loads(d[src]) if d.get(src) else None
            except Exception:
                d[dst] = None
        return d


def list_import_jobs(limit=100):
    with engine.connect() as conn:
        result = conn.execute(text("SELECT * FROM import_jobs ORDER BY create_time_ms DESC LIMIT :l"),
                              {"l": int(limit)})
        return _to_dict(result)

