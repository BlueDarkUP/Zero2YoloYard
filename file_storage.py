import logging
import os
import random
import re
import shutil
import threading
import time

import cv2
import numpy as np
import yaml

import config
from bbox_writer import convert_text_to_rects_and_labels

SAFE_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
ALLOWED_POINTCLOUD_EXTS = {'.pcd', '.ply', '.bin', '.las', '.laz', '.xyz'}
ALLOWED_MODEL_EXTS = {'.pt', '.pth', '.onnx', '.tflite', '.engine', '.safetensors', '.bin', '.weights'}


def validate_safe_id(value, field_name='id'):
    """Validate that an identifier (video_uuid, dataset_uuid, model_uuid, etc.) cannot traverse paths."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid {field_name}: must be a non-empty string.")
    if '..' in value or '/' in value or '\\' in value or ':' in value or '\x00' in value:
        raise ValueError(f"Invalid {field_name}: unsafe path characters detected.")
    if not SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {field_name}: contains disallowed characters.")
    return value


def safe_join(base_dir, *parts):
    """Join paths under base_dir and guarantee the resolved target (including symlinks) stays within base_dir."""
    real_base = os.path.realpath(base_dir)
    for part in parts:
        if not isinstance(part, str) or '\x00' in part:
            raise ValueError("Unsafe path segment.")
    joined = os.path.join(real_base, *parts)
    real_target = os.path.realpath(joined)
    if os.path.commonpath([real_base, real_target]) != real_base:
        raise ValueError(f"Path traversal or symlink escape blocked: {parts!r}")
    return real_target


def init_storage():
    os.makedirs(config.STORAGE_DIR, exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'videos'), exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'frames'), exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'datasets'), exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'models'), exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'pointclouds'), exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'video_index'), exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'video_cache'), exist_ok=True)
    os.makedirs(os.path.join(config.STORAGE_DIR, 'backups'), exist_ok=True)
    
    # 确保外部 checkpoints 目录存在，便于用户下载或手动放置模型权重
    checkpoints_dir = os.path.join(config.BASE_DIR, 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(os.path.join(checkpoints_dir, 'clip'), exist_ok=True)
    os.makedirs(os.path.join(checkpoints_dir, 'sam3'), exist_ok=True)


def get_video_path(video_uuid):
    safe_uuid = validate_safe_id(video_uuid, 'video_uuid')
    return safe_join(os.path.join(config.STORAGE_DIR, 'videos'), f"{safe_uuid}.mp4")


def save_uploaded_video(file_storage_obj, video_uuid):
    video_path = get_video_path(video_uuid)
    file_storage_obj.save(video_path)
    return video_path


def delete_video_file(video_uuid):
    video_path = get_video_path(video_uuid)
    if os.path.exists(video_path):
        os.remove(video_path)


def delete_video_files(video_uuid):
    delete_video_file(video_uuid)
    delete_frames_for_video(video_uuid)
    delete_pointclouds_for_video(video_uuid)
    delete_video_index_files(video_uuid)


def delete_pointclouds_for_video(video_uuid):
    target = get_pointcloud_dir(video_uuid)
    if os.path.isdir(target):
        shutil.rmtree(target, ignore_errors=True)


def delete_video_index_files(video_uuid):
    """Remove GOP manifest + hot frame chunk caches for an indexed video."""
    safe_uuid = validate_safe_id(video_uuid, 'video_uuid')
    try:
        from video_index.service import get_video_index_service
        get_video_index_service().delete_index(safe_uuid)
    except Exception as exc:
        logging.warning(f"Failed to delete GOP index caches for {safe_uuid}: {exc}")
    for sub in ('video_index', 'video_cache'):
        target = safe_join(os.path.join(config.STORAGE_DIR, sub), safe_uuid)
        if os.path.isdir(target):
            shutil.rmtree(target, ignore_errors=True)


def peek_frame_image(video_uuid, frame_number):
    """Return the frame file path without decoding or touching disk state.

    Labels-only exports (save_media=False) use this to reference the
    source frame name without materializing GOP frames into frames/.
    The file may not exist; callers must not treat the path as media.
    """
    return get_frame_path(video_uuid, frame_number)


FRAME_FILE_RE = re.compile(r'^frame_(\d+)\.(?:jpg|jpeg|png|bmp|webp)$', re.IGNORECASE)


def count_frame_files(video_uuid):
    """Actual number of non-empty frame files in frames/<uuid>/.

    This is the single definition of extracted_frame_count: files on
    disk, not frame rows and not the size of the last materialized
    subset.  Zero-byte poison files from interrupted writes and
    unrelated files in the directory do not count.
    """
    frame_dir = get_frame_dir(video_uuid)
    if not os.path.isdir(frame_dir):
        return 0
    numbers = set()
    try:
        names = os.listdir(frame_dir)
    except OSError:
        return 0
    for name in names:
        match = FRAME_FILE_RE.match(name)
        if not match:
            continue
        try:
            path = os.path.join(frame_dir, name)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                # frame_1.jpg and frame_00001.png are one frame.
                numbers.add(int(match.group(1)))
        except OSError:
            continue
    return len(numbers)


def _nonempty_file(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def _materialized_file_is_fresh(path, video):
    """True when a frames/ file may be trusted for an indexed video.

    A derived JPEG is only trustworthy when it was written after the
    current index was built (mtime > indexed_at_ms).  Anything older
    may belong to a replaced video/index (rebuild, overwrite restore)
    and must be re-decoded instead of served as current pixels.
    """
    if not _nonempty_file(path):
        return False
    indexed_at_ms = (video or {}).get('indexed_at_ms')
    if not indexed_at_ms:
        return False
    try:
        return os.path.getmtime(path) * 1000.0 > float(indexed_at_ms)
    except (OSError, TypeError, ValueError):
        return False


def _remove_zero_byte_if_stable(path):
    """Delete a zero-byte poison file only when it is not a write in
    flight: a fresh zero-byte file may be a non-atomic writer between
    truncate and write, and deleting it would unlink its inode.
    Atomic writers (save_frame_image) never expose a zero-byte file.
    Returns True when the file was removed."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    if st.st_size > 0:
        return False
    if time.time() - st.st_mtime < 5.0:
        return False
    try:
        # Re-check identity/size right before unlinking.
        st2 = os.stat(path)
        if st2.st_size > 0 or st2.st_ino != st.st_ino:
            return False
        os.remove(path)
        return True
    except OSError:
        return False


def ensure_frame_image(video_uuid, frame_number):
    """Return a JPEG path for a frame, decoding indexed videos on demand.

    Mode is checked before the file: for indexed ('video') storage a
    pre-existing frames/ file is a derived cache and is only trusted
    when fresh (see _materialized_file_is_fresh); stale files are
    re-materialized over, and deleted when decoding fails so stale
    pixels never impersonate the current video.  Frames at or beyond
    frame_count are appended imported frames, not derived cache, and
    are always kept.  Frames-mode files are the source media (they may
    legitimately be PNG/BMP/WebP bytes under a .jpg name) and are
    never deleted while non-empty.
    """
    path = peek_frame_image(video_uuid, frame_number)
    frame_number = int(frame_number)
    video = None
    try:
        import database
        video = database.get_video_entity(video_uuid)
    except Exception:
        video = None
    if not video or video.get('storage_mode') != 'video':
        if os.path.exists(path) and not _nonempty_file(path):
            _remove_zero_byte_if_stable(path)
        return path
    frame_count = video.get('frame_count')
    if frame_count is not None and frame_number >= int(frame_count):
        # Appended imported frame: no GOP frame exists for it.
        if os.path.exists(path) and not _nonempty_file(path):
            _remove_zero_byte_if_stable(path)
        return path
    # No freshness shortcut outside the lock: a file that looks fresh
    # may be mid-replacement by a restore/rebuild holding the lock,
    # and returning it would serve half-written/stale pixels.  The
    # freshness check runs inside the lock below.
    try:
        from video_index.service import get_video_index_service
        service = get_video_index_service()
        # Same per-video lock as rebuild/restore/materialize: the
        # freshness re-check, decode and overwrite are one unit, so a
        # concurrent rebuild cannot swap the source mid-decode and a
        # concurrent ensure cannot resurrect a just-invalidated file.
        with service.video_lock(video_uuid):
            try:
                import database
                current = database.get_video_entity(video_uuid) or video
            except Exception:
                current = video
            if current.get('storage_mode') != 'video':
                return path
            current_count = current.get('frame_count')
            if current_count is not None and frame_number >= int(current_count):
                return path
            if _materialized_file_is_fresh(path, current):
                return path
            try:
                service.materialize_frame(video_uuid, frame_number, path)
            except Exception as exc:
                # Never leave stale pixels behind a failed decode.
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass
                logging.warning(
                    f"On-demand frame decode failed for {video_uuid}/{frame_number}: {exc}")
                return path
            try:
                import database
                database.note_materialized_frame_count(video_uuid)
            except Exception:
                pass
    except Exception as exc:
        logging.warning(f"On-demand frame decode failed for {video_uuid}/{frame_number}: {exc}")
    return path


def get_pointcloud_dir(video_uuid):
    safe_uuid = validate_safe_id(video_uuid, 'video_uuid')
    return safe_join(os.path.join(config.STORAGE_DIR, 'pointclouds'), safe_uuid)


def get_pointcloud_path(video_uuid, frame_number, ext='.pcd'):
    safe_ext = str(ext or '.pcd').strip().lower()
    if not safe_ext.startswith('.'):
        safe_ext = f'.{safe_ext}'
    if safe_ext not in ALLOWED_POINTCLOUD_EXTS:
        raise ValueError(f"Unsupported pointcloud extension: {ext!r}")
    return safe_join(get_pointcloud_dir(video_uuid), f"frame_{int(frame_number):05d}{safe_ext}")


def get_frame_dir(video_uuid):
    safe_uuid = validate_safe_id(video_uuid, 'video_uuid')
    return safe_join(os.path.join(config.STORAGE_DIR, 'frames'), safe_uuid)


def get_frame_path(video_uuid, frame_number):
    frame_dir = get_frame_dir(video_uuid)
    return safe_join(frame_dir, f"frame_{int(frame_number):05d}.jpg")


def save_frame_image(video_uuid, frame_number, image_data_bytes):
    frame_dir = get_frame_dir(video_uuid)
    os.makedirs(frame_dir, exist_ok=True)
    frame_path = get_frame_path(video_uuid, frame_number)
    # Atomic write: readers/ensure never see a truncated or
    # zero-byte frame file while a save is in flight.
    tmp_path = f"{frame_path}.tmp{os.getpid()}-{threading.get_ident()}"
    try:
        with open(tmp_path, 'wb') as f:
            f.write(image_data_bytes)
        os.replace(tmp_path, frame_path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
    return frame_path


def delete_frames_for_video(video_uuid):
    frame_dir = get_frame_dir(video_uuid)
    if os.path.isdir(frame_dir):
        shutil.rmtree(frame_dir)


def get_dataset_dir(dataset_uuid):
    safe_uuid = validate_safe_id(dataset_uuid, 'dataset_uuid')
    return safe_join(os.path.join(config.STORAGE_DIR, 'datasets'), safe_uuid)


def get_dataset_zip_path(dataset_uuid):
    safe_uuid = validate_safe_id(dataset_uuid, 'dataset_uuid')
    return safe_join(os.path.join(config.STORAGE_DIR, 'datasets'), f"{safe_uuid}.zip")


def _clip_yolo_bbox(x_center, y_center, box_w, box_h):
    """将 YOLO 格式 bbox 严格 clamp 到 [0,1] 内，避免浮点误差导致 albumentations 报错。"""
    x_min = x_center - box_w / 2
    y_min = y_center - box_h / 2
    x_max = x_center + box_w / 2
    y_max = y_center + box_h / 2

    EPS = 1e-6
    x_min = max(0.0, min(1.0 - EPS, x_min))
    y_min = max(0.0, min(1.0 - EPS, y_min))
    x_max = max(EPS, min(1.0, x_max))
    y_max = max(EPS, min(1.0, y_max))

    new_w = x_max - x_min
    new_h = y_max - y_min
    new_cx = x_min + new_w / 2
    new_cy = y_min + new_h / 2
    return new_cx, new_cy, new_w, new_h


def get_yolo_bboxes(bboxes_text, width, height, class_map):
    rects, labels, _ = convert_text_to_rects_and_labels(bboxes_text)
    if not rects: return [], []

    yolo_bboxes = []
    class_indices = []

    for i, r in enumerate(rects):
        if labels[i] not in class_map:
            continue

        x_min, y_min, x_max, y_max = r[0], r[1], r[2], r[3]
        if x_min > x_max:
            x_min, x_max = x_max, x_min
        if y_min > y_max:
            y_min, y_max = y_max, y_min

        norm_x1 = max(0.0, min(1.0, x_min / width))
        norm_y1 = max(0.0, min(1.0, y_min / height))
        norm_x2 = max(0.0, min(1.0, x_max / width))
        norm_y2 = max(0.0, min(1.0, y_max / height))

        box_w = norm_x2 - norm_x1
        box_h = norm_y2 - norm_y1
        x_center = norm_x1 + box_w / 2
        y_center = norm_y1 + box_h / 2

        if box_w > 0 and box_h > 0:
            x_center, y_center, box_w, box_h = _clip_yolo_bbox(x_center, y_center, box_w, box_h)
            yolo_bboxes.append([x_center, y_center, box_w, box_h])
            class_indices.append(class_map[labels[i]])

    return yolo_bboxes, class_indices


def create_mosaic_image(image_infos, class_map):
    if not image_infos:
        return np.full((640 * 2, 640 * 2, 3), 114, dtype=np.uint8), []

    image_infos = list(image_infos)
    while len(image_infos) < 4:
        image_infos.append(random.choice(image_infos))

    output_dim = max(info.get('width', 640) for info in image_infos)
    s = output_dim
    yc, xc = [int(random.uniform(s * 0.5, s * 1.5)) for _ in range(2)]

    mosaic_border = [-s // 2, -s // 2]
    mosaic_img = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
    final_bboxes = []

    for i, info in enumerate(image_infos[:4]):
        img_path = ensure_frame_image(info['video_uuid'], info['frame_number'])
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w, _ = img.shape

        if i == 0:
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif i == 2:
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        elif i == 3:
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

        mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        padw = x1a - x1b
        padh = y1a - y1b

        yolo_boxes = []
        class_indices = []

        if info.get('bboxes_text') and info['bboxes_text'].strip():
            yolo_boxes, class_indices = get_yolo_bboxes(info['bboxes_text'], w, h, class_map)
        else:
            ann_data = None
            if info.get('annotations_json'):
                ann_json = info['annotations_json']
                if isinstance(ann_json, str):
                    from annotation_model import AnnotationData
                    ann_data = AnnotationData.from_json(ann_json)
                elif isinstance(ann_json, dict):
                    from annotation_model import AnnotationData
                    ann_data = AnnotationData.from_dict(ann_json)
                elif hasattr(ann_json, 'objects'):
                    ann_data = ann_json
            elif info.get('annotations'):
                ann_data = info['annotations']

            if ann_data and hasattr(ann_data, 'objects'):
                for obj in ann_data.objects:
                    label = getattr(obj, 'label', None)
                    if label in class_map:
                        cls_idx = class_map[label]
                        bbox_pts = None
                        if getattr(obj, 'type', None) == 'bbox' and getattr(obj, 'bbox', None):
                            bbox_pts = obj.bbox
                        elif getattr(obj, 'type', None) == 'polygon' and getattr(obj, 'polygon', None):
                            pts = obj.polygon
                            xs = [p[0] for p in pts]
                            ys = [p[1] for p in pts]
                            bbox_pts = [min(xs), min(ys), max(xs), max(ys)]

                        if bbox_pts:
                            x1, y1, x2, y2 = bbox_pts
                            norm_x1 = max(0.0, min(1.0, x1 / w))
                            norm_y1 = max(0.0, min(1.0, y1 / h))
                            norm_x2 = max(0.0, min(1.0, x2 / w))
                            norm_y2 = max(0.0, min(1.0, y2 / h))
                            box_w = norm_x2 - norm_x1
                            box_h = norm_y2 - norm_y1
                            x_center = norm_x1 + box_w / 2
                            y_center = norm_y1 + box_h / 2
                            if box_w > 0 and box_h > 0:
                                x_center, y_center, box_w, box_h = _clip_yolo_bbox(x_center, y_center, box_w, box_h)
                                yolo_boxes.append([x_center, y_center, box_w, box_h])
                                class_indices.append(cls_idx)

        for j, box in enumerate(yolo_boxes):
            x_center, y_center, box_w, box_h = box

            bx1 = (x_center - box_w / 2.0) * w
            by1 = (y_center - box_h / 2.0) * h
            bx2 = (x_center + box_w / 2.0) * w
            by2 = (y_center + box_h / 2.0) * h
            orig_area = max(1e-6, (bx2 - bx1) * (by2 - by1))

            cx1 = max(bx1, float(x1b))
            cy1 = max(by1, float(y1b))
            cx2 = min(bx2, float(x2b))
            cy2 = min(by2, float(y2b))

            if cx2 <= cx1 or cy2 <= cy1:
                continue

            clipped_area = (cx2 - cx1) * (cy2 - cy1)
            if clipped_area < 0.15 * orig_area:
                continue

            mx1 = max(0.0, min(float(s * 2), cx1 + padw))
            my1 = max(0.0, min(float(s * 2), cy1 + padh))
            mx2 = max(0.0, min(float(s * 2), cx2 + padw))
            my2 = max(0.0, min(float(s * 2), cy2 + padh))

            mw = (mx2 - mx1) / (s * 2)
            mh = (my2 - my1) / (s * 2)
            mcx = (mx1 + mx2) / 2.0 / (s * 2)
            mcy = (my1 + my2) / 2.0 / (s * 2)

            if mw > 0.001 and mh > 0.001:
                final_bboxes.append((class_indices[j], mcx, mcy, mw, mh))

    return mosaic_img, final_bboxes


def create_yolo_dataset_zip(dataset_uuid, frames_data, all_labels, eval_percent, test_percent, augment_pipeline=None,
                            mosaic_options=None):
    dataset_dir = get_dataset_dir(dataset_uuid)
    if os.path.exists(dataset_dir): shutil.rmtree(dataset_dir)
    img_train_dir = os.path.join(dataset_dir, 'images', 'train')
    lbl_train_dir = os.path.join(dataset_dir, 'labels', 'train')
    img_val_dir = os.path.join(dataset_dir, 'images', 'val')
    lbl_val_dir = os.path.join(dataset_dir, 'labels', 'val')
    img_test_dir = os.path.join(dataset_dir, 'images', 'test')
    lbl_test_dir = os.path.join(dataset_dir, 'labels', 'test')
    os.makedirs(img_train_dir);
    os.makedirs(lbl_train_dir)
    os.makedirs(img_val_dir)
    os.makedirs(lbl_val_dir)
    os.makedirs(img_test_dir)
    os.makedirs(lbl_test_dir)

    class_map = {name: i for i, name in enumerate(all_labels)}
    random.shuffle(frames_data)
    total_count = len(frames_data)
    val_count = int(total_count * eval_percent / 100.0)
    test_count = int(total_count * test_percent / 100.0)
    val_data = frames_data[:val_count]
    test_data = frames_data[val_count:val_count + test_count]
    train_data = frames_data[val_count + test_count:]

    dataset_parts = [(train_data, img_train_dir, lbl_train_dir), (val_data, img_val_dir, lbl_val_dir),
                     (test_data, img_test_dir, lbl_test_dir)]

    from collections import deque
    for part_data, target_img_dir, target_lbl_dir in dataset_parts:
        is_training_set = (target_img_dir == img_train_dir)
        part_deque = deque(part_data)

        while part_deque:
            use_mosaic = is_training_set and mosaic_options and mosaic_options.get('enabled') and random.random() < mosaic_options.get('p', 0) and len(part_deque) >= 1

            if use_mosaic:
                if len(part_deque) >= 4:
                    indices = sorted(random.sample(range(len(part_deque)), 4), reverse=True)
                    mosaic_infos = [part_deque[idx] for idx in indices]
                    for idx in indices:
                        del part_deque[idx]
                else:
                    mosaic_infos = [random.choice(part_deque) for _ in range(4)]
                    part_deque.clear()
                base_filename = f"mosaic_{mosaic_infos[0]['video_uuid']}_{mosaic_infos[0]['frame_number']}"
                image_aug, bboxes_aug_yolo = create_mosaic_image(mosaic_infos, class_map)
                final_image_bgr = image_aug
            else:
                frame_info = part_deque.popleft()
                is_augmented = frame_info.get("type") == "augmented"

                if is_augmented:
                    base_filename = frame_info["augmented_id"]
                else:
                    base_filename = f"{frame_info['video_uuid']}_{frame_info['frame_number']:05d}"

                src_img_path = ensure_frame_image(frame_info['video_uuid'], frame_info['frame_number'])
                if not os.path.exists(src_img_path): continue

                image = cv2.imread(src_img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                yolo_bboxes, class_indices = get_yolo_bboxes(frame_info['bboxes_text'], frame_info['width'],
                                                             frame_info['height'], class_map)

                if not yolo_bboxes: continue

                if is_augmented and augment_pipeline:
                    try:
                        transformed = augment_pipeline(image=image, bboxes=yolo_bboxes, class_labels=class_indices)
                    except ValueError as e:
                        logging.error(f"--- DEBUG INFO ---")
                        logging.error(f"Albumentations failed for source file: {src_img_path}")
                        logging.error(f"Image shape passed to augment: {image.shape}")
                        logging.error(f"Problematic YOLO bboxes passed to augment: {yolo_bboxes}")
                        logging.error(f"--- END DEBUG INFO ---")
                        raise e

                    image_aug_rgb = transformed['image']
                    bboxes_aug_yolo_tuples = transformed['bboxes']
                    labels_aug_indices = transformed['class_labels']
                    bboxes_aug_yolo = [(labels_aug_indices[i], *box) for i, box in enumerate(bboxes_aug_yolo_tuples)]
                else:
                    image_aug_rgb = image
                    bboxes_aug_yolo = [(class_indices[i], *box) for i, box in enumerate(yolo_bboxes)]

                final_image_bgr = cv2.cvtColor(image_aug_rgb, cv2.COLOR_RGB2BGR)

            cv2.imwrite(os.path.join(target_img_dir, base_filename + '.jpg'), final_image_bgr)
            yolo_content_lines = [f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for class_id, x, y, w, h in
                                  bboxes_aug_yolo]
            with open(os.path.join(target_lbl_dir, base_filename + '.txt'), 'w', encoding='utf-8') as f:
                f.write("\n".join(yolo_content_lines))

    yaml_content = {'path': f"../datasets/{dataset_uuid}", 'train': 'images/train', 'val': 'images/val',
                    'test': 'images/test', 'nc': len(all_labels), 'names': all_labels}
    with open(os.path.join(dataset_dir, 'data.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, sort_keys=False)
    zip_path = get_dataset_zip_path(dataset_uuid)
    try:
        shutil.make_archive(os.path.join(config.STORAGE_DIR, 'datasets', dataset_uuid), 'zip', dataset_dir)
    finally:
        if os.path.isdir(dataset_dir):
            shutil.rmtree(dataset_dir, ignore_errors=True)
    return zip_path


def delete_dataset_files(dataset_uuid):
    dataset_dir = get_dataset_dir(dataset_uuid)
    zip_path = get_dataset_zip_path(dataset_uuid)
    if os.path.isdir(dataset_dir): shutil.rmtree(dataset_dir)
    if os.path.exists(zip_path): os.remove(zip_path)


def get_model_path(model_uuid, ext=None):
    safe_uuid = validate_safe_id(model_uuid, 'model_uuid')
    models_dir = os.path.join(config.STORAGE_DIR, 'models')
    if ext is not None:
        norm_ext = str(ext).lower()
        if norm_ext and not norm_ext.startswith('.'):
            norm_ext = '.' + norm_ext
        if norm_ext not in ALLOWED_MODEL_EXTS:
            raise ValueError(f"Unsupported model file extension: {norm_ext!r}. Allowed: {sorted(ALLOWED_MODEL_EXTS)}")
        return safe_join(models_dir, f"{safe_uuid}{norm_ext}")
    for candidate_ext in ['.tflite', '.pt', '.pth', '.onnx', '.engine', '.safetensors', '.bin', '.weights']:
        path = safe_join(models_dir, f"{safe_uuid}{candidate_ext}")
        if os.path.exists(path):
            return path
    return safe_join(models_dir, f"{safe_uuid}.tflite")


def get_label_file_path(model_uuid):
    safe_uuid = validate_safe_id(model_uuid, 'model_uuid')
    return safe_join(os.path.join(config.STORAGE_DIR, 'models'), f"{safe_uuid}.txt")


def save_imported_model(file_storage_obj, model_uuid):
    safe_uuid = validate_safe_id(model_uuid, 'model_uuid')
    ext = os.path.splitext(file_storage_obj.filename or '')[1].lower()
    if not ext:
        ext = '.tflite'
    if ext not in ALLOWED_MODEL_EXTS:
        raise ValueError(f"Unsupported model file extension: {ext!r}. Allowed: {sorted(ALLOWED_MODEL_EXTS)}")
    models_dir = os.path.join(config.STORAGE_DIR, 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_path = safe_join(models_dir, f"{safe_uuid}{ext}")
    file_storage_obj.save(model_path)
    return model_path


def save_imported_label_file(file_storage_obj, model_uuid):
    label_path = get_label_file_path(model_uuid)
    file_storage_obj.save(label_path)
    return label_path


def delete_model_file(model_uuid):
    safe_uuid = validate_safe_id(model_uuid, 'model_uuid')
    models_dir = os.path.join(config.STORAGE_DIR, 'models')
    for ext in ['.tflite', '.pt', '.pth', '.onnx', '.engine', '.safetensors', '.bin', '.weights']:
        path = safe_join(models_dir, f"{safe_uuid}{ext}")
        if os.path.exists(path):
            os.remove(path)


def delete_label_file(model_uuid):
    label_path = get_label_file_path(model_uuid)
    if os.path.exists(label_path): os.remove(label_path)


def delete_model_files(model_uuid):
    delete_model_file(model_uuid)
    delete_label_file(model_uuid)
