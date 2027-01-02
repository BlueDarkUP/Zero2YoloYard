import shutil
import sys
import os

# 彻底避免 Windows 下 PyTorch + TensorFlow / scikit-learn OpenMP 运行时冲突导致的 0xC0000005 崩溃
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import functools
import flask
from flask import Response, request, jsonify, render_template, send_from_directory, send_file, session, redirect, url_for, g
import os
import time
import json
import math
import threading
import uuid
import logging
import cv2
import numpy as np
import base64
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional
from skimage import io as skio
import itertools
import random
import torch
import torch.nn.functional as F
import atexit
import settings_manager
import config
import auth_tokens
import database
import file_storage
import background_tasks
import ai_models
from prediction_validation import is_valid_obb_dict, skipped_of
import local_model_manager
import video_index
from annotation_model import (
    AnnotationData, AnnotationObject, normalize_attribute_schema,
    DEFAULT_ATTRIBUTE_SCHEMA, ellipse_to_polygon, polyline_length,
    parse_strict_expected_version, is_valid_class_label,
)


def _warning_fields(res):
    """Pick warning fields out of a database result for the JSON response,
    so class auto-registration / blocked registration is never silent."""
    if not isinstance(res, dict):
        return {}
    return {k: res[k] for k in ('warnings', 'newly_registered_classes', 'skipped_unregistered_classes', 'skipped_degenerate') if res.get(k)}


def _stored_frame_object(video_uuid, frame_number, object_id):
    """Stored object dict for (frame, id), plus a parse-failure warning.

    Returns (object_or_None, warning_or_None).  A corrupt stored frame
    is reported instead of being indistinguishable from a missing one."""
    try:
        row = database.get_frame_row(video_uuid, int(frame_number))
    except Exception:
        return None, None
    if not row or not (row.get('annotations_json') or '').strip():
        return None, None
    try:
        ann = AnnotationData.from_json(row['annotations_json'])
    except Exception as exc:
        return None, (f"Frame #{frame_number}: stored annotations could "
                      f"not be parsed ({exc}); the stored endpoint shape "
                      "could not be used for interpolation.")
    for obj in ann.objects:
        if obj.id == object_id:
            return obj.to_dict(), None
    return None, None


def _safe_stored_bbox(stored):
    try:
        return AnnotationObject.from_dict(dict(stored)).get_bbox()
    except Exception:
        return None


def _object_has_geometry(obj):
    if not isinstance(obj, dict):
        return False
    if obj.get('type') in ('mask', 'tag'):
        return True
    bbox = obj.get('bbox')
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return True
    return any(obj.get(key) for key in (
        'points', 'polygon', 'keypoints', 'ellipse', 'cuboid', 'obb'))


def _frame_object_dicts(video_uuid, frame_number):
    """(object dicts, error_message) for one stored frame."""
    row = database.get_frame_row(video_uuid, int(frame_number))
    if not row:
        return [], f'Frame {frame_number} is missing pose data'
    raw = row.get('annotations_json')
    if not raw or not str(raw).strip():
        return [], 'Start or end frame is missing pose data'
    try:
        ann = AnnotationData.from_json(raw)
    except Exception as exc:
        return [], (f'Frame {frame_number} annotations could not be '
                    f'parsed: {exc}')
    return [obj.to_dict() for obj in ann.objects], None


def _resolve_frame_expected_version(data: dict, video_uuid: str, frame_number: int, item: dict = None) -> int:
    """Resolve and strictly validate expected_version for single or batch frame RMW routes."""
    if item and 'expected_version' in item and item['expected_version'] is not None:
        return parse_strict_expected_version(item['expected_version'], required=True)
    exp_map = data.get('expected_versions')
    if isinstance(exp_map, dict):
        key_pair = f"{video_uuid}:{frame_number}"
        if key_pair in exp_map:
            return parse_strict_expected_version(exp_map[key_pair], required=True)
        if str(frame_number) in exp_map:
            return parse_strict_expected_version(exp_map[str(frame_number)], required=True)
    raw = data.get('expected_version')
    if raw is None:
        raw = data.get('version')
    return parse_strict_expected_version(raw, required=True)


def _require_version_info(data: dict) -> None:
    """A no-op RMW call (no gap / no intermediate frames) must still carry
    version info, otherwise it is indistinguishable from a fake success."""
    exp_map = data.get('expected_versions')
    if isinstance(exp_map, dict) and exp_map:
        for v in exp_map.values():
            parse_strict_expected_version(v, required=True)
        return
    raw = data.get('expected_version')
    if raw is None:
        raw = data.get('version')
    parse_strict_expected_version(raw, required=True)
from bbox_writer import validate_bboxes_text, convert_text_to_rects_and_labels, extract_labels
from dataset_health import evaluate_dataset_health
from concurrent.futures import ThreadPoolExecutor
from colorama import Fore, Style, init
import webview
from threading import Thread
import multiprocessing


class ColoredFormatter(logging.Formatter):
    COLORS = {
        'TIMESTAMP': Fore.WHITE + Style.DIM,
        'THREAD': Fore.CYAN,
        'LEVEL_DEFAULT': Fore.WHITE,
        'MESSAGE_DEFAULT': Fore.WHITE + Style.NORMAL,

        logging.DEBUG: {'level': Fore.MAGENTA, 'message': Fore.MAGENTA},
        logging.INFO: {'level': Fore.GREEN + Style.BRIGHT, 'message': Fore.WHITE},
        logging.WARNING: {'level': Fore.YELLOW + Style.BRIGHT, 'message': Fore.YELLOW},
        logging.ERROR: {'level': Fore.RED + Style.BRIGHT, 'message': Fore.RED},
        logging.CRITICAL: {'level': Fore.RED + Style.BRIGHT, 'message': Fore.RED + Style.BRIGHT},
    }

    def __init__(self, fmt=None, datefmt=None, style='%'):
        super().__init__(fmt, datefmt, style)

    def format(self, record):
        level_colors = self.COLORS.get(record.levelno, {
            'level': self.COLORS['LEVEL_DEFAULT'],
            'message': self.COLORS['MESSAGE_DEFAULT']
        })

        asctime = self.formatTime(record, self.datefmt)
        colored_asctime = f"{self.COLORS['TIMESTAMP']}{asctime}{Style.RESET_ALL}"

        colored_levelname = f"{level_colors['level']}{record.levelname:<8}{Style.RESET_ALL}"

        colored_threadname = f"{self.COLORS['THREAD']}[{record.threadName}]{Style.RESET_ALL}"

        message = record.getMessage()
        colored_message = f"{level_colors['message']}{message}{Style.RESET_ALL}"

        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            colored_message += f"\n{level_colors['message']}{exc_text}{Style.RESET_ALL}"
        return f"{colored_asctime} - {colored_levelname} - {colored_threadname} - {colored_message}"


try:
    import yaml
except ImportError:
    logging.error("PyYAML is not installed! Dataset export will fail. Please run 'pip install pyyaml'.")
    yaml = None

initial_settings = settings_manager.load_settings()
max_workers_setting = initial_settings.get('max_workers', 8)

if str(max_workers_setting).lower() == 'auto':
    try:
        max_workers_setting = multiprocessing.cpu_count()
    except NotImplementedError:
        max_workers_setting = 8
else:
    max_workers_setting = int(max_workers_setting)

if getattr(sys, 'frozen', False):
    _res_dir = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    app = flask.Flask(
        __name__,
        template_folder=os.path.join(_res_dir, 'templates'),
        static_folder=os.path.join(_res_dir, 'static')
    )
else:
    app = flask.Flask(__name__)
app.secret_key = auth_tokens.get_secret_key(config.STORAGE_DIR)
APP_BOOT_ID = uuid.uuid4().hex
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(threadName)s - %(message)s')


# ==================== RBAC & AUTHENTICATION INFRASTRUCTURE ====================

_ALLOWED_MEDIA_PREFIXES = ('frames/', 'videos/', 'pointclouds/', 'datasets/')
_BLOCKED_MEDIA_PARTS = {'.agent_session.json', '.secret_key', '.revoked_tokens.json', 'backups'}
_ALLOWED_MEDIA_EXTS = {
    '.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif',
    '.mp4', '.webm', '.mov',
    '.pcd', '.ply', '.bin', '.las', '.laz', '.xyz',
    '.zip',
}
_ATTACHMENT_MEDIA_EXTS = {'.zip', '.pcd', '.ply', '.bin', '.las', '.laz', '.xyz'}
_ADMIN_ONLY_EXACT = {
    '/api/settings', '/api/settings/reset', '/api/settings/export', '/api/settings/import',
    '/api/complete_setup', '/api/clear_cache', '/api/cleanup',
    '/deleteVideo', '/deleteDataset', '/deleteModel', '/importModel',
    '/api/import_annotations', '/api/import_jobs',
    '/deleteTask', '/createTask', '/cancelTask',
    '/api/backup/create', '/api/backup/inspect', '/api/backup/upload_restore',
    '/api/backups', '/api/users', '/api/models/delete',
    '/addClass', '/deleteClass', '/api/setClassSam3Prompt', '/api/saveClassKeypointSchema',
}
_ADMIN_ONLY_PREFIXES = (
    '/api/settings/', '/api/backup/', '/api/users/', '/api/import_jobs/',
)
_MUST_CHANGE_PW_ALLOWED = {
    '/login', '/api/auth/login', '/api/auth/logout', '/api/auth/me', '/api/auth/change_password',
}
_STATE_CHANGING_METHODS = {'POST', 'PUT', 'PATCH', 'DELETE'}


def get_current_user():
    """
    Resolves authenticated user from session or signed Bearer Authorization token.
    Supports optional Z2Y_LOCAL_NO_AUTH=1 override for local loopback desktop usage only.
    """
    # 1. Flask session
    if 'user' in session:
        u = database.get_user_by_username(session['user'].get('username', ''))
        if u and u.get('is_active', 1):
            return u
        session.pop('user', None)

    # 2. Authorization header (Bearer <signed-token>)
    auth = request.headers.get('Authorization', '')
    if auth.startswith('Bearer '):
        token = auth[7:].strip()
        u = auth_tokens.verify_auth_token(
            token,
            config.STORAGE_DIR,
            database.get_user_with_hash_by_username,
        )
        if u and u.get('is_active', 1):
            return u
        # Explicit invalid bearer token MUST fail rather than falling back
        return None

    # 3. Explicit local desktop no-auth mode (off by default)
    if auth_tokens.is_local_no_auth_enabled():
        remote = request.remote_addr
        if remote in ('127.0.0.1', '::1', None):
            u = database.get_user_by_username('admin')
            if u and u.get('is_active', 1):
                return u

    return None


@app.before_request
def enforce_global_auth():
    path = request.path or '/'

    # CSRF Origin/Referer protection on state-changing requests (including Origin: null)
    if request.method in _STATE_CHANGING_METHODS:
        from urllib.parse import urlparse
        origin = request.headers.get('Origin')
        referer = request.headers.get('Referer')
        req_host = (request.host or '').strip().lower()
        if origin is not None:
            o_val = origin.strip()
            if not o_val or o_val.lower() == 'null':
                return jsonify({'success': False, 'message': 'Cross-origin request blocked (CSRF protection).'}), 403
            src_host = (urlparse(o_val).netloc or '').strip().lower()
            if not src_host or (req_host and src_host != req_host):
                return jsonify({'success': False, 'message': 'Cross-origin request blocked (CSRF protection).'}), 403
        elif referer is not None:
            r_val = referer.strip()
            if r_val:
                src_host = (urlparse(r_val).netloc or '').strip().lower()
                if not src_host or (req_host and src_host != req_host):
                    return jsonify({'success': False, 'message': 'Cross-origin request blocked (CSRF protection).'}), 403

    # Always-public auth & static routes
    if path in ('/login', '/api/auth/login', '/api/auth/logout', '/api/auth/me', '/favicon.ico'):
        return None
    if path.startswith('/static/'):
        return None

    # Setup wizard allowed only before initial setup is completed
    if path in ('/setup', '/api/complete_setup', '/api/detect_hardware'):
        try:
            if not settings_manager.load_settings().get('initial_setup_done', False):
                return None
        except Exception:
            return None

    # /api/agent/execute performs its own auth check for z2yy_login / public tools
    if path == '/api/agent/execute':
        payload = request.get_json(force=False, silent=True) or {}
        if isinstance(payload, dict) and payload.get('tool') in ('z2yy_login', 'z2yy_logout', 'z2yy_get_current_user', 'z2yy_list_tools'):
            return None

    user = get_current_user()
    if not user:
        if request.is_json or path.startswith('/api/') or path.startswith('/media/') or request.method != 'GET':
            return jsonify({'success': False, 'message': 'Authentication required. Please log in.'}), 401
        return redirect(url_for('login_view', next=path))

    g.user = user

    # Enforce mandatory password change before any non-auth action
    if user.get('must_change_password') and path not in _MUST_CHANGE_PW_ALLOWED:
        if request.is_json or path.startswith('/api/') or path.startswith('/media/') or request.method != 'GET':
            return jsonify({
                'success': False,
                'must_change_password': True,
                'message': 'Password change required before accessing this resource.'
            }), 403
        return redirect(url_for('login_view', must_change_password=1))

    # Admin RBAC wall for privileged/destructive routes
    is_admin_route = (
        path in _ADMIN_ONLY_EXACT
        or any(path.startswith(pref) for pref in _ADMIN_ONLY_PREFIXES)
        or (path.startswith('/api/videos/') and path.endswith('/rebuild_index'))
        or (path == '/api/classes/attributes' and request.method in _STATE_CHANGING_METHODS)
    )
    if is_admin_route and user.get('role') != 'admin':
        return jsonify({'success': False, 'message': 'Access forbidden. Admin privileges required.'}), 403

    return None


def login_required(f):
    @functools.wraps(f)
    def decorated_function(*args, **kwargs):
        user = get_current_user()
        if not user:
            if request.is_json or request.path.startswith('/api/'):
                return jsonify({'success': False, 'message': 'Authentication required. Please log in.'}), 401
            return redirect(url_for('login_view', next=request.url))
        g.user = user
        return f(*args, **kwargs)
    return decorated_function


def roles_required(*roles):
    def decorator(f):
        @functools.wraps(f)
        def decorated_function(*args, **kwargs):
            user = get_current_user()
            if not user:
                if request.is_json or request.path.startswith('/api/'):
                    return jsonify({'success': False, 'message': 'Authentication required. Please log in.'}), 401
                return redirect(url_for('login_view', next=request.url))
            if user.get('role') not in roles and user.get('role') != 'admin':
                msg = f'Access forbidden. Required role: {", ".join(roles)}.'
                if request.is_json or request.path.startswith('/api/'):
                    return jsonify({'success': False, 'message': msg}), 403
                return render_template('error.html', code=403, title='Forbidden', message=msg), 403
            g.user = user
            return f(*args, **kwargs)
        return decorated_function
    return decorator


@app.context_processor
def inject_user_context():
    user = get_current_user()
    return {'current_user': user}


def _wants_json_error():
    return request.path.startswith('/api/') or request.path.startswith('/media/') or 'application/json' in (request.headers.get('Accept') or '')


@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(500)
def handle_http_error(error):
    code = getattr(error, 'code', 500) or 500
    titles = {403: 'Forbidden', 404: 'Not Found', 500: 'Server Error'}
    messages = {
        403: 'You do not have permission to access this page.',
        404: 'The requested page or resource could not be found.',
        500: 'An unexpected server error occurred. Please retry; if it persists, check the server log.',
    }
    message = str(getattr(error, 'description', '') or messages.get(code, 'Request failed.'))[:240]
    if code == 500 and (not message or message.startswith('The server encountered')):
        message = messages[500]
    if _wants_json_error():
        return jsonify({'success': False, 'error': titles.get(code, 'Error'), 'message': message}), code
    return render_template('error.html', code=code, title=titles.get(code, 'Error'), message=message), code


with app.app_context():
    try:
        database.init_db()
        file_storage.init_storage()
    except Exception as _startup_err:
        logging.critical(f"数据库初始化或迁移失败，应用无法安全启动：{_startup_err}", exc_info=True)
        raise SystemExit(1) from _startup_err


def validate_description(desc, existing_descriptions):
    if not desc or not (1 <= len(desc) <= config.MAX_DESCRIPTION_LENGTH):
        return False, "Description must be between 1 and 30 characters."
    if desc in existing_descriptions:
        return False, "Description is a duplicate."
    return True, ""


def sanitize_dict(d):
    return d


def string_to_color_bgr(s):
    hash_val = 0
    for char in s:
        hash_val = ord(char) + ((hash_val << 5) - hash_val)
    hue = hash_val % 180
    color_hsv = np.uint8([[[hue, 200, 200]]])
    color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
    return tuple(map(int, color_bgr))


def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = float(boxAArea + boxBArea - interArea)
    if union <= 0:
        return 0.0

    iou = interArea / union
    return iou


def generate_mosaic_previews(sample_pool, selected_video_uuid, selected_frame_number):
    all_labels = database.get_all_class_labels(video_uuid=selected_video_uuid)
    class_map = {name: i for i, name in enumerate(all_labels)}

    image_infos = []

    def get_info_for_frame(vid_uuid, frame_num):
        video_info = database.get_video_entity(vid_uuid)
        if not video_info:
            return None
        frame_bboxes = database.get_frame_bboxes(vid_uuid, frame_num)
        bboxes_text = frame_bboxes.get('bboxes_text') if frame_bboxes else None
        annotations_json = database.get_frame_annotations(vid_uuid, frame_num)

        has_labels = False
        if bboxes_text and bboxes_text.strip():
            has_labels = True
        elif annotations_json and isinstance(annotations_json, dict):
            objs = annotations_json.get('objects', [])
            if any(isinstance(obj, dict) and obj.get('label') in class_map for obj in objs):
                has_labels = True
        elif annotations_json and hasattr(annotations_json, 'objects'):
            if any(getattr(obj, 'label', None) in class_map for obj in getattr(annotations_json, 'objects', [])):
                has_labels = True

        if has_labels:
            return {
                "video_uuid": vid_uuid,
                "frame_number": frame_num,
                "bboxes_text": bboxes_text,
                "annotations_json": annotations_json,
                "width": video_info['width'],
                "height": video_info['height']
            }
        return None

    seen_keys = set()
    if sample_pool and isinstance(sample_pool, list):
        for sample in sample_pool:
            if isinstance(sample, dict):
                v_uuid = sample.get('video_uuid')
                f_num = sample.get('frame_number')
                if v_uuid and f_num is not None:
                    key = (v_uuid, f_num)
                    if key not in seen_keys:
                        info = get_info_for_frame(v_uuid, f_num)
                        if info:
                            image_infos.append(info)
                            seen_keys.add(key)

    selected_image_info = None
    if selected_video_uuid and selected_frame_number is not None:
        selected_image_info = get_info_for_frame(selected_video_uuid, selected_frame_number)
        if selected_image_info and (selected_video_uuid, selected_frame_number) not in seen_keys:
            image_infos.append(selected_image_info)
            seen_keys.add((selected_video_uuid, selected_frame_number))

    if not image_infos:
        if selected_video_uuid:
            ann_frames = database.get_annotated_video_frames(selected_video_uuid)
            for f in ann_frames:
                key = (f['video_uuid'], f['frame_number'])
                if key not in seen_keys:
                    info = get_info_for_frame(f['video_uuid'], f['frame_number'])
                    if info:
                        image_infos.append(info)
                        seen_keys.add(key)
                        if len(image_infos) >= 10:
                            break

        if not image_infos:
            for v in database.get_all_video_list():
                ann_frames = database.get_annotated_video_frames(v['video_uuid'])
                for f in ann_frames:
                    key = (f['video_uuid'], f['frame_number'])
                    if key not in seen_keys:
                        info = get_info_for_frame(f['video_uuid'], f['frame_number'])
                        if info:
                            image_infos.append(info)
                            seen_keys.add(key)
                            if len(image_infos) >= 10:
                                break
                if len(image_infos) >= 10:
                    break

    if not image_infos:
        return None, 'No labeled images found in dataset to generate mosaic preview.'

    previews = []
    for _ in range(6):
        if selected_image_info:
            mosaic_set = [selected_image_info]
            other_candidates = [info for info in image_infos if (info['video_uuid'], info['frame_number']) != (selected_image_info['video_uuid'], selected_image_info['frame_number'])]
            if not other_candidates:
                other_candidates = image_infos
            mosaic_set.extend(random.choices(other_candidates, k=3))
        else:
            mosaic_set = random.choices(image_infos, k=4)

        random.shuffle(mosaic_set)
        mosaic_img, final_bboxes = file_storage.create_mosaic_image(mosaic_set, class_map)

        h, w, _ = mosaic_img.shape
        vis_image = mosaic_img.copy()
        for bbox_data in final_bboxes:
            class_index, x_center, y_center, width_norm, height_norm = bbox_data
            if 0 <= class_index < len(all_labels):
                class_name = all_labels[class_index]
                color = string_to_color_bgr(class_name)

                x1 = int((x_center - width_norm / 2) * w)
                y1 = int((y_center - height_norm / 2) * h)
                x2 = int((x_center + width_norm / 2) * w)
                y2 = int((y_center + height_norm / 2) * h)
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

        _, buffer = cv2.imencode('.jpg', vis_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        previews.append(f"data:image/jpeg;base64,{img_base64}")

    return previews, None


@app.route('/')
def index():
    settings = settings_manager.load_settings()
    if not settings.get('initial_setup_done', False):
        return flask.redirect(flask.url_for('setup_wizard'))

    return render_template('root.html',
                           limit_data=config.get_limit_data_for_render_template(),
                           tracker_fns=config.TRACKER_FNS,
                           server_boot_id=APP_BOOT_ID)


@app.route('/setup')
def setup_wizard():
    return render_template('setup.html')


@app.route('/api/detect_hardware', methods=['GET'])
def detect_hardware():
    cpu_cores = os.cpu_count() or 4
    ram_gb = 0
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        pass

    has_cuda = torch.cuda.is_available()
    gpu_name = "None"
    vram_gb = 0
    gpu_devices = []

    if has_cuda:
        try:
            device_count = torch.cuda.device_count()
            for i in range(device_count):
                dev_name = torch.cuda.get_device_name(i)
                dev_vram = round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3), 1)
                gpu_devices.append({
                    "id": f"cuda:{i}",
                    "name": f"cuda:{i} - {dev_name} ({dev_vram} GB)",
                    "vram_gb": dev_vram
                })
            gpu_name = gpu_devices[0]["name"] if gpu_devices else torch.cuda.get_device_name(0)
            vram_gb = gpu_devices[0]["vram_gb"] if gpu_devices else round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
        except Exception as e:
            logging.warning(f"Error enumerating CUDA devices: {e}")

    # 探测磁盘可用空间
    disk_total_gb = 0
    disk_free_gb = 0
    try:
        storage_path = config.STORAGE_DIR if os.path.exists(config.STORAGE_DIR) else config.BASE_DIR
        disk_usage = shutil.disk_usage(storage_path)
        disk_total_gb = round(disk_usage.total / (1024 ** 3), 1)
        disk_free_gb = round(disk_usage.free / (1024 ** 3), 1)
    except Exception as e:
        logging.warning(f"Error checking disk usage: {e}")

    tier = "low"
    if has_cuda:
        if vram_gb >= 11:
            tier = "pro"
        elif vram_gb >= 6:
            tier = "high"
        elif vram_gb >= 3.5:
            tier = "mid"

    return jsonify({
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "gpu_devices": gpu_devices,
        "disk_total_gb": disk_total_gb,
        "disk_free_gb": disk_free_gb,
        "tier": tier
    })


@app.route('/api/complete_setup', methods=['POST'])
def complete_setup():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    data, dropped_null = settings_manager.strip_null_known_keys(data)
    _err = settings_manager.validate_settings_delta({**data, 'initial_setup_done': True})
    if _err:
        return jsonify({'success': False, 'message': _err}), 400
    ok, _old, _new = settings_manager.update_settings({**data, 'initial_setup_done': True})

    if ok:
        settings_manager.update_device()
        logging.info("配置完成，正在后台唤醒 AI 模型引擎...")
        threading.Thread(target=ai_models.startup_ai_models, name="Delayed-AI-Startup").start()
        resp = {"success": True}
        if dropped_null:
            resp['dropped_settings_keys'] = dropped_null
            resp['warnings'] = [
                'Ignored empty (null) value(s), keeping current setting(s) '
                'for: ' + ', '.join(dropped_null) + '.']
        return jsonify(resp)
    else:
        return jsonify({"success": False, "message": "Failed to save settings."}), 500

@app.route('/labelVideo')
def label_video():
    task_uuid = request.args.get('task_uuid')
    video_uuid = request.args.get('video_uuid')

    if not task_uuid and video_uuid:
        tasks = database.get_tasks_for_video(video_uuid)
        if tasks:
            # Quick entry: prefer a task assigned to me over silently
            # entering the newest task (possibly someone else's slice).
            _me = get_current_user()
            current_username = (_me or {}).get('username', '')
            mine = [t for t in tasks if t.get('assigned_to') == current_username]
            task_uuid = (mine[0] if mine else tasks[0])['task_uuid']
        else:
            video = database.get_video_entity(video_uuid)
            if video:
                task_uuid = database.create_annotation_task(
                    video_uuid, "admin", video['description'], 0, max(0, (video.get('frame_count') or 1) - 1)
                )

    if not task_uuid:
        return "Task UUID is required.", 400

    task_entity = database.get_task_entity(task_uuid)
    if not task_entity:
        return "Annotation task not found.", 404

    if task_entity['status'] == 'PENDING':
        database.update_task_status(task_uuid, 'IN_PROGRESS')
        task_entity = database.get_task_entity(task_uuid)

    video_entity = database.get_video_entity(task_entity['video_uuid'])
    if not video_entity:
        return "Associated video not found.", 404

    first_frame_url = f"/api/frame/{video_entity['video_uuid']}/{task_entity['start_frame']}.jpg"
    settings = settings_manager.load_settings()

    return render_template('labelVideo.html',
                           task_entity=sanitize_dict(task_entity),
                           video_entity=sanitize_dict(video_entity),
                           first_frame_url=first_frame_url,
                           settings=settings,
                           limit_data=config.get_limit_data_for_render_template(),
                           is_sam_enabled=settings.get('enable_sam_model', True),
                           is_feature_extractor_enabled=settings.get('enable_feature_extractor', True),
                           is_cls_enabled=settings.get('enable_cls_model', True),
                           is_pose_enabled=settings.get('enable_pose_model', True))


@app.route('/media/<path:path>')
def send_media(path):
    if not path or '\x00' in path or '\\' in path or path.startswith('/'):
        return "Forbidden", 403
    normalized = path.strip()
    parts = normalized.split('/')
    if '..' in parts or any(part in _BLOCKED_MEDIA_PARTS for part in parts):
        return "Forbidden", 403
    if not normalized.startswith(_ALLOWED_MEDIA_PREFIXES):
        return "Forbidden", 403
    ext = os.path.splitext(normalized)[1].lower()
    if ext not in _ALLOWED_MEDIA_EXTS:
        return "Forbidden", 403
    try:
        full_path = file_storage.safe_join(config.STORAGE_DIR, *parts)
    except ValueError:
        return "Forbidden", 403
    real_root = os.path.realpath(config.STORAGE_DIR)
    real_full = os.path.realpath(full_path)
    if os.path.commonpath([real_root, real_full]) != real_root:
        return "Forbidden", 403
    # Mode before file for indexed videos: frames/<uuid>/frame_N.jpg
    # is a derived cache there, and a file left over from a previous
    # video/index (rebuild, overwrite restore) must never be served
    # as current pixels.  In-range frames decode from the GOP index;
    # appended imported frames (>= frame_count) and frames-mode
    # media are source files and fall through to send_file below.
    if normalized.startswith('frames/') and len(parts) == 3:
        import re
        match = re.match(r'frame_(\d+)\.jpg$', parts[2])
        if match:
            video_uuid = parts[1]
            frame_number = int(match.group(1))
            try:
                file_storage.validate_safe_id(video_uuid, 'video_uuid')
                video = database.get_video_entity(video_uuid)
            except Exception:
                video = None
            if video and video.get('storage_mode') == 'video':
                frame_count = video.get('frame_count')
                if frame_count is None or frame_number < int(frame_count):
                    etag = f'"{video_uuid}-{frame_number}-{video.get("indexed_at_ms") or 0}"'
                    if request.headers.get('If-None-Match') == etag:
                        return Response(status=304)
                    try:
                        data = video_index.get_video_index_service().get_frame_jpeg(
                            video_uuid, frame_number)
                    except Exception as exc:
                        logging.debug(f"On-demand frame decode failed for {path}: {exc}")
                        return "Media not found", 404
                    return Response(data, mimetype='image/jpeg', headers={
                        'Cache-Control': 'private, max-age=3600',
                        'ETag': etag,
                        'X-Content-Type-Options': 'nosniff',
                        'Content-Security-Policy': "default-src 'none'; sandbox",
                    })
    if not os.path.exists(real_full):
        return "Media not found", 404
    if os.path.islink(os.path.join(config.STORAGE_DIR, *parts)):
        # Double-check symlink destination stays within STORAGE_DIR
        if os.path.commonpath([real_root, os.path.realpath(os.path.join(config.STORAGE_DIR, *parts))]) != real_root:
            return "Forbidden", 403
    resp = send_file(real_full, as_attachment=(ext in _ATTACHMENT_MEDIA_EXTS))
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['Content-Security-Policy'] = "default-src 'none'; sandbox"
    return resp


@app.route('/api/frame/<video_uuid>/<int:frame_number>.jpg', methods=['GET'])
def api_video_frame(video_uuid, frame_number):
    """Serve a single frame for either extracted or indexed videos."""
    video = database.get_video_entity(video_uuid)
    if not video:
        return "Video not found", 404
    etag = f'"{video_uuid}-{frame_number}-{video.get("indexed_at_ms") or 0}"'
    if request.headers.get('If-None-Match') == etag:
        return Response(status=304)
    if (video.get('storage_mode') or 'frames') == 'video':
        try:
            data = video_index.get_video_index_service().get_frame_jpeg(video_uuid, frame_number)
        except Exception as exc:
            logging.warning(f"Failed to serve indexed frame {video_uuid}/{frame_number}: {exc}")
            return "Frame not available", 404
        return Response(data, mimetype='image/jpeg', headers={
            'Cache-Control': 'private, max-age=3600', 'ETag': etag,
            'X-Z2YY-Storage-Mode': 'video',
        })
    frame_path = file_storage.get_frame_path(video_uuid, frame_number)
    if not os.path.exists(frame_path):
        return "Frame not found", 404
    response = send_file(frame_path, mimetype='image/jpeg', conditional=True)
    response.headers['ETag'] = etag
    response.headers['X-Z2YY-Storage-Mode'] = 'frames'
    return response


@app.route('/api/videos/<video_uuid>/chunks/<int:chunk_index>', methods=['GET'])
def api_video_chunk(video_uuid, chunk_index):
    """Return a packed chunk (small binary bundle of JPEG frames)."""
    video = database.get_video_entity(video_uuid)
    if not video:
        return jsonify({'success': False, 'message': 'Video not found'}), 404
    try:
        data = video_index.get_video_index_service().get_chunk_bytes(video_uuid, chunk_index)
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 404
    etag = f'"{video_uuid}-chunk-{chunk_index}-{len(data)}"'
    if request.headers.get('If-None-Match') == etag:
        return Response(status=304)
    return Response(data, mimetype='application/octet-stream', headers={
        'Cache-Control': 'private, max-age=3600',
        'ETag': etag,
        'X-Z2YY-Chunk-Index': str(chunk_index),
        'X-Z2YY-Chunk-Bytes': str(len(data)),
        'X-Z2YY-Storage-Mode': video.get('storage_mode') or 'frames',
    })


@app.route('/api/videos/<video_uuid>/chunks/<int:chunk_index>/json', methods=['GET'])
def api_video_chunk_json(video_uuid, chunk_index):
    """Debug/inspection variant of the chunk endpoint (base64 frames)."""
    try:
        header, frames = video_index.get_video_index_service().get_chunk(video_uuid, chunk_index)
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 404
    import base64
    header = dict(header)
    header['success'] = True
    header['frames_b64'] = [base64.b64encode(f).decode('ascii') for f in frames]
    return jsonify(header)


@app.route('/api/videos/<video_uuid>/prefetch', methods=['POST'])
def api_video_prefetch(video_uuid):
    data = request.get_json(silent=True) or {}
    try:
        count = int(data.get('count', 32))
        start = int(data.get('start_frame', 0))
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid start_frame/count'}), 400
    try:
        result = video_index.get_video_index_service().warm_frames(video_uuid, start, count)
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 404
    result['success'] = True
    return jsonify(result)


@app.route('/api/videos/<video_uuid>/index', methods=['GET'])
def api_video_index_info(video_uuid):
    video = database.get_video_entity(video_uuid)
    if not video:
        return jsonify({'success': False, 'message': 'Video not found'}), 404
    db_index = database.get_video_index(video_uuid)
    info = {
        'success': True,
        'video_uuid': video_uuid,
        'storage_mode': video.get('storage_mode') or 'frames',
        'index_status': video.get('index_status'),
        'chunk_size': video.get('chunk_size') or 16,
        'db_index': db_index,
    }
    try:
        manifest = video_index.get_video_index_service().get_manifest(video_uuid, auto_build=False)
        info['index'] = manifest.summary()
        info['index']['chunk_count'] = video_index.get_video_index_service().chunk_count(video_uuid)
    except Exception as exc:
        info['index_error'] = str(exc)
    return jsonify(info)


@app.route('/api/videos/<video_uuid>/rebuild_index', methods=['POST'])
def api_video_rebuild_index(video_uuid):
    if not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found'}), 404
    try:
        summary = video_index.get_video_index_service().build_index(video_uuid, force=True)
        return jsonify({'success': True, 'index': summary})
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/videos/<video_uuid>/cache_stats', methods=['GET'])
def api_video_cache_stats(video_uuid):
    return jsonify({
        'success': True,
        **video_index.get_video_index_service().stats(video_uuid)
    })


@app.route('/api/frames/<video_uuid>/<int:frame_number>/pointcloud', methods=['POST', 'GET'])
def api_frame_pointcloud(video_uuid, frame_number):
    if not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found'}), 404
    if request.method == 'GET':
        path = database.get_frame_pointcloud_path(video_uuid, frame_number)
        if not path or not os.path.exists(path):
            return jsonify({'success': False, 'message': 'Point cloud not found'}), 404
        return send_file(path, as_attachment=False)
    upload = request.files.get('pointcloud') or request.files.get('file')
    if not upload:
        return jsonify({'success': False, 'message': 'No point cloud file provided'}), 400
    ext = os.path.splitext(upload.filename or '')[1].lower()
    if ext not in ('.pcd', '.ply', '.bin', '.xyz', '.las'):
        return jsonify({'success': False, 'message': f'Unsupported point cloud extension: {ext}'}), 400
    dest = file_storage.get_pointcloud_path(video_uuid, frame_number, ext)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    upload.save(dest)
    database.set_frame_pointcloud_path(video_uuid, frame_number, dest)
    return jsonify({'success': True, 'path': dest, 'frame_number': frame_number,
                    'size': os.path.getsize(dest)})



@app.route('/media/annotated_frame/<video_uuid>/<int:frame_number>.jpg')
def serve_annotated_frame(video_uuid, frame_number):
    try:
        # Always go through ensure: it checks storage mode before the
        # file, so a stale derived JPEG from a previous index/video
        # is re-decoded instead of annotated as current pixels.
        frame_path = file_storage.ensure_frame_image(video_uuid, frame_number)
        if not os.path.exists(frame_path):
            return "Frame not found", 404
        image = cv2.imread(frame_path)
        if image is None:
            return "Could not read frame image", 500

        frame_item = database.get_frame_row(video_uuid, frame_number)

        if frame_item:
            if frame_item.get('annotations_json') and frame_item['annotations_json'].strip():
                from annotation_model import AnnotationData
                ann_data = AnnotationData.from_json(frame_item['annotations_json'])
                for obj in ann_data.sorted_objects():
                    color = string_to_color_bgr(obj.label)
                    label = obj.label
                    if obj.occluded:
                        label = f"{label} (occluded)"
                    if obj.type == 'bbox' and obj.bbox:
                        x1, y1, x2, y2 = map(int, obj.bbox)
                        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    elif obj.type == 'polygon' and obj.polygon:
                        pts = np.array(obj.get_effective_polygon(), np.int32).reshape((-1, 1, 2))
                        cv2.polylines(image, [pts], isClosed=True, color=color, thickness=2)
                        overlay = image.copy()
                        cv2.fillPoly(overlay, [pts], color)
                        cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
                    elif obj.type == 'polyline' and obj.points:
                        pts = np.array(obj.points, np.int32).reshape((-1, 1, 2))
                        cv2.polylines(image, [pts], isClosed=False, color=color, thickness=3)
                    elif obj.type == 'points' and obj.points:
                        for pt in obj.points:
                            cv2.circle(image, (int(pt[0]), int(pt[1])), 4, color, -1)
                            cv2.circle(image, (int(pt[0]), int(pt[1])), 6, (255, 255, 255), 1)
                    elif obj.type == 'ellipse' and obj.ellipse:
                        cx, cy = int(obj.ellipse.get('cx', 0)), int(obj.ellipse.get('cy', 0))
                        rx, ry = int(obj.ellipse.get('rx', 0)), int(obj.ellipse.get('ry', 0))
                        angle = float(obj.ellipse.get('rotation', 0) or 0)
                        cv2.ellipse(image, (cx, cy), (max(1, rx), max(1, ry)), angle, 0, 360, color, 2)
                    elif obj.type == 'obb' and obj.points:
                        pts = np.array(obj.points[:4], np.int32).reshape((-1, 1, 2))
                        cv2.polylines(image, [pts], isClosed=True, color=color, thickness=2)
                    elif obj.type == 'cuboid' and obj.points and len(obj.points) >= 8:
                        pts = np.array(obj.points[:8], np.int32).reshape((-1, 1, 2))
                        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                 (0, 4), (1, 5), (2, 6), (3, 7)]
                        for a, b in edges:
                            cv2.line(image, tuple(pts[a][0]), tuple(pts[b][0]), color, 2)
                    elif obj.type == 'keypoint' and obj.keypoints:
                        for kp in obj.keypoints:
                            if kp.get('v', 2) > 0:
                                cv2.circle(image, (int(kp.get('x', 0)), int(kp.get('y', 0))), 4, color, -1)

                    bbox_for_label = obj.get_bbox()
                    if bbox_for_label:
                        x1, y1 = int(bbox_for_label[0]), int(bbox_for_label[1])
                    elif obj.points:
                        x1, y1 = int(obj.points[0][0]), int(obj.points[0][1])
                    else:
                        continue
                    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(image, (x1, max(0, y1 - text_h - 5)), (x1 + text_w, y1), color, -1)
                    cv2.putText(image, label, (x1, max(text_h, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1)

            elif frame_item.get('bboxes_text') and frame_item['bboxes_text'].strip():
                rects, labels, _ = convert_text_to_rects_and_labels(frame_item['bboxes_text'])
                for i, rect in enumerate(rects):
                    label = labels[i]
                    color = string_to_color_bgr(label)
                    x1, y1, x2, y2 = rect
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(image, (x1, max(0, y1 - text_h - 5)), (x1 + text_w, y1), color, -1)
                    cv2.putText(image, label, (x1, max(text_h, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                                1)

        success, buffer = cv2.imencode('.jpg', image)
        if not success:
            return "Failed to encode image", 500

        return Response(buffer.tobytes(), mimetype='image/jpeg')

    except Exception as e:
        logging.error(f"Error generating annotated frame for {video_uuid}/{frame_number}: {e}", exc_info=True)
        return "Internal server error", 500


@app.route('/listVideos', methods=['GET'])
def list_videos():
    all_videos = database.get_all_video_list()
    ready_videos = database.get_ready_videos_with_labels()
    return jsonify({
        'all_videos': [sanitize_dict(v) for v in all_videos],
        'ready_videos_for_dataset': [sanitize_dict(v) for v in ready_videos]
    })


@app.route('/api/videos/<video_uuid>/keyframes', methods=['GET'])
def get_video_keyframes(video_uuid):
    frames = database.get_annotated_video_frames(video_uuid)
    keyframe_numbers = sorted(list(set(f['frame_number'] for f in frames)))
    return jsonify({
        'success': True,
        'video_uuid': video_uuid,
        'keyframes': keyframe_numbers,
        'count': len(keyframe_numbers)
    })



@app.route('/uploadVideo', methods=['POST'])
def upload_video():
    desc = request.form.get('description')
    video_file = request.files.get('video_file')
    try:
        raw_val = request.form.get('frame_interval') or request.form.get('target_fps') or '5'
        frame_interval = int(float(raw_val))
        if frame_interval < 1:
            frame_interval = 1
    except ValueError:
        frame_interval = 5

    is_valid, message = validate_description(desc, [v['description'] for v in database.get_all_video_list()])
    if not is_valid:
        return jsonify({'success': False, 'message': message}), 400
    if not video_file:
        return jsonify({'success': False, 'message': 'No video file provided.'}), 400
    allowed_video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.flv', '.wmv'}
    v_ext = os.path.splitext(video_file.filename or '')[1].lower()
    if v_ext not in allowed_video_exts:
        return jsonify({'success': False, 'message': f'Unsupported video extension: {v_ext or "(none)"}. Allowed: {sorted(allowed_video_exts)}'}), 400

    create_time_ms = int(time.time() * 1000)
    annotation_type = request.form.get('annotation_type', 'detection')
    storage_mode = (request.form.get('storage_mode') or 'frames').strip().lower()
    if storage_mode not in ('frames', 'video'):
        storage_mode = 'frames'
    chunk_size = request.form.get('chunk_size', '16')
    try:
        chunk_size = max(1, min(512, int(float(chunk_size))))
    except (TypeError, ValueError):
        chunk_size = 16
    video_uuid = database.create_video_entry(
        desc, video_file.filename, 0, create_time_ms,
        annotation_type=annotation_type, storage_mode=storage_mode,
        source_filename=video_file.filename
    )
    file_storage.save_uploaded_video(video_file, video_uuid)

    if storage_mode == 'video':
        threading.Thread(
            target=background_tasks.import_indexed_video_task,
            args=(video_uuid, chunk_size),
            name=f"Indexer-{video_uuid[:6]}"
        ).start()
    else:
        threading.Thread(target=background_tasks.extract_frames_task, args=(video_uuid, frame_interval),
                         name=f"Extractor-{video_uuid[:6]}").start()

    return jsonify({'success': True, 'video_uuid': video_uuid, 'storage_mode': storage_mode})


@app.route('/importFrames', methods=['POST'])
def import_frames():
    video_uuid = request.form.get('video_uuid')
    uploaded_files = request.files.getlist('frame_files')

    if not video_uuid or not uploaded_files:
        return jsonify({'success': False, 'message': 'Missing video UUID or files.'}), 400

    video = database.get_video_entity(video_uuid)
    if not video:
        return jsonify({'success': False, 'message': 'Video not found.'}), 404

    total_imported = 0

    try:
        image_bytes_list = []

        for file in uploaded_files:
            filename = file.filename.lower()

            if filename.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
                temp_video_path = os.path.join(config.STORAGE_DIR, f"temp_import_{uuid.uuid4().hex}.mp4")
                file.save(temp_video_path)

                try:
                    cap = cv2.VideoCapture(temp_video_path)
                    while True:
                        ret, frame = cap.read()
                        if not ret: break

                        success, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        if success:
                            image_bytes_list.append(buffer.tobytes())
                    cap.release()
                finally:
                    if os.path.exists(temp_video_path):
                        os.remove(temp_video_path)

            elif filename.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                image_bytes_list.append(file.read())

        if image_bytes_list:
            total_imported = database.add_frames_to_video(video_uuid, image_bytes_list)

        return jsonify({'success': True, 'imported_count': total_imported})

    except Exception as e:
        logging.error(f"Failed to import frames for {video_uuid}: {e}", exc_info=True)
        return jsonify({'success': False, 'message': f"Import failed: {str(e)}"}), 500


@app.route('/retrieveVideoEntity', methods=['POST'])
def retrieve_video_entity():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    entity = database.get_video_entity(video_uuid)
    if entity:
        return jsonify({'success': True, 'video_entity': sanitize_dict(entity)})
    return jsonify({'success': False, 'message': 'Video not found.'})


@app.route('/deleteVideo', methods=['POST'])
def delete_video():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    if not video_uuid:
        return jsonify({'success': False, 'message': 'video_uuid is required.'}), 400
    if not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    background_tasks.active_tasks.pop(video_uuid, None)
    database.delete_video(video_uuid)
    file_storage.delete_video_files(video_uuid)
    return jsonify({'success': True})


@app.route('/retrieveVideoFrames', methods=['POST'])
def retrieve_video_frames():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    include_all = bool(data.get('include_all', False))
    video = database.get_video_entity(video_uuid)
    if not video:
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    storage_mode = video.get('storage_mode') or 'frames'
    if storage_mode == 'video' and not include_all:
        # Never ship 100k lightweight rows to the browser.  Only annotated
        # frames are needed by the labeler; unannotated frames are implied.
        frames = database.get_annotated_video_frames(video_uuid)
    else:
        frames = database.get_video_frames(video_uuid)
    for frame in frames:
        if storage_mode == 'video':
            frame['image_url'] = f"/api/frame/{video_uuid}/{frame['frame_number']}.jpg"
        else:
            frame['image_url'] = f"/media/frames/{video_uuid}/frame_{frame['frame_number']:05d}.jpg"
    return jsonify({
        'success': True,
        'frames': [sanitize_dict(f) for f in frames],
        'storage_mode': storage_mode,
        'indexed': storage_mode == 'video',
        'frame_count': video.get('frame_count'),
    })


@app.route('/storeVideoFrameBboxesText', methods=['POST'])
def store_video_frame_bboxes_text():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_num_raw = data.get('frame_number')
    if not video_uuid or frame_num_raw is None:
        return jsonify({'success': False, 'message': 'Missing required parameters.'}), 400
    try:
        frame_number = int(frame_num_raw)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid frame_number.'}), 400
    raw_bt = data.get('bboxes_text')
    if raw_bt is not None and not isinstance(raw_bt, str):
        return jsonify({'success': False, 'message': 'Invalid bboxes_text: must be a string.'}), 400
    try:
        bboxes_text = validate_bboxes_text(raw_bt)
    except ValueError as exc:
        return jsonify({'success': False, 'message': str(exc)}), 400

    user = get_current_user()
    username = user.get('username') if user else 'anonymous'
    expected_version = data.get('expected_version')
    if expected_version is None:
        expected_version = data.get('version')
    force_overwrite = data.get('force_overwrite') is True
    if force_overwrite:
        if not user or user.get('role') != 'admin':
            return jsonify({'success': False, 'message': 'Admin privileges required for force_overwrite.'}), 403
        expected_version = None
    else:
        try:
            expected_version = parse_strict_expected_version(expected_version, required=True)
        except ValueError as exc:
            return jsonify({'success': False, 'message': str(exc)}), 400

    is_admin = bool(user and user.get('role') == 'admin')
    res = database.save_frame_bboxes(
        video_uuid, frame_number, bboxes_text,
        expected_version=expected_version,
        user=username,
        auto_register_classes=is_admin,
    )
    if isinstance(res, dict) and not res.get('success', False):
        if res.get('conflict'):
            return jsonify(res), 409
        status_code = 404 if res.get('not_found') else 400
        return jsonify(res), status_code

    return jsonify({
        'success': True,
        'version': res.get('version', 1) if isinstance(res, dict) else 1,
        'labeled_count': res.get('labeled_count') if isinstance(res, dict) else None,
        # Canonical projection: client caches must store this, not the
        # raw command text they sent (seed/duplicate/id-less rows).
        'bboxes_text': res.get('bboxes_text', '') if isinstance(res, dict) else '',
        'tags': res.get('tags', '') if isinstance(res, dict) else '',
        **_warning_fields(res),
    })



@app.route('/saveFrameAnnotations', methods=['POST'])
def save_frame_annotations():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_num_raw = data.get('frame_number')
    if not video_uuid or frame_num_raw is None:
        return jsonify({'success': False, 'message': 'Missing required parameters.'}), 400
    try:
        frame_number = int(frame_num_raw)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid frame_number.'}), 400
    user = get_current_user()
    username = user.get('username') if user else 'anonymous'

    annotations_json = data.get('annotations_json')
    expected_version = data.get('expected_version')
    if expected_version is None:
        expected_version = data.get('version')
    force_overwrite = data.get('force_overwrite') is True
    if not force_overwrite:
        try:
            expected_version = parse_strict_expected_version(expected_version, required=True)
        except ValueError as exc:
            return jsonify({'success': False, 'message': str(exc)}), 400
    else:
        if not user or user.get('role') != 'admin':
            return jsonify({'success': False, 'message': 'Admin privileges required for force_overwrite.'}), 403
        expected_version = None

    if annotations_json is not None and str(annotations_json).strip() != '':
        from annotation_model import AnnotationData, assert_finite_numbers, assert_no_bool_numbers, strict_json_loads
        try:
            parsed_ann = annotations_json if isinstance(annotations_json, dict) else strict_json_loads(annotations_json)
            assert_finite_numbers(parsed_ann)
        except (TypeError, ValueError) as exc:
            return jsonify({'success': False, 'message': f'Invalid annotations_json: {exc}'}), 400
        if not isinstance(parsed_ann, dict):
            return jsonify({'success': False, 'message': 'Invalid annotations_json: expected a JSON object.'}), 400
        try:
            assert_no_bool_numbers(parsed_ann, '$')
        except ValueError as exc:
            return jsonify({'success': False, 'message': f'Invalid annotations_json: {exc}'}), 400
        if 'objects' in parsed_ann:
            if not isinstance(parsed_ann['objects'], list):
                return jsonify({'success': False, 'message': "Invalid annotations_json: 'objects' must be a list."}), 400
            if any(not isinstance(o, dict) for o in parsed_ann['objects']):
                return jsonify({'success': False, 'message': "Invalid annotations_json: every item in 'objects' must be a JSON object."}), 400
            try:
                for idx, o in enumerate(parsed_ann['objects']):
                    assert_no_bool_numbers(o, f'$.objects[{idx}]')
            except ValueError as exc:
                return jsonify({'success': False, 'message': f'Invalid annotations_json: {exc}'}), 400
        if 'classifications' in parsed_ann:
            if not isinstance(parsed_ann['classifications'], list):
                return jsonify({'success': False, 'message': "Invalid annotations_json: 'classifications' must be a list."}), 400
            if any(not isinstance(c, str) or not c.strip() for c in parsed_ann['classifications']):
                return jsonify({'success': False, 'message': "Invalid annotations_json: every item in 'classifications' must be a non-empty string."}), 400
            for c in parsed_ann['classifications']:
                if c.strip().lower() in ('nan', '+nan', '-nan', 'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity', '1e999', '-1e999'):
                    return jsonify({'success': False, 'message': f"Invalid classification label '{c}'."}), 400
        try:
            ann = AnnotationData.from_dict(parsed_ann)
            ann.sanitize_classifications()
            ann.assign_z_orders()
            val_errors = ann.validate()
            if val_errors:
                return jsonify({'success': False, 'message': f'Invalid annotation object(s): {val_errors[0]}', 'errors': val_errors}), 400
            assert_finite_numbers(ann.to_dict())
            annotations_json = ann.to_json()
        except (TypeError, ValueError) as exc:
            return jsonify({'success': False, 'message': f'Invalid annotations_json: {exc}'}), 400

    is_admin = bool(user and user.get('role') == 'admin')
    res = database.save_frame_annotations(
        video_uuid, frame_number, annotations_json,
        expected_version=expected_version,
        user=username,
        auto_register_classes=is_admin,
    )

    if isinstance(res, dict) and not res.get('success', False):
        if res.get('conflict'):
            return jsonify(res), 409
        if res.get('not_found'):
            return jsonify(res), 404
        return jsonify(res), 400

    new_version = res.get('version', 1) if isinstance(res, dict) else 1
    return jsonify({
        'success': True,
        'version': new_version,
        'last_modified_by': username,
        'bboxes_text': res.get('bboxes_text', '') if isinstance(res, dict) else '',
        'tags': res.get('tags', '') if isinstance(res, dict) else '',
        **_warning_fields(res),
    })


@app.route('/getFrameAnnotations', methods=['GET'])
def get_frame_annotations():
    video_uuid = request.args.get('video_uuid')
    frame_number = request.args.get('frame_number', type=int)

    if not video_uuid or frame_number is None:
        return jsonify({'success': False, 'message': 'Missing video_uuid or frame_number'}), 400

    if not database.get_frame_row(video_uuid, frame_number):
        return jsonify({'success': False, 'message': 'Frame not found.'}), 404

    frame_data = database.get_frame_annotations(video_uuid, frame_number)
    meta = database.get_frame_annotations_meta(video_uuid, frame_number)
    ann_type = database.get_video_annotation_type(video_uuid)

    if ann_type == 'pose':
        has_kpts = False
        if frame_data and isinstance(frame_data, dict):
            objs = frame_data.get('objects', [])
            has_kpts = any(isinstance(o, dict) and o.get('type') == 'keypoint' for o in objs)

        if not has_kpts:
            bbox_frame = database.get_frame_bboxes(video_uuid, frame_number)
            if bbox_frame and bbox_frame.get('bboxes_text') and bbox_frame['bboxes_text'].strip():
                try:
                    from bbox_writer import convert_text_to_rects_and_labels
                    from annotation_model import AnnotationData, AnnotationObject
                    import gkdt_tasks

                    rects, labels, _ids = convert_text_to_rects_and_labels(bbox_frame['bboxes_text'])
                    if rects:
                        if frame_data:
                            ann_data = AnnotationData.from_dict(
                                {k: v for k, v in frame_data.items()
                                 if not k.startswith('_')})
                        else:
                            ann_data = AnnotationData()
                        # Fold legacy bbox text in as bbox objects so the
                        # annotations_json save cannot erase it.
                        _known = {o.id for o in ann_data.objects}
                        for i, rect in enumerate(rects):
                            _lid = _ids[i] if i < len(_ids) and _ids[i] else f"legacy_pose_{i}"
                            # An id-less line matching an existing bbox
                            # is its projection, not a second object.
                            _is_projection = not (_ids[i] if i < len(_ids) else None) and any(
                                o.type == 'bbox' and o.bbox and len(o.bbox) == 4
                                and str(o.label).strip() == str(labels[i]).strip()
                                and all(abs(float(o.bbox[k]) - float(rect[k])) <= 0.5
                                        for k in range(4))
                                for o in ann_data.objects)
                            if _lid not in _known and not _is_projection:
                                ann_data.objects.append(AnnotationObject(
                                    id=_lid, type='bbox', label=labels[i],
                                    bbox=[float(rect[0]), float(rect[1]),
                                          float(rect[2]), float(rect[3])]))
                                _known.add(_lid)

                        for i, rect in enumerate(rects):
                            lbl = labels[i]
                            try:
                                pose_obj = gkdt_tasks.predict_pose_from_text(
                                    video_uuid=video_uuid,
                                    frame_number=frame_number,
                                    class_label=lbl,
                                    bbox=rect
                                )
                                from prediction_validation import is_valid_pose_object
                                if is_valid_pose_object(pose_obj):
                                    ann_data.objects.append(AnnotationObject.from_dict(pose_obj))
                                else:
                                    logging.warning(
                                        f"Auto-convert bbox to pose produced no valid "
                                        f"keypoints for frame {frame_number}; legacy bbox kept.")
                            except Exception as pe:
                                logging.warning(f"Auto-convert bbox to pose failed for frame {frame_number}: {pe}")

                        if ann_data.objects:
                            _res = database.save_frame_annotations(
                                video_uuid, frame_number, ann_data.to_json(),
                                expected_version=meta.get('version'))
                            if isinstance(_res, dict) and _res.get('success') is False:
                                logging.warning(
                                    f"Auto-convert bbox to pose save failed for "
                                    f"frame {frame_number}: {_res}")
                            else:
                                frame_data = database.get_frame_annotations(video_uuid, frame_number)
                                meta = database.get_frame_annotations_meta(video_uuid, frame_number)
                except Exception as e:
                    logging.warning(f"On-the-fly bbox to pose conversion error: {e}")

    return jsonify({
        'success': True,
        'annotations': frame_data if isinstance(frame_data, dict) else {'objects': [], 'classifications': []},
        'version': meta.get('version', 1),
        'last_modified_by': meta.get('last_modified_by'),
        'updated_at_ms': meta.get('updated_at_ms', 0)
    })


@app.route('/listTasks', methods=['GET'])
def list_tasks():
    video_uuid = request.args.get('video_uuid')
    if not video_uuid:
        return jsonify({'success': False, 'message': 'Video UUID is required.'}), 400
    tasks = database.get_tasks_for_video(video_uuid)
    return jsonify({'success': True, 'tasks': [sanitize_dict(t) for t in tasks]})


@app.route('/createTask', methods=['POST'])
def create_task():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    assigned_to = data.get('assigned_to')
    description = data.get('description', '')
    start_frame = data.get('start_frame')
    end_frame = data.get('end_frame')
    reviewer = data.get('reviewer')
    priority = data.get('priority', 'MEDIUM')

    if not all([video_uuid, assigned_to, start_frame is not None, end_frame is not None]):
        return jsonify({'success': False, 'message': 'Missing required fields.'}), 400

    try:
        start_frame, end_frame = int(start_frame), int(end_frame)
    except (ValueError, TypeError):
        return jsonify({'success': False, 'message': 'Frame numbers must be integers.'}), 400

    video = database.get_video_entity(video_uuid)
    if not video:
        return jsonify({'success': False, 'message': 'Video not found.'}), 404

    if not (0 <= start_frame <= end_frame < video['frame_count']):
        return jsonify({'success': False,
                        'message': f'Invalid frame range. Must be within 0 and {video["frame_count"] - 1}.'}), 400

    try:
        task_uuid = database.create_annotation_task(
            video_uuid, assigned_to, description, start_frame, end_frame, reviewer=reviewer, priority=priority
        )
        return jsonify({'success': True, 'task_uuid': task_uuid})
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/deleteTask', methods=['POST'])
def delete_task():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    task_uuid = data.get('task_uuid')
    if not task_uuid:
        return jsonify({'success': False, 'message': 'task_uuid is required.'}), 400
    if not database.get_task_entity(task_uuid):
        return jsonify({'success': False, 'message': 'Task not found.'}), 404
    database.delete_task(task_uuid)
    return jsonify({'success': True})


@app.route('/updateTaskStatus', methods=['POST'])
def update_task_status():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    task_uuid = data.get('task_uuid')
    status = data.get('status')
    if not task_uuid or status not in ['PENDING', 'IN_PROGRESS', 'SUBMITTED', 'COMPLETED', 'REJECTED']:
        return jsonify({'success': False, 'message': 'Invalid task UUID or status.'}), 400
    role = g.user.get('role') if hasattr(g, 'user') and g.user else None
    try:
        database.update_task_status(task_uuid, status, operator_role=role)
        return jsonify({'success': True})
    except PermissionError as e:
        return jsonify({'success': False, 'message': str(e)}), 403
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400


# ==================== AUTHENTICATION & LOGIN ROUTES ====================

@app.route('/login')
def login_view():
    return render_template('login.html')


@app.route('/api/auth/login', methods=['POST'])
def api_auth_login():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    if not isinstance(data.get('username'), str) or not isinstance(data.get('password'), str):
        return jsonify({'success': False, 'message': 'Username and password must be strings.'}), 400
    username = data['username'].strip()
    password = data['password']

    user = database.authenticate_user(username, password)
    if not user:
        return jsonify({'success': False, 'message': 'Invalid username or password.'}), 401

    user_with_hash = database.get_user_with_hash_by_username(user['username']) or user
    token = auth_tokens.generate_auth_token(user_with_hash, config.STORAGE_DIR)
    session['user'] = user
    return jsonify({
        'success': True,
        'message': 'Login successful.',
        'user': user,
        'token': token,
        'must_change_password': bool(user.get('must_change_password', 0)),
    })


@app.route('/api/auth/logout', methods=['POST', 'GET'])
def api_auth_logout():
    auth = request.headers.get('Authorization', '')
    if auth.startswith('Bearer '):
        auth_tokens.revoke_auth_token(auth[7:].strip(), config.STORAGE_DIR)
    user = session.get('user') or get_current_user()
    if isinstance(user, dict) and user.get('username'):
        auth_tokens.revoke_all_user_tokens(user['username'], config.STORAGE_DIR)
    session.pop('user', None)
    if request.method == 'POST' or request.is_json:
        return jsonify({'success': True, 'message': 'Logged out.'})
    return redirect(url_for('login_view'))


@app.route('/api/auth/me', methods=['GET'])
def api_auth_me():
    user = get_current_user()
    if not user:
        return jsonify({'success': False, 'message': 'Not authenticated.'}), 401
    return jsonify({'success': True, 'user': user})


@app.route('/api/auth/change_password', methods=['POST'])
@login_required
def api_auth_change_password():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    old_password = data.get('old_password') or data.get('current_password') or ''
    new_password = data.get('new_password') or ''
    confirm_password = data.get('confirm_password')

    if not isinstance(old_password, str) or not isinstance(new_password, str) or (confirm_password is not None and not isinstance(confirm_password, str)):
        return jsonify({'success': False, 'message': 'Passwords must be strings.'}), 400
    if not old_password:
        return jsonify({'success': False, 'message': 'Current password is required.'}), 400

    if not new_password or not new_password.strip() or len(new_password) < 6:
        return jsonify({'success': False, 'message': 'New password must be at least 6 characters long.'}), 400

    if new_password == old_password or new_password in ('admin123', 'reviewer123', 'annotator123'):
        return jsonify({'success': False, 'message': 'New password must differ from the current/default password.'}), 400

    if confirm_password is not None and new_password != confirm_password:
        return jsonify({'success': False, 'message': 'New passwords do not match.'}), 400

    try:
        database.change_self_password(g.user['user_id'], old_password, new_password)
        return jsonify({'success': True, 'message': 'Password changed successfully.'})
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400


# ==================== USER MANAGEMENT (ADMIN ONLY) ====================

@app.route('/api/users', methods=['GET'])
@roles_required('admin')
def api_list_users():
    users = database.list_users()
    return jsonify({'success': True, 'users': users})


@app.route('/api/users', methods=['POST'])
@roles_required('admin')
def api_create_user():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    if not isinstance(data.get('username'), str) or not isinstance(data.get('password'), str):
        return jsonify({'success': False, 'message': 'Username and password must be strings.'}), 400
    username = data['username'].strip()
    password = data['password']
    display_name = data.get('display_name')
    role = data.get('role', 'annotator')
    email = data.get('email', '')

    try:
        user_id = database.create_user(username, password, display_name, role, email)
        return jsonify({'success': True, 'user_id': user_id, 'message': f"User '{username}' created."})
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/api/users/<int:user_id>', methods=['PUT'])
@roles_required('admin')
def api_update_user(user_id):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    try:
        database.update_user(
            user_id,
            display_name=data.get('display_name'),
            role=data.get('role'),
            email=data.get('email'),
            is_active=data.get('is_active')
        )
        return jsonify({'success': True, 'message': 'User updated.'})
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/api/users/<int:user_id>/password', methods=['POST'])
@roles_required('admin')
def api_change_user_password(user_id):
    data = request.get_json(silent=True) or {}
    new_password = data.get('password')
    try:
        database.change_user_password(user_id, new_password)
        return jsonify({'success': True, 'message': 'Password changed successfully.'})
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/api/users/<int:user_id>', methods=['DELETE'])
@roles_required('admin')
def api_delete_user(user_id):
    try:
        database.delete_user(user_id)
        return jsonify({'success': True, 'message': 'User deleted.'})
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400


# ==================== COMMERCIAL QA REVIEW & TASKS ====================

@app.route('/api/tasks', methods=['GET'])
def api_list_tasks():
    filters = {
        'video_uuid': request.args.get('video_uuid'),
        'assigned_to': request.args.get('assigned_to'),
        'reviewer': request.args.get('reviewer'),
        'status': request.args.get('status'),
        'review_status': request.args.get('review_status')
    }
    # remove None filters
    filters = {k: v for k, v in filters.items() if v}
    tasks = database.get_all_tasks(filters)
    return jsonify({'success': True, 'tasks': tasks})


@app.route('/api/tasks/<task_uuid>/submit', methods=['POST'])
@login_required
def api_submit_task_review(task_uuid):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    operator = g.user['username']
    notes = data.get('notes', 'Submitted for review.')
    try:
        database.submit_task_for_review(task_uuid, operator=operator, notes=notes)
        return jsonify({'success': True, 'message': 'Task submitted for QA review.'})
    except PermissionError as e:
        return jsonify({'success': False, 'message': str(e)}), 403
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/api/tasks/<task_uuid>/review', methods=['POST'])
@roles_required('admin', 'reviewer')
def api_review_task_decision(task_uuid):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    decision = (data.get('decision') or '').upper()
    notes = data.get('notes', '')
    operator = g.user['username']

    try:
        database.review_task(task_uuid, operator=operator, decision=decision, notes=notes)
        return jsonify({'success': True, 'message': f'Task {decision.lower()} successfully.'})
    except PermissionError as e:
        return jsonify({'success': False, 'message': str(e)}), 403
    except ValueError as e:
        return jsonify({'success': False, 'message': str(e)}), 400
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/api/tasks/<task_uuid>/history', methods=['GET'])
@app.route('/api/tasks/<task_uuid>/review_history', methods=['GET'])
def api_task_history(task_uuid):
    if not database.get_task_entity(task_uuid):
        return jsonify({'success': False, 'message': 'Task not found.'}), 404
    logs = database.get_review_logs(task_uuid=task_uuid)
    return jsonify({'success': True, 'history': logs})


@app.route('/api/qa/statistics', methods=['GET'])
def api_qa_statistics():
    stats = database.get_qa_statistics()
    return jsonify({'success': True, 'statistics': stats})


@app.route('/api/qa/logs', methods=['GET'])
def api_qa_logs():
    limit = int(request.args.get('limit', 100))
    logs = database.get_review_logs(limit=limit)
    return jsonify({'success': True, 'logs': logs})



@app.route('/listClasses', methods=['GET'])
def list_classes():
    video_uuid = request.args.get('video_uuid')
    labels = database.get_all_class_labels(video_uuid=video_uuid)
    return jsonify({'success': True, 'labels': labels})


@app.route('/api/setClassSam3Prompt', methods=['POST'])
def set_class_sam3_prompt_route():
    """
    设置/查看某个类别用于 SAM3 检索的描述文本。取代旧的 /api/rebuild_prototypes。
    旧接口是"用已标注样本训练/重建一个 embedding 原型"（需要后台异步任务），
    新架构下这只是一次 DB 文本写入，同步返回即可，不再需要 prototype_executor。
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    class_name = data.get('class_name')
    video_uuid = data.get('video_uuid')
    if isinstance(video_uuid, str) and not video_uuid.strip():
        return jsonify({'success': False, 'message': 'Invalid video_uuid: cannot be empty string.'}), 400
    elif video_uuid is not None and not isinstance(video_uuid, str):
        return jsonify({'success': False, 'message': 'Invalid video_uuid.'}), 400
    if not isinstance(class_name, str) or not class_name.strip():
        return jsonify({'success': False, 'message': 'class_name is required.'}), 400
    if video_uuid and not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404

    if 'sam3_prompt' in data:
        prompt_val = data.get('sam3_prompt')
        if prompt_val is not None and not isinstance(prompt_val, str):
            return jsonify({'success': False, 'message': 'Invalid sam3_prompt: must be a string or null.'}), 400
        database.set_class_sam3_prompt(class_name, prompt_val, video_uuid=video_uuid)

    return jsonify({
        'success': True,
        'class_name': class_name,
        'sam3_prompt': database.get_class_sam3_prompt(class_name, video_uuid=video_uuid),
        'has_labeled_examples': ai_models.class_has_labeled_examples(class_name, video_uuid=video_uuid),
    })


@app.route('/api/listClassSam3Prompts', methods=['GET'])
def list_class_sam3_prompts_route():
    video_uuid = request.args.get('video_uuid')
    return jsonify({'success': True, 'classes': database.get_all_class_labels_with_prompts(video_uuid=video_uuid)})


@app.route('/api/saveClassKeypointSchema', methods=['POST'])
def save_class_keypoint_schema_route():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    label = data.get('label')
    schema = data.get('schema')
    video_uuid = data.get('video_uuid')
    if isinstance(video_uuid, str) and not video_uuid.strip():
        return jsonify({'success': False, 'message': 'Invalid video_uuid: cannot be empty string.'}), 400
    elif video_uuid is not None and not isinstance(video_uuid, str):
        return jsonify({'success': False, 'message': 'Invalid video_uuid.'}), 400
    if not isinstance(label, str) or not label.strip() or schema is None:
        return jsonify({'success': False, 'message': 'label and schema are required.'}), 400
    if video_uuid and not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404

    database.set_class_keypoint_schema(label, schema, video_uuid=video_uuid)
    return jsonify({'success': True})


@app.route('/api/getClassKeypointSchemas', methods=['GET'])
def get_class_keypoint_schemas_route():
    video_uuid = request.args.get('video_uuid')
    schemas = database.get_all_class_keypoint_schemas(video_uuid=video_uuid)
    return jsonify({'success': True, 'schemas': schemas})


# ==================== CUSTOM ATTRIBUTE SCHEMAS / Z-ORDER / SHAPE TYPES ====================

@app.route('/api/classes/attributes', methods=['GET'])
def api_get_class_attributes():
    video_uuid = request.args.get('video_uuid')
    return jsonify({
        'success': True,
        'schemas': database.get_all_class_attribute_schemas(video_uuid=video_uuid),
        'default_schema': normalize_attribute_schema(DEFAULT_ATTRIBUTE_SCHEMA),
        'builtin_attributes': [
            {'name': 'occluded', 'label': 'Occluded', 'input_type': 'checkbox',
             'default_value': False, 'builtin': True},
            {'name': 'z_order', 'label': 'Z-Order', 'input_type': 'number',
             'default_value': 0, 'builtin': True},
        ],
        'input_types': ['checkbox', 'radio', 'number', 'text', 'select'],
    })


@app.route('/api/classes/attributes', methods=['POST'])
def api_set_class_attributes():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    label = data.get('label_name') or data.get('label')
    schema = data.get('schema', data.get('attributes'))
    video_uuid = data.get('video_uuid')
    if isinstance(video_uuid, str) and not video_uuid.strip():
        return jsonify({'success': False, 'message': 'Invalid video_uuid: cannot be empty string.'}), 400
    elif video_uuid is not None and not isinstance(video_uuid, str):
        return jsonify({'success': False, 'message': 'Invalid video_uuid.'}), 400
    if not isinstance(label, str) or not label.strip() or schema is None:
        return jsonify({'success': False, 'message': 'label_name and schema are required.'}), 400
    if video_uuid and not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    normalized = database.set_class_attribute_schema(label, schema, video_uuid=video_uuid)
    return jsonify({'success': True, 'label_name': label, 'schema': normalized})


@app.route('/api/annotationTypes', methods=['GET'])
def api_annotation_types():
    return jsonify({
        'success': True,
        'types': [
            {'key': 'detection', 'name': 'Bounding Box (Detection)',
             'shapes': ['bbox']},
            {'key': 'obb', 'name': 'Oriented Bounding Box (OBB)', 'shapes': ['obb']},
            {'key': 'segmentation', 'name': 'Polygon (Segmentation)', 'shapes': ['polygon']},
            {'key': 'pose', 'name': 'Keypoints (Pose Estimation)', 'shapes': ['keypoint']},
            {'key': 'classification', 'name': 'Classification', 'shapes': []},
            {'key': 'mixed', 'name': 'Mixed Shapes (Polyline / Points / Ellipse / Cuboid3D / Keypoints)',
             'shapes': ['bbox', 'polygon', 'polyline', 'points', 'ellipse', 'cuboid', 'obb', 'keypoint']},
        ],
        'builtin_attributes': ['occluded', 'z_order'],
    })


def _apply_z_order_action(annotation_data, object_id, action, explicit_value=None):
    ann = annotation_data
    ann.assign_z_orders()
    target = next((o for o in ann.objects if o.id == object_id), None)
    if target is None:
        return False, "Object not found"
    ordered = sorted(ann.objects, key=lambda o: (o.z_order, ann.objects.index(o)))
    idx = ordered.index(target)
    if action == 'front':
        ordered.remove(target); ordered.append(target)
    elif action == 'back':
        ordered.remove(target); ordered.insert(0, target)
    elif action == 'forward':
        if idx < len(ordered) - 1:
            ordered[idx], ordered[idx + 1] = ordered[idx + 1], ordered[idx]
    elif action == 'backward':
        if idx > 0:
            ordered[idx], ordered[idx - 1] = ordered[idx - 1], ordered[idx]
    elif action == 'set':
        try:
            target.z_order = int(explicit_value)
        except (TypeError, ValueError):
            return False, "z_order must be an integer"
        ordered = sorted(ann.objects, key=lambda o: (o.z_order, ann.objects.index(o)))
    else:
        return False, f"Unknown z-order action: {action}"
    # Re-index 0..N-1 according to the new render order.
    for i, obj in enumerate(ordered):
        obj.z_order = i
    ann.objects = ordered
    return True, None


@app.route('/api/frames/versions', methods=['POST'])
def api_frames_versions():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    versions = {}
    if 'target_images' in data:
        target_images = data.get('target_images')
        if not isinstance(target_images, list):
            return jsonify({'success': False, 'message': 'target_images must be a list.'}), 400
        for item in target_images:
            if not isinstance(item, dict):
                return jsonify({'success': False, 'message': 'Each target_image must be an object.'}), 400
            vu = item.get('video_uuid')
            fn = item.get('frame_number')
            if not vu or fn is None or isinstance(fn, bool):
                return jsonify({'success': False, 'message': 'Each target_image requires video_uuid and integer frame_number.'}), 400
            try:
                fn_int = int(fn)
            except (TypeError, ValueError):
                return jsonify({'success': False, 'message': 'Invalid frame_number in target_images.'}), 400
            row = database.get_frame_row(vu, fn_int)
            if not row:
                return jsonify({'success': False, 'message': f'Frame {fn_int} of video {vu} not found.'}), 404
            versions[f"{vu}:{fn_int}"] = int(row.get('version') or 1)
        return jsonify({'success': True, 'versions': versions})

    vu = data.get('video_uuid')
    if not vu:
        return jsonify({'success': False, 'message': 'video_uuid or target_images is required.'}), 400
    if not database.get_video_entity(vu):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    if 'frame_numbers' in data:
        frame_numbers = data.get('frame_numbers')
        if not isinstance(frame_numbers, list):
            return jsonify({'success': False, 'message': 'frame_numbers must be a list.'}), 400
        for fn in frame_numbers:
            if isinstance(fn, bool):
                return jsonify({'success': False, 'message': 'Invalid frame_number in frame_numbers.'}), 400
            try:
                fn_int = int(fn)
            except (TypeError, ValueError):
                return jsonify({'success': False, 'message': 'Invalid frame_number in frame_numbers.'}), 400
            row = database.get_frame_row(vu, fn_int)
            if not row:
                return jsonify({'success': False, 'message': f'Frame {fn_int} of video {vu} not found.'}), 404
            versions[str(fn_int)] = int(row.get('version') or 1)
    else:
        raw_min = data.get('start_frame')
        raw_max = data.get('end_frame')
        try:
            min_f = int(raw_min) if raw_min is not None and not isinstance(raw_min, bool) else None
            max_f = int(raw_max) if raw_max is not None and not isinstance(raw_max, bool) else None
        except (TypeError, ValueError):
            return jsonify({'success': False, 'message': 'start_frame and end_frame must be integers.'}), 400
        if (raw_min is not None and isinstance(raw_min, bool)) or (raw_max is not None and isinstance(raw_max, bool)):
            return jsonify({'success': False, 'message': 'start_frame and end_frame must be integers.'}), 400
        for f in database.get_video_frames(vu):
            fn = int(f['frame_number'])
            if min_f is not None and fn < min_f:
                continue
            if max_f is not None and fn > max_f:
                continue
            versions[str(fn)] = int(f.get('version') or 1)
    return jsonify({'success': True, 'versions': versions})


@app.route('/api/annotations/zOrder', methods=['POST'])
def api_annotations_z_order():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    object_id = data.get('object_id')
    action = (data.get('action') or 'front').lower()
    if not video_uuid or frame_number is None or not object_id:
        return jsonify({'success': False, 'message': 'video_uuid, frame_number and object_id are required.'}), 400
    try:
        if isinstance(frame_number, bool):
            raise ValueError('bool')
        frame_number = int(frame_number)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid frame_number.'}), 400
    try:
        exp_ver = parse_strict_expected_version(data.get('expected_version'), required=True)
    except ValueError as exc:
        return jsonify({'success': False, 'message': str(exc)}), 400
    frame = database.get_frame_row(video_uuid, frame_number)
    if not frame:
        return jsonify({'success': False, 'message': 'Frame not found.'}), 404
    ann = AnnotationData.from_json(frame.get('annotations_json') or '{}')
    ok, err = _apply_z_order_action(ann, object_id, action, data.get('z_order'))
    if not ok:
        return jsonify({'success': False, 'message': err}), 400
    user = get_current_user()
    username = user.get('username') if user else 'anonymous'
    res = database.save_frame_annotations(video_uuid, int(frame_number), ann.to_json(), expected_version=exp_ver, user=username)
    if isinstance(res, dict) and not res.get('success', False):
        return jsonify(res), 409 if res.get('conflict') else (404 if res.get('not_found') else 400)
    return jsonify({'success': True,
                    'version': res.get('version', exp_ver + 1) if isinstance(res, dict) else exp_ver + 1,
                    'objects': [o.to_dict() for o in ann.objects],
                    'annotations_json': ann.to_json(),
                    **_warning_fields(res)})



@app.route('/api/interpolateBboxes', methods=['POST'])
def interpolate_bboxes():
    """Manual keyframe interpolation for one object.

    Endpoints may be plain ``{x1, y1, x2, y2, label}`` boxes or full
    annotation objects (polygon/obb/ellipse/cuboid/keypoint/...); when
    the payload is a plain box but the stored endpoint object is a
    richer shape at the same place, the stored shape is interpolated
    instead of degrading to bbox.  All geometry goes through
    ``interpolation.interpolate_object`` and every degradation is
    returned in ``warnings``."""
    from interpolation import (
        aggregate_warnings, coerce_object_dict, interpolate_object,
        merge_response_warnings, MAX_TRACK_GAP, MAX_MANUAL_GAP,
    )
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    object_id = data.get('object_id')
    start_frame_data = data.get('start_frame')
    end_frame_data = data.get('end_frame')

    if not all([video_uuid, object_id, start_frame_data, end_frame_data]):
        return jsonify({'success': False, 'message': 'Missing required data.'}), 400
    if not isinstance(start_frame_data, dict) or not isinstance(end_frame_data, dict):
        return jsonify({'success': False, 'message': 'Invalid start_frame or end_frame.'}), 400

    try:
        if isinstance(start_frame_data.get('frame_number'), bool) or \
                isinstance(end_frame_data.get('frame_number'), bool):
            raise ValueError('bool')
        start_frame_num = int(start_frame_data['frame_number'])
        end_frame_num = int(end_frame_data['frame_number'])
    except (TypeError, ValueError, KeyError):
        return jsonify({'success': False, 'message': 'Invalid start_frame or end_frame.'}), 400

    warnings = []

    def _endpoint(frame_data, frame_num):
        raw = frame_data.get('object')
        if raw is None:
            raw = frame_data.get('bbox')
        if not isinstance(raw, dict):
            return None
        for key in ('x1', 'y1', 'x2', 'y2'):
            if key in raw and (isinstance(raw[key], bool) or
                               not isinstance(raw[key], (int, float)) or
                               not math.isfinite(float(raw[key]))):
                return None
        bbox = raw.get('bbox')
        if bbox is not None:
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or \
                    any(isinstance(v, bool) or not isinstance(v, (int, float))
                        or not math.isfinite(float(v)) for v in bbox):
                return None
        obj = coerce_object_dict(raw, default_id=object_id)
        if obj is None:
            return None
        rich_keys = ('points', 'polygon', 'keypoints', 'ellipse',
                     'cuboid', 'obb', 'holes')
        if obj.get('type') == 'bbox' and not any(
                obj.get(k) for k in rich_keys):
            # Plain-box payload: enrich from the stored endpoint object
            # when it is a richer shape at (approximately) this box, so
            # manual interpolation preserves the real geometry.
            stored, parse_warning = _stored_frame_object(
                video_uuid, frame_num, object_id)
            if parse_warning:
                warnings.append(parse_warning)
            if stored and stored.get('type') not in (None, 'bbox'):
                stored_bbox = _safe_stored_bbox(stored)
                payload_bbox = obj.get('bbox')
                if stored_bbox is None or payload_bbox is None or all(
                        abs(float(stored_bbox[i]) - float(payload_bbox[i])) <= 2.0
                        for i in range(4)):
                    if obj.get('label') and not stored.get('label'):
                        stored['label'] = obj['label']
                    return stored
        return obj

    start_obj = _endpoint(start_frame_data, start_frame_num)
    end_obj = _endpoint(end_frame_data, end_frame_num)
    if start_obj is None or end_obj is None:
        return jsonify({'success': False, 'message': 'Invalid bbox coordinates in start_frame or end_frame.'}), 400
    if not str(start_obj.get('label') or '').strip() or \
            not str(end_obj.get('label') or '').strip():
        return jsonify({'success': False, 'message': 'Invalid bbox coordinates in start_frame or end_frame.'}), 400
    if not _object_has_geometry(start_obj) or not _object_has_geometry(end_obj):
        return jsonify({'success': False, 'message': 'Invalid bbox coordinates in start_frame or end_frame.'}), 400

    try:
        if start_frame_num > end_frame_num:
            start_frame_num, end_frame_num = end_frame_num, start_frame_num
            start_obj, end_obj = end_obj, start_obj

        total_steps = end_frame_num - start_frame_num
        if total_steps <= 1:
            try:
                _require_version_info(data)
            except ValueError as exc:
                return jsonify({'success': False, 'message': str(exc)}), 400
            response = {'success': True, 'message': 'No frames to interpolate.',
                        'interpolated_frames': 0}
            return jsonify(merge_response_warnings(response, warnings))
        if total_steps > MAX_MANUAL_GAP:
            return jsonify({'success': False, 'message': (
                f'Interpolation gap of {total_steps} frames exceeds '
                f'the manual limit of {MAX_MANUAL_GAP} frames; split '
                'the range into smaller segments.')}), 400
        if total_steps > MAX_TRACK_GAP:
            warnings.append(
                f'Object {object_id}: keyframe gap is {total_steps} frames '
                f'(track-gap limit {MAX_TRACK_GAP}); interpolating anyway '
                'because the range was requested explicitly.')
        # Shape-fidelity guard: a plain-box payload must never overwrite
        # a stored non-bbox object of the same id.  When both endpoints
        # resolve to the same richer type (stored-shape enrichment or a
        # full-object payload) the shared core preserves that shape and
        # this is allowed; otherwise refuse and point at track-gap.
        def _plain_box_payload(frame_data):
            raw = frame_data.get('object')
            if raw is None:
                raw = frame_data.get('bbox')
            if not isinstance(raw, dict):
                return False
            if raw.get('type') not in (None, 'bbox'):
                return False
            rich_keys = ('points', 'polygon', 'keypoints', 'ellipse',
                         'cuboid', 'obb', 'holes')
            return not any(raw.get(k) for k in rich_keys)
        _same_rich_type = (
            start_obj.get('type') == end_obj.get('type')
            and start_obj.get('type') not in (None, 'bbox'))
        if not _same_rich_type and (
                _plain_box_payload(start_frame_data)
                or _plain_box_payload(end_frame_data)):
            for _fn in range(start_frame_num, end_frame_num + 1):
                _ann = database.get_frame_annotations(video_uuid, _fn)
                if not _ann:
                    continue
                _existing = next(
                    (o for o in AnnotationData.from_dict(_ann).objects
                     if o.id == object_id), None)
                if _existing is not None and _existing.type != 'bbox':
                    return jsonify({
                        'success': False,
                        'message': (f"Object {object_id} is a '{_existing.type}', not a bbox; "
                                    "use track-gap interpolation so its shape is preserved.")
                    }), 400
        user = get_current_user()
        username = user.get('username') if user else 'anonymous'
        updates = []
        for i in range(1, total_steps):
            current_frame_num = start_frame_num + i
            try:
                exp_ver = _resolve_frame_expected_version(
                    data, video_uuid, current_frame_num)
            except ValueError as exc:
                return jsonify({'success': False, 'message': str(exc)}), 400
            result, step_warnings = interpolate_object(
                start_obj, end_obj, i / float(total_steps))
            warnings.extend(step_warnings)
            if result is None:
                continue
            result['id'] = object_id
            new_obj = AnnotationObject.from_dict(result)

            def _mut(curr_data, _new_obj=new_obj):
                curr_data.objects = [o for o in curr_data.objects
                                     if o.id != object_id]
                curr_data.objects.append(_new_obj)
                return curr_data

            updates.append((video_uuid, current_frame_num, exp_ver, _mut))

        if not updates:
            try:
                _require_version_info(data)
            except ValueError as exc:
                return jsonify({'success': False, 'message': str(exc)}), 400
            response = {'success': True,
                        'message': 'Interpolated 0 frames successfully.',
                        'interpolated_frames': 0}
            return jsonify(merge_response_warnings(
                response, aggregate_warnings(warnings)))

        is_admin = bool(user and user.get('role') == 'admin')
        batch_res = database.apply_atomic_frame_updates(
            updates, user=username, auto_register_classes=is_admin,
            skip_existing_unregistered_in_video=True)
        if not batch_res.get('success'):
            code = 409 if batch_res.get('conflict') else (
                404 if batch_res.get('not_found') else 400)
            return jsonify(batch_res), code

        interpolated = batch_res.get('updated_count', 0)
        response = {'success': True,
                    'message': f'Interpolated {interpolated} frames successfully.',
                    'interpolated_frames': interpolated,
                    **_warning_fields(batch_res)}
        return jsonify(merge_response_warnings(
            response, aggregate_warnings(warnings)))

    except Exception as e:
        logging.error(f"Interpolation failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/interpolatePoseKeypoints', methods=['POST'])
def interpolate_pose_keypoints():
    """Linear interpolation for pose keypoints across frames.

    Keypoints are matched by name through the shared interpolation
    core: keypoints present on only one keyframe grow/shrink from the
    pose centroid (never dropped, never frozen), object metadata is
    inherited, and every degradation is returned in ``warnings``."""
    from interpolation import (
        aggregate_warnings, interpolate_object, merge_response_warnings,
        pair_pose_objects, MAX_TRACK_GAP, MAX_MANUAL_GAP,
    )
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    object_id = data.get('object_id')
    start_frame_num = data.get('start_frame_number')
    end_frame_num = data.get('end_frame_number')

    if not all([video_uuid, start_frame_num is not None, end_frame_num is not None]):
        return jsonify({'success': False, 'message': 'Missing required parameters (video_uuid, start_frame_number, end_frame_number)'}), 400

    try:
        if isinstance(start_frame_num, bool) or isinstance(end_frame_num, bool):
            raise ValueError('bool')
        start_frame_num = int(start_frame_num)
        end_frame_num = int(end_frame_num)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid start_frame_number or end_frame_number.'}), 400

    try:
        if start_frame_num > end_frame_num:
            start_frame_num, end_frame_num = end_frame_num, start_frame_num

        total_steps = end_frame_num - start_frame_num
        if total_steps <= 1:
            try:
                _require_version_info(data)
            except ValueError as exc:
                return jsonify({'success': False, 'message': str(exc)}), 400
            return jsonify({'success': True, 'message': 'No intermediate frames require interpolation', 'interpolated_frames': 0})

        start_objects, start_error = _frame_object_dicts(
            video_uuid, start_frame_num)
        end_objects, end_error = _frame_object_dicts(
            video_uuid, end_frame_num)
        if start_error or end_error:
            return jsonify({'success': False,
                            'message': start_error or end_error}), 400

        warnings = []
        if object_id:
            pairs, pair_warnings = pair_pose_objects(
                start_objects, end_objects, object_id)
            warnings.extend(pair_warnings)
            if not pairs:
                return jsonify({'success': False, 'message': 'Failed to match pose objects with the same name or ID across frames'}), 400
        else:
            start_poses = [o for o in start_objects
                           if o.get('type') == 'keypoint']
            end_poses = [o for o in end_objects
                         if o.get('type') == 'keypoint']
            if not start_poses or not end_poses:
                return jsonify({'success': False, 'message': 'No keypoint pose objects found in start or end frame'}), 400
            pairs, pair_warnings = pair_pose_objects(start_poses, end_poses)
            warnings.extend(pair_warnings)
            if not pairs:
                return jsonify({'success': False, 'message': 'Failed to match pose objects with the same name or ID across frames'}), 400

        if total_steps > MAX_MANUAL_GAP:
            return jsonify({'success': False, 'message': (
                f'Pose interpolation gap of {total_steps} frames '
                f'exceeds the manual limit of {MAX_MANUAL_GAP} '
                'frames; split the range into smaller segments.')}), 400
        if total_steps > MAX_TRACK_GAP:
            warnings.append(
                f'Pose keyframe gap is {total_steps} frames (track-gap '
                f'limit {MAX_TRACK_GAP}); interpolating anyway because '
                'the range was requested explicitly.')

        user = get_current_user()
        username = user.get('username') if user else 'anonymous'
        updates = []
        for i in range(1, total_steps):
            curr_frame_num = start_frame_num + i
            try:
                exp_ver = _resolve_frame_expected_version(
                    data, video_uuid, curr_frame_num)
            except ValueError as exc:
                return jsonify({'success': False, 'message': str(exc)}), 400
            alpha = i / float(total_steps)
            new_objs = []
            for start_obj, end_obj in pairs:
                result, step_warnings = interpolate_object(
                    start_obj, end_obj, alpha)
                warnings.extend(step_warnings)
                if result is None:
                    continue
                result['id'] = start_obj.get('id') or end_obj.get('id')
                new_objs.append(AnnotationObject.from_dict(result))
            if not new_objs:
                continue

            def _mut_pose(curr_data, _new_objs=new_objs):
                ids = {o.id for o in _new_objs}
                curr_data.objects = [o for o in curr_data.objects
                                     if o.id not in ids]
                curr_data.objects.extend(_new_objs)
                return curr_data

            updates.append((video_uuid, curr_frame_num, exp_ver, _mut_pose))

        if not updates:
            try:
                _require_version_info(data)
            except ValueError as exc:
                return jsonify({'success': False, 'message': str(exc)}), 400
            response = {
                'success': True,
                'message': 'Successfully interpolated keypoints for '
                           f'{len(pairs)} pose object(s) across 0 frame(s) '
                           f'between frame {start_frame_num} and {end_frame_num}!',
                'interpolated_frames': 0,
            }
            return jsonify(merge_response_warnings(
                response, aggregate_warnings(warnings)))

        is_admin = bool(user and user.get('role') == 'admin')
        batch_res = database.apply_atomic_frame_updates(
            updates, user=username, auto_register_classes=is_admin,
            skip_existing_unregistered_in_video=True)
        if not batch_res.get('success'):
            code = 409 if batch_res.get('conflict') else (
                404 if batch_res.get('not_found') else 400)
            return jsonify(batch_res), code
        interpolated_count = batch_res.get('updated_count', 0)

        response = {
            'success': True,
            'message': f'Successfully interpolated keypoints for {len(pairs)} pose object(s) across {interpolated_count} frame(s) between frame {start_frame_num} and {end_frame_num}!',
            'interpolated_frames': interpolated_count,
            **_warning_fields(batch_res),
        }
        return jsonify(merge_response_warnings(
            response, aggregate_warnings(warnings)))

    except Exception as e:
        logging.error(f"Pose keypoints interpolation failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': f'Keypoint linear interpolation failed: {e}'}), 500


@app.route('/api/interpolateTrackGaps', methods=['POST'])
def interpolate_track_gaps():
    """CVAT-style track-gap filling between keyframes.

    Planning (keyframe collection, gap limits, per-object geometry) is
    shared with the agent tool via
    ``interpolation.plan_track_gap_updates``; parse failures, over-long
    gaps, mask/tag skips and every geometry degradation are returned
    in ``warnings`` instead of being silently dropped."""
    from interpolation import merge_response_warnings, plan_track_gap_updates
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    object_id = data.get('object_id')
    start_frame = data.get('start_frame')
    end_frame = data.get('end_frame')

    if not video_uuid:
        return jsonify({'success': False, 'message': 'video_uuid is required.'}), 400

    try:
        frames = database.get_video_frames(video_uuid)
        if not frames:
            return jsonify({'success': False, 'message': 'No frames found for this video.'}), 404

        if start_frame is not None or end_frame is not None:
            try:
                if isinstance(start_frame, bool) or isinstance(end_frame, bool):
                    raise ValueError('bool')
                min_f = int(start_frame) if start_frame is not None else 0
                max_f = int(end_frame) if end_frame is not None else 999999999
            except (TypeError, ValueError):
                return jsonify({'success': False, 'message': 'Invalid start_frame or end_frame.'}), 400
            frames = [f for f in frames if min_f <= f['frame_number'] <= max_f]

        plan = plan_track_gap_updates(frames, object_id=object_id)
        if object_id and not plan['found']:
            return jsonify({'success': False, 'message': f'Track object_id {object_id} not found in frames.'}), 404

        user = get_current_user()
        username = user.get('username') if user else 'anonymous'
        updates = []
        version_cache = {}
        for curr_fn, oid, result in plan['planned']:
            if curr_fn not in version_cache:
                try:
                    version_cache[curr_fn] = _resolve_frame_expected_version(
                        data, video_uuid, curr_fn)
                except ValueError as exc:
                    return jsonify({'success': False, 'message': str(exc)}), 400
            new_obj = AnnotationObject.from_dict(result)

            def _mut_track(curr_data, _oid=oid, _new_obj=new_obj):
                curr_data.objects = [o for o in curr_data.objects
                                     if o.id != _oid]
                curr_data.objects.append(_new_obj)
                return curr_data

            updates.append((video_uuid, curr_fn, version_cache[curr_fn],
                            _mut_track))

        if not updates:
            try:
                _require_version_info(data)
            except ValueError as exc:
                return jsonify({'success': False, 'message': str(exc)}), 400
            skipped_tracks = plan.get('skipped_gaps', 0)
            response = {
                'success': True,
                'message': (f'Interpolated 0 frame(s) across 0 track(s); '
                            f'{skipped_tracks} gap(s) skipped '
                            '(unsupported/type mismatch).'),
                'interpolated_frames_count': 0,
                'tracks_count': 0,
                'skipped_tracks': skipped_tracks,
            }
            return jsonify(merge_response_warnings(response, plan['warnings']))

        is_admin = bool(user and user.get('role') == 'admin')
        batch_res = database.apply_atomic_frame_updates(
            updates, user=username, auto_register_classes=is_admin,
            skip_existing_unregistered_in_video=True)
        if not batch_res.get('success'):
            code = 409 if batch_res.get('conflict') else (
                404 if batch_res.get('not_found') else 400)
            return jsonify(batch_res), code
        total_interpolated = batch_res.get('updated_count', 0)
        tracks_interpolated = len(plan['tracks_touched'])
        skipped_tracks = plan.get('skipped_gaps', 0)

        response = {
            'success': True,
            'message': f'Interpolated {total_interpolated} frame(s) across {tracks_interpolated} track(s); {skipped_tracks} gap(s) skipped (unsupported/type mismatch).',
            'interpolated_frames_count': total_interpolated,
            'tracks_count': tracks_interpolated,
            'skipped_tracks': skipped_tracks,
            **_warning_fields(batch_res),
        }
        return jsonify(merge_response_warnings(response, plan['warnings']))

    except Exception as e:
        logging.error(f"Track interpolation failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/simplifyPolygon', methods=['POST'])
def api_simplify_polygon():
    """
    X-AnyLabeling benchmark: Douglas-Peucker polygon reduction tool.
    Simplifies high-density polygons down to essential vertices while preserving shape.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    object_id = data.get('object_id')
    try:
        tolerance = float(data.get('tolerance', 2.0))
        if not math.isfinite(tolerance):
            raise ValueError('non-finite')
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid tolerance: must be a finite number.'}), 400

    if not video_uuid or frame_number is None or not object_id:
        return jsonify({'success': False, 'message': 'video_uuid, frame_number, and object_id are required.'}), 400
    try:
        if isinstance(frame_number, bool):
            raise ValueError('bool')
        frame_number = int(frame_number)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid frame_number.'}), 400

    try:
        from annotation_model import AnnotationData, simplify_polygon_with_holes
        try:
            exp_ver = parse_strict_expected_version(data.get('expected_version'), required=True)
        except ValueError as exc:
            return jsonify({'success': False, 'message': str(exc)}), 400
        frame_row = database.get_frame_row(video_uuid, int(frame_number))
        if not frame_row:
            return jsonify({'success': False, 'message': 'Frame annotations not found.'}), 404
        ann_dict = database.get_frame_annotations(video_uuid, int(frame_number))
        if not ann_dict:
            return jsonify({'success': False, 'message': 'Frame annotations not found.'}), 404

        ann_data = AnnotationData.from_dict(ann_dict)
        target_obj = None
        for obj in ann_data.objects:
            if obj.id == object_id:
                target_obj = obj
                break

        if not target_obj:
            return jsonify({'success': False, 'message': f'Object {object_id} not found in frame.'}), 404

        if target_obj.type != 'polygon' or not target_obj.points:
            return jsonify({'success': False, 'message': 'Selected object is not a polygon.'}), 400

        orig_len = len(target_obj.points)
        simplified, simplified_holes = simplify_polygon_with_holes(
            target_obj.points, getattr(target_obj, 'holes', None), tolerance=tolerance
        )
        target_obj.points = simplified
        target_obj.polygon = simplified
        target_obj.holes = simplified_holes

        user = get_current_user()
        username = user.get('username') if user else 'anonymous'
        res = database.save_frame_annotations(video_uuid, int(frame_number), ann_data.to_json(), expected_version=exp_ver, user=username)
        if isinstance(res, dict) and not res.get('success', False):
            return jsonify(res), 409 if res.get('conflict') else (404 if res.get('not_found') else 400)

        return jsonify({
            'success': True,
            'version': res.get('version', exp_ver + 1) if isinstance(res, dict) else exp_ver + 1,
            'original_points_count': orig_len,
            'simplified_points_count': len(simplified),
            'reduction_percent': round((1.0 - len(simplified) / max(1, orig_len)) * 100.0, 1),
            'points': simplified,
            'holes': getattr(target_obj, 'holes', []),
            'object_id': object_id,
            **_warning_fields(res)
        })

    except Exception as e:
        logging.error(f"Polygon simplification failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/convertAnnotationShape', methods=['POST'])
def api_convert_annotation_shape():
    """
    X-AnyLabeling benchmark: Convert between Bounding Box and Polygon.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    object_id = data.get('object_id')
    target_shape = data.get('target_shape')

    if not video_uuid or frame_number is None or not object_id:
        return jsonify({'success': False, 'message': 'video_uuid, frame_number, and object_id are required.'}), 400
    try:
        if isinstance(frame_number, bool):
            raise ValueError('bool')
        frame_number = int(frame_number)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid frame_number.'}), 400

    _atype = database.get_video_annotation_type(video_uuid)
    if _atype not in ('detection', 'segmentation', 'mixed'):
        return jsonify({'success': False, 'message': (
            f"Shape conversion requires a detection, segmentation or mixed "
            f"project; this project is '{_atype}'.")}), 400
    try:
        from annotation_model import AnnotationData, AnnotationObject, bbox_to_polygon, polygon_to_bbox
        try:
            conv_exp_ver = parse_strict_expected_version(data.get('expected_version'), required=True)
        except ValueError as exc:
            return jsonify({'success': False, 'message': str(exc)}), 400
        conv_row = database.get_frame_row(video_uuid, int(frame_number))
        if not conv_row:
            return jsonify({'success': False, 'message': 'Frame annotations not found.'}), 404
        ann_dict = database.get_frame_annotations(video_uuid, int(frame_number))
        if not ann_dict or not ann_dict.get('objects'):
            bbox_frame = database.get_frame_bboxes(video_uuid, int(frame_number))
            if bbox_frame and bbox_frame.get('bboxes_text') and bbox_frame['bboxes_text'].strip():
                from bbox_writer import convert_text_to_rects_and_labels
                import uuid
                rects, labels, object_ids = convert_text_to_rects_and_labels(bbox_frame['bboxes_text'])
                ann_data = AnnotationData.from_dict(ann_dict) if ann_dict else AnnotationData()
                for i, rect in enumerate(rects):
                    oid = object_ids[i] if i < len(object_ids) and object_ids[i] else str(uuid.uuid4())
                    lbl = labels[i] if i < len(labels) else ""
                    ann_data.objects.append(AnnotationObject(
                        id=oid,
                        type="bbox",
                        label=lbl,
                        bbox=[float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])]
                    ))
                ann_dict = ann_data.to_dict()

        if not ann_dict:
            return jsonify({'success': False, 'message': 'Frame annotations not found.'}), 404

        ann_data = AnnotationData.from_dict(ann_dict)
        target_obj = None
        for obj in ann_data.objects:
            if obj.id == object_id:
                target_obj = obj
                break

        if not target_obj:
            return jsonify({'success': False, 'message': f'Object {object_id} not found in frame.'}), 404

        if not target_shape:
            target_shape = 'polygon' if target_obj.type == 'bbox' else 'bbox'

        if target_shape == 'polygon':
            if target_obj.type == 'bbox' and target_obj.bbox:
                poly = bbox_to_polygon(target_obj.bbox)
                target_obj.type = 'polygon'
                target_obj.points = poly
                target_obj.polygon = poly
                target_obj.bbox = None
                target_obj.holes = []
                target_obj.obb = None
                target_obj.ellipse = None
                target_obj.cuboid = None
                target_obj.keypoints = None
            else:
                return jsonify({'success': False, 'message': 'Object is not a bounding box or already a polygon.'}), 400
        elif target_shape == 'bbox':
            if target_obj.type == 'polygon' and target_obj.points:
                b = polygon_to_bbox(target_obj.points)
                if not b:
                    return jsonify({'success': False, 'message': 'Could not calculate bounding box from polygon points.'}), 400
                target_obj.type = 'bbox'
                target_obj.bbox = b
                target_obj.points = None
                target_obj.polygon = None
                target_obj.holes = []
                target_obj.obb = None
                target_obj.ellipse = None
                target_obj.cuboid = None
                target_obj.keypoints = None
            else:
                return jsonify({'success': False, 'message': 'Object is not a polygon or already a bbox.'}), 400
        else:
            return jsonify({'success': False, 'message': "target_shape must be 'bbox' or 'polygon'."}), 400

        user = get_current_user()
        username = user.get('username') if user else 'anonymous'
        conv_res = database.save_frame_annotations(video_uuid, int(frame_number), ann_data.to_json(), expected_version=conv_exp_ver, user=username)
        if isinstance(conv_res, dict) and not conv_res.get('success', False):
            return jsonify(conv_res), 409 if conv_res.get('conflict') else (404 if conv_res.get('not_found') else 400)

        return jsonify({
            'success': True,
            'version': conv_res.get('version', conv_exp_ver + 1) if isinstance(conv_res, dict) else conv_exp_ver + 1,
            'message': f'Successfully converted object {object_id} to {target_shape}.',
            'object': target_obj.to_dict(),
            **_warning_fields(conv_res)
        })

    except Exception as e:
        logging.error(f"Shape conversion failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/addClass', methods=['POST'])
def add_class():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    raw_label = data.get('label_name')
    if not isinstance(raw_label, str) or not raw_label.strip():
        return jsonify({'success': False, 'message': 'Label name cannot be empty.'}), 400
    label_name = raw_label.strip()
    if not is_valid_class_label(label_name):
        return jsonify({'success': False, 'message': f"Invalid class label '{label_name}': non-finite numeric labels are not allowed."}), 400
    video_uuid = data.get('video_uuid')
    if isinstance(video_uuid, str) and not video_uuid.strip():
        return jsonify({'success': False, 'message': 'Invalid video_uuid: cannot be empty string.'}), 400
    elif video_uuid is not None and not isinstance(video_uuid, str):
        return jsonify({'success': False, 'message': 'Invalid video_uuid.'}), 400
    if video_uuid and not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    database.add_class_label(label_name, video_uuid=video_uuid)
    return jsonify({'success': True})


@app.route('/deleteClass', methods=['POST'])
def delete_class():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    label_name = data.get('label_name')
    video_uuid = data.get('video_uuid')
    if not isinstance(label_name, str) or not label_name.strip():
        return jsonify({'success': False, 'message': 'Label name is required.'}), 400
    label_name = label_name.strip()
    if isinstance(video_uuid, str) and not video_uuid.strip():
        return jsonify({'success': False, 'message': 'Invalid video_uuid: cannot be empty string.'}), 400
    elif video_uuid is not None and not isinstance(video_uuid, str):
        return jsonify({'success': False, 'message': 'Invalid video_uuid.'}), 400
    existing = database.get_all_class_labels(video_uuid=video_uuid)
    if label_name not in existing:
        return jsonify({'success': False, 'message': f"Class '{label_name}' not found."}), 404
    database.delete_class_label(label_name, video_uuid=video_uuid)
    return jsonify({'success': True})


@app.route('/api/checkClassUsage', methods=['POST'])
def check_class_usage():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    label_name = data.get('label_name')
    video_uuid = data.get('video_uuid')
    if not isinstance(label_name, str) or not label_name.strip():
        return jsonify({'success': False, 'message': 'label_name is required.', 'usage_count': 0}), 400
    label_name = label_name.strip()
    if video_uuid is not None and (not isinstance(video_uuid, str) or not video_uuid.strip()):
        return jsonify({'success': False, 'message': 'Invalid video_uuid.', 'usage_count': 0}), 400
    if video_uuid and not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.', 'usage_count': 0}), 404
    with database.engine.connect() as _conn:
        from sqlalchemy import text as _sa_text
        if video_uuid:
            _reg = {r[0] for r in _conn.execute(
                _sa_text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"),
                {"vu": video_uuid})}
        else:
            _reg = {r[0] for r in _conn.execute(_sa_text("SELECT DISTINCT label_name FROM class_labels"))}
    if label_name not in _reg:
        return jsonify({'success': False, 'message': f"Class '{label_name}' not found.", 'usage_count': 0}), 404

    try:
        from sqlalchemy import text as sa_text
        with database.engine.connect() as conn:
            if video_uuid:
                count = conn.execute(
                    sa_text('''
                        SELECT COUNT(DISTINCT fl.frame_id)
                        FROM frame_labels fl
                        INNER JOIN video_frames vf ON fl.frame_id = vf.frame_id
                        WHERE vf.video_uuid = :vu AND fl.label_name = :ln
                    '''),
                    {"vu": video_uuid, "ln": label_name}
                ).scalar()
            else:
                count = conn.execute(
                    sa_text('SELECT COUNT(DISTINCT frame_id) FROM frame_labels WHERE label_name = :ln'),
                    {"ln": label_name}
                ).scalar()
        return jsonify({'success': True, 'usage_count': count or 0})
    except Exception as e:
        logging.error(f"Failed to check class usage: {e}")
        return jsonify({'success': False, 'usage_count': 0}), 500

@app.route('/api/settings', methods=['GET'])
def get_settings():
    settings = settings_manager.load_settings()
    return jsonify({'success': True, 'settings': settings})


@app.route('/api/settings', methods=['POST'])
def save_settings():
    new_settings = request.get_json(silent=True)
    if not isinstance(new_settings, dict) or not new_settings:
        return jsonify({'success': False, 'message': 'No valid settings object provided.'}), 400
    # An emptied numeric field arrives as null for that one key; drop just
    # it (keeping its current value) instead of rejecting the whole save.
    new_settings, dropped_null = settings_manager.strip_null_known_keys(new_settings)
    if not new_settings:
        return jsonify({'success': False,
                        'message': 'No valid settings object provided.',
                        'dropped_settings_keys': dropped_null}), 400
    _err = settings_manager.validate_settings_delta(new_settings)
    if _err:
        return jsonify({'success': False, 'message': _err}), 400

    ok, old_settings, _updated = settings_manager.update_settings(new_settings)
    if ok:
        sam_model_changed = 'sam_model_checkpoint' in new_settings and old_settings.get('sam_model_checkpoint') != new_settings.get('sam_model_checkpoint')
        device_changed = 'gpu_device' in new_settings and old_settings.get('gpu_device') != new_settings.get('gpu_device')
        max_workers_changed = 'max_workers' in new_settings and str(old_settings.get('max_workers')) != str(new_settings.get('max_workers'))
        mobilenet_changed = 'mobilenet_model_name' in new_settings and old_settings.get('mobilenet_model_name') != new_settings.get('mobilenet_model_name')
        cache_changed = any(k in new_settings and old_settings.get(k) != new_settings.get(k) for k in ('video_chunk_cache_mb', 'video_disk_cache_mb', 'torch_num_threads'))
        restart_required = sam_model_changed or device_changed or max_workers_changed or cache_changed

        if sam_model_changed or device_changed:
            logging.info("SAM model or device setting changed. Clearing SAM2/SAM3 cache.")
            try:
                import ultralytics_sam_tasks as sam_tasks_module
                sam_tasks_module._sam_cache["sam2_image_predictor"] = None
                sam_tasks_module._sam_cache["sam2_video_predictor"] = None
                sam_tasks_module._sam_cache["image_model"] = None
                sam_tasks_module._sam_cache["image_processor"] = None
                sam_tasks_module._sam_cache["multiplex_predictor"] = None
                sam_tasks_module.clear_sam3_frame_state_cache()
            except Exception as e:
                logging.warning(f"Could not clear SAM model cache: {e}")

        if mobilenet_changed or device_changed:
            logging.info("MobileNet model or device setting changed. Clearing MobileNet QC cache.")
            try:
                ai_models.clear_mobilenet_qc_cache()
            except Exception as e:
                logging.warning(f"Could not clear MobileNet QC cache: {e}")

        if device_changed:
            settings_manager.update_device()
            ai_models.clear_retrieval_engine_cache()

        resp = {
            'success': True,
            'message': 'Settings saved successfully!',
            'restart_required': restart_required
        }
        if dropped_null:
            resp['dropped_settings_keys'] = dropped_null
            resp['warnings'] = [
                'Ignored empty (null) value(s), keeping current setting(s) '
                'for: ' + ', '.join(dropped_null) + '.']
        return jsonify(resp)
    else:
        return jsonify({'success': False, 'message': 'Failed to save settings to file.'}), 500




@app.route('/api/settings/reset', methods=['POST'])
def reset_settings_route():
    success, current = settings_manager.reset_to_defaults()
    if success:
        try:
            ai_models.clear_mobilenet_qc_cache()
        except Exception:
            pass
        return jsonify({'success': True, 'message': 'Settings reset to factory defaults.', 'settings': current})
    return jsonify({'success': False, 'message': 'Failed to reset settings.'}), 500


@app.route('/api/settings/export', methods=['GET'])
def export_settings_route():
    settings = settings_manager.load_settings()
    response = flask.make_response(json.dumps(settings, indent=4, ensure_ascii=False, allow_nan=False))
    response.headers['Content-Type'] = 'application/json'
    response.headers['Content-Disposition'] = 'attachment; filename=zero2yolo_settings.json'
    return response


@app.route('/api/settings/import', methods=['POST'])
def import_settings_route():
    try:
        if 'file' in request.files:
            file = request.files['file']
            data = json.load(file)
        else:
            data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'success': False, 'message': 'Invalid settings JSON format.'}), 400
        # Old backups migrate per key: incompatible values are dropped,
        # coercible legacy values repaired, good keys always apply.
        ok, updated, dropped, coerced, _err = settings_manager.import_settings_migrated(data)
        if not ok:
            return jsonify({'success': False, 'message': _err,
                            'dropped_settings_keys': dropped,
                            'coerced_settings_keys': coerced}), 400
        settings_manager.update_device()
        resp = {'success': True, 'message': 'Settings imported successfully!',
                'settings': updated}
        warnings = []
        if dropped:
            resp['dropped_settings_keys'] = dropped
            warnings.append(
                'Dropped incompatible settings key(s) from the imported '
                'backup (current values kept): ' + ', '.join(dropped) + '.')
        if coerced:
            resp['coerced_settings_keys'] = coerced
            warnings.append(
                'Coerced legacy settings value(s) from the imported '
                'backup for key(s): ' + ', '.join(coerced) + '.')
        if warnings:
            resp['warnings'] = warnings
        return jsonify(resp)
    except Exception as e:
        return jsonify({'success': False, 'message': f'Import failed: {str(e)}'}), 400

@app.route('/api/clear_cache', methods=['POST'])
def clear_cache():
    try:
        count = ai_models.sam_tasks.frame_cache_size() if ai_models.sam_tasks else 0
        ai_models.clear_retrieval_engine_cache()
        logging.info(f"Cleared {count} items from SAM3 frame-state cache.")
        return jsonify({'success': True, 'message': f'Successfully cleared {count} cached items.'})
    except Exception as e:
        logging.error(f"Failed to clear cache: {e}")
        return jsonify({'success': False, 'message': 'An error occurred while clearing the cache.'}), 500


@app.route('/api/local_models/status', methods=['GET'])
@roles_required('admin')
def get_local_models_status():
    """
    扫描项目中所有已知的本地推理模型权重，返回各模型的存在状态和文件大小。
    供前端 LOCAL MODEL MANAGEMENT 面板实时展示。
    """
    MODEL_DEFS = local_model_manager.get_model_registry()

    results = []
    for m in MODEL_DEFS:
        present, size_mb = local_model_manager.check_model_presence(m, base_dir=config.BASE_DIR)
        dl_status = local_model_manager.get_download_status(m["id"])

        results.append({
            "id": m["id"],
            "name": m["name"],
            "engine": m["engine"],
            "path": m["path"].replace("\\", "/"),
            "ext": m["ext"],
            "purpose": m["purpose"],
            "present": present,
            "size_mb": size_mb,
            "rare_format": m.get("rare_format", False),
            "download_status": dl_status,
        })

    return jsonify({"success": True, "models": results})

@app.route('/api/local_models/download', methods=['POST'])
@roles_required('admin')
def download_local_model():
    """触发模型下载"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    model_id = data.get("model_id")
    use_mirror = data.get("use_mirror", True)
    
    if not model_id:
        return jsonify({"success": False, "message": "Missing model_id"}), 400
        
    success, msg = local_model_manager.start_download(model_id, use_mirror=use_mirror)
    if success:
        return jsonify({"success": True, "message": msg})
    else:
        return jsonify({"success": False, "message": msg}), 400

@app.route('/api/local_models/download_status/<model_id>', methods=['GET'])
@roles_required('admin')
def get_local_model_download_status(model_id):
    """查询模型下载状态"""
    status = local_model_manager.get_download_status(model_id)
    if not status:
        return jsonify({"success": False, "message": "No download task found"}), 404
    return jsonify({"success": True, "status": status})


@app.route('/samPredict', methods=['POST'])
def sam_predict():
    try:
        from ultralytics_sam_tasks import predict_box_from_point_ultralytics, get_sam_model
        if not get_sam_model():
            return jsonify(
                {'success': False, 'message': 'SAM model is disabled in system settings to save resources.'}), 501
    except ImportError:
        return jsonify({'success': False, 'message': 'SAM features are not installed on server.'}), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    point_coords = data.get('point')
    points_list = data.get('points')

    if not video_uuid or frame_number is None or (not point_coords and not points_list):
        return jsonify({'success': False, 'message': 'Missing required data (video_uuid, frame_number, point/points).'}), 400

    try:
        image_path = file_storage.ensure_frame_image(video_uuid, int(frame_number))
        if not os.path.exists(image_path):
            return jsonify({'success': False, 'message': 'Frame image not found on server.'}), 404

        if points_list and isinstance(points_list, list) and len(points_list) > 0:
            first_pt = points_list[0]
            coords_tuple = (int(first_pt['x']), int(first_pt['y']))
        else:
            coords_tuple = (int(point_coords['x']), int(point_coords['y']))
            points_list = [{'x': coords_tuple[0], 'y': coords_tuple[1], 'label': 1}]

        ann_type = database.get_video_annotation_type(video_uuid)
        target_type = str(data.get('target_type') or '').strip().lower()

        if ann_type == 'obb' or (ann_type == 'mixed' and target_type == 'obb'):
            from obb_engine import predict_obb_from_point
            obb = predict_obb_from_point(image_path, coords_tuple)
            if obb and not is_valid_obb_dict(obb):
                return jsonify({'success': False, 'skipped_degenerate': 1,
                                'message': 'Degenerate OBB prediction discarded.'})
            if obb:
                xs = [pt[0] for pt in obb['corners']]
                ys = [pt[1] for pt in obb['corners']]
                bbox = {
                    'x1': int(min(xs)), 'y1': int(min(ys)),
                    'x2': int(max(xs)), 'y2': int(max(ys)),
                    'polygon': obb.get('polygon', []),
                    'holes': [],
                    'obb': obb
                }
                return jsonify({
                    'success': True,
                    'bbox': bbox,
                    'polygon': obb.get('polygon', []),
                    'holes': [],
                    'obb': obb
                })
            else:
                return jsonify({'success': False, 'message': 'No object found at the specified point.'})

        bbox = predict_box_from_point_ultralytics(image_path, coords_tuple, points=points_list)

        if bbox:
            return jsonify({
                'success': True,
                'bbox': bbox,
                'polygon': bbox.get('polygon', []),
                'holes': bbox.get('holes', []),
                'polygon_source': bbox.get('polygon_source'),
                'score': bbox.get('score')
            })
        else:
            return jsonify({'success': False, 'message': 'No object found at the specified point.'})

    except Exception as e:
        logging.error(f"SAM prediction failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/sam3_text_predict', methods=['POST'])
def sam3_text_predict():
    try:
        from ultralytics_sam_tasks import get_sam_model, sam3_query_frame
        if not get_sam_model():
            return jsonify(
                {'success': False, 'message': 'SAM model is disabled in system settings to save resources.'}), 501
    except ImportError:
        return jsonify({'success': False, 'message': 'SAM features are not installed on server.'}), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({'success': False, 'message': 'No request payload provided.'}), 400

    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    text_prompt = data.get('text_prompt')

    confidence = float(data.get('confidence', 0.25))

    if not all([video_uuid, frame_number is not None, text_prompt]):
        return jsonify(
            {'success': False, 'message': 'Missing required data (video_uuid, frame_number, text_prompt).'}), 400

    try:
        results = sam3_query_frame(video_uuid, int(frame_number), text_prompt=text_prompt, confidence=confidence)
        return jsonify({'success': True, 'results': results,
                        'skipped_degenerate': skipped_of(results)})

    except Exception as e:
        logging.error(f"SAM 3 Text prediction failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/interactive_segment/preprocess', methods=['POST'])
def interactive_segment_preprocess_route():
    settings = settings_manager.load_settings()
    if not settings.get('enable_feature_extractor', True):
        return jsonify({
            'success': False,
            'message': 'SAM3 retrieval features are disabled in system settings to save resources.'
        }), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')

    if video_uuid is None or frame_number is None:
        return jsonify({'success': False, 'message': 'Missing video_uuid or frame_number.'}), 400

    try:
        ai_models.warm_frame_cache(video_uuid, int(frame_number))
        cache_key = f"{video_uuid}_{frame_number}"
        return jsonify({'success': True, 'message': 'Preprocessing successful', 'cache_key': cache_key})
    except Exception as e:
        logging.error(f"智能选择预处理失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': f'Internal Server Error: {str(e)}'}), 500


@app.route('/interactive_segment/predict', methods=['POST'])
def interactive_segment_predict_route():
    settings = settings_manager.load_settings()
    if not settings.get('enable_feature_extractor', True):
        return jsonify({
            'success': False,
            'message': 'SAM3 retrieval features are disabled in system settings to save resources.'
        }), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    try:
        frame_number = int(data.get('frame_number'))
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid or missing frame_number.'}), 400
    prompt_boxes = data.get('prompt_boxes', [])
    negative_prompt_boxes = data.get('negative_prompt_boxes', [])
    use_color = data.get('use_color', False)

    if not all([video_uuid, frame_number is not None, prompt_boxes]):
        return jsonify({'success': False, 'message': 'Missing required data.'}), 400
    if not prompt_boxes:
        return jsonify({'success': False, 'message': 'Positive prompt boxes are required.'}), 400

    try:
        positive_prompt_box = prompt_boxes[0]
        results = ai_models.predict_from_one_shot(
            video_uuid, frame_number, positive_prompt_box,
            negative_prompt_boxes=negative_prompt_boxes, use_color=use_color
        )
        return jsonify({'success': True, 'results': results,
                        'skipped_degenerate': skipped_of(results)})

    except Exception as e:
        logging.error(f"智能选择预测失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': f'Internal Server Error: {str(e)}'}), 500


@app.route('/interactive_segment/predict_from_dataset', methods=['POST'])
def predict_from_dataset_route():
    settings = settings_manager.load_settings()
    if not settings.get('enable_feature_extractor', True):
        return jsonify({
            'success': False,
            'message': 'SAM3 retrieval features are disabled in system settings to save resources.'
        }), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    try:
        frame_number = int(data.get('frame_number'))
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid or missing frame_number.'}), 400
    class_name = data.get('class_name')
    try:
        confidence_threshold = float(data.get('confidence', settings.get('default_preannotation_conf', 0.5)))
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid confidence threshold.'}), 400

    if not all([video_uuid, frame_number is not None, class_name]):
        return jsonify({'success': False, 'message': 'Missing required data.'}), 400

    try:
        results = ai_models.predict_by_class_text(video_uuid, frame_number, class_name, confidence_threshold)
        response = {'success': True, 'results': results,
                    'skipped_degenerate': skipped_of(results)}
        if not ai_models.class_has_labeled_examples(class_name):
            response['warning'] = (
                f"Class '{class_name}' currently has no annotated samples, retrieval relies entirely on SAM3 description text. "
                f"It is recommended to manually annotate a few samples first or improve the retrieval description in class settings."
            )
        return jsonify(response)

    except Exception as e:
        logging.error(f"Dataset-driven prediction failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': f'Internal Server Error: {str(e)}'}), 500


@app.route('/api/background_preprocess_frame', methods=['POST'])
def background_preprocess_frame():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')

    if not video_uuid or frame_number is None:
        return jsonify({'success': False, 'message': 'Missing data.'}), 400

    settings = settings_manager.load_settings()
    if not settings.get('auto_preprocess', True):
        return jsonify({'success': True, 'message': 'Auto preprocess disabled in settings.'})

    if background_tasks.active_tasks.get(video_uuid):
        return jsonify({'success': False, 'message': 'Another task is active.'})
    if ai_models.is_frame_cached(video_uuid, int(frame_number)):
        return jsonify({'success': True, 'message': 'Already cached.'})

    def _bg_warm():
        try:
            ai_models.warm_frame_cache(video_uuid, int(frame_number))
        except Exception as e:
            logging.debug(f"Background warm frame cache skipped: {e}")

    threading.Thread(
        target=_bg_warm,
        name=f"Preprocess-{video_uuid[:6]}-{frame_number}"
    ).start()

    return jsonify({'success': True, 'message': 'Preprocessing started in background.'})


@app.route('/api/apply_class_to_videos', methods=['POST'])
def apply_class_to_videos_route():
    """
    把某个类别的 SAM3 检索文本批量应用到一批视频的所有未标注帧上。取代旧的
    /apply_prototypes_to_video（原来只能作用于单个视频、依赖 MobileNet 原型）。

    这是"SAM3 标注完一帧后应用到整个数据集"和"智能选择结果应用到整个数据集"两个
    入口共用的同一个后端接口——两者最终都归结为"给定一个类别名 + 一批视频，用这个
    类别的 SAM3 检索文本逐帧检测"，区别只在前端用什么方式收集到这个 class_name。

    请求体:
      video_uuids: [str, ...]  必填，要处理的视频列表（可以只有当前这一个视频，
                                也可以是某个数据集包含的全部视频）
      class_name: str          必填
      confidence_threshold: float  可选，默认读取全局 default_preannotation_conf
    """
    settings = settings_manager.load_settings()
    if not settings.get('enable_feature_extractor', True):
        return jsonify({
            'success': False,
            'message': 'SAM3 retrieval features are disabled in system settings to save resources.'
        }), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuids = data.get('video_uuids')
    class_name = data.get('class_name')
    confidence_threshold = float(data.get('confidence_threshold', settings.get('default_preannotation_conf', 0.5)))
    process_all_frames = bool(data.get('process_all_frames', True))

    if not video_uuids or not isinstance(video_uuids, list):
        return jsonify({'success': False, 'message': 'video_uuids (non-empty list) is required.'}), 400
    if not isinstance(class_name, str) or not class_name.strip():
        return jsonify({'success': False, 'message': 'class_name is required and must be a string.'}), 400
    class_name = class_name.strip()
    for vu in video_uuids:
        if not database.get_video_entity(vu):
            return jsonify({'success': False, 'message': f"Video '{vu}' not found."}), 404
        with database.engine.connect() as _c:
            _v_reg = {r[0] for r in _c.execute(database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"), {"vu": vu})}
        if class_name not in _v_reg:
            return jsonify({'success': False, 'message': f"Class '{class_name}' is not registered for video '{vu}'."}), 400
        _ann_type = database.get_video_annotation_type(vu)
        if _ann_type in ('polyline', 'ellipse', 'cuboid'):
            return jsonify({
                'success': False,
                'message': (f"AI batch apply is not supported for '{_ann_type}' projects yet; "
                            "no annotations were written.")
            }), 400

    busy = [vu for vu in video_uuids if background_tasks.active_tasks.get(vu)]
    if busy:
        return jsonify({
            'success': False,
            'message': f"The following videos currently have other tasks running: {', '.join(v[:8] for v in busy)}"
        }), 409

    task_uuid = str(uuid.uuid4())
    threading.Thread(
        target=background_tasks.apply_class_to_videos_task,
        args=(task_uuid, video_uuids, class_name, confidence_threshold, app.app_context(), process_all_frames),
        name=f"ApplyClass-{task_uuid[:8]}"
    ).start()

    return jsonify({'success': True, 'task_uuid': task_uuid, 'message': 'Task to apply suggestions has started.'})


@app.route('/api/apply_pose_class_to_videos', methods=['POST'])
def apply_pose_class_to_videos_route():
    """把某个类别的 SAM3 + GKDT 姿态生成推导全量应用到整套数据集（所有视频）的所有帧上"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuids = data.get('video_uuids')
    class_name = data.get('class_name')
    confidence_threshold = float(data.get('confidence_threshold', 0.25))
    process_all_frames = bool(data.get('process_all_frames', True))

    if not video_uuids or not isinstance(video_uuids, list):
        return jsonify({'success': False, 'message': 'video_uuids (non-empty list) is required.'}), 400
    if not isinstance(class_name, str) or not class_name.strip():
        return jsonify({'success': False, 'message': 'class_name is required and must be a string.'}), 400
    class_name = class_name.strip()
    for vu in video_uuids:
        if not database.get_video_entity(vu):
            return jsonify({'success': False, 'message': f"Video '{vu}' not found."}), 404
        with database.engine.connect() as _c:
            _v_reg = {r[0] for r in _c.execute(database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"), {"vu": vu})}
        if class_name not in _v_reg:
            return jsonify({'success': False, 'message': f"Class '{class_name}' is not registered for video '{vu}'."}), 400
        _ann_type = database.get_video_annotation_type(vu)
        if _ann_type not in ('pose', 'mixed'):
            return jsonify({
                'success': False,
                'message': (f"Pose batch apply only supports pose/mixed projects, not '{_ann_type}'; "
                            "no annotations were written.")
            }), 400

    busy = [vu for vu in video_uuids if background_tasks.active_tasks.get(vu)]
    if busy:
        return jsonify({
            'success': False,
            'message': f"The following videos currently have other tasks running: {', '.join(v[:8] for v in busy)}"
        }), 409

    task_uuid = str(uuid.uuid4())
    threading.Thread(
        target=background_tasks.apply_pose_class_to_videos_task,
        args=(task_uuid, video_uuids, class_name, confidence_threshold, app.app_context(), process_all_frames),
        name=f"ApplyPose-{task_uuid[:8]}"
    ).start()

    return jsonify({'success': True, 'task_uuid': task_uuid, 'message': 'Pose dataset-wide auto-labeling started.'})



@app.route('/api/batchApplyStatus/<task_uuid>', methods=['GET'])
def batch_apply_status_route(task_uuid):
    session = background_tasks.batch_apply_sessions.get(task_uuid)
    if not session:
        return jsonify({'success': False, 'message': 'Task not found.'}), 404
    return jsonify({'success': True, **session})


def extract_visual_feature_vector(image_bgr):
    if image_bgr is None:
        return np.zeros(72, dtype=np.float32)
    
    h, w, _ = image_bgr.shape
    aspect_ratio = float(w) / float(h) if h > 0 else 1.0
    
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()

    cv2.normalize(hist_h, hist_h)
    cv2.normalize(hist_s, hist_s)
    cv2.normalize(hist_v, hist_v)

    half_h, half_w = max(1, h // 2), max(1, w // 2)
    quad_hists = []
    for r in [0, half_h]:
        for c in [0, half_w]:
            sub_hsv = hsv[r:min(h, r+half_h), c:min(w, c+half_w)]
            if sub_hsv.size > 0:
                q_h = cv2.calcHist([sub_hsv], [0], None, [8], [0, 180]).flatten()
                cv2.normalize(q_h, q_h)
                quad_hists.append(q_h)
            else:
                quad_hists.append(np.zeros(8, dtype=np.float32))

    quad_feat = np.concatenate(quad_hists)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.float32([np.mean(edges) / 255.0])
    mean_val = np.float32([np.mean(gray) / 255.0])
    std_val = np.float32([np.std(gray) / 255.0])
    ar_feat = np.float32([np.log10(aspect_ratio)])

    return np.concatenate([hist_h, hist_s, hist_v, quad_feat, edge_density, mean_val, std_val, ar_feat])


@app.route('/api/clusterClassificationImages', methods=['POST'])
def cluster_classification_images_route():
    settings = settings_manager.load_settings()
    if not settings.get('enable_cls_model', True):
        return jsonify({'success': False, 'message': 'Classification (CLIP) features are disabled in System Settings.'}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    dataset_uuid = data.get('dataset_uuid')
    video_uuids = data.get('video_uuids')
    num_clusters = int(data.get('num_clusters', 6))
    unlabeled_only = bool(data.get('unlabeled_only', False))

    if dataset_uuid and not video_uuids:
        ds = database.get_dataset_entity(dataset_uuid)
        if ds and ds.get('video_uuids'):
            raw_v = ds.get('video_uuids')
            if isinstance(raw_v, str):
                try:
                    video_uuids = json.loads(raw_v)
                except Exception:
                    video_uuids = [raw_v]
            elif isinstance(raw_v, list):
                video_uuids = raw_v

    if isinstance(video_uuids, str):
        try:
            video_uuids = json.loads(video_uuids)
        except Exception:
            video_uuids = [video_uuids]

    if not video_uuids or not isinstance(video_uuids, list):
        return jsonify({'success': False, 'message': 'No video UUIDs provided.'}), 400

    num_clusters = max(1, min(100, num_clusters))

    frames_to_cluster = []
    all_valid_frames = []
    for vu in video_uuids:
        frames = database.get_video_frames(vu)
        for f in frames:
            ann_json = (f.get('annotations_json') or '').strip()
            has_label = False
            tags = []
            is_ambiguous = False
            if ann_json:
                try:
                    from annotation_model import AnnotationData
                    ann_data = AnnotationData.from_json(ann_json)
                    tags = ann_data.classifications or []
                    is_ambiguous = getattr(ann_data, 'is_ambiguous', False)
                    if ann_data.objects or ann_data.classifications:
                        has_label = True
                except Exception:
                    pass
            if not has_label and (f.get('bboxes_text') or '').strip():
                has_label = True
            
            f_item = {
                'video_uuid': vu,
                'frame_number': f['frame_number'],
                'tags': tags,
                'is_ambiguous': is_ambiguous,
                'has_label': has_label
            }
            all_valid_frames.append(f_item)
            if not (unlabeled_only and has_label):
                frames_to_cluster.append(f_item)

    if not frames_to_cluster:
        if unlabeled_only and all_valid_frames:
            return jsonify({'success': False, 'message': 'There are no unlabeled frames in the current video. To perform clustering on all frames, uncheck the "Unlabeled Frames Only" option.'}), 400

    if not frames_to_cluster:
        return jsonify({'success': False, 'message': 'No images found for visual clustering.'}), 400

    num_clusters = max(1, min(len(frames_to_cluster), num_clusters))

    model_name = data.get('model_name')
    use_clip = False
    try:
        import clip_model
        use_clip = True
    except Exception:
        use_clip = False

    feature_matrix = []
    valid_frames = []

    for f_item in frames_to_cluster:
        frame_path = file_storage.ensure_frame_image(f_item['video_uuid'], f_item['frame_number'])
        if os.path.exists(frame_path):
            img = cv2.imread(frame_path)
            if img is not None:
                feat = None
                if use_clip:
                    try:
                        feat = clip_model.clip_manager.extract_image_feature_vector(img, model_name=model_name)
                    except Exception as e:
                        print(f"[Cluster] CLIP feature extraction failed, falling back to HSV: {e}")
                if feat is None:
                    feat = extract_visual_feature_vector(img)
                feature_matrix.append(feat)
                f_item['original_url'] = f"/media/annotated_frame/{f_item['video_uuid']}/{f_item['frame_number']}.jpg"
                valid_frames.append(f_item)

    if not feature_matrix:
        return jsonify({'success': False, 'message': 'Failed to load frame images for feature extraction.'}), 404

    feature_matrix = np.array(feature_matrix, dtype=np.float32)
    num_clusters = max(1, min(len(feature_matrix), num_clusters))

    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=5)
    cluster_labels = kmeans.fit_predict(feature_matrix)

    clusters_dict = {c_idx: [] for c_idx in range(num_clusters)}
    for idx, c_idx in enumerate(cluster_labels):
        clusters_dict[int(c_idx)].append(valid_frames[idx])

    result_clusters = []
    for c_idx in range(num_clusters):
        items = clusters_dict[c_idx]
        if items:
            result_clusters.append({
                'cluster_id': c_idx,
                'count': len(items),
                'images': items
            })

    result_clusters.sort(key=lambda c: c['count'], reverse=True)

    return jsonify({
        'success': True,
        'total_images': len(valid_frames),
        'num_clusters': len(result_clusters),
        'clusters': result_clusters
    })


@app.route('/api/getClipModels', methods=['GET', 'POST'])
def get_clip_models_route():
    try:
        import clip_model
        models = clip_model.clip_manager.get_available_models()
        active = clip_model.clip_manager.active_model_name or (models[0] if models else None)
        return jsonify({
            'success': True,
            'models': models,
            'active_model': active
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/applyClipZeroShot', methods=['POST'])
def apply_clip_zero_shot_route():
    """
    Run CLIP zero-shot pre-annotation for a video or dataset
    """
    settings = settings_manager.load_settings()
    if not settings.get('enable_cls_model', True):
        return jsonify({'success': False, 'message': 'Classification (CLIP) features are disabled in System Settings.'}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    dataset_uuid = data.get('dataset_uuid')
    video_uuids = data.get('video_uuids')
    candidate_classes = data.get('candidate_classes', [])
    confidence_threshold = float(data.get('confidence_threshold', 0.40))
    prompt_template = data.get('prompt_template', 'a photo of a {}')
    model_name = data.get('model_name')
    unlabeled_only = bool(data.get('unlabeled_only', True))

    if dataset_uuid and not video_uuids:
        ds = database.get_dataset_entity(dataset_uuid)
        if ds and ds.get('video_uuids'):
            raw_v = ds.get('video_uuids')
            if isinstance(raw_v, str):
                try:
                    video_uuids = json.loads(raw_v)
                except Exception:
                    video_uuids = [raw_v]
            elif isinstance(raw_v, list):
                video_uuids = raw_v

    if isinstance(video_uuids, str):
        try:
            video_uuids = json.loads(video_uuids)
        except Exception:
            video_uuids = [video_uuids]

    if not video_uuids or not isinstance(video_uuids, list):
        return jsonify({'success': False, 'message': 'No video UUIDs provided.'}), 400

    if not candidate_classes or not isinstance(candidate_classes, list):
        return jsonify({'success': False, 'message': 'Candidate classes list is required.'}), 400

    for vu in video_uuids:
        _atype = database.get_video_annotation_type(vu)
        if _atype not in ('classification', 'mixed'):
            return jsonify({'success': False, 'message': (
                f"CLIP zero-shot writes classification tags and requires a "
                f"classification or mixed project; video '{vu}' is '{_atype}'.")}), 400

    try:
        import clip_model
    except Exception as e:
        return jsonify({'success': False, 'message': f'CLIP module unavailable: {e}'}), 500

    target_frames = []
    all_frames_list = []
    from annotation_model import AnnotationData

    for vu in video_uuids:
        frames = database.get_video_frames(vu)
        for f in frames:
            # One labeled definition: aj authoritative, corrupt counts
            # as labeled and is never overwritten.
            has_label = database.frame_row_is_labeled(
                f.get('annotations_json'), f.get('bboxes_text'),
                f.get('tags'))

            f_obj = {'video_uuid': vu, 'frame_number': f['frame_number']}
            all_frames_list.append(f_obj)
            if not (unlabeled_only and has_label):
                target_frames.append(f_obj)

    if not target_frames:
        if unlabeled_only and all_frames_list:
            return jsonify({'success': False, 'message': 'There are no unlabeled frames in the selected videos. To process all frames, uncheck the "Unlabeled Frames Only" option.'}), 400

    if not target_frames:
        return jsonify({'success': False, 'message': 'No matching frames found for zero-shot pre-annotation.'}), 404

    updated_count = 0
    predictions_summary = []

    for item in target_frames:
        vu = item['video_uuid']
        fn = item['frame_number']
        frame_path = file_storage.ensure_frame_image(vu, fn)
        if os.path.exists(frame_path):
            img = cv2.imread(frame_path)
            if img is not None:
                preds = clip_model.clip_manager.predict_zero_shot(
                    img, candidate_classes, prompt_template=prompt_template, model_name=model_name
                )
                if preds and preds[0]['score'] >= confidence_threshold:
                    top_class = preds[0]['class_name']
                    top_score = preds[0]['score']

                    # Strict/materialized load: legacy text/tags keep
                    # their shape, corrupt aj fails instead of being
                    # overwritten, projection lines are not duplicated.
                    ann_data, _load_err = database.load_frame_ann_data(
                        vu, fn, database.get_video_annotation_type(vu))
                    if _load_err:
                        return jsonify({'success': False, 'message': (
                            f"CLIP zero-shot skipped corrupt frame "
                            f"'{vu}'/{fn}: {_load_err}"),
                            'updated_count': updated_count}), 400

                    if top_class not in ann_data.classifications:
                        ann_data.classifications.append(top_class)
                        zs_meta = database.get_frame_annotations_meta(vu, fn)
                        zs_res = database.save_frame_annotations(vu, fn, ann_data.to_json(), expected_version=zs_meta.get('version', 1))
                        if isinstance(zs_res, dict) and zs_res.get('conflict'):
                            return jsonify(zs_res), 409
                        if isinstance(zs_res, dict) and zs_res.get('success') is False:
                            return jsonify({'success': False, 'message': (
                                f"CLIP zero-shot save failed for video '{vu}' "
                                f"frame {fn}: {zs_res.get('message', zs_res)}"),
                                'updated_count': updated_count}), 400
                        updated_count += 1
                        predictions_summary.append({
                            'video_uuid': vu,
                            'frame_number': fn,
                            'top_class': top_class,
                            'confidence': round(top_score, 4)
                        })

    return jsonify({
        'success': True,
        'total_scanned': len(target_frames),
        'updated_count': updated_count,
        'predictions': predictions_summary[:50]
    })


@app.route('/api/findSimilarClassificationImages', methods=['POST'])
def find_similar_classification_images_route():
    """
    Find top-K visually & semantically similar frames using CLIP embeddings
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    query_video_uuid = data.get('query_video_uuid')
    query_frame_number = data.get('query_frame_number')
    dataset_uuid = data.get('dataset_uuid')
    video_uuids = data.get('video_uuids')
    similarity_threshold = float(data.get('similarity_threshold', 0.70))
    top_k = int(data.get('top_k', 30))
    model_name = data.get('model_name')

    if not query_video_uuid or query_frame_number is None:
        return jsonify({'success': False, 'message': 'query_video_uuid and query_frame_number are required.'}), 400

    if dataset_uuid and not video_uuids:
        ds = database.get_dataset_entity(dataset_uuid)
        if ds and ds.get('video_uuids'):
            raw_v = ds.get('video_uuids')
            if isinstance(raw_v, str):
                try:
                    video_uuids = json.loads(raw_v)
                except Exception:
                    video_uuids = [raw_v]
            elif isinstance(raw_v, list):
                video_uuids = raw_v

    if isinstance(video_uuids, str):
        try:
            video_uuids = json.loads(video_uuids)
        except Exception:
            video_uuids = [video_uuids]

    if not video_uuids:
        video_uuids = [query_video_uuid]

    try:
        import clip_model
    except Exception as e:
        return jsonify({'success': False, 'message': f'CLIP module unavailable: {e}'}), 500

    query_img_path = file_storage.ensure_frame_image(query_video_uuid, int(query_frame_number))
    if not os.path.exists(query_img_path):
        return jsonify({'success': False, 'message': 'Query frame image not found on disk.'}), 404

    query_img = cv2.imread(query_img_path)
    if query_img is None:
        return jsonify({'success': False, 'message': 'Failed to read query frame image.'}), 400

    query_vec = clip_model.clip_manager.extract_image_feature_vector(query_img, model_name=model_name)

    matches = []
    for vu in video_uuids:
        frames = database.get_video_frames(vu)
        for f in frames:
            fn = f['frame_number']
            if vu == query_video_uuid and fn == int(query_frame_number):
                continue
            frame_path = file_storage.ensure_frame_image(vu, fn)
            if os.path.exists(frame_path):
                img = cv2.imread(frame_path)
                if img is not None:
                    target_vec = clip_model.clip_manager.extract_image_feature_vector(img, model_name=model_name)
                    sim = float(np.dot(query_vec, target_vec))
                    if sim >= similarity_threshold:
                        matches.append({
                            'video_uuid': vu,
                            'frame_number': fn,
                            'similarity': round(sim, 4),
                            'original_url': f"/media/annotated_frame/{vu}/{fn}.jpg"
                        })

    matches.sort(key=lambda x: x['similarity'], reverse=True)
    matches = matches[:top_k]

    return jsonify({
        'success': True,
        'count': len(matches),
        'matches': matches
    })


@app.route('/api/batchTagClusterImages', methods=['POST'])
def batch_tag_cluster_images_route():
    """
    一键批量给指定图片列表打上 Classification Tag
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    target_images = data.get('target_images', [])
    tag_name = (data.get('tag_name') or '').strip()

    if not target_images or not isinstance(target_images, list):
        return jsonify({'success': False, 'message': 'target_images must be a non-empty list.'}), 400
    if not tag_name:
        return jsonify({'success': False, 'message': 'tag_name is required.'}), 400
    user = get_current_user()
    is_admin = bool(user and user.get('role') == 'admin')
    username = user.get('username') if user else 'anonymous'
    if not is_admin:
        for item in target_images:
            _vu = item.get('video_uuid') if isinstance(item, dict) else None
            if _vu:
                with database.engine.connect() as _c:
                    _v_reg = {r[0] for r in _c.execute(database.text("SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"), {"vu": _vu})}
                if tag_name not in _v_reg:
                    return jsonify({'success': False, 'message': f"Class '{tag_name}' is not registered for video '{_vu}'."}), 400
    updates = []
    for item in target_images:
        if not isinstance(item, dict):
            return jsonify({'success': False, 'message': 'Each target_image must be an object.'}), 400
        vu = item.get('video_uuid')
        fn = item.get('frame_number')
        if not vu or fn is None:
            return jsonify({'success': False, 'message': 'Each target_image requires video_uuid and frame_number.'}), 400
        # Frame classifications are a cross-type frame attribute
        # (tags projection), so manual batch tagging is not limited to
        # classification/mixed projects.
        try:
            fn_int = int(fn)
            exp_ver = _resolve_frame_expected_version(data, vu, fn_int, item=item)
        except (TypeError, ValueError) as exc:
            return jsonify({'success': False, 'message': str(exc)}), 400

        def _mut_tag(ann_data, _tag=tag_name):
            if _tag in ann_data.classifications:
                return None
            ann_data.classifications.append(_tag)
            return ann_data

        updates.append((vu, fn_int, exp_ver, _mut_tag))

    # batchTag is a label operation: report ghost labels on touched frames
    # for every role, even on a no-op for a user already warned once.
    batch_res = database.apply_atomic_frame_updates(updates, user=username, auto_register_classes=is_admin, always_report_skipped=True)
    if not batch_res.get('success'):
        code = 409 if batch_res.get('conflict') else (404 if batch_res.get('not_found') else 400)
        return jsonify(batch_res), code
    updated_count = batch_res.get('updated_count', 0)

    return jsonify({
        'success': True,
        'updated_count': updated_count,
        'tag_name': tag_name,
        'message': f"Successfully tagged {updated_count} images as '{tag_name}'.",
        **_warning_fields(batch_res),
    })


@app.route('/api/flagAmbiguousCluster', methods=['POST'])
def flag_ambiguous_cluster_route():
    """
    一键标记/取消标记某个 Cluster 下的所有图片为"有歧义(Needs Review/Disambiguation)"
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    target_images = data.get('target_images', [])
    if 'is_ambiguous' in data:
        raw_flag = data.get('is_ambiguous')
    elif 'flag_status' in data:
        raw_flag = data.get('flag_status')
    else:
        raw_flag = True
    if not isinstance(raw_flag, bool):
        return jsonify({'success': False, 'message': 'Invalid is_ambiguous/flag_status: must be a boolean.'}), 400
    is_ambiguous = raw_flag

    if not target_images or not isinstance(target_images, list):
        return jsonify({'success': False, 'message': 'target_images must be a non-empty list.'}), 400

    user = get_current_user()
    username = user.get('username') if user else 'anonymous'
    updates = []
    for item in target_images:
        if not isinstance(item, dict):
            return jsonify({'success': False, 'message': 'Each target_image must be an object.'}), 400
        vu = item.get('video_uuid')
        fn = item.get('frame_number')
        if not vu or fn is None:
            return jsonify({'success': False, 'message': 'Each target_image requires video_uuid and frame_number.'}), 400
        try:
            fn_int = int(fn)
            exp_ver = _resolve_frame_expected_version(data, vu, fn_int, item=item)
        except (TypeError, ValueError) as exc:
            return jsonify({'success': False, 'message': str(exc)}), 400

        def _mut_amb(ann_data, _amb=is_ambiguous):
            ann_data.is_ambiguous = _amb
            return ann_data

        updates.append((vu, fn_int, exp_ver, _mut_amb))

    batch_res = database.apply_atomic_frame_updates(updates, user=username)
    if not batch_res.get('success'):
        code = 409 if batch_res.get('conflict') else (404 if batch_res.get('not_found') else 400)
        return jsonify(batch_res), code
    updated_count = batch_res.get('updated_count', 0)

    return jsonify({
        'success': True,
        'updated_count': updated_count,
        'is_ambiguous': is_ambiguous,
        'message': f"Successfully {'flagged' if is_ambiguous else 'unflagged'} {updated_count} images as ambiguous.",
        **_warning_fields(batch_res)
    })


@app.route('/api/getAmbiguousFrames/<video_uuid>', methods=['GET'])
def get_ambiguous_frames_route(video_uuid):
    """
    获取某视频中被标记为"有歧义"的所有帧列表，供前端消歧义过滤器跳转
    """
    frames = database.get_video_frames(video_uuid)
    ambiguous_frames = []
    from annotation_model import AnnotationData
    for f in frames:
        ann_json = (f.get('annotations_json') or '').strip()
        if ann_json:
            try:
                ann_data = AnnotationData.from_json(ann_json)
                if getattr(ann_data, 'is_ambiguous', False):
                    ambiguous_frames.append(f['frame_number'])
            except Exception:
                pass
    return jsonify({
        'success': True,
        'video_uuid': video_uuid,
        'count': len(ambiguous_frames),
        'ambiguous_frames': ambiguous_frames
    })


@app.route('/api/datasetsContainingVideo/<video_uuid>', methods=['GET'])
def datasets_containing_video_route(video_uuid):
    """
    给"应用到数据集"的前端选择器用: 找出哪些已创建的数据集包含这个视频。一个视频可能
    属于 0 个、1 个或多个数据集（数据集是"选一批已标注视频打包导出"的快照，和视频不是
    一对一关系）。前端可以用这个列表给用户一个选择器；如果返回空列表，前端应该退化成
    "只应用到当前视频"或者提示用户先创建/选择数据集。
    """
    matching = []
    for ds in database.get_dataset_list():
        try:
            ds_video_uuids = json.loads(ds.get('video_uuids') or '[]')
        except (TypeError, ValueError):
            ds_video_uuids = []
        if video_uuid in ds_video_uuids:
            matching.append({
                'dataset_uuid': ds['dataset_uuid'],
                'description': ds.get('description'),
                'video_uuids': ds_video_uuids,
            })
    return jsonify({'success': True, 'datasets': matching})


@app.route('/startSam2Tracking', methods=['POST'])
def start_sam2_tracking():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    raw_start = data.get('start_frame')
    raw_end = data.get('end_frame')
    init_bboxes_text = data.get('init_bboxes_text')

    if not all([video_uuid, raw_start is not None, raw_end is not None, init_bboxes_text]):
        return jsonify({'success': False, 'message': 'Missing required data for tracking.'}), 400
    if not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404

    if isinstance(raw_start, bool) or isinstance(raw_end, bool):
        return jsonify({'success': False, 'message': 'start_frame and end_frame must be integers.'}), 400
    try:
        start_frame = int(raw_start)
        end_frame = int(raw_end)
    except (ValueError, TypeError):
        return jsonify({'success': False, 'message': 'start_frame and end_frame must be integers.'}), 400
    if start_frame < 0 or end_frame < start_frame:
        return jsonify({'success': False, 'message': 'Invalid frame segment: require 0 <= start_frame <= end_frame.'}), 400
    if not database.get_frame_row(video_uuid, start_frame) or not database.get_frame_row(video_uuid, end_frame):
        return jsonify({'success': False, 'message': 'Start or end frame not found.'}), 404
    try:
        from ultralytics_sam_tasks import get_sam_model
        if not get_sam_model():
            return jsonify(
                {'success': False, 'message': 'SAM model is disabled in system settings to save resources.'}), 501
    except ImportError:
        return jsonify({'success': False, 'message': 'SAM features are not installed on server.'}), 501

    if background_tasks.active_tasks.get(video_uuid):
        return jsonify(
            {'success': False, 'message': 'Another task (extraction or tracking) is already running for this video.'})

    tracker_uuid = str(uuid.uuid4().hex)

    threading.Thread(target=background_tasks.start_sam2_tracking_task, args=(
        video_uuid, tracker_uuid, start_frame, end_frame, init_bboxes_text
    ), name=f"SAM-Tracker-{video_uuid[:6]}").start()

    return jsonify({'success': True, 'tracker_uuid': tracker_uuid})




@app.route('/startSam2BatchTracking', methods=['POST'])
def start_sam2_batch_tracking():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    raw_start = data.get('start_frame')
    raw_end = data.get('end_frame')
    init_bboxes_text = data.get('init_bboxes_text')

    if not all([video_uuid, raw_start is not None, raw_end is not None, init_bboxes_text]):
        return jsonify({'success': False, 'message': 'Missing required data for batch tracking.'}), 400
    if not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404

    if isinstance(raw_start, bool) or isinstance(raw_end, bool):
        return jsonify({'success': False, 'message': 'start_frame and end_frame must be integers.'}), 400
    try:
        start_frame = int(raw_start)
        end_frame = int(raw_end)
    except (ValueError, TypeError):
        return jsonify({'success': False, 'message': 'start_frame and end_frame must be integers.'}), 400
    if start_frame < 0 or end_frame < start_frame:
        return jsonify({'success': False, 'message': 'Invalid frame segment: require 0 <= start_frame <= end_frame.'}), 400
    if not database.get_frame_row(video_uuid, start_frame) or not database.get_frame_row(video_uuid, end_frame):
        return jsonify({'success': False, 'message': 'Start or end frame not found.'}), 404
    try:
        from ultralytics_sam_tasks import get_sam_model
        if not get_sam_model():
            return jsonify(
                {'success': False, 'message': 'SAM model is disabled in system settings to save resources.'}), 501
    except ImportError:
        return jsonify({'success': False, 'message': 'SAM features are not installed on server.'}), 501

    if background_tasks.active_tasks.get(video_uuid):
        return jsonify(
            {'success': False, 'message': 'Another task (extraction or tracking) is already running for this video.'})

    tracker_uuid = str(uuid.uuid4().hex)

    threading.Thread(target=background_tasks.start_sam2_batch_tracking_task, args=(
        video_uuid, tracker_uuid, start_frame, end_frame, init_bboxes_text
    ), name=f"SAM-Batch-Tracker-{video_uuid[:6]}").start()

    return jsonify({'success': True, 'tracker_uuid': tracker_uuid})


@app.route('/streamSam2Tracking/<tracker_uuid>')
def stream_sam2_tracking(tracker_uuid):
    def generate_events():
        waited = 0
        max_wait_ticks = 30  # 3.0s bounded wait prevents hanging worker threads forever
        while tracker_uuid not in background_tasks.tracking_sessions and waited < max_wait_ticks:
            time.sleep(0.1)
            waited += 1

        session = background_tasks.tracking_sessions.get(tracker_uuid)
        if not session:
            error_event = {"event": "error", "message": "Tracking session not found or failed to start."}
            yield f"data: {json.dumps(error_event)}\n\n"
            return

        last_sent_frame = -1
        try:
            while True:
                status = session.get('status', 'STARTING')
                sorted_frames = sorted([k for k in session.get('results', {}).keys() if k > last_sent_frame])

                for frame_num in sorted_frames:
                    result_data = {
                        "event": "update",
                        "frame_number": frame_num,
                        "bboxes_text": session['results'][frame_num],
                        "objects": session.get('object_results', {}).get(frame_num, []),
                        "progress": session.get('progress', 0),
                        "total": session.get('total', 0)
                    }
                    yield f"data: {json.dumps(result_data)}\n\n"
                    last_sent_frame = frame_num

                if status in ['COMPLETED', 'STOPPED', 'FAILED']:
                    final_event = {"event": status.lower(), "message": session.get('message', '')}
                    yield f"data: {json.dumps(final_event)}\n\n"
                    break

                time.sleep(0.2)
        except GeneratorExit:
            logging.info(f"Client disconnected from SSE stream for tracker {tracker_uuid}")
        finally:
            logging.info(f"SSE stream for tracker {tracker_uuid} is closing.")

    return Response(generate_events(), mimetype='text/event-stream')


@app.route('/api/tracking/saveResults', methods=['POST'])
def save_tracking_results_route():
    """Merge tracked objects into frames without shape downgrade.

    Body: {video_uuid, results: {frame_number: [prediction, ...]},
           type_by_id: {object_id: original_shape_type}}
    Same-id objects are replaced; all other objects/classifications on
    each frame are preserved.  Unsupported/degenerate objects are
    skipped and counted in the response, never written as bbox text.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    results = data.get('results')
    type_by_id = data.get('type_by_id') or {}
    if not video_uuid or not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    if not isinstance(results, dict) or not results:
        return jsonify({'success': False, 'message': 'results (non-empty object) is required.'}), 400
    if not isinstance(type_by_id, dict):
        return jsonify({'success': False, 'message': 'type_by_id must be an object.'}), 400
    stats = background_tasks.save_tracking_results(video_uuid, results, type_by_id)
    return jsonify({'success': stats['save_failures'] == 0, **stats})


@app.route('/stopSam2Tracking', methods=['POST'])
def stop_sam2_tracking():
    _payload = request.get_json(silent=True)
    if not isinstance(_payload, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        _payload = {}
    tracker_uuid = _payload.get('tracker_uuid')
    if not tracker_uuid or tracker_uuid not in background_tasks.tracking_sessions:
        return jsonify({'success': False, 'message': 'Tracker not found.'}), 404
    session = background_tasks.tracking_sessions[tracker_uuid]
    session['stop_requested'] = True
    logging.info(f"Stop request received for SAM tracking session {tracker_uuid}")
    return jsonify({'success': True})


@app.route('/prepareToStartTracking', methods=['POST'])
def prepare_to_start_tracking():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    if not video_uuid or not database.get_video_entity(video_uuid):
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    _atype = database.get_video_annotation_type(video_uuid)
    if _atype not in ('detection', 'mixed'):
        return jsonify({'success': False, 'message': (
            f"Legacy OpenCV tracking only produces bounding boxes and "
            f"requires a detection or mixed project; this project is "
            f"'{_atype}'. Use SAM2 tracking to preserve shape type.")}), 400
    if background_tasks.active_tasks.get(video_uuid):
        return jsonify(
            {'success': False, 'message': 'Another task (extraction or tracking) is already running for this video.'})
    tracker_uuid = str(uuid.uuid4().hex)
    tracker_name = data.get('tracker_name') or 'kcf'
    try:
        scale = float(data.get('scale') or 1.0)
        if not math.isfinite(scale):
            raise ValueError('non-finite')
        init_frame_number = int(data.get('init_frame_number') or 0)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid scale or init_frame_number.'}), 400
    init_bboxes_text = data.get('init_bboxes_text') or ''
    threading.Thread(target=background_tasks.start_tracking_task, args=(
        video_uuid, tracker_uuid, tracker_name,
        scale, init_frame_number,
        init_bboxes_text,
    ), name=f"Tracker-{video_uuid[:6]}").start()
    return jsonify({'success': True, 'tracker_uuid': tracker_uuid})


@app.route('/retrieveTrackedBboxes', methods=['POST'])
def retrieve_tracked_bboxes():
    _payload = request.get_json(silent=True)
    if not isinstance(_payload, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        _payload = {}
    tracker_uuid = _payload.get('tracker_uuid')
    session = background_tasks.tracking_sessions.get(tracker_uuid)
    if session:
        session['last_client_update'] = time.time()
        return jsonify({
            'success': True, 'tracker_failed': session['status'] in ['FAILED', 'TIMED OUT'],
            'frame_number': session.get('current_frame'), 'bboxes_text': session.get('bboxes_text'),
            'skipped_degenerate': session.get('skipped_degenerate', 0),
        })
    return jsonify({'success': False, 'tracker_failed': True, 'message': 'Tracking session not found.'}), 404


@app.route('/continueTracking', methods=['POST'])
def continue_tracking():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    tracker_uuid = data.get('tracker_uuid')
    ct_vu = data.get('video_uuid')
    fn_raw = data.get('frame_number')
    if not tracker_uuid or not ct_vu or fn_raw is None:
        return jsonify({'success': False, 'message': 'tracker_uuid, video_uuid and frame_number are required.'}), 400
    try:
        ct_fn = int(fn_raw)
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Invalid frame_number.'}), 400
    session = background_tasks.tracking_sessions.get(tracker_uuid)
    if not session or session.get('status') != 'RUNNING':
        return jsonify({'success': False, 'message': 'Tracking session not found or not running.'}), 404
    if session.get('video_uuid') and session.get('video_uuid') != ct_vu:
        return jsonify({'success': False, 'message': 'Tracking session does not belong to this video.'}), 403
    if not database.get_frame_row(ct_vu, ct_fn):
        return jsonify({'success': False, 'message': 'Frame not found.'}), 404
    try:
        ct_exp = parse_strict_expected_version(data.get('expected_version'), required=True)
    except ValueError as exc:
        return jsonify({'success': False, 'message': str(exc)}), 400
    _atype = database.get_video_annotation_type(ct_vu)
    if _atype not in ('detection', 'mixed'):
        return jsonify({'success': False, 'message': (
            f"Legacy OpenCV tracking only produces bounding boxes and "
            f"requires a detection or mixed project; this project is "
            f"'{_atype}'.")}), 400
    ct_res = database.save_frame_bboxes(ct_vu, ct_fn, data.get('bboxes_text'), expected_version=ct_exp)
    if isinstance(ct_res, dict) and ct_res.get('conflict'):
        return jsonify(ct_res), 409
    if isinstance(ct_res, dict) and not ct_res.get('success', False):
        return jsonify(ct_res), 404 if ct_res.get('not_found') else 400
    session['last_client_update'] = time.time()
    session['bboxes_text'] = ct_res.get('bboxes_text', '') if isinstance(ct_res, dict) else ''
    session['current_frame'] = ct_fn + 1
    return jsonify({'success': True,
                    'bboxes_text': session['bboxes_text'],
                    'version': ct_res.get('version') if isinstance(ct_res, dict) else None,
                    **_warning_fields(ct_res)})


@app.route('/stopTracking', methods=['POST'])
def stop_tracking():
    _payload = request.get_json(silent=True)
    if not isinstance(_payload, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        _payload = {}
    tracker_uuid = _payload.get('tracker_uuid')
    if not tracker_uuid or tracker_uuid not in background_tasks.tracking_sessions:
        return jsonify({'success': False, 'message': 'Tracker session not found.'}), 404
    background_tasks.tracking_sessions[tracker_uuid]['stop_requested'] = True
    return jsonify({'success': True})


@app.route('/listDatasets', methods=['GET'])
def list_datasets():
    datasets = database.get_dataset_list()
    return jsonify({'datasets': [sanitize_dict(d) for d in datasets]})


@app.route('/createDataset', methods=['POST'])
def create_dataset():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    desc = data.get('description')
    video_uuids = data.get('video_uuids')
    try:
        eval_percent = float(data.get('eval_percent', 20.0))
        test_percent = float(data.get('test_percent', 10.0))
    except (TypeError, ValueError):
        return jsonify({'success': False, 'message': 'eval_percent and test_percent must be numbers.'}), 400
    export_format = data.get('export_format', 'yolo_v8_detect')
    augmentation_options = data.get('augmentation_options', {})
    export_options = data.get('export_options', {})
    if 'multilabel_strategy' in data and 'multilabel_strategy' not in export_options:
        export_options['multilabel_strategy'] = data['multilabel_strategy']

    if not isinstance(desc, str):
        return jsonify({'success': False, 'message': 'Dataset description must be a string.'}), 400
    is_valid, message = validate_description(desc, [d['description'] for d in database.get_dataset_list()])
    if not is_valid:
        return jsonify({'success': False, 'message': message}), 400
    if not isinstance(video_uuids, list) or len(video_uuids) == 0 or any(not isinstance(v, str) or not v.strip() for v in video_uuids):
        return jsonify({'success': False, 'message': 'Please select at least one valid video.'}), 400
    deduped_video_uuids = list(dict.fromkeys(video_uuids))
    duplicate_count = len(video_uuids) - len(deduped_video_uuids)
    video_uuids = deduped_video_uuids
    for vu in video_uuids:
        if not database.get_video_entity(vu):
            return jsonify({'success': False, 'message': f'Video {vu} not found.'}), 404

    create_time = int(time.time() * 1000)
    dataset_uuid = database.create_dataset_entry(desc, video_uuids, create_time, eval_percent, test_percent, export_format, export_options, augmentation_options)

    threading.Thread(target=background_tasks.create_dataset_task, args=(
        dataset_uuid, video_uuids, eval_percent, test_percent, export_format, augmentation_options, export_options
    ), name=f"Dataset-{dataset_uuid[:6]}").start()

    resp = {'success': True, 'dataset_uuid': dataset_uuid}
    if duplicate_count:
        resp['warnings'] = [f"Removed {duplicate_count} duplicate video_uuid(s) from the dataset selection."]
        resp['duplicate_video_uuids_removed'] = duplicate_count
    return jsonify(resp)


@app.route('/regenerateDataset', methods=['POST'])
def regenerate_dataset():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    dataset_uuid = data.get('dataset_uuid')
    if not dataset_uuid:
        return jsonify({'success': False, 'message': 'Dataset UUID is required.'}), 400

    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        return jsonify({'success': False, 'message': 'Dataset not found.'}), 404

    file_storage.delete_dataset_files(dataset_uuid)
    database.update_dataset_status(dataset_uuid, 'PENDING')
    video_uuids = json.loads(dataset['video_uuids'])
    eval_percent = dataset.get('eval_percent')
    test_percent = dataset.get('test_percent')
    export_format = dataset.get('export_format', 'yolo_v8_detect')
    export_options = dataset.get('export_options', {})

    new_aug = data.get('augmentation_options')
    if new_aug is not None:
        augmentation_options = new_aug
        database.update_dataset_augmentation_options(dataset_uuid, augmentation_options)
    else:
        augmentation_options = dataset.get('augmentation_options') or {'enabled': False}

    threading.Thread(target=background_tasks.create_dataset_task, args=(
        dataset_uuid, video_uuids, eval_percent, test_percent, export_format, augmentation_options, export_options
    ), name=f"Dataset-Regen-{dataset_uuid[:6]}").start()

    return jsonify({'success': True, 'message': 'Dataset regeneration started.'})


@app.route('/api/dataset/<dataset_uuid>/augmentation_options', methods=['POST'])
def update_dataset_augmentation(dataset_uuid):
    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        return jsonify({'success': False, 'message': 'Dataset not found.'}), 404

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    aug_options = data.get('augmentation_options', {})
    database.update_dataset_augmentation_options(dataset_uuid, aug_options)
    return jsonify({'success': True, 'message': 'Augmentation options updated.'})


@app.route('/api/export_formats', methods=['GET'])
def get_export_formats():
    from exporters import ExporterRegistry
    existing = ExporterRegistry.list_all()
    import formats
    known = {item['key'] for item in existing}
    combined = list(existing)
    for item in formats.get_export_formats():
        if item['key'] in known:
            continue
        combined.append({
            'key': item['key'],
            'name': item['name'],
            'types': ['detection', 'segmentation', 'pose', 'obb', 'classification', 'mixed'],
            'group': item.get('group'),
            'media': item.get('media'),
            'native': item.get('native', False),
            'description': item.get('description', ''),
        })
    return jsonify({'success': True, 'formats': combined})


@app.route('/api/import_formats', methods=['GET'])
def get_import_formats_route():
    import formats
    return jsonify({
        'success': True,
        'formats': formats.get_import_formats(),
        'count': len(formats.get_import_formats()),
        'total_registered': formats.format_count(),
    })


def _safe_extract_zip(zip_path, target_dir):
    import zipfile
    MAX_FILES = 50000
    MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
    MAX_SINGLE_FILE = 512 * 1024 * 1024
    MAX_RATIO = 100.0
    os.makedirs(target_dir, exist_ok=True)
    root = os.path.realpath(target_dir)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        infos = zf.infolist()
        if len(infos) > MAX_FILES:
            raise ValueError(f"Archive contains too many files ({len(infos)} > {MAX_FILES})")
        total_bytes = 0
        for member in infos:
            name = member.filename.replace('\\', '/')
            if not name or '\x00' in name or name.startswith('/') or '..' in name.split('/') or (':' in name.split('/')[0]):
                raise ValueError(f"Unsafe path in archive: {member.filename}")
            if member.file_size > MAX_SINGLE_FILE:
                raise ValueError(f"Archive entry too large: {member.filename} ({member.file_size} bytes)")
            if member.compress_size > 0 and member.file_size > 10 * 1024 * 1024:
                if (member.file_size / float(member.compress_size)) > MAX_RATIO:
                    raise ValueError(f"Suspicious compression ratio (possible zip bomb): {member.filename}")
            total_bytes += max(0, member.file_size)
            if total_bytes > MAX_TOTAL_BYTES:
                raise ValueError("Archive uncompressed total size exceeds limit.")
            dest = file_storage.safe_join(root, *name.split('/'))
            if os.path.commonpath([root, dest]) != root:
                raise ValueError(f"Unsafe path in archive: {member.filename}")
        zf.extractall(root)
    return root


def _run_import_job(job_uuid, format_key, source_path, options):
    import formats.service as import_service
    cleanup_path = options.pop('_cleanup_path', None)
    try:
        database.update_import_job(job_uuid, status="RUNNING", message="Parsing annotations...")
        result = import_service.import_from_source(format_key, source_path, options)
        database.update_import_job(
            job_uuid, status="COMPLETED", message="Import completed",
            result=result, warnings=result.get("warnings", []))
        return result
    except Exception as exc:
        logging.error(f"Import job {job_uuid} failed: {exc}", exc_info=True)
        database.update_import_job(job_uuid, status="FAILED", message=str(exc))
        raise
    finally:
        if cleanup_path and os.path.exists(cleanup_path):
            try:
                if os.path.isdir(cleanup_path):
                    shutil.rmtree(cleanup_path, ignore_errors=True)
                else:
                    os.remove(cleanup_path)
            except OSError:
                pass


@app.route('/api/import_annotations', methods=['POST'])
def api_import_annotations():
    """Import annotations from 60+ industrial formats.

    JSON body: {"format": "auto|cvat_xml|...", "path": "...", "target_video_uuid": "...",
                "merge_mode": "replace|merge", "frame_offset": 0, "project_name": "...",
                "max_frames": 0, "sync": false}
    Multipart: file field ``archive`` (zip) plus the same form fields.
    """
    options: Dict[str, Any] = {}
    cleanup_path = None
    if request.files and request.files.get('archive'):
        upload = request.files['archive']
        temp_root = os.path.join(config.STORAGE_DIR, 'tmp_import', uuid.uuid4().hex)
        os.makedirs(temp_root, exist_ok=True)
        import re as _re
        raw_name = os.path.basename(upload.filename or 'import.zip')
        safe_name = _re.sub(r'[^A-Za-z0-9._-]', '_', raw_name).strip(' .') or 'import.zip'
        archive_path = file_storage.safe_join(temp_root, safe_name)
        upload.save(archive_path)
        try:
            extracted = _safe_extract_zip(archive_path, os.path.join(temp_root, 'extracted'))
        except Exception as exc:
            shutil.rmtree(temp_root, ignore_errors=True)
            return jsonify({'success': False, 'message': f'Invalid archive: {exc}'}), 400
        source_path = extracted
        cleanup_path = temp_root
        format_key = request.form.get('format') or 'auto'
        target_video_uuid = request.form.get('target_video_uuid') or None
        merge_mode = request.form.get('merge_mode') or 'replace'
        project_name = request.form.get('project_name') or ''
        try:
            frame_offset = int(request.form.get('frame_offset') or 0)
            max_frames = int(request.form.get('max_frames') or 0)
        except ValueError:
            frame_offset, max_frames = 0, 0
        sync = str(request.form.get('sync', '')).lower() in ('1', 'true', 'yes')
        options = {
            'target_video_uuid': target_video_uuid, 'merge_mode': merge_mode,
            'frame_offset': frame_offset, 'max_frames': max_frames,
            'project_name': project_name, 'dataset_name': project_name,
        }
    else:
        data = request.get_json(silent=True) or {}
        format_key = data.get('format') or 'auto'
        source_path = data.get('path') or data.get('source_path')
        sync = bool(data.get('sync', False))
        options = {
            'target_video_uuid': data.get('target_video_uuid'),
            'merge_mode': data.get('merge_mode') or 'replace',
            'frame_offset': int(data.get('frame_offset') or 0),
            'max_frames': int(data.get('max_frames') or 0),
            'project_name': data.get('project_name') or data.get('dataset_name') or '',
            'dataset_name': data.get('project_name') or data.get('dataset_name') or '',
            'datumaro_options': data.get('datumaro_options') or {},
            'classes': data.get('classes'),
        }
    if not source_path:
        return jsonify({'success': False, 'message': 'source path is required'}), 400
    if not os.path.exists(source_path):
        return jsonify({'success': False, 'message': f'Source path not found: {source_path}'}), 404
    if options.get('target_video_uuid') and not database.get_video_entity(options['target_video_uuid']):
        return jsonify({'success': False, 'message': 'Target video not found'}), 404
    user = get_current_user()
    username = user.get('username') if user else 'anonymous'
    job_uuid = database.create_import_job(format_key, source_path,
                                          options.get('target_video_uuid'), created_by=username)
    options['_cleanup_path'] = cleanup_path
    if sync:
        try:
            result = _run_import_job(job_uuid, format_key, source_path, options)
        except Exception as exc:
            return jsonify({'success': False, 'job_uuid': job_uuid, 'message': str(exc)}), 400
        job = database.get_import_job(job_uuid)
        return jsonify({'success': True, 'job_uuid': job_uuid, 'sync': True,
                        'result': result, 'job': job})
    threading.Thread(target=background_tasks.import_annotations_task,
                     args=(job_uuid, format_key, source_path, options),
                     name=f"Importer-{job_uuid[:6]}", daemon=True).start()
    return jsonify({'success': True, 'job_uuid': job_uuid, 'status': 'PENDING'})


@app.route('/api/import_jobs/<job_uuid>', methods=['GET'])
def api_import_job_status(job_uuid):
    job = database.get_import_job(job_uuid)
    if not job:
        return jsonify({'success': False, 'message': 'Import job not found'}), 404
    return jsonify({'success': True, 'job': job})


@app.route('/api/import_jobs', methods=['GET'])
def api_import_jobs_list():
    return jsonify({'success': True, 'jobs': database.list_import_jobs()})


@app.route('/api/format/detect', methods=['POST'])
def api_detect_format():
    data = request.get_json(silent=True) or {}
    path = data.get('path')
    if not path:
        return jsonify({'success': False, 'message': 'path is required'}), 400
    import formats
    return jsonify({'success': True, 'format': formats.detect_format(path)})


# ==================== TASK / PROJECT BACKUP & RESTORE ====================

def _backup_options(data):
    return {
        'media_mode': data.get('media_mode') or 'full',
        'include_raw_videos': bool(data.get('include_raw_videos', True)),
        'include_dataset_archives': bool(data.get('include_dataset_archives', False)),
    }


@app.route('/api/backup/create', methods=['POST'])
def api_backup_create():
    data = request.get_json(silent=True) or {}
    scope = (data.get('scope') or 'project').lower()
    if scope not in ('task', 'project', 'workspace'):
        return jsonify({'success': False, 'message': 'scope must be task, project or workspace'}), 400
    video_uuids = data.get('video_uuids') or None
    task_uuids = data.get('task_uuids') or None
    if scope == 'task' and not task_uuids:
        return jsonify({'success': False, 'message': 'task_uuids is required for task backups'}), 400
    description = data.get('description') or f"{scope}_backup"
    user = get_current_user()
    username = user.get('username') if user else 'system'
    backup_uuid = database.create_backup_archive(scope, description, username)
    import backup_restore
    options = _backup_options(data)
    if data.get('sync'):
        try:
            result = backup_restore.export_backup(
                backup_uuid, scope=scope, video_uuids=video_uuids,
                task_uuids=task_uuids, options=options, created_by=username)
        except Exception as exc:
            database.update_backup_archive(backup_uuid, status='FAILED', message=str(exc))
            return jsonify({'success': False, 'backup_uuid': backup_uuid, 'message': str(exc)}), 500
        return jsonify({'success': True, 'backup_uuid': backup_uuid, 'sync': True, 'result': result})
    threading.Thread(
        target=backup_restore.backup_worker,
        args=(backup_uuid, scope, video_uuids, task_uuids, options, username),
        name=f"Backup-{backup_uuid[:6]}", daemon=True
    ).start()
    return jsonify({'success': True, 'backup_uuid': backup_uuid, 'status': 'PENDING'})


@app.route('/api/backups', methods=['GET'])
def api_backups_list():
    return jsonify({'success': True, 'backups': database.list_backup_archives()})


@app.route('/api/backup/<backup_uuid>', methods=['GET'])
def api_backup_status(backup_uuid):
    archive = database.get_backup_archive(backup_uuid)
    if not archive:
        return jsonify({'success': False, 'message': 'Backup not found'}), 404
    if archive.get('manifest_json'):
        try:
            archive['manifest'] = json.loads(archive['manifest_json'])
        except Exception:
            archive['manifest'] = None
    return jsonify({'success': True, 'backup': archive})


@app.route('/api/backup/<backup_uuid>/download', methods=['GET'])
def api_backup_download(backup_uuid):
    archive = database.get_backup_archive(backup_uuid)
    if not archive or not archive.get('file_path') or not os.path.exists(archive['file_path']):
        return "Backup not found", 404
    return send_file(archive['file_path'], as_attachment=True,
                     download_name=f"{backup_uuid}.zip", mimetype='application/zip')


@app.route('/api/backup/<backup_uuid>', methods=['DELETE'])
def api_backup_delete(backup_uuid):
    archive = database.get_backup_archive(backup_uuid)
    if archive and archive.get('file_path') and os.path.exists(archive['file_path']):
        try:
            os.remove(archive['file_path'])
        except OSError:
            pass
    database.delete_backup_archive(backup_uuid)
    return jsonify({'success': True})


@app.route('/api/backup/<backup_uuid>/restore', methods=['POST'])
def api_backup_restore(backup_uuid):
    archive = database.get_backup_archive(backup_uuid)
    if not archive:
        return jsonify({'success': False, 'message': 'Backup not found'}), 404
    if archive.get('status') not in ('READY', 'RESTORED', 'FAILED') and not archive.get('file_path'):
        return jsonify({'success': False, 'message': f"Backup is not ready ({archive.get('status')})"}), 409
    data = request.get_json(silent=True) or {}
    options = {
        'conflict_policy': data.get('conflict_policy') or 'duplicate',
        'verify_checksums': bool(data.get('verify_checksums', True)),
        'restore_media': bool(data.get('restore_media', True)),
    }
    import backup_restore
    if data.get('sync'):
        try:
            result = backup_restore.restore_backup(backup_uuid, zip_path=archive['file_path'], options=options)
        except Exception as exc:
            database.update_backup_archive(backup_uuid, status='FAILED', message=str(exc))
            return jsonify({'success': False, 'backup_uuid': backup_uuid, 'message': str(exc)}), 500
        return jsonify({'success': True, 'backup_uuid': backup_uuid, 'sync': True, 'result': result})
    threading.Thread(target=backup_restore.restore_worker,
                     args=(backup_uuid, archive['file_path'], options),
                     name=f"Restore-{backup_uuid[:6]}", daemon=True).start()
    return jsonify({'success': True, 'backup_uuid': backup_uuid, 'status': 'RESTORING'})


@app.route('/api/backup/inspect', methods=['POST'])
def api_backup_inspect():
    data = request.get_json(silent=True) or {}
    path = data.get('path')
    if not path or not os.path.exists(path):
        return jsonify({'success': False, 'message': 'Backup path not found'}), 404
    import backup_restore
    try:
        info = backup_restore.inspect_backup(path)
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 400
    return jsonify({'success': True, **info})


@app.route('/api/backup/upload_restore', methods=['POST'])
def api_backup_upload_restore():
    upload = request.files.get('archive') or request.files.get('file')
    if not upload:
        return jsonify({'success': False, 'message': 'archive file is required'}), 400
    temp_root = os.path.join(config.STORAGE_DIR, 'backups', 'uploads')
    os.makedirs(temp_root, exist_ok=True)
    temp_path = os.path.join(temp_root, f"upload_{uuid.uuid4().hex}.zip")
    upload.save(temp_path)
    import backup_restore
    try:
        info = backup_restore.inspect_backup(temp_path)
    except Exception as exc:
        os.remove(temp_path)
        return jsonify({'success': False, 'message': str(exc)}), 400
    user = get_current_user()
    username = user.get('username') if user else 'system'
    backup_uuid = database.create_backup_archive(
        'uploaded_restore', upload.filename or 'uploaded_backup.zip', username,
        file_path=temp_path)
    database.update_backup_archive(
        backup_uuid, status='READY', message='Uploaded backup validated',
        file_size=os.path.getsize(temp_path),
        manifest_json=json.dumps(info['manifest'], ensure_ascii=False))
    options = {
        'conflict_policy': request.form.get('conflict_policy') or 'duplicate',
        'verify_checksums': str(request.form.get('verify_checksums', 'true')).lower() in ('1', 'true', 'yes'),
        'restore_media': str(request.form.get('restore_media', 'true')).lower() in ('1', 'true', 'yes'),
    }
    if str(request.form.get('sync', '')).lower() in ('1', 'true', 'yes'):
        try:
            result = backup_restore.restore_backup(backup_uuid, zip_path=temp_path, options=options)
        except Exception as exc:
            return jsonify({'success': False, 'backup_uuid': backup_uuid, 'message': str(exc)}), 500
        return jsonify({'success': True, 'backup_uuid': backup_uuid, 'sync': True,
                        'result': result, 'manifest': info['manifest']})
    threading.Thread(target=backup_restore.restore_worker,
                     args=(backup_uuid, temp_path, options),
                     name=f"Restore-{backup_uuid[:6]}", daemon=True).start()
    return jsonify({'success': True, 'backup_uuid': backup_uuid, 'status': 'RESTORING',
                    'manifest': info['manifest']})


@app.route('/downloadDataset/<dataset_uuid>')
def download_dataset(dataset_uuid):
    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset or dataset['status'] != 'READY' or not dataset['zip_path'] or not os.path.exists(dataset['zip_path']):
        return "Dataset not found or not ready.", 404
    try:
        filename = f"{dataset['description']}.zip" if dataset.get('description') else "dataset.zip"
        return send_file(dataset['zip_path'], as_attachment=True, download_name=filename)
    except Exception as e:
        logging.error(f"Could not send file: {e}")
        return "Error downloading file.", 500


@app.route('/deleteDataset', methods=['POST'])
def delete_dataset():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    dataset_uuid = data.get('dataset_uuid')
    if not dataset_uuid or not database.get_dataset_entity(dataset_uuid):
        return jsonify({'success': False, 'message': 'Dataset not found.'}), 404
    database.delete_dataset(dataset_uuid)
    file_storage.delete_dataset_files(dataset_uuid)
    return jsonify({'success': True})


@app.route('/listModels', methods=['GET'])
def list_models():
    models = database.get_model_list()
    return jsonify({'models': [sanitize_dict(m) for m in models]})


@app.route('/importModel', methods=['POST'])
def import_model():
    desc = request.form.get('description')
    model_file = request.files.get('model_file')
    label_file = request.files.get('label_file')
    model_type = request.form.get('model_type')

    is_valid, message = validate_description(desc, [m['description'] for m in database.get_model_list()])
    if not is_valid:
        return jsonify({'success': False, 'message': message}), 400

    if not model_file:
        return jsonify({'success': False, 'message': 'No model file provided.'}), 400

    is_tflite = model_file.filename.endswith('.tflite')
    is_pt = model_file.filename.endswith('.pt')

    if not is_tflite and not is_pt:
        return jsonify({'success': False, 'message': 'Please provide a .tflite or .pt model file.'}), 400

    if is_tflite and (not label_file or not (label_file.filename.endswith('.txt') or label_file.filename.endswith('.labels'))):
        return jsonify({'success': False, 'message': 'TFLite models require a .txt or .labels file.'}), 400

    if model_type not in ['float32', 'float16', 'uint8', 'int8']:
        return jsonify({'success': False, 'message': 'Invalid model type selected.'}), 400

    create_time = int(time.time() * 1000)
    label_filename = label_file.filename if label_file else 'embedded_yolo_classes.txt'
    model_uuid = database.import_model_metadata(desc, label_filename, model_type, create_time)

    file_storage.save_imported_model(model_file, model_uuid)
    if label_file:
        file_storage.save_imported_label_file(label_file, model_uuid)
    else:
        label_path = file_storage.get_label_file_path(model_uuid)
        with open(label_path, 'w') as f:
            f.write("")

    return jsonify({'success': True, 'model_uuid': model_uuid})


@app.route('/deleteModel', methods=['POST'])
def delete_model():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    model_uuid = data.get('model_uuid')
    database.delete_model(model_uuid)
    file_storage.delete_model_file(model_uuid)
    file_storage.delete_label_file(model_uuid)
    return jsonify({'success': True})


@app.route('/startPreAnnotation', methods=['POST'])
def start_pre_annotation():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    model_uuid = data.get('model_uuid')
    options = data.get('options', {})

    if not video_uuid or not model_uuid:
        return jsonify({'success': False, 'message': 'Video UUID and Model UUID are required.'}), 400

    video = database.get_video_entity(video_uuid)
    if not video:
        return jsonify({'success': False, 'message': 'Video not found.'}), 404
    if video['status'] != 'READY':
        return jsonify({'success': False, 'message': f"Video must be in READY state, but is {video['status']}."}), 400
    _ann_type = video.get('annotation_type') or 'detection'
    if _ann_type in ('polyline', 'ellipse', 'cuboid'):
        return jsonify({
            'success': False,
            'message': (f"Local-model pre-annotation is not supported for '{_ann_type}' projects yet; "
                        "no annotations were written.")
        }), 400

    model = database.get_model_entity(model_uuid)
    if not model:
        return jsonify({'success': False, 'message': 'Model not found.'}), 404

    if background_tasks.active_tasks.get(video_uuid):
        return jsonify({'success': False, 'message': 'Another task is already running for this video.'}), 409

    try:
        options['start_frame'] = int(options.get('start_frame', 0))
        options['end_frame'] = int(options.get('end_frame', video['frame_count'] - 1))
        options['confidence'] = float(options.get('confidence', 0.5))
        options['merge_strategy'] = options.get('merge_strategy', 'overwrite')
    except (ValueError, TypeError) as e:
        return jsonify({'success': False, 'message': f'Invalid options provided: {e}'}), 400

    threading.Thread(
        target=background_tasks.pre_annotate_video_task,
        args=(video_uuid, model_uuid, options),
        name=f"PreAnnotator-{video_uuid[:6]}"
    ).start()

    return jsonify({'success': True, 'message': 'Pre-annotation task started.'})


@app.route('/cancelTask', methods=['POST'])
def cancel_task():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    if not video_uuid:
        return jsonify({'success': False, 'message': 'Video UUID is required.'}), 400

    video = database.get_video_entity(video_uuid)
    if not video:
        return jsonify({'success': False, 'message': 'Video not found.'}), 404

    if video['status'] in ['EXTRACTING', 'PRE_ANNOTATING', 'APPLYING_PROTOTYPES', 'APPLYING_CLASS', 'CANCELLING'] or video_uuid in background_tasks.active_tasks:
        is_alive = hasattr(background_tasks, 'is_video_task_alive') and background_tasks.is_video_task_alive(video_uuid)
        if is_alive:
            database.update_video_status(video_uuid, 'CANCELLING', 'Cancellation requested by user.')
            background_tasks.cancel_requests.add(video_uuid)
        else:
            background_tasks.active_tasks.pop(video_uuid, None)
            background_tasks.cancel_requests.discard(video_uuid)
            database.update_video_status(video_uuid, 'CANCELLED', 'Cleared stale task lock.')
        return jsonify({'success': True, 'message': 'Cancellation request sent.'})
    else:
        return jsonify({'success': False, 'message': f'Cannot cancel task, video status is {video["status"]}.'}), 400


@app.route('/datasetAnalysis/<dataset_uuid>')
def dataset_analysis(dataset_uuid):
    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        return "Dataset not found", 404
    settings = settings_manager.load_settings()
    return render_template('dataset_analysis.html',
                           dataset=sanitize_dict(dataset),
                           limit_data=config.get_limit_data_for_render_template(),
                           is_feature_extractor_enabled=settings.get('enable_feature_extractor', True))


@app.route('/api/datasetAnalysis/<dataset_uuid>', methods=['GET'])
def get_dataset_analysis_data(dataset_uuid):
    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        return jsonify({'success': False, 'message': 'Dataset not found.'}), 404

    video_uuids = json.loads(dataset.get('video_uuids', '[]'))
    tasks_by_video = {vu: database.get_tasks_for_video(vu) for vu in video_uuids}
    video_info_cache = {vu: (database.get_video_entity(vu) or {}) for vu in video_uuids}

    export_format = dataset.get('export_format', '')
    is_classification = (export_format in ['folder_classification', 'yolo_cls']) or any(
        video_info_cache.get(vu, {}).get('annotation_type') == 'classification' for vu in video_uuids
    )
    is_pose = (export_format in ['coco_pose', 'yolo_pose']) or any(
        video_info_cache.get(vu, {}).get('annotation_type') == 'pose' for vu in video_uuids
    )

    def get_task_for_frame(video_uuid, frame_number):
        for task in tasks_by_video.get(video_uuid, []):
            if task['start_frame'] <= frame_number <= task['end_frame']:
                return task['task_uuid']
        return None

    all_frames = []
    for vu in video_uuids:
        v_info = video_info_cache.get(vu)
        if not v_info:
            continue
        v_desc = v_info.get('description', 'Unknown')
        for frame in database.get_annotated_video_frames(vu):
            all_frames.append({
                **dict(frame),
                'video_uuid': vu,
                'video_description': v_desc
            })

    class_counts = Counter()
    labels_per_image_counts = Counter()
    co_occurrence_counts = Counter()
    keypoint_visibility_counts = Counter()
    keypoint_coords = []
    aspect_ratios, objects_per_image, center_points, brightness_levels = [], [], [], []
    all_bboxes_for_outliers = []
    suspicious_pairs = []
    image_class_map = {}

    from annotation_model import AnnotationData

    for i, frame in enumerate(all_frames):
        video_uuid, frame_number = frame['video_uuid'], frame['frame_number']
        rects, labels = [], []

        if frame.get('annotations_json') and frame['annotations_json'].strip():
            try:
                ann_data = AnnotationData.from_json(frame['annotations_json'])
                if ann_data.classifications:
                    for cls_name in ann_data.classifications:
                        labels.append(cls_name)

                for obj in ann_data.objects:
                    label = obj.label
                    rect = None
                    if obj.type == 'polygon' and obj.polygon:
                        xs = [pt[0] for pt in obj.polygon]
                        ys = [pt[1] for pt in obj.polygon]
                        if xs and ys:
                            rect = [min(xs), min(ys), max(xs), max(ys)]
                    elif obj.type == 'bbox' and obj.bbox:
                        rect = obj.bbox
                    elif obj.type == 'keypoint':
                        if obj.bbox and len(obj.bbox) == 4:
                            rect = obj.bbox
                        elif obj.keypoints:
                            v_pts = [p for p in obj.keypoints if p.get('v', 2) > 0]
                            pts = v_pts if v_pts else obj.keypoints
                            if pts:
                                rect = [min(p['x'] for p in pts), min(p['y'] for p in pts), max(p['x'] for p in pts), max(p['y'] for p in pts)]

                        if obj.keypoints:
                            v_info = video_info_cache.get(video_uuid, {})
                            img_w = float(v_info.get('width') or 1920)
                            img_h = float(v_info.get('height') or 1080)
                            for kp in obj.keypoints:
                                v_stat = kp.get('v', 2)
                                keypoint_visibility_counts[v_stat] += 1
                                if v_stat > 0:
                                    keypoint_coords.append({
                                        'name': kp.get('name', 'kpt'),
                                        'x': round(kp.get('x', 0) / img_w, 4),
                                        'y': round(kp.get('y', 0) / img_h, 4),
                                        'v': v_stat
                                    })

                    if rect and label:
                        rects.append(rect)
                        labels.append(label)
            except Exception as e:
                logging.error(f"Error parsing annotations_json for frame {video_uuid}/{frame_number}: {e}")

        if not rects and not labels and frame.get('bboxes_text') and frame['bboxes_text'].strip():
            rects, labels, _ = convert_text_to_rects_and_labels(frame['bboxes_text'])

        unique_frame_labels = list(set(labels))
        image_class_map[i] = unique_frame_labels

        if is_classification:
            for cls_name in unique_frame_labels:
                class_counts[cls_name] += 1
            
            labels_per_image_counts[len(unique_frame_labels)] += 1

            if len(unique_frame_labels) > 1:
                for c1, c2 in itertools.combinations(sorted(unique_frame_labels), 2):
                    co_occurrence_counts[f"{c1} + {c2}"] += 1
            
            v_info = video_info_cache.get(video_uuid, {})
            if (v_info.get('width') or 0) > 0 and (v_info.get('height') or 0) > 0:
                aspect_ratios.append(round(float(v_info['width']) / float(v_info['height']), 2))
        else:
            objects_per_image.append(len(labels))
            if len(rects) > 1:
                for (idx1, rect1), (idx2, rect2) in itertools.combinations(enumerate(rects), 2):
                    iou = calculate_iou(rect1, rect2)
                    if iou > 0.95:
                        suspicious_pairs.append({
                            'image_index': i, 'iou': iou,
                            'box1_label': labels[idx1], 'box2_label': labels[idx2]
                        })

            for j, rect in enumerate(rects):
                class_counts[labels[j]] += 1
                width, height = int(rect[2] - rect[0]), int(rect[3] - rect[1])

                if width > 0 and height > 0:
                    aspect_ratios.append(width / height)
                    video_info = video_info_cache.get(video_uuid)
                    if video_info and (video_info.get('width') or 0) > 0 and (video_info.get('height') or 0) > 0:
                        center_x = (float(rect[0]) + float(rect[2])) / 2.0 / float(video_info['width'])
                        center_y = (float(rect[1]) + float(rect[3])) / 2.0 / float(video_info['height'])
                        center_points.append({'x': center_x, 'y': center_y})
                    all_bboxes_for_outliers.append(
                        {'id': f'{video_uuid}_{frame_number}_{j}', 'image_index': i, 'area': width * height,
                         'aspect_ratio': width / height})

    if all_frames:
        sample_size = min(len(all_frames), 200)
        sampled_frames = random.sample(all_frames, sample_size)
        for frame in sampled_frames:
            try:
                frame_path = file_storage.ensure_frame_image(frame['video_uuid'], frame['frame_number'])
                img_gray = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
                if img_gray is not None:
                    small = cv2.resize(img_gray, (64, 64), interpolation=cv2.INTER_NEAREST)
                    brightness_levels.append(float(np.mean(small)))
            except Exception:
                pass

    annotator_stats = {}
    all_tasks = [task for vid_tasks in tasks_by_video.values() for task in vid_tasks]
    for task in all_tasks:
        user = task['assigned_to']
        if user not in annotator_stats:
            annotator_stats[user] = {'image_count': 0, 'class_counts': Counter()}

    user_frame_sets = {user: set() for user in annotator_stats.keys()}
    for frame in all_frames:
        processed_users = set()
        for task in all_tasks:
            if task['video_uuid'] == frame['video_uuid'] and task['start_frame'] <= frame['frame_number'] <= task[
                'end_frame']:
                user = task['assigned_to']
                user_frame_sets[user].add(f"{frame['video_uuid']}_{frame['frame_number']}")
                if user not in processed_users:
                    frame_labels = []
                    if frame.get('annotations_json') and frame['annotations_json'].strip():
                        try:
                            ann_data = AnnotationData.from_json(frame['annotations_json'])
                            frame_labels = ann_data.classifications or [o.label for o in ann_data.objects if o.label]
                        except Exception:
                            pass
                    if not frame_labels and frame.get('bboxes_text'):
                        frame_labels = extract_labels(frame['bboxes_text'])

                    annotator_stats[user]['class_counts'].update(frame_labels)
                    processed_users.add(user)

    for user, frame_set in user_frame_sets.items():
        annotator_stats[user]['image_count'] = len(frame_set)

    gallery_images = [{
        'original_url': f"/media/frames/{f['video_uuid']}/frame_{f['frame_number']:05d}.jpg",
        'video': f['video_description'], 'frame': f['frame_number'], 'video_uuid': f['video_uuid'],
        'task_uuid': get_task_for_frame(f['video_uuid'], f['frame_number']),
        'tags': image_class_map.get(i, [])
    } for i, f in enumerate(all_frames)]

    warnings = []
    total_instances = sum(class_counts.values())
    if class_counts:
        avg_instances = total_instances / len(class_counts)
        for class_name, count in class_counts.items():
            if count < 10 or count < avg_instances * 0.1:
                warnings.append(
                    f"<b>Class Imbalance:</b> Class '{class_name}' has very few images ({count}), which may affect training performance.")

    if is_pose:
        total_kpts = sum(keypoint_visibility_counts.values())
        summary_text = f"This Pose / Keypoint dataset contains <strong>{total_instances}</strong> skeleton instances with <strong>{total_kpts}</strong> keypoints across <strong>{len(all_frames)}</strong> labeled images."
    elif is_classification:
        multi_label_images = sum(c for k, c in labels_per_image_counts.items() if k > 1)
        summary_text = f"This Classification dataset contains <strong>{len(class_counts)}</strong> unique classes across <strong>{len(all_frames)}</strong> labeled images. (Multi-label images: <strong>{multi_label_images}</strong>)"
    else:
        summary_text = f"This dataset contains <strong>{len(class_counts)}</strong> classes, with a total of <strong>{total_instances}</strong> instances across <strong>{len(all_frames)}</strong> labeled images."

    return jsonify({
        'success': True,
        'is_classification': is_classification,
        'is_pose': is_pose,
        'summary_text': summary_text,
        'warnings': warnings,
        'class_counts': dict(class_counts),
        'labels_per_image': dict(labels_per_image_counts),
        'co_occurrence': dict(co_occurrence_counts),
        'keypoint_visibility': dict(keypoint_visibility_counts),
        'keypoint_coords': keypoint_coords,
        'aspect_ratios': aspect_ratios,
        'objects_per_image': objects_per_image,
        'center_points': center_points,
        'brightness_levels': brightness_levels,
        'annotator_stats': {u: {'image_count': d['image_count'], 'class_counts': dict(d['class_counts'])} for u, d in
                            annotator_stats.items()},
        'all_bboxes': all_bboxes_for_outliers,
        'suspicious_pairs': suspicious_pairs,
        'image_class_map': image_class_map,
        'gallery_images': gallery_images,
        'augmentation_options': dataset.get('augmentation_options') or {},
        'health': evaluate_dataset_health(dataset_uuid)
    })


@app.route('/api/datasetHealth/<dataset_uuid>', methods=['GET'])
def api_dataset_health(dataset_uuid):
    from dataset_health import evaluate_dataset_health
    res = evaluate_dataset_health(dataset_uuid)
    status_code = 200 if res.get('success') else 404
    return jsonify(res), status_code


@app.route('/api/datasetAnalysis/<dataset_uuid>/consistency_check', methods=['POST'])
def run_consistency_check(dataset_uuid):
    settings = settings_manager.load_settings()
    if not settings.get('enable_feature_extractor', True):
        return jsonify({
            'success': False,
            'message': 'Feature extractor (MobileNet) is disabled in system settings to save resources.'
        }), 501

    try:
        request_data = request.get_json() or {}
        is_color_check_enabled = request_data.get('enable_color_check', True)

        if is_color_check_enabled:
            logging.info("Starting AI Quality Control with SEMANTIC (MobileNetV3) and COLOR (HSV) checks.")
        else:
            logging.info("Starting AI Quality Control with SEMANTIC (MobileNetV3) check ONLY.")

        outlier_image_indices, all_bboxes_info, message = ai_models.check_dataset_consistency(
            dataset_uuid, enable_color_check=is_color_check_enabled
        )

        if outlier_image_indices is None:
            return jsonify({'success': False, 'message': message}), 404

        return jsonify({
            'success': True,
            'message': message,
            'outlier_image_indices': sorted(list(outlier_image_indices))
        })

    except Exception as e:
        logging.error(f"On-demand consistency check failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': f'Review failed: {e}'}), 500


@app.route('/api/gkdt_text_pose_predict', methods=['POST'])
def gkdt_text_pose_predict_route():
    settings = settings_manager.load_settings()
    if not settings.get('enable_pose_model', True):
        return jsonify({'success': False, 'message': 'Pose estimation features are disabled in System Settings.'}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    class_label = data.get('class_label')
    custom_kps_texts = data.get('custom_kps_texts')
    bbox = data.get('bbox')

    if not video_uuid or frame_number is None or not class_label:
        return jsonify({'success': False, 'message': 'Missing required parameters (video_uuid, frame_number, class_label)'}), 400
    _atype = database.get_video_annotation_type(video_uuid)
    if _atype not in ('pose', 'mixed'):
        return jsonify({'success': False, 'message': (
            f"GKDT pose prediction requires a pose or mixed project; "
            f"this project is '{_atype}'.")}), 400

    try:
        import gkdt_tasks
        pose_object = gkdt_tasks.predict_pose_from_text(
            video_uuid=video_uuid,
            frame_number=int(frame_number),
            class_label=class_label,
            custom_kps_texts=custom_kps_texts,
            bbox=bbox
        )
        return jsonify({'success': True, 'pose_object': pose_object})

    except Exception as e:
        logging.error(f"GKDT Pose Predict Failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/gkdt_sam_pose_predict', methods=['POST'])
def gkdt_sam_pose_predict_route():
    settings = settings_manager.load_settings()
    if not settings.get('enable_pose_model', True):
        return jsonify({'success': False, 'message': 'Pose estimation features are disabled in System Settings.'}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    class_label = data.get('class_label')
    point_coords = data.get('point')

    if not all([video_uuid, frame_number is not None, class_label, point_coords]):
        return jsonify(
            {'success': False, 'message': 'Missing required parameters (video_uuid, frame_number, class_label, point)'}), 400
    _atype = database.get_video_annotation_type(video_uuid)
    if _atype not in ('pose', 'mixed'):
        return jsonify({'success': False, 'message': (
            f"GKDT pose prediction requires a pose or mixed project; "
            f"this project is '{_atype}'.")}), 400

    try:
        import gkdt_tasks
        coords_tuple = (int(point_coords['x']), int(point_coords['y']))

        pose_object = gkdt_tasks.predict_pose_from_sam_point(
            video_uuid=video_uuid,
            frame_number=int(frame_number),
            class_label=class_label,
            point_coords=coords_tuple
        )
        return jsonify({'success': True, 'pose_object': pose_object})

    except Exception as e:
        logging.error(f"SAM 2.1 + GKDT Pose Predict Failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/gkdt_sam3_batch_pose_predict', methods=['POST'])
def gkdt_sam3_batch_pose_predict_route():
    """SAM3 开放词汇文本盲扫 + GKDT 全图多目标姿态自动识别 (TrueLAM Pose)"""
    settings = settings_manager.load_settings()
    if not settings.get('enable_pose_model', True):
        return jsonify({'success': False, 'message': 'Pose estimation features are disabled in System Settings.'}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        if (request.get_data(cache=True) or b'').strip():
            return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
        data = {}
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    class_label = data.get('class_label')
    text_prompt = data.get('text_prompt')
    confidence = float(data.get('confidence', 0.25))

    if not video_uuid or frame_number is None or not class_label:
        return jsonify({
            'success': False,
            'message': 'Missing required parameters (video_uuid, frame_number, class_label)'
        }), 400
    _atype = database.get_video_annotation_type(video_uuid)
    if _atype not in ('pose', 'mixed'):
        return jsonify({'success': False, 'message': (
            f"GKDT pose prediction requires a pose or mixed project; "
            f"this project is '{_atype}'.")}), 400

    try:
        import gkdt_tasks
        pose_objects = gkdt_tasks.predict_sam3_gkdt_batch_pose(
            video_uuid=video_uuid,
            frame_number=int(frame_number),
            class_label=class_label,
            text_prompt=text_prompt,
            confidence=confidence
        )
        return jsonify({
            'success': True,
            'pose_objects': pose_objects,
            'count': len(pose_objects),
            'skipped_degenerate': skipped_of(pose_objects)
        })

    except Exception as e:
        logging.error(f"SAM3 + GKDT TrueLAM Batch Pose Predict Failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/lam_predict', methods=['POST'])
def lam_predict_route():
    settings = settings_manager.load_settings()
    if not settings.get('enable_feature_extractor', True):
        return jsonify({
            'success': False,
            'message': 'SAM3 retrieval features are disabled in system settings to save resources.'
        }), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    point = data.get('point')

    if not all([video_uuid, frame_number is not None, point]):
        return jsonify({'success': False, 'message': 'Missing required request parameters.'}), 400

    try:
        point_coords = (int(point['x']), int(point['y']))
        result, error_msg = ai_models.lam_predict(video_uuid, int(frame_number), point_coords)

        if error_msg:
            return jsonify({'success': False, 'message': error_msg})

        return jsonify({'success': True, **result})

    except Exception as e:
        logging.error(f"LAM 预测失败: {e}", exc_info=True)
        return jsonify({'success': False, 'message': f'Internal Server Error: {str(e)}'}), 500


@app.route('/api/previewAugmentations', methods=['POST'])
def preview_augmentations():
    if not background_tasks.A:
        return jsonify({'success': False, 'message': 'Albumentations library not installed on server.'}), 501

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    video_uuid = data.get('video_uuid')
    frame_number = data.get('frame_number')
    augmentation_options = data.get('augmentation_options')
    sample_pool = data.get('sample_pool')

    if not all([video_uuid, frame_number is not None, augmentation_options]):
        return jsonify({'success': False, 'message': 'Missing required data.'}), 400

    try:
        if augmentation_options.get('mosaic', {}).get('enabled'):
            previews, err_msg = generate_mosaic_previews(sample_pool, video_uuid, frame_number)
            if err_msg:
                return jsonify({'success': False, 'message': err_msg}), 400
            return jsonify({'success': True, 'previews': previews})

        frame_path = file_storage.ensure_frame_image(video_uuid, frame_number)
        if not os.path.exists(frame_path):
            return jsonify({'success': False, 'message': 'Frame image not found.'}), 404

        image = cv2.imread(frame_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        video_info = database.get_video_entity(video_uuid)

        frames = database.get_video_frames(video_uuid)
        frame_item = next((f for f in frames if f['frame_number'] == frame_number), None)

        if not frame_item:
            return jsonify({'success': False, 'message': 'Frame data not found in database.'}), 404

        all_labels = database.get_all_class_labels(video_uuid=video_uuid)
        class_map = {name: i for i, name in enumerate(all_labels)}

        polygons_data = []
        if frame_item.get('annotations_json') and frame_item['annotations_json'].strip():
            from annotation_model import AnnotationData, AnnotationObject
            ann_data = AnnotationData.from_json(frame_item['annotations_json'])
            for obj in ann_data.objects:
                if obj.type == 'polygon' and obj.polygon:
                    polygons_data.append(obj)
                elif obj.type == 'bbox' and obj.bbox:
                    x1, y1, x2, y2 = obj.bbox
                    poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                    polygons_data.append(AnnotationObject(id=obj.id, type='polygon', label=obj.label, points=poly))

        if polygons_data:
            from exporters.detection.yolo_detect import build_augmentation_pipeline_for_keypoints
            augmentation_options['mosaic'] = {'enabled': False}
            pipeline = build_augmentation_pipeline_for_keypoints(augmentation_options)
            if not pipeline:
                return jsonify({'success': False, 'message': 'No valid augmentations selected.'}), 400

            flat_kpts = []
            kpt_labels = []
            poly_info = []
            for poly_idx, obj in enumerate(polygons_data):
                poly_pts = obj.polygon
                poly_info.append((obj.label, len(poly_pts)))
                for pt in poly_pts:
                    flat_kpts.append([float(pt[0]), float(pt[1])])
                    kpt_labels.append(poly_idx)

            previews = []
            for _ in range(6):
                transformed = pipeline(image=image_rgb, keypoints=flat_kpts, keypoint_labels=kpt_labels)
                aug_image_rgb = transformed['image']
                aug_kpts = transformed['keypoints']
                aug_kpt_labels = transformed['keypoint_labels']

                img_h, img_w, _ = aug_image_rgb.shape
                vis_image = cv2.cvtColor(aug_image_rgb, cv2.COLOR_RGB2BGR)

                for poly_idx, (label, count) in enumerate(poly_info):
                    pts = [aug_kpts[idx] for idx, l_idx in enumerate(aug_kpt_labels) if l_idx == poly_idx]
                    if len(pts) >= 3:
                        pts_np = np.array([[max(0, min(img_w - 1, int(pt[0]))), max(0, min(img_h - 1, int(pt[1])))] for pt in pts], np.int32).reshape((-1, 1, 2))
                        color = string_to_color_bgr(label)
                        cv2.polylines(vis_image, [pts_np], isClosed=True, color=color, thickness=2)

                        overlay = vis_image.copy()
                        cv2.fillPoly(overlay, [pts_np], color)
                        cv2.addWeighted(overlay, 0.35, vis_image, 0.65, 0, vis_image)

                        x_min = int(np.min(pts_np[:, 0, 0]))
                        y_min = int(np.min(pts_np[:, 0, 1]))
                        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(vis_image, (x_min, max(0, y_min - text_h - 5)), (x_min + text_w, y_min), color, -1)
                        cv2.putText(vis_image, label, (x_min, max(text_h, y_min - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                _, buffer = cv2.imencode('.jpg', vis_image)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                previews.append(f"data:image/jpeg;base64,{img_base64}")

            return jsonify({'success': True, 'previews': previews})

        yolo_bboxes = []
        class_indices = []
        if frame_item.get('bboxes_text') and frame_item['bboxes_text'].strip():
            yolo_bboxes, class_indices = file_storage.get_yolo_bboxes(frame_item['bboxes_text'], video_info['width'],
                                                                      video_info['height'], class_map)

        if not yolo_bboxes:
            classifications_data = []
            if frame_item.get('annotations_json') and frame_item['annotations_json'].strip():
                from annotation_model import AnnotationData
                try:
                    ann_data = AnnotationData.from_json(frame_item['annotations_json'])
                    classifications_data = ann_data.classifications or []
                except Exception:
                    pass

            from exporters.detection.yolo_detect import build_augmentation_pipeline_for_keypoints
            augmentation_options['mosaic'] = {'enabled': False}
            pipeline = build_augmentation_pipeline_for_keypoints(augmentation_options)

            previews = []
            for _ in range(6):
                if pipeline:
                    transformed = pipeline(image=image_rgb, keypoints=[[10.0, 10.0]], keypoint_labels=[0])
                    aug_image_rgb = transformed['image']
                else:
                    aug_image_rgb = image_rgb.copy()

                vis_image = cv2.cvtColor(aug_image_rgb, cv2.COLOR_RGB2BGR)

                if classifications_data:
                    x_offset = 15
                    for cls_tag in classifications_data:
                        (text_w, text_h), _ = cv2.getTextSize(cls_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        color = string_to_color_bgr(cls_tag)
                        cv2.rectangle(vis_image, (x_offset, 15), (x_offset + text_w + 14, 15 + text_h + 14), color, -1)
                        cv2.putText(vis_image, cls_tag, (x_offset + 7, 15 + text_h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        x_offset += text_w + 24

                _, buffer = cv2.imencode('.jpg', vis_image)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                previews.append(f"data:image/jpeg;base64,{img_base64}")

            return jsonify({'success': True, 'previews': previews})

        augmentation_options['mosaic'] = {'enabled': False}
        pipeline = background_tasks.build_augmentation_pipeline(augmentation_options)
        if not pipeline:
            return jsonify({'success': False, 'message': 'No valid augmentations selected.'}), 400

        def _clamp_yolo(bbox):
            cx, cy, bw, bh = bbox
            x1, y1 = cx - bw / 2, cy - bh / 2
            x2, y2 = cx + bw / 2, cy + bh / 2
            EPS = 1e-6
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(1.0 - EPS, x2), min(1.0 - EPS, y2)
            nw, nh = x2 - x1, y2 - y1
            return [x1 + nw / 2, y1 + nh / 2, nw, nh]
        yolo_bboxes = [_clamp_yolo(b) for b in yolo_bboxes]
        yolo_bboxes_filtered = []
        class_indices_filtered = []
        track_ids = []
        for i, b in enumerate(yolo_bboxes):
            if b[2] > 0 and b[3] > 0:
                yolo_bboxes_filtered.append(b)
                class_indices_filtered.append(class_indices[i])
                track_ids.append(i)
        yolo_bboxes = yolo_bboxes_filtered
        class_indices = class_indices_filtered
        if not yolo_bboxes:
            return jsonify({'success': False, 'message': 'All bboxes became invalid after clamping.'}), 500

        previews = []
        for _ in range(6):
            transformed = pipeline(image=image_rgb, bboxes=yolo_bboxes, class_labels=class_indices, track_ids=track_ids)
            aug_image_rgb = transformed['image']
            aug_bboxes_yolo = transformed['bboxes']
            aug_labels_indices = transformed['class_labels']
            aug_track_ids = transformed['track_ids']

            from exporters.detection.yolo_detect import tight_fit_bbox
            aug_bboxes_yolo = tight_fit_bbox(yolo_bboxes, aug_bboxes_yolo, orig_ids=track_ids, aug_ids=aug_track_ids)

            h, w, _ = aug_image_rgb.shape
            vis_image = aug_image_rgb.copy()
            for i, bbox in enumerate(aug_bboxes_yolo):
                class_index = int(aug_labels_indices[i])
                class_name = all_labels[class_index]
                color = string_to_color_bgr(class_name)
                x_center, y_center, width_norm, height_norm = bbox
                x1 = int((x_center - width_norm / 2) * w)
                y1 = int((y_center - height_norm / 2) * h)
                x2 = int((x_center + width_norm / 2) * w)
                y2 = int((y_center + height_norm / 2) * h)
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            _, buffer = cv2.imencode('.jpg', vis_image_bgr)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            previews.append(f"data:image/jpeg;base64,{img_base64}")

        return jsonify({'success': True, 'previews': previews})

    except Exception as e:
        logging.error(f"Augmentation preview failed: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


# ==============================================================================
# AI AGENT HUB REST & TOOL INTERFACES
# ==============================================================================
import agent_hub

@app.route('/api/agent/tools', methods=['GET'])
def api_agent_tools():
    """Returns complete machine-readable JSON Schema for all registered AI tools."""
    return jsonify({
        'success': True,
        'tools': agent_hub.get_all_tools_schema(),
        'count': len(agent_hub.TOOL_REGISTRY)
    })

@app.route('/api/agent/prompt', methods=['GET'])
def api_agent_prompt():
    """Returns complete Markdown System Prompt designed specifically for LLM Agents."""
    return Response(agent_hub.generate_agent_prompt_markdown(), mimetype='text/markdown')

@app.route('/api/agent/execute', methods=['POST'])
def api_agent_execute():
    """Universal execution dispatcher for any registered agent tool."""
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid JSON payload: expected an object.'}), 400
    tool_name = data.get('tool')
    arguments = data.get('arguments', {})
    if not tool_name:
        return jsonify({'success': False, 'message': 'Missing "tool" field in payload.'}), 400

    user = get_current_user()
    has_auth_header = bool(request.headers.get('Authorization'))
    has_session = 'user' in session

    context = {
        'user': user,
        'from_http': True,
        'explicit_auth': has_auth_header or has_session
    }

    res = agent_hub.execute_tool(tool_name, arguments, context=context)

    # Sync web session if login/logout tool called via HTTP
    if tool_name == 'z2yy_login' and res.get('success') and res.get('result', {}).get('user'):
        session['user'] = res['result']['user']
    elif tool_name == 'z2yy_logout':
        session.pop('user', None)

    status_code = 200 if res.get('success') else (403 if res.get('message') == 'Permission denied.' else 400)
    return jsonify(res), status_code


def start_server():
    init(autoreset=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    console_handler = logging.StreamHandler()
    formatter = ColoredFormatter('%(asctime)s - %(levelname)s - %(threadName)s - %(message)s')
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    settings = settings_manager.load_settings()
    if settings.get('initial_setup_done', False):
        logging.info("正在初始化AI模型，请稍候...")
        ai_models.startup_ai_models()
    else:
        logging.warning("=== 处于初始配置向导模式：已拦截 AI 模型加载，等待用户完成环境配置 ===")

    time.sleep(0.01)

    logging.info("=" * 121)
    logging.info(
        "███████╗ ███████╗ ██████╗   ██████╗  ██████╗  ██╗   ██╗  ██████╗  ██╗       ██████╗  ██╗   ██╗  █████╗  ██████╗  ██████╗")
    logging.info(
        "╚══███╔╝ ██╔════╝ ██╔══██╗ ██╔═══██╗ ╚════██╗ ╚██╗ ██╔╝ ██╔═══██╗ ██║      ██╔═══██╗ ╚██╗ ██╔╝ ██╔══██╗ ██╔══██╗ ██╔══██╗")
    logging.info(
        "███╔╝    █████╗   ██████╔╝ ██║   ██║  █████╔╝  ╚████╔╝  ██║   ██║ ██║      ██║   ██║  ╚████╔╝  ███████║ ██████╔╝ ██║  ██║")
    logging.info(
        "███╔╝    ██╔══╝   ██╔══██╗ ██║   ██║ ██╔═══╝    ╚██╔╝   ██║   ██║ ██║      ██║   ██║   ╚██╔╝   ██╔══██║ ██╔══██╗ ██║  ██║")
    logging.info(
        "███████╗ ███████╗ ██║  ██║ ╚██████╔╝ ███████╗    ██║    ╚██████╔╝ ███████╗ ╚██████╔╝    ██║    ██║  ██║ ██║  ██║ ██████╔╝")
    logging.info(
        "╚══════╝ ╚══════╝ ╚═╝  ╚═╝  ╚═════╝  ╚══════╝    ╚═╝     ╚═════╝  ╚══════╝  ╚═════╝     ╚═╝    ╚═╝  ╚═╝ ╚═╝  ╚═╝ ╚═════╝ ")
    logging.info(
        "Developed by BlueDarkUP from FIRST Tech Challenge team 27570           Be based on -- FIRST Machine Learning Toolchain --")
    logging.info("=" * 121)

    from waitress import serve
    serve(app, host='127.0.0.1', port=5000, threads=max_workers_setting)


class WebviewAPI:
    """pywebview JS Bridge: 处理内嵌浏览器无法完成的操作（如文件下载）"""

    def open_in_browser(self, url):
        """在系统默认浏览器中打开指定 URL（用于解决 pywebview 无法下载文件的问题）"""
        import webbrowser
        # 补全相对路径为完整 URL
        if url.startswith('/'):
            url = f'http://127.0.0.1:5000{url}'
        webbrowser.open(url)


if __name__ == '__main__':
    multiprocessing.freeze_support()

    if len(sys.argv) > 1 and sys.argv[1] == 'agent':
        import agent_hub
        agent_hub.run_cli(sys.argv[2:])
        sys.exit(0)

    if '--no-gui' in sys.argv or os.environ.get('Z2Y_NO_GUI') == '1':
        start_server()
    else:
        server_thread = Thread(target=start_server, daemon=True)
        server_thread.start()

        time.sleep(2)

        api = WebviewAPI()

        window = webview.create_window(
            title='Zero2YoloYard | Developed by BlueDarkUP from FIRST Tech Challenge team 27570 | Be based on -- FIRST Machine Learning Toolchain --',
            url='http://127.0.0.1:5000',
            width=1920,
            height=1080,
            min_size=(1280, 720),
            background_color='#ffffff',
            js_api=api
        )

        webview.start()