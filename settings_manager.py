import copy
import json
import math
import os
import logging
import re
import shutil
import threading
import uuid
import config
import torch

_settings_lock = threading.RLock()

SETTINGS_FILE = os.path.join(config.BASE_DIR, 'settings.json')

DEFAULT_SETTINGS = {
    # --- 1. 向导与环境初始化 ---
    "initial_setup_done": False,
    "system_preset": "balanced",  # "eco", "balanced", "pro", "research"

    # --- 2. 计算硬件与算力 ---
    "gpu_device": "auto",  # "auto", "cpu", "cuda:0", "cuda:1", ...
    "use_autocast": True,  # 混合精度开关 (FP16/BF16)
    "max_workers": 8,  # 后台多线程工作池最大线程数
    "torch_num_threads": 0,  # 0 为自动系统默认
    "cuda_empty_cache_on_batch": True,  # 批处理推断后自动清理 PyTorch 显存碎片

    # --- 3. AI 基础大模型矩阵总开关 ---
    "enable_sam_model": True,  # SAM 2.1 交互式分割与追踪
    "enable_feature_extractor": True,  # SAM 3 开放词汇检索 / Smart Select / TrueLAM
    "enable_cls_model": True,  # CLIP 零样本图像分类与聚类
    "enable_pose_model": True,  # GKDT 姿态与关键点估计

    # --- 4. SAM 2.1 交互分割与长时跟踪 ---
    "sam_model_checkpoint": "sam2.1_t.pt",  # "sam2.1_t.pt", "sam2.1_s.pt", "sam2.1_b.pt", "sam2.1_l.pt"
    "sam_model_config": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam_mask_confidence": 0.70,  # 分割掩膜置信度阈值
    "sam_box_padding": 0.0,  # 提示框扩展系数 (0.0 ~ 0.2)
    "batch_tracking_conf": 0.30,  # 视频连续跟踪目标保持置信度
    "batch_tracking_imgsz": 1024,  # 跟踪图像输入尺寸 (512, 640, 1024)
    "batch_tracking_chunk_size": 10,  # 跟踪分块帧数 (10 ~ 100)
    "max_cache_size": 30,  # SAM 帧状态显存 LRU 缓存上限 (10 ~ 100 帧)
    "auto_preprocess": True,  # 后台自动预热与帧扫描开关

    # --- 5. SAM 3 开放词汇检索与目标发现 ---
    "default_preannotation_conf": 0.50,  # SAM 3 开放词汇检索置信度
    "default_confidence": 0.50,  # 全局通用默认置信度
    "nms_iou_threshold": 0.70,  # 重叠候选框 NMS IoU 抑制阈值
    "color_veto_threshold": 1.0,  # 色彩直方图否决差异阈值

    # --- 6. GKDT 姿态估计与关键点检测 (ECCV 2026) ---
    "gkdt_model_type": "GKDT-L",  # "GKDT-L", "GKDT-H", "GKDT-L-Research", "GKDT-H-Research"
    "gkdt_detector_backend": "LocateAnything-3B",  # "LocateAnything-3B", "GroundingDINO", "SAM3-Text-Head"
    "gkdt_kpt_conf_threshold": 0.25,  # 关键点截断置信度 (0.1 ~ 0.9)
    "gkdt_bbox_padding": 0.20,  # 姿态候选框外扩安全边距 (0.0 ~ 0.35)
    "gkdt_soft_argmax_tau": 1.0,  # SoftArgmax 温度系数
    "gkdt_default_schema": "COCO_17",  # 默认关键点骨架拓扑

    # --- 7. CLIP 语义分类与图像检索 ---
    "clip_model_checkpoint": "clip-vit-base-patch32",  # "clip-vit-base-patch32", "clip-vit-base-patch16", "clip-vit-large-patch14"
    "clip_use_prompt_ensemble": True,  # 开启 8 模板 Prompt Ensembling 均值融合
    "clip_negative_filter": True,  # 开启单一类别时的背景负类保护
    "clip_kmeans_feature_source": "semantic",  # "semantic", "color", "hybrid"
    "clip_kmeans_default_k": 5,  # K-Means 聚类默认簇数 (2 ~ 30)

    # --- 8. 传统 OpenCV 跟踪器 ---
    "default_opencv_tracker": "CSRT",  # "CSRT", "KCF", "MOSSE", "MedianFlow", "MIL", "TLD", "Boosting"

    # --- 9. 视频摄入与智能抽帧 ---
    "video_extraction_mode": "all",  # "all", "fps_1", "fps_2", "fps_5", "fps_10", "step_2", "step_5", "step_10"
    "video_max_resolution": 1080,  # 抽帧图片最大边限制 (0 为不缩放, 720, 1080, 1440, 2160)
    "frame_extraction_jpeg_quality": 85,  # 抽帧保存 JPEG 压缩画质 (10 ~ 100)
    "auto_cleanup_frames": False,  # 导出后是否自动清理未标注孤儿帧
    # --- 9b. 视频 GOP 索引 / 按需分块解码 ---
    "video_ingest_mode": "indexed",  # "indexed" (raw video + GOP index) or "frames"
    "video_chunk_size": 16,  # frames per browser chunk
    "video_jpeg_quality": 88,  # on-demand frame/chunk JPEG quality
    "video_chunk_cache_mb": 256,  # hot memory chunk cache budget
    "video_disk_cache_mb": 4096,  # disk chunk cache budget
    "video_prefetch_chunks": 2,  # chunks to prefetch around the playhead

    # --- 10. 标注画板交互与人机工程 (Canvas Ergonomics) ---
    "default_annotation_mode": "manual",  # "manual", "sam", "lam", "smart_select"
    "speedrun_auto_next": True,  # 极速标注模式 (打标后自动滚入下一帧)
    "autosave_enabled": False,  # 翻帧时自动保存
    "cache_save_interval_seconds": 30,  # 内存未保存数据自动存盘周期
    "canvas_line_width": 2,  # 标注外框线宽 (1 ~ 8 px)
    "canvas_point_radius": 4,  # 控制点与关键点抓手半径 (2 ~ 12 px)
    "canvas_mask_opacity": 0.35,  # 分割掩膜填充不透明度 (0.1 ~ 0.9)
    "canvas_show_crosshair": False,  # 是否开启全屏辅助十字参考线
    "canvas_label_display_mode": "hover",  # 类别标签显示模式: "always", "hover", "never"
    "canvas_zoom_step": 1.15,  # 滚轮缩放步长灵敏度 (1.05 ~ 1.30)
    "canvas_invert_zoom": False,  # 是否反转滚轮缩放方向
    "canvas_history_limit": 50,  # 撤销/重做最大历史栈深度 (20 ~ 100)
    "class_colors": {},  # 自定义类别色彩映射字典 {"class_name": "#hex"}

    # --- 11. 数据质量审计与异常过滤 (QC) ---
    "mobilenet_model_name": "mobilenet_v3_large",  # MobileNet model for dataset QC
    "color_confusion_factor": 2.0,  # 色彩偏离报警敏感度 (Sigma 倍数 1.0 ~ 4.0)
    "consistency_semantic_threshold": 0.30,  # 语义一致性绝对下限阈值
    "consistency_confusion_margin": 0.15,  # 类别交叉混淆容忍度
    "qc_semantic_weight": 0.70,  # 双流特征审计中语义特征权重
    "qc_color_weight": 0.30,  # 双流特征审计中颜色特征权重
    "qc_cross_class_conf_min": 0.65,  # 跨类混淆预警置信度底线
    "qc_kpt_out_of_bounds_px": 50,  # 关节点越界容差阈值 (像素)

    # --- 12. 数据集切分、编译与导出 ---
    "default_train_percent": 70.0,  # 默认训练集比例
    "default_eval_percent": 20.0,  # 默认验证集比例
    "default_test_percent": 10.0,  # 默认测试集比例
    "dataset_split_strategy": "group_by_video",  # "group_by_video" (防相邻帧泄露), "random"
    "export_default_format": "yolo_detect",  # 默认导出目标格式
    "export_tight_fit_bbox": True,  # 分割转框时是否紧贴掩膜边缘
    "export_coord_precision": 6,  # 归一化坐标保留小数位 (4 ~ 8)
    "export_include_background": True,  # 导出是否包含未标注纯背景帧
    "export_image_format": "jpg",  # "jpg", "png", "webp"
    "export_safe_workers": 4,  # 多进程导出并发进程数
    "zip_compression": "standard",  # "fast" (STORE_ONLY), "standard" (DEFLATED), "max" (HIGH_CPU)

    # --- 13. 网络镜像与模型资产仓库 ---
    "use_mirror_acceleration": True,  # 国内镜像加速总开关
    "hf_mirror_domain": "https://hf-mirror.com",  # HuggingFace 镜像源
    "github_mirror_prefix": "https://ghfast.top/",  # GitHub 代理源前缀
    "http_proxy": "",  # 自定义 HTTP 代理
    "https_proxy": "",  # 自定义 HTTPS 代理
    "download_timeout_seconds": 300  # 模型资产下载超时时间
}

_device = None


def get_device():
    global _device
    if _device is not None:
        return _device

    settings = load_settings()
    device_setting = settings.get("gpu_device", "auto")

    if device_setting == "auto":
        if torch.cuda.is_available():
            _device = torch.device("cuda:0")
            logging.info("Auto-detected and using CUDA device: cuda:0")
        else:
            _device = torch.device("cpu")
            logging.info("Auto-detected and using CPU.")
    elif "cuda" in str(device_setting).lower() and torch.cuda.is_available():
        try:
            parts = device_setting.split(':')
            device_id = int(parts[1]) if len(parts) > 1 else 0
            if device_id < torch.cuda.device_count():
                _device = torch.device(f"cuda:{device_id}")
                logging.info(f"Using specified CUDA device: cuda:{device_id}")
            else:
                _device = torch.device("cuda:0")
                logging.warning(f"Device {device_setting} not found (count={torch.cuda.device_count()}), falling back to cuda:0.")
        except (IndexError, ValueError):
            _device = torch.device("cuda:0")
            logging.warning(f"Invalid CUDA device format '{device_setting}', falling back to cuda:0.")
    else:
        if "cuda" in str(device_setting).lower():
            logging.warning("CUDA device specified but not available. Falling back to CPU.")
        _device = torch.device("cpu")
        logging.info("Using CPU.")

    return _device


def update_device():
    global _device
    _device = None
    logging.info("Device setting updated. Will re-evaluate on next use.")


def _clamp_float(settings, key, low, high, default):
    raw = settings.get(key, default)
    try:
        if isinstance(raw, bool):
            raise TypeError('bool is not a number here')
        val = float(raw)
        if not math.isfinite(val):
            val = default
    except (TypeError, ValueError, OverflowError):
        val = default
    settings[key] = max(low, min(high, val))


def _clamp_int(settings, key, low, high, default):
    raw = settings.get(key, default)
    try:
        if isinstance(raw, bool):
            raise TypeError('bool is not a number here')
        val = int(float(raw))
    except (TypeError, ValueError, OverflowError):
        val = default
    settings[key] = max(low, min(high, val))


# Largest integer a JS consumer can round-trip exactly. A bigger int in
# settings.json parses to Infinity in the browser and stringifies back as
# null, poisoning every whole-package repost; reject on write, clamp on load.
MAX_SAFE_INT = 2 ** 53 - 1

_INT_RANGES = {
    'max_workers': (1, 64), 'torch_num_threads': (0, 256),
    'batch_tracking_imgsz': (32, 8192), 'batch_tracking_chunk_size': (1, 1000),
    'max_cache_size': (5, 200), 'clip_kmeans_default_k': (1, 1000),
    'video_max_resolution': (0, 16384), 'frame_extraction_jpeg_quality': (10, 100),
    'video_chunk_size': (1, 1024), 'video_jpeg_quality': (1, 100),
    'video_chunk_cache_mb': (0, 1048576), 'video_disk_cache_mb': (0, 1048576),
    'video_prefetch_chunks': (0, 64), 'cache_save_interval_seconds': (5, 600),
    'canvas_line_width': (1, 12), 'canvas_point_radius': (1, 20),
    'canvas_history_limit': (10, 200), 'qc_kpt_out_of_bounds_px': (0, 500),
    'export_coord_precision': (0, 12), 'export_safe_workers': (1, 64),
    'download_timeout_seconds': (1, 86400),
}
_FLOAT_RANGES = {
    'sam_mask_confidence': (0.05, 0.99), 'sam_box_padding': (0.0, 1.0),
    'batch_tracking_conf': (0.01, 0.99), 'default_preannotation_conf': (0.01, 0.99),
    'default_confidence': (0.01, 0.99), 'nms_iou_threshold': (0.05, 1.0),
    'color_veto_threshold': (0.0, 10.0), 'gkdt_kpt_conf_threshold': (0.05, 0.95),
    'gkdt_bbox_padding': (0.0, 0.50), 'gkdt_soft_argmax_tau': (0.05, 5.0),
    'canvas_mask_opacity': (0.05, 0.95), 'canvas_zoom_step': (1.02, 1.50),
    'color_confusion_factor': (0.5, 5.0),
    'consistency_semantic_threshold': (0.05, 0.95),
    'consistency_confusion_margin': (0.01, 0.50),
    'qc_semantic_weight': (0.0, 1.0), 'qc_color_weight': (0.0, 1.0),
    'qc_cross_class_conf_min': (0.1, 0.95),
    'default_train_percent': (0.0, 10000.0),
    'default_eval_percent': (0.0, 10000.0),
    'default_test_percent': (0.0, 10000.0),
}


# Keys that must never be persisted at the top level / in unknown nesting:
# prototype-pollution vectors for any JS consumer merging settings into a
# plain object. Inside class_colors they are legitimate class names (data,
# not merge keys); the frontend reads/writes that map prototype-safely.
_DANGEROUS_SETTINGS_KEYS = frozenset({'__proto__', 'constructor', 'prototype'})


def _is_dangerous_settings_key(key):
    return isinstance(key, str) and key.strip() in _DANGEROUS_SETTINGS_KEYS


# class_colors values end up as canvas/CSS colours and in an <input
# type="color"> value; cap length and require a real CSS colour form so a
# 5000-char junk string cannot persist into settings.json / the page.
MAX_CLASS_COLOR_LEN = 64
_NAMED_CLASS_COLORS = frozenset({
    'black', 'silver', 'gray', 'grey', 'white', 'maroon', 'red', 'purple',
    'fuchsia', 'green', 'lime', 'olive', 'yellow', 'navy', 'blue', 'teal',
    'aqua', 'orange', 'pink', 'brown', 'cyan', 'magenta', 'gold', 'violet',
    'indigo', 'coral', 'salmon', 'khaki', 'beige', 'ivory', 'turquoise',
    'tan', 'skyblue', 'lavender', 'plum', 'orchid', 'crimson', 'tomato',
    'steelblue', 'seagreen', 'darkred', 'darkgreen', 'darkblue', 'lightblue',
    'lightgreen', 'lightgray', 'lightgrey', 'transparent', 'rebeccapurple',
    'aliceblue','antiquewhite','aquamarine','azure','bisque','blanchedalmond','blueviolet','burlywood','cadetblue','chocolate','cornflowerblue','cornsilk','currentcolor','darkgoldenrod','darkgrey','darkkhaki','darkolivegreen','darkorchid','darksalmon','darkseagreen','darkslateblue','darkslategray','darkslategrey','darkturquoise','darkviolet','dimgrey','dodgerblue','floralwhite','gainsboro','ghostwhite','greenyellow','honeydew','indianred','lavenderblush','lawngreen','lemonchiffon','lightcoral','lightcyan','lightgoldenrodyellow','lightpink','lightsalmon','lightseagreen','lightskyblue','lightslategray','lightslategrey','lightsteelblue','lightyellow','linen','mediumaquamarine','mediumorchid','mediumseagreen','mediumslateblue','mediumspringgreen','mediumturquoise','mediumvioletred','midnightblue','mintcream','mistyrose','moccasin','navajowhite','oldlace','olivedrab','orangered','palegoldenrod','palegreen','paleturquoise','palevioletred','papayawhip','peachpuff','powderblue','rosybrown','saddlebrown','sandybrown','seashell','slateblue','snow','thistle','wheat','whitesmoke','yellowgreen','darkorange', 'forestgreen', 'royalblue', 'hotpink', 'deeppink',
    'mediumblue', 'springgreen', 'chartreuse', 'goldenrod', 'peru', 'sienna',
    'slategray', 'slategrey', 'dimgray', 'dimgrey', 'darkgray', 'darkgrey',
    'firebrick', 'dodgerblue', 'deepskyblue', 'limegreen', 'mediumpurple',
    'blueviolet', 'darkviolet', 'darkmagenta', 'darkcyan', 'darkkhaki',
})
_HEX_COLOR_RE = re.compile(r'#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\Z')
_FUNC_COLOR_RE = re.compile(
    r'(rgb|rgba|hsl|hsla)\(\s*([^()]+?)\s*\)\Z', re.IGNORECASE)


def _is_valid_class_color(value):
    if not isinstance(value, str):
        return False
    v = value.strip()
    if not v or len(v) > MAX_CLASS_COLOR_LEN:
        return False
    if _HEX_COLOR_RE.fullmatch(v):
        return True
    if v.lower() in _NAMED_CLASS_COLORS:
        return True
    m = _FUNC_COLOR_RE.fullmatch(v)
    if not m:
        return False
    fn = m.group(1).lower()
    parts = [p for p in re.split(r'[\s,/]+', m.group(2).strip()) if p]
    if len(parts) not in (3, 4):
        return False
    try:
        if fn in ('rgb', 'rgba'):
            for p in parts[:3]:
                if p.endswith('%'):
                    if not 0 <= float(p[:-1]) <= 100:
                        return False
                elif not (p.isdigit() and 0 <= int(p) <= 255):
                    return False
        else:  # hsl/hsla: hue degrees, saturation/lightness percents
            if not 0 <= float(parts[0].removesuffix('deg')) <= 360:
                return False
            for p in parts[1:3]:
                if not p.endswith('%') or not 0 <= float(p[:-1]) <= 100:
                    return False
        if len(parts) == 4:
            alpha = parts[3]
            if alpha.endswith('%'):
                return 0 <= float(alpha[:-1]) <= 100
            return 0 <= float(alpha) <= 1
    except ValueError:
        return False
    return True


def _clean_class_colors(value):
    """(cleaned, changed): keep entries with a non-empty class name and a
    valid colour, canonicalizing the name like labels."""
    cleaned = {}
    changed = False
    if not isinstance(value, dict):
        return cleaned, True
    for k, v in value.items():
        if isinstance(k, str) and k.strip() and _is_valid_class_color(v):
            cleaned[k.strip()] = v.strip()
            if k != k.strip() or v != v.strip():
                changed = True
        else:
            changed = True
    return cleaned, changed


def _settings_value_is_clean(value, depth=0):
    """True iff value is strict-JSON safe: finite numbers within the JS
    safe-integer range, no dangerous keys."""
    if depth > 32:
        return False
    if isinstance(value, bool):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, int):
        return abs(value) <= MAX_SAFE_INT
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and not _is_dangerous_settings_key(k)
            and _settings_value_is_clean(v, depth + 1)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple)):
        return all(_settings_value_is_clean(v, depth + 1) for v in value)
    return value is None or isinstance(value, str)


def _coerce_known_value(key, value, default):
    """Repair a known key's value to its default's type. A wrong-typed
    settings.json (max_workers: "four" / null) used to brick startup at
    app.py int(); now it falls back to the default (or a lossless coercion
    for numeric/boolean strings legacy files may carry)."""
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ('true', 'yes', 'on', '1'):
                return True
            if low in ('false', 'no', 'off', '0'):
                return False
        return default
    if isinstance(default, int):
        # max_workers: "auto" is a supported legacy form (app.py resolves it)
        if key == 'max_workers' and isinstance(value, str) \
                and value.strip().lower() == 'auto':
            return 'auto'
        low, high = _INT_RANGES.get(key, (-MAX_SAFE_INT, MAX_SAFE_INT))
        if isinstance(value, bool):
            return default
        if isinstance(value, int):
            return max(low, min(high, value))
        if isinstance(value, float) and math.isfinite(value):
            return max(low, min(high, int(value)))
        if isinstance(value, str):
            try:
                num = float(value.strip())
            except ValueError:
                return default
            if math.isfinite(num):
                return max(low, min(high, int(num)))
        return default
    if isinstance(default, float):
        low, high = _FLOAT_RANGES.get(key, (-1e15, 1e15))
        if isinstance(value, bool):
            return default
        if isinstance(value, (int, float)):
            try:
                num = float(value)
            except OverflowError:
                return default
            return max(low, min(high, num)) if math.isfinite(num) else default
        if isinstance(value, str):
            try:
                num = float(value.strip())
            except ValueError:
                return default
            return max(low, min(high, num)) if math.isfinite(num) else default
        return default
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    return copy.deepcopy(default)


def _clean_loaded_settings(settings):
    """Drop/repair anything that would make settings.json / GET /api/settings
    emit illegal JSON, carry a dangerous top-level key, or brick startup, so
    a pre-existing bad file self-heals. Unknown scalar custom keys are kept
    (huge ints clamped to the JS safe range); unknown dict/list/null values
    are dropped. Known keys are coerced to their default's type/range.
    class_colors keys are class names: constructor/__proto__/prototype are
    kept, whitespace-canonicalized like labels."""
    cleaned = {}
    for key, value in settings.items():
        if not isinstance(key, str) or _is_dangerous_settings_key(key):
            continue
        if key in DEFAULT_SETTINGS:
            default = DEFAULT_SETTINGS[key]
            if isinstance(default, dict):
                if isinstance(value, dict):
                    cleaned[key] = _clean_class_colors(value)[0]
                else:
                    cleaned[key] = copy.deepcopy(default)
            else:
                cleaned[key] = _coerce_known_value(key, value, default)
        elif isinstance(value, bool) or isinstance(value, str):
            cleaned[key] = value
        elif isinstance(value, int):
            cleaned[key] = max(-MAX_SAFE_INT, min(MAX_SAFE_INT, value))
        elif isinstance(value, float) and math.isfinite(value):
            cleaned[key] = value
    return cleaned


def sanitize_settings(settings):
    """
    对设置字典进行类型转换、范围约束与逻辑合法性校验。
    每个字段独立校验，单个坏值不会中断其余字段的 clamp。
    """
    if not isinstance(settings, dict):
        return copy.deepcopy(DEFAULT_SETTINGS)
    settings = _clean_loaded_settings(settings)

    # 1. 递归补全缺失键（深拷贝防止污染 DEFAULT_SETTINGS）
    for k, v in DEFAULT_SETTINGS.items():
        if k not in settings:
            settings[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(settings[k], dict):
            for sub_k, sub_v in v.items():
                if sub_k not in settings[k]:
                    settings[k][sub_k] = copy.deepcopy(sub_v)

    # 2. SAM checkpoint 与 config 动态映射
    ckpt = settings.get("sam_model_checkpoint", "sam2.1_t.pt")
    if ckpt == "sam2.1_t.pt":
        settings["sam_model_config"] = "configs/sam2.1/sam2.1_hiera_t.yaml"
    elif ckpt == "sam2.1_s.pt":
        settings["sam_model_config"] = "configs/sam2.1/sam2.1_hiera_s.yaml"
    elif ckpt == "sam2.1_b.pt":
        settings["sam_model_config"] = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    elif ckpt == "sam2.1_l.pt":
        settings["sam_model_config"] = "configs/sam2.1/sam2.1_hiera_l.yaml"

    # 3. 数值与范围约束安全校验（逐项独立隔离）
    _clamp_float(settings, "sam_mask_confidence", 0.05, 0.99, 0.70)
    _clamp_float(settings, "nms_iou_threshold", 0.05, 1.00, 0.70)
    _clamp_float(settings, "default_preannotation_conf", 0.01, 0.99, 0.50)
    _clamp_float(settings, "default_confidence", 0.01, 0.99, 0.50)
    _clamp_float(settings, "batch_tracking_conf", 0.01, 0.99, 0.30)

    _clamp_int(settings, "max_cache_size", 5, 200, 30)
    _clamp_int(settings, "frame_extraction_jpeg_quality", 10, 100, 85)
    _clamp_int(settings, "cache_save_interval_seconds", 5, 600, 30)

    # 画板参数约束
    _clamp_int(settings, "canvas_line_width", 1, 12, 2)
    _clamp_int(settings, "canvas_point_radius", 1, 20, 4)
    _clamp_float(settings, "canvas_mask_opacity", 0.05, 0.95, 0.35)
    _clamp_float(settings, "canvas_zoom_step", 1.02, 1.50, 1.15)
    _clamp_int(settings, "canvas_history_limit", 10, 200, 50)

    # 审计权重约束
    m_name = str(settings.get("mobilenet_model_name", "mobilenet_v3_large"))
    settings["mobilenet_model_name"] = m_name if m_name in ["mobilenet_v3_large", "mobilenet_v3_small"] else "mobilenet_v3_large"
    _clamp_float(settings, "color_confusion_factor", 0.5, 5.0, 2.0)
    _clamp_float(settings, "consistency_semantic_threshold", 0.05, 0.95, 0.30)
    _clamp_float(settings, "consistency_confusion_margin", 0.01, 0.50, 0.15)
    _clamp_float(settings, "qc_semantic_weight", 0.0, 1.0, 0.70)
    _clamp_float(settings, "qc_color_weight", 0.0, 1.0, 0.30)
    _clamp_float(settings, "qc_cross_class_conf_min", 0.1, 0.95, 0.65)
    _clamp_int(settings, "qc_kpt_out_of_bounds_px", 0, 500, 50)

    if settings.get("export_image_format") not in ("jpg", "png", "webp"):
        settings["export_image_format"] = "jpg"

    # GKDT 约束
    _clamp_float(settings, "gkdt_kpt_conf_threshold", 0.05, 0.95, 0.25)
    _clamp_float(settings, "gkdt_bbox_padding", 0.0, 0.50, 0.20)
    _clamp_float(settings, "gkdt_soft_argmax_tau", 0.05, 5.0, 1.0)

    # Every remaining known numeric key gets its range clamp too (huge
    # values must not survive sanitize); max_workers "auto" is preserved.
    for _k, (_lo, _hi) in _INT_RANGES.items():
        if _k == 'max_workers' and settings.get(_k) == 'auto':
            continue
        _clamp_int(settings, _k, _lo, _hi, DEFAULT_SETTINGS[_k])
    for _k, (_lo, _hi) in _FLOAT_RANGES.items():
        _clamp_float(settings, _k, _lo, _hi, DEFAULT_SETTINGS[_k])

    # 数据切分比例安全归一化
    try:
        train_p = max(0.0, float(settings.get("default_train_percent", 70.0)))
        eval_p = max(0.0, float(settings.get("default_eval_percent", 20.0)))
        test_p = max(0.0, float(settings.get("default_test_percent", 10.0)))
        total_p = train_p + eval_p + test_p
        if total_p <= 0 or not math.isfinite(total_p):
            settings["default_train_percent"] = 70.0
            settings["default_eval_percent"] = 20.0
            settings["default_test_percent"] = 10.0
        elif abs(total_p - 100.0) > 0.5:
            settings["default_train_percent"] = round((train_p / total_p) * 100.0, 1)
            settings["default_eval_percent"] = round((eval_p / total_p) * 100.0, 1)
            settings["default_test_percent"] = round(100.0 - settings["default_train_percent"] - settings["default_eval_percent"], 1)
    except (TypeError, ValueError, OverflowError):
        settings["default_train_percent"] = 70.0
        settings["default_eval_percent"] = 20.0
        settings["default_test_percent"] = 10.0

    return settings


def _is_valid_http_url(value):
    from urllib.parse import urlparse
    try:
        u = urlparse(value)
        if u.scheme not in ('http', 'https') or not u.hostname:
            return False
        if u.port is not None and not (1 <= u.port <= 65535):
            return False
        return True
    except Exception:
        return False


def validate_settings_delta(delta):
    """Return an error message if a settings update payload is malformed, else None.

    Known keys must carry the same JSON type as their default (bool/int/float/
    str/dict); a wrong-typed value used to be silently clamped/stored while the
    API reported success. Unknown keys with a scalar value are kept (custom
    keys are an existing feature), but unknown dict/list/null values are
    rejected: a nested {"x": 1e999} used to slip past the top-level finite
    check and persist Infinity into settings.json, making GET /api/settings
    emit illegal JSON. Dangerous keys (__proto__/constructor/prototype) are
    rejected at any depth except as class_colors class names, as is the
    agent-style wrapper key 'settings'. Non-finite numbers and integers
    beyond the JS safe range are rejected at any depth for every key."""
    if not isinstance(delta, dict) or not delta:
        return "Settings payload must be a non-empty JSON object."
    if "settings" in delta:
        return "Invalid settings payload: send setting keys directly, not wrapped in 'settings'."
    for key, value in delta.items():
        if not isinstance(key, str) or not key.strip():
            return f"Invalid settings key: {key!r}."
        if _is_dangerous_settings_key(key):
            return f"Invalid settings key: {key!r} is not allowed."
        if key == 'class_colors':
            # Keys are class names (constructor/__proto__/prototype are
            # legitimate labels); only the str->str shape is enforced.
            if not isinstance(value, dict):
                return f"Invalid value for '{key}': must be an object."
            if any(not isinstance(k, str) or not k.strip()
                   or not _is_valid_class_color(v) for k, v in value.items()):
                return (f"Invalid value for '{key}': class names must be "
                        f"non-empty strings and colors must be CSS colors "
                        f"of at most {MAX_CLASS_COLOR_LEN} characters.")
            continue
        if not _settings_value_is_clean(value):
            return (f"Invalid value for '{key}': non-finite numbers, "
                    f"integers beyond the safe range, and dangerous keys "
                    f"are not allowed at any depth.")
        if key not in DEFAULT_SETTINGS:
            if value is None or isinstance(value, (dict, list, tuple)):
                return (f"Invalid value for '{key}': unknown settings keys "
                        f"must carry a scalar (string/number/boolean) value.")
            continue
        default = DEFAULT_SETTINGS[key]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                return f"Invalid value for '{key}': must be a boolean."
        elif isinstance(default, int):
            # max_workers comes from a <select>: "auto"/"8" strings are the
            # UI's native form and sanitize coerces them deterministically.
            if key == 'max_workers' and isinstance(value, str) and (
                    value.strip().lower() == 'auto'
                    or (value.strip().lstrip('+-').isdigit() and len(value.strip().lstrip('+-')) <= 15)):
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                return f"Invalid value for '{key}': must be an integer."
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"Invalid value for '{key}': must be a number."
        elif key == 'export_image_format':
            if value not in ('jpg', 'png', 'webp'):
                return "Invalid value for 'export_image_format': must be jpg, png, or webp."
        elif key == 'video_ingest_mode':
            if value not in ('indexed', 'frames'):
                return "Invalid value for 'video_ingest_mode': must be indexed or frames."
        elif key in ('hf_mirror_domain', 'github_mirror_prefix', 'http_proxy', 'https_proxy'):
            if not isinstance(value, str) or value != value.strip() or '\\' in value or (value and not _is_valid_http_url(value)):
                return f"Invalid value for '{key}': must be empty or an http(s) URL."
        elif key == 'export_default_format':
            if not isinstance(value, str) or not re.match(r'^[A-Za-z0-9_\-]{1,64}$', value):
                return "Invalid value for 'export_default_format': must be a format key."
        elif isinstance(default, str):
            if not isinstance(value, str):
                return f"Invalid value for '{key}': must be a string."
        elif isinstance(default, dict):
            if not isinstance(value, dict):
                return f"Invalid value for '{key}': must be an object."
            if any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
                return f"Invalid value for '{key}': keys and values must be strings."
    return None


def _try_coerce_known_value(key, value):
    """Import-time repair of one known key. Returns (ok, value, coerced):
    a strictly valid value passes untouched; a legacy form with an
    unambiguous meaning (bool/numeric strings, integral float for an int
    key, class_colors with some bad entries) is coerced; anything else
    (null, 'four' for an int, a number for a string key, huge/non-finite)
    is not ok and the caller drops just that key, keeping the current
    value instead of resetting it to the factory default."""
    if key == 'class_colors':
        if not isinstance(value, dict):
            return False, None, False
        cleaned, changed = _clean_class_colors(value)
        if value and not cleaned:
            return False, None, False
        return True, cleaned, changed
    if validate_settings_delta({key: value}) is None:
        return True, value, False
    default = DEFAULT_SETTINGS[key]
    if isinstance(default, bool):
        if isinstance(value, int) and not isinstance(value, bool) \
                and value in (0, 1):
            return True, bool(value), True
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ('true', 'yes', 'on', '1'):
                return True, True, True
            if low in ('false', 'no', 'off', '0'):
                return True, False, True
        return False, None, False
    if isinstance(default, int):
        num = None
        if isinstance(value, float) and math.isfinite(value):
            num = value
        elif isinstance(value, str):
            try:
                num = float(value.strip())
            except ValueError:
                num = None
        if num is not None and math.isfinite(num) \
                and num == int(num) and abs(num) <= MAX_SAFE_INT:
            return True, int(num), True
        return False, None, False
    if isinstance(default, float):
        if isinstance(value, str):
            try:
                num = float(value.strip())
            except ValueError:
                return False, None, False
            if math.isfinite(num):
                return True, num, True
        return False, None, False
    return False, None, False


def migrate_import_settings(data):
    """Compatibility migration for old settings backups, per key: unknown
    keys with nested/null/non-finite/huge values and known keys whose value
    cannot be coerced are dropped and reported; coercible legacy known
    values are repaired and reported; good keys always apply (one bad key
    no longer rejects the whole backup). A sole {'settings': {...}}
    wrapper from old exports is unwrapped.
    Returns (cleaned, dropped, coerced)."""
    if isinstance(data, dict) and set(data) == {'settings'} \
            and isinstance(data['settings'], dict):
        data = data['settings']
    cleaned = {}
    dropped = []
    coerced = []
    if not isinstance(data, dict):
        return cleaned, dropped, coerced
    for key, value in data.items():
        if not isinstance(key, str) or not key.strip() \
                or _is_dangerous_settings_key(key):
            dropped.append(str(key))
        elif key in DEFAULT_SETTINGS:
            ok, repaired, was_coerced = _try_coerce_known_value(key, value)
            if not ok:
                dropped.append(key)
            else:
                cleaned[key] = repaired
                if was_coerced:
                    coerced.append(key)
        elif value is not None and not isinstance(value, (dict, list, tuple)) \
                and _settings_value_is_clean(value):
            cleaned[key] = value
        else:
            dropped.append(key)
    return cleaned, dropped, coerced


def import_settings_migrated(data):
    """Import an old backup via migrate_import_settings.
    Returns (ok, updated_settings, dropped_keys, coerced_keys, error)."""
    cleaned, dropped, coerced = migrate_import_settings(data)
    if not cleaned:
        return False, {}, dropped, coerced, (
            'No importable settings keys found'
            + (f" (dropped incompatible keys: {', '.join(dropped)})." if dropped else '.'))
    err = validate_settings_delta(cleaned)
    if err:
        return False, {}, dropped, coerced, err
    ok, _old, updated = update_settings(cleaned)
    if not ok:
        return False, {}, dropped, coerced, 'Failed to save imported settings.'
    return True, updated, dropped, coerced, None


def strip_null_known_keys(delta):
    """Per-key null handling for the strict update path: the settings UI
    sends null for an emptied numeric field (parseFloat('') -> NaN -> JSON
    null), which used to reject the whole package. Drop just those known
    keys (current values are kept) and report them; unknown nulls and
    other wrong types stay strict. Returns (cleaned, dropped_null_keys)."""
    if not isinstance(delta, dict):
        return delta, []
    cleaned = {}
    dropped = []
    for key, value in delta.items():
        if value is None:
            dropped.append(key)
        else:
            cleaned[key] = value
    return cleaned, dropped


def load_settings():
    with _settings_lock:
        if not os.path.exists(SETTINGS_FILE):
            logging.info(f"Settings file not found. Creating a new one at {SETTINGS_FILE}")
            default_copy = copy.deepcopy(DEFAULT_SETTINGS)
            save_settings(default_copy)
            return default_copy
        try:
            with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
                settings = json.load(f)
            sanitized = sanitize_settings(settings)
            # Self-heal a pre-existing bad file (non-finite / dangerous /
            # unknown nested values, or a non-object payload): rewrite it as
            # strict JSON so the poison does not survive a restart.
            if not isinstance(settings, dict) or _clean_loaded_settings(settings) != settings:
                logging.warning("Settings file contained invalid entries; rewriting healed settings.")
                save_settings(sanitized, overwrite=True)
            return sanitized
        except (json.JSONDecodeError, IOError) as e:
            logging.error(f"Failed to load settings file: {e}. Returning default settings.")
            healed = copy.deepcopy(DEFAULT_SETTINGS)
            save_settings(healed, overwrite=True)
            return healed


def save_settings(settings_data, overwrite=False):
    if not isinstance(settings_data, dict):
        logging.warning("save_settings rejected non-dict payload.")
        return False
    with _settings_lock:
        tmp_file = f"{SETTINGS_FILE}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            data_to_write = dict(settings_data)
            if not overwrite and os.path.exists(SETTINGS_FILE):
                try:
                    with open(SETTINGS_FILE, 'r', encoding='utf-8') as f_in:
                        current = json.load(f_in)
                    if isinstance(current, dict):
                        merged = dict(current)
                        merged.update(data_to_write)
                        data_to_write = merged
                except Exception:
                    pass
            sanitized = sanitize_settings(data_to_write)
            with open(tmp_file, 'w', encoding='utf-8') as f:
                json.dump(sanitized, f, indent=4, ensure_ascii=False, allow_nan=False)
            os.replace(tmp_file, SETTINGS_FILE)
            return True
        except (IOError, ValueError) as e:
            logging.error(f"Failed to save settings file: {e}")
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
            return False


def _apply_torch_threads(settings):
    try:
        n = int(settings.get('torch_num_threads') or 0)
        if n > 0:
            torch.set_num_threads(n)
    except Exception:
        pass


def update_settings(delta):
    """Atomically read-merge-sanitize-write a partial settings dict under _settings_lock."""
    err = validate_settings_delta(delta)
    if err:
        logging.warning(f"update_settings rejected invalid payload: {err}")
        return False, {}, {}
    with _settings_lock:
        tmp_file = f"{SETTINGS_FILE}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            if os.path.exists(SETTINGS_FILE):
                try:
                    with open(SETTINGS_FILE, 'r', encoding='utf-8') as f_in:
                        raw_current = json.load(f_in)
                    old_settings = sanitize_settings(raw_current) if isinstance(raw_current, dict) else copy.deepcopy(DEFAULT_SETTINGS)
                except (json.JSONDecodeError, IOError):
                    old_settings = copy.deepcopy(DEFAULT_SETTINGS)
            else:
                old_settings = copy.deepcopy(DEFAULT_SETTINGS)
            merged = copy.deepcopy(old_settings)
            merged.update(delta)
            new_settings = sanitize_settings(merged)
            with open(tmp_file, 'w', encoding='utf-8') as f:
                json.dump(new_settings, f, indent=4, ensure_ascii=False, allow_nan=False)
            os.replace(tmp_file, SETTINGS_FILE)
            _apply_torch_threads(new_settings)
            return True, old_settings, new_settings
        except (IOError, ValueError) as e:
            logging.error(f"Failed to update settings file: {e}")
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
            return False, {}, {}


def reset_to_defaults():
    """重置系统配置为出厂默认值（保留已初始化的标记）"""
    current = load_settings()
    is_setup_done = current.get("initial_setup_done", False)
    new_settings = dict(DEFAULT_SETTINGS)
    new_settings["initial_setup_done"] = is_setup_done
    if save_settings(new_settings, overwrite=True):
        update_device()
        return True, new_settings
    return False, current
