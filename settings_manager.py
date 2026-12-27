import copy
import json
import os
import logging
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
    "export_image_format": "jpg",  # "jpg", "png"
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
    try:
        val = float(settings.get(key, default))
        if val != val or val in (float('inf'), float('-inf')):
            val = default
    except (TypeError, ValueError):
        val = default
    settings[key] = max(low, min(high, val))


def _clamp_int(settings, key, low, high, default):
    try:
        val = int(float(settings.get(key, default)))
    except (TypeError, ValueError, OverflowError):
        val = default
    settings[key] = max(low, min(high, val))


def sanitize_settings(settings):
    """
    对设置字典进行类型转换、范围约束与逻辑合法性校验。
    每个字段独立校验，单个坏值不会中断其余字段的 clamp。
    """
    if not isinstance(settings, dict):
        return copy.deepcopy(DEFAULT_SETTINGS)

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

    # GKDT 约束
    _clamp_float(settings, "gkdt_kpt_conf_threshold", 0.05, 0.95, 0.25)
    _clamp_float(settings, "gkdt_bbox_padding", 0.0, 0.50, 0.20)
    _clamp_float(settings, "gkdt_soft_argmax_tau", 0.1, 5.0, 1.0)

    # 数据切分比例安全归一化
    try:
        train_p = max(0.0, float(settings.get("default_train_percent", 70.0)))
        eval_p = max(0.0, float(settings.get("default_eval_percent", 20.0)))
        test_p = max(0.0, float(settings.get("default_test_percent", 10.0)))
        total_p = train_p + eval_p + test_p
        if total_p <= 0 or total_p != total_p:
            settings["default_train_percent"] = 70.0
            settings["default_eval_percent"] = 20.0
            settings["default_test_percent"] = 10.0
        elif abs(total_p - 100.0) > 0.5:
            settings["default_train_percent"] = round((train_p / total_p) * 100.0, 1)
            settings["default_eval_percent"] = round((eval_p / total_p) * 100.0, 1)
            settings["default_test_percent"] = round(100.0 - settings["default_train_percent"] - settings["default_eval_percent"], 1)
    except (TypeError, ValueError):
        settings["default_train_percent"] = 70.0
        settings["default_eval_percent"] = 20.0
        settings["default_test_percent"] = 10.0

    return settings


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
            return sanitize_settings(settings)
        except (json.JSONDecodeError, IOError) as e:
            logging.error(f"Failed to load settings file: {e}. Returning default settings.")
            return copy.deepcopy(DEFAULT_SETTINGS)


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
                json.dump(sanitized, f, indent=4, ensure_ascii=False)
            os.replace(tmp_file, SETTINGS_FILE)
            return True
        except IOError as e:
            logging.error(f"Failed to save settings file: {e}")
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
            return False


def update_settings(delta):
    """Atomically read-merge-sanitize-write a partial settings dict under _settings_lock."""
    if not isinstance(delta, dict):
        logging.warning("update_settings rejected non-dict payload.")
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
                json.dump(new_settings, f, indent=4, ensure_ascii=False)
            os.replace(tmp_file, SETTINGS_FILE)
            return True, old_settings, new_settings
        except IOError as e:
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
