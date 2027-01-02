# gkdt_tasks.py - Zero2YoloYard 与 GKDT 姿态 AI 引擎适配器
import os
import sys
import time
import json
import logging
import uuid
import inspect
import threading
import torch
import cv2
import numpy as np

# 1. 先导入根目录基础模块，确保 sys.modules['config'] 锁定为根目录配置
import config
import file_storage
import database
import settings_manager
from prediction_validation import PredictionList, errors_of, finite_number, is_valid_pose_object, skipped_of

# 2. 动态将 gkdt_engine 及其子目录追加到 Python 模块搜索路径末尾
meipass = getattr(sys, '_MEIPASS', None)
if meipass and os.path.exists(os.path.join(meipass, "gkdt_engine")):
    PROJECT_ROOT = meipass
elif hasattr(config, 'BASE_DIR') and os.path.exists(os.path.join(config.BASE_DIR, "gkdt_engine")):
    PROJECT_ROOT = config.BASE_DIR
else:
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

GKDT_ENGINE_DIR = os.path.join(PROJECT_ROOT, "gkdt_engine")
TEST_REAL_WORLD_DIR = os.path.join(GKDT_ENGINE_DIR, "test_real_world")
NETWORK_DIR = os.path.join(GKDT_ENGINE_DIR, "network")
DINOV3_KD_DIR = os.path.join(NETWORK_DIR, "dinov3_kd")
CLIP_KD_DIR = os.path.join(NETWORK_DIR, "clip_kd")

for root_cand in ([meipass] if meipass else []) + [PROJECT_ROOT, getattr(config, 'BASE_DIR', None)]:
    if not root_cand: continue
    g_dir = os.path.join(root_cand, "gkdt_engine")
    for p in [g_dir, os.path.join(g_dir, "test_real_world"), os.path.join(g_dir, "network"), os.path.join(g_dir, "network", "dinov3_kd"), os.path.join(g_dir, "network", "clip_kd")]:
        if os.path.exists(p) and p not in sys.path:
            sys.path.append(p)

_gkdt_model_cache = {
    "model": None,
    "device": None,
    "model_type": None
}


class WorkingDirContext:
    """上下文管理器：废弃进程级 os.chdir() 调用以保证多线程安全，避免破坏并发 HTTP 请求的相对路径解析。
    GKDT 模型加载与推理已全量使用绝对路径和 sys.path 路径导入。"""

    def __init__(self, target_dir=None):
        self.target_dir = target_dir

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def _apply_dinov3_bpe_path_patch():
    """动态热补丁：修复 DINOv3 源码在 Windows 环境下将 C:\ 本地盘符误识别为 URL Scheme ('c') 的 Bug"""
    candidates = [
        os.path.join(GKDT_ENGINE_DIR, "network", "dinov3_kd", "bpe_simple_vocab_16e6.txt.gz"),
        os.path.join(GKDT_ENGINE_DIR, "network", "clip_kd", "bpe_simple_vocab_16e6.txt.gz"),
    ]
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        candidates.extend([
            os.path.join(meipass, "gkdt_engine", "network", "dinov3_kd", "bpe_simple_vocab_16e6.txt.gz"),
            os.path.join(meipass, "gkdt_engine", "network", "clip_kd", "bpe_simple_vocab_16e6.txt.gz"),
            os.path.join(meipass, "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz"),
        ])
    local_bpe_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
    try:
        from io import BytesIO
        # noinspection PyUnresolvedReferences
        import dinov3.eval.text.tokenizer as dinov3_tokenizer
        _orig_get_tokenizer = dinov3_tokenizer.get_tokenizer

        def _patched_get_tokenizer(bpe_path_or_url=None, *args, **kwargs):
            target_path = bpe_path_or_url
            if not target_path or not os.path.exists(str(target_path)):
                target_path = local_bpe_path

            # 若为本地磁盘文件（包含 Windows 盘符 C:\），直接以二进制读取传入 Tokenizer，绕过 urllib.parse 的 scheme=='c' Bug
            if os.path.exists(str(target_path)):
                with open(target_path, "rb") as f:
                    file_buf = BytesIO(f.read())
                    return dinov3_tokenizer.Tokenizer(vocab_path=file_buf)

            return _orig_get_tokenizer(bpe_path_or_url=target_path, *args, **kwargs)

        dinov3_tokenizer.get_tokenizer = _patched_get_tokenizer
    except Exception as e:
        logging.warning(f"Failed to apply DINOv3 BPE patch: {e}")


def load_gkdt_model(model_type=None):
    """懒加载并缓存 GKDT 模型权重"""
    if model_type is None:
        model_type = settings_manager.load_settings().get("gkdt_model_type", "GKDT-L")
    device = settings_manager.get_device()

    if (_gkdt_model_cache["model"] is not None and
            _gkdt_model_cache["device"] == str(device) and
            _gkdt_model_cache["model_type"] == model_type):
        return _gkdt_model_cache["model"]

    logging.info(f"[GKDT] 正在加载姿态 AI 模型引擎 ({model_type}) 到设备 {device}...")

    cfg_candidates = [
        os.path.join(GKDT_ENGINE_DIR, "test_real_world", "configs", "gkd.yaml"),
        os.path.join(getattr(config, "BASE_DIR", ""), "gkdt_engine", "test_real_world", "configs", "gkd.yaml"),
    ]
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        cfg_candidates.insert(0, os.path.join(meipass, "gkdt_engine", "test_real_world", "configs", "gkd.yaml"))
    cfg_file = next((p for p in cfg_candidates if os.path.isfile(p)), cfg_candidates[0])

    is_research = "research" in str(model_type).lower()

    if "H" in str(model_type).upper():
        if is_research:
            candidate_paths = [
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-H_for_research", "model", "gkd.best"),
                os.path.join(GKDT_ENGINE_DIR, "output", "GKDT-H_for_research", "model", "gkd.best"),
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-H_for_app", "model", "gkd_fullset.best"),
                os.path.join(config.BASE_DIR, "checkpoints", "gkdt_h.best"),
            ]
        else:
            candidate_paths = [
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-H_for_app", "model", "gkd_fullset.best"),
                os.path.join(GKDT_ENGINE_DIR, "output", "GKDT-H_for_app", "model", "gkd_fullset.best"),
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-H_for_research", "model", "gkd.best"),
                os.path.join(config.BASE_DIR, "checkpoints", "gkdt_h.best"),
            ]
        opts = ["MODEL.ENCODER.DINOv3.VISUAL_ENCODER", "dinov3_vith16plus"]
    else:
        if is_research:
            candidate_paths = [
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-L_for_research", "model", "gkd.best"),
                os.path.join(GKDT_ENGINE_DIR, "output", "GKDT-L_for_research", "model", "gkd.best"),
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-L_for_app", "model", "gkd_fullset.best"),
                os.path.join(config.BASE_DIR, "checkpoints", "gkdt_l.best"),
            ]
        else:
            candidate_paths = [
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-L_for_app", "model", "gkd_fullset.best"),
                os.path.join(GKDT_ENGINE_DIR, "output", "GKDT-L_for_app", "model", "gkd_fullset.best"),
                os.path.join(config.BASE_DIR, "gkdt_engine", "output", "GKDT-L_for_research", "model", "gkd.best"),
                os.path.join(config.BASE_DIR, "checkpoints", "gkdt_l.best"),
            ]
        opts = ["MODEL.ENCODER.DINOv3.VISUAL_ENCODER", "dinov3_vitl16"]

    # 动态将 DINOv3 仓库路径重写为绝对路径，彻底避免相对路径导致的 FileNotFoundError
    dinov3_repo_candidates = [
        DINOV3_KD_DIR,
        os.path.join(GKDT_ENGINE_DIR, "network", "dinov3_kd"),
        os.path.join(config.BASE_DIR, "gkdt_engine", "network", "dinov3_kd"),
    ]
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        dinov3_repo_candidates.insert(0, os.path.join(meipass, "gkdt_engine", "network", "dinov3_kd"))
    dinov3_repo_dir = next((p for p in dinov3_repo_candidates if os.path.exists(os.path.join(p, "hubconf.py"))), DINOV3_KD_DIR)
    opts.extend(["MODEL.ENCODER.DINOv3.DINOv3_REPO_DIR", dinov3_repo_dir])

    ckpt_path = next((p for p in candidate_paths if os.path.isfile(p)), candidate_paths[0])

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"GKDT {model_type} model weights not found at '{ckpt_path}'. "
            "Please download the model from Settings -> Local Model Management."
        )

    try:
        with WorkingDirContext(GKDT_ENGINE_DIR):
            _apply_dinov3_bpe_path_patch()

            try:
                # noinspection PyUnresolvedReferences
                from gkd_inference_lib.gkd_inference import GKDInference
            except ImportError:
                # noinspection PyUnresolvedReferences
                from test_real_world.gkd_inference_lib.gkd_inference import GKDInference

            gkd_engine = GKDInference(
                cfg_file=cfg_file,
                checkpoint_path=ckpt_path,
                opts=opts
            )

        _gkdt_model_cache["model"] = gkd_engine
        _gkdt_model_cache["device"] = str(device)
        _gkdt_model_cache["model_type"] = model_type
        logging.info("[GKDT] 姿态 AI 模型引擎加载成功！")
        return gkd_engine

    except Exception as e:
        logging.error(f"[GKDT] 加载失败: {e}", exc_info=True)
        return None


def predict_pose_from_text(video_uuid, frame_number, class_label, custom_kps_texts=None, bbox=None):
    """
    文本提示关键点自动识别 (Text Prompt Pose Auto-Detection)
    带 SAM 2.1 空间越界熔断与三阶置信度判定 (v=0/1/2)
    """
    gkd_engine = load_gkdt_model()
    if gkd_engine is None:
        raise RuntimeError("GKDT model failed to initialize. Please check the logs.")

    # 0. 规范化 bbox 为 Python 原生 float list，防止 numpy array 导致的布尔隐式转换歧义
    if bbox is not None:
        try:
            bbox = [float(b) for b in list(bbox)]
        except Exception:
            bbox = None

    # 1. 确定关键点名称列表
    kps_texts = custom_kps_texts
    if not kps_texts:
        schema_raw = database.get_class_keypoint_schema(class_label, video_uuid=video_uuid)
        if schema_raw:
            schema_data = json.loads(schema_raw) if isinstance(schema_raw, str) else schema_raw
            kps_texts = schema_data.get('points') or schema_data.get('keypoints') or schema_data.get('kps') or []

    # Universal human pose fallback: if no custom schema configured, fallback to standard COCO-17
    if not kps_texts and str(class_label).strip().lower() in ('person', 'people', 'human', 'pedestrian'):
        from annotation_model import COCO_POSE_17_SCHEMA
        kps_texts = COCO_POSE_17_SCHEMA.get('keypoints', [])

    if not kps_texts:
        raise ValueError(f"Class [{class_label}] has no keypoint schema configured. Please configure a keypoint template or enter keypoint names on the right panel!")

    # 2. 读取当前帧图像路径与尺寸 (GOP 视频按需解码)
    image_path = file_storage.ensure_frame_image(video_uuid, frame_number)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Failed to read image: {image_path}")

    img_h, img_w = image_bgr.shape[:2]

    # 3. 计算 SAM 2.1 目标区域的合法动作延伸空间 (允许外扩 20% 作为手脚拉伸缓冲区)
    if bbox is not None and len(bbox) == 4:
        bw = bbox[2] - bbox[0]
        bh = bbox[3] - bbox[1]
        settings = settings_manager.load_settings()
        pad_ratio = float(settings.get("gkdt_bbox_padding", 0.20))
        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio
        min_x_allowed = max(0, bbox[0] - pad_x)
        min_y_allowed = max(0, bbox[1] - pad_y)
        max_x_allowed = min(img_w, bbox[2] + pad_x)
        max_y_allowed = min(img_h, bbox[3] + pad_y)
    else:
        min_x_allowed, min_y_allowed = 0, 0
        max_x_allowed, max_y_allowed = img_w, img_h

    # 4. 使用 GKDT 官方 demo() 位置参数调用
    with WorkingDirContext(GKDT_ENGINE_DIR):
        try:
            # noinspection PyUnresolvedReferences
            from gkd_inference_lib.gkd_inference import demo
        except ImportError:
            # noinspection PyUnresolvedReferences
            from test_real_world.gkd_inference_lib.gkd_inference import demo

        bbox_input = list(bbox) if (bbox is not None and len(bbox) > 0) else []
        with torch.inference_mode():
            predictions_o, predict_score, w_h_origin = demo(
                gkd_engine,
                image_path,
                bbox_input,
                "",
                [],
                kps_texts
            )

    # 5. 解析预测出的关键点坐标并施加【空间越界熔断】+【三阶置信度判定】
    keypoints_out = []
    xs, ys = [], []

    # 转换 Tensor 到 numpy
    if hasattr(predictions_o, 'cpu'):
        predictions_o = predictions_o.cpu().numpy()
    if hasattr(predict_score, 'cpu'):
        predict_score = predict_score.cpu().numpy()

    # 展平单目标 Batch 维度 (shape [1, N, 2] -> [N, 2])
    if len(np.shape(predictions_o)) == 3:
        predictions_o = predictions_o[0]
    if len(np.shape(predict_score)) == 2:
        predict_score = predict_score[0]

    for idx, name in enumerate(kps_texts):
        if idx < len(predictions_o):
            x = float(predictions_o[idx][0])
            y = float(predictions_o[idx][1])
            score = float(predict_score[idx]) if idx < len(predict_score) else 1.0
        else:
            x, y, score = 0.0, 0.0, 0.0

        # Non-finite coordinates/scores are absent points: NaN compares
        # False against every bound below and used to land as v=1.
        if finite_number(x) is None or finite_number(y) is None or finite_number(score) is None:
            x = x if finite_number(x) is not None else 0.0
            y = y if finite_number(y) is not None else 0.0
            score = 0.0
            is_out_of_bounds = True
        else:
            # === 核心判定逻辑升级 ===
            # A. 坐标越界检测（超出图像边界，或超出了 SAM 2.1 目标的动作安全区）
            is_out_of_bounds = (x < min_x_allowed or x > max_x_allowed or y < min_y_allowed or y > max_y_allowed)

        # B. 三阶概率与空间双重熔断机制 (根据系统 gkdt_kpt_conf_threshold 动态调整)
        kpt_conf_base = float(settings_manager.load_settings().get("gkdt_kpt_conf_threshold", 0.25))
        absent_thresh = max(0.05, kpt_conf_base * 0.48)
        visible_thresh = min(0.95, kpt_conf_base * 1.52)
        if is_out_of_bounds or score < absent_thresh:
            v = 0  # ⚪ 不存在 / 画面外 (Absent)
        elif score >= visible_thresh:
            v = 2  # 🟢 清晰可见 (Visible)
        else:
            v = 1  # 🟠 躯体遮挡 (Occluded)

        keypoints_out.append({
            'name': name,
            'x': round(x, 2),
            'y': round(y, 2),
            'v': v
        })

        # 只有存在或遮挡的点才参与包围框重新计算
        if v > 0:
            xs.append(x)
            ys.append(y)

    # 计算最终包围框
    calc_bbox = None
    if xs and ys:
        pad = 15
        calc_bbox = [
            max(0, int(min(xs) - pad)),
            max(0, int(min(ys) - pad)),
            min(img_w, int(max(xs) + pad)),
            min(img_h, int(max(ys) + pad))
        ]

    pose_object = {
        "id": f"pose_{int(time.time() * 1000)}_{uuid.uuid4().hex[:4]}",
        "type": "keypoint",
        "label": class_label,
        "bbox": calc_bbox or bbox,
        "keypoints": keypoints_out
    }

    if not is_valid_pose_object(pose_object):
        # Every keypoint absent (v=0): returning this would plant an
        # invisible ghost skeleton on the frame.
        raise ValueError(
            f"GKDT found no visible keypoints for '{class_label}' "
            "(all keypoints absent); pose discarded.")

    return pose_object


def predict_pose_from_sam_point(video_uuid, frame_number, class_label, point_coords, custom_kps_texts=None):
    """
    SAM 2.1 + GKDT 级联姿态生成 (带二段精准隔离)
    """
    import ultralytics_sam_tasks

    image_path = file_storage.ensure_frame_image(video_uuid, frame_number)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    # 1. SAM 2.1 点选分割，获取精准 Instance BBox
    sam_res = ultralytics_sam_tasks.predict_box_from_point_ultralytics(image_path, point_coords)
    if not sam_res:
        raise ValueError("SAM 2.1 failed to detect a valid object at the click position. Please click near the object center!")

    sam_bbox = [sam_res['x1'], sam_res['y1'], sam_res['x2'], sam_res['y2']]

    # 2. 传入带有越界熔断器的 GKDT 函数
    pose_object = predict_pose_from_text(
        video_uuid=video_uuid,
        frame_number=frame_number,
        class_label=class_label,
        custom_kps_texts=custom_kps_texts,
        bbox=sam_bbox
    )

    if 'polygon' in sam_res and sam_res['polygon']:
        pose_object['polygon'] = sam_res['polygon']
    if 'holes' in sam_res and sam_res['holes']:
        pose_object['holes'] = sam_res['holes']

    return pose_object


def predict_sam3_gkdt_batch_pose(video_uuid, frame_number, class_label, text_prompt=None, confidence=0.25, custom_kps_texts=None):
    """
    SAM3 开放词汇盲扫 + GKDT 级联全图多目标姿态识别 (TrueLAM Pose)
    1. 使用 SAM3 输入开放词汇文本 query 盲扫全图，提取画面中所有对应目标的 BBox 列表；
    2. 针对每一个 SAM3 识别出的目标 BBox，传入 GKDT 提取高精度骨架关键点 (带 20% 空间缓冲区与越界熔断)；
    3. 返回生成的所有姿态对象列表。
    """
    import ultralytics_sam_tasks

    prompt = text_prompt
    if not prompt:
        try:
            prompt = database.get_class_sam3_prompt(class_label, video_uuid=video_uuid)
        except Exception:
            pass
    if not prompt:
        prompt = class_label

    logging.info(f"[TrueLAM Pose] 正在使用 SAM3 盲扫全图 (Prompt: '{prompt}', Confidence: {confidence})...")

    # 1. SAM3 全图开放词汇目标检索
    sam3_res = ultralytics_sam_tasks.sam3_query_frame(
        video_uuid=video_uuid,
        frame_number=int(frame_number),
        text_prompt=prompt,
        confidence=confidence
    )

    if not sam3_res:
        logging.info(f"[TrueLAM Pose] SAM3 未能识别到符合 '{prompt}' 的目标。")
        return PredictionList([], skipped_degenerate=skipped_of(sam3_res), skipped_errors=errors_of(sam3_res))

    logging.info(f"[TrueLAM Pose] SAM3 找到 {len(sam3_res)} 个目标，开始批量级联 GKDT 识别...")

    pose_objects = []
    skipped_degenerate = skipped_of(sam3_res)
    skipped_errors = errors_of(sam3_res)
    for idx, item in enumerate(sam3_res):
        box = item.get("box")  # [x1, y1, x2, y2]
        score = item.get("score", 1.0)
        if box and len(box) == 4:
            try:
                pose_obj = predict_pose_from_text(
                    video_uuid=video_uuid,
                    frame_number=frame_number,
                    class_label=class_label,
                    custom_kps_texts=custom_kps_texts,
                    bbox=box
                )
                if not is_valid_pose_object(pose_obj):
                    skipped_degenerate += 1
                    continue
                pose_obj['confidence'] = round(float(score), 4)
                pose_objects.append(pose_obj)
            except Exception as e:
                # A model/runtime exception is not a degenerate
                # prediction; count it separately.
                skipped_errors += 1
                logging.warning(f"[TrueLAM Pose] 目标 #{idx+1} BBox {box} GKDT 姿态识别跳过: {e}")
        else:
            skipped_degenerate += 1

    return PredictionList(pose_objects, skipped_degenerate=skipped_degenerate, skipped_errors=skipped_errors)
