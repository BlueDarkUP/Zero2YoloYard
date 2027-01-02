import logging
import os
import threading
import torch
import numpy as np
import cv2
import shutil
import gc
import uuid
from collections import OrderedDict
from PIL import Image
from annotation_model import mask_to_polygon_and_holes

try:
    from sam2.build_sam import build_sam2_video_predictor, build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    HAS_SAM2 = True
except ImportError:
    logging.warning("[SAM2] SAM 2 engine not found. Fast point clicks disabled.")
    HAS_SAM2 = False

try:
    from sam3.model_builder import build_sam3_multiplex_video_predictor, build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    HAS_SAM3 = True
except Exception as e:
    logging.warning(f"[SAM3] SAM 3 engine not found ({e}). Text prompt features disabled.")
    HAS_SAM3 = False

import config
import database
import file_storage
from bbox_writer import convert_text_to_rects_and_labels
import settings_manager
from prediction_validation import (
    PredictionList, finite_number, is_valid_box, is_valid_obb,
    is_valid_obb_dict, is_valid_polygon, rounded_box, valid_holes,
)

_sam_cache = {
    "sam2_video_predictor": None,
    "sam2_image_predictor": None,
    "sam2_image_checkpoint": None,
    "sam2_image_device": None,
    "sam2_video_checkpoint": None,
    "sam2_video_device": None,
    "multiplex_predictor": None,
    "image_model": None,
    "image_processor": None,
    "image_checkpoint": None,
    "image_device": None,
    "video_checkpoint": None,
    "video_device": None,
}

def _load_sam2_models(mode="image"):
    """加载高精度的 SAM 2 基础引擎，支持动态模型架构与权重解析"""
    if not HAS_SAM2:
        return None
    settings = settings_manager.load_settings()
    if not settings.get('enable_sam_model', True):
        return None

    device = settings_manager.get_device()
    selected_ckpt = settings.get("sam_model_checkpoint", "sam2.1_l.pt")
    if not selected_ckpt or selected_ckpt == "none":
        selected_ckpt = "sam2.1_l.pt"

    # 规范化 checkpoint 路径
    checkpoint_path = os.path.abspath(os.path.join(config.BASE_DIR, "checkpoints", os.path.basename(selected_ckpt)))

    # 若指定路径不存在，尝试查找其他路径或自动探测已有模型
    if not os.path.exists(checkpoint_path):
        alt_path = os.path.abspath(os.path.join(config.BASE_DIR, selected_ckpt))
        if os.path.exists(alt_path):
            checkpoint_path = alt_path
        else:
            checkpoints_dir = os.path.join(config.BASE_DIR, "checkpoints")
            candidates = [
                "sam2.1_l.pt", "sam2.1_b.pt", "sam2.1_s.pt", "sam2.1_t.pt",
                "sam2_hiera_large.pt", "sam2_hiera_base_plus.pt", "sam2_hiera_small.pt", "sam2_hiera_tiny.pt"
            ]
            found_candidate = None
            for cand in candidates:
                cand_p = os.path.join(checkpoints_dir, cand)
                if os.path.exists(cand_p):
                    found_candidate = cand_p
                    break

            if not found_candidate and os.path.exists(checkpoints_dir):
                for fname in os.listdir(checkpoints_dir):
                    if "sam2" in fname.lower() and fname.endswith(".pt"):
                        found_candidate = os.path.join(checkpoints_dir, fname)
                        break

            if found_candidate:
                logging.info(f"[SAM2] Configured checkpoint '{selected_ckpt}' not found, auto-using available checkpoint: {found_candidate}")
                checkpoint_path = found_candidate
            else:
                logging.error(f"[SAM2] Checkpoint not found: {checkpoint_path} and no alternative SAM 2 model found in {checkpoints_dir}")
                return None

    # 根据选定 checkpoint 文件名动态匹配官方 YAML 配置文件
    ckpt_filename = os.path.basename(checkpoint_path).lower()
    if "_l." in ckpt_filename or "large" in ckpt_filename:
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    elif "_s." in ckpt_filename or "small" in ckpt_filename:
        model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
    elif "_t." in ckpt_filename or "tiny" in ckpt_filename:
        model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
    elif "_b" in ckpt_filename or "base" in ckpt_filename:
        model_cfg = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    else:
        model_cfg = settings.get("sam_model_config", "configs/sam2.1/sam2.1_hiera_b+.yaml")

    ckpt_key = f"sam2_{mode}_checkpoint"
    dev_key = f"sam2_{mode}_device"
    pred_key = f"sam2_{mode}_predictor"

    if (_sam_cache.get(ckpt_key) != checkpoint_path or str(_sam_cache.get(dev_key)) != str(device)):
        logging.info(f"[SAM2] Switch or init {mode} engine with {checkpoint_path} on {device}...")
        _sam_cache[pred_key] = None
        _sam_cache[ckpt_key] = checkpoint_path
        _sam_cache[dev_key] = str(device)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        if mode == "image" and _sam_cache["sam2_image_predictor"] is None:
            logging.info(f"[SAM2] Loading Image Predictor ({model_cfg}) on {device}...")
            _sam_cache["sam2_image_predictor"] = SAM2ImagePredictor(
                build_sam2(model_cfg, checkpoint_path, device=device)
            )
        elif mode == "video" and _sam_cache["sam2_video_predictor"] is None:
            logging.info(f"[SAM2] Loading Video Predictor ({model_cfg}) on {device}...")
            _sam_cache["sam2_video_predictor"] = build_sam2_video_predictor(
                model_cfg, checkpoint_path, device=device
            )
    except Exception as e:
        logging.error(f"[SAM2] Load failed: {e}", exc_info=True)
        return None

    return _sam_cache[pred_key]


def _load_sam3_models(mode="video"):
    settings = settings_manager.load_settings()
    if not settings.get('enable_sam_model', True):
        return None
    if not HAS_SAM3:
        return None

    if mode == "image":
        checkpoint_name = os.path.join("sam3", "sam3.pt")
    else:
        checkpoint_name = os.path.join("sam3.1_multiplex", "sam3.1_multiplex.pt")

    checkpoint_path = os.path.abspath(os.path.join(config.BASE_DIR, "checkpoints", checkpoint_name))
    if not os.path.exists(checkpoint_path):
        logging.info(f"[SAM3] Model checkpoint not found at: {checkpoint_path}. You can download it via Settings -> Model Management.")
        return None

    device = settings_manager.get_device()

    ckpt_key = f"{mode}_checkpoint"
    dev_key = f"{mode}_device"
    if (_sam_cache.get(ckpt_key) != checkpoint_path or str(_sam_cache.get(dev_key)) != str(device)):
        logging.info(f"[SAM3] Loading {mode} engine... Checkpoint: {checkpoint_name}")
        if mode == "video":
            _sam_cache["multiplex_predictor"] = None
        else:
            _sam_cache["image_model"] = None
            _sam_cache["image_processor"] = None
            clear_sam3_frame_state_cache()
        _sam_cache[ckpt_key] = checkpoint_path
        _sam_cache[dev_key] = device
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    try:
        if mode == "video" and _sam_cache["multiplex_predictor"] is None:
            _sam_cache["multiplex_predictor"] = build_sam3_multiplex_video_predictor(checkpoint_path=checkpoint_path, device=str(device))

        elif mode == "image" and _sam_cache["image_processor"] is None:
            _sam_cache["image_model"] = build_sam3_image_model(checkpoint_path=checkpoint_path, device=str(device))
            _sam_cache["image_processor"] = Sam3Processor(_sam_cache["image_model"], device=str(device))
    except Exception as e:
        logging.error(f"[SAM3] Error building model ({mode}): {e}")
        return None

    return _sam_cache["multiplex_predictor"] if mode == "video" else _sam_cache["image_processor"]


_sam3_frame_state_cache = OrderedDict()
_SAM3_QUERY_LOCK = threading.Lock()


def _sam3_frame_cache_put(key, value):
    _sam3_frame_state_cache[key] = value
    try:
        maxsize = int(settings_manager.load_settings().get('max_cache_size', 30))
    except Exception:
        maxsize = 30
    while len(_sam3_frame_state_cache) > maxsize:
        _sam3_frame_state_cache.popitem(last=False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def clear_sam3_frame_state_cache():
    _sam3_frame_state_cache.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _pixel_box_to_norm_cxcywh(box, img_w, img_h):
    x1, y1, x2, y2 = box
    return [
        (x1 + x2) / 2.0 / img_w,
        (y1 + y2) / 2.0 / img_h,
        max(1e-6, (x2 - x1) / img_w),
        max(1e-6, (y2 - y1) / img_h),
    ]


def _get_sam3_frame_state(processor, video_uuid, frame_number, image_path=None):
    cache_key = f"{video_uuid}_{frame_number}"
    if cache_key in _sam3_frame_state_cache:
        state = _sam3_frame_state_cache.pop(cache_key)
        _sam3_frame_state_cache[cache_key] = state
        return state

    if image_path is None:
        image_path = file_storage.ensure_frame_image(video_uuid, frame_number)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Frame image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device_type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device_type == "cuda" else torch.float32)
    with torch.inference_mode():
        with torch.autocast(device_type=device_type, dtype=dtype):
            state = processor.set_image(image)

    _sam3_frame_cache_put(cache_key, state)
    return state


def sam3_query_frame(video_uuid, frame_number, text_prompt=None, positive_boxes=None,
                      negative_boxes=None, confidence=0.25, image_path=None):
    if not text_prompt and not positive_boxes:
        raise ValueError("sam3_query_frame requires at least text_prompt or positive_boxes.")

    processor = _load_sam3_models(mode="image")
    if processor is None:
        raise RuntimeError("SAM 3.1 Image Processor is not initialized.")

    with _SAM3_QUERY_LOCK:
        state = _get_sam3_frame_state(processor, video_uuid, frame_number, image_path=image_path)
        processor.reset_all_prompts(state)

        img_w = state["original_width"]
        img_h = state["original_height"]

        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (device_type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device_type == "cuda" else torch.float32)

        old_threshold = processor.confidence_threshold
        processor.confidence_threshold = confidence
        try:
            with torch.inference_mode():
                with torch.autocast(device_type=device_type, dtype=dtype):
                    if text_prompt:
                        state = processor.set_text_prompt(prompt=text_prompt, state=state)
                    if positive_boxes:
                        for box in positive_boxes:
                            norm_box = _pixel_box_to_norm_cxcywh(box, img_w, img_h)
                            state = processor.add_geometric_prompt(box=norm_box, label=True, state=state)
                    if negative_boxes:
                        for box in negative_boxes:
                            norm_box = _pixel_box_to_norm_cxcywh(box, img_w, img_h)
                            state = processor.add_geometric_prompt(box=norm_box, label=False, state=state)
        finally:
            processor.confidence_threshold = old_threshold

        _sam3_frame_cache_put(f"{video_uuid}_{frame_number}", state)

        boxes = state.get("boxes", [])
        scores = state.get("scores", [])

    results = []
    skipped_degenerate = 0
    masks_tensor = state.get("masks", None)
    masks_np = None
    if masks_tensor is not None and torch.is_tensor(masks_tensor):
        try:
            if masks_tensor.ndim == 4 and masks_tensor.shape[1] == 1:
                masks_np = masks_tensor.squeeze(1).detach().cpu().numpy()
            else:
                masks_np = masks_tensor.detach().cpu().numpy()
        except Exception as e:
            logging.debug(f"[SAM3] 原生掩码提取失败: {e}")
            masks_np = None

    for i in range(len(boxes)):
        box_data = boxes[i]
        score = finite_number(scores[i]) if i < len(scores) else None
        if torch.is_tensor(box_data):
            box_data = box_data.detach().cpu().numpy().tolist()
        # int() truncation of a sub-pixel-wide box used to manufacture a
        # zero-width/height box; round, then let the unified validation decide.
        rounded = rounded_box(list(box_data)[:4]) if isinstance(box_data, (list, tuple)) else None
        if score is None:
            skipped_degenerate += 1
            continue
        if rounded is not None:
            x1, y1, x2, y2 = rounded
            polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        else:
            # Box alone is degenerate; a valid mask polygon below may
            # still save the instance (thin diagonal object).
            x1 = y1 = x2 = y2 = None
            polygon = []

        # 直接利用 SAM3 自身前向传播产出的高分辨率精确 Mask 提取多边形与内部空洞，毫秒级响应，彻底消除卡顿
        holes = []
        obb_dict = None
        polygon_source = "box_fallback"
        if masks_np is not None and i < len(masks_np):
            try:
                mask_i = (masks_np[i] > 0).astype(np.uint8)
                # Load original RGB lazily once if there are detected instances
                if '_sam3_img_rgb' not in locals():
                    _p = image_path or file_storage.ensure_frame_image(video_uuid, int(frame_number))
                    _bgr = cv2.imread(_p) if _p and os.path.exists(_p) else None
                    _sam3_img_rgb = cv2.cvtColor(_bgr, cv2.COLOR_BGR2RGB) if _bgr is not None else None
                if _sam3_img_rgb is not None:
                    mask_i = _recover_interior_holes(_sam3_img_rgb, mask_i)
                poly, h_list = mask_to_polygon_and_holes(mask_i, epsilon_factor=0.0015)
                if is_valid_polygon(poly):
                    polygon = poly
                    holes = valid_holes(h_list)
                    polygon_source = "mask"

                from obb_engine import compute_obb_from_mask
                obb_dict = compute_obb_from_mask(mask_i, mode="smart")
                if not is_valid_obb_dict(obb_dict):
                    obb_dict = None
            except Exception as e:
                logging.debug(f"[SAM3 多边形/OBB解析异常]: {e}")

        if x1 is None:
            # Degenerate box: only a valid mask polygon can stand in,
            # with the box re-derived from it.
            if not is_valid_polygon(polygon):
                skipped_degenerate += 1
                continue
            xs = [pt[0] for pt in polygon]
            ys = [pt[1] for pt in polygon]
            derived = rounded_box([min(xs), min(ys), max(xs), max(ys)])
            if derived is None:
                skipped_degenerate += 1
                continue
            x1, y1, x2, y2 = derived
        if not is_valid_polygon(polygon):
            polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            holes = []
            polygon_source = "box_fallback"
        res_item = {"box": [x1, y1, x2, y2], "polygon": polygon, "holes": holes,
                    "score": score, "polygon_source": polygon_source}
        if obb_dict is not None:
            res_item["obb"] = obb_dict
        results.append(res_item)

    results.sort(key=lambda r: r["score"], reverse=True)
    if skipped_degenerate:
        logging.info(f"[SAM3] Skipped {skipped_degenerate} degenerate prediction(s).")
    return PredictionList(results, skipped_degenerate=skipped_degenerate)


def warm_frame_cache(video_uuid, frame_number, image_path=None):
    processor = _load_sam3_models(mode="image")
    if processor is None:
        raise RuntimeError("SAM 3.1 Image Processor is not initialized.")
    with _SAM3_QUERY_LOCK:
        _get_sam3_frame_state(processor, video_uuid, frame_number, image_path=image_path)
    return True


def is_frame_cached(video_uuid, frame_number):
    return f"{video_uuid}_{frame_number}" in _sam3_frame_state_cache


def frame_cache_size():
    return len(_sam3_frame_state_cache)


_SAM2_PREDICT_LOCK = threading.RLock()
_sam2_cached_state = {"image_path": None, "mtime": None}


def _cluster_colors_lab(pixels_lab, k=12):
    """Fast representative Lab palette extraction via deterministic subsampling + k-means."""
    if pixels_lab is None or len(pixels_lab) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if len(pixels_lab) <= k:
        return pixels_lab.astype(np.float32)
    step = max(1, len(pixels_lab) // 512)
    sample = pixels_lab[::step].astype(np.float32)
    if len(sample) <= k:
        return sample
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    return centers


def _min_lab_distance(lab_img, centers):
    """Vectorized minimum Euclidean distance in Lab space from each pixel to centers."""
    if centers is None or len(centers) == 0:
        return np.full(lab_img.shape[:2], 999.0, dtype=np.float32)
    # lab_img: (H, W, 3), centers: (K, 3) -> (H, W)
    diff = lab_img[:, :, None, :] - centers[None, None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    return np.sqrt(np.min(dist_sq, axis=-1))


def _recover_interior_holes(
    image_rgb,
    mask_u8,
    positive_points=None,
    negative_points=None,
    logits_256=None,
    min_hole_area=12,
):
    """
    Recovers interior through-holes missed by SAM's 256x256 low-res mask decoder.
    Operates at full native image resolution inside the outer silhouette of mask_u8,
    comparing candidate interior regions against exterior background appearance,
    explicit negative-point colors, edge gradients, and SAM logit depressions.
    """
    if image_rgb is None or mask_u8 is None or not np.any(mask_u8):
        return mask_u8

    h_img, w_img = mask_u8.shape[:2]
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return mask_u8

    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = bx1 - bx0, by1 - by0
    if bw < 8 or bh < 8:
        return mask_u8

    pad = max(20, int(0.06 * max(bw, bh)))
    rx0 = max(0, bx0 - pad)
    ry0 = max(0, by0 - pad)
    rx1 = min(w_img, bx1 + pad)
    ry1 = min(h_img, by1 + pad)

    roi_rgb = image_rgb[ry0:ry1, rx0:rx1]
    roi_mask = (mask_u8[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)
    rh, rw = roi_mask.shape

    # 1. Build outer solid envelope so we only carve strictly interior holes
    ext_cnts, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not ext_cnts:
        return mask_u8
    filled_outer = np.zeros_like(roi_mask)
    cv2.drawContours(filled_outer, ext_cnts, -1, 1, thickness=cv2.FILLED)

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    interior_zone = cv2.erode(filled_outer, erode_k, iterations=1)
    if not np.any(interior_zone):
        return mask_u8

    # Preserve holes SAM already found inside filled_outer
    existing_holes = (filled_outer > 0) & (roi_mask == 0)

    # 2. Sample exterior background ring & clicked foreground Lab distributions
    roi_lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    roi_gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)

    ring_r = max(11, int(0.05 * max(bw, bh)))
    if ring_r % 2 == 0:
        ring_r += 1
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_r, ring_r))
    bg_ring = (cv2.dilate(filled_outer, dilate_k) > 0) & (filled_outer == 0)

    bg_pixels = roi_lab[bg_ring]
    neg_centers = np.empty((0, 3), dtype=np.float32)
    if negative_points:
        neg_pts_pixels = []
        for nx, ny in negative_points:
            lx, ly = int(round(nx)) - rx0, int(round(ny)) - ry0
            if 0 <= lx < rw and 0 <= ly < rh:
                y_a, y_b = max(0, ly - 3), min(rh, ly + 4)
                x_a, x_b = max(0, lx - 3), min(rw, lx + 4)
                patch = roi_lab[y_a:y_b, x_a:x_b].reshape(-1, 3)
                neg_pts_pixels.append(patch)
        if neg_pts_pixels:
            neg_arr = np.vstack(neg_pts_pixels)
            neg_centers = _cluster_colors_lab(neg_arr, k=8)

    bg_centers = _cluster_colors_lab(bg_pixels, k=14)

    # Collect foreground pixels from positive points + solid core of roi_mask
    fg_pix_list = []
    pos_local = []
    if positive_points:
        for px, py in positive_points:
            lx, ly = int(round(px)) - rx0, int(round(py)) - ry0
            if 0 <= lx < rw and 0 <= ly < rh:
                pos_local.append((lx, ly))
                y_a, y_b = max(0, ly - 4), min(rh, ly + 5)
                x_a, x_b = max(0, lx - 4), min(rw, lx + 5)
                patch_mask = roi_mask[y_a:y_b, x_a:x_b] > 0
                if np.any(patch_mask):
                    fg_pix_list.append(roi_lab[y_a:y_b, x_a:x_b][patch_mask])

    roi_logits = None
    fg_logit_med = 0.0
    if logits_256 is not None:
        full_logits = cv2.resize(logits_256.astype(np.float32), (w_img, h_img), interpolation=cv2.INTER_LINEAR)
        roi_logits = full_logits[ry0:ry1, rx0:rx1]
        pos_logits = roi_logits[roi_mask > 0]
        if len(pos_logits) > 0:
            fg_logit_med = float(np.median(pos_logits))
            high_conf_mask = (roi_mask > 0) & (roi_logits >= np.percentile(pos_logits, 60))
            if np.any(high_conf_mask):
                fg_pix_list.append(roi_lab[high_conf_mask])

    if not fg_pix_list:
        fg_pix_list.append(roi_lab[roi_mask > 0])

    fg_pixels = np.vstack(fg_pix_list) if fg_pix_list else np.empty((0, 3), dtype=np.float32)
    fg_centers = _cluster_colors_lab(fg_pixels, k=12)

    if len(bg_centers) == 0 and len(neg_centers) == 0:
        return mask_u8

    # 3. Compute perceptual Lab distances inside interior_zone
    dist_fg = _min_lab_distance(roi_lab, fg_centers)
    dist_bg = _min_lab_distance(roi_lab, bg_centers)
    dist_neg = _min_lab_distance(roi_lab, neg_centers) if len(neg_centers) > 0 else np.full_like(dist_fg, 999.0)

    # Candidate hole masks:
    # A) Matches exterior background significantly closer than foreground
    cand_a = (interior_zone > 0) & (roi_mask > 0) & (dist_bg < dist_fg * 0.85) & (dist_bg < 28.0) & (dist_fg > 14.0)
    # B) Matches any user negative-click hole color across the whole object
    cand_neg = (interior_zone > 0) & (roi_mask > 0) & (dist_neg < dist_fg * 0.80) & (dist_neg < 24.0) & (dist_fg > 12.0)
    # C) SAM logit valley + strong color separation from foreground
    cand_logit = np.zeros_like(cand_a)
    if roi_logits is not None:
        logit_thresh = max(1.0, fg_logit_med - 1.6)
        cand_logit = (interior_zone > 0) & (roi_mask > 0) & (roi_logits < logit_thresh) & (dist_fg > 20.0)

    cand_new = (cand_a | cand_neg | cand_logit).astype(np.uint8)
    if not np.any(cand_new):
        return mask_u8

    # Compute gradient magnitude for crisp boundary verification
    gx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy) / 4.0

    # Clean tiny 1-2px specks before connected component verification
    num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(cand_new, connectivity=4)
    carved_holes = existing_holes.copy()
    rim_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for cid in range(1, num_cc):
        area = int(stats_cc[cid, cv2.CC_STAT_AREA])
        if area < min_hole_area:
            continue
        x_c = int(stats_cc[cid, cv2.CC_STAT_LEFT])
        y_c = int(stats_cc[cid, cv2.CC_STAT_TOP])
        w_c = int(stats_cc[cid, cv2.CC_STAT_WIDTH])
        h_c = int(stats_cc[cid, cv2.CC_STAT_HEIGHT])

        # Slice sub-ROI for component verification
        sx0, sy0 = max(0, x_c - 4), max(0, y_c - 4)
        sx1, sy1 = min(rw, x_c + w_c + 4), min(rh, y_c + h_c + 4)

        comp_sub = (labels_cc[sy0:sy1, sx0:sx1] == cid).astype(np.uint8)

        # Safety 1: Never carve out a region containing/touching any positive click point
        touch_pos = False
        for px, py in pos_local:
            if sx0 <= px < sx1 and sy0 <= py < sy1:
                ly_s, lx_s = py - sy0, px - sx0
                # Check 3px neighborhood around click
                ya, yb = max(0, ly_s - 3), min(comp_sub.shape[0], ly_s + 4)
                xa, xb = max(0, lx_s - 3), min(comp_sub.shape[1], lx_s + 4)
                if np.any(comp_sub[ya:yb, xa:xb]):
                    touch_pos = True
                    break
        if touch_pos:
            continue

        # Rim around component inside remaining foreground
        dil_sub = cv2.dilate(comp_sub, rim_k)
        rim_sub = (dil_sub > 0) & (comp_sub == 0) & (roi_mask[sy0:sy1, sx0:sx1] > 0)
        if np.sum(rim_sub) < 6:
            continue

        # Edge strength along component border
        border_sub = (cv2.dilate(comp_sub, np.ones((3, 3), np.uint8)) > 0) & (cv2.erode(comp_sub, np.ones((3, 3), np.uint8)) == 0)
        edge_vals = grad_mag[sy0:sy1, sx0:sx1][border_sub]
        mean_edge = float(np.percentile(edge_vals, 75)) if len(edge_vals) > 0 else 0.0

        comp_lab_med = np.median(roi_lab[sy0:sy1, sx0:sx1][comp_sub > 0], axis=0)
        rim_lab_med = np.median(roi_lab[sy0:sy1, sx0:sx1][rim_sub], axis=0)
        rim_contrast = float(np.linalg.norm(comp_lab_med - rim_lab_med))

        # Distances to exterior background and negative points
        comp_bg_dist = float(np.min(np.linalg.norm(bg_centers - comp_lab_med, axis=1))) if len(bg_centers) > 0 else 999.0
        comp_neg_dist = float(np.min(np.linalg.norm(neg_centers - comp_lab_med, axis=1))) if len(neg_centers) > 0 else 999.0

        is_valid_hole = False
        if comp_bg_dist < rim_contrast * 0.78 and comp_bg_dist < 28.0 and rim_contrast >= 14.0 and mean_edge >= 10.0:
            is_valid_hole = True
        elif comp_neg_dist < rim_contrast * 0.75 and comp_neg_dist < 25.0 and rim_contrast >= 12.0 and mean_edge >= 9.0:
            is_valid_hole = True
        elif roi_logits is not None:
            comp_logit = float(np.median(roi_logits[sy0:sy1, sx0:sx1][comp_sub > 0]))
            rim_logit = float(np.median(roi_logits[sy0:sy1, sx0:sx1][rim_sub]))
            if comp_logit < rim_logit - 1.2 and rim_contrast >= 18.0 and mean_edge >= 12.0:
                is_valid_hole = True

        if is_valid_hole:
            carved_holes[sy0:sy1, sx0:sx1][comp_sub > 0] = True

    refined_roi = roi_mask.copy()
    refined_roi[carved_holes] = 0

    out_mask = mask_u8.copy()
    out_mask[ry0:ry1, rx0:rx1] = refined_roi
    return out_mask


def predict_box_from_point_ultralytics(image_path, point_coords=None, points=None, auto_carve_holes=True):
    predictor = _load_sam2_models(mode="image")
    if predictor is None:
        logging.error("[Engine Switch] SAM 2 is offline, point click unavailable.")
        return None

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return None
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Parse prompt points list (supports single point_coords or multi-point list with label 1/0)
    pts_coords = []
    pts_labels = []
    if points and isinstance(points, list):
        for p in points:
            if isinstance(p, dict) and 'x' in p and 'y' in p:
                pts_coords.append([float(p['x']), float(p['y'])])
                pts_labels.append(int(p.get('label', 1)))
    elif point_coords is not None:
        pts_coords.append([float(point_coords[0]), float(point_coords[1])])
        pts_labels.append(1)

    if not pts_coords:
        return None

    pos_pts = [c for c, l in zip(pts_coords, pts_labels) if l == 1]
    neg_pts = [c for c, l in zip(pts_coords, pts_labels) if l == 0]

    try:
        file_mtime = os.path.getmtime(image_path) if os.path.exists(image_path) else None
        with _SAM2_PREDICT_LOCK:
            with torch.inference_mode():
                if _sam2_cached_state["image_path"] != image_path or _sam2_cached_state["mtime"] != file_mtime:
                    predictor.set_image(image_rgb)
                    _sam2_cached_state["image_path"] = image_path
                    _sam2_cached_state["mtime"] = file_mtime

                input_point = np.array(pts_coords, dtype=np.float32)
                input_label = np.array(pts_labels, dtype=np.int32)
                use_multimask = (len(pts_coords) == 1)

                masks, scores, low_res_logits = predictor.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    multimask_output=use_multimask
                )

                if masks is not None and masks.size > 0:
                    best_idx = 0
                    if len(masks) > 1 and scores is not None and len(scores) == len(masks):
                        best_score = float(np.max(scores))
                        best_idx = int(np.argmax(scores))
                        best_area = float(np.sum(masks[best_idx] > 0))
                        # If another high-scoring candidate mask of comparable size naturally preserves more holes, prefer it
                        best_holes_count = -1
                        for ci in range(len(masks)):
                            if float(scores[ci]) >= best_score - 0.05:
                                m_ci = masks[ci].astype(np.uint8)
                                area_ci = float(np.sum(m_ci > 0))
                                if best_area > 0 and area_ci > best_area * 1.35:
                                    continue
                                _, h_ci = mask_to_polygon_and_holes(m_ci, epsilon_factor=0.004)
                                if len(h_ci) > best_holes_count:
                                    best_holes_count = len(h_ci)
                                    best_idx = ci

                    mask = masks[best_idx]
                    logits_256 = low_res_logits[best_idx] if (low_res_logits is not None and best_idx < len(low_res_logits)) else None

                    mask_np = mask.astype(np.uint8)
                    if auto_carve_holes:
                        mask_np = _recover_interior_holes(
                            image_rgb,
                            mask_np,
                            positive_points=pos_pts,
                            negative_points=neg_pts,
                            logits_256=logits_256
                        )

                    rows = np.any(mask_np, axis=1)
                    cols = np.any(mask_np, axis=0)
                    if np.any(rows) and np.any(cols):
                        y_min, y_max = np.where(rows)[0][[0, -1]]
                        x_min, x_max = np.where(cols)[0][[0, -1]]
                        bbox = {'x1': int(x_min), 'y1': int(y_min), 'x2': int(x_max) + 1, 'y2': int(y_max) + 1}
                        if not is_valid_box([bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']]):
                            return None

                        polygon, holes = mask_to_polygon_and_holes(mask_np, epsilon_factor=0.0025)
                        polygon_source = 'mask'
                        if not is_valid_polygon(polygon):
                            polygon = [[bbox['x1'], bbox['y1']], [bbox['x2'], bbox['y1']],
                                       [bbox['x2'], bbox['y2']], [bbox['x1'], bbox['y2']]]
                            holes = []
                            polygon_source = 'box_fallback'
                        bbox['polygon'] = polygon
                        bbox['holes'] = valid_holes(holes)
                        bbox['polygon_source'] = polygon_source
                        if scores is not None and best_idx < len(scores):
                            _score = finite_number(scores[best_idx])
                            if _score is not None:
                                bbox['score'] = _score
                        return bbox
    except Exception as e:
        logging.error(f"[SAM2] Point predict failed: {e}", exc_info=True)
    return None


def prepare_chunk_images(video_uuid, chunk_start, chunk_end, temp_dir, inference_size, session):
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)
    frame_files = []
    video_info = database.get_video_entity(video_uuid)
    orig_w, orig_h = video_info['width'], video_info['height']
    for i, frame_num in enumerate(range(chunk_start, chunk_end + 1)):
        if session.get('stop_requested', False): return None, None, None
        src_path = file_storage.ensure_frame_image(video_uuid, frame_num)
        if not os.path.exists(src_path): continue
        img = cv2.imread(src_path)
        if img is None: continue
        img_resized = cv2.resize(img, (inference_size, inference_size))
        cv2.imwrite(os.path.join(temp_dir, f"{i:05d}.jpg"), img_resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_files.append(frame_num)
    return frame_files, orig_w, orig_h


def track_video_ultralytics(video_uuid, start_frame, end_frame, init_bboxes_text, session):
    predictor = _load_sam2_models(mode="video")
    if predictor is None: raise RuntimeError("SAM 2 Video Predictor offline.")

    settings = settings_manager.load_settings()
    inference_size = int(settings.get('batch_tracking_imgsz', 1024))
    chunk_size = int(settings.get('batch_tracking_chunk_size', 10))

    init_rects, init_labels, init_ids = convert_text_to_rects_and_labels(init_bboxes_text)

    active_objects = OrderedDict()
    for i, rect in enumerate(init_rects):
        oid = init_ids[i] or str(uuid.uuid4())
        active_objects[oid] = {
            "label": init_labels[i],
            "last_box": rect,
            "internal_id": i + 1
        }

    session['results'][start_frame] = init_bboxes_text
    session.setdefault('object_results', {})
    session['total'] = (end_frame - start_frame) + 1
    session['progress'] = 0

    current_start = start_frame
    base_temp_dir = os.path.join(config.STORAGE_DIR, "temp_sam2_tracking", str(uuid.uuid4()))

    try:
        while current_start <= end_frame:
            if session.get('stop_requested', False): break

            chunk_end = min(current_start + chunk_size - 1, end_frame)
            chunk_dir = os.path.join(base_temp_dir, f"chunk_{current_start}")

            frame_map, orig_w, orig_h = prepare_chunk_images(video_uuid, current_start, chunk_end, chunk_dir,
                                                             inference_size, session)
            if not frame_map or session.get('stop_requested', False): break

            inference_state = predictor.init_state(video_path=chunk_dir)

            scale_x = orig_w / inference_size
            scale_y = orig_h / inference_size

            for oid, obj_data in active_objects.items():
                box_orig = obj_data['last_box']
                box_resized = np.array([
                    box_orig[0] / scale_x,
                    box_orig[1] / scale_y,
                    box_orig[2] / scale_x,
                    box_orig[3] / scale_y
                ], dtype=np.float32)

                predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=0,
                    obj_id=obj_data['internal_id'],
                    box=box_resized
                )

            for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
                if session.get('stop_requested', False): break
                if out_frame_idx >= len(frame_map): continue
                global_frame_num = frame_map[out_frame_idx]
                if global_frame_num == start_frame: continue

                current_frame_lines = []
                current_frame_objects = []
                for i, out_obj_id in enumerate(out_obj_ids):
                    internal_id = int(out_obj_id)
                    target_oid = None
                    for oid, data in active_objects.items():
                        if data['internal_id'] == internal_id:
                            target_oid = oid
                            break
                    if not target_oid: continue

                    mask_np = (out_mask_logits[i] > 0.0).squeeze().cpu().numpy().astype(np.uint8)
                    cnts, _ = cv2.findContours(mask_np, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts:
                        c = max(cnts, key=cv2.contourArea)
                        x, y, w, h = cv2.boundingRect(c)
                        # Round instead of truncating (truncation shrank
                        # thin tracks to zero width), then skip whatever
                        # is still degenerate instead of writing it; the
                        # previous last_box stays as the next prompt.
                        tracked = rounded_box([x * scale_x, y * scale_y,
                                               (x + w) * scale_x, (y + h) * scale_y])
                        if tracked is None:
                            session['skipped_degenerate'] = session.get('skipped_degenerate', 0) + 1
                            continue
                        x1, y1, x2, y2 = tracked

                        active_objects[target_oid]['last_box'] = [x1, y1, x2, y2]
                        label = active_objects[target_oid]['label']

                        obb_str = ""
                        try:
                            c_scaled = c.astype(np.float32).copy()
                            c_scaled[:, 0, 0] *= scale_x
                            c_scaled[:, 0, 1] *= scale_y
                            rect = cv2.minAreaRect(c_scaled)
                            box_pts = cv2.boxPoints(rect)
                            ang = float(rect[2]) % 180.0
                            if rect[1][1] > rect[1][0]:
                                ang = (ang + 90.0) % 180.0
                            if is_valid_obb([[float(pt[0]), float(pt[1])] for pt in box_pts],
                                            float(rect[1][0]), float(rect[1][1])):
                                pts_str = "|".join(f"{pt[0]:.1f};{pt[1]:.1f}" for pt in box_pts)
                                obb_str = f",{pts_str}|{ang:.1f}"
                        except Exception:
                            obb_str = ""

                        current_frame_lines.append(f"{x1},{y1},{x2},{y2},{label},{target_oid}{obb_str}")
                        # Shape-faithful result: keep the mask polygon/holes
                        # and OBB corners, not just the AABB text line.
                        try:
                            poly_raw, holes_raw = mask_to_polygon_and_holes(
                                mask_np, epsilon_factor=0.0015)
                        except Exception:
                            poly_raw, holes_raw = [], []
                        polygon = [[round(pt[0] * scale_x, 2), round(pt[1] * scale_y, 2)]
                                   for pt in poly_raw]
                        holes = valid_holes(
                            [[[round(pt[0] * scale_x, 2), round(pt[1] * scale_y, 2)]
                              for pt in hole] for hole in holes_raw])
                        obj_pred = {
                            'id': target_oid, 'label': label,
                            'box': [x1, y1, x2, y2],
                            'polygon': polygon, 'holes': holes,
                            'polygon_source': ('mask' if is_valid_polygon(polygon)
                                               else 'box_fallback'),
                        }
                        if obb_str:
                            try:
                                rect2 = cv2.minAreaRect(c_scaled)
                                corners = [[round(float(pt[0]), 2), round(float(pt[1]), 2)]
                                           for pt in cv2.boxPoints(rect2)]
                                obj_pred['obb'] = {
                                    'corners': corners,
                                    'cx': round(float(rect2[0][0]), 2),
                                    'cy': round(float(rect2[0][1]), 2),
                                    'w': round(float(rect2[1][0]), 2),
                                    'h': round(float(rect2[1][1]), 2),
                                    'angle_deg': round(ang, 4),
                                    'method_used': 'TRACK_MIN_AREA_RECT'}
                            except Exception:
                                pass
                        current_frame_objects.append(obj_pred)

                session['results'][global_frame_num] = "\n".join(current_frame_lines)
                session.setdefault('object_results', {})[global_frame_num] = current_frame_objects
                session['progress'] = global_frame_num - start_frame

            predictor.reset_state(inference_state)
            if os.path.exists(chunk_dir): shutil.rmtree(chunk_dir)
            gc.collect()
            torch.cuda.empty_cache()

            current_start += chunk_size

    except Exception as e:
        logging.error(f"[SAM2] Video tracking failed: {e}", exc_info=True)
        session['status'] = 'FAILED'
        session['message'] = str(e)
    finally:
        if os.path.exists(base_temp_dir):
            shutil.rmtree(base_temp_dir, ignore_errors=True)
        if session.get('stop_requested', False):
            session['status'] = 'STOPPED'
        elif session['status'] in ['PROCESSING', 'BATCH_PROCESSING']:
            session['status'] = 'COMPLETED'




def get_sam_model():
    settings = settings_manager.load_settings()
    return settings.get('enable_sam_model', True) and (HAS_SAM2 or HAS_SAM3)