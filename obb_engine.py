"""
obb_engine.py - Zero2YoloYard 生产级 OBB 旋转目标标注与定向几何拟合引擎

集成本地 SAM 2.1 高精度分割与 SAM 3 开放词汇语义部件拆解，
支持任意角度飞机、鸟类、车辆等定向目标的高精度单点自动贴合标注 (Oriented Bounding Box)。

核心功能:
1. SAM 2.1 零延迟交互分割 + 单图特征缓存 + 小目标局部高清重采样 (Auto-ROI)
2. SAM 3 语义部件主轴识别 (机身提取 / 去翼法 / 头尾质心连线)
3. 严格双侧镜像反射对称轴 (Bilateral Reflection Symmetry)
4. 距离变换加权 Huber IRLS-PCA (Core-Spine DistPCA) 拟合抗侧翼偏斜
5. 最小外接矩形紧凑投影 (Tight OBB Projection)
6. 快速掩码 OBB 计算接口 (用于 TrueLAM 全图盲扫与 SAM2 视频跟踪传播)
"""

import gc
import logging
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    HAS_SAM3 = True
except Exception:
    build_sam3_image_model = None
    Sam3Processor = None
    HAS_SAM3 = False

logger = logging.getLogger("obb_engine")

SAM2_CANDIDATES = [
    ("sam2.1_t.pt", "configs/sam2.1/sam2.1_hiera_t.yaml", "SAM 2.1 Tiny (~75 MB)"),
    ("sam2.1_s.pt", "configs/sam2.1/sam2.1_hiera_s.yaml", "SAM 2.1 Small (~88 MB)"),
    ("sam2.1_b.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml", "SAM 2.1 Base+ (~154 MB)"),
    ("sam2.1_l.pt", "configs/sam2.1/sam2.1_hiera_l.yaml", "SAM 2.1 Large (~428 MB)"),
]


def discover_available_sam2_models(checkpoints_dir: Optional[str] = None) -> List[Dict[str, str]]:
    """发现本地 checkpoints 目录中实际存在的 SAM 2.1 权重文件。"""
    if checkpoints_dir is None:
        checkpoints_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    available = []
    for filename, cfg, desc in SAM2_CANDIDATES:
        full_path = os.path.join(checkpoints_dir, filename)
        if os.path.isfile(full_path):
            size_mb = round(os.path.getsize(full_path) / (1024 * 1024), 1)
            available.append({
                "filename": filename,
                "config": cfg,
                "path": full_path,
                "description": desc,
                "size_mb": size_mb,
            })
    return available


def discover_sam3_model(checkpoints_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """发现本地 checkpoints/sam3/sam3.pt 语义分割权重。"""
    if checkpoints_dir is None:
        checkpoints_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    full_path = os.path.join(checkpoints_dir, "sam3", "sam3.pt")
    if os.path.isfile(full_path):
        return {
            "filename": "sam3.pt",
            "path": full_path,
            "description": "SAM 3 Image (Semantic Parts)",
            "size_mb": round(os.path.getsize(full_path) / (1024 * 1024), 1),
        }
    return None


def _angle_diff_mod180(a_deg: float, b_deg: float) -> float:
    """计算两个轴线方向角之间的最小夹角（模 180°，范围 [0, 90]）。"""
    d = abs((a_deg - b_deg) % 180.0)
    return min(d, 180.0 - d)


def _angle_diff_mod90(a_deg: float, b_deg: float) -> float:
    """计算两个无向矩形主轴角度之间的最小夹角（模 90°，范围 [0, 45]）。"""
    d = abs((a_deg - b_deg) % 90.0)
    return min(d, 90.0 - d)


def _clean_mask_around_click(
    mask: np.ndarray,
    click_xy: Optional[Tuple[float, float]] = None,
) -> Optional[np.ndarray]:
    """清洗二值掩码：保留包含点击点的主连通域和近距离连通块，剔除孤立噪点。"""
    mask_u8 = (mask > 0).astype(np.uint8)
    if int(mask_u8.sum()) < 8:
        return None

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return None

    comp_ids = list(range(1, num_labels))
    primary_id = None

    if click_xy is not None:
        px, py = int(round(click_xy[0])), int(round(click_xy[1]))
        h, w = mask_u8.shape
        if 0 <= py < h and 0 <= px < w and labels[py, px] > 0:
            primary_id = int(labels[py, px])
        else:
            best_dist = float("inf")
            for cid in comp_ids:
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if area < 8:
                    continue
                x, y, bw, bh, _ = stats[cid]
                dx = max(x - px, 0, px - (x + bw))
                dy = max(y - py, 0, py - (y + bh))
                dist_box = math.hypot(dx, dy)
                if dist_box < best_dist:
                    best_dist = dist_box
                    primary_id = cid

    if primary_id is None:
        primary_id = max(comp_ids, key=lambda c: int(stats[c, cv2.CC_STAT_AREA]))

    p_x, p_y, p_w, p_h, p_area = [int(v) for v in stats[primary_id]]
    p_diag = math.hypot(p_w, p_h)
    gap_limit = max(12.0, 0.045 * p_diag)

    kept = (labels == primary_id)
    for cid in comp_ids:
        if cid == primary_id:
            continue
        c_x, c_y, c_w, c_h, c_area = [int(v) for v in stats[cid]]
        if c_area < max(16, int(0.03 * p_area)):
            continue
        gap_x = max(0, max(p_x - (c_x + c_w), c_x - (p_x + p_w)))
        gap_y = max(0, max(p_y - (c_y + c_h), c_y - (p_y + p_h)))
        if math.hypot(gap_x, gap_y) <= gap_limit:
            kept |= (labels == cid)

    cleaned = kept.astype(np.uint8) * 255
    if int(cleaned.sum()) == 0:
        return None
    return cleaned


def _fill_interior_holes(mask_u8: np.ndarray) -> np.ndarray:
    """填充内部空洞，防止距离变换在躯干中心塌陷。"""
    filled = mask_u8.copy()
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    return filled


def _pca_orientation(pts: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """计算点集的加权 PCA 主轴角度 [0, 180) 与特征值长宽比 λ1/λ2。"""
    if len(pts) < 3:
        return 0.0, 1.0
    if weights is None:
        mean = pts.mean(axis=0)
        d = pts - mean
        cov = (d.T @ d) / max(len(pts), 1)
    else:
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-9:
            return _pca_orientation(pts, None)
        mean = np.average(pts, axis=0, weights=weights)
        d = pts - mean
        cov = (d.T * weights) @ d / w_sum

    vals, vecs = np.linalg.eigh(cov)
    major = vecs[:, 1]
    angle = math.degrees(math.atan2(float(major[1]), float(major[0]))) % 180.0
    ratio = float(vals[1] / max(vals[0], 1e-6))
    return angle, ratio


def _irls_dist_pca(pts: np.ndarray, dist_weights: np.ndarray, iters: int = 3) -> Tuple[float, float]:
    """迭代重加权最小二乘 (Huber IRLS) + 距离变换权重 PCA。"""
    w = dist_weights.copy()
    angle, ratio = _pca_orientation(pts, w)
    for _ in range(iters):
        w_sum = float(np.sum(w))
        if w_sum <= 1e-9:
            break
        mean = np.average(pts, axis=0, weights=w)
        d = pts - mean
        cov = (d.T * w) @ d / w_sum
        vals, vecs = np.linalg.eigh(cov)
        minor = vecs[:, 0]
        perp = np.abs(d @ minor)
        mad = max(float(np.median(perp)), 2.0)
        thresh = 1.5 * mad
        huber = np.where(perp <= thresh, 1.0, thresh / np.maximum(perp, 1e-6))
        w = dist_weights * huber
        major = vecs[:, 1]
        angle = math.degrees(math.atan2(float(major[1]), float(major[0]))) % 180.0
        ratio = float(vals[1] / max(vals[0], 1e-6))
    return angle, ratio


def _symmetry_axis_with_ortho(filled_crop: np.ndarray) -> Tuple[float, float, float, float]:
    """快速双侧镜像对称轴检测。"""
    h, w = filled_crop.shape
    scale = 64.0 / max(h, w, 1)
    nw, nh = max(4, int(round(w * scale))), max(4, int(round(h * scale)))
    small = cv2.resize((filled_crop > 0).astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((80, 80), dtype=np.float32)
    oy, ox = (80 - nh) // 2, (80 - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small

    moments = cv2.moments(canvas)
    if moments["m00"] <= 1e-6:
        return 0.0, 0.0, 0.0, 0.0
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]

    def eval_rot_sym(rot_deg: float) -> float:
        rot_m = cv2.getRotationMatrix2D((cx, cy), rot_deg, 1.0)
        rot_m[0, 2] += 39.5 - cx
        rot_m[1, 2] += 39.5 - cy
        warped = cv2.warpAffine(canvas, rot_m, (80, 80), flags=cv2.INTER_LINEAR)
        flipped = np.fliplr(warped)
        inter = float(np.minimum(warped, flipped).sum())
        union = float(np.maximum(warped, flipped).sum())
        return inter / max(union, 1e-6)

    coarse_angs = list(range(0, 180, 3))
    coarse_scores = np.array([eval_rot_sym(a) for a in coarse_angs], dtype=np.float32)
    best_idx = int(np.argmax(coarse_scores))
    best_rot = float(coarse_angs[best_idx])
    best_score = float(coarse_scores[best_idx])

    for a in np.linspace(best_rot - 3.0, best_rot + 3.0, 25):
        sc = eval_rot_sym(float(a))
        if sc > best_score:
            best_score = sc
            best_rot = float(a)

    axis_deg = (90.0 + best_rot) % 180.0
    ortho_score = eval_rot_sym((best_rot + 90.0) % 180.0)
    contrast = float(best_score - float(np.median(coarse_scores)))
    return axis_deg, best_score, contrast, ortho_score


def _project_tight_obb(contour_pts: np.ndarray, angle_deg: float) -> Dict[str, Any]:
    """沿指定轴角 angle_deg 投影轮廓点，生成紧凑定向外接矩形。"""
    rad = math.radians(angle_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux

    u_proj = contour_pts[:, 0] * ux + contour_pts[:, 1] * uy
    v_proj = contour_pts[:, 0] * vx + contour_pts[:, 1] * vy

    u_min, u_max = float(u_proj.min()), float(u_proj.max())
    v_min, v_max = float(v_proj.min()), float(v_proj.max())

    w = max(2.0, (u_max - u_min) + 1.0)
    h = max(2.0, (v_max - v_min) + 1.0)
    uc = 0.5 * (u_min + u_max)
    vc = 0.5 * (v_min + v_max)

    cx = uc * ux + vc * vx
    cy = uc * uy + vc * vy

    hw, hh = 0.5 * w, 0.5 * h
    corners = [
        [round(cx - hw * ux - hh * vx, 2), round(cy - hw * uy - hh * vy, 2)],
        [round(cx + hw * ux - hh * vx, 2), round(cy + hw * uy - hh * vy, 2)],
        [round(cx + hw * ux + hh * vx, 2), round(cy + hw * uy + hh * vy, 2)],
        [round(cx - hw * ux + hh * vx, 2), round(cy - hw * uy + hh * vy, 2)],
    ]

    long_edge_angle = angle_deg if w >= h else (angle_deg + 90.0) % 180.0
    return {
        "cx": round(cx, 2),
        "cy": round(cy, 2),
        "w": round(w, 2),
        "h": round(h, 2),
        "angle_deg": round(angle_deg % 180.0, 2),
        "long_edge_angle_deg": round(long_edge_angle, 2),
        "area": round(w * h, 1),
        "corners": corners,
    }


def _extract_mask_polygon(cleaned_mask: np.ndarray, max_points: int = 120) -> List[List[float]]:
    """提取简化后的掩码外轮廓多边形。"""
    cnts, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    largest = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    eps = max(1.0, 0.003 * peri)
    approx = cv2.approxPolyDP(largest, eps, True)
    while len(approx) > max_points and eps < peri * 0.05:
        eps *= 1.35
        approx = cv2.approxPolyDP(largest, eps, True)
    return [[round(float(pt[0][0]), 1), round(float(pt[0][1]), 1)] for pt in approx]


def _clean_core_mask(mask_bool: np.ndarray) -> np.ndarray:
    """提取语义躯干核心掩码。"""
    u8 = mask_bool.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel)
    if int(opened.sum()) < 25:
        opened = u8
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if n <= 1:
        return mask_bool
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    max_a = max(areas)
    kept = np.zeros_like(mask_bool, dtype=bool)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= max(25, int(0.18 * max_a)):
            kept |= (lbl == i)
    return kept if int(kept.sum()) >= 20 else mask_bool


def compute_obb_from_mask(
    mask: np.ndarray,
    click_xy: Optional[Tuple[float, float]] = None,
    mode: str = "smart",
    custom_angle_deg: Optional[float] = None,
    semantic_hint: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    将二值分割掩码转换为高精度定向外接矩形 (OBB)。
    """
    cleaned = _clean_mask_around_click(mask, click_xy=click_xy)
    if cleaned is None:
        return None

    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    all_cpts = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(np.float64)
    if len(all_cpts) < 3:
        return None

    ys_all, xs_all = np.where(cleaned > 0)
    x0, x1 = int(xs_all.min()), int(xs_all.max()) + 1
    y0, y1 = int(ys_all.min()), int(ys_all.max()) + 1
    crop_mask = cleaned[y0:y1, x0:x1]

    ch, cw = crop_mask.shape
    scale_est = min(1.0, 256.0 / max(ch, cw, 1))
    if scale_est < 1.0:
        ew, eh = max(8, int(round(cw * scale_est))), max(8, int(round(ch * scale_est)))
        est_mask = (cv2.resize(crop_mask, (ew, eh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
    else:
        est_mask = crop_mask

    est_padded = np.pad(est_mask, 4, mode="constant", constant_values=0)
    filled_padded = _fill_interior_holes(est_padded)

    eys, exs = np.where(filled_padded > 0)
    if len(eys) < 5:
        return None
    pts_est = np.column_stack([exs, eys]).astype(np.float64)

    # 1. PCA
    a_pca, r_pca = _pca_orientation(pts_est, None)

    # 2. 距离变换加权 PCA + IRLS
    dist = cv2.distanceTransform(filled_padded, cv2.DIST_L2, 5)
    w_dist = (dist[eys, exs] ** 3) + 1e-6
    a_dpca, r_dpca = _pca_orientation(pts_est, w_dist)
    a_irls, r_irls = _irls_dist_pca(pts_est, w_dist, iters=3)

    # 3. 对称轴
    a_sym, sym_iou, sym_contrast, ortho_sym_iou = _symmetry_axis_with_ortho(filled_padded)
    if sym_iou >= 0.85 and sym_contrast >= 0.14 and abs(sym_iou - ortho_sym_iou) <= 0.04 and r_dpca >= 1.35:
        ortho_axis = (a_sym + 90.0) % 180.0
        if _angle_diff_mod180(ortho_axis, a_dpca) < _angle_diff_mod180(a_sym, a_dpca):
            a_sym = ortho_axis
            sym_iou, ortho_sym_iou = ortho_sym_iou, sym_iou

    # 4. 最小外接矩形
    cv_rect = cv2.minAreaRect(all_cpts.astype(np.float32))
    (rw, rh) = cv_rect[1]
    a_min = float(cv_rect[2]) % 180.0
    a_min_long = (a_min + 90.0) % 180.0 if rh > rw else a_min

    has_strong_sym = (sym_iou >= 0.85 and sym_contrast >= 0.14)
    sem_valid = (
        semantic_hint is not None
        and (
            semantic_hint.get("method_tag") != "SEM-HEAD-TAIL"
            or not has_strong_sym
        )
    )
    method_tag = mode.upper()
    if custom_angle_deg is not None:
        chosen_angle = float(custom_angle_deg) % 180.0
        method_tag = "CUSTOM"
    elif mode == "semantic" and sem_valid:
        chosen_angle = float(semantic_hint["angle_deg"]) % 180.0
        method_tag = str(semantic_hint.get("method_tag", "SEMANTIC"))
    elif mode == "min_area":
        chosen_angle = a_min_long
        method_tag = "MINRECT"
    elif mode == "dist_pca":
        chosen_angle = a_irls
        method_tag = "DPCA"
    elif mode == "pca":
        chosen_angle = a_pca
        method_tag = "PCA"
    elif mode == "symmetry":
        chosen_angle = a_sym
        method_tag = "SYM"
    else:
        # "smart" 自适应融合
        if has_strong_sym:
            chosen_angle = a_sym
            method_tag = "SYM"
            diff_dpca = _angle_diff_mod180(a_sym, a_dpca)
            if r_dpca >= 2.2 and diff_dpca <= 4.0:
                chosen_angle = a_dpca
                method_tag = "SYM+DPCA"
            elif _angle_diff_mod180(a_sym, a_min_long) <= 2.5:
                box_sym = _project_tight_obb(all_cpts, a_sym)
                box_min = _project_tight_obb(all_cpts, a_min_long)
                if box_min["area"] <= box_sym["area"]:
                    chosen_angle = a_min_long
                    method_tag = "SYM+MIN"
        elif r_dpca >= 2.0 or r_irls >= 2.5:
            chosen_angle = a_irls
            method_tag = "IRLS-DPCA"
        elif r_pca >= 1.5:
            chosen_angle = a_pca
            method_tag = "PCA"
        else:
            chosen_angle = a_min_long
            method_tag = "MINRECT"

    obb = _project_tight_obb(all_cpts, chosen_angle)
    polygon = _extract_mask_polygon(cleaned)

    mask_area = int((cleaned > 0).sum())
    obb["method_used"] = method_tag
    obb["polygon"] = polygon
    obb["semantic_polygon"] = semantic_hint.get("core_polygon", []) if semantic_hint else []
    obb["mask_area"] = mask_area

    # 计算朝向主轴线段 (用于前端指示箭头)
    rad = math.radians(chosen_angle)
    axis_len = 0.5 * max(obb["w"], obb["h"])
    ax1 = round(obb["cx"] - axis_len * math.cos(rad), 2)
    ay1 = round(obb["cy"] - axis_len * math.sin(rad), 2)
    ax2 = round(obb["cx"] + axis_len * math.cos(rad), 2)
    ay2 = round(obb["cy"] + axis_len * math.sin(rad), 2)
    obb["orientation_axis"] = [[ax1, ay1], [ax2, ay2]]

    return obb


class Sam2ObbEngine:
    """SAM 2.1 分割 + SAM 3 语义部件主轴拟合引擎。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.predictor: Optional[SAM2ImagePredictor] = None
        self.model_info: Optional[Dict[str, Any]] = None
        self.sam3_model: Any = None
        self.sam3_processor: Any = None
        self.sam3_info: Optional[Dict[str, Any]] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._cached_image_id: Optional[str] = None
        self._cached_hw: Optional[Tuple[int, int]] = None
        self._active_session: Optional[Dict[str, Any]] = None

    def _autocast_ctx(self):
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.amp.autocast("cuda", dtype=dtype)
        return torch.amp.autocast("cpu", enabled=False)

    def ensure_loaded(self, preferred_filename: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            # 优先尝试复用系统中已有的 SAM 2 引擎
            try:
                import ultralytics_sam_tasks
                shared_pred = ultralytics_sam_tasks._load_sam2_models(mode="image")
                if shared_pred is not None:
                    self.predictor = shared_pred
                    self.model_info = {"filename": "shared_sam2", "description": "Shared SAM 2.1 Predictor"}
                    return self.model_info
            except Exception:
                pass

            available = discover_available_sam2_models()
            if not available:
                raise FileNotFoundError("未在 checkpoints/ 目录找到任何 SAM 2.1 权重文件。")

            target = None
            if preferred_filename:
                target = next((m for m in available if m["filename"] == preferred_filename), None)
            if target is None:
                target = available[0]

            if self.predictor is not None and self.model_info is not None and self.model_info.get("filename") == target["filename"]:
                return self.model_info

            t0 = time.perf_counter()
            logger.info(f"正在加载 {target['filename']} 到 {self.device}...")
            model = build_sam2(target["config"], target["path"], device=str(self.device))
            self.predictor = SAM2ImagePredictor(model)
            self.model_info = dict(target)
            self.model_info["load_time_s"] = round(time.perf_counter() - t0, 2)
            return self.model_info

    def ensure_sam3_loaded(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self.sam3_processor is not None:
                return self.sam3_info

            # 优先尝试复用系统中已有的 SAM 3 处理器
            try:
                import ultralytics_sam_tasks
                shared_proc = ultralytics_sam_tasks._load_sam3_models(mode="image")
                if shared_proc is not None:
                    self.sam3_processor = shared_proc
                    self.sam3_info = {"filename": "shared_sam3", "description": "Shared SAM 3 Image Processor"}
                    return self.sam3_info
            except Exception:
                pass

            if not HAS_SAM3:
                return None
            info = discover_sam3_model()
            if info is None:
                return None

            try:
                t0 = time.perf_counter()
                logger.info(f"正在加载 {info['filename']} 到 {self.device}...")
                self.sam3_model = build_sam3_image_model(checkpoint_path=info["path"], device=str(self.device))
                self.sam3_processor = Sam3Processor(self.sam3_model, device=str(self.device))
                self.sam3_info = dict(info)
                self.sam3_info["load_time_s"] = round(time.perf_counter() - t0, 2)
                return self.sam3_info
            except Exception as e:
                logger.warning(f"SAM 3 加载失败，已回退纯几何 OBB 算法: {e}")
                self.sam3_processor = None
                return None

    def _ensure_image_encoded(self, image_id: str, image_rgb: np.ndarray) -> float:
        if self._cached_image_id == image_id and getattr(self.predictor, '_is_image_set', False):
            return 0.0
        t0 = time.perf_counter()
        with torch.inference_mode(), self._autocast_ctx():
            self.predictor.set_image(image_rgb)
        self._cached_image_id = image_id
        self._cached_hw = image_rgb.shape[:2]
        return (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _select_best_mask_index(masks: np.ndarray, scores: np.ndarray) -> int:
        n, h, w = masks.shape
        img_area = float(h * w)
        areas = np.array([float((masks[i] > 0).sum()) for i in range(n)])
        valid = [i for i in range(n) if 8.0 <= areas[i] <= 0.85 * img_area]
        if not valid:
            valid = [i for i in range(n) if areas[i] >= 8.0] or [0]

        best_idx = max(valid, key=lambda i: float(scores[i]))
        best_score = float(scores[best_idx])

        for cand in sorted(valid):
            if cand <= best_idx:
                continue
            if (
                float(scores[cand]) >= best_score - 0.045
                and areas[cand] <= 0.70 * img_area
                and areas[cand] >= 1.35 * max(areas[best_idx], 1.0)
            ):
                best_idx = cand
                best_score = float(scores[cand])
        return best_idx

    def _query_sam3_part(self, state: Any, prompt: str, roi_full: np.ndarray, conf: float = 0.30):
        if self.sam3_processor is None:
            return None, 0.0, None

        self.sam3_processor.reset_all_prompts(state)
        old_conf = self.sam3_processor.confidence_threshold
        self.sam3_processor.confidence_threshold = conf
        try:
            with torch.inference_mode(), self._autocast_ctx():
                st = self.sam3_processor.set_text_prompt(prompt=prompt, state=state)
        finally:
            self.sam3_processor.confidence_threshold = old_conf

        masks = st.get("masks", None)
        scores = st.get("scores", [])
        if masks is None or len(scores) == 0:
            return None, 0.0, None

        masks_t = masks.squeeze(1) if (masks.ndim == 4 and masks.shape[1] == 1) else masks
        m_np = (masks_t > 0).detach().cpu().numpy()
        sc_np = scores.detach().float().cpu().numpy() if torch.is_tensor(scores) else np.array(scores, dtype=np.float32)

        kept = []
        best_sc = 0.0
        best_m = None
        for i in range(min(len(sc_np), len(m_np))):
            sc = float(sc_np[i])
            m = m_np[i]
            ma = int(m.sum())
            if ma < 15:
                continue
            inter = int((m & roi_full).sum())
            if inter / ma < 0.35:
                continue
            kept.append((sc, m))
            if sc > best_sc:
                best_sc = sc
                best_m = m

        if not kept:
            return None, 0.0, None

        union = np.zeros_like(roi_full, dtype=bool)
        for _, m in kept:
            union |= m
        return union, best_sc, best_m

    def _estimate_semantic_axis(self, image_rgb: np.ndarray, cleaned_mask: np.ndarray) -> Optional[Dict[str, Any]]:
        if self.ensure_sam3_loaded() is None or self.sam3_processor is None:
            return None

        t_s = time.perf_counter()
        full_mask = cleaned_mask > 0
        ys, xs = np.where(full_mask)
        if len(xs) < 30:
            return None

        bw = int(xs.max() - xs.min()) + 1
        bh = int(ys.max() - ys.min()) + 1
        pad = max(24, int(max(bw, bh) * 0.16))
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(image_rgb.shape[1], int(xs.max()) + 1 + pad)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(image_rgb.shape[0], int(ys.max()) + 1 + pad)

        roi_rgb = image_rgb[y0:y1, x0:x1]
        roi_full = full_mask[y0:y1, x0:x1]
        rh, rw = roi_rgb.shape[:2]
        scale = min(1.0, 768.0 / max(rh, rw, 1))
        if scale < 1.0:
            sw = max(32, int(round(rw * scale)))
            sh = max(32, int(round(rh * scale)))
            roi_in = cv2.resize(roi_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            roi_full_s = cv2.resize(roi_full.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        else:
            roi_in = roi_rgb
            roi_full_s = roi_full

        full_area_s = int(roi_full_s.sum())
        if full_area_s < 30:
            return None

        with torch.inference_mode(), self._autocast_ctx():
            state = self.sam3_processor.set_image(Image.fromarray(roi_in))

        def _map_poly(core_bool: np.ndarray) -> List[List[float]]:
            poly_s = _extract_mask_polygon((core_bool.astype(np.uint8)) * 255, max_points=90)
            return [[round(x0 + px / scale, 1), round(y0 + py / scale, 1)] for px, py in poly_s]

        # 阶段 1: 机身 (fuselage)
        _, fuse_sc, fuse_best = self._query_sam3_part(state, "fuselage", roi_full_s, conf=0.50)
        if fuse_best is not None:
            fuse_in = fuse_best & roi_full_s
            if int(fuse_in.sum()) / max(full_area_s, 1) >= 0.10:
                f_clean = _clean_core_mask(fuse_in)
                fys, fxs = np.where(f_clean)
                if len(fxs) >= 20:
                    ang_f, r_f = _pca_orientation(np.column_stack([fxs, fys]).astype(np.float64))
                    if r_f >= 2.2:
                        return {
                            "angle_deg": ang_f,
                            "method_tag": "SEM-FUSELAGE",
                            "score": fuse_sc,
                            "ratio": r_f,
                            "core_polygon": _map_poly(f_clean),
                            "elapsed_ms": (time.perf_counter() - t_s) * 1000.0,
                        }

        # 阶段 2: 去翼躯干 (body = mask - wing)
        wing_u, wing_sc, _ = self._query_sam3_part(state, "wing", roi_full_s, conf=0.32)
        if wing_u is not None:
            wing_in = wing_u & roi_full_s
            w_frac = int(wing_in.sum()) / max(full_area_s, 1)
            if 0.12 <= w_frac <= 0.85:
                body = _clean_core_mask(roi_full_s & (~wing_in))
                bys, bxs = np.where(body)
                if len(bxs) >= 25:
                    pts = np.column_stack([bxs, bys]).astype(np.float64)
                    ang_p, r_p = _pca_orientation(pts, None)
                    m8 = body.astype(np.uint8) * 255
                    dist = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
                    w_d = (dist[bys, bxs] ** 2) + 1e-6
                    ang_d, r_d = _irls_dist_pca(pts, w_d, iters=3)
                    if r_p >= 2.0:
                        return {
                            "angle_deg": ang_p,
                            "method_tag": "SEM-BODY",
                            "score": wing_sc,
                            "ratio": r_p,
                            "core_polygon": _map_poly(body),
                            "elapsed_ms": (time.perf_counter() - t_s) * 1000.0,
                        }
                    if r_d >= 2.0:
                        return {
                            "angle_deg": ang_d,
                            "method_tag": "SEM-BODY-D",
                            "score": wing_sc,
                            "ratio": r_d,
                            "core_polygon": _map_poly(body),
                            "elapsed_ms": (time.perf_counter() - t_s) * 1000.0,
                        }

        # 阶段 3: 头尾连线 (head -> tail)
        best_front_sc = 0.0
        best_front_m = None
        for f_prompt in ("airplane nose", "bird head", "beak"):
            _, f_sc, f_m = self._query_sam3_part(state, f_prompt, roi_full_s, conf=0.45)
            if f_m is not None and f_sc > best_front_sc:
                cand_in = f_m & roi_full_s
                if int(cand_in.sum()) >= 10:
                    best_front_sc = f_sc
                    best_front_m = cand_in

        _, tail_sc, tail_m = self._query_sam3_part(state, "tail", roi_full_s, conf=0.45)
        if best_front_m is not None and tail_m is not None:
            tail_in = tail_m & roi_full_s
            if int(tail_in.sum()) >= 10:
                fy, fx = np.where(best_front_m)
                ty, tx = np.where(tail_in)
                dx = float(tx.mean() - fx.mean())
                dy = float(ty.mean() - fy.mean())
                roi_diag = math.hypot(roi_in.shape[1], roi_in.shape[0])
                if math.hypot(dx, dy) >= 0.22 * roi_diag:
                    ang_ht = math.degrees(math.atan2(dy, dx)) % 180.0
                    return {
                        "angle_deg": ang_ht,
                        "method_tag": "SEM-HEAD-TAIL",
                        "score": min(best_front_sc, tail_sc),
                        "ratio": 0.0,
                        "core_polygon": [],
                        "elapsed_ms": (time.perf_counter() - t_s) * 1000.0,
                    }

        return None

    def predict(
        self,
        image_id: str,
        image_rgb: np.ndarray,
        points: List[List[float]],
        labels: List[int],
        mode: str = "semantic",
    ) -> Dict[str, Any]:
        """根据点提示执行分割并拟合 OBB。"""
        with self._lock:
            self.ensure_loaded()
            encode_ms = self._ensure_image_encoded(image_id, image_rgb)

            t_pred0 = time.perf_counter()
            pts_np = np.array(points, dtype=np.float32)
            lbl_np = np.array(labels, dtype=np.int32)

            with torch.inference_mode(), self._autocast_ctx():
                logits, scores, low_res = self.predictor.predict(
                    point_coords=pts_np,
                    point_labels=lbl_np,
                    multimask_output=True,
                    return_logits=True,
                )

            masks_bool = logits > 0.0
            chosen_idx = self._select_best_mask_index(masks_bool, scores)
            predict_ms = (time.perf_counter() - t_pred0) * 1000.0

            primary_click = (float(points[0][0]), float(points[0][1]))
            cleaned_for_sem = _clean_mask_around_click(masks_bool[chosen_idx], click_xy=primary_click)

            sem_res = None
            if mode == "semantic" and cleaned_for_sem is not None:
                sem_res = self._estimate_semantic_axis(image_rgb, cleaned_for_sem)

            obb = compute_obb_from_mask(
                masks_bool[chosen_idx],
                click_xy=primary_click,
                mode=mode,
                semantic_hint=sem_res,
            )

            if obb is None:
                raise RuntimeError("未能从点击点提取到有效的目标轮廓，请点击目标主体。")

            return {
                "obb": obb,
                "score": float(scores[chosen_idx]),
                "timing_ms": {
                    "encode": round(encode_ms, 1),
                    "predict": round(predict_ms, 1),
                    "total": round(encode_ms + predict_ms, 1),
                }
            }


# 全局单例
_GLOBAL_OBB_ENGINE: Optional[Sam2ObbEngine] = None
_GLOBAL_ENGINE_LOCK = threading.Lock()


def get_obb_engine() -> Sam2ObbEngine:
    global _GLOBAL_OBB_ENGINE
    with _GLOBAL_ENGINE_LOCK:
        if _GLOBAL_OBB_ENGINE is None:
            _GLOBAL_OBB_ENGINE = Sam2ObbEngine()
        return _GLOBAL_OBB_ENGINE


def predict_obb_from_point(
    image_input: Union[str, np.ndarray],
    click_xy: Tuple[float, float],
    mode: str = "semantic",
) -> Optional[Dict[str, Any]]:
    """对外统一便捷函数：单点预测高精度 OBB。"""
    engine = get_obb_engine()
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            return None
        img_bgr = cv2.imread(image_input)
        if img_bgr is None:
            return None
        image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        image_id = image_input
    else:
        image_rgb = image_input
        image_id = f"img_{id(image_input)}"

    try:
        res = engine.predict(
            image_id=image_id,
            image_rgb=image_rgb,
            points=[[float(click_xy[0]), float(click_xy[1])]],
            labels=[1],
            mode=mode,
        )
        return res.get("obb")
    except Exception as e:
        logger.error(f"[OBB Engine] predict_obb_from_point error: {e}", exc_info=True)
        return None
