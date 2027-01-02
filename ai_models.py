import json
import logging
import os
import threading
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.hub
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import nms, box_iou

import config
import database
import file_storage
import settings_manager
from bbox_writer import convert_text_to_rects_and_labels
from prediction_validation import PredictionList, skipped_of

try:
    import ultralytics_sam_tasks as sam_tasks
except ImportError:
    logging.warning("ultralytics_sam_tasks.py not found or failed to import. All SAM features will be disabled.")
    sam_tasks = None

AI_MODEL_LOCK = threading.RLock()


def get_retrieval_text_for_class(class_name, video_uuid=None):
    try:
        prompt = database.get_class_sam3_prompt(class_name, video_uuid=video_uuid)
    except Exception as e:
        logging.warning(f"Failed to read sam3_prompt for class '{class_name}': {e}")
        prompt = None
    return prompt if prompt else class_name


def class_has_labeled_examples(class_name, video_uuid=None):
    try:
        sample_frames = database.get_all_frames_with_class(class_name, video_uuid=video_uuid)
        return bool(sample_frames)
    except Exception:
        return False


def postprocess_sam_results(results, nms_iou_threshold):
    """旧版 SAM1 结果后处理。SAM2/SAM3 已经内置置信度过滤/NMS，这里保留以防旧调用方还在用。"""
    DEVICE = settings_manager.get_device()
    if not results or not results[0].masks:
        return torch.empty(0, 4, device=DEVICE), torch.empty(0, 1, 1, device=DEVICE)
    all_boxes = results[0].boxes.xyxy.to(DEVICE)
    all_scores = results[0].boxes.conf.to(DEVICE)
    all_masks = results[0].masks.data.to(DEVICE)
    kept_indices = nms(all_boxes, all_scores, nms_iou_threshold)
    return all_boxes[kept_indices], all_masks[kept_indices]


def find_best_matching_masks_by_iou(reference_boxes_np, candidate_boxes_tensor):
    """给一组参考框，在候选框里按 IoU 找最佳匹配的下标。纯几何计算，和特征提取无关，原样保留。"""
    DEVICE = settings_manager.get_device()
    if len(reference_boxes_np) == 0 or len(candidate_boxes_tensor) == 0:
        return torch.tensor([], dtype=torch.long, device=DEVICE)
    reference_boxes_tensor = torch.tensor(reference_boxes_np, dtype=torch.float32, device=DEVICE)
    iou_matrix = box_iou(reference_boxes_tensor, candidate_boxes_tensor)
    return torch.argmax(iou_matrix, dim=1)


def _best_iou_match(target_box, candidate_results, min_iou=0.1):
    """
    在 sam3_query_frame() 的返回结果里，找和 target_box 重叠度最高的那一个。
    返回 (score, iou)；candidate_results 为空、或者最佳重叠度低于 min_iou（意味着
    "候选里其实没有一个真的和目标框对应"，只是矮子里拔将军选了个不相关的框）时，
    返回 (0.0, best_iou) —— 不能把一个跟目标框根本不重叠的候选的分数误当成目标框
    自己的匹配分数。
    """
    if not candidate_results:
        return 0.0, 0.0
    boxes = np.array([r["box"] for r in candidate_results], dtype=np.float32)
    scores = [r["score"] for r in candidate_results]
    cand = torch.from_numpy(boxes)
    tgt = torch.from_numpy(np.array([target_box], dtype=np.float32))
    ious = box_iou(tgt, cand)[0]
    best_idx = int(torch.argmax(ious).item())
    best_iou = float(ious[best_idx].item())
    if best_iou < min_iou:
        return 0.0, best_iou
    return float(scores[best_idx]), best_iou


def _calculate_region_color_hist(image_bgr, rect):
    """
    计算区域颜色直方图（HSV，中心裁剪 50% 避免背景/边缘干扰）。
    和 MobileNet 无关，是纯 OpenCV 的颜色特征，原样保留，一致性检查和智能选择的
    可选颜色校验都还在用它。
    """
    x1, y1, x2, y2 = [int(float(c)) for c in rect]
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    bw, bh = x2 - x1, y2 - y1
    margin_x, margin_y = int(bw * 0.25), int(bh * 0.25)
    cx1, cy1, cx2, cy2 = x1 + margin_x, y1 + margin_y, x2 - margin_x, y2 - margin_y
    if (cx2 - cx1) < 2 or (cy2 - cy1) < 2:
        cx1, cy1, cx2, cy2 = x1, y1, x2, y2

    roi = image_bgr[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        return None

    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_roi], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist.flatten()


def _color_hist_distance(hist_a, hist_b):
    return float(np.sum(np.abs(hist_a - hist_b)))


# ==============================================================================
# 启动 / 缓存管理
# ==============================================================================

def startup_ai_models():
    """
    初始化 AI 模型：SAM2 (点选/追踪) + SAM3 (开放词汇/框样例检索)。
    MobileNet 特征提取器已移除，不再需要单独的"特征提取器"加载分支。
    """
    settings = settings_manager.load_settings()

    if settings.get('enable_sam_model', True):
        if sam_tasks:
            logging.info("正在检查 SAM2 环境 (根据设置已启用)...")
            try:
                sam_tasks.get_sam_model()
            except Exception as e:
                logging.error(f"SAM2 初始化检查失败: {e}")
        else:
            logging.warning("SAM 库未安装，即使已在设置中启用，相关功能也无法使用。")
    else:
        logging.warning("SAM 模型已在系统设置中被禁用，将跳过加载以节省资源。")

    if settings.get('enable_feature_extractor', True):
        if sam_tasks:
            logging.info("正在预热 SAM3 检索引擎 (智能选择/LAM/批量应用/一致性检查)...")
            try:
                sam_tasks._load_sam3_models(mode="image")
            except Exception as e:
                logging.error(f"SAM3 检索引擎初始化检查失败: {e}")
    else:
        logging.warning("SAM3 检索类功能 (enable_feature_extractor) 已在系统设置中被禁用。")

    if settings.get('enable_cls_model', True):
        logging.info("正在检查分类模型 (CLIP) 环境 (根据设置已启用)...")
        try:
            import clip_model
            clip_model.clip_manager.get_available_models()
        except Exception as e:
            logging.warning(f"CLIP 分类模型初始化检查失败: {e}")
    else:
        logging.warning("分类模型 (CLIP) 已在系统设置中被禁用，将跳过预加载。")

    if settings.get('enable_pose_model', True):
        logging.info("正在检查姿态估计模型 (Grounded Pose) 环境 (根据设置已启用)...")
        try:
            import gkdt_tasks
        except Exception as e:
            logging.warning(f"姿态估计模型初始化检查失败: {e}")
    else:
        logging.warning("姿态估计模型 (Grounded Pose) 已在系统设置中被禁用，将跳过预加载。")


def clear_retrieval_engine_cache():
    if sam_tasks:
        try:
            sam_tasks.clear_sam3_frame_state_cache()
        except Exception as e:
            logging.error(f"Failed to clear SAM3 frame cache: {e}")


def warm_frame_cache(video_uuid, frame_number):
    if sam_tasks is None:
        raise RuntimeError("SAM feature is not installed.")
    return sam_tasks.warm_frame_cache(video_uuid, frame_number)


def is_frame_cached(video_uuid, frame_number):
    if sam_tasks is None:
        return False
    return sam_tasks.is_frame_cached(video_uuid, frame_number)


def lam_predict(video_uuid, frame_number, point_coords):
    if sam_tasks is None:
        return None, "SAM feature is not installed."

    with AI_MODEL_LOCK:
        frame_path = file_storage.ensure_frame_image(video_uuid, frame_number)

        bbox_dict = sam_tasks.predict_box_from_point_ultralytics(frame_path, point_coords)
        if not bbox_dict:
            return None, "SAM failed to find object at this point."

        clicked_box = [bbox_dict['x1'], bbox_dict['y1'], bbox_dict['x2'], bbox_dict['y2']]

        all_labels = database.get_all_class_labels(video_uuid=video_uuid)
        if not all_labels:
            return {"bbox": bbox_dict, "suggestions": []}, None

        suggestions = []
        for class_name in all_labels:
            retrieval_text = get_retrieval_text_for_class(class_name, video_uuid=video_uuid)
            try:
                class_results = sam_tasks.sam3_query_frame(
                    video_uuid, frame_number, text_prompt=retrieval_text, confidence=0.05
                )
            except Exception as e:
                logging.warning(f"LAM: SAM3 query failed for class '{class_name}': {e}")
                continue

            score, iou = _best_iou_match(clicked_box, class_results)
            if iou > 0.3:
                suggestions.append({"label": class_name, "score": round(score, 4)})

        suggestions.sort(key=lambda x: x['score'], reverse=True)
        return {"bbox": bbox_dict, "suggestions": suggestions[:5]}, None


def predict_from_one_shot(video_uuid, frame_number, positive_prompt_box, negative_prompt_boxes=None,
                           use_color=False):
    if sam_tasks is None:
        raise RuntimeError("SAM feature is not installed.")

    def _to_rect(b):
        if isinstance(b, (list, tuple)):
            return list(b)[:4]
        return [b.get('x1', 0), b.get('y1', 0), b.get('x2', 0), b.get('y2', 0)]

    prompt_rect = _to_rect(positive_prompt_box)
    negative_rects = [_to_rect(b) for b in (negative_prompt_boxes or [])]

    settings = settings_manager.load_settings()
    confidence = float(settings.get('default_preannotation_conf', 0.5))

    with AI_MODEL_LOCK:
        results = sam_tasks.sam3_query_frame(
            video_uuid, frame_number,
            positive_boxes=[prompt_rect],
            negative_boxes=negative_rects if negative_rects else None,
            confidence=confidence
        )

        if use_color and results:
            image_bgr = cv2.imread(file_storage.ensure_frame_image(video_uuid, frame_number))
            if image_bgr is not None:
                pos_hist = _calculate_region_color_hist(image_bgr, prompt_rect)
                if pos_hist is not None:
                    filtered = []
                    color_veto_threshold = float(settings.get('color_veto_threshold', 1.0))
                    for r in results:
                        cand_hist = _calculate_region_color_hist(image_bgr, r['box'])
                        if cand_hist is None or _color_hist_distance(cand_hist, pos_hist) < color_veto_threshold:
                            filtered.append(r)
                    results = PredictionList(filtered, skipped_degenerate=skipped_of(results))

    return results


def predict_from_dataset(video_uuid, frame_number, positive_prompt_box, negative_prompt_boxes=None, use_color=False):
    """Dataset-wide or multi-frame one-shot visual similarity prediction."""
    return predict_from_one_shot(video_uuid, frame_number, positive_prompt_box, negative_prompt_boxes=negative_prompt_boxes, use_color=use_color)


def predict_by_class_text(video_uuid, frame_number, class_name, confidence_threshold=None):
    if confidence_threshold is None:
        try:
            confidence_threshold = float(settings_manager.load_settings().get("default_confidence", 0.5))
        except Exception:
            confidence_threshold = 0.5
    if sam_tasks is None:
        raise RuntimeError("SAM feature is not installed.")

    retrieval_text = get_retrieval_text_for_class(class_name, video_uuid=video_uuid)
    with AI_MODEL_LOCK:
        results = sam_tasks.sam3_query_frame(
            video_uuid, frame_number, text_prompt=retrieval_text, confidence=confidence_threshold
        )
    return results


# ==============================================================================
# MobileNetV3 + HSV Color Vector Dataset AI Quality Review (QC)
# Restored from classic commits da8c825 / cda6d6c / 2e28cc1
# Supports Object Detection (bbox) and Segmentation (seg / polygon bounding box)
# Excludes classification (cls) and pose (keypoints)
# ==============================================================================

_mobilenet_qc_cache = {"model": None, "name": None}


def clear_mobilenet_qc_cache():
    global _mobilenet_qc_cache
    if _mobilenet_qc_cache.get("model") is not None:
        try:
            _mobilenet_qc_cache["model"].to('cpu')
        except Exception:
            pass
        del _mobilenet_qc_cache["model"]
    _mobilenet_qc_cache = {"model": None, "name": None}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_mobilenet_qc_model():
    global _mobilenet_qc_cache
    settings = settings_manager.load_settings()
    target_model_name = settings.get("mobilenet_model_name", "mobilenet_v3_large")
    device = settings_manager.get_device()

    if (_mobilenet_qc_cache.get("model") is not None and
            _mobilenet_qc_cache.get("name") == target_model_name):
        return _mobilenet_qc_cache["model"]

    logging.info(f"Loading MobileNet for dataset QC ({target_model_name}) onto {device}...")
    import torchvision.models as tv_models

    local_weights_map = {
        "mobilenet_v3_large": os.path.join(config.BASE_DIR, "checkpoints", "mobilenet", "mobilenet_v3_large-5c1a4163.pth"),
        "mobilenet_v3_small": os.path.join(config.BASE_DIR, "checkpoints", "mobilenet", "mobilenet_v3_small-047dcff4.pth"),
    }
    local_path = local_weights_map.get(target_model_name)
    if not (local_path and os.path.isfile(local_path) and os.path.getsize(local_path) > 1024 * 1024):
        try:
            th_cached = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(local_path))
            if os.path.isfile(th_cached) and os.path.getsize(th_cached) > 1024 * 1024:
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                import shutil
                shutil.copyfile(th_cached, local_path)
        except Exception:
            pass

    if local_path and os.path.isfile(local_path) and os.path.getsize(local_path) > 1024 * 1024:
        logging.info(f"Loading MobileNet weights from local checkpoint: {local_path}")
        if target_model_name == "mobilenet_v3_small":
            model = tv_models.mobilenet_v3_small(weights=None)
        else:
            model = tv_models.mobilenet_v3_large(weights=None)
        state_dict = torch.load(local_path, map_location='cpu')
        model.load_state_dict(state_dict)
    else:
        if target_model_name == "mobilenet_v3_small":
            model = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT)
        else:
            model = tv_models.mobilenet_v3_large(weights=tv_models.MobileNet_V3_Large_Weights.DEFAULT)
        try:
            th_cached = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(local_path))
            if os.path.isfile(th_cached) and not os.path.isfile(local_path):
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                import shutil
                shutil.copyfile(th_cached, local_path)
        except Exception:
            pass

    model.to(device).eval()
    _mobilenet_qc_cache["model"] = model
    _mobilenet_qc_cache["name"] = target_model_name
    return model


def calculate_color_histogram(image_bgr, rect):
    """
    Classic 16x16 2D HSV color histogram normalized to [0, 1].
    Faithfully restored from commit da8c825 / cda6d6c.
    """
    try:
        if image_bgr is None or image_bgr.size == 0:
            return None

        x1, y1, x2, y2 = [int(float(c)) for c in rect]
        h, w = image_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        roi = image_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_roi], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

        return hist.flatten()
    except Exception as e:
        logging.warning(f"Failed to calculate color histogram: {e}")
        return None


def extract_mobilenet_features(pil_image, target_rects):
    """
    Use MobileNetV3 to extract semantic feature vectors for target rects.
    Uses torchvision.ops.roi_align with ImageNet normalization, exactly as in 2e28cc1.
    """
    if not target_rects:
        return None

    device = settings_manager.get_device()
    pytorch_model = get_mobilenet_qc_model()

    with torch.no_grad():
        from torchvision.transforms.functional import to_tensor
        img_tensor = to_tensor(pil_image).to(device)

        w_img, h_img = pil_image.size
        clamped_rects = []
        for r in target_rects:
            x1 = max(0.0, min(float(w_img - 1), float(r[0])))
            y1 = max(0.0, min(float(h_img - 1), float(r[1])))
            x2 = max(x1 + 1.0, min(float(w_img), float(r[2])))
            y2 = max(y1 + 1.0, min(float(h_img), float(r[3])))
            clamped_rects.append([x1, y1, x2, y2])

        target_rects_np = np.array(clamped_rects, dtype=np.float32)
        boxes_for_crop = torch.from_numpy(target_rects_np).to(device)

        box_indices = torch.zeros(boxes_for_crop.size(0), 1, device=device)
        boxes_for_roi = torch.cat([box_indices, boxes_for_crop], dim=1)

        import torchvision.ops
        batch_of_crops = torchvision.ops.roi_align(
            img_tensor.unsqueeze(0),
            boxes_for_roi,
            output_size=(224, 224),
            spatial_scale=1.0,
            aligned=True
        )

        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        batch_tensor = (batch_of_crops - IMAGENET_MEAN) / IMAGENET_STD

        use_autocast = settings_manager.load_settings().get('use_autocast', True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda' and use_autocast)):
            features_map = pytorch_model.features(batch_tensor)
            pooled_features = pytorch_model.avgpool(features_map)
            final_features = torch.flatten(pooled_features, 1)

        return final_features.detach().cpu()


def check_dataset_consistency(dataset_uuid, enable_color_check=True):
    """
    Dataset AI Quality Control & Consistency Audit.
    Faithfully restored from classic MobileNetV3 + HSV Color Vector logic (da8c825 / cda6d6c / 2e28cc1).
    Supports Object Detection (bbox) and Segmentation (seg / polygon bounding box).
    Excludes classification (cls) and pose (keypoint).
    """
    settings = settings_manager.load_settings()
    color_confusion_factor = float(settings.get('color_confusion_factor', 2.0))
    semantic_confusion_margin = float(settings.get('consistency_confusion_margin', 0.20))

    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        return None, None, "Dataset not found."

    video_uuids = json.loads(dataset.get('video_uuids') or '[]')
    video_info_cache = {vu: (database.get_video_entity(vu) or {}) for vu in video_uuids}

    export_format = dataset.get('export_format', '')
    is_classification = (export_format in ['folder_classification', 'yolo_cls']) or any(
        video_info_cache.get(vu, {}).get('annotation_type') == 'classification' for vu in video_uuids
    )
    is_pose = (export_format in ['coco_pose', 'yolo_pose']) or any(
        video_info_cache.get(vu, {}).get('annotation_type') == 'pose' for vu in video_uuids
    )

    if is_classification or is_pose:
        return set(), [], "AI quality review is currently only supported for Object Detection (bbox) and Segmentation (seg) datasets."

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

    if not all_frames:
        return set(), [], "No labeled bounding boxes or segmentation instances found in this dataset."

    from annotation_model import AnnotationData
    from bbox_writer import convert_text_to_rects_and_labels

    all_bboxes_info = []
    frames_to_process = defaultdict(list)

    for i, frame in enumerate(all_frames):
        rects, labels = [], []

        # 1. First priority: annotations_json (supports bbox and polygon)
        if frame.get('annotations_json') and frame['annotations_json'].strip():
            try:
                ann_data = AnnotationData.from_json(frame['annotations_json'])
                for obj in ann_data.objects:
                    r = None
                    if obj.type == 'bbox' and obj.bbox and len(obj.bbox) == 4:
                        r = [float(obj.bbox[0]), float(obj.bbox[1]), float(obj.bbox[2]), float(obj.bbox[3])]
                    elif obj.type == 'polygon' and obj.polygon:
                        xs = [float(pt[0]) for pt in obj.polygon]
                        ys = [float(pt[1]) for pt in obj.polygon]
                        if xs and ys:
                            r = [min(xs), min(ys), max(xs), max(ys)]

                    if r and obj.label:
                        rects.append(r)
                        labels.append(obj.label)
            except Exception as e:
                logging.warning(f"Error parsing annotations_json for frame {frame['video_uuid']}/{frame['frame_number']}: {e}")

        # 2. Fallback: bboxes_text
        if not rects and frame.get('bboxes_text') and frame['bboxes_text'].strip():
            try:
                r_list, l_list, _ = convert_text_to_rects_and_labels(frame['bboxes_text'])
                rects.extend(r_list)
                labels.extend(l_list)
            except Exception as e:
                logging.warning(f"Error parsing bboxes_text for frame {frame['video_uuid']}/{frame['frame_number']}: {e}")

        for j, rect in enumerate(rects):
            box_info = {
                'image_index': i,
                'rect': rect,
                'label': labels[j],
                'video_uuid': frame['video_uuid'],
                'frame_number': frame['frame_number'],
                'embedding': None,
                'color_hist': None
            }
            frames_to_process[f"{frame['video_uuid']};{frame['frame_number']}"].append((len(all_bboxes_info), rect))
            all_bboxes_info.append(box_info)

    if not all_bboxes_info:
        return set(), [], "No valid object instances (bbox/seg) found in this dataset."

    logging.info(f"AI Quality Control: Processing {len(frames_to_process)} unique frames with {len(all_bboxes_info)} instances...")

    for frame_key, rect_data in frames_to_process.items():
        video_uuid, frame_number_str = frame_key.split(';')
        frame_number = int(frame_number_str)
        image_path = file_storage.ensure_frame_image(video_uuid, frame_number)
        if not os.path.exists(image_path):
            continue

        image_bgr = cv2.imread(image_path)
        if image_bgr is None or image_bgr.size == 0:
            continue

        rects_in_frame = [r for _, r in rect_data]

        try:
            pil_image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            embeddings = extract_mobilenet_features(pil_image, rects_in_frame)
        except Exception as e:
            logging.error(f"MobileNet feature extraction failed for frame {frame_key}: {e}", exc_info=True)
            embeddings = None

        for i, (global_idx, rect) in enumerate(rect_data):
            if embeddings is not None and i < len(embeddings):
                all_bboxes_info[global_idx]['embedding'] = embeddings[i]

            if enable_color_check:
                color_hist = calculate_color_histogram(image_bgr, rect)
                if color_hist is not None:
                    all_bboxes_info[global_idx]['color_hist'] = color_hist

    all_features_by_class = defaultdict(list)
    for info in all_bboxes_info:
        if info['embedding'] is not None and (not enable_color_check or info['color_hist'] is not None):
            all_features_by_class[info['label']].append(info)

    prototype_library = {}
    for class_name, infos in all_features_by_class.items():
        if len(infos) > 0:
            prototype_library[class_name] = {}
            embeddings_tensor = torch.stack([info['embedding'] for info in infos])
            prototype_library[class_name]['semantic'] = torch.mean(embeddings_tensor, dim=0)
            if enable_color_check:
                color_hists = [info['color_hist'] for info in infos if info['color_hist'] is not None]
                if color_hists:
                    prototype_library[class_name]['color'] = np.mean(np.array(color_hists), axis=0)

    outlier_image_indices = set()

    for class_name, infos in all_features_by_class.items():
        if len(infos) < 5 or class_name not in prototype_library:
            continue

        for info in infos:
            is_outlier = False
            candidate_embedding = info['embedding']
            own_semantic_sim = F.cosine_similarity(
                candidate_embedding, prototype_library[class_name]['semantic'], dim=0
            ).item()

            for other_class, other_prototypes in prototype_library.items():
                if other_class == class_name:
                    continue
                other_semantic_sim = F.cosine_similarity(
                    candidate_embedding, other_prototypes['semantic'], dim=0
                ).item()
                if other_semantic_sim > own_semantic_sim + semantic_confusion_margin:
                    logging.info(
                        f"SEMANTIC outlier: A '{class_name}' (sim: {own_semantic_sim:.2f}) looks more like a '{other_class}' (sim: {other_semantic_sim:.2f}). Image index: {info['image_index']}"
                    )
                    is_outlier = True
                    break

            if is_outlier:
                outlier_image_indices.add(info['image_index'])
                continue

            if enable_color_check:
                if 'color' not in prototype_library[class_name] or info['color_hist'] is None:
                    continue

                if len(prototype_library) < 2:
                    continue

                candidate_color_hist = info['color_hist']
                dist_to_own_color = np.sum(np.abs(candidate_color_hist - prototype_library[class_name]['color']))

                min_dist_to_other_color = float('inf')
                closest_other_class = None

                for other_class, other_prototypes in prototype_library.items():
                    if other_class == class_name or 'color' not in other_prototypes:
                        continue
                    dist = np.sum(np.abs(candidate_color_hist - other_prototypes['color']))
                    if dist < min_dist_to_other_color:
                        min_dist_to_other_color = dist
                        closest_other_class = other_class

                if closest_other_class and min_dist_to_other_color * color_confusion_factor < dist_to_own_color:
                    logging.info(
                        f"COLOR outlier: A '{class_name}' (color dist: {dist_to_own_color:.2f}) has a color profile much closer to '{closest_other_class}' (color dist: {min_dist_to_other_color:.2f}). Image index: {info['image_index']}"
                    )
                    is_outlier = True

                if is_outlier:
                    outlier_image_indices.add(info['image_index'])

    message_keyword = "**category or color**" if enable_color_check else "**category**"
    count = len(outlier_image_indices)
    if count == 0:
        message = "AI review completed. No obvious labeling confusion issues were found."
    elif count == 1:
        message = f"AI review complete. Found {count} image with potential instances of {message_keyword} confusion."
    else:
        message = f"AI review complete. Found {count} images with potential instances of {message_keyword} confusion."

    return outlier_image_indices, all_bboxes_info, message

