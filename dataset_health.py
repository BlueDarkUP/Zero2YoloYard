import math
import numpy as np
import cv2
import itertools
from typing import Dict, List, Any, Optional
from collections import Counter
import file_storage
import database
from annotation_model import AnnotationData
from bbox_writer import convert_text_to_rects_and_labels


def _calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0.0, float(xB - xA)) * max(0.0, float(yB - yA))
    if interArea == 0.0:
        return 0.0

    boxAArea = max(0.0, float(boxA[2] - boxA[0])) * max(0.0, float(boxA[3] - boxA[1]))
    boxBArea = max(0.0, float(boxB[2] - boxB[0])) * max(0.0, float(boxB[3] - boxB[1]))

    union = float(boxAArea + boxBArea - interArea)
    if union <= 0.0:
        return 0.0

    return interArea / union



def calculate_shannon_entropy(class_counts: Dict[str, int]) -> Dict[str, float]:
    """
    Computes Shannon entropy and normalized entropy (0.0 to 1.0)
    for class distribution.
    """
    total = sum(class_counts.values())
    k = len(class_counts)
    if total <= 0 or k <= 1:
        return {
            "entropy": 0.0,
            "normalized_entropy": 1.0 if k <= 1 and total > 0 else 0.0,
            "k": k,
            "total_instances": total
        }

    entropy = 0.0
    for count in class_counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)

    max_entropy = math.log2(k)
    norm_entropy = (entropy / max_entropy) if max_entropy > 0 else 1.0
    return {
        "entropy": round(entropy, 4),
        "normalized_entropy": round(min(1.0, max(0.0, norm_entropy)), 4),
        "k": k,
        "total_instances": total
    }


def calculate_gini_coefficient(counts: List[int]) -> float:
    """
    Computes the Gini coefficient of inequality for class counts.
    0.0 = completely equal distribution, 1.0 = maximal inequality.
    """
    if not counts or len(counts) <= 1 or sum(counts) == 0:
        return 0.0
    
    sorted_counts = sorted(counts)
    n = len(sorted_counts)
    total = sum(sorted_counts)
    cumulative = 0
    gini_sum = 0
    for i, count in enumerate(sorted_counts):
        cumulative += count
        gini_sum += (2 * (i + 1) - n - 1) * count
    gini = gini_sum / (n * total) if total > 0 else 0.0
    return round(max(0.0, min(1.0, float(gini))), 4)


def calculate_blur_and_exposure(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Calculates Laplacian variance for sharpness/blur detection,
    and mean pixel intensity for exposure diagnostics.
    """
    if img_bgr is None or img_bgr.size == 0:
        return {"laplacian_var": 0.0, "is_blurry": False, "mean_intensity": 0.0, "exposure_status": "unknown"}
    
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_val = float(np.mean(gray))

    # Thresholds: lap_var < 60 is blurry, mean_val < 35 is underexposed, mean_val > 220 is overexposed
    is_blurry = bool(lap_var < 60.0)
    if mean_val < 35.0:
        exposure = "underexposed"
    elif mean_val > 220.0:
        exposure = "overexposed"
    else:
        exposure = "balanced"

    return {
        "laplacian_var": round(lap_var, 2),
        "is_blurry": is_blurry,
        "mean_intensity": round(mean_val, 2),
        "exposure_status": exposure
    }


def evaluate_dataset_health(dataset_uuid: str) -> Dict[str, Any]:
    """
    Roboflow & Label Studio commercial benchmark:
    Computes comprehensive 6-pillar dataset health score (0-100),
    identifies micro/giant bounding boxes, duplicate IoUs, split leakage,
    class imbalance, and provides an actionable quality checklist.
    """
    dataset = database.get_dataset_entity(dataset_uuid)
    if not dataset:
        return {"success": False, "message": f"Dataset {dataset_uuid} not found."}

    import json
    video_uuids = json.loads(dataset.get('video_uuids', '[]'))
    export_format = dataset.get('export_format', '')
    
    is_classification = export_format in ['folder_classification', 'yolo_cls']
    is_pose = export_format in ['coco_pose', 'yolo_pose']

    all_frames = []
    video_info_cache = {}
    for vu in video_uuids:
        v_info = database.get_video_entity(vu)
        if not v_info:
            continue
        video_info_cache[vu] = dict(v_info)
        for frame in database.get_annotated_video_frames(vu):
            all_frames.append({
                **dict(frame),
                'video_uuid': vu,
                'video_description': v_info.get('description', 'Unknown')
            })

    total_frames = len(all_frames)
    if total_frames == 0:
        return {
            "success": True,
            "dataset_uuid": dataset_uuid,
            "health_score": 0,
            "grade": "D",
            "grade_label": "EMPTY_DATASET",
            "total_frames": 0,
            "total_instances": 0,
            "class_counts": {},
            "entropy": {"entropy": 0.0, "normalized_entropy": 0.0, "k": 0, "total_instances": 0},
            "gini_index": 0.0,
            "imbalance_ratio": 1.0,
            "is_split_leakage_safe": True,
            "split_message": "No frames to evaluate.",
            "avg_sharpness": 0.0,
            "blurry_frames_count": 0,
            "blurry_frames": [],
            "duplicate_boxes_count": 0,
            "duplicate_boxes": [],
            "micro_boxes_count": 0,
            "micro_boxes": [],
            "giant_boxes_count": 0,
            "extreme_aspect_boxes_count": 0,
            "checklist": [
                {"item": "Dataset Content & Volume", "status": "FAIL", "severity": "HIGH", "detail": "Dataset contains 0 annotated frames. Please annotate frames before running dataset readiness analysis."}
            ],
            "deductions": ["Dataset contains 0 annotated frames (-100 pts)"],
            "recommendations": ["Add videos with annotated frames to this dataset to calculate production readiness metrics."]
        }

    class_counts = Counter()
    empty_frames_count = 0
    all_rects_by_frame = []
    extreme_aspect_boxes = []
    micro_boxes = []
    giant_boxes = []
    duplicate_boxes = []
    
    # 1. Parse annotations across all frames
    for idx, frame in enumerate(all_frames):
        vu = frame['video_uuid']
        fn = frame['frame_number']
        v_info = video_info_cache.get(vu, {})
        img_w = float(v_info.get('width') or 1920)
        img_h = float(v_info.get('height') or 1080)
        img_area = img_w * img_h

        rects = []
        labels = []

        if frame.get('annotations_json') and frame['annotations_json'].strip():
            try:
                ann = AnnotationData.from_json(frame['annotations_json'])
                if ann.classifications:
                    labels.extend(ann.classifications)
                for obj in ann.objects:
                    if obj.label:
                        labels.append(obj.label)
                    b = obj.get_bbox()
                    if b and len(b) == 4:
                        rects.append((obj.label or "unlabeled", [float(x) for x in b]))
            except Exception:
                pass

        if not labels and not rects and frame.get('bboxes_text'):
            r_list, l_list, _ = convert_text_to_rects_and_labels(frame['bboxes_text'])
            for r, l in zip(r_list, l_list):
                rects.append((l, [float(x) for x in r]))
                labels.append(l)

        for l in labels:
            class_counts[l] += 1

        if not labels and not rects:
            empty_frames_count += 1

        # Check box geometric anomalies
        for l, rect in rects:
            w = max(0.0, float(rect[2] - rect[0]))
            h = max(0.0, float(rect[3] - rect[1]))
            area = w * h
            if w <= 0 or h <= 0:
                continue

            bbox_coords = [float(x) for x in rect]

            # Aspect ratio
            ar = w / h
            if ar > 5.0 or ar < 0.2:
                extreme_aspect_boxes.append({
                    "frame": fn, "video_uuid": vu, "label": l,
                    "aspect_ratio": round(ar, 2), "bbox": bbox_coords
                })

            # Micro box (< 0.1% area or < 16px)
            if (area / img_area < 0.001) or (w < 16 and h < 16):
                micro_boxes.append({
                    "frame": fn, "video_uuid": vu, "label": l,
                    "area_pct": round((area / img_area) * 100.0, 3), "bbox": bbox_coords
                })

            # Giant box (> 85% area)
            if area / img_area > 0.85:
                giant_boxes.append({
                    "frame": fn, "video_uuid": vu, "label": l,
                    "area_pct": round((area / img_area) * 100.0, 2), "bbox": bbox_coords
                })

        # Check duplicate overlapping boxes in same frame (IoU > 0.90)
        if len(rects) > 1:
            for (idx1, (l1, r1)), (idx2, (l2, r2)) in itertools.combinations(enumerate(rects), 2):
                iou = _calculate_iou(r1, r2)
                if iou >= 0.90:
                    duplicate_boxes.append({
                        "frame": fn, "video_uuid": vu, "label1": l1, "label2": l2,
                        "iou": round(float(iou), 3)
                    })

    # 2. Visual Quality Sampling (Sharpness & Exposure)
    blurry_frames = []
    exposure_issues = []
    sharpness_scores = []
    sample_size = min(len(all_frames), 60)
    if all_frames:
        import random
        # deterministic sample with seed
        rng = random.Random(42)
        sample_indices = rng.sample(range(len(all_frames)), sample_size)
        for s_idx in sample_indices:
            sf = all_frames[s_idx]
            frame_path = file_storage.ensure_frame_image(sf['video_uuid'], sf['frame_number'])
            try:
                img = cv2.imread(frame_path)
                if img is not None:
                    diag = calculate_blur_and_exposure(img)
                    sharpness_scores.append(diag["laplacian_var"])
                    if diag["is_blurry"]:
                        blurry_frames.append({
                            "frame": sf['frame_number'], "video_uuid": sf['video_uuid'],
                            "sharpness": diag["laplacian_var"]
                        })
                    if diag["exposure_status"] != "balanced":
                        exposure_issues.append({
                            "frame": sf['frame_number'], "video_uuid": sf['video_uuid'],
                            "exposure": diag["exposure_status"], "mean_intensity": diag["mean_intensity"]
                        })
            except Exception:
                pass

    total_instances = sum(class_counts.values())
    if total_instances == 0:
        return {
            "success": True,
            "dataset_uuid": dataset_uuid,
            "health_score": 10,
            "grade": "D",
            "grade_label": "UNANNOTATED_FRAMES",
            "total_frames": total_frames,
            "total_instances": 0,
            "class_counts": {},
            "entropy": {"entropy": 0.0, "normalized_entropy": 0.0, "k": 0, "total_instances": 0},
            "gini_index": 0.0,
            "imbalance_ratio": 1.0,
            "is_split_leakage_safe": True,
            "split_message": "No annotations to evaluate.",
            "avg_sharpness": 0.0,
            "blurry_frames_count": 0,
            "blurry_frames": [],
            "duplicate_boxes_count": 0,
            "duplicate_boxes": [],
            "micro_boxes_count": 0,
            "micro_boxes": [],
            "giant_boxes_count": 0,
            "extreme_aspect_boxes_count": 0,
            "checklist": [
                {"item": "Dataset Annotations", "status": "FAIL", "severity": "HIGH", "detail": f"All {total_frames} frames are empty / unannotated."}
            ],
            "deductions": ["Zero labeled object instances found across frames (-90 pts)"],
            "recommendations": ["Begin labeling objects or tags on the frames in this dataset."]
        }

    avg_sharpness = round(float(np.mean(sharpness_scores)), 1) if sharpness_scores else 0.0

    # 3. Class Imbalance & Entropy
    entropy_info = calculate_shannon_entropy(class_counts)
    counts_list = list(class_counts.values())
    gini_index = calculate_gini_coefficient(counts_list)
    max_count = max(counts_list) if counts_list else 0
    min_count = min(counts_list) if counts_list else 0
    imbalance_ratio = round(float(max_count) / max(1, min_count), 2) if min_count > 0 else (float(max_count) if max_count > 0 else 1.0)

    # 4. Split Leakage Analysis
    # Checks how videos are distributed
    settings = database.get_settings_cached() if hasattr(database, 'get_settings_cached') else {}
    if not settings:
        import settings_manager
        settings = settings_manager.load_settings()
    split_strategy = settings.get("dataset_split_strategy", "group_by_video")

    is_split_leakage_safe = True
    split_message = "Split isolation: group_by_video active. Clean sequence segregation."
    if len(video_uuids) > 1 and split_strategy == "random":
        is_split_leakage_safe = False
        split_message = "Warning: Split strategy is 'random' across multiple video streams. Frames from identical videos may contaminate both train and test splits."
    elif len(video_uuids) == 1:
        split_message = "Single video dataset. Temporal split strategy recommended."

    # 5. Composite Health Score Calculation (0 - 100)
    score = 100.0
    deductions = []
    checklist = []

    # Check 1: Class balance (up to 20 pts)
    norm_ent = entropy_info["normalized_entropy"]
    k_classes = entropy_info["k"]
    if k_classes <= 1:
        checklist.append({"item": "Class Distribution Balance", "status": "PASS", "severity": "NONE", "detail": f"Single class dataset ({k_classes} class detected)"})
    elif norm_ent < 0.50 or imbalance_ratio > 20:
        penalty = min(20.0, round((1.0 - norm_ent) * 20.0, 1))
        score -= penalty
        deductions.append(f"Severe class imbalance: Entropy={norm_ent:.2f}, Max/Min Ratio={imbalance_ratio}x (-{penalty} pts)")
        checklist.append({"item": "Class Distribution Balance", "status": "FAIL", "severity": "HIGH", "detail": f"Ratio is {imbalance_ratio}x (threshold <= 5x)"})
    elif norm_ent < 0.75 or imbalance_ratio > 5:
        penalty = 8.0
        score -= penalty
        deductions.append(f"Moderate class imbalance: Entropy={norm_ent:.2f}, Max/Min Ratio={imbalance_ratio}x (-{penalty} pts)")
        checklist.append({"item": "Class Distribution Balance", "status": "WARN", "severity": "MEDIUM", "detail": f"Ratio is {imbalance_ratio}x (recommended <= 3x)"})
    else:
        checklist.append({"item": "Class Distribution Balance", "status": "PASS", "severity": "NONE", "detail": f"Balanced distribution (Entropy {norm_ent:.2f})"})

    # Check 2: Low-shot minority classes (up to 15 pts)
    minority_classes = [c for c, count in class_counts.items() if count < 10]
    if minority_classes:
        penalty = min(15.0, len(minority_classes) * 4.0)
        score -= penalty
        deductions.append(f"{len(minority_classes)} class(es) have fewer than 10 instances: {minority_classes[:4]} (-{penalty} pts)")
        checklist.append({"item": "Class Sample Abundance", "status": "WARN", "severity": "MEDIUM", "detail": f"{len(minority_classes)} underrepresented classes (<10 instances)"})
    else:
        checklist.append({"item": "Class Sample Abundance", "status": "PASS", "severity": "NONE", "detail": "All classes meet the 10+ instance minimum"})

    # Check 3: Duplicate / Overlapping boxes (up to 15 pts)
    if duplicate_boxes:
        penalty = min(15.0, len(duplicate_boxes) * 3.0)
        score -= penalty
        deductions.append(f"Found {len(duplicate_boxes)} duplicate bounding boxes with IoU >= 0.90 (-{penalty} pts)")
        checklist.append({"item": "Annotation Redundancy (Duplicate IoU)", "status": "WARN", "severity": "MEDIUM", "detail": f"{len(duplicate_boxes)} overlapping duplicates detected"})
    else:
        checklist.append({"item": "Annotation Redundancy (Duplicate IoU)", "status": "PASS", "severity": "NONE", "detail": "Zero duplicate boxes (IoU >= 0.90)"})

    # Check 4: Scale & Aspect Ratio anomalies (up to 15 pts)
    anomaly_count = len(micro_boxes) + len(extreme_aspect_boxes)
    if anomaly_count > 0:
        penalty = min(15.0, anomaly_count * 2.0)
        score -= penalty
        deductions.append(f"{len(micro_boxes)} micro-box(es) and {len(extreme_aspect_boxes)} extreme aspect ratio box(es) (-{penalty} pts)")
        checklist.append({"item": "Bounding Box Geometry & Scale", "status": "WARN", "severity": "LOW", "detail": f"{len(micro_boxes)} micro-boxes (<0.1% area), {len(extreme_aspect_boxes)} extreme aspect boxes"})
    else:
        checklist.append({"item": "Bounding Box Geometry & Scale", "status": "PASS", "severity": "NONE", "detail": "All bounding boxes conform to standard detector geometry"})

    # Check 5: Blurry & Exposure issues (up to 15 pts)
    if blurry_frames:
        penalty = min(10.0, len(blurry_frames) * 3.0)
        score -= penalty
        deductions.append(f"{len(blurry_frames)} blurry frame(s) detected in sampled subset (-{penalty} pts)")
        checklist.append({"item": "Frame Sharpness & Focus", "status": "WARN", "severity": "MEDIUM", "detail": f"{len(blurry_frames)} low-focus frames (Laplacian Var < 60)"})
    elif sharpness_scores:
        checklist.append({"item": "Frame Sharpness & Focus", "status": "PASS", "severity": "NONE", "detail": f"Sharp focus confirmed (Avg Laplacian Var: {avg_sharpness})"})
    else:
        checklist.append({"item": "Frame Sharpness & Focus", "status": "PASS", "severity": "NONE", "detail": "Image files not on local disk, visual sampling skipped"})

    # Check 6: Split Leakage Risk (up to 10 pts)
    if not is_split_leakage_safe:
        score -= 10.0
        deductions.append("Temporal split contamination risk detected (-10 pts)")
        checklist.append({"item": "Data Split Contamination", "status": "WARN", "severity": "HIGH", "detail": "Switch dataset_split_strategy to 'group_by_video' to prevent leakage"})
    else:
        checklist.append({"item": "Data Split Contamination", "status": "PASS", "severity": "NONE", "detail": "Clean split strategy applied, zero video cross-contamination"})

    final_score = int(max(0.0, min(100.0, score)))
    if final_score >= 90:
        health_grade = "PRODUCTION_READY"
        grade_letter = "A"
    elif final_score >= 75:
        health_grade = "GOOD"
        grade_letter = "B"
    elif final_score >= 60:
        health_grade = "FAIR_NEEDS_WORK"
        grade_letter = "C"
    else:
        health_grade = "CRITICAL_ISSUES"
        grade_letter = "D"

    # Generate Actionable Recommendations
    recommendations = []
    if minority_classes:
        recommendations.append(f"Label at least 15 more instances for underrepresented classes: {', '.join(minority_classes[:3])}.")
    if duplicate_boxes:
        recommendations.append(f"Review and merge {len(duplicate_boxes)} duplicate bounding boxes (IoU >= 0.90).")
    if micro_boxes:
        recommendations.append(f"Inspect {len(micro_boxes)} micro-boxes (< 0.1% frame area) to ensure they are discernible by YOLO anchors.")
    if blurry_frames:
        recommendations.append(f"Verify or exclude {len(blurry_frames)} blurry frames to prevent detector confusion.")
    if not is_split_leakage_safe:
        recommendations.append("Set dataset_split_strategy to 'group_by_video' in System Settings.")
    if not recommendations:
        recommendations.append("Dataset health is optimal! Ready for high-accuracy YOLOv8/v11/COCO model training.")

    result = {
        "success": True,
        "dataset_uuid": dataset_uuid,
        "health_score": final_score,
        "grade": grade_letter,
        "grade_label": health_grade,
        "total_frames": total_frames,
        "total_instances": sum(class_counts.values()),
        "class_counts": dict(class_counts),
        "entropy": entropy_info,
        "gini_index": gini_index,
        "imbalance_ratio": imbalance_ratio,
        "is_split_leakage_safe": is_split_leakage_safe,
        "split_message": split_message,
        "avg_sharpness": avg_sharpness,
        "blurry_frames_count": len(blurry_frames),
        "blurry_frames": blurry_frames[:10],
        "duplicate_boxes_count": len(duplicate_boxes),
        "duplicate_boxes": duplicate_boxes[:10],
        "micro_boxes_count": len(micro_boxes),
        "micro_boxes": micro_boxes[:10],
        "giant_boxes_count": len(giant_boxes),
        "extreme_aspect_boxes_count": len(extreme_aspect_boxes),
        "checklist": checklist,
        "deductions": deductions,
        "recommendations": recommendations
    }
    return _sanitize_for_json(result)


def _sanitize_for_json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(item) for item in obj]
    return obj

