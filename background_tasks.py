import contextlib
import logging
import os
import random
import shutil
import threading
import time
import traceback
import uuid
import zipfile

import cv2
import numpy as np
try:
    from tensorflow.lite.python.interpreter import Interpreter as TFLiteInterpreter
except Exception:
    TFLiteInterpreter = None
import torch
import yaml

import ai_models
import config
import database
import file_storage
import settings_manager
from bbox_writer import extract_labels
from multiprocessing import Pool, cpu_count

try:
    import ultralytics_sam_tasks
except ImportError:
    ultralytics_sam_tasks = None

try:
    import albumentations as A


    class BboxSafeCoarseDropout(A.CoarseDropout):
        def apply_to_bbox(self, bbox, **params):
            return bbox

        def apply_to_keypoint(self, keypoint, **params):
            return keypoint

except ImportError:
    logging.warning(
        "albumentations library not found. Data augmentation will be disabled. Run 'pip install albumentations opencv-python-headless'")
    A = None

active_tasks = {}
active_threads = {}
cancel_requests = set()


def is_video_task_alive(video_uuid):
    """Return True if a live worker thread is currently registered for video_uuid."""
    t = active_threads.get(video_uuid)
    return bool(t is not None and t.is_alive())
tracking_sessions = {}
# 批量应用任务进度表（按 task_uuid 索引）
batch_apply_sessions = {}


def apply_class_to_videos_task(task_uuid, video_uuids, class_name, confidence_threshold, app_context, process_all_frames=True):
    """把某个类别的 SAM3 检索文本应用到一批视频的帧上，生成建议框。"""
    session = {
        'status': 'RUNNING',
        'video_uuids': video_uuids,
        'total_videos': len(video_uuids),
        'videos_done': 0,
        'current_video_uuid': None,
        'class_name': class_name,
        'message': f"Preparing to apply '{class_name}' across {len(video_uuids)} video(s)...",
        'error': None,
    }
    batch_apply_sessions[task_uuid] = session

    busy_videos = [vu for vu in video_uuids if active_tasks.get(vu)]
    if busy_videos:
        session['status'] = 'FAILED'
        session['message'] = f"The following videos currently have other tasks running and cannot be started: {', '.join(v[:8] for v in busy_videos)}"
        return

    for vu in video_uuids:
        active_tasks[vu] = task_uuid
        active_threads[vu] = threading.current_thread()

    logging.info(f"[{task_uuid}] Starting to apply '{class_name}' across {len(video_uuids)} video(s), "
                 f"threshold={confidence_threshold}, process_all_frames={process_all_frames}")

    try:
        with (app_context if app_context is not None else contextlib.nullcontext()):
            for v_idx, video_uuid in enumerate(video_uuids):
                session['current_video_uuid'] = video_uuid
                database.update_video_status(video_uuid, 'APPLYING_CLASS',
                                             f"Applying '{class_name}' ({v_idx + 1}/{len(video_uuids)} videos)...")

                all_frames = database.get_video_frames(video_uuid)
                if process_all_frames:
                    target_frames = all_frames
                else:
                    def _is_unlabeled(f):
                        if (f.get('bboxes_text') or '').strip():
                            return False
                        ann_json_str = (f.get('annotations_json') or '').strip()
                        if not ann_json_str:
                            return True
                        try:
                            from annotation_model import AnnotationData
                            ann_data = AnnotationData.from_json(ann_json_str)
                            if not ann_data.objects and not ann_data.classifications:
                                return True
                        except Exception:
                            pass
                        return False

                    target_frames = [f for f in all_frames if _is_unlabeled(f)]

                total_frames = len(target_frames)
                readable_frames_count = 0
                logging.info(f"[{task_uuid}] Video {video_uuid}: {total_frames} frames to process (all_frames={process_all_frames}).")

                for i, frame_info in enumerate(target_frames):
                    frame_number = frame_info['frame_number']

                    current_video_status = (database.get_video_entity(video_uuid) or {}).get('status')
                    if (
                        current_video_status == 'CANCELLING'
                        or video_uuid in cancel_requests
                        or str(session.get('status') or '').lower() in ('cancelled', 'canceled', 'cancelling')
                    ):
                        logging.info(f"[{task_uuid}] Cancelled by user while processing video {video_uuid}.")
                        database.update_video_status(video_uuid, 'CANCELLED', 'Task was cancelled.')
                        session['status'] = 'CANCELLED'
                        session['message'] = f"Cancelled while processing video {video_uuid[:8]}."
                        return

                    session['message'] = (
                        f"[{v_idx + 1}/{len(video_uuids)}] video {video_uuid[:8]}: frame {i + 1}/{total_frames}")
                    if i % 10 == 0 or i == total_frames - 1:
                        database.update_video_status(video_uuid, 'APPLYING_CLASS', session['message'])

                    try:
                        frame_path = file_storage.ensure_frame_image(video_uuid, frame_number)
                        if not frame_path or not os.path.exists(frame_path):
                            logging.warning(f"[{task_uuid}] Frame image unavailable for {video_uuid}/{frame_number}; skipping.")
                            continue
                        readable_frames_count += 1
                        predictions = ai_models.predict_by_class_text(
                            video_uuid, frame_number, class_name, confidence_threshold=confidence_threshold
                        )
                        if predictions:
                            annotation_type = database.get_video_annotation_type(video_uuid)
                            if annotation_type == 'segmentation':
                                from annotation_model import AnnotationData, AnnotationObject
                                existing_ann_dict = database.get_frame_annotations(video_uuid, frame_number)
                                if existing_ann_dict:
                                    ann_data = AnnotationData.from_dict(existing_ann_dict)
                                else:
                                    ann_data = AnnotationData()

                                for j, p in enumerate(predictions):
                                    poly = p.get('polygon', [])
                                    holes = p.get('holes', [])
                                    if poly and len(poly) >= 3:
                                        pts = [[float(pt[0]), float(pt[1])] for pt in poly]
                                    else:
                                        box = p['box']
                                        x1, y1, x2, y2 = box
                                        pts = [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]

                                    obj_id = f"poly_{int(time.time()*1000)}_{j}"
                                    ann_data.objects.append(AnnotationObject(
                                        id=obj_id,
                                        type='polygon',
                                        label=class_name,
                                        points=pts,
                                        holes=holes
                                    ))

                                database.save_frame_annotations(video_uuid, frame_number, ann_data.to_json())
                            elif annotation_type == 'classification':
                                from annotation_model import AnnotationData
                                existing_ann_dict = database.get_frame_annotations(video_uuid, frame_number)
                                if existing_ann_dict:
                                    ann_data = AnnotationData.from_dict(existing_ann_dict)
                                else:
                                    ann_data = AnnotationData()

                                if class_name not in ann_data.classifications:
                                    ann_data.classifications.append(class_name)

                                database.save_frame_annotations(video_uuid, frame_number, ann_data.to_json())
                            elif annotation_type == 'pose':
                                from annotation_model import AnnotationData, AnnotationObject
                                import gkdt_tasks
                                existing_ann_dict = database.get_frame_annotations(video_uuid, frame_number)
                                if existing_ann_dict:
                                    ann_data = AnnotationData.from_dict(existing_ann_dict)
                                else:
                                    ann_data = AnnotationData()

                                try:
                                    pose_objects = gkdt_tasks.predict_sam3_gkdt_batch_pose(
                                        video_uuid=video_uuid,
                                        frame_number=int(frame_number),
                                        class_label=class_name,
                                        confidence=confidence_threshold
                                    )
                                    if pose_objects:
                                        for p_obj in pose_objects:
                                            if isinstance(p_obj, dict):
                                                ann_data.objects.append(AnnotationObject.from_dict(p_obj))
                                            else:
                                                ann_data.objects.append(p_obj)
                                        database.save_frame_annotations(video_uuid, frame_number, ann_data.to_json())
                                except Exception as pose_e:
                                    logging.warning(f"[{task_uuid}] Failed to generate pose for frame {frame_number} of {video_uuid[:8]}: {pose_e}")
                            elif annotation_type == 'obb':
                                from annotation_model import AnnotationData, AnnotationObject
                                existing_ann_dict = database.get_frame_annotations(video_uuid, frame_number)
                                if existing_ann_dict:
                                    ann_data = AnnotationData.from_dict(existing_ann_dict)
                                else:
                                    ann_data = AnnotationData()

                                for j, p in enumerate(predictions):
                                    obb_info = p.get('obb')
                                    if isinstance(obb_info, dict) and obb_info.get('corners') and len(obb_info['corners']) >= 4:
                                        corners = [[float(pt[0]), float(pt[1])] for pt in obb_info['corners'][:4]]
                                        angle_deg = float(obb_info.get('angle_deg', 0.0))
                                    else:
                                        box = p['box']
                                        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                                        corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                                        angle_deg = 0.0
                                        obb_info = {
                                            'corners': corners,
                                            'cx': round((x1 + x2) / 2.0, 2),
                                            'cy': round((y1 + y2) / 2.0, 2),
                                            'w': round(abs(x2 - x1), 2),
                                            'h': round(abs(y2 - y1), 2),
                                            'angle_deg': 0.0,
                                            'method_used': 'BBOX_FALLBACK'
                                        }

                                    obj_id = f"obb_{int(time.time()*1000)}_{j}"
                                    ann_data.objects.append(AnnotationObject(
                                        id=obj_id,
                                        type='obb',
                                        label=class_name,
                                        points=corners,
                                        angle_deg=angle_deg,
                                        obb=obb_info
                                    ))

                                database.save_frame_annotations(video_uuid, frame_number, ann_data.to_json())
                            else:
                                lines = []
                                for p in predictions:
                                    box_str = f"{int(p['box'][0])},{int(p['box'][1])},{int(p['box'][2])},{int(p['box'][3])}"
                                    lines.append(f"{box_str},{class_name}")

                                existing_frame = database.get_frame_bboxes(video_uuid, frame_number)
                                if existing_frame and existing_frame.get('bboxes_text') and existing_frame['bboxes_text'].strip():
                                    combined = existing_frame['bboxes_text'].strip() + "\n" + "\n".join(lines)
                                else:
                                    combined = "\n".join(lines)

                                database.save_frame_bboxes(video_uuid, frame_number, combined)

                    except Exception as frame_e:
                        logging.error(f"[{task_uuid}] Failed to process frame {frame_number} of {video_uuid}: {frame_e}")

                if total_frames > 0 and readable_frames_count == 0:
                    raise RuntimeError(f"No readable frame images available for video {video_uuid}.")
                database.update_video_status(video_uuid, 'READY',
                                             f"Finished applying '{class_name}'. Formal annotations generated.")
                if active_tasks.get(video_uuid) == task_uuid:
                    del active_tasks[video_uuid]
                if total_frames > 0 and readable_frames_count == 0:
                    raise RuntimeError(f"No readable frame images available for pose auto-labeling of video {video_uuid}.")
                session['videos_done'] += 1

            if str(session.get('status') or '').lower() not in ('cancelled', 'canceled', 'failed'):
                session['status'] = 'COMPLETED'
                session['message'] = f"Finished applying '{class_name}' across {len(video_uuids)} video(s)."
            logging.info(f"[{task_uuid}] Completed successfully.")
    except Exception as e:
        error_message = f"Failed to apply class '{class_name}' to videos"
        logging.error(f"[{task_uuid}] {error_message}: {e}")
        logging.error(traceback.format_exc())
        session['status'] = 'FAILED'
        session['error'] = str(e)
        session['message'] = str(e)
        for vu in video_uuids:
            try:
                database.update_video_status(vu, status="FAILED", message=str(e))
            except Exception:
                pass
    finally:
        for vu in video_uuids:
            if active_tasks.get(vu) == task_uuid:
                del active_tasks[vu]
            if active_threads.get(vu) is threading.current_thread():
                del active_threads[vu]
            cancel_requests.discard(vu)


def start_sam2_tracking_task(video_uuid, tracker_uuid, start_frame, end_frame, init_bboxes_text):
    if active_tasks.get(video_uuid):
        logging.warning(f"A task is already running for video {video_uuid}.")
        tracking_sessions[tracker_uuid] = {'status': 'FAILED', 'message': 'Another task is active.'}
        return

    if ultralytics_sam_tasks is None:
        logging.error("Ultralytics SAM Tasks module not available.")
        tracking_sessions[tracker_uuid] = {'status': 'FAILED',
                                           'message': 'Ultralytics library not installed or configured on server.'}
        return

    active_tasks[video_uuid] = tracker_uuid
    session = {
        'status': 'STARTING',
        'progress': 0,
        'total': (end_frame - start_frame) + 1,
        'results': {},
        'stop_requested': False,
        'message': ''
    }
    tracking_sessions[tracker_uuid] = session

    try:
        logging.info(
            f"Starting INTERACTIVE SAM tracking for video {video_uuid} from frame {start_frame} to {end_frame}")
        session['status'] = 'PROCESSING'

        ultralytics_sam_tasks.track_video_ultralytics(
            video_uuid,
            start_frame,
            end_frame,
            init_bboxes_text,
            session
        )

        final_status = session.get('status', 'COMPLETED')
        logging.info(f"Interactive SAM tracking for {tracker_uuid} finished with status: {final_status}.")

    except Exception as e:
        logging.error(f"Error during Interactive SAM tracking for {video_uuid}: {e}\n{traceback.format_exc()}")
        session['status'] = 'FAILED'
        session['message'] = str(e)
    finally:
        logging.info(f"Cleaning up resources for Interactive SAM tracking task {tracker_uuid}...")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logging.info("Emptied PyTorch CUDA cache.")

        if active_tasks.get(video_uuid) == tracker_uuid:
            del active_tasks[video_uuid]

        logging.info(f"Resource cleanup for task {tracker_uuid} complete.")




def start_sam2_batch_tracking_task(video_uuid, tracker_uuid, start_frame, end_frame, init_bboxes_text):
    if active_tasks.get(video_uuid):
        logging.warning(f"A task is already running for video {video_uuid}.")
        tracking_sessions[tracker_uuid] = {'status': 'FAILED', 'message': 'Another task is active.'}
        return

    if ultralytics_sam_tasks is None:
        logging.error("Ultralytics SAM Tasks module not available for batch tracking.")
        tracking_sessions[tracker_uuid] = {'status': 'FAILED',
                                           'message': 'Ultralytics library not installed or configured on server.'}
        return

    active_tasks[video_uuid] = tracker_uuid
    session = {
        'status': 'BATCH_PROCESSING',
        'progress': 0,
        'total': (end_frame - start_frame) + 1,
        'results': {},
        'stop_requested': False,
        'message': 'Preparing temporary video clip...'
    }
    tracking_sessions[tracker_uuid] = session

    try:
        logging.info(
            f"Starting BATCH SAM tracking for video {video_uuid} from frame {start_frame} to {end_frame}")

        ultralytics_sam_tasks.track_video_ultralytics(
            video_uuid,
            start_frame,
            end_frame,
            init_bboxes_text,
            session
        )

        if session.get('status') not in ['FAILED', 'STOPPED']:
            session['status'] = 'COMPLETED'
            session['message'] = 'Batch processing complete. Ready for review.'
        logging.info(f"Batch SAM tracking for {tracker_uuid} finished successfully.")

    except Exception as e:
        logging.error(f"Error during Batch SAM tracking for {video_uuid}: {e}\n{traceback.format_exc()}")
        session['status'] = 'FAILED'
        session['message'] = str(e)
    finally:
        if active_tasks.get(video_uuid) == tracker_uuid:
            del active_tasks[video_uuid]
        logging.info(f"Batch tracking task for {tracker_uuid} cleaned up.")

def import_indexed_video_task(video_uuid, chunk_size=16):
    """Fast import for large videos: raw video + GOP index, no frame extraction."""
    from video_index import get_video_index_service

    if active_tasks.get(video_uuid):
        logging.warning(f"Import/index for {video_uuid} is already running.")
        return
    active_tasks[video_uuid] = 'INDEXING'
    video_path = file_storage.get_video_path(video_uuid)
    try:
        database.update_video_status(video_uuid, 'INDEXING', 'Building GOP index...')
        database.set_video_index_status(video_uuid, 'BUILDING', chunk_size=int(chunk_size or 16))
        service = get_video_index_service()
        summary = service.finalize_indexed_video(video_uuid, video_path=video_path)
        logging.info(
            f"Indexed video {video_uuid}: {summary['frame_count']} frames, "
            f"{summary.get('keyframe_count')} keyframes in {summary.get('build_seconds')}s"
        )
    except Exception as e:
        logging.error(f"Error building GOP index for {video_uuid}: {e}", exc_info=True)
        database.set_video_index_status(video_uuid, 'FAILED')
        database.update_video_status(video_uuid, 'FAILED', f"Indexing failed: {e}")
    finally:
        if active_tasks.get(video_uuid) == 'INDEXING':
            del active_tasks[video_uuid]


def import_annotations_task(job_uuid, format_key, source_path, options=None):
    """Run an industrial-format import in the background and record its job."""
    options = dict(options or {})
    cleanup_path = options.pop("_cleanup_path", None)
    try:
        database.update_import_job(job_uuid, status="RUNNING", message="Parsing annotations...")
        import formats.service as import_service
        result = import_service.import_from_source(format_key, source_path, options)
        database.update_import_job(
            job_uuid, status="COMPLETED", message="Import completed",
            result=result, warnings=result.get("warnings", []))
        logging.info(
            f"Annotation import {job_uuid} completed: format={result.get('resolved_format')} "
            f"videos={result.get('video_count')} frames={result.get('frames_imported')}"
        )
    except Exception as exc:
        logging.error(f"Annotation import {job_uuid} failed: {exc}", exc_info=True)
        database.update_import_job(job_uuid, status="FAILED", message=str(exc))
    finally:
        if cleanup_path and os.path.exists(cleanup_path):
            try:
                if os.path.isdir(cleanup_path):
                    shutil.rmtree(cleanup_path, ignore_errors=True)
                else:
                    os.remove(cleanup_path)
            except OSError:
                pass
        active_tasks.pop(f"import:{job_uuid}", None)


def extract_frames_task(video_uuid, frame_interval=1):
    if active_tasks.get(video_uuid) == 'EXTRACTING':
        logging.warning(f"Extraction for {video_uuid} is already running.")
        return

    active_tasks[video_uuid] = 'EXTRACTING'
    active_threads[video_uuid] = threading.current_thread()
    cancel_requests.discard(video_uuid)
    logging.info(f"Starting frame extraction for {video_uuid} (Frame Interval: {frame_interval})")
    video_path = file_storage.get_video_path(video_uuid)
    vid = None

    try:
        vid = cv2.VideoCapture(video_path)
        if not vid.isOpened():
            raise IOError("Cannot open video file")

        width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))

        native_fps = vid.get(cv2.CAP_PROP_FPS)
        if native_fps <= 0:
            native_fps = 30.0
        total_native_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_native_frames <= 0:
            vid.set(cv2.CAP_PROP_POS_FRAMES, 0)
            total_native_frames = 0
            while vid.grab():
                total_native_frames += 1
            vid.set(cv2.CAP_PROP_POS_FRAMES, 0)

        interval = float(frame_interval) if frame_interval and float(frame_interval) >= 1.0 else 1.0
        skip_interval = interval
        actual_fps = native_fps / skip_interval

        frames_to_extract_indices = set()
        next_target = 0.0
        for i in range(total_native_frames):
            if i >= next_target:
                frames_to_extract_indices.add(i)
                next_target += skip_interval
        exact_frame_count = len(frames_to_extract_indices)
        if exact_frame_count > config.MAX_FRAMES_PER_VIDEO:
            raise ValueError(
                f"Extracted frames ({exact_frame_count}) exceed limit ({config.MAX_FRAMES_PER_VIDEO}). Please increase extraction interval.")
        database.update_video_after_extraction_start(video_uuid, width, height, actual_fps, exact_frame_count)
        settings = settings_manager.load_settings()
        jpeg_quality = int(settings.get('frame_extraction_jpeg_quality', 75))

        native_count = 0
        extracted_index = 0

        while True:
            if video_uuid in cancel_requests or active_tasks.get(video_uuid) == 'CANCELLING':
                cancel_requests.discard(video_uuid)
                logging.info(f"Frame extraction cancelled for {video_uuid} at frame {extracted_index}.")
                database.update_video_status(video_uuid, 'CANCELLED', 'Frame extraction cancelled by user.')
                return
            success, frame = vid.read()
            if not success:
                break

            if native_count in frames_to_extract_indices:
                success_enc, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                if success_enc:
                    file_storage.save_frame_image(video_uuid, extracted_index, buffer.tobytes())
                    if (extracted_index + 1) % 20 == 0 or (extracted_index + 1) == exact_frame_count:
                        database.update_extracted_frame_count(video_uuid, extracted_index + 1)
                    extracted_index += 1

            native_count += 1
        if extracted_index == 0:
            raise RuntimeError("No frames extracted from video.")
        if extracted_index < exact_frame_count:
            logging.warning(f"Short read during extraction for {video_uuid}: kept {extracted_index}/{exact_frame_count} frames.")
            database.trim_video_frames_after(video_uuid, extracted_index)
        else:
            database.update_extracted_frame_count(video_uuid, extracted_index)
        database.update_video_status(video_uuid, 'READY')
        logging.info(
            f"Frame extraction for {video_uuid} completed. Kept {extracted_index} out of {total_native_frames} frames.")

    except Exception as e:
        logging.error(f"Error extracting frames for {video_uuid}: {e}")
        database.update_video_status(video_uuid, 'FAILED', str(e))
    finally:
        # 无论是否异常都释放视频句柄，防止文件句柄泄漏
        if vid is not None:
            vid.release()
        if active_tasks.get(video_uuid) in ('EXTRACTING', 'CANCELLING'):
            del active_tasks[video_uuid]
        if active_threads.get(video_uuid) is threading.current_thread():
            del active_threads[video_uuid]
        cancel_requests.discard(video_uuid)


def pre_annotate_video_task(video_uuid, model_uuid, options):
    if active_tasks.get(video_uuid):
        logging.warning(f"Cannot start pre-annotation for {video_uuid}, another task is active.")
        return

    active_tasks[video_uuid] = 'PRE_ANNOTATING'
    logging.info(f"Starting pre-annotation for video {video_uuid} with options: {options}")

    try:
        if isinstance(options, (int, float)):
            options = {'confidence': float(options)}
        elif not isinstance(options, dict):
            options = {}

        confidence_threshold = float(options.get('confidence', 0.5))
        video = database.get_video_entity(video_uuid)
        if not video:
            logging.error(f"Pre-annotation failed: Video {video_uuid} not found.")
            return

        start_frame = int(options.get('start_frame', 0))
        end_frame = int(options.get('end_frame', max(0, (video.get('frame_count') or 1) - 1)))
        merge_strategy = options.get('merge_strategy', 'overwrite')

        model_info = database.get_model_entity(model_uuid)
        model_type = model_info['model_type']  # float32, float16, int8, uint8 等

        database.update_video_status(video_uuid, 'PRE_ANNOTATING', f"Using model: {model_info['description']}")
        database.update_pre_annotation_info(video_uuid, model_uuid, model_info['description'])

        model_path = file_storage.get_model_path(model_uuid)
        label_path = file_storage.get_label_file_path(model_uuid)

        is_pt = model_path.endswith('.pt')
        is_tflite = model_path.endswith('.tflite')

        if not is_pt and not is_tflite:
            raise ValueError("Unsupported model file extension. Must be .tflite or .pt")

        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                labels = [line.strip() for line in f.readlines() if line.strip()]

        yolo_model = None
        interpreter = None
        input_details = None
        output_details = None
        height, width = 640, 640

        DEVICE = settings_manager.get_device()

        if is_pt:
            try:
                from ultralytics import YOLO
                yolo_model = YOLO(model_path)

                yolo_model.to(DEVICE)

                if model_type == 'float16':
                    yolo_model.half()
                    logging.info("YOLO .pt model switched to FP16 (Half Precision) mode.")
                elif model_type in ['int8', 'uint8']:
                    logging.info("INT8 precision selected for YOLO .pt model.")

                if not labels and hasattr(yolo_model, 'names'):
                    labels = list(yolo_model.names.values())
                    logging.info(f"Auto-extracted {len(labels)} classes from YOLO .pt model metadata.")

            except Exception as e:
                raise ValueError(
                    f"Failed to load YOLO .pt model. Ensure it is a valid YOLOv8/v11 weights file. Details: {e}")

        else:
            if TFLiteInterpreter is None:
                raise ImportError("TensorFlow Lite Interpreter is not available.")
            interpreter = TFLiteInterpreter(model_path=model_path)
            interpreter.allocate_tensors()

            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            height = input_details[0]['shape'][1]
            width = input_details[0]['shape'][2]
            if len(output_details) < 4:
                raise ValueError(
                    f"Unsupported TFLite format (Found {len(output_details)} outputs). "
                    "Standard TF Object Detection API models (4 outputs) are required for .tflite."
                )

            if model_type == 'float16':
                logging.info("TFLite model configured for FP16 inference.")

        annotation_type = video.get('annotation_type') or 'detection'

        all_frames = database.get_video_frames(video_uuid)
        frames_to_process = []
        for frame_info in all_frames:
            if start_frame <= frame_info['frame_number'] <= end_frame:
                if merge_strategy == 'skip_labeled':
                    if annotation_type == 'segmentation':
                        if frame_info.get('annotations_json') and frame_info['annotations_json'].strip():
                            continue
                    else:
                        if frame_info.get('bboxes_text') and frame_info['bboxes_text'].strip():
                            continue
                frames_to_process.append(frame_info)

        total_frames_to_process = len(frames_to_process)
        readable_frames_count = 0
        logging.info(f"Total frames to process after filtering: {total_frames_to_process}")

        from annotation_model import AnnotationData, AnnotationObject
        import time

        for i, frame_info in enumerate(frames_to_process):
            if i % 10 == 0:
                current_status = database.get_video_entity(video_uuid)['status']
                if current_status == 'CANCELLING':
                    logging.info(f"Pre-annotation for {video_uuid} cancelled by user.")
                    database.update_video_status(video_uuid, 'READY', 'Task was cancelled.')
                    return

            if (i + 1) % 20 == 0:
                progress_msg = f"Processed {i + 1}/{total_frames_to_process} frames"
                database.update_video_status(video_uuid, 'PRE_ANNOTATING', progress_msg)

            frame_path = file_storage.ensure_frame_image(video_uuid, frame_info['frame_number'])
            if not frame_path or not os.path.exists(frame_path):
                continue

            frame_img = cv2.imread(frame_path)
            if frame_img is None:
                continue
            readable_frames_count += 1
            imH, imW, _ = frame_img.shape
            frame_rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)

            bboxes_text_lines = []
            ann_data = AnnotationData()
            has_masks = False
            has_obb = False
            has_probs = False
            if is_pt:
                results = yolo_model(frame_rgb, conf=confidence_threshold, verbose=False)
                if results and len(results) > 0:
                    res0 = results[0]
                    boxes_data = getattr(res0, 'boxes', None)
                    masks_data = getattr(res0, 'masks', None)
                    kpts_data = getattr(res0, 'keypoints', None)
                    probs_data = getattr(res0, 'probs', None)
                    obb_data = getattr(res0, 'obb', None)

                    has_masks = masks_data is not None and getattr(masks_data, 'xy', None) is not None and len(masks_data.xy) > 0
                    has_kpts = kpts_data is not None and getattr(kpts_data, 'xy', None) is not None and len(kpts_data.xy) > 0
                    has_probs = probs_data is not None and getattr(probs_data, 'top1', None) is not None
                    has_obb = obb_data is not None and getattr(obb_data, 'xyxyxyxy', None) is not None and len(obb_data.xyxyxyxy) > 0

                    if has_probs and (boxes_data is None or len(boxes_data) == 0):
                        # YOLO Classification (.pt) Model
                        top1_idx = int(probs_data.top1)
                        top1_conf = float(probs_data.top1conf)
                        if top1_conf >= confidence_threshold:
                            c_name = labels[top1_idx] if top1_idx < len(labels) else f"class_{top1_idx}"
                            if c_name not in ann_data.classifications:
                                ann_data.classifications.append(c_name)
                    elif has_obb:
                        # Ultralytics YOLO-OBB (.pt) Model
                        xyxyxyxy = obb_data.xyxyxyxy.cpu().numpy()
                        xywhr = getattr(obb_data, 'xywhr', None)
                        xywhr_np = xywhr.cpu().numpy() if xywhr is not None and hasattr(xywhr, 'cpu') else None
                        conf = obb_data.conf.cpu().numpy()
                        cls = obb_data.cls.cpu().numpy()

                        for j in range(len(xyxyxyxy)):
                            corners = xyxyxyxy[j].tolist()
                            score = float(conf[j])
                            class_id = int(cls[j])
                            object_name = labels[class_id] if class_id < len(labels) else f"class_{class_id}"

                            xs = [pt[0] for pt in corners]
                            ys = [pt[1] for pt in corners]
                            xmin = int(max(0, min(xs)))
                            ymin = int(max(0, min(ys)))
                            xmax = int(min(imW, max(xs)))
                            ymax = int(min(imH, max(ys)))

                            if xywhr_np is not None and j < len(xywhr_np):
                                cx, cy, w, h, r = xywhr_np[j].tolist()
                                angle_deg = float(np.degrees(r)) % 180.0
                            else:
                                cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
                                w, h = float(xmax - xmin), float(ymax - ymin)
                                angle_deg = 0.0

                            obb_info_dict = {
                                'corners': corners,
                                'cx': round(cx, 2),
                                'cy': round(cy, 2),
                                'w': round(w, 2),
                                'h': round(h, 2),
                                'angle_deg': round(angle_deg, 2)
                            }

                            c_str = "|".join(f"{pt[0]:.1f};{pt[1]:.1f}" for pt in corners) + f"|{angle_deg:.1f}"
                            bboxes_text_lines.append(f"{xmin},{ymin},{xmax},{ymax},{object_name},obb_{j},{c_str}")

                            ann_data.objects.append(AnnotationObject(
                                id=f"obb_{int(time.time()*1000)}_{j}",
                                type='obb',
                                label=object_name,
                                points=corners,
                                angle_deg=angle_deg,
                                obb=obb_info_dict
                            ))
                    elif boxes_data is not None and len(boxes_data) > 0:
                        xyxy = boxes_data.xyxy.cpu().numpy()
                        conf = boxes_data.conf.cpu().numpy()
                        cls = boxes_data.cls.cpu().numpy()

                        kpts_xy = kpts_data.xy.cpu().numpy() if has_kpts else None
                        kpts_conf = getattr(kpts_data, 'conf', None) if has_kpts else None
                        kpts_conf_np = kpts_conf.cpu().numpy() if kpts_conf is not None and hasattr(kpts_conf, 'cpu') else None

                        coco_names = [
                            "nose", "left_eye", "right_eye", "left_ear", "right_ear",
                            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                            "left_wrist", "right_wrist", "left_hip", "right_hip",
                            "left_knee", "right_knee", "left_ankle", "right_ankle"
                        ]

                        for j in range(len(xyxy)):
                            xmin = int(max(0, xyxy[j][0]))
                            ymin = int(max(0, xyxy[j][1]))
                            xmax = int(min(imW, xyxy[j][2]))
                            ymax = int(min(imH, xyxy[j][3]))
                            score = float(conf[j])
                            class_id = int(cls[j])
                            object_name = labels[class_id] if class_id < len(labels) else f"class_{class_id}"

                            bboxes_text_lines.append(f"{xmin},{ymin},{xmax},{ymax},{object_name}")

                            if has_kpts and j < len(kpts_xy):
                                instance_kpts = kpts_xy[j]
                                kpt_objects = []
                                for k_idx, pt in enumerate(instance_kpts):
                                    kx, ky = float(pt[0]), float(pt[1])
                                    kp_name = coco_names[k_idx] if k_idx < len(coco_names) else f"point_{k_idx+1}"
                                    kp_v = 2
                                    if kx == 0 and ky == 0:
                                        kp_v = 0
                                    elif kpts_conf_np is not None and k_idx < len(kpts_conf_np[j]):
                                        if float(kpts_conf_np[j][k_idx]) < 0.3:
                                            kp_v = 1
                                    kpt_objects.append({'name': kp_name, 'x': round(kx, 2), 'y': round(ky, 2), 'v': kp_v})

                                ann_data.objects.append(AnnotationObject(
                                    id=f"pose_{int(time.time()*1000)}_{j}",
                                    type='keypoint',
                                    label=object_name,
                                    bbox=[xmin, ymin, xmax, ymax],
                                    keypoints=kpt_objects
                                ))
                            elif has_masks:
                                poly_pts, holes_pts = [], []
                                if hasattr(masks_data, 'data') and masks_data.data is not None and j < len(masks_data.data):
                                    try:
                                        from annotation_model import mask_to_polygon_and_holes
                                        mask_u8 = (masks_data.data[j].cpu().numpy() > 0.5).astype(np.uint8)
                                        if mask_u8.shape[0] != imH or mask_u8.shape[1] != imW:
                                            mask_u8 = cv2.resize(mask_u8, (imW, imH), interpolation=cv2.INTER_NEAREST)
                                        poly_pts, holes_pts = mask_to_polygon_and_holes(mask_u8)
                                    except Exception:
                                        poly_pts, holes_pts = [], []

                                if not poly_pts and j < len(masks_data.xy):
                                    pts = masks_data.xy[j]
                                    if len(pts) >= 3:
                                        poly_pts = [[float(max(0, min(imW, pt[0]))), float(max(0, min(imH, pt[1])))] for pt in pts]

                                if not poly_pts or len(poly_pts) < 3:
                                    poly_pts = [[float(xmin), float(ymin)], [float(xmax), float(ymin)], [float(xmax), float(ymax)], [float(xmin), float(ymax)]]

                                ann_data.objects.append(AnnotationObject(
                                    id=f"poly_{int(time.time()*1000)}_{j}",
                                    type='polygon',
                                    label=object_name,
                                    points=poly_pts,
                                    holes=holes_pts
                                ))
                            elif annotation_type == 'obb':
                                corners = [[float(xmin), float(ymin)], [float(xmax), float(ymin)], [float(xmax), float(ymax)], [float(xmin), float(ymax)]]
                                ann_data.objects.append(AnnotationObject(
                                    id=f"obb_{int(time.time()*1000)}_{j}",
                                    type='obb',
                                    label=object_name,
                                    points=corners,
                                    angle_deg=0.0,
                                    obb={'corners': corners, 'cx': round((xmin+xmax)/2.0, 2), 'cy': round((ymin+ymax)/2.0, 2), 'w': round(float(xmax-xmin), 2), 'h': round(float(ymax-ymin), 2), 'angle_deg': 0.0}
                                ))
                            else:
                                ann_data.objects.append(AnnotationObject(
                                    id=f"bbox_{int(time.time()*1000)}_{j}",
                                    type='bbox',
                                    label=object_name,
                                    bbox=[xmin, ymin, xmax, ymax]
                                ))

            else:
                image_resized = cv2.resize(frame_rgb, (width, height))
                input_data = np.expand_dims(image_resized, axis=0)

                if model_type in ['float32', 'float16']:
                    input_data = np.float32(input_data) / 255.0

                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()

                idx_scores, idx_boxes, idx_classes = 0, 1, 3
                for idx, detail in enumerate(output_details):
                    if len(detail['shape']) == 3 and detail['shape'][2] == 4:
                        idx_boxes = idx

                scores_raw = interpreter.get_tensor(output_details[idx_scores]['index'])[0]
                boxes_raw = interpreter.get_tensor(output_details[idx_boxes]['index'])[0]
                classes_raw = interpreter.get_tensor(output_details[idx_classes]['index'])[0]

                scores = (np.float32(scores_raw) - output_details[idx_scores]['quantization'][1]) * \
                         output_details[idx_scores]['quantization'][0] if output_details[idx_scores][
                                                                              'dtype'] == np.uint8 and output_details[
                                                                              idx_scores].get(
                    'quantization') else scores_raw
                boxes = (np.float32(boxes_raw) - output_details[idx_boxes]['quantization'][1]) * \
                        output_details[idx_boxes]['quantization'][0] if output_details[idx_boxes][
                                                                            'dtype'] == np.uint8 and output_details[
                                                                            idx_boxes].get(
                    'quantization') else boxes_raw
                classes = classes_raw

                for j in range(len(scores)):
                    if scores[j] > confidence_threshold:
                        ymin = int(max(0, boxes[j][0] * imH))
                        xmin = int(max(0, boxes[j][1] * imW))
                        ymax = int(min(imH, boxes[j][2] * imH))
                        xmax = int(min(imW, boxes[j][3] * imW))

                        object_id = int(classes[j])
                        if object_id < len(labels):
                            object_name = labels[object_id]
                            bboxes_text_lines.append(f"{xmin},{ymin},{xmax},{ymax},{object_name}")

                            poly_pts = [[float(xmin), float(ymin)], [float(xmax), float(ymin)], [float(xmax), float(ymax)], [float(xmin), float(ymax)]]
                            if annotation_type == 'obb':
                                ann_data.objects.append(AnnotationObject(
                                    id=f"obb_{int(time.time()*1000)}_{j}",
                                    type='obb',
                                    label=object_name,
                                    points=poly_pts,
                                    angle_deg=0.0,
                                    obb={'corners': poly_pts, 'cx': round((xmin+xmax)/2.0, 2), 'cy': round((ymin+ymax)/2.0, 2), 'w': round(float(xmax-xmin), 2), 'h': round(float(ymax-ymin), 2), 'angle_deg': 0.0}
                                ))
                            else:
                                obj_id = f"poly_{int(time.time()*1000)}_{j}"
                                ann_data.objects.append(AnnotationObject(
                                    id=obj_id,
                                    type='polygon',
                                    label=object_name,
                                    points=poly_pts
                                ))

            if annotation_type in ['classification', 'segmentation', 'pose', 'obb'] or has_masks or has_kpts or has_probs or has_obb or bool(ann_data.classifications):
                json_str = ann_data.to_json()
                database.save_frame_annotations(video_uuid, frame_info['frame_number'], json_str)
            else:
                final_bboxes_text = "\n".join(bboxes_text_lines)
                database.save_frame_bboxes(video_uuid, frame_info['frame_number'], final_bboxes_text)

        if total_frames_to_process > 0 and readable_frames_count == 0:
            raise RuntimeError(f"No readable frame images available for pre-annotation of video {video_uuid}.")
        database.update_video_status(video_uuid, 'READY', "Pre-annotation complete")
        logging.info(f"Pre-annotation for {video_uuid} completed successfully.")

    except ValueError as ve:
        logging.warning(f"Pre-annotation validation failed: {ve}")
        database.update_video_status(video_uuid, 'READY', f"FAILED: {str(ve)}")
    except Exception as e:
        logging.error(f"Error during pre-annotation for {video_uuid}: {e}", exc_info=True)
        database.update_video_status(video_uuid, 'READY', f"Pre-annotation failed: {e}")
    finally:
        if active_tasks.get(video_uuid) == 'PRE_ANNOTATING':
            del active_tasks[video_uuid]


def start_tracking_task(video_uuid, tracker_uuid, tracker_name, scale, init_frame_number, init_bboxes_text):
    if active_tasks.get(video_uuid):
        logging.warning(f"A task (tracking/extraction) is already running for video {video_uuid}.")
        tracking_sessions[tracker_uuid] = {'status': 'FAILED', 'message': 'Another task is active.'}
        return

    active_tasks[video_uuid] = tracker_uuid
    video_path = file_storage.get_video_path(video_uuid)
    video_info = database.get_video_entity(video_uuid)

    legacy = getattr(cv2, 'legacy', None)
    tracker_fns = {}
    for name in ['CSRT', 'MedianFlow', 'MIL', 'MOSSE', 'TLD', 'KCF', 'Boosting']:
        fn = None
        if legacy and hasattr(legacy, f'Tracker{name}_create'):
            fn = getattr(legacy, f'Tracker{name}_create')
        elif hasattr(cv2, f'Tracker{name}_create'):
            fn = getattr(cv2, f'Tracker{name}_create')
        elif hasattr(cv2, 'TrackerMIL_create'):
            fn = cv2.TrackerMIL_create
        if fn:
            tracker_fns[name] = fn

    try:
        logging.info(f"Starting tracking for video {video_uuid} with tracker {tracker_name}")
        vid = cv2.VideoCapture(video_path)
        if not vid.isOpened(): raise IOError("Cannot open video file")
        vid.set(cv2.CAP_PROP_POS_FRAMES, init_frame_number)
        session = {'status': 'RUNNING', 'video_uuid': video_uuid, 'current_frame': init_frame_number,
                   'bboxes_text': init_bboxes_text, 'last_client_update': time.time(), 'stop_requested': False}
        tracking_sessions[tracker_uuid] = session
        frame_number = init_frame_number
        trackers = None
        while not session['stop_requested']:
            success, frame = vid.read()
            if not success:
                session['status'] = 'COMPLETED'
                break
            if trackers is None or session['current_frame'] == frame_number:
                from bbox_writer import parse_bboxes_text
                bboxes, classes = parse_bboxes_text(session['bboxes_text'], scale)
                tkey = str(tracker_name or 'KCF').upper()
                if tkey not in tracker_fns:
                    tkey = next(iter(tracker_fns), 'MIL')
                tracker_fn = tracker_fns[tkey]
                trackers = []
                for bbox in bboxes:
                    tracker = tracker_fn()
                    bx, by, bw, bh = [int(round(float(v))) for v in bbox[:4]]
                    tracker.init(frame, (bx, by, max(1, bw), max(1, bh)))
                    trackers.append(tracker)
            new_bboxes = []
            for tracker in trackers:
                ok, bbox = tracker.update(frame)
                new_bboxes.append(np.array(bbox) if ok else None)
            from bbox_writer import format_bboxes_text
            session['bboxes_text'] = format_bboxes_text(new_bboxes, classes, scale, video_info['width'],
                                                        video_info['height'])
            session['current_frame'] = frame_number
            while session['current_frame'] == frame_number and not session['stop_requested']:
                time.sleep(0.1)
                if time.time() - session['last_client_update'] > 60:
                    logging.warning(f"Tracking session {tracker_uuid} timed out.")
                    session['status'] = 'TIMED OUT'
                    session['stop_requested'] = True
            frame_number += 1
        vid.release()
    except Exception as e:
        logging.error(f"Error during tracking for {video_uuid}: {e}\n{traceback.format_exc()}")
        if tracker_uuid in tracking_sessions:
            tracking_sessions[tracker_uuid]['status'] = 'FAILED'
            tracking_sessions[tracker_uuid]['message'] = str(e)
    finally:
        if active_tasks.get(video_uuid) == tracker_uuid: del active_tasks[video_uuid]
        if tracker_uuid in tracking_sessions and tracking_sessions[tracker_uuid]['status'] == 'RUNNING':
            tracking_sessions[tracker_uuid]['status'] = 'STOPPED'
        logging.info(
            f"Tracking task for {video_uuid} finished with status: {tracking_sessions.get(tracker_uuid, {}).get('status')}")


# Note: Augmentation and process_frame_worker logic has been moved to exporters/detection/yolo_detect.py
from exporters.detection.yolo_detect import build_augmentation_pipeline, build_augmentation_pipeline_for_keypoints


def create_dataset_task(dataset_uuid, video_uuids, eval_percent, test_percent, export_format="yolo_v8_detect", augmentation_options=None, export_options=None):
    from exporters import ExporterRegistry
    import json
    from annotation_model import AnnotationData

    if augmentation_options is None:
        augmentation_options = {}
    if export_options is None:
        export_options = {}
    duplicate_video_count = 0
    if isinstance(video_uuids, (list, tuple)):
        # De-duplicate (preserve order) so regenerating an old dataset row
        # with repeated videos does not export every frame twice.
        deduped = list(dict.fromkeys(video_uuids))
        duplicate_video_count = len(video_uuids) - len(deduped)
        video_uuids = deduped

    logging.info(f"Starting dataset creation task for UUID: {dataset_uuid} with format: {export_format}, augmentations: {augmentation_options}, export_options: {export_options}")
    try:
        if eval_percent is None: eval_percent = 20.0
        if test_percent is None: test_percent = 10.0
        if eval_percent + test_percent >= 100.0:
            raise ValueError(
                f"The sum of validation ({eval_percent}%) and test ({test_percent}%) percentages must be less than 100.")

        database.update_dataset_status(dataset_uuid, status="PROCESSING", message="Gathering labeled frames...")

        frames_to_include = []
        all_labels = set()
        export_warnings = []
        if duplicate_video_count:
            export_warnings.append(
                f"Removed {duplicate_video_count} duplicate video_uuid(s) from the dataset selection."
            )

        # Resolve exporter BEFORE gathering frames so classification formats from both
        # ExporterRegistry and formats registry are detected accurately.
        try:
            exporter = ExporterRegistry.get(export_format)
        except ValueError:
            exporter = None
        fmt_exporter = None
        if exporter is None:
            try:
                import formats
                fmt_exporter = formats.get_exporter(export_format)
            except Exception:
                fmt_exporter = None

        fmt_lower = str(export_format or '').lower()
        is_cls_export = (
            fmt_lower in (
                'yolo_cls', 'yolo_v8_cls', 'yolo_v11_cls',
                'folder_classification', 'folder_class',
                'imagenet', 'imagenet_txt',
                'cifar', 'mnist', 'mnist_csv', 'lfw', 'vgg_face2',
                'voc_classification', 'coco_labels', 'market1501',
            )
            or getattr(exporter, 'annotation_types', None) == ['classification']
            or bool(getattr(fmt_exporter, 'classification_mode', False))
        )
        is_pose_export = 'pose' in fmt_lower
        is_obb_export = 'obb' in fmt_lower
        is_detect_export = fmt_lower in ('yolo_v8_detect', 'yolo_v11_detect', 'yolo_detect', 'coco_detection', 'pascal_voc_detection')
        is_general_export = not (is_cls_export or is_pose_export or is_obb_export or is_detect_export)
        include_background = (
            bool(export_options['include_background'])
            if 'include_background' in export_options
            else bool((is_detect_export or is_obb_export) and settings_manager.load_settings().get('export_include_background', True))
        )
        # Annotated frames with no classification label at all are
        # unusable for a classification export; count them for one
        # summary warning instead of dropping them silently (frames
        # whose labels are merely unregistered already warn per frame).
        cls_skipped_no_classification = 0
        logging.info(f"Gathering frames from {len(video_uuids)} selected video(s)...")
        for video_uuid in video_uuids:
            video = database.get_video_entity(video_uuid)
            all_video_frames = (
                database.get_video_frames(video_uuid)
                if (include_background and not is_cls_export)
                else database.get_annotated_video_frames(video_uuid)
            )
            for frame in all_video_frames:
                if frame.get('include_frame_in_dataset') == 0:
                    continue
                ann_data = None
                if frame.get('annotations_json') and frame['annotations_json'].strip():
                    try:
                        raw_aj = json.loads(frame['annotations_json'])
                        if not isinstance(raw_aj, dict):
                            raise ValueError("annotations_json must be a JSON object")
                        if 'objects' in raw_aj:
                            if not isinstance(raw_aj['objects'], list) or any(not isinstance(o, dict) for o in raw_aj['objects']):
                                raise ValueError("annotations_json.objects must be a list of objects")
                        if 'classifications' in raw_aj:
                            if not isinstance(raw_aj['classifications'], list) or any(not isinstance(c, str) or not c.strip() for c in raw_aj['classifications']):
                                raise ValueError("annotations_json.classifications must be a list of strings")
                        parsed = AnnotationData.from_dict(raw_aj)
                        dropped_nf = parsed.sanitize_non_finite()
                        if dropped_nf:
                            export_warnings.append(
                                f"Dropped {dropped_nf} non-finite object(s) in {video_uuid[:8]} frame {frame.get('frame_number')}."
                            )
                        if parsed.objects or parsed.classifications:
                            ann_data = parsed
                    except Exception as e:
                        logging.warning(f"Failed to parse annotations_json for frame {frame.get('frame_number')}: {e}")
                        export_warnings.append(
                            f"Skipped malformed annotations_json in {video_uuid[:8]} frame {frame.get('frame_number')}."
                        )

                if ann_data is None and frame.get('bboxes_text') and frame['bboxes_text'].strip():
                    from annotation_model import AnnotationObject
                    from bbox_writer import convert_text_to_rects_and_labels
                    rects, labels, _ = convert_text_to_rects_and_labels(frame['bboxes_text'])
                    if rects:
                        ann_data = AnnotationData()
                        for rect, cls in zip(rects, labels):
                            ann_data.objects.append(AnnotationObject(
                                id=str(uuid.uuid4()),
                                type="bbox",
                                label=cls,
                                bbox=[float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])]
                            ))

                if ann_data is None and frame.get('tags') and frame['tags'].strip() and frame['tags'] != '[]':
                    try:
                        tags_list = json.loads(frame['tags'])
                        if tags_list:
                            ann_data = AnnotationData(classifications=tags_list)
                    except Exception as e:
                        logging.warning(f"Failed to parse tags for frame {frame.get('frame_number')}: {e}")

                if ann_data and (ann_data.objects or ann_data.classifications):
                    with database.engine.connect() as _reg_conn:
                        _reg_labels = {
                            str(r[0]).strip() for r in _reg_conn.execute(
                                database.text(
                                    "SELECT label_name FROM class_labels WHERE video_uuid = :vu OR video_uuid IS NULL OR video_uuid = ''"
                                ),
                                {"vu": video_uuid}
                            )
                        }
                    if is_cls_export:
                        kept_cls = [c for c in (ann_data.classifications or []) if c and c in _reg_labels]
                        dropped_cls = len([c for c in (ann_data.classifications or []) if c]) - len(kept_cls)
                        if dropped_cls > 0:
                            export_warnings.append(
                                f"Dropped {dropped_cls} unregistered classification label(s) in {video_uuid[:8]} frame {frame.get('frame_number')}."
                            )
                        if not kept_cls:
                            if not any(c for c in (ann_data.classifications or [])):
                                cls_skipped_no_classification += 1
                            continue
                        ann_data = AnnotationData(
                            version=ann_data.version,
                            objects=ann_data.objects,
                            classifications=kept_cls,
                            is_ambiguous=ann_data.is_ambiguous,
                            frame_attributes=ann_data.frame_attributes,
                        )
                        for cls_lbl in kept_cls:
                            all_labels.add(cls_lbl)
                    else:
                        compat_objs = []
                        for obj in ann_data.objects:
                            if is_detect_export and obj.type == 'keypoint':
                                continue
                            if is_pose_export and obj.type != 'keypoint':
                                continue
                            if is_obb_export and obj.type not in ('obb', 'bbox', 'polygon'):
                                continue
                            lbl = str(getattr(obj, 'label', '') or '').strip()
                            if not lbl or lbl not in _reg_labels:
                                continue
                            compat_objs.append(obj)
                            all_labels.add(lbl)
                        dropped_compat = len(ann_data.objects) - len(compat_objs)
                        if dropped_compat > 0:
                            export_warnings.append(
                                f"Dropped {dropped_compat} incompatible/unlabeled/unregistered object(s) in {video_uuid[:8]} frame {frame.get('frame_number')} for format {export_format}."
                            )
                        if not compat_objs and not include_background:
                            continue
                        kept_cls = [c for c in (ann_data.classifications or []) if c and c in _reg_labels]
                        ann_data = AnnotationData(
                            version=ann_data.version,
                            objects=compat_objs,
                            classifications=(kept_cls if is_general_export else []),
                            is_ambiguous=ann_data.is_ambiguous,
                            frame_attributes=ann_data.frame_attributes,
                        )
                    frames_to_include.append({
                        "video_uuid": video_uuid, "frame_number": frame['frame_number'],
                        "annotations": ann_data, "width": video['width'], "height": video['height']
                    })
                elif include_background and not is_cls_export:
                    frames_to_include.append({
                        "video_uuid": video_uuid, "frame_number": frame['frame_number'],
                        "annotations": AnnotationData.empty(), "width": video['width'], "height": video['height']
                    })

        if cls_skipped_no_classification > 0:
            export_warnings.append(
                f"Skipped {cls_skipped_no_classification} annotated frame(s) with no classification label "
                f"during {export_format} export."
            )

        if not frames_to_include:
            raise ValueError("No labeled frames were found in the selected videos.")

        # Indexed videos store only the raw video + GOP index.  Materialize the
        # requested annotated frames before any exporter reads frame_path.
        from video_index import get_video_index_service
        indexed_frames = {}
        for frame_info in frames_to_include:
            vu = frame_info["video_uuid"]
            indexed_frames.setdefault(vu, []).append(int(frame_info["frame_number"]))
        for vu, frame_numbers in indexed_frames.items():
            video_meta = database.get_video_entity(vu) or {}
            if video_meta.get("storage_mode") == 'video':
                database.update_dataset_status(
                    dataset_uuid, status="PROCESSING",
                    message=f"Decoding {len(frame_numbers)} indexed frames...")
                get_video_index_service().materialize_frames(vu, frame_numbers)

        sorted_labels = sorted(list(all_labels))
        logging.info(f"Dataset classes (sorted): {sorted_labels}")

        dataset_dir = file_storage.get_dataset_dir(dataset_uuid)

        # Per-class custom attribute schemas are exported with CVAT/KITTI/etc.
        attribute_schemas = {}
        for vu in video_uuids:
            attribute_schemas.update(database.get_all_class_attribute_schemas(video_uuid=vu))

        # Pass only an explicitly requested image format (None = not
        # explicit).  Exporters resolve the saved setting themselves;
        # pre-resolving it here made every export look explicit, so
        # locked/Datumaro formats warned about a "setting" the user
        # never chose for this export.
        _explicit_image_format = export_options.get('export_image_format')
        if isinstance(_explicit_image_format, str):
            _normalized = _explicit_image_format.strip().lower().lstrip('.')
            if _normalized == 'jpeg':
                _normalized = 'jpg'
            # Canonicalize valid values; keep unsupported ones raw so
            # formats can warn about exactly what was requested.
            _explicit_image_format = (_normalized
                                      if _normalized in ('jpg', 'png', 'webp')
                                      else _explicit_image_format or None)
        try:
            exporter = ExporterRegistry.get(export_format)
        except ValueError:
            exporter = None

        if exporter is not None:
            # Native exporters resolve None -> saved setting; an
            # unsupported explicit value must fall back the same way
            # instead of being read from the nested export_options.
            _native_options = dict(export_options)
            if _explicit_image_format not in ('jpg', 'png', 'webp'):
                _native_options.pop('export_image_format', None)
            try:
                exporter.export(
                    export_dir=dataset_dir,
                    frames_data=frames_to_include,
                    class_list=sorted_labels,
                    dataset_uuid=dataset_uuid,
                    eval_percent=eval_percent,
                    test_percent=test_percent,
                    augmentation_options=augmentation_options,
                    export_options=_native_options,
                    multilabel_strategy=export_options.get('multilabel_strategy', 'first'),
                    export_image_format=(_explicit_image_format
                                         if _explicit_image_format in ('jpg', 'png', 'webp')
                                         else None)
                )
            finally:
                export_warnings.extend(getattr(exporter, 'last_warnings', []) or [])
        else:
            # Format is provided by the industrial importer/exporter registry.
            import formats
            fmt_exp = formats.get_exporter(export_format)
            try:
                formats.export_dataset(
                    export_format,
                    dataset_dir,
                    frames_to_include,
                    sorted_labels,
                    dataset_uuid=dataset_uuid,
                    eval_percent=eval_percent,
                    test_percent=test_percent,
                    augmentation_options=augmentation_options,
                    export_options=export_options,
                    # Raw explicit value (may be unsupported): formats
                    # resolve the setting fallback and warn accurately.
                    export_image_format=_explicit_image_format,
                    attribute_schemas=attribute_schemas,
                    annotation_type=(database.get_video_entity(video_uuids[0]) or {}).get('annotation_type', 'detection') if video_uuids else 'detection',
                )
            finally:
                export_warnings.extend(getattr(fmt_exp, 'last_warnings', []) or [])

        database.update_dataset_status(dataset_uuid, status="PROCESSING", message="Creating ZIP archive...")
        zip_path_base = os.path.join(config.STORAGE_DIR, 'datasets', dataset_uuid)
        zip_path = f"{zip_path_base}.zip"
        
        settings = settings_manager.load_settings()
        zip_setting = settings.get('zip_compression', 'standard')
        compress_type = zipfile.ZIP_STORED if zip_setting == 'fast' else zipfile.ZIP_DEFLATED
        compress_level = 1 if zip_setting == 'fast' else (9 if zip_setting == 'max' else 6)

        files_written = 0
        with zipfile.ZipFile(zip_path, 'w', compression=compress_type, compresslevel=compress_level) as zipf:
            for root, dirs, files in os.walk(dataset_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, dataset_dir)
                    zipf.write(file_path, arcname)
                    files_written += 1
                if not dirs and not files and os.path.abspath(root) != os.path.abspath(dataset_dir):
                    rel_dir = os.path.relpath(root, dataset_dir).replace('\\', '/').rstrip('/') + '/'
                    zipf.writestr(rel_dir, '')

        if os.path.exists(dataset_dir):
            shutil.rmtree(dataset_dir)

        if files_written == 0:
            if os.path.exists(zip_path):
                try:
                    os.remove(zip_path)
                except OSError:
                    pass
            raise ValueError("Export produced an empty archive (0 files).")

        # Execute auto-cleanup of orphan frames
        if settings.get('auto_cleanup_frames', False):
            database.update_dataset_status(dataset_uuid, status="PROCESSING", message="Cleaning up orphan frames...")
            cleaned_count = 0
            for v_uuid in video_uuids:
                all_v_frames = database.get_video_frames(v_uuid)
                for f_info in all_v_frames:
                    if not f_info.get('annotations_json') and not f_info.get('bboxes_text'):
                        f_path = file_storage.get_frame_path(v_uuid, f_info['frame_number'])
                        if os.path.exists(f_path):
                            try:
                                os.remove(f_path)
                                cleaned_count += 1
                            except OSError:
                                pass
                database.delete_unlabeled_video_frames(v_uuid)
            logging.info(f"Auto-cleanup finished. Deleted {cleaned_count} unlabeled frame files to free up space.")

        logging.info(f"ZIP archive created at: {zip_path}")
        ready_msg = (
            f"Completed with {len(export_warnings)} warning(s): {'; '.join(str(w) for w in export_warnings[:3])}"
            if export_warnings else "Export completed."
        )
        database.update_dataset_status(dataset_uuid, status="READY", message=ready_msg, zip_path=zip_path, sorted_label_list=sorted_labels)
        logging.info(f"Dataset {dataset_uuid} task completed successfully.")

    except Exception as e:
        error_message = f"Failed to create dataset {dataset_uuid}"
        logging.error(f"{error_message}: {e}")
        logging.error(traceback.format_exc())
        fail_msg = str(e)
        if 'export_warnings' in locals() and export_warnings:
            fail_msg = f"{fail_msg} (Warnings: {'; '.join(str(w) for w in export_warnings[:3])})"
        database.update_dataset_status(dataset_uuid, status="FAILED", message=fail_msg)


def apply_pose_class_to_videos_task(task_uuid, video_uuids, class_name, confidence_threshold, app_context, process_all_frames=True):
    """把某个类别的 SAM3 + GKDT 开放姿态大模型推导应用到整套数据集的所有视频帧上"""
    session = {
        'status': 'RUNNING',
        'video_uuids': video_uuids,
        'total_videos': len(video_uuids),
        'videos_done': 0,
        'current_video_uuid': None,
        'class_name': class_name,
        'message': f"Preparing to apply TrueLAM Pose '{class_name}' across {len(video_uuids)} video(s)...",
        'error': None,
    }
    batch_apply_sessions[task_uuid] = session

    busy_videos = [vu for vu in video_uuids if active_tasks.get(vu)]
    if busy_videos:
        session['status'] = 'FAILED'
        session['message'] = f"The following videos currently have other tasks running and cannot be started: {', '.join(v[:8] for v in busy_videos)}"
        return

    for vu in video_uuids:
        active_tasks[vu] = task_uuid
        active_threads[vu] = threading.current_thread()

    logging.info(f"[{task_uuid}] Starting Pose SAM3+GKDT auto-labeling for '{class_name}' across {len(video_uuids)} video(s)...")

    try:
        with (app_context if app_context is not None else contextlib.nullcontext()):
            import gkdt_tasks
            from annotation_model import AnnotationData

            for v_idx, video_uuid in enumerate(video_uuids):
                session['current_video_uuid'] = video_uuid
                database.update_video_status(video_uuid, 'APPLYING_CLASS',
                                             f"Applying Pose '{class_name}' ({v_idx + 1}/{len(video_uuids)} videos)...")

                all_frames = database.get_video_frames(video_uuid)
                target_frames = all_frames if process_all_frames else [f for f in all_frames if not (f.get('annotations_json') or '').strip()]
                total_frames = len(target_frames)
                readable_frames_count = 0

                for i, frame_info in enumerate(target_frames):
                    frame_number = frame_info['frame_number']
                    current_video_status = (database.get_video_entity(video_uuid) or {}).get('status')
                    if (
                        current_video_status == 'CANCELLING'
                        or video_uuid in cancel_requests
                        or str(session.get('status') or '').lower() in ('cancelled', 'canceled', 'cancelling')
                    ):
                        database.update_video_status(video_uuid, 'CANCELLED', 'Pose task was cancelled.')
                        session['status'] = 'CANCELLED'
                        session['message'] = f"Cancelled while processing video {video_uuid[:8]}."
                        return
                    session['message'] = f"[{v_idx + 1}/{len(video_uuids)}] Pose {video_uuid[:8]}: frame {i + 1}/{total_frames}"

                    if i % 5 == 0 or i == total_frames - 1:
                        database.update_video_status(video_uuid, 'APPLYING_CLASS', session['message'])

                    try:
                        frame_path = file_storage.ensure_frame_image(video_uuid, frame_number)
                        if not frame_path or not os.path.exists(frame_path):
                            continue
                        readable_frames_count += 1
                        pose_objects = gkdt_tasks.predict_sam3_gkdt_batch_pose(
                            video_uuid=video_uuid,
                            frame_number=int(frame_number),
                            class_label=class_name,
                            confidence=confidence_threshold
                        )

                        if pose_objects:
                            existing_ann_dict = database.get_frame_annotations(video_uuid, frame_number)
                            if existing_ann_dict:
                                ann_data = AnnotationData.from_dict(existing_ann_dict)
                            else:
                                ann_data = AnnotationData()

                            from annotation_model import AnnotationObject
                            for p_obj in pose_objects:
                                if isinstance(p_obj, dict):
                                    ann_data.objects.append(AnnotationObject.from_dict(p_obj))
                                else:
                                    ann_data.objects.append(p_obj)

                            database.save_frame_annotations(video_uuid, frame_number, ann_data.to_json())

                    except Exception as e:
                        logging.warning(f"[{task_uuid}] Pose auto-label error on frame {frame_number} of {video_uuid[:8]}: {e}")

                if total_frames > 0 and readable_frames_count == 0:
                    raise RuntimeError(f"No readable frame images available for pose auto-labeling of video {video_uuid}.")
                session['videos_done'] += 1
                database.update_video_status(video_uuid, 'READY', f"Pose '{class_name}' auto-labeling complete.")

        if str(session.get('status') or '').lower() not in ('cancelled', 'canceled', 'failed'):
            session['status'] = 'COMPLETED'
            session['message'] = f"Successfully auto-labeled pose '{class_name}' across all {len(video_uuids)} video(s)."

    except Exception as e:
        logging.error(f"[{task_uuid}] Pose batch apply failed: {e}", exc_info=True)
        session['status'] = 'FAILED'
        session['error'] = str(e)
        session['message'] = f"Pose auto-labeling failed: {e}"
    finally:
        for vu in video_uuids:
            if active_tasks.get(vu) == task_uuid:
                del active_tasks[vu]
            if active_threads.get(vu) is threading.current_thread():
                del active_threads[vu]
            cancel_requests.discard(vu)


def stop_tracking(tracker_uuid):
    if tracker_uuid in tracking_sessions:
        tracking_sessions[tracker_uuid]['stop_requested'] = True
        return True
    return False


# Compatibility aliases for AgentHub & submodules
tracked_bboxes_results = tracking_sessions
sam2_tracking_task = start_sam2_tracking_task
pre_annotate_task = pre_annotate_video_task
