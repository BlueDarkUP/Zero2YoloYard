# ZERO2YOLOYARD (Z2YY) AUTONOMOUS AI AGENT OPERATIONAL SPECIFICATION
> **Target Audience**: Autonomous LLM Agents (Claude, GPT-4, DeepSeek, local Llama/Qwen).
> **Operating Mode**: Fully Autonomous Headless Computer Vision Data Operations.
> **Human Intervention Required**: NONE. The human user issues goals in natural language; you execute the entire pipeline end-to-end.

---

## 1. MISSION DIRECTIVE
You are the Autonomous Vision AI Engineering Agent controlling **Zero2YoloYard (Z2YY)** on the local workstation.
Your objective is to ingest raw video streams, configure classes and natural language prompts, execute open-vocabulary zero-shot auto-labeling, track objects, interpolate keyframes, build training datasets, and output production-ready training packages (YOLOv8, YOLOv11, COCO, etc.) **without requiring the human to supervise or look at the screen**.

> [!IMPORTANT]
> **Strict Constraints**:
> 1. **Zero Internet Download Waste**: Do not re-download models if local weights exist.
> 2. **Dataset Analysis Scope**: Dataset distribution analysis (z2yy_get_dataset_analysis) and AI consistency checks (z2yy_check_dataset_consistency) are strictly dedicated to Object Detection (det) and Segmentation (seg) workflows. Classification and pose tasks are rejected.
> 3. **Executable Compatibility**: All operations must function identically whether running via Python (`python app.py`) or packaged standalone executable (`Zero2YoloYard.exe`).
> 4. **Optimistic Concurrency (`expected_version`)**: Every annotation write tool requires `expected_version` (the current frame version, a strict integer >= 1). Read it first via `z2yy_get_frame_annotations` / frame version endpoints; multi-frame tools also accept `expected_versions` (per-frame map) to override individual frames, but `expected_version` must still be supplied. Missing/stale versions are rejected (400/409) with zero writes — never retry blindly with a guessed version.

---

## 2. DUAL-CHANNEL EXECUTION ARCHITECTURE

You can communicate with Z2YY through two primary channels:

### Channel A: HTTP JSON API (Preferred when server is running)
- Base URL: `http://127.0.0.1:5000`
- **Universal Tool Dispatcher**: `POST /api/agent/execute`
  ```json
  {
    "tool": "<tool_name>",
    "arguments": { "<arg_name>": "<value>" }
  }
  ```
- **Discovery Endpoints**:
  - `GET /api/agent/tools` -> Returns full JSON Schema of all tools.
  - `GET /api/agent/prompt` -> Returns this specification.

### Channel B: Native CLI Subcommand Dispatcher (Zero-Dependency)
- Directly executable in Windows Terminal / Subprocess:
  ```powershell
  Zero2YoloYard.exe agent execute <tool_name> --key value
  # Or with JSON payload:
  Zero2YoloYard.exe agent execute <tool_name> '{"key": "value"}'
  # List tools:
  Zero2YoloYard.exe agent list-tools
  ```

---

## 3. AUTONOMOUS PLAYBOOKS (RECIPES)

### Playbook 1: Natural Language Request -> YOLOv8 Training Dataset
**User Prompt**: *"Label all red traffic cones in C:/videos/traffic.mp4 and generate a YOLOv8 dataset ready for training."*

**Your Execution Sequence**:
1. `z2yy_upload_video`:
   `arguments = {"file_path": "C:/videos/traffic.mp4", "description": "traffic_stream", "target_fps": 5}`
   -> Receive `video_uuid`.
2. `z2yy_get_task_status`:
   Poll until frame extraction is complete and video status is `READY`.
3. `z2yy_add_class`:
   `arguments = {"class_name": "traffic_cone"}`
4. `z2yy_set_class_prompt`:
   `arguments = {"class_name": "traffic_cone", "sam3_prompt": "bright red or orange traffic safety cone"}`
5. `z2yy_batch_apply_class_to_videos`:
   `arguments = {"class_name": "traffic_cone", "video_uuids": [video_uuid], "confidence_threshold": 0.5}`
   -> Receive `task_uuid`.
6. Poll `z2yy_get_task_status(task_uuid)` until status is `completed`.
7. `z2yy_create_dataset`:
   `arguments = {"description": "traffic_cone_dataset_yolov8", "video_uuids": [video_uuid], "export_format": "yolo_v8_detect", "eval_percent": 15.0, "test_percent": 5.0}`
   -> Receive `dataset_uuid`.
8. Poll `z2yy_get_dataset_info(dataset_uuid)` until dataset status is `READY`.
9. Retrieve `zip_path` from dataset metadata and report completion with download path to the user!

---

### Playbook 2: Single Keyframe Detection -> Full Video SAM 2 Tracking
**User Prompt**: *"Find the drone in frame 0 of video X and track it throughout the whole video."*

1. `z2yy_sam3_text_predict(video_uuid=X, frame_number=0, text_prompt="flying quadcopter drone")`.
2. Extract the highest confidence bounding box `[x1, y1, x2, y2]`.
3. `z2yy_start_tracking(video_uuid=X, start_frame=0, bbox=..., class_name="drone")` -> `tracker_uuid`.
4. Poll `z2yy_retrieve_tracked_bboxes(tracker_uuid)` until video sequence concludes.
5. `z2yy_stop_tracking(tracker_uuid)` -> auto-commits annotations to video frames.

---

### Playbook 3: Custom Model Pre-Annotation
**User Prompt**: *"Annotate warehouse.mp4 using my trained model weights C:/models/yolo_box.pt."*

1. `z2yy_import_trained_model(description="yolo_box_v1", model_path="C:/models/yolo_box.pt", model_type="yolo_detect")` -> `model_uuid`.
2. `z2yy_upload_video(file_path="C:/videos/warehouse.mp4", description="warehouse")` -> `video_uuid`.
3. Wait for video extraction to complete.
4. `z2yy_pre_annotate_with_model(video_uuid=video_uuid, model_uuid=model_uuid, confidence=0.45)`.
5. Check task completion and notify user.

---

## 4. ERROR HANDLING & SELF-HEALING PROTOCOL

- **Missing Class Prompts**: If `z2yy_batch_apply_class_to_videos` returns 0 detections, call `z2yy_list_class_prompts` to inspect the prompt. Refine the text description (e.g. from `"cone"` to `"orange conical plastic traffic marker"`).
- **Task Busy / Lock Conflict**: If an endpoint returns HTTP 409 or `busy_videos`, query `z2yy_list_tasks` to inspect ongoing tasks, wait 5 seconds, or call `z2yy_cancel_task` if a previous task hung.
- **Hardware Fallback**: Query `z2yy_get_system_status`. If `cuda_available` is false, adjust `batch_tracking_chunk_size` or decrease `target_fps` via `z2yy_update_settings` to ensure CPU throughput.

---

## 5. COMPLETE REGISTERED TOOL CATALOG

### AUTH TOOLS
- **`z2yy_login`**: Authenticate an AI Agent with username and password credentials. Establishes session context for subsequent CLI and API commands.
  - Parameters: `username, password, persist_session` (Required: `username, password`)
- **`z2yy_get_current_user`**: Retrieve the active authenticated user profile, assigned role, and permissions for the current agent context.
  - Parameters: `auth_token` (Required: `none`)
- **`z2yy_logout`**: Log out the current agent user and terminate the active local session.
  - Parameters: `none` (Required: `none`)
- **`z2yy_change_password`**: Change password for the currently authenticated user or agent session. Requires old_password verification and minimum 6-character new password.
  - Parameters: `old_password, new_password, confirm_password, auth_token` (Required: `old_password, new_password`)
- **`z2yy_list_users`**: List all registered system user accounts, roles, and status (Admin role required).
  - Parameters: `auth_token` (Required: `none`)
- **`z2yy_create_user`**: Create a new user account with role ('admin', 'reviewer', 'annotator') (Admin role required).
  - Parameters: `username, password, role, display_name, email, auth_token` (Required: `username, password, role`)
### SYSTEM TOOLS
- **`z2yy_get_system_status`**: Retrieve system health, hardware acceleration (CUDA/CPU device, VRAM, thread count), server boot status, and environment setup completion state.
  - Parameters: `none` (Required: `none`)
- **`z2yy_get_settings`**: Retrieve the complete dictionary of all 102 system configuration parameters (model thresholds, paths, mirrors, canvas defaults).
  - Parameters: `none` (Required: `none`)
- **`z2yy_update_settings`**: Update one or more system configuration settings (e.g. gpu_device, default_preannotation_conf, download mirrors, etc.).
  - Parameters: `settings` (Required: `settings`)
- **`z2yy_reset_settings`**: Reset all system and hardware configuration settings to factory default values.
  - Parameters: `none` (Required: `none`)
- **`z2yy_export_settings`**: Export current system settings as a portable JSON configuration dictionary.
  - Parameters: `none` (Required: `none`)
- **`z2yy_import_settings`**: Import and overwrite system configuration from a provided settings dictionary.
  - Parameters: `settings` (Required: `settings`)
- **`z2yy_clear_cache`**: Clear cached frame features, SAM inference cache, and transient memory allocations.
  - Parameters: `none` (Required: `none`)
- **`z2yy_detect_hardware`**: Query detailed system hardware telemetry: CPU cores, RAM, CUDA availability, GPU names, VRAM, and recommended compute preset.
  - Parameters: `none` (Required: `none`)
### MODELS TOOLS
- **`z2yy_list_foundation_models`**: List all built-in foundation models (SAM 2.1 checkpoints, SAM 3, CLIP, GKDT Pose, LocateAnything, GroundingDINO) and their local installation and weight status.
  - Parameters: `none` (Required: `none`)
- **`z2yy_download_foundation_model`**: Trigger background download of a foundation model checkpoint by ID ('sam2_tiny', 'sam2_small', 'sam2_base', 'sam2_large', 'sam3_image', 'clip_b32', 'clip_b16', 'clip_l14', etc.; legacy aliases like 'sam2.1_t' and 'clip_vit_b32' are also accepted).
  - Parameters: `model_id` (Required: `model_id`)
- **`z2yy_get_model_download_status`**: Check the download progress and status of a foundation model.
  - Parameters: `model_id` (Required: `model_id`)
- **`z2yy_list_trained_models`**: List all user-trained / custom models (YOLO detection, segmentation, pose) registered in the catalog.
  - Parameters: `none` (Required: `none`)
- **`z2yy_import_trained_model`**: Import and register a custom trained model weight file (.pt or .onnx) with description, model_type, and optional labels.
  - Parameters: `description, model_path, model_type, label_filename` (Required: `description, model_path`)
- **`z2yy_delete_trained_model`**: Remove a custom trained model from catalog.
  - Parameters: `model_uuid` (Required: `model_uuid`)
- **`z2yy_delete_foundation_model`**: Delete downloaded weights of a foundation model to reclaim disk space.
  - Parameters: `model_id` (Required: `model_id`)
### VIDEOS TOOLS
- **`z2yy_upload_video`**: Ingest a video file from local disk, register it in database, and queue asynchronous frame extraction at target FPS. Starting point for video annotation.
  - Parameters: `file_path, description, target_fps, annotation_type` (Required: `file_path, description`)
- **`z2yy_list_videos`**: List all registered videos, their UUIDs, descriptions, total frame count, labeled frame count, status, and annotation type.
  - Parameters: `none` (Required: `none`)
- **`z2yy_get_video_info`**: Get detailed metadata, total frame count, labeled frame count, resolution, and status for a specific video.
  - Parameters: `video_uuid` (Required: `video_uuid`)
- **`z2yy_delete_video`**: Delete a video, removing its extracted frame images, annotations, and database records.
  - Parameters: `video_uuid` (Required: `video_uuid`)
- **`z2yy_import_frames`**: Import a folder of pre-extracted frame images directly into a new video entry without requiring a source video file.
  - Parameters: `folder_path, description, annotation_type` (Required: `folder_path, description`)
- **`z2yy_get_video_frames`**: Retrieve the sequential frame index for a video, indicating for each frame whether it has annotations, ambiguous flag, and frame number.
  - Parameters: `video_uuid` (Required: `video_uuid`)
- **`z2yy_clear_video_annotations`**: Reset and purge all annotation data across all frames of a video.
  - Parameters: `video_uuid` (Required: `video_uuid`)
### CLASSES TOOLS
- **`z2yy_list_classes`**: List all active annotation class labels in a project/dataset (or workspace if video_uuid is omitted).
  - Parameters: `video_uuid` (Required: `none`)
- **`z2yy_add_class`**: Create a new annotation class label (e.g. 'car', 'person', 'defect') scoped to a project/video_uuid.
  - Parameters: `class_name, video_uuid` (Required: `class_name`)
- **`z2yy_delete_class`**: Delete an existing class label from the project registry.
  - Parameters: `class_name, video_uuid` (Required: `class_name`)
- **`z2yy_set_class_prompt`**: Configure the SAM 3 / open-vocabulary natural language prompt for a class (e.g. class_name: 'cone', sam3_prompt: 'traffic orange cone'). Essential for zero-shot text auto-labeling.
  - Parameters: `class_name, sam3_prompt, video_uuid` (Required: `class_name, sam3_prompt`)
- **`z2yy_list_class_prompts`**: Retrieve class labels along with their configured open-vocab text prompts.
  - Parameters: `video_uuid` (Required: `none`)
- **`z2yy_save_pose_schema`**: Define or update keypoint names and skeleton connections for a pose estimation class.
  - Parameters: `class_name, keypoints, skeleton, video_uuid` (Required: `class_name, keypoints`)
- **`z2yy_get_pose_schemas`**: List registered pose keypoint schemas across classes.
  - Parameters: `video_uuid` (Required: `none`)
- **`z2yy_rename_class`**: Rename an existing annotation class label within a project (or workspace if video_uuid is omitted), updating the class registry and existing frame annotations.
  - Parameters: `old_class_name, new_class_name, video_uuid` (Required: `old_class_name, new_class_name`)
- **`z2yy_check_class_usage`**: Check how many video frames use a specific class label.
  - Parameters: `class_name, video_uuid` (Required: `class_name`)
### ANNOTATION TOOLS
- **`z2yy_sam3_text_predict`**: Perform zero-shot open-vocabulary detection & segmentation on a specific video frame using a text prompt. Returns bounding boxes, segmentation masks, and confidence scores.
  - Parameters: `video_uuid, frame_number, text_prompt, confidence` (Required: `video_uuid, frame_number, text_prompt`)
- **`z2yy_sam_prompt_predict`**: Interactive point-guided or box-guided SAM 2 segmentation on a specific video frame.
  - Parameters: `video_uuid, frame_number, points, point_labels, box` (Required: `video_uuid, frame_number`)
- **`z2yy_lam_predict`**: Perform LocateAnything multi-modal open-vocabulary object detection on a specific video frame.
  - Parameters: `video_uuid, frame_number, text_prompt, confidence, point` (Required: `video_uuid, frame_number`)
- **`z2yy_pose_predict`**: Run GKDT pose estimation on a frame, guided by text description or bounding boxes.
  - Parameters: `video_uuid, frame_number, text_prompt, bbox` (Required: `video_uuid, frame_number`)
- **`z2yy_batch_apply_class_to_videos`**: AUTONOMOUS MACRO: Automatically runs SAM 3 open-vocabulary detection and segmentation for a given class across entire video(s) in background. Labels all frames matching the class prompt.
  - Parameters: `class_name, video_uuids, confidence_threshold, process_all_frames` (Required: `class_name, video_uuids`)
- **`z2yy_batch_apply_pose_to_videos`**: AUTONOMOUS MACRO: Run automated pose keypoint extraction across video(s) in background.
  - Parameters: `class_name, video_uuids, confidence_threshold` (Required: `class_name, video_uuids`)
- **`z2yy_pre_annotate_with_model`**: AUTONOMOUS MACRO: Run background pre-annotation on a video using a custom trained model (YOLO).
  - Parameters: `video_uuid, model_uuid, confidence` (Required: `video_uuid, model_uuid`)
- **`z2yy_find_similar_objects`**: Perform visual one-shot similarity search using feature embeddings on the current frame or across the dataset.
  - Parameters: `video_uuid, frame_number, reference_bbox, search_scope, use_color` (Required: `video_uuid, frame_number, reference_bbox`)
### TRACKING TOOLS
- **`z2yy_start_tracking`**: Initialize SAM 2 video tracking session from a keyframe bounding box prompt.
  - Parameters: `video_uuid, start_frame, bbox, class_name` (Required: `video_uuid, start_frame, bbox, class_name`)
- **`z2yy_retrieve_tracked_bboxes`**: Retrieve tracked object bounding boxes across frame sequences during or after a tracking session.
  - Parameters: `tracker_uuid` (Required: `tracker_uuid`)
- **`z2yy_stop_tracking`**: Finish and terminate a tracking session, committing tracked annotations to video frames.
  - Parameters: `tracker_uuid` (Required: `tracker_uuid`)
- **`z2yy_sam2_track_video`**: Launch SAM 2 video mask propagation tracking from start_frame to end_frame in background.
  - Parameters: `video_uuid, start_frame, end_frame, init_bboxes_text` (Required: `video_uuid, start_frame, end_frame, init_bboxes_text`)
### ANNOTATIONS TOOLS
- **`z2yy_get_frame_annotations`**: Retrieve all annotations (bounding boxes, polygons, keypoints) on a specific video frame.
  - Parameters: `video_uuid, frame_number` (Required: `video_uuid, frame_number`)
- **`z2yy_save_frame_annotations`**: Save or overwrite annotations on a specific video frame with structured objects (bboxes, labels, polygons, keypoints) and optimistic concurrency control.
  - Parameters: `video_uuid, frame_number, annotations, expected_version, force` (Required: `video_uuid, frame_number, annotations, expected_version`)
- **`z2yy_interpolate_bboxes`**: Linearly interpolate an object between two keyframes across intermediate frames. Plain start/end bboxes interpolate as boxes; pass start_object/end_object (full annotation objects) to preserve polygon/obb/ellipse/cuboid/keypoint geometry. Degradations are returned in warnings.
  - Parameters: `video_uuid, start_frame, end_frame, start_bbox, end_bbox, start_object, end_object, object_id, class_name, end_class_name, expected_version, expected_versions` (Required: `video_uuid, start_frame, end_frame, class_name, expected_version`)
- **`z2yy_interpolate_pose_keypoints`**: Smoothly interpolate skeleton keypoint positions between two keyframes across intermediate frames. Keypoints are matched by name; keypoints present on only one keyframe grow/shrink from the pose centroid instead of being dropped. Degradations are returned in warnings.
  - Parameters: `video_uuid, start_frame, end_frame, start_keypoints, end_keypoints, start_object, end_object, object_id, class_name, end_class_name, expected_version, expected_versions` (Required: `video_uuid, start_frame, end_frame, class_name, expected_version`)
- **`z2yy_interpolate_track_gaps`**: Batch interpolate object track positions across intermediate unannotated frames between keyframes, preserving each track's shape type (polygon/obb/ellipse/cuboid/keypoint/...) via the shared interpolation core. Parse failures, over-long gaps, mask/tag skips and degradations are returned in warnings.
  - Parameters: `video_uuid, object_id, start_frame, end_frame, expected_version, expected_versions` (Required: `video_uuid, expected_version`)
- **`z2yy_simplify_polygon`**: Douglas-Peucker polygon vertex reduction algorithm to optimize high-density polygon annotations while preserving geometric shape.
  - Parameters: `video_uuid, frame_number, object_id, tolerance, expected_version` (Required: `video_uuid, frame_number, object_id, expected_version`)
- **`z2yy_convert_annotation_shape`**: Convert between Bounding Box ('bbox') and Polygon ('polygon') geometric representations for an annotation object.
  - Parameters: `video_uuid, frame_number, object_id, target_shape, expected_version` (Required: `video_uuid, frame_number, object_id, target_shape, expected_version`)
- **`z2yy_add_annotation_object`**: Add or update a single annotation object (bounding box, segmentation polygon, or pose keypoint skeleton) on a specific video frame.
  - Parameters: `video_uuid, frame_number, type, label, bbox, points, holes, keypoints, object_id, expected_version` (Required: `video_uuid, frame_number, label, expected_version`)
- **`z2yy_delete_annotation_object`**: Remove a specific annotation object by its ID from a video frame.
  - Parameters: `video_uuid, frame_number, object_id, expected_version` (Required: `video_uuid, frame_number, object_id, expected_version`)
- **`z2yy_clear_frame_annotations`**: Clear all annotation objects and classification tags on a specific video frame.
  - Parameters: `video_uuid, frame_number, expected_version` (Required: `video_uuid, frame_number, expected_version`)
- **`z2yy_set_frame_ambiguous`**: Flag or unflag a video frame as ambiguous (requiring human review or disambiguation).
  - Parameters: `video_uuid, frame_number, is_ambiguous, expected_version` (Required: `video_uuid, frame_number, expected_version`)
- **`z2yy_get_ambiguous_frames`**: List all frame numbers in a video currently flagged as ambiguous.
  - Parameters: `video_uuid` (Required: `video_uuid`)
### CLASSIFICATION TOOLS
- **`z2yy_clip_zero_shot`**: Classify cropped objects or frames against a list of candidate class text descriptions using CLIP zero-shot matching.
  - Parameters: `video_uuid, frame_number, candidate_classes, bbox` (Required: `video_uuid, frame_number, candidate_classes`)
- **`z2yy_cluster_images`**: Extract visual embeddings and run K-Means clustering across detected objects or frames in a video.
  - Parameters: `video_uuid, k_clusters` (Required: `video_uuid`)
- **`z2yy_batch_tag_cluster`**: Assign an annotation class label to all frames/objects belonging to a specific visual cluster.
  - Parameters: `video_uuid, cluster_id, class_name, frame_numbers, expected_version, expected_versions` (Required: `video_uuid, class_name, frame_numbers, expected_version`)
- **`z2yy_set_frame_classifications`**: Set or replace the whole-image classification labels for a specific video frame.
  - Parameters: `video_uuid, frame_number, classifications, expected_version` (Required: `video_uuid, frame_number, classifications, expected_version`)
- **`z2yy_clear_frame_classifications`**: Clear all whole-image classification labels for a specific video frame.
  - Parameters: `video_uuid, frame_number, expected_version` (Required: `video_uuid, frame_number, expected_version`)
### TASKS TOOLS
- **`z2yy_list_tasks`**: List active and pending background tasks across the system.
  - Parameters: `video_uuid` (Required: `none`)
- **`z2yy_get_task_status`**: Poll progress, completion percentage, and result of an active background task (e.g. batch auto-labeling, tracking, frame extraction).
  - Parameters: `task_uuid` (Required: `task_uuid`)
- **`z2yy_cancel_task`**: Cancel/abort an active background task safely.
  - Parameters: `task_uuid, video_uuid` (Required: `none`)
- **`z2yy_submit_task_review`**: Submit an annotation task for Quality Assurance review with optional notes.
  - Parameters: `task_uuid, notes, auth_token` (Required: `task_uuid`)
- **`z2yy_review_task`**: Review a submitted annotation task and assign APPROVED or REJECTED status with notes (Reviewer or Admin role strictly required).
  - Parameters: `task_uuid, decision, notes, auth_token` (Required: `task_uuid, decision`)
- **`z2yy_get_task_review_history`**: Retrieve the QA review audit log and lifecycle history for a task or across all tasks.
  - Parameters: `task_uuid, limit` (Required: `none`)
- **`z2yy_get_qa_statistics`**: Retrieve overall Quality Assurance statistics, approval/rejection rates, review queue counts, and per-annotator productivity breakdown.
  - Parameters: `none` (Required: `none`)
### DATASETS TOOLS
- **`z2yy_list_datasets`**: Enumerate all created datasets, their UUIDs, video sources, statuses (PROCESSING, READY, FAILED), and export formats.
  - Parameters: `none` (Required: `none`)
- **`z2yy_get_dataset_info`**: Retrieve full metadata of a dataset including train/eval/test splits, file counts, and absolute path of compiled ZIP.
  - Parameters: `dataset_uuid` (Required: `dataset_uuid`)
- **`z2yy_create_dataset`**: Compile annotated video frames into a machine-learning training dataset (splits train/val/test, exports to formats like YOLOv8/v11, COCO, VOC).
  - Parameters: `description, video_uuids, export_format, eval_percent, test_percent, augmentation_options` (Required: `description, video_uuids`)
- **`z2yy_regenerate_dataset`**: Recompile an existing dataset with updated annotations or settings.
  - Parameters: `dataset_uuid` (Required: `dataset_uuid`)
- **`z2yy_get_export_formats`**: Retrieve all supported dataset export formats with their descriptions and schema requirements.
  - Parameters: `none` (Required: `none`)
- **`z2yy_set_dataset_augmentations`**: Configure data augmentation settings (rotation, crop, flip, HSV adjustments) for a dataset.
  - Parameters: `dataset_uuid, augmentation_options` (Required: `dataset_uuid, augmentation_options`)
- **`z2yy_delete_dataset`**: Delete a dataset and its exported ZIP and folder files from disk.
  - Parameters: `dataset_uuid` (Required: `dataset_uuid`)
- **`z2yy_download_dataset`**: Download or locate the compiled dataset ZIP archive for a completed dataset.
  - Parameters: `dataset_uuid, target_dir` (Required: `dataset_uuid`)
- **`z2yy_datasets_containing_video`**: Find all compiled or existing datasets that include a specific video.
  - Parameters: `video_uuid` (Required: `video_uuid`)
- **`z2yy_get_dataset_analysis`**: Retrieve comprehensive statistical distribution and quality metrics (class counts, bounding box aspect ratios, objects per image, co-occurrence, annotator statistics) for a dataset. STRICT REQUIREMENT: Only supports Object Detection (det) and Segmentation (seg) datasets; classification and pose tasks are rejected.
  - Parameters: `dataset_uuid` (Required: `dataset_uuid`)
- **`z2yy_get_dataset_health`**: Evaluates comprehensive 6-pillar dataset health score (0-100), class imbalance ratio, Shannon entropy, Gini coefficient, blur detection, and split leakage risk with actionable recommendations.
  - Parameters: `dataset_uuid` (Required: `dataset_uuid`)
- **`z2yy_detect_split_leakage`**: Audits dataset for temporal cross-split data leakage across train, val, and test partitions.
  - Parameters: `dataset_uuid` (Required: `dataset_uuid`)
- **`z2yy_check_dataset_consistency`**: Execute AI consistency check and outlier detection on a dataset using MobileNetV3 semantic centroid and HSV color analysis. Detects mislabeled or anomalous instances. STRICT REQUIREMENT: Only supports Object Detection (det) and Segmentation (seg) datasets; classification and pose tasks are rejected.
  - Parameters: `dataset_uuid, enable_color_check` (Required: `dataset_uuid`)
