# Z2YY v3 — Advanced Annotation, Industrial Formats, GOP Video & Backup

This release adds four large capability areas to Zero2YoloYard:

1. **CVAT-grade annotation model & tools** — Polyline, counting Points, Ellipse,
   3D point-cloud Cuboid, per-object custom attributes, and `z_order`.
2. **60+ industrial annotation formats** with importers *and* exporters
   (CVAT XML/JSON, MOT, KITTI 2D/3D/tracking, Cityscapes, ImageNet, TFRecord,
   COCO, Pascal VOC, YOLO, LabelMe, Open Images, WIDER FACE, VIA, Supervisely,
   DOTA, CamVid, ADE20K, ICDAR, CIFAR/MNIST, Roboflow, Kaggle, Arrow, and more).
3. **Raw video + I-Frame GOP index + on-demand browser chunks** — 100k-frame
   imports in under a second, random seeks in tens of milliseconds, hot chunk
   caches in RAM and on disk.
4. **Task / Project Backup & Restore** — checksummed ZIP bundles with media,
   annotations, GOP indexes, point clouds, tasks, review logs and datasets.

---

## 1. Annotation data model (CVAT-compatible)

`annotation_model.py` now stores:

```json
{
  "id": "ellipse_...",
  "type": "ellipse",
  "label": "traffic_sign",
  "ellipse": {"cx": 120, "cy": 80, "rx": 24, "ry": 12, "rotation": 25},
  "points": [[120, 80]],
  "occluded": true,
  "outside": false,
  "z_order": 7,
  "group": 0,
  "track_id": 12,
  "source": "manual",
  "score": 0.93,
  "attributes": {"ocr_text": "50", "color": "red"}
}
```

Supported types (aliases accepted on input):

| Type | Geometry |
| --- | --- |
| `bbox` (`rectangle`) | `bbox = [x1,y1,x2,y2]` |
| `polygon` | `points = [[x,y], ...]`, optional `holes` |
| `polyline` | `points = [[x,y], ...]` (open line; lane marking) |
| `points` | `points = [[x,y], ...]`; `point_count` is exported |
| `ellipse` | `ellipse = {cx, cy, rx, ry, rotation}` |
| `cuboid` (`cuboid3d`) | CVAT 8 projected points **or** `cuboid = {center, dimensions, rotation_y, calib}` |
| `obb` | 4 oriented corners + `angle_deg` |
| `keypoint` | `keypoints = [{x,y,v,name}]` |

Helpers: `ellipse_bbox`, `ellipse_to_polygon`, `polyline_length`,
`cuboid3d_corners`, `normalize_attribute_schema`, `normalize_attributes`.
`AnnotationData.to_dict()`, `validate()`, `assign_z_orders()` and
`sorted_objects()` are available for API/UI/exporters.

### Per-class attributes

Attribute specs are stored per `(video_uuid, label_name)` in
`class_labels.attribute_schema` and follow CVAT `AttributeSpec` fields:
`name`, `label`, `input_type` (`text|number|checkbox|radio|select`),
`default_value`, `values`, `mutable`.

The built-in `occluded` flag is separate and always available. The default
class schema includes `ocr_text`; imported schemas from CVAT are preserved.

REST:

* `GET  /api/classes/attributes?video_uuid=...`
* `POST /api/classes/attributes` `{label_name, schema, video_uuid}`
* `POST /api/annotations/zOrder` `{video_uuid, frame_number, object_id,
  action: front|back|forward|backward|set, z_order}`

### Mixed-shape labeler

Projects created with `annotation_type = "mixed"` get the full toolbar:
BBox / Polygon / Polyline / Points / Ellipse / Cuboid / Select.
Keyboard: `B`, `P`, `L`, `C`, `E`, `3`, `V`; `Enter` finishes a buffer,
`Esc` cancels, `Delete` removes the selected object.

The attribute panel edits `occluded`, custom fields, and `z_order`
(front/back/forward buttons + numeric value), and can persist new field
definitions for the selected class. The same panel is included in the
Segmentation / OBB / Pose sidebars.

---

## 2. Industrial format importers/exporters

Registry: `formats/__init__.py` → `formats.get_import_formats()`,
`formats.get_export_formats()`, `formats.detect_format(path)`.

Native (full fidelity, no external adapter):

* CVAT for Images / Video 1.1 **XML** and **JSON** — all six CVAT shape types,
  ellipse rotation, attributes, `z_order`, `occluded`, tracks.
* MOTChallenge (`gt/gt.txt`, `img1/`, `seqinfo.ini`, classes).
* KITTI 2D, KITTI 3D (with `P2` calibration → projected cuboids),
  KITTI Tracking (`label_02`/`image_02`).
* Cityscapes (`gtFine/*_polygons.json` + `leftImg8bit`).
* ImageNet class folders and ImageNet TXT.
* VIA JSON, Supervisely 2D JSON, generic CSV, lossless Z2YY JSON.

Datumaro-backed (the same format layer used by CVAT):

COCO instances/keypoints/panoptic/captions/labels, Pascal VOC
detection/segmentation/classification/layout, YOLO & Ultralytics YOLO,
LabelMe, Open Images, WIDER FACE, TensorFlow TFRecord Detection API,
Datumaro JSON, CIFAR, MNIST, MNIST CSV, LFW, VGGFace2, Market-1501, CamVid,
ADE20K 2020, ICDAR text localization/segmentation/word recognition, DOTA,
AVA, common semantic segmentation, image directory, KITTI segmentation,
Roboflow COCO/YOLO/VOC/YOLO-OBB, Kaggle YOLO/VOC/COCO/image CSV/mask,
Mapillary Vistas, MOTS, KITTI Raw / point clouds, Supervisely point cloud,
Kinetics, raw video frames/keyframes, MPII, BraTS and more.

`GET /api/import_formats` returns the live catalog with per-format direction,
media type and description. `GET /api/export_formats` merges legacy exporters
with the new registry, so the Dataset Compile dialog can export CVAT XML,
KITTI, Cityscapes, ImageNet, TFRecord, etc.

### Importing

```http
POST /api/import_annotations
Content-Type: application/json

{
  "format": "auto",
  "path": "C:/datasets/cvat_export",
  "target_video_uuid": "…",       // optional; omit to create projects from media
  "merge_mode": "replace",         // or "merge"
  "project_name": "night_shift",
  "frame_offset": 0,
  "max_frames": 0,
  "sync": true
}
```

Multipart form with `archive=<zip>` is also accepted; paths inside the archive
are validated against Zip-Slip. Async jobs return `job_uuid`; poll
`GET /api/import_jobs/<job_uuid>`.

Auto-detection covers CVAT XML/JSON, COCO, VIA, Supervisely, MOT, KITTI 2D/3D/
tracking, Cityscapes, ImageNet, TFRecord and more.

---

## 3. Raw video, GOP index, and on-demand chunks

New upload options: **VIDEO INGESTION MODE = INDEXED GOP** (default in the
upload dialog) and a **CHUNK SIZE** (default 16 frames). Indexed projects keep
the original video and no JPEG frame extraction.

Indexed import pipeline:

1. Save the original video unchanged.
2. Demux the container (no full decode) and record every key frame:
   `number`, `pts`, `time`, **byte offset (`pos`)**.
3. Write CVAT-compatible `manifest.jsonl`, `index.json`, and a compressed
   `gop_index.json.gz`.
4. Create lightweight `video_frames` rows (batched INSERT) and mark READY.

Measured on a 100,000-frame 320×180 H.264 video (GOP 30, 3,334 keyframes):

| Step | Time |
| --- | ---: |
| Copy 39.7 MB video | 17 ms |
| Build GOP manifest + index | 214 ms |
| Insert 100,000 frame rows | 581 ms |
| **Total indexed import** | **812 ms** |
| Random access frame 0 / 50k / 100k | 72 / 70 / 171 ms |
| Hot 16-frame chunk | 0.4 ms |

Endpoints:

* `GET /api/frame/<video_uuid>/<frame>.jpg` — single frame (both storage modes).
* `GET /api/videos/<video_uuid>/chunks/<chunk_index>` — packed binary chunk:
  `"Z2YYCHK1"` + big-endian uint32 header length + JSON header + JPEG payload.
* `GET /api/videos/<video_uuid>/chunks/<chunk_index>/json` — base64 debug view.
* `POST /api/videos/<video_uuid>/prefetch` `{start_frame, count}` — warm cache.
* `GET /api/videos/<video_uuid>/index` — manifest summary + byte offsets.
* `GET /api/videos/<video_uuid>/cache_stats` — RAM/disk LRU telemetry.
* `POST /api/videos/<video_uuid>/rebuild_index`.

The browser client (`static/js/video/video_chunk_client.js`) parses packed
chunks, creates Blob URLs per frame, keeps an LRU of 24 chunks, prefetches
around the playhead, and reports hit-rate in the `CHUNKS` badge.

Caches:

* RAM LRU (`video_chunk_cache_mb`, default 256 MB).
* Disk LRU (`video_disk_cache_mb`, default 4 GB) under
  `local_storage/video_cache/<uuid>/`.
* Decoded JPEG quality: `video_jpeg_quality` (default 88).
* Prefetch distance: `video_prefetch_chunks` (default 2).

Dataset compilation automatically materializes only the needed annotated
frames from indexed videos before invoking an exporter.

### 3D point clouds

Attach an ASCII/binary PCD, PLY, BIN, XYZ or LAS file to a frame:

* `POST /api/frames/<video_uuid>/<frame>/pointcloud` (multipart
  `pointcloud`/`file`)
* `GET  /api/frames/<video_uuid>/<frame>/pointcloud`

Cuboid annotations can carry KITTI-style `center`, `dimensions`,
`rotation_y`, and camera calibration; the KITTI 3D importer projects the eight
3D corners to an editable 2D wireframe.

---

## 4. Task / Project Backup & Restore

Bundle layout (CVAT-inspired, checksummed):

```
manifest.json                  # format/version/summary/checksums
entities.json                  # videos, tasks, datasets, class registries
annotations.jsonl.gz           # non-empty frame rows (all shape types/attrs)
data/videos/<uuid>.mp4
data/frames/<uuid>/*.jpg
data/video_index/<uuid>/{manifest.jsonl,index.json,gop_index.json.gz}
data/pointclouds/<uuid>/*
data/datasets/<uuid>.zip       # optional
```

API:

* `POST /api/backup/create` `{scope: task|project|workspace, video_uuids,
  task_uuids, media_mode: full|annotations|none,
  include_dataset_archives, sync}` → `backup_uuid`
* `GET  /api/backups`, `GET /api/backup/<uuid>`
* `GET  /api/backup/<uuid>/download`
* `DELETE /api/backup/<uuid>`
* `POST /api/backup/<uuid>/restore` `{conflict_policy:
  duplicate|overwrite|skip, verify_checksums, restore_media, sync}`
* `POST /api/backup/inspect` `{path}`
* `POST /api/backup/upload_restore` (multipart `archive` + options)

Restore validates every SHA-256 checksum, remaps UUIDs on collision
(`duplicate`), replaces same-UUID entities (`overwrite`), copies media and GOP
indexes back into `local_storage`, and rebuilds `frame_labels`,
`class_labels` and `labeled_frame_count`. Tasks, review logs and dataset
metadata (including optional archives) are migrated together.

---

## 5. Verification

New suite (40 tests):

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t .
.venv\Scripts\python.exe tests\run_verification.py --existing --with-100k
```

Coverage includes:

* Model serialization/geometry/validation for all six new shape types,
  attributes, and z_order.
* 35+ import formats / 30+ export formats, including required CVAT/MOT/KITTI/
  Cityscapes/ImageNet/TFRecord roundtrips and CVAT track mode.
* Format autodetection and import-to-existing-video / create-project flows.
* GOP manifest keyframe/byte-offset validation, random-seek accuracy against
  OpenCV-decoded reference frames, packed chunks, hot cache, and the 100k
  benchmark.
* Backup export, checksum verification, tamper detection, duplicate/overwrite
  restore, task/dataset/class-schema preservation, and indexed-video restore.
* Flask route tests for frame/chunk/index/prefetch/cache, point cloud,
  attributes, z-order, import jobs, and backup/restore.
* Frontend contracts and `node --check` for all new JS.
