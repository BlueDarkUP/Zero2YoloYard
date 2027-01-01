from abc import ABC, abstractmethod
import os
import shutil
from typing import List


_NATIVE_EXT_CACHE_KEY = "_z2yy_native_resolved_export_ext"


def export_image_extension(options=None):
    """Export image extension, cached on the options dict.

    One export passes the same options object for every frame, so the
    saved setting is read once per export and a mid-export settings
    change cannot mix extensions.  (Separate cache key from
    formats.base.resolve_export_ext: this helper maps an unsupported
    explicit format to .jpg instead of falling back to the setting.)
    """
    fmt = None
    if isinstance(options, dict):
        fmt = options.get("export_image_format")
        if not fmt and isinstance(options.get("export_options"), dict):
            fmt = options["export_options"].get("export_image_format")
        cached = options.get(_NATIVE_EXT_CACHE_KEY)
        if isinstance(cached, tuple) and len(cached) == 2 \
                and cached[0] == fmt:
            return cached[1]
    raw = fmt
    if not fmt:
        try:
            import settings_manager
            fmt = settings_manager.load_settings().get("export_image_format", "jpg")
        except Exception:
            fmt = "jpg"
    fmt = str(fmt).lower().lstrip(".")
    if fmt == "jpeg":
        fmt = "jpg"
    ext = "." + (fmt if fmt in ("jpg", "png", "webp") else "jpg")
    if isinstance(options, dict):
        try:
            options[_NATIVE_EXT_CACHE_KEY] = (raw, ext)
        except TypeError:
            pass
    return ext


def _write_image(dst, image):
    import cv2
    ext = os.path.splitext(dst)[1].lower()
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), 90]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    if not cv2.imwrite(dst, image, params):
        raise OSError(f"Failed to write exported image: {dst}")


def copy_export_image(src, dst):
    # EXIF orientation is baked into the exported pixels (annotation
    # coordinates are display-orientation), even for a same-extension
    # copy; formats.base.copy_image_as implements that policy.  The
    # import is lazy: formats imports this module (Datumaro bridge),
    # so a top-level import would cycle.
    from formats.base import copy_image_as, exif_orientation
    if exif_orientation(src) not in (0, 1):
        copy_image_as(src, dst)
        return
    src_ext = os.path.splitext(src)[1].lower()
    dst_ext = os.path.splitext(dst)[1].lower()
    if src_ext == dst_ext or (src_ext in (".jpg", ".jpeg") and dst_ext in (".jpg", ".jpeg")):
        shutil.copy2(src, dst)
        return
    import cv2
    image = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Failed to read source image for export conversion: {src}")
    _write_image(dst, image)


def note_missing_source_image(exporter, frame_info, reference=None):
    """Aggregate a missing-source-image warning (see formats.base)."""
    from formats.base import note_missing_source_image as _note
    _note(exporter, frame_info, reference)


def flush_missing_source_image_warnings(exporter, format_name,
                                        detail=None):
    from formats.base import flush_missing_source_image_warnings as _flush
    if detail is None:
        _flush(exporter, format_name)
    else:
        _flush(exporter, format_name, detail=detail)


# Worker-pool exporters (YOLO detect/seg/semantic/OBB) run per-frame
# work in other processes, so a missing/unreadable source image cannot
# call note_missing_source_image directly: the worker returns one of
# these sentinels and the exporter aggregates them into last_warnings
# instead of silently skipping the frame.  Any other worker exception
# likewise returns WORKER_ERROR_RESULT carrying the reason, never a
# bare None that the exporter would silently drop.
MISSING_SOURCE_RESULT = "__z2yy_missing_source__"
UNREADABLE_SOURCE_RESULT = "__z2yy_unreadable_source__"
WORKER_ERROR_RESULT = "__z2yy_worker_error__"


def _frame_ref(frame_info):
    if isinstance(frame_info, dict):
        return frame_info.get("frame_number"), frame_info.get("video_uuid")
    return None, None


def missing_source_result(frame_info):
    frame_number, video_uuid = _frame_ref(frame_info)
    return (MISSING_SOURCE_RESULT, frame_number, video_uuid)


def unreadable_source_result(frame_info):
    frame_number, video_uuid = _frame_ref(frame_info)
    return (UNREADABLE_SOURCE_RESULT, frame_number, video_uuid)


def worker_error_result(frame_info, exc):
    """Sentinel for a non-missing-source worker failure, with reason."""
    frame_number, video_uuid = _frame_ref(frame_info)
    reason = f"{type(exc).__name__}: {exc}".strip()
    if len(reason) > 300:
        reason = reason[:297] + "..."
    return (WORKER_ERROR_RESULT, frame_number, video_uuid, reason)


def _worker_skip_entries(exporter, attr):
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        warnings = exporter.last_warnings = []
    state = getattr(exporter, attr, None)
    if state is None or state[0] is not warnings:
        state = [warnings, []]
        setattr(exporter, attr, state)
    return state[1]


def note_worker_skip(exporter, result, seen) -> bool:
    """Aggregate a worker skip sentinel; True when result was one.

    ``seen`` dedupes augmented copies of the same source frame so the
    warning counts frames, not tasks.  Callers must still count every
    sentinel task for the processed-vs-tasks reconciliation in
    verify_worker_export, deduped or not.
    """
    if not (isinstance(result, tuple) and len(result) in (3, 4)
            and result[0] in (MISSING_SOURCE_RESULT,
                              UNREADABLE_SOURCE_RESULT,
                              WORKER_ERROR_RESULT)):
        return False
    kind, frame_number, video_uuid = result[:3]
    reason = str(result[3]) if len(result) == 4 else ""
    if kind == WORKER_ERROR_RESULT and len(result) != 4:
        return False
    key = (kind, video_uuid, frame_number, reason)
    if key in seen:
        return True
    seen.add(key)
    frame_info = {"frame_number": frame_number,
                  "video_uuid": video_uuid}
    if kind == MISSING_SOURCE_RESULT:
        note_missing_source_image(exporter, frame_info)
    else:
        attr = ("_unreadable_source_state"
                if kind == UNREADABLE_SOURCE_RESULT
                else "_worker_error_state")
        label = f"frame {frame_number}"
        if video_uuid:
            label += f" (video {str(video_uuid)[:8]})"
        if reason:
            label += f": {reason}"
        _worker_skip_entries(exporter, attr).append(label)
    return True


def flush_worker_skip_warnings(exporter, format_name):
    """Emit aggregated missing/unreadable-source/worker-error warnings."""
    from formats.base import flush_missing_source_image_warnings as _flush
    _flush(exporter, format_name,
           detail="no image or label was written (frame skipped)")
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        return
    for attr, template in (
            ("_unreadable_source_state",
             "Source image could not be read for {count} frame(s) "
             "during {format} export; no image or label was written "
             "(frame skipped) for: {shown}."),
            ("_worker_error_state",
             "Worker failed for {count} frame(s) during {format} "
             "export; those frames were skipped (output missing or "
             "incomplete) for: {shown}.")):
        state = getattr(exporter, attr, None)
        if state is None or state[0] is not warnings or not state[1]:
            continue
        entries = state[1]
        state[1] = []
        shown = "; ".join(entries[:5])
        if len(entries) > 5:
            shown += f"; and {len(entries) - 5} more"
        warnings.append(template.format(count=len(entries),
                                        format=format_name,
                                        shown=shown))


def verify_worker_export(exporter, format_name, total_tasks,
                         processed_count, skipped_count):
    """Reconcile worker results before writing any success marker.

    Every task must be accounted for as processed or as an aggregated
    skip (missing/unreadable/error sentinel); an unaccounted result
    (e.g. a bare None from a worker) is a bug and must fail loudly
    instead of silently dropping frames.  When tasks existed but none
    processed, raise before the caller writes data.yaml/classes.txt,
    so an all-failed export never looks successful.  An empty export
    (no tasks) keeps its previous behavior.
    """
    flush_worker_skip_warnings(exporter, format_name)
    if processed_count + skipped_count != total_tasks:
        raise RuntimeError(
            f"{format_name} export result count mismatch: "
            f"{processed_count} processed + {skipped_count} skipped "
            f"!= {total_tasks} task(s); frame(s) are unaccounted "
            f"for or double-counted.")
    if total_tasks > 0 and processed_count == 0:
        warnings = getattr(exporter, "last_warnings", None) or []
        suffix = f" ({'; '.join(warnings)})" if warnings else ""
        raise ValueError(
            f"{format_name} export failed: 0/{total_tasks} frame(s) "
            f"were processed.{suffix}")


def warn_class_folder_collisions(exporter, pairs, format_name):
    """Warn when distinct class names sanitize to the same folder.

    ``pairs`` is an iterable of (original, folder) for every folder
    actually created (class list, exported tags, composite names,
    reserved names such as _unlabeled).  Sanitizing is lossy
    ('a/b' and 'a_b' both become 'a_b'); when two distinct classes
    land in one folder they silently merge into a single class in
    the exported dataset.  Comparison is case-insensitive because
    the merge also happens on case-insensitive filesystems.
    """
    groups = {}
    for original, folder in pairs:
        entry = groups.setdefault(str(folder).casefold(),
                                  ([], []))
        if str(original) not in entry[0]:
            entry[0].append(str(original))
        if str(folder) not in entry[1]:
            entry[1].append(str(folder))
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        warnings = exporter.last_warnings = []
    for originals, folders in groups.values():
        if len(originals) > 1:
            shown = folders[0] if len(folders) == 1 else folders
            message = (
                f"Class labels {originals!r} all export to folder "
                f"{shown!r} during {format_name} export after "
                f"class-name sanitization; they are merged into a "
                f"single class in the exported dataset.")
            if message not in warnings:
                warnings.append(message)


def exported_frame_size(frame_info, image_path=None):
    """Metadata (width, height): display size when EXIF-rotated."""
    from formats.base import exported_image_size
    return exported_image_size(frame_info, image_path)


def write_export_image(dst, image):
    _write_image(dst, image)

class BaseExporter(ABC):
    key: str = ""
    display_name: str = ""
    annotation_types: List[str] = []

    @abstractmethod
    def export(self, export_dir: str, frames_data: list, class_list: list, **options) -> None:
        """
        :param export_dir: Directory where files should be written
        :param frames_data: List of dicts, e.g. [{"frame": 1, "image_path": "...", "annotations": AnnotationData}]
        :param class_list: List of class names, e.g. ["car", "person"]
        :param options: additional options like dataset split ratios, model version, etc.
        """
        pass

    def supports(self, annotation_type: str) -> bool:
        return annotation_type in self.annotation_types


def _temporal_chunk_frames(frames: list, val_ratio: float, test_ratio: float):
    """Splits a single sequence of frames chronologically."""
    if not frames:
        return [], [], []
    sorted_frames = sorted(frames, key=lambda x: (x.get("frame_number", 0) if isinstance(x, dict) else 0))
    total = len(sorted_frames)

    val_count = int(total * val_ratio)
    test_count = int(total * test_ratio)

    if val_ratio > 0 and val_count == 0 and total >= 2:
        val_count = 1
    if test_ratio > 0 and test_count == 0 and (total - val_count) >= 2:
        test_count = 1

    train_count = total - val_count - test_count
    if train_count <= 0 and total > 0:
        train_count = max(1, total - (val_count + test_count))
        while (train_count + val_count + test_count) > total:
            if test_count > 0:
                test_count -= 1
            elif val_count > 0:
                val_count -= 1
            else:
                break

    t_train = sorted_frames[:train_count]
    t_val = sorted_frames[train_count:train_count + val_count]
    t_test = sorted_frames[train_count + val_count:]
    return t_train, t_val, t_test


def partition_dataset_frames(frames_data: list, eval_percent: float, test_percent: float, split_strategy: str = "group_by_video"):
    """
    Partitions frames_data into (raw_train, raw_val, raw_test) based on split_strategy.
    - 'group_by_video': Prevents temporal leakage across splits.
      * If N >= required_splits: allocates entire videos to splits without split starvation.
      * If N < required_splits (e.g. 1 or 2 videos with 3 non-zero splits): applies contiguous
        chronological temporal chunking within each video to prevent leakage while ensuring every
        split receives its requested quota without starving.
    - 'random': Shuffles frames deterministically with seed=42.
    """
    import random
    from collections import defaultdict

    total_count = len(frames_data)
    if total_count == 0:
        return [], [], []

    val_ratio = max(0.0, float(eval_percent)) / 100.0
    test_ratio = max(0.0, float(test_percent)) / 100.0

    if val_ratio + test_ratio >= 1.0:
        val_ratio = 0.2
        test_ratio = 0.1

    if split_strategy == "group_by_video":
        video_groups = defaultdict(list)
        for f in frames_data:
            v_key = f.get("video_uuid", "default") if isinstance(f, dict) else "default"
            video_groups[v_key].append(f)

        num_videos = len(video_groups)
        needs_val = val_ratio > 0
        needs_test = test_ratio > 0
        required_splits = 1 + (1 if needs_val else 0) + (1 if needs_test else 0)

        # Case 1: Fewer videos than requested non-zero splits!
        # Partition each video chronologically so every split receives proportional frames with zero adjacent frame leakage.
        if num_videos < required_splits:
            raw_train, raw_val, raw_test = [], [], []
            for vk, v_frames in video_groups.items():
                tr, va, te = _temporal_chunk_frames(v_frames, val_ratio, test_ratio)
                raw_train.extend(tr)
                raw_val.extend(va)
                raw_test.extend(te)
            return raw_train, raw_val, raw_test

        # Case 2: Sufficient videos for whole-video assignment
        v_keys = list(video_groups.keys())
        v_keys.sort(key=lambda k: len(video_groups[k]), reverse=True)

        target_val = int(total_count * val_ratio)
        target_test = int(total_count * test_ratio)
        target_train = total_count - target_val - target_test

        val_videos = []
        test_videos = []
        train_videos = []

        # First guarantee train gets the primary video
        train_videos.append(v_keys[0])
        curr_train = len(video_groups[v_keys[0]])
        curr_val = 0
        curr_test = 0
        idx = 1

        # Guarantee val gets at least one video if requested
        if needs_val and idx < len(v_keys):
            val_videos.append(v_keys[idx])
            curr_val += len(video_groups[v_keys[idx]])
            idx += 1

        # Guarantee test gets at least one video if requested
        if needs_test and idx < len(v_keys):
            test_videos.append(v_keys[idx])
            curr_test += len(video_groups[v_keys[idx]])
            idx += 1

        # Allocate remaining videos to split with highest remaining deficit
        for vk in v_keys[idx:]:
            cnt = len(video_groups[vk])
            deficit_train = target_train - curr_train
            deficit_val = (target_val - curr_val) if needs_val else -999999
            deficit_test = (target_test - curr_test) if needs_test else -999999

            max_def = max(deficit_train, deficit_val, deficit_test)
            if max_def == deficit_val and curr_val < target_val * 1.5:
                val_videos.append(vk)
                curr_val += cnt
            elif max_def == deficit_test and curr_test < target_test * 1.5:
                test_videos.append(vk)
                curr_test += cnt
            else:
                train_videos.append(vk)
                curr_train += cnt

        raw_val = [f for vk in val_videos for f in video_groups[vk]]
        raw_test = [f for vk in test_videos for f in video_groups[vk]]
        raw_train = [f for vk in train_videos for f in video_groups[vk]]
        return raw_train, raw_val, raw_test

    # Random split fallback
    shuffled = list(frames_data)
    random.seed(42)
    random.shuffle(shuffled)
    val_count = int(total_count * val_ratio)
    test_count = int(total_count * test_ratio)

    raw_val = shuffled[:val_count]
    raw_test = shuffled[val_count:val_count + test_count]
    raw_train = shuffled[val_count + test_count:]
    return raw_train, raw_val, raw_test

