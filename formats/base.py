"""Shared importer/exporter contracts for industrial annotation formats."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class ImportedObject:
    type: str
    label: str
    bbox: Optional[List[float]] = None
    points: List[List[float]] = field(default_factory=list)
    ellipse: Optional[Dict[str, float]] = None
    cuboid: Optional[Dict[str, Any]] = None
    keypoints: Optional[List[Dict[str, Any]]] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    z_order: int = 0
    occluded: bool = False
    outside: bool = False
    rotation: float = 0.0
    group: int = 0
    source: str = ""
    score: Optional[float] = None
    track_id: Optional[Any] = None
    holes: List[List[List[float]]] = field(default_factory=list)
    point_cloud: Optional[Dict[str, Any]] = None


@dataclass
class ImportedFrame:
    frame_number: int
    objects: List[ImportedObject] = field(default_factory=list)
    classifications: List[str] = field(default_factory=list)
    image_path: Optional[str] = None
    image_bytes: Optional[bytes] = None
    width: int = 0
    height: int = 0
    point_cloud_path: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ImportedSequence:
    name: str
    frames: List[ImportedFrame] = field(default_factory=list)
    video_path: Optional[str] = None
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    frame_base: int = 0
    annotation_type: str = "mixed"
    labels: List[str] = field(default_factory=list)


@dataclass
class ImportBundle:
    format_key: str
    sequences: List[ImportedSequence] = field(default_factory=list)
    classes: List[str] = field(default_factory=list)
    attribute_schemas: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExportOptions:
    export_dir: str = ""
    class_list: List[str] = field(default_factory=list)
    eval_percent: float = 0.0
    test_percent: float = 0.0
    split_strategy: str = "group_by_video"
    save_media: bool = True
    annotation_type: str = "detection"
    attribute_schemas: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)


def parse_bool_option(value: Any, default: bool = True) -> bool:
    """Parse a boolean option that may arrive as a string.

    JSON clients and stored dataset options can carry "false"/"0"/
    "no"/"off"; bool("false") is True, which silently turned
    labels-only exports back into media exports.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off", ""):
            return False
        return default
    return bool(value)


def resolve_save_media(options: Optional[Dict[str, Any]]) -> bool:
    """Effective save_media from top-level or nested export_options.

    The background task nests user options under export_options while
    exporters read a top-level save_media; accept both (top-level
    wins) and parse string booleans correctly.
    """
    options = options or {}
    if "save_media" in options and options.get("save_media") is not None:
        return parse_bool_option(options.get("save_media"), True)
    nested = options.get("export_options")
    if isinstance(nested, dict) and nested.get("save_media") is not None:
        return parse_bool_option(nested.get("save_media"), True)
    return True


def augmentation_enabled(options: Optional[Dict[str, Any]]) -> bool:
    """True when augmentation_options requests augmentation."""
    options = options or {}
    aug = options.get("augmentation_options")
    if not isinstance(aug, dict):
        nested = options.get("export_options")
        if isinstance(nested, dict):
            aug = nested.get("augmentation_options")
    if isinstance(aug, dict):
        return parse_bool_option(aug.get("enabled"), False)
    return parse_bool_option(aug, False) if aug is not None else False


def validate_save_media_options(options, format_name, media_is_label=False):
    """Resolve save_media and reject incompatible combinations early.

    Augmentation produces new images, so it cannot run labels-only.
    Media-is-label formats (class folders, plain image/video dumps)
    encode the label in the media layout itself, so save_media=False
    would silently produce an empty or label-free export; reject it
    instead of writing class_names.txt next to empty folders.
    """
    save_media = resolve_save_media(options)
    if not save_media and augmentation_enabled(options):
        raise ValueError(
            f"Augmentation requires save_media=True: augmented images "
            f"cannot be produced by a labels-only (save_media=False) "
            f"{format_name} export.")
    if not save_media and media_is_label:
        raise ValueError(
            f"{format_name} export does not support save_media=False: "
            f"the media layout itself carries the label, so a "
            f"labels-only export would contain no labels. "
            f"Use save_media=True or a label-file format.")
    return save_media


def warn_augmentation_ignored(exporter, options, format_name):
    """Warn when augmentation was requested from a format without it."""
    if augmentation_enabled(options):
        _append_warning(
            exporter,
            f"Augmentation was requested but {format_name} export does "
            f"not support augmentation; exported without augmentation.")


def resolve_frame_image_path(frame_info: Dict[str, Any], save_media: bool,
                             frame_number: Optional[int] = None) -> Optional[str]:
    """Source image path for one frame, honoring save_media.

    With save_media, indexed frames are materialized on demand
    (ensure).  Without it, this is a pure path lookup (peek): the
    reference name is available for labels-only output but no GOP
    frame is decoded into frames/ as a side effect.  An explicit
    image_path on the frame always wins and is never materialized.
    Returns None when the frame has neither image_path nor video_uuid.
    """
    image_path = frame_info.get("image_path")
    if image_path:
        return image_path
    video_uuid = frame_info.get("video_uuid")
    if not video_uuid:
        return None
    if frame_number is None:
        if frame_info.get("frame_number") is None:
            return None
        frame_number = int(frame_info["frame_number"])
    try:
        import file_storage
        if save_media:
            return file_storage.ensure_frame_image(video_uuid, int(frame_number))
        return file_storage.peek_frame_image(video_uuid, int(frame_number))
    except Exception:
        return None


def natural_key(value: str):
    import re
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(value))]


def guess_annotation_type(objects: Sequence[ImportedObject]) -> str:
    types = {o.type for o in objects}
    if not types:
        return "detection"
    if types <= {"bbox"}:
        return "detection"
    if types <= {"polygon"}:
        return "segmentation"
    if types <= {"keypoint"}:
        return "pose"
    if types <= {"obb"}:
        return "obb"
    return "mixed"


def is_multi_video(frames_data: Sequence[Dict[str, Any]]) -> bool:
    """Return True if frames_data spans more than one distinct video_uuid."""
    uuids = {str(f.get("video_uuid")) for f in frames_data if f.get("video_uuid")}
    return len(uuids) > 1


def unique_frame_stem(
    frame_info: Dict[str, Any],
    idx: int = 0,
    multi_video: bool = False,
    pad: int = 6,
    prefix: str = "frame_",
    frame_offset: int = 0,
) -> str:
    """Return a collision-free frame filename stem for single- or multi-video exports."""
    frame_number = int(frame_info.get("frame_number", idx)) + int(frame_offset)
    if multi_video and frame_info.get("video_uuid"):
        vid = str(frame_info["video_uuid"]).replace("/", "_").replace("\\", "_")[:8]
        return f"{vid}_{prefix}{frame_number:0{pad}d}"
    return f"{prefix}{frame_number:0{pad}d}"


def list_images(root: str, extensions: Optional[Sequence[str]] = None) -> List[str]:
    exts = tuple(extensions or (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"))
    result = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.lower().endswith(exts):
                result.append(os.path.join(dirpath, name))
    result.sort(key=lambda p: natural_key(os.path.relpath(p, root)))
    return result


def exif_orientation(path: Optional[str]) -> int:
    """EXIF orientation tag (274) of an image, 1 when absent/unreadable."""
    if not path or not os.path.exists(path):
        return 1
    try:
        from PIL import Image
        with Image.open(path) as img:
            value = img.getexif().get(274, 1)
        return int(value) if value else 1
    except Exception:
        return 1


def stored_and_display_image_size(
        path: Optional[str]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """((stored w, h), (display w, h)) for an image file.

    Display size applies the EXIF orientation (orientations 5-8 swap
    width/height).  Annotation coordinates in Z2YY are in display
    orientation (that is what the browser shows), and exported media
    is baked to display orientation by copy_image_as, so display size
    is the size export metadata must declare.
    """
    if not path or not os.path.exists(path):
        return (0, 0), (0, 0)
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as img:
            stored = (int(img.width), int(img.height))
            display_img = ImageOps.exif_transpose(img)
            display = (int(display_img.width), int(display_img.height))
        return stored, display
    except Exception:
        pass
    try:
        import cv2
        image = cv2.imread(path)
        if image is not None:
            size = (int(image.shape[1]), int(image.shape[0]))
            return size, size
    except Exception:
        pass
    return (0, 0), (0, 0)


def image_size(path: Optional[str]) -> Tuple[int, int]:
    """Display-orientation (width, height) of an image file."""
    return stored_and_display_image_size(path)[1]


def exported_image_size(frame_info: Dict[str, Any],
                        image_path: Optional[str] = None) -> Tuple[int, int]:
    """(width, height) to declare in export metadata for one frame.

    Normally the frame's recorded dimensions.  When the source image
    carries an EXIF orientation that swaps width/height, the exported
    image is baked to display orientation (copy_image_as), so the
    declared size must be the display size whether the recorded
    dimensions were stored- or display-orientation.  Missing recorded
    dimensions fall back to the source image's display size.
    """
    width = int(frame_info.get("width") or 0)
    height = int(frame_info.get("height") or 0)
    if image_path and os.path.exists(image_path):
        stored, display = stored_and_display_image_size(image_path)
        if display != (0, 0) and (display != stored or not width or not height):
            return display
    return width, height


def note_missing_source_image(exporter: Any, frame_info: Dict[str, Any],
                              reference: Optional[str] = None) -> None:
    """Record one frame whose source image is missing at export time.

    Callers write the annotation reference anyway (or, for Z2YY JSON,
    drop the image reference); either way it must not be silent.
    Entries are aggregated and turned into one summary warning by
    flush_missing_source_image_warnings, so a dataset with thousands
    of missing frames does not flood last_warnings.  The collector is
    keyed to the exporter's current last_warnings list, which every
    exporter resets at the start of export(), so stale entries from a
    previous export on a reused instance cannot leak into the next.
    """
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        warnings = exporter.last_warnings = []
    state = getattr(exporter, "_missing_source_state", None)
    if state is None or state[0] is not warnings:
        state = [warnings, []]
        exporter._missing_source_state = state
    label = f"frame {frame_info.get('frame_number', '?')}"
    if frame_info.get("video_uuid"):
        label += f" (video {str(frame_info['video_uuid'])[:8]})"
    if reference:
        label += f" -> {reference}"
    state[1].append(label)


def flush_missing_source_image_warnings(
        exporter: Any, format_name: str,
        detail: str = "annotation references were written but no image "
                      "was copied") -> None:
    """Append the aggregated missing-source-image warning, if any."""
    warnings = getattr(exporter, "last_warnings", None)
    state = getattr(exporter, "_missing_source_state", None)
    if warnings is None or state is None or state[0] is not warnings \
            or not state[1]:
        return
    entries = state[1]
    state[1] = []
    shown = "; ".join(entries[:5])
    if len(entries) > 5:
        shown += f"; and {len(entries) - 5} more"
    _append_warning(
        exporter,
        f"Source image missing for {len(entries)} frame(s) during "
        f"{format_name} export; {detail} for: {shown}.")


VALID_EXPORT_IMAGE_FORMATS = ("jpg", "png", "webp")
DEFAULT_EXPORT_IMAGE_FORMAT = "jpg"


def explicit_export_image_format(options: Optional[Dict[str, Any]] = None):
    """Return (raw, ext) for a user-explicitly-set export image format.

    ``raw`` is None when the caller did not explicitly set one (background
    passes None for "not explicit"; the saved setting then applies via
    resolve_export_ext but must not trigger ignored-setting warnings).
    ``ext`` is the normalized '.jpg'/'.png'/'.webp' or None when ``raw``
    was set to an unsupported value.
    """
    raw = None
    if isinstance(options, dict):
        raw = options.get("export_image_format")
        if raw is None and isinstance(options.get("export_options"), dict):
            raw = options["export_options"].get("export_image_format")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, None
    fmt = str(raw).strip().lower().lstrip(".")
    if fmt == "jpeg":
        fmt = "jpg"
    return raw, ("." + fmt if fmt in VALID_EXPORT_IMAGE_FORMATS else None)


def _settings_export_ext() -> str:
    """Saved export image format, lazily read; '.jpg' on any failure."""
    try:
        import settings_manager
        fmt = settings_manager.load_settings().get(
            "export_image_format", DEFAULT_EXPORT_IMAGE_FORMAT)
    except Exception:
        fmt = DEFAULT_EXPORT_IMAGE_FORMAT
    fmt = str(fmt or DEFAULT_EXPORT_IMAGE_FORMAT).strip().lower().lstrip(".")
    if fmt == "jpeg":
        fmt = "jpg"
    return "." + (fmt if fmt in VALID_EXPORT_IMAGE_FORMATS
                  else DEFAULT_EXPORT_IMAGE_FORMAT)


_RESOLVED_EXT_CACHE_KEY = "_z2yy_resolved_export_ext"


def resolve_export_ext(options: Optional[Dict[str, Any]] = None) -> str:
    """Return the configured export image extension ('.jpg'/'.png'/'.webp').

    A valid explicit option wins; otherwise (unset or unsupported) the
    saved setting is read lazily from settings_manager, falling back to
    '.jpg' if settings are unavailable.  Self-contained so the fallback
    path honors settings too instead of silently defaulting to jpg.

    The result is cached on the options dict itself: one export passes
    the same options object for every frame (and to the warning helper),
    so settings are read once per export and changing the saved setting
    mid-export cannot mix extensions within one output.  A fresh export
    builds fresh options (**options), so the cache does not leak across
    exports; changing the explicit format value invalidates it.
    """
    raw, ext = explicit_export_image_format(options)
    if isinstance(options, dict):
        cached = options.get(_RESOLVED_EXT_CACHE_KEY)
        if isinstance(cached, tuple) and len(cached) == 2 \
                and cached[0] == raw:
            return cached[1]
    resolved = ext or _settings_export_ext()
    if isinstance(options, dict):
        try:
            options[_RESOLVED_EXT_CACHE_KEY] = (raw, resolved)
        except TypeError:
            pass
    return resolved


def _append_warning(exporter: Any, message: str) -> None:
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        warnings = exporter.last_warnings = []
    if message not in warnings:
        warnings.append(message)


def note_export_loss(exporter: Any, format_name: str, reason: str,
                     obj_type: Optional[str] = None,
                     example: Optional[str] = None, count: int = 1,
                     examples: Optional[Sequence[str]] = None) -> None:
    """Record export degradation, aggregated by (format, reason, type).

    Exporters call this only when data is actually dropped or degraded.
    flush_export_loss_warnings turns each group into one warning with
    the total count and at most three examples, so 100 identical losses
    produce one line (the background status message only shows the
    first few warnings).  The collector is keyed to the exporter's
    current last_warnings list, which exporters reset per export, so a
    reused exporter cannot leak counts into the next export.
    """
    if exporter is None or count <= 0:
        return
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        warnings = exporter.last_warnings = []
    state = getattr(exporter, "_export_loss_state", None)
    if state is None or state[0] is not warnings:
        state = [warnings, {}]
        exporter._export_loss_state = state
    key = (str(format_name), str(reason),
           str(obj_type) if obj_type else None)
    entry = state[1].setdefault(key, [0, []])
    entry[0] += int(count)
    shown = list(examples or ([example] if example else []))
    for item in shown:
        text = str(item)
        if text and text not in entry[1] and len(entry[1]) < 3:
            entry[1].append(text)


def _collector(exporter: Any, attr: str) -> Dict[Any, Any]:
    """Per-export aggregation dict keyed to the current warnings list."""
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        warnings = exporter.last_warnings = []
    state = getattr(exporter, attr, None)
    if state is None or state[0] is not warnings:
        state = [warnings, {}]
        setattr(exporter, attr, state)
    return state[1]


def _flush_label_whitespace(exporter: Any,
                            format_name: Optional[str] = None) -> None:
    state = getattr(exporter, "_label_whitespace_state", None)
    warnings = getattr(exporter, "last_warnings", None)
    if state is None or state[0] is not warnings:
        return
    groups = state[1]
    keys = [k for k in groups
            if format_name is None or k[0] == str(format_name)]
    by_format: Dict[str, List[Tuple[str, str, int]]] = {}
    for key in keys:
        by_format.setdefault(key[0], []).append(
            (key[1], key[2], groups.pop(key)))
    for fmt, entries in by_format.items():
        shown = "; ".join(
            f"{original!r} -> {safe!r}" for original, safe, _ in entries[:5])
        if len(entries) > 5:
            shown += f"; and {len(entries) - 5} more label(s)"
        total = sum(count for _o, _s, count in entries)
        _append_warning(
            exporter,
            f"{len(entries)} class label(s) contain whitespace, which "
            f"{fmt} cannot represent; exported with underscores "
            f"({total} use(s)): {shown}.")


def _flush_clean_numeric(exporter: Any,
                         format_name: Optional[str] = None) -> None:
    state = getattr(exporter, "_clean_numeric_state", None)
    warnings = getattr(exporter, "last_warnings", None)
    if state is None or state[0] is not warnings:
        return
    groups = state[1]
    keys = [k for k in groups
            if format_name is None or k[0] == str(format_name)]
    by_format: Dict[str, List[Tuple[str, int]]] = {}
    for key in keys:
        by_format.setdefault(key[0], []).append((key[1], groups.pop(key)))
    for fmt, entries in by_format.items():
        shown = ", ".join(repr(name) for name, _ in entries[:5])
        if len(entries) > 5:
            shown += f", and {len(entries) - 5} more"
        where = f" during {fmt} export" if fmt else ""
        _append_warning(
            exporter,
            f"Non-finite numeric value(s) in attribute(s) {shown}"
            f"{where} were dropped or replaced with null in the "
            f"exported annotations.")


def flush_all_export_warnings(exporter: Any,
                              format_name: Optional[str] = None) -> None:
    """Flush every aggregated collector (loss, missing source, renames).

    Exporter wrappers call this in a finally block so an exception
    mid-export does not silently discard warnings collected so far.
    """
    flush_export_loss_warnings(exporter, format_name)
    flush_missing_source_image_warnings(
        exporter, format_name or getattr(exporter, "display_name", "")
        or getattr(exporter, "key", "") or "export")


def flush_export_loss_warnings(exporter: Any,
                               format_name: Optional[str] = None) -> None:
    """Append one aggregated warning per (reason, type) group."""
    _flush_label_whitespace(exporter, format_name)
    _flush_clean_numeric(exporter, format_name)
    warnings = getattr(exporter, "last_warnings", None)
    state = getattr(exporter, "_export_loss_state", None)
    if warnings is None or state is None or state[0] is not warnings:
        return
    groups = state[1]
    if format_name is None:
        state[1] = {}
        items = list(groups.items())
    else:
        items = [(k, v) for k, v in groups.items()
                 if k[0] == str(format_name)]
        for key, _value in items:
            groups.pop(key, None)
    for (fmt, reason, obj_type), (count, examples) in items:
        type_part = f" ({obj_type})" if obj_type else ""
        message = (f"{fmt} export: {reason}{type_part} "
                   f"for {count} item(s)")
        if examples:
            message += "; examples: " + "; ".join(examples)
        _append_warning(exporter, message + ".")


def export_loss_example(obj: Any = None, frame_number: Any = None,
                        detail: Optional[str] = None) -> str:
    """Short example label for an aggregated export-loss warning."""
    parts = []
    if obj is not None:
        if getattr(obj, "id", None) is not None:
            parts.append(f"id={obj.id}")
        if getattr(obj, "label", None):
            parts.append(f"label={obj.label!r}")
    if frame_number is not None:
        parts.append(f"frame={frame_number}")
    if detail:
        parts.append(str(detail))
    return ", ".join(parts) or "item"


def object_metadata_fields(obj: Any, preserved: Sequence[str] = ()) -> List[str]:
    """Non-default object fields a format may be unable to represent.

    Callers pass the fields the format does preserve; whatever remains
    is real metadata loss (defaults such as z_order=0, group=0 or
    source='manual' are not loss and stay silent).
    """
    keep = set(preserved)
    fields = []
    def present(name: str, value: bool) -> None:
        if value and name not in keep:
            fields.append(name)
    present("attributes", bool(getattr(obj, "attributes", None)))
    present("z_order", getattr(obj, "z_order", None) not in (None, 0))
    present("occluded", bool(getattr(obj, "occluded", False)))
    present("outside", bool(getattr(obj, "outside", False)))
    present("group", getattr(obj, "group", 0) not in (None, 0))
    source = getattr(obj, "source", "") or ""
    present("source", bool(source) and source != "manual")
    present("score", getattr(obj, "score", None) is not None)
    present("track_id", getattr(obj, "track_id", None) is not None)
    present("point_cloud", bool(getattr(obj, "point_cloud", None)))
    return fields


def note_object_metadata_loss(exporter: Any, format_name: str, obj: Any,
                              preserved: Sequence[str] = (),
                              frame_number: Any = None,
                              extra_fields: Sequence[str] = ()) -> None:
    """Aggregate all unrepresentable object metadata into one group.

    Metadata is P2: one summary line per format, however many fields
    or objects are involved; examples name the fields lost.
    """
    fields = object_metadata_fields(obj, preserved)
    for field in extra_fields:
        if field not in fields:
            fields.append(field)
    if fields:
        note_export_loss(
            exporter, format_name,
            "dropped metadata the format cannot represent",
            example=export_loss_example(
                obj, frame_number, "fields=" + ",".join(fields)))


def note_frame_metadata_loss(exporter: Any, format_name: str, ann: Any,
                             frame_number: Any = None,
                             preserved: Sequence[str] = ()) -> None:
    """Aggregate dropped frame classifications/attributes (P2 summary,
    except classifications, which callers note separately when the
    format has no tag concept at all)."""
    if ann is None:
        return
    keep = set(preserved)
    fields = []
    if getattr(ann, "classifications", None) \
            and "classifications" not in keep:
        fields.append("classifications")
    if getattr(ann, "frame_attributes", None) \
            and "frame_attributes" not in keep:
        fields.append("frame_attributes")
    if getattr(ann, "is_ambiguous", False) and "is_ambiguous" not in keep:
        fields.append("is_ambiguous")
    if fields:
        note_export_loss(
            exporter, format_name,
            "dropped metadata the format cannot represent",
            example=export_loss_example(
                None, frame_number, "fields=" + ",".join(fields)))


def space_delimited_label(label: Any) -> Tuple[str, bool]:
    """Label safe for a space-delimited format (KITTI, ImageNet TXT).

    Those formats split fields on whitespace and their importers take
    the first/last token as the class, so a class name containing
    spaces would corrupt every field after it (KITTI) or be truncated
    to its last word (ImageNet TXT).  Whitespace runs become single
    underscores -- the same convention the ImageNet synset importer
    already applies -- and the caller warns, since the rename is
    lossy.  Returns (safe_label, changed).
    """
    import re
    raw = str(label or "")
    safe = re.sub(r"\s+", "_", raw.strip())
    return safe, safe != raw


def warn_label_whitespace(exporter: Any, original: Any, safe: str,
                          format_name: str) -> None:
    """Record a whitespace label rename, aggregated per format.

    Called once per object/frame by some exporters; the collector
    turns any number of distinct labels into one warning line when
    flush_export_loss_warnings runs (exporter wrappers also flush
    on the exception path).
    """
    if exporter is None:
        return
    groups = _collector(exporter, "_label_whitespace_state")
    key = (str(format_name), str(original), str(safe))
    groups[key] = groups.get(key, 0) + 1


def warn_label_rename_collisions(exporter: Any, pairs: Any,
                                 format_name: str) -> None:
    """Warn when distinct labels rename to the same exported label.

    ``pairs`` is an iterable of (original, exported) label pairs.  A
    rename such as 'big ship' -> 'big_ship' is lossy on its own; when
    another class already is 'big_ship' the two classes silently merge
    into one in the exported dataset, which must be explicit.
    Grouping is case-insensitive: 'Cat' and 'cat' need no rename, yet
    their ImageNet class folders still merge on case-insensitive
    filesystems (and in case-insensitive tooling), so that pair must
    warn too -- mirroring warn_class_folder_collisions.
    """
    groups: Dict[str, Tuple[List[str], List[str]]] = {}
    for original, safe in pairs:
        entry = groups.setdefault(str(safe).casefold(), ([], []))
        if str(original) not in entry[0]:
            entry[0].append(str(original))
        if str(safe) not in entry[1]:
            entry[1].append(str(safe))
    collisions = [(originals, safes) for originals, safes in groups.values()
                  if len(originals) > 1]
    if collisions:
        shown_groups = "; ".join(
            f"{originals!r} -> "
            f"{(safes[0] if len(safes) == 1 else safes)!r}"
            for originals, safes in collisions[:5])
        if len(collisions) > 5:
            shown_groups += f"; and {len(collisions) - 5} more group(s)"
        _append_warning(
            exporter,
            f"{len(collisions)} group(s) of class labels all export "
            f"as the same label in {format_name} and are merged into "
            f"a single class in the exported dataset (comparison is "
            f"case-insensitive, as on case-insensitive filesystems): "
            f"{shown_groups}.")


def _warn_numeric_fallback(exporter: Any, field: str, default: Any,
                           format_name: Optional[str]) -> None:
    if exporter is None:
        return
    where = f" during {format_name} export" if format_name else ""
    _append_warning(
        exporter,
        f"Invalid or non-finite numeric value for '{field}'{where}; "
        f"exported as default {default!r}.")


def finite_float(value: Any, default: float, exporter: Any = None,
                 field: str = "value",
                 format_name: Optional[str] = None,
                 warn_default: Any = None) -> float:
    """Float(value) when finite, else ``default`` plus a deduped warning.

    Numeric attributes can carry inf/nan either as floats or as strings
    ('inf', '1e999') that survive upstream sanitizers; writing them out
    corrupts the exported file (MOT/KITTI tokens, JSON Infinity), and
    int(inf) crashes outright.  A missing value (None) is the caller's
    default case and stays silent; a present-but-invalid one warns
    once per field/format/default.
    """
    if value is None:
        return float(default)
    shown = default if warn_default is None else warn_default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        _warn_numeric_fallback(exporter, field, shown, format_name)
        return float(default)
    import math
    if not math.isfinite(number):
        _warn_numeric_fallback(exporter, field, shown, format_name)
        return float(default)
    return number


def finite_int(value: Any, default: int, exporter: Any = None,
               field: str = "value",
               format_name: Optional[str] = None) -> int:
    """Int(value) when finite, else ``default`` plus a deduped warning."""
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        _warn_numeric_fallback(exporter, field, default, format_name)
        return int(default)
    import math
    if not math.isfinite(number):
        _warn_numeric_fallback(exporter, field, default, format_name)
        return int(default)
    return int(number)


def clean_numeric_attributes(attrs: Optional[Dict[str, Any]],
                             exporter: Any = None,
                             format_name: Optional[str] = None
                             ) -> Dict[str, Any]:
    """Copy of an attribute dict without non-finite float values.

    Attribute values are free-form, but an inf/nan float serializes as
    the bare token ``inf`` in XML or invalid ``Infinity``/``NaN`` in
    JSON.  A top-level non-finite attribute is dropped; one nested in
    a list/tuple/dict (at any depth) is replaced with None so the
    container shape and positions survive, and a non-finite dict key
    drops its entry (it would serialize as an ``Infinity`` JSON key).
    Each affected attribute name warns once (deduped) instead of
    corrupting the whole file; text values such as the string 'inf'
    are legitimate and kept.  Containers are copied, never mutated,
    and a self-referential container is cut to None rather than
    recursing forever or emitting circular JSON.
    """
    import math

    def warn(name: Any) -> None:
        if exporter is None:
            return
        groups = _collector(exporter, "_clean_numeric_state")
        key = (str(format_name or ""), str(name))
        groups[key] = groups.get(key, 0) + 1

    def clean(value: Any, name: Any, path: frozenset) -> Any:
        if isinstance(value, float):
            if math.isfinite(value):
                return value
            warn(name)
            return None
        if isinstance(value, dict):
            if id(value) in path:
                warn(name)
                return None
            path = path | {id(value)}
            out: Dict[Any, Any] = {}
            for key, item in value.items():
                if isinstance(key, float) and not math.isfinite(key):
                    warn(name)
                    continue
                out[key] = clean(item, name, path)
            return out
        if isinstance(value, (list, tuple)):
            if id(value) in path:
                warn(name)
                return None
            path = path | {id(value)}
            items = [clean(item, name, path) for item in value]
            return items if isinstance(value, list) else tuple(items)
        return value

    cleaned: Dict[str, Any] = {}
    for name, value in (attrs or {}).items():
        if isinstance(name, float) and not math.isfinite(name):
            warn(name)
            continue
        if isinstance(value, float) and not math.isfinite(value):
            warn(name)
            continue
        cleaned[name] = clean(value, name, frozenset())
    return cleaned


def warn_invalid_image_format(exporter: Any, options: Optional[Dict[str, Any]],
                              media_copied: int = 0) -> None:
    """Warn (accurately) about an unsupported explicit image format.

    Only when images were actually copied: an empty export or
    save_media=False never had a format applied to anything.
    """
    if not media_copied:
        return
    raw, ext = explicit_export_image_format(options)
    if raw is not None and ext is None:
        _append_warning(
            exporter,
            f"Unsupported export image format {raw!r} was ignored; images "
            f"were exported as {resolve_export_ext(options)} "
            f"(supported: jpg, png, webp).")


def warn_locked_image_format(exporter: Any, options: Optional[Dict[str, Any]],
                             locked_ext: str, format_name: str,
                             media_copied: int = 0) -> None:
    """Warn when a spec-locked format overrides an explicit image format.

    Silent unless the user explicitly set a format for this export, it
    conflicts with the locked extension, and at least one image was
    actually copied (empty frames / save_media=False stay quiet).  The
    saved setting alone never warns: locked formats ignoring a global
    default is expected, not news.
    """
    if not media_copied:
        return
    raw, ext = explicit_export_image_format(options)
    if raw is None:
        return
    if ext is None:
        _append_warning(
            exporter,
            f"Unsupported export image format {raw!r} was ignored; "
            f"{format_name} always exports images as {locked_ext} per its "
            f"specification (supported: jpg, png, webp).")
    elif ext != locked_ext:
        _append_warning(
            exporter,
            f"{format_name} always exports images as {locked_ext} per its "
            f"specification; the explicitly requested export image format "
            f"({ext}) was ignored.")


def warn_datumaro_image_format(exporter: Any, options: Optional[Dict[str, Any]],
                               format_key: str, media_copied: int = 0) -> None:
    """Warn that a Datumaro format may not honor an explicit image format.

    Datumaro decides per format what image encoding it writes, and even
    an explicit .jpg (the default elsewhere) may be ignored by formats
    that write e.g. PNG.  Without a reliable per-format table, any
    explicit format with real media copied warns once, in uncertain
    terms, instead of silently assuming jpg was honored.
    """
    if not media_copied:
        return
    raw, ext = explicit_export_image_format(options)
    if raw is None:
        return
    if ext is None:
        _append_warning(
            exporter,
            f"Unsupported export image format {raw!r} was ignored; format "
            f"'{format_key}' is provided by Datumaro and may not write "
            f"images in the requested format; images keep whatever format "
            f"Datumaro writes for this format "
            f"(supported: jpg, png, webp).")
    else:
        _append_warning(
            exporter,
            f"Format '{format_key}' is provided by Datumaro and may not "
            f"honor the explicitly requested export image format ({ext}); "
            f"images may keep whatever format Datumaro writes for this "
            f"format instead.")


class UniqueNameAllocator:
    """Hands out collision-free (stem, filename) pairs within one export.

    Same-stem sources with different extensions (a.jpg + a.png exported
    as .jpg) or duplicate frame numbers would otherwise overwrite each
    other on disk and in the annotation references.  Later collisions get
    a ``_1``/``_2`` stem suffix; comparison is case-insensitive so the
    result is also safe on case-insensitive filesystems.
    """

    def __init__(self) -> None:
        self._used = set()        # casefolded filenames handed out
        self._used_stems = set()  # casefolded stems handed out
        # Next suffix to try per (kind, stem, ext) key.  The counter only
        # moves forward, so claiming the same stem N times is O(N) total
        # (amortized O(1) per claim) instead of rescanning _1.._N each
        # time.  A failed probe means that name was already handed out,
        # so total probes stay linear even when natural names like
        # "a_1.jpg" were claimed independently.
        self._counters: Dict[Tuple[str, str, str], int] = {}

    def _claim(self, stem: str, ext: str, unique_stem: bool) -> Tuple[str, str]:
        stem = str(stem) or "frame"
        ext = str(ext or "")
        key = ("stem" if unique_stem else "name",
               stem.casefold(), "" if unique_stem else ext.casefold())
        suffix = self._counters.get(key, 0)
        while True:
            candidate = stem if suffix == 0 else f"{stem}_{suffix}"
            filename_key = (candidate + ext).casefold()
            if filename_key not in self._used and not (
                    unique_stem
                    and candidate.casefold() in self._used_stems):
                break
            suffix += 1
        self._counters[key] = suffix + 1
        self._used.add(filename_key)
        self._used_stems.add(candidate.casefold())
        return candidate, candidate + ext

    def claim(self, stem: str, ext: str) -> Tuple[str, str]:
        """Claim a unique filename; same stem with another ext is allowed."""
        return self._claim(stem, ext, unique_stem=False)

    def claim_stem(self, stem: str, ext: str) -> Tuple[str, str]:
        """Claim a unique stem (case-insensitive), whatever the extension.

        For formats pairing files by stem (Supervisely img/<stem>.<ext>
        with ann/<stem>.json): a.jpg + a.png must not share stem "a" or
        the second ann/a.json overwrites the first.
        """
        return self._claim(stem, ext, unique_stem=True)


def frame_image_name(allocator: UniqueNameAllocator,
                     frame_info: Dict[str, Any], idx: int = 0,
                     multi_video: bool = False,
                     image_path: Optional[str] = None,
                     save_media: bool = True,
                     options: Optional[Dict[str, Any]] = None,
                     locked_ext: Optional[str] = None,
                     use_source_stem: bool = False,
                     unique_stem: bool = False,
                     pad: int = 6, prefix: str = "frame_") -> Tuple[str, str]:
    """Return the unique (stem, filename) reference for one frame's image.

    With save_media, the name carries the export (or locked) extension
    because the copied file is transcoded to it.  Without save_media
    nothing is copied, so the reference keeps the source filename and
    extension verbatim — renaming it to the export extension would point
    at a file the user does not have.  Locked formats keep their spec
    stem/extension pairing regardless (their reference is the stem).

    unique_stem additionally makes the stem itself unique (case-
    insensitive) across extensions, for stem-paired formats such as
    Supervisely where ann/<stem>.json must not collide for a.jpg/a.png
    even when save_media=False keeps both source extensions.
    """
    claim = allocator.claim_stem if unique_stem else allocator.claim
    if not save_media and locked_ext is None and image_path:
        stem, ext = os.path.splitext(os.path.basename(str(image_path)))
        if stem:
            return claim(stem, ext)
    if multi_video:
        stem = unique_frame_stem(frame_info, idx, multi_video=True,
                                 pad=pad, prefix=prefix)
    elif use_source_stem and image_path:
        stem = os.path.splitext(os.path.basename(str(image_path)))[0] \
            or unique_frame_stem(frame_info, idx, pad=pad, prefix=prefix)
    else:
        stem = unique_frame_stem(frame_info, idx, pad=pad, prefix=prefix)
    ext = locked_ext or resolve_export_ext(options)
    return claim(stem, ext)


def copy_image_as(src: str, dst: str) -> None:
    """Copy src to dst, transcoding when the extension implies another format.

    The destination extension is authoritative: a '.png' dst always holds
    real PNG bytes, never copied JPEG bytes under a PNG name.  The write
    goes to a temp file in the destination directory and is atomically
    replaced into place, so a failed transcode never deletes or truncates
    a pre-existing dst, and src == dst is a no-op instead of deleting
    the source.  The same file under a *different* extension (hardlink /
    symlink) is still transcoded, so dst bytes match its extension; the
    atomic replace breaks the link instead of modifying src.  A
    transcoded dst keeps a pre-existing dst's permissions, or gets
    0o666 & ~umask when newly created.

    EXIF orientation is always baked into the exported pixels, even
    for a same-extension copy: annotation coordinates are in display
    orientation, so the exported file must display correctly without
    relying on the viewer honoring the tag, and its pixel dimensions
    must match the display size declared in export metadata
    (exported_image_size).  Only images whose orientation tag is
    absent/1 are byte-copied; a rotated same-format image is
    re-encoded once.  src == dst remains a no-op (the file keeps its
    tag; display-size metadata still describes it correctly for
    EXIF-aware viewers).
    """
    src_abs = os.path.abspath(src)
    dst_abs = os.path.abspath(dst)
    if src_abs == dst_abs:
        return
    src_ext = os.path.splitext(src)[1].lower()
    dst_ext = os.path.splitext(dst)[1].lower()
    same_format = src_ext == dst_ext or (
        src_ext in (".jpg", ".jpeg") and dst_ext in (".jpg", ".jpeg"))
    dst_mode = None
    if os.path.exists(dst_abs):
        try:
            if same_format and os.path.samefile(src_abs, dst_abs) \
                    and exif_orientation(src_abs) in (0, 1):
                return
        except OSError:
            pass
        try:
            import stat
            dst_mode = stat.S_IMODE(os.stat(dst_abs).st_mode)
        except OSError:
            dst_mode = None
    dst_dir = os.path.dirname(dst_abs)
    os.makedirs(dst_dir, exist_ok=True)
    # Create the temp file with mode 0o666 so the kernel applies the
    # process umask (mkstemp would force 0o600, and reading the umask
    # back via os.umask is not thread-safe).
    import uuid
    tmp = None
    for _ in range(100):
        candidate = os.path.join(
            dst_dir, f".z2yy-export-{uuid.uuid4().hex}{dst_ext or '.tmp'}")
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                         0o666)
        except FileExistsError:
            continue
        os.close(fd)
        tmp = candidate
        break
    if tmp is None:
        raise OSError(f"Failed to create temp file in {dst_dir}")
    try:
        if same_format and exif_orientation(src_abs) in (0, 1):
            import shutil
            shutil.copy2(src_abs, tmp)
        else:
            _transcode_image(src_abs, tmp, dst_ext)
            if dst_mode is not None:
                try:
                    os.chmod(tmp, dst_mode)
                except OSError:
                    pass
        os.replace(tmp, dst_abs)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _transcode_image(src: str, dst: str, dst_ext: str) -> None:
    """Transcode src into dst (whose extension selects the format).

    EXIF orientation is baked into the pixels (the tag is not carried
    over), JPEG/WebP use quality 95/90, and 16-bit grayscale is kept
    as I;16 for PNG/TIFF instead of being clipped to 8 bits; formats
    that cannot hold 16 bits get a properly scaled (value/257) 8-bit
    image rather than PIL's clipping convert("L").
    """
    try:
        from PIL import Image, ImageOps
        with Image.open(src) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            save_kwargs: Dict[str, Any] = {}
            if dst_ext in (".jpg", ".jpeg"):
                save_kwargs["quality"] = 95
            elif dst_ext == ".webp":
                save_kwargs["quality"] = 90
            is_16bit = img.mode.startswith("I;16") or img.mode == "I"
            if is_16bit and dst_ext in (".png", ".tif", ".tiff"):
                if img.mode == "I;16L":
                    img = img.convert("I;16")
                # I;16 / I save to PNG/TIFF at full depth: keep as-is.
            elif is_16bit:
                img = img.convert("I").point(
                    lambda v: v / 257).convert("L")
            elif dst_ext in (".jpg", ".jpeg", ".bmp"):
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
            elif dst_ext in (".png", ".webp", ".tif", ".tiff"):
                # CMYK/YCbCr/LAB/P etc. cannot be stored as PNG/WebP
                # directly; normalize, preserving alpha when present.
                if img.mode == "P":
                    img = img.convert(
                        "RGBA" if "transparency" in img.info else "RGB")
                elif img.mode in ("LA", "PA"):
                    img = img.convert("RGBA")
                elif img.mode not in ("RGB", "RGBA", "L"):
                    img = img.convert(
                        "RGBA" if "A" in img.getbands() else "RGB")
            img.save(dst, **save_kwargs)
        return
    except Exception as pillow_exc:
        # Pillow could not read/write it; cv2 covers a few formats Pillow
        # does not.  If cv2 is unavailable or also fails, surface the
        # original Pillow error.
        try:
            import cv2
            image = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise OSError(f"Failed to read source image: {src}")
            params = []
            if dst_ext in (".jpg", ".jpeg"):
                params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            elif dst_ext == ".webp":
                params = [int(cv2.IMWRITE_WEBP_QUALITY), 90]
            if not cv2.imwrite(dst, image, params):
                raise OSError(f"Failed to write exported image: {dst}")
        except Exception:
            raise pillow_exc


class BaseImporter(ABC):
    key: str = ""
    display_name: str = ""
    extensions: List[str] = []
    directions: List[str] = ["import"]
    description: str = ""
    media: str = "both"  # images | video | both | pointcloud
    datumaro_key: Optional[str] = None

    def detect(self, path: str) -> float:
        if not path or not os.path.exists(path):
            return 0.0
        if os.path.isdir(path):
            return 0.25
        ext = os.path.splitext(path)[1].lower()
        return 0.9 if ext in self.extensions else 0.0

    @abstractmethod
    def parse(self, path: str, options: Optional[Dict[str, Any]] = None) -> ImportBundle:
        ...


class BaseFormatExporter(ABC):
    key: str = ""
    display_name: str = ""
    directions: List[str] = ["export"]
    description: str = ""
    media: str = "images"
    datumaro_key: Optional[str] = None
    # True when the media layout itself is the label (class folders,
    # plain media dumps): save_media=False is rejected up front.
    media_is_label: bool = False
    supports_augmentation: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        original = cls.__dict__.get("export")
        if original is None or getattr(original, "_z2yy_wrapped", False):
            return
        import functools

        @functools.wraps(original)
        def export(self, export_dir, frames_data, class_list, **options):
            # Reset first: a reused instance must never leak the
            # previous export's warnings into this one, including
            # when validation or the export itself raises.
            self.last_warnings = []
            for attr in ("_export_loss_state", "_missing_source_state",
                         "_label_whitespace_state", "_clean_numeric_state"):
                if attr in self.__dict__:
                    delattr(self, attr)
            format_name = self.display_name or self.key or "export"
            validate_save_media_options(
                options, format_name,
                media_is_label=bool(getattr(self, "media_is_label", False)))
            try:
                return original(self, export_dir, frames_data,
                                class_list, **options)
            finally:
                # Bodies reset last_warnings themselves, so the
                # augmentation-ignored warning is appended here or
                # it would be wiped.  Exception path included:
                # aggregated loss/missing/rename warnings collected
                # so far must surface.
                if not getattr(self, "supports_augmentation", False):
                    warn_augmentation_ignored(self, options, format_name)
                flush_all_export_warnings(self)

        export._z2yy_wrapped = True
        cls.export = export

    @abstractmethod
    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        ...
