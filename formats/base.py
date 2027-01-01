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


def image_size(path: Optional[str]) -> Tuple[int, int]:
    if not path or not os.path.exists(path):
        return 0, 0
    try:
        import cv2
        image = cv2.imread(path)
        if image is not None:
            return int(image.shape[1]), int(image.shape[0])
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(path) as img:
            return int(img.width), int(img.height)
    except Exception:
        return 0, 0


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


def resolve_export_ext(options: Optional[Dict[str, Any]] = None) -> str:
    """Return the configured export image extension ('.jpg'/'.png'/'.webp').

    A valid explicit option wins; otherwise (unset or unsupported) the
    saved setting is read lazily from settings_manager, falling back to
    '.jpg' if settings are unavailable.  Self-contained so the fallback
    path honors settings too instead of silently defaulting to jpg.
    """
    _raw, ext = explicit_export_image_format(options)
    if ext:
        return ext
    return _settings_export_ext()


def _append_warning(exporter: Any, message: str) -> None:
    warnings = getattr(exporter, "last_warnings", None)
    if warnings is None:
        warnings = exporter.last_warnings = []
    if message not in warnings:
        warnings.append(message)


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
    """Warn when a Datumaro format cannot honor an explicit image format.

    Only an explicit non-default format (or an unsupported one) with real
    media copied warns; the default/explicit-jpg case is noise.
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
            f"'{format_key}' is provided by Datumaro and keeps the image "
            f"format Datumaro writes for this format "
            f"(supported: jpg, png, webp).")
    elif ext != "." + DEFAULT_EXPORT_IMAGE_FORMAT:
        _append_warning(
            exporter,
            f"Format '{format_key}' is provided by Datumaro and does not "
            f"honor the explicitly requested export image format ({ext}); "
            f"images keep the format Datumaro writes for this format.")


class UniqueNameAllocator:
    """Hands out collision-free (stem, filename) pairs within one export.

    Same-stem sources with different extensions (a.jpg + a.png exported
    as .jpg) or duplicate frame numbers would otherwise overwrite each
    other on disk and in the annotation references.  Later collisions get
    a ``_1``/``_2`` stem suffix; comparison is case-insensitive so the
    result is also safe on case-insensitive filesystems.
    """

    def __init__(self) -> None:
        self._used = set()

    def claim(self, stem: str, ext: str) -> Tuple[str, str]:
        stem = str(stem) or "frame"
        ext = str(ext or "")
        candidate = stem
        suffix = 0
        while (candidate + ext).casefold() in self._used:
            suffix += 1
            candidate = f"{stem}_{suffix}"
        self._used.add((candidate + ext).casefold())
        return candidate, candidate + ext


def frame_image_name(allocator: UniqueNameAllocator,
                     frame_info: Dict[str, Any], idx: int = 0,
                     multi_video: bool = False,
                     image_path: Optional[str] = None,
                     save_media: bool = True,
                     options: Optional[Dict[str, Any]] = None,
                     locked_ext: Optional[str] = None,
                     use_source_stem: bool = False,
                     pad: int = 6, prefix: str = "frame_") -> Tuple[str, str]:
    """Return the unique (stem, filename) reference for one frame's image.

    With save_media, the name carries the export (or locked) extension
    because the copied file is transcoded to it.  Without save_media
    nothing is copied, so the reference keeps the source filename and
    extension verbatim — renaming it to the export extension would point
    at a file the user does not have.  Locked formats keep their spec
    stem/extension pairing regardless (their reference is the stem).
    """
    if not save_media and locked_ext is None and image_path:
        stem, ext = os.path.splitext(os.path.basename(str(image_path)))
        if stem:
            return allocator.claim(stem, ext)
    if multi_video:
        stem = unique_frame_stem(frame_info, idx, multi_video=True,
                                 pad=pad, prefix=prefix)
    elif use_source_stem and image_path:
        stem = os.path.splitext(os.path.basename(str(image_path)))[0] \
            or unique_frame_stem(frame_info, idx, pad=pad, prefix=prefix)
    else:
        stem = unique_frame_stem(frame_info, idx, pad=pad, prefix=prefix)
    ext = locked_ext or resolve_export_ext(options)
    return allocator.claim(stem, ext)


def copy_image_as(src: str, dst: str) -> None:
    """Copy src to dst, transcoding when the extension implies another format.

    The destination extension is authoritative: a '.png' dst always holds
    real PNG bytes, never copied JPEG bytes under a PNG name.  The write
    goes to a temp file in the destination directory and is atomically
    replaced into place, so a failed transcode never deletes or truncates
    a pre-existing dst, and src == dst is a no-op instead of deleting
    the source.
    """
    src_abs = os.path.abspath(src)
    dst_abs = os.path.abspath(dst)
    if src_abs == dst_abs:
        return
    if os.path.exists(dst_abs):
        try:
            if os.path.samefile(src_abs, dst_abs):
                return
        except OSError:
            pass
    dst_dir = os.path.dirname(dst_abs)
    os.makedirs(dst_dir, exist_ok=True)
    src_ext = os.path.splitext(src)[1].lower()
    dst_ext = os.path.splitext(dst)[1].lower()
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=dst_dir, prefix=".z2yy-export-",
                               suffix=dst_ext or ".tmp")
    os.close(fd)
    try:
        if src_ext == dst_ext or (src_ext in (".jpg", ".jpeg")
                                  and dst_ext in (".jpg", ".jpeg")):
            import shutil
            shutil.copy2(src_abs, tmp)
        else:
            _transcode_image(src_abs, tmp, dst_ext)
            try:
                os.chmod(tmp, 0o644)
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
    """Transcode src into dst (whose extension selects the format)."""
    try:
        from PIL import Image
        with Image.open(src) as img:
            img.load()
            if dst_ext in (".jpg", ".jpeg", ".bmp"):
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
            elif dst_ext in (".png", ".webp", ".tif", ".tiff"):
                # CMYK/YCbCr/LAB/P/I;16 etc. cannot be stored as PNG/WebP
                # directly; normalize, preserving alpha when present.
                if img.mode == "P":
                    img = img.convert(
                        "RGBA" if "transparency" in img.info else "RGB")
                elif img.mode in ("LA", "PA"):
                    img = img.convert("RGBA")
                elif img.mode not in ("RGB", "RGBA", "L"):
                    img = img.convert(
                        "RGBA" if "A" in img.getbands() else "RGB")
            img.save(dst)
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
            if not cv2.imwrite(dst, image):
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

    @abstractmethod
    def export(self, export_dir: str, frames_data: List[Dict[str, Any]],
               class_list: List[str], **options) -> None:
        ...
