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


def resolve_export_ext(options: Optional[Dict[str, Any]] = None) -> str:
    """Return the configured export image extension ('.jpg'/'.png'/'.webp').

    Delegates to exporters.base.export_image_extension (explicit option,
    then nested export_options, then the saved setting) via a lazy import so
    importing formats alone does not pull in the exporters package.  Falls
    back to parsing the options dict directly if exporters is unavailable.
    """
    try:
        from exporters.base import export_image_extension
        return export_image_extension(options)
    except Exception:
        fmt = None
        if isinstance(options, dict):
            fmt = options.get("export_image_format")
            if not fmt and isinstance(options.get("export_options"), dict):
                fmt = options["export_options"].get("export_image_format")
        fmt = str(fmt or "jpg").lower().lstrip(".")
        return "." + (fmt if fmt in ("jpg", "png", "webp") else "jpg")


def copy_image_as(src: str, dst: str) -> None:
    """Copy src to dst, transcoding when the extension implies another format.

    The destination extension is authoritative: a '.png' dst always holds
    real PNG bytes, never copied JPEG bytes under a PNG name.
    """
    try:
        from exporters.base import copy_export_image
    except Exception:
        copy_export_image = None
    if copy_export_image is not None:
        try:
            copy_export_image(src, dst)
            return
        except Exception:
            # copy_export_image transcodes via cv2; in an environment
            # without it, fall through to the Pillow path below instead of
            # failing an otherwise plain format conversion.
            if os.path.exists(dst):
                os.remove(dst)
    src_ext = os.path.splitext(src)[1].lower()
    dst_ext = os.path.splitext(dst)[1].lower()
    if src_ext == dst_ext or (src_ext in (".jpg", ".jpeg") and dst_ext in (".jpg", ".jpeg")):
        import shutil
        shutil.copy2(src, dst)
        return
    from PIL import Image
    with Image.open(src) as img:
        if dst_ext in (".jpg", ".jpeg") and img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(dst)


def warn_locked_image_format(exporter: Any, options: Optional[Dict[str, Any]],
                             locked_ext: str, format_name: str) -> None:
    """Record a warning when a spec-locked format ignores the image setting."""
    wanted = resolve_export_ext(options)
    if wanted != locked_ext:
        warnings = getattr(exporter, "last_warnings", None)
        if warnings is None:
            warnings = exporter.last_warnings = []
        warnings.append(
            f"{format_name} always exports images as {locked_ext} per its "
            f"specification; the export image format setting ({wanted}) was ignored."
        )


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
