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
