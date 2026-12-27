"""Frame decoding + packed chunk payloads for indexed videos.

Ported from CVAT's ``VideoReaderWithManifest`` (seek to the nearest key frame,
count forward) with two additions:

* the key frame also carries the packet byte offset, so chunk cache keys and
  telemetry are byte-offset aware;
* decoded frames are packed into a small binary chunk that the browser can
  consume in one request and cache as Blob URLs.
"""

from __future__ import annotations

import io
import json
import logging
import os
import struct
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

try:
    import av
except Exception:  # pragma: no cover
    av = None

from .manifest import VideoManifest, VideoIndexError

CHUNK_MAGIC = b"Z2YYCHK1"
CHUNK_HEADER_STRUCT = struct.Struct(">8sI")


def jpeg_quality(settings: Optional[Dict[str, Any]] = None) -> int:
    try:
        return int((settings or {}).get("video_jpeg_quality", 88))
    except Exception:
        return 88


def _rotate_frame(frame):
    try:
        rotation = getattr(frame, "rotation", 0) or 0
    except Exception:
        rotation = 0
    if not rotation:
        return frame
    image = frame.to_ndarray(format="bgr24")
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, rotation, 1.0)
    abs_cos = abs(matrix[0, 0])
    abs_sin = abs(matrix[0, 1])
    bound_w = int(height * abs_sin + width * abs_cos)
    bound_h = int(height * abs_cos + width * abs_sin)
    matrix[0, 2] += bound_w / 2.0 - center[0]
    matrix[1, 2] += bound_h / 2.0 - center[1]
    return cv2.warpAffine(image, matrix, (bound_w, bound_h))


def frame_to_jpeg(frame, quality: int = 88) -> Tuple[bytes, int, int]:
    rotated = _rotate_frame(frame)
    if isinstance(rotated, np.ndarray):
        image = rotated
    else:
        image = rotated.to_ndarray(format="bgr24")
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise VideoIndexError("JPEG encoding failed")
    return buffer.tobytes(), int(image.shape[1]), int(image.shape[0])


class ManifestFrameDecoder:
    """Decode arbitrary frame ranges using CVAT's key-frame seek strategy."""

    def __init__(self, video_path: str, manifest: VideoManifest):
        self.video_path = video_path
        self.manifest = manifest

    def decode_range(self, start_frame: int, count: int, quality: int = 88,
                     progress=None) -> List[Tuple[int, bytes, int, int]]:
        if av is None:
            raise VideoIndexError("PyAV (av) is required for indexed video mode")
        if count <= 0:
            return []
        start_frame = max(0, int(start_frame))
        end_frame = start_frame + int(count) - 1
        kf = self.manifest.nearest_keyframe(start_frame)
        decoded: List[Tuple[int, bytes, int, int]] = []
        current_number = int(kf["number"])

        with av.open(self.video_path, mode="r") as container:
            stream = container.streams.video[0]
            try:
                stream.thread_type = "AUTO"
            except Exception:
                pass
            try:
                container.seek(offset=int(kf["pts"]), stream=stream)
            except Exception as exc:
                logging.warning("[VideoIndex] Seek failed (%s), decoding from start: %s", kf, exc)
                container.seek(offset=0, stream=stream)
                current_number = 0
                kf = {"pts": 0, "number": 0}

            first_frame_seen = False
            for frame in container.decode(stream):
                pts = frame.pts if frame.pts is not None else 0
                if not first_frame_seen:
                    first_frame_seen = True
                    # Some demuxers seek slightly before the requested key frame.
                    if pts < int(kf["pts"]) and current_number == int(kf["number"]):
                        continue
                    if pts > int(kf["pts"]) and current_number == int(kf["number"]):
                        # Seek overshot the key frame.  Trust the decoded
                        # position rather than silently returning wrong frames.
                        logging.warning(
                            "[VideoIndex] Seek overshot keyframe %s (pts=%s); decoding from start",
                            kf, pts)
                        container.seek(offset=0, stream=stream)
                        current_number = 0
                        break
                if current_number > end_frame:
                    break
                if start_frame <= current_number <= end_frame:
                    data, w, h = frame_to_jpeg(frame, quality)
                    decoded.append((current_number, data, w, h))
                    if progress:
                        progress(current_number)
                current_number += 1
                if current_number > end_frame:
                    break

        # Fallback path after a seek overshoot: perform a clean sequential pass.
        if first_frame_seen and not decoded and start_frame > 0 and current_number == 0:
            with av.open(self.video_path, mode="r") as container:
                stream = container.streams.video[0]
                num = 0
                for frame in container.decode(stream):
                    if num > end_frame:
                        break
                    if num >= start_frame:
                        data, w, h = frame_to_jpeg(frame, quality)
                        decoded.append((num, data, w, h))
                    num += 1
        return decoded

    def decode_frames(self, frame_numbers: Iterable[int], quality: int = 88) -> Dict[int, bytes]:
        wants = sorted({int(n) for n in frame_numbers})
        result: Dict[int, bytes] = {}
        if not wants:
            return result
        # Decode contiguous groups to avoid repeated seeks.
        groups: List[List[int]] = []
        for n in wants:
            if groups and n == groups[-1][-1] + 1:
                groups[-1].append(n)
            else:
                groups.append([n])
        for group in groups:
            for number, data, _w, _h in self.decode_range(group[0], len(group), quality=quality):
                result[number] = data
        return result


def pack_chunk(video_uuid: str, chunk_index: int, chunk_size: int,
               frames: List[Tuple[int, bytes, int, int]],
               meta: Optional[Dict[str, Any]] = None) -> bytes:
    payload = bytearray()
    entries = []
    for frame_number, data, width, height in frames:
        entries.append({
            "frame": int(frame_number),
            "offset": len(payload),
            "size": len(data),
            "width": width,
            "height": height,
        })
        payload.extend(data)
    header = {
        "version": 1,
        "video_uuid": video_uuid,
        "chunk_index": int(chunk_index),
        "chunk_size": int(chunk_size),
        "start_frame": int(frames[0][0]) if frames else int(chunk_index) * int(chunk_size),
        "count": len(frames),
        "frames": entries,
        "meta": meta or {},
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return CHUNK_HEADER_STRUCT.pack(CHUNK_MAGIC, len(header_bytes)) + header_bytes + bytes(payload)


def unpack_chunk(data: bytes) -> Tuple[Dict[str, Any], List[bytes]]:
    if len(data) < CHUNK_HEADER_STRUCT.size:
        raise VideoIndexError("Truncated chunk payload")
    magic, header_len = CHUNK_HEADER_STRUCT.unpack(data[:CHUNK_HEADER_STRUCT.size])
    if magic != CHUNK_MAGIC:
        raise VideoIndexError("Invalid chunk magic")
    start = CHUNK_HEADER_STRUCT.size
    header = json.loads(data[start:start + header_len].decode("utf-8"))
    payload = data[start + header_len:]
    frames = []
    for entry in header.get("frames", []):
        frames.append(payload[entry["offset"]:entry["offset"] + entry["size"]])
    return header, frames


class MemoryChunkCache:
    """LRU byte-budget cache for packed chunks (hot chunk cache)."""

    def __init__(self, max_bytes: int = 256 * 1024 * 1024):
        self.max_bytes = max(0, int(max_bytes))
        self._items: "OrderedDict[Tuple[str, int], bytes]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: Tuple[str, int]) -> Optional[bytes]:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
            self.misses += 1
            return None

    def put(self, key: Tuple[str, int], value: bytes) -> None:
        if self.max_bytes <= 0:
            return
        size = len(value)
        if size > self.max_bytes:
            return
        with self._lock:
            if key in self._items:
                self._bytes -= len(self._items[key])
                del self._items[key]
            self._items[key] = value
            self._bytes += size
            while self._bytes > self.max_bytes and self._items:
                _old_key, old_value = self._items.popitem(last=False)
                self._bytes -= len(old_value)
                self.evictions += 1

    def invalidate_video(self, video_uuid: str) -> int:
        with self._lock:
            keys = [k for k in self._items if k[0] == video_uuid]
            for key in keys:
                self._bytes -= len(self._items.pop(key))
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "chunks": len(self._items),
                "bytes": self._bytes,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
                "evictions": self.evictions,
            }


class DiskChunkCache:
    """LRU disk cache keyed by video uuid + chunk index."""

    def __init__(self, root_dir: str, max_bytes: int = 4 * 1024 * 1024 * 1024):
        self.root_dir = root_dir
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def _safe_video_dir(self, video_uuid: str) -> str:
        import file_storage
        safe_uuid = file_storage.validate_safe_id(video_uuid, "video_uuid")
        return file_storage.safe_join(self.root_dir, safe_uuid)

    def _path(self, video_uuid: str, chunk_index: int, chunk_size: int = 16, quality: int = 88) -> str:
        import file_storage
        return file_storage.safe_join(
            self._safe_video_dir(video_uuid),
            f"chunk_{int(chunk_index):07d}_s{int(chunk_size)}_q{int(quality)}.z2c",
        )

    def get(self, video_uuid: str, chunk_index: int, *, chunk_size: int = 16, quality: int = 88) -> Optional[bytes]:
        path = self._path(video_uuid, chunk_index, chunk_size=chunk_size, quality=quality)
        try:
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    data = fh.read()
                if len(data) < len(CHUNK_MAGIC) or data[:len(CHUNK_MAGIC)] != CHUNK_MAGIC:
                    logging.warning("[VideoIndex] Corrupt chunk cache detected (%s); evicting.", path)
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                    with self._lock:
                        self.misses += 1
                    return None
                try:
                    os.utime(path, None)
                except OSError:
                    pass
                with self._lock:
                    self.hits += 1
                return data
        except OSError as exc:
            logging.warning("[VideoIndex] Disk cache read failed: %s", exc)
        with self._lock:
            self.misses += 1
        return None

    def put(self, video_uuid: str, chunk_index: int, data: bytes, *, chunk_size: int = 16, quality: int = 88) -> None:
        path = self._path(video_uuid, chunk_index, chunk_size=chunk_size, quality=quality)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except OSError as exc:
            logging.warning("[VideoIndex] Disk cache write failed: %s", exc)
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            return
        self._enforce_budget(exclude=path)

    def _enforce_budget(self, exclude: Optional[str] = None) -> None:
        if self.max_bytes <= 0:
            return
        with self._lock:
            entries = []
            total = 0
            for root, _dirs, files in os.walk(self.root_dir):
                for name in files:
                    if not name.endswith(".z2c"):
                        continue
                    path = os.path.join(root, name)
                    try:
                        stat = os.stat(path)
                    except OSError:
                        continue
                    total += stat.st_size
                    if path != exclude:
                        entries.append((stat.st_mtime, path, stat.st_size))
            if total <= self.max_bytes:
                return
            entries.sort()
            for _mtime, path, size in entries:
                if total <= self.max_bytes:
                    break
                try:
                    os.remove(path)
                    total -= size
                except OSError:
                    pass

    def invalidate_video(self, video_uuid: str) -> None:
        target = self._safe_video_dir(video_uuid)
        import shutil
        if os.path.isdir(target):
            shutil.rmtree(target, ignore_errors=True)

    def stats(self) -> Dict[str, Any]:
        total = 0
        count = 0
        if os.path.isdir(self.root_dir):
            for root, _dirs, files in os.walk(self.root_dir):
                for name in files:
                    if name.endswith(".z2c"):
                        count += 1
                        try:
                            total += os.path.getsize(os.path.join(root, name))
                        except OSError:
                            pass
        return {
            "chunks": count,
            "bytes": total,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
        }
