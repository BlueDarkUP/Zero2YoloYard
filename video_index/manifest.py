"""CVAT-style video manifest / GOP index.

The manifest format follows CVAT's ``utils/dataset_manifest`` video manifest:
a JSONL header describing the video, followed by one JSON line per key frame
(``number``, ``pts``, and optionally ``pos``/``checksum``).  An ``index.json``
byte-offset table is written alongside it for random access, exactly like CVAT.

Z2YY adds a fast packet-level builder that only demuxes the container instead
of decoding every frame, which is what makes 100k-frame imports second-scale.
The manifest remains readable by CVAT's VideoManifestManager / VideoReader.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import tempfile
import time
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import av
except Exception:  # pragma: no cover - PyAV is an optional runtime dependency
    av = None

MANIFEST_VERSION = 1
MANIFEST_FILENAME = "manifest.jsonl"
INDEX_FILENAME = "index.json"
GOP_INDEX_FILENAME = "gop_index.json.gz"


class VideoIndexError(RuntimeError):
    pass


def _stream_time_base(stream) -> float:
    tb = stream.time_base
    if tb is None:
        return 1.0
    return float(tb)


def probe_video(video_path: str) -> Dict[str, Any]:
    """Return container/stream metadata without decoding frames."""
    if av is None:
        raise VideoIndexError("PyAV (av) is required for indexed video mode")
    with av.open(video_path, mode="r") as container:
        if not container.streams.video:
            raise VideoIndexError(f"No video stream found in {video_path}")
        stream = container.streams.video[0]
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        fps = 0.0
        for candidate in (stream.average_rate, stream.base_rate, stream.guessed_rate):
            if candidate:
                fps = float(candidate)
                break
        duration = 0.0
        if stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        elif container.duration:
            duration = float(container.duration / 1_000_000)
        codec = ""
        try:
            codec = stream.codec_context.name or ""
        except Exception:
            codec = str(getattr(stream.codec_context, "codec", "") or "")
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "duration_sec": duration,
            "codec": codec,
            "frame_count_hint": int(stream.frames or 0),
            "size_bytes": os.path.getsize(video_path) if os.path.exists(video_path) else 0,
        }


def build_manifest(video_path: str, index_dir: str, *, builder: str = "cvat-fast",
                   force: bool = False) -> Dict[str, Any]:
    """Build a CVAT-compatible video manifest using packet demuxing.

    Frame numbers are derived from the *cumulative count of decoded video
    packets*.  This is exact even for B-frame reordering because every packet
    becomes exactly one frame.  Only key frame PTS/byte offsets are stored, so
    seeking to frame N means: open the nearest key frame <= N and decode
    forward.
    """
    if av is None:
        raise VideoIndexError("PyAV (av) is required for indexed video mode")
    if not os.path.exists(video_path):
        raise VideoIndexError(f"Video file not found: {video_path}")
    os.makedirs(index_dir, exist_ok=True)
    started = time.time()
    meta = probe_video(video_path)

    keyframes: List[Dict[str, Any]] = []
    frame_count = 0
    with av.open(video_path, mode="r") as container:
        stream = container.streams.video[0]
        try:
            stream.thread_type = "NONE"
        except Exception:
            pass
        time_base = _stream_time_base(stream)
        for packet in container.demux(stream):
            if packet.size == 0 or packet.pts is None:
                continue
            if packet.is_keyframe:
                keyframes.append({
                    "number": frame_count,
                    "pts": int(packet.pts),
                    "time": round(float(packet.pts) * time_base, 6),
                    "pos": int(packet.pos) if packet.pos is not None else -1,
                })
            frame_count += 1

    if frame_count <= 0:
        raise VideoIndexError("Could not enumerate any video packets")
    if not keyframes:
        # Some codecs/containers do not flag IDR packets.  Start from 0 and let
        # the decoder seek to the beginning for every chunk.
        keyframes = [{"number": 0, "pts": 0, "time": 0.0, "pos": 0}]
    if keyframes[0]["number"] != 0:
        keyframes.insert(0, {"number": 0, "pts": 0, "time": 0.0, "pos": 0})

    # Keep only the first key frame per frame number and make the list strictly
    # increasing, as CVAT's VideoReaderWithManifest bisects on it.
    deduped: List[Dict[str, Any]] = []
    for kf in keyframes:
        if deduped and kf["number"] <= deduped[-1]["number"]:
            continue
        deduped.append(kf)
    keyframes = deduped

    manifest_path = os.path.join(index_dir, MANIFEST_FILENAME)
    index_path = os.path.join(index_dir, INDEX_FILENAME)
    gop_index_path = os.path.join(index_dir, GOP_INDEX_FILENAME)

    header = {
        "version": MANIFEST_VERSION,
        "type": "video",
        "properties": {
            "name": os.path.basename(video_path),
            "resolution": [meta["width"], meta["height"]],
            "length": frame_count,
            "chapters": [],
            "fps": meta["fps"],
            "duration": meta["duration_sec"],
            "codec": meta["codec"],
            "builder": builder,
        },
    }

    # Write atomically so concurrent readers never observe a half manifest.
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="manifest_", suffix=".jsonl", dir=index_dir)
    offsets: Dict[int, int] = {}
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"version": MANIFEST_VERSION}, separators=(",", ":")) + "\n")
            fh.write(json.dumps({"type": "video"}, separators=(",", ":")) + "\n")
            fh.write(json.dumps({"properties": header["properties"]}, separators=(",", ":")) + "\n")
            for idx, kf in enumerate(keyframes):
                line = json.dumps({
                    "number": kf["number"],
                    "pts": kf["pts"],
                    "pos": kf["pos"],
                    "time": kf["time"],
                }, separators=(",", ":"))
                offsets[idx] = fh.tell()
                fh.write(line + "\n")
        os.replace(tmp_path, manifest_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(offsets, fh, separators=(",", ":"))

    gop_payload = {
        "version": 1,
        "video_path": os.path.abspath(video_path),
        "width": meta["width"],
        "height": meta["height"],
        "fps": meta["fps"],
        "duration_sec": meta["duration_sec"],
        "codec": meta["codec"],
        "frame_count": frame_count,
        "keyframe_count": len(keyframes),
        "keyframes": keyframes,
        "builder": builder,
        "built_at": int(time.time() * 1000),
        "build_seconds": round(time.time() - started, 3),
        "size_bytes": meta["size_bytes"],
    }
    with gzip.open(gop_index_path, "wt", encoding="utf-8") as fh:
        json.dump(gop_payload, fh, separators=(",", ":"))

    result = dict(gop_payload)
    result.update({
        "manifest_path": manifest_path,
        "index_path": index_path,
        "gop_index_path": gop_index_path,
        "properties": header["properties"],
    })
    logging.info(
        "[VideoIndex] Built GOP manifest for %s: %d frames, %d keyframes in %.2fs",
        os.path.basename(video_path), frame_count, len(keyframes), result["build_seconds"]
    )
    return result


@dataclass
class VideoManifest:
    manifest_path: str
    index_path: str
    properties: Dict[str, Any]
    keyframes: List[Dict[str, Any]] = field(default_factory=list)
    gop_index_path: Optional[str] = None

    @property
    def frame_count(self) -> int:
        return int(self.properties.get("length") or 0)

    @property
    def width(self) -> int:
        res = self.properties.get("resolution") or [0, 0]
        return int(res[0] or 0)

    @property
    def height(self) -> int:
        res = self.properties.get("resolution") or [0, 0]
        return int(res[1] or 0)

    @property
    def fps(self) -> float:
        return float(self.properties.get("fps") or 0.0)

    def nearest_keyframe_index(self, frame_number: int) -> int:
        """Index of the last key frame whose number is <= frame_number."""
        if not self.keyframes:
            return 0
        numbers = [kf["number"] for kf in self.keyframes]
        pos = bisect_right(numbers, int(frame_number)) - 1
        return max(0, pos)

    def nearest_keyframe(self, frame_number: int) -> Dict[str, Any]:
        if not self.keyframes:
            raise VideoIndexError("Manifest contains no keyframes.")
        return self.keyframes[self.nearest_keyframe_index(frame_number)]

    def keyframe_for_chunk(self, chunk_index: int, chunk_size: int) -> Dict[str, Any]:
        start_frame = int(chunk_index) * int(chunk_size)
        return self.nearest_keyframe(start_frame)

    @classmethod
    def load(cls, index_dir: str, *, use_gop_cache: bool = True) -> "VideoManifest":
        manifest_path = os.path.join(index_dir, MANIFEST_FILENAME)
        index_path = os.path.join(index_dir, INDEX_FILENAME)
        gop_index_path = os.path.join(index_dir, GOP_INDEX_FILENAME)
        if not os.path.exists(manifest_path):
            raise VideoIndexError(f"Manifest not found: {manifest_path}")

        if use_gop_cache and os.path.exists(gop_index_path):
            try:
                with gzip.open(gop_index_path, "rt", encoding="utf-8") as fh:
                    data = json.load(fh)
                props = {
                    "name": os.path.basename(data.get("video_path", "")),
                    "resolution": [data.get("width", 0), data.get("height", 0)],
                    "length": data.get("frame_count", 0),
                    "fps": data.get("fps", 0.0),
                    "duration": data.get("duration_sec", 0.0),
                    "codec": data.get("codec", ""),
                    "chapters": [],
                }
                return cls(
                    manifest_path=manifest_path,
                    index_path=index_path,
                    properties=props,
                    keyframes=data.get("keyframes", []),
                    gop_index_path=gop_index_path,
                )
            except Exception as exc:
                logging.warning("[VideoIndex] Failed to read fast GOP cache %s: %s", gop_index_path, exc)

        with open(manifest_path, "r", encoding="utf-8") as fh:
            lines = [ln for ln in fh if ln.strip()]
        if len(lines) < 3:
            raise VideoIndexError(f"Malformed manifest: {manifest_path}")
        properties = json.loads(lines[2]).get("properties", {})
        keyframes = []
        for line in lines[3:]:
            item = json.loads(line)
            if "number" in item and "pts" in item:
                item.setdefault("pos", -1)
                item.setdefault("time", 0.0)
                keyframes.append(item)
        return cls(manifest_path=manifest_path, index_path=index_path,
                   properties=properties, keyframes=keyframes,
                   gop_index_path=gop_index_path if os.path.exists(gop_index_path) else None)

    def summary(self) -> Dict[str, Any]:
        kfs = self.keyframes
        gop_sizes = []
        for i, kf in enumerate(kfs):
            end = kfs[i + 1]["number"] if i + 1 < len(kfs) else self.frame_count
            gop_sizes.append(max(0, end - kf["number"]))
        return {
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "keyframe_count": len(kfs),
            "keyframes": kfs[:5000],
            "gop_size_avg": round(sum(gop_sizes) / len(gop_sizes), 2) if gop_sizes else 0,
            "gop_size_max": max(gop_sizes) if gop_sizes else 0,
            "duration_sec": self.properties.get("duration", 0.0),
            "codec": self.properties.get("codec", ""),
            "manifest_path": self.manifest_path,
            "gop_index_path": self.gop_index_path,
        }
