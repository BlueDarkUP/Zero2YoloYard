"""High-level indexed-video service: manifest build, chunk decode, hot caches."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import config

from .decoder import (
    DiskChunkCache,
    ManifestFrameDecoder,
    MemoryChunkCache,
    pack_chunk,
    unpack_chunk,
)
from .manifest import (
    VideoIndexError,
    VideoManifest,
    build_manifest,
    probe_video,
)


def _load_settings() -> Dict[str, Any]:
    try:
        import settings_manager
        return settings_manager.load_settings() or {}
    except Exception:
        return {}


class VideoIndexService:
    def __init__(self):
        self._manifest_lock = threading.RLock()
        self._manifests: Dict[str, VideoManifest] = {}
        self._video_locks: Dict[str, threading.RLock] = {}
        self._chunk_locks: Dict[Tuple[str, int], threading.Lock] = {}
        # Bumped on every invalidate/rebuild: a manifest/chunk load
        # that started before a source swap must not write its stale
        # result back into the caches afterwards.
        self._generations: Dict[str, int] = {}
        settings = _load_settings()
        mem_bytes = int(float(settings.get("video_chunk_cache_mb", 256)) * 1024 * 1024)
        disk_bytes = int(float(settings.get("video_disk_cache_mb", 4096)) * 1024 * 1024)
        self.memory = MemoryChunkCache(mem_bytes)
        self.disk = DiskChunkCache(os.path.join(config.STORAGE_DIR, "video_cache"), disk_bytes)
        self.decode_count = 0
        self.decode_seconds = 0.0
        self.last_decode_ms = 0.0

    # ---------- paths ----------
    def index_dir(self, video_uuid: str) -> str:
        import file_storage
        safe_uuid = file_storage.validate_safe_id(video_uuid, "video_uuid")
        return file_storage.safe_join(os.path.join(config.STORAGE_DIR, "video_index"), safe_uuid)

    def default_video_path(self, video_uuid: str) -> str:
        import file_storage
        return file_storage.get_video_path(video_uuid)

    def video_lock(self, video_uuid: str) -> threading.RLock:
        """Per-video lock serializing source swaps against decoding.

        Rebuild, overwrite restore, ensure/materialize decoding all
        take this same RLock, so a frame can never be decoded from a
        half-replaced video/index and a just-invalidated derived
        frame can never be resurrected by a racing ensure.  RLock:
        nested materialize -> get_frame_jpeg on one thread is fine.
        The lock object is never dropped (see invalidate), otherwise
        two holders could end up with different locks for one video.
        """
        with self._manifest_lock:
            if video_uuid not in self._video_locks:
                self._video_locks[video_uuid] = threading.RLock()
            return self._video_locks[video_uuid]

    def _video_lock(self, video_uuid: str) -> threading.RLock:
        return self.video_lock(video_uuid)

    def _chunk_lock(self, video_uuid: str, chunk_index: int) -> threading.Lock:
        key = (video_uuid, int(chunk_index))
        with self._manifest_lock:
            if key not in self._chunk_locks:
                self._chunk_locks[key] = threading.Lock()
            return self._chunk_locks[key]

    def chunk_size(self, video_uuid: str) -> int:
        try:
            import database
            video = database.get_video_entity(video_uuid)
            if video and video.get("chunk_size"):
                return max(1, int(video["chunk_size"]))
        except Exception:
            pass
        try:
            return max(1, int(_load_settings().get("video_chunk_size", 16)))
        except Exception:
            return 16

    # ---------- manifest lifecycle ----------
    def build_index(self, video_uuid: str, video_path: Optional[str] = None,
                    *, force: bool = False, builder: str = "cvat-fast") -> Dict[str, Any]:
        import database
        video_path = video_path or self.default_video_path(video_uuid)
        index_dir = self.index_dir(video_uuid)
        lock = self._video_lock(video_uuid)
        with lock:
            if not force:
                existing = self._try_load(video_uuid)
                if existing is not None and existing.frame_count > 0:
                    return existing.summary()
            database.set_video_index_status(video_uuid, "BUILDING")
            try:
                result = build_manifest(video_path, index_dir, builder=builder, force=force)
                frame_count = int(result["frame_count"])
                keyframes = result.get("keyframes", [])
                database.upsert_video_index(
                    video_uuid,
                    manifest_path=result["manifest_path"],
                    index_path=result["index_path"],
                    frame_count=frame_count,
                    keyframe_count=len(keyframes),
                    duration_sec=result.get("duration_sec"),
                    width=result.get("width"),
                    height=result.get("height"),
                    fps=result.get("fps"),
                    codec=result.get("codec"),
                    size_bytes=result.get("size_bytes"),
                    builder=builder,
                    status="READY",
                )
                with database.engine.begin() as conn:
                    from sqlalchemy import text
                    conn.execute(
                        text("""UPDATE videos SET width=:w, height=:h, fps=:fps,
                                frame_count=:fc, storage_mode='video', index_status='READY',
                                indexed_at_ms=:t, status='READY', status_message=''
                                WHERE video_uuid=:u"""),
                        {"w": result.get("width"), "h": result.get("height"),
                         "fps": result.get("fps"), "fc": frame_count,
                         "t": int(time.time() * 1000), "u": video_uuid}
                    )
                self.memory.invalidate_video(video_uuid)
                self.disk.invalidate_video(video_uuid)
                self._manifests.pop(video_uuid, None)
                self._bump_generation(video_uuid)
                # Derived frames from the previous index/video are
                # stale the moment the new index lands.  Delete the
                # in-range derived JPEGs (appended imported frames at
                # or beyond frame_count are source media and stay) so
                # no reader can serve old pixels; the mtime freshness
                # check in ensure_frame_image covers any file that
                # could not be removed.  Still under the video lock.
                try:
                    self._delete_derived_frames(video_uuid, frame_count)
                    database.recount_extracted_frame_count(video_uuid)
                except Exception as exc:
                    # Index itself succeeded; stale files are still
                    # caught by the ensure freshness check.
                    logging.warning(
                        "[VideoIndex] Derived-frame invalidation after "
                        "rebuild failed for %s: %s", video_uuid, exc)
                return result
            except Exception as exc:
                database.set_video_index_status(video_uuid, "FAILED")
                database.upsert_video_index(video_uuid, status="FAILED", error=str(exc), builder=builder)
                database.update_video_status(video_uuid, "FAILED", f"Video index failed: {exc}")
                logging.error("[VideoIndex] Failed to build index for %s: %s", video_uuid, exc)
                raise

    def _try_load(self, video_uuid: str) -> Optional[VideoManifest]:
        index_dir = self.index_dir(video_uuid)
        try:
            if os.path.exists(os.path.join(index_dir, "manifest.jsonl")):
                return VideoManifest.load(index_dir)
        except Exception as exc:
            logging.warning("[VideoIndex] Failed loading manifest for %s: %s", video_uuid, exc)
        return None

    def _generation(self, video_uuid: str) -> int:
        with self._manifest_lock:
            return self._generations.get(video_uuid, 0)

    def _bump_generation(self, video_uuid: str) -> int:
        with self._manifest_lock:
            self._generations[video_uuid] = \
                self._generations.get(video_uuid, 0) + 1
            return self._generations[video_uuid]

    def get_manifest(self, video_uuid: str, *, auto_build: bool = True) -> VideoManifest:
        # Hold the per-video lock for load/build + cache write-back so
        # a restore/rebuild source swap cannot interleave; the
        # generation re-check covers an invalidate() that does not
        # take the video lock.
        with self.video_lock(video_uuid):
            with self._manifest_lock:
                cached = self._manifests.get(video_uuid)
                if cached is not None:
                    return cached
                generation = self._generations.get(video_uuid, 0)
            manifest = self._try_load(video_uuid)
            if manifest is None:
                if not auto_build:
                    raise VideoIndexError(f"No GOP index available for video {video_uuid}")
                self.build_index(video_uuid)
                manifest = self._try_load(video_uuid)
                with self._manifest_lock:
                    generation = self._generations.get(video_uuid, 0)
            if manifest is None:
                raise VideoIndexError(f"Could not load GOP index for video {video_uuid}")
            with self._manifest_lock:
                if self._generations.get(video_uuid, 0) == generation:
                    self._manifests[video_uuid] = manifest
                else:
                    # Source swapped while loading: do not cache the
                    # stale manifest; reload under the lock.
                    self._manifests.pop(video_uuid, None)
                    fresh = self._try_load(video_uuid)
                    if fresh is not None:
                        manifest = fresh
                        self._manifests[video_uuid] = manifest
            return manifest

    def _delete_derived_frames(self, video_uuid: str, frame_count: int) -> int:
        """Remove derived frame_* image files (any extension) below frame_count."""
        import file_storage
        frame_dir = file_storage.get_frame_dir(video_uuid)
        if not os.path.isdir(frame_dir):
            return 0
        removed = 0
        for name in os.listdir(frame_dir):
            match = file_storage.FRAME_FILE_RE.match(name)
            if not match:
                continue
            if int(match.group(1)) >= int(frame_count):
                continue  # appended imported frame, not derived cache
            try:
                os.remove(os.path.join(frame_dir, name))
                removed += 1
            except OSError as exc:
                logging.warning(
                    "[VideoIndex] Could not delete stale derived frame %s/%s: %s",
                    video_uuid, name, exc)
        return removed

    def invalidate(self, video_uuid: str) -> None:
        with self._manifest_lock:
            self._manifests.pop(video_uuid, None)
            self._generations[video_uuid] = \
                self._generations.get(video_uuid, 0) + 1
            # Deliberately keep _video_locks[video_uuid]: dropping it
            # would hand the next caller a different lock object than
            # a current holder (e.g. restore) is using.
        self.memory.invalidate_video(video_uuid)
        self.disk.invalidate_video(video_uuid)

    def delete_index(self, video_uuid: str) -> None:
        self.invalidate(video_uuid)
        import shutil
        shutil.rmtree(self.index_dir(video_uuid), ignore_errors=True)
        try:
            import database
            database.delete_video_index(video_uuid)
        except Exception:
            pass

    # ---------- decoding ----------
    def chunk_count(self, video_uuid: str) -> int:
        manifest = self.get_manifest(video_uuid)
        size = self.chunk_size(video_uuid)
        return (manifest.frame_count + size - 1) // size

    def get_chunk_bytes(self, video_uuid: str, chunk_index: int,
                        *, allow_disk: bool = True) -> bytes:
        # Whole decode + cache backfill under the per-video lock: a
        # chunk decoded from the old source must never be written
        # into memory/disk caches after a restore/rebuild swapped
        # the source and invalidated them.
        with self.video_lock(video_uuid):
            return self._get_chunk_bytes_locked(
                video_uuid, chunk_index, allow_disk=allow_disk)

    def _get_chunk_bytes_locked(self, video_uuid: str, chunk_index: int,
                                *, allow_disk: bool = True) -> bytes:
        manifest = self.get_manifest(video_uuid)
        size = self.chunk_size(video_uuid)
        chunk_index = int(chunk_index)
        if chunk_index < 0:
            raise VideoIndexError("chunk_index must be >= 0")
        start = chunk_index * size
        if start >= manifest.frame_count:
            raise VideoIndexError(
                f"chunk_index {chunk_index} out of range (frame_count={manifest.frame_count})")
        end = min(start + size, manifest.frame_count)
        quality = int(_load_settings().get("video_jpeg_quality", 88))
        key = (video_uuid, chunk_index, size, quality)
        cached = self.memory.get(key)
        if cached is not None:
            return cached
        if allow_disk:
            disk_data = self.disk.get(video_uuid, chunk_index, chunk_size=size, quality=quality)
            if disk_data is not None:
                self.memory.put(key, disk_data)
                return disk_data
        lock = self._chunk_lock(video_uuid, chunk_index)
        with lock:
            cached = self.memory.get(key)
            if cached is not None:
                return cached
            if allow_disk:
                disk_data = self.disk.get(video_uuid, chunk_index, chunk_size=size, quality=quality)
                if disk_data is not None:
                    self.memory.put(key, disk_data)
                    return disk_data
            kf = manifest.nearest_keyframe(start)
            t0 = time.perf_counter()
            decoder = ManifestFrameDecoder(self.default_video_path(video_uuid), manifest)
            frames = decoder.decode_range(start, end - start, quality=quality)
            if not frames:
                raise VideoIndexError(
                    f"Decoder returned no frames for chunk {chunk_index} (start={start})")
            meta = {
                "keyframe_number": kf["number"],
                "keyframe_pts": kf["pts"],
                "keyframe_byte_offset": kf.get("pos", -1),
                "decoded": len(frames),
                "decode_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "quality": quality,
            }
            packed = pack_chunk(video_uuid, chunk_index, size, frames, meta=meta)
            decode_ms = meta["decode_ms"]
            self.decode_count += 1
            self.decode_seconds += decode_ms / 1000.0
            self.last_decode_ms = decode_ms
            self.memory.put(key, packed)
            self.disk.put(video_uuid, chunk_index, packed, chunk_size=size, quality=quality)
            return packed

    def get_chunk(self, video_uuid: str, chunk_index: int) -> Tuple[Dict[str, Any], List[bytes]]:
        return unpack_chunk(self.get_chunk_bytes(video_uuid, chunk_index))

    def get_frame_jpeg(self, video_uuid: str, frame_number: int) -> bytes:
        # Decode under the per-video lock so a rebuild/restore source
        # swap cannot interleave with reading the video/manifest.
        with self.video_lock(video_uuid):
            return self._get_frame_jpeg_locked(video_uuid, frame_number)

    def _get_frame_jpeg_locked(self, video_uuid: str, frame_number: int) -> bytes:
        frame_number = int(frame_number)
        manifest = self.get_manifest(video_uuid)
        if not (0 <= frame_number < manifest.frame_count):
            raise VideoIndexError(f"Frame {frame_number} out of range (0..{manifest.frame_count - 1})")
        size = self.chunk_size(video_uuid)
        chunk_index = frame_number // size
        try:
            header, frames = self.get_chunk(video_uuid, chunk_index)
            for entry, data in zip(header.get("frames", []), frames):
                if int(entry["frame"]) == frame_number:
                    return data
        except Exception as exc:
            logging.warning("[VideoIndex] Chunk path failed for frame %s: %s", frame_number, exc)
        # Direct decode fallback (e.g. a partially decoded chunk).
        quality = int(_load_settings().get("video_jpeg_quality", 88))
        decoder = ManifestFrameDecoder(self.default_video_path(video_uuid), manifest)
        decoded = decoder.decode_frames([frame_number], quality=quality)
        if frame_number not in decoded:
            raise VideoIndexError(f"Could not decode frame {frame_number}")
        return decoded[frame_number]

    def warm_frames(self, video_uuid: str, start_frame: int, count: int) -> Dict[str, Any]:
        """Prefetch chunks covering [start_frame, start_frame+count), bounded to prevent DoS."""
        safe_count = max(1, min(int(count), 256))
        size = self.chunk_size(video_uuid)
        first = max(0, int(start_frame) // size)
        last = max(0, (int(start_frame) + safe_count - 1) // size)
        warmed = []
        # One lock for the whole warm range so all chunks come from
        # the same source generation.
        with self.video_lock(video_uuid):
            return self._warm_frames_locked(video_uuid, first, last)

    def _warm_frames_locked(self, video_uuid, first, last):
        warmed = []
        for idx in range(first, last + 1):
            try:
                data = self.get_chunk_bytes(video_uuid, idx)
                warmed.append({"chunk_index": idx, "bytes": len(data)})
            except Exception as exc:
                warmed.append({"chunk_index": idx, "error": str(exc)})
        return {"chunks": warmed, "count": len(warmed)}

    @staticmethod
    def _atomic_write(dest_path: str, data: bytes) -> None:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp = f"{dest_path}.tmp{os.getpid()}-{threading.get_ident()}"
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, dest_path)
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass

    def _touch_after_index(self, video_uuid: str, dest_path: str,
                           indexed_at_ms: Optional[int] = None) -> None:
        """Make a just-decoded file pass the mtime freshness check.

        A frame decoded in the same millisecond the index was built
        would otherwise look stale (mtime must be > indexed_at_ms)
        and be re-decoded on every ensure.
        """
        try:
            if indexed_at_ms is None:
                import database
                video = database.get_video_entity(video_uuid) or {}
                indexed_at_ms = video.get("indexed_at_ms")
            if indexed_at_ms and os.path.getmtime(dest_path) * 1000.0 <= float(indexed_at_ms):
                target = (float(indexed_at_ms) + 1.0) / 1000.0
                os.utime(dest_path, (target, target))
        except Exception:
            pass

    def materialize_frame(self, video_uuid: str, frame_number: int,
                          dest_path: str) -> str:
        with self.video_lock(video_uuid):
            data = self.get_frame_jpeg(video_uuid, frame_number)
            self._atomic_write(dest_path, data)
            self._touch_after_index(video_uuid, dest_path)
            try:
                import file_storage
                if os.path.abspath(dest_path) == os.path.abspath(
                        file_storage.get_frame_path(video_uuid, frame_number)):
                    import database
                    database.note_materialized_frame_count(video_uuid)
            except Exception:
                pass
            return dest_path

    def materialize_frames(self, video_uuid: str, frame_numbers: List[int]) -> int:
        """Decode only the requested frames and materialize them as JPEG files.

        Used when exporting a dataset from an indexed (not pre-extracted) video.
        Chunks are decoded once and shared by all requested frames inside them.
        """
        import file_storage
        wanted = sorted({int(n) for n in frame_numbers})
        if not wanted:
            return 0
        with self.video_lock(video_uuid):
            return self._materialize_frames_locked(video_uuid, wanted)

    def _materialize_frames_locked(self, video_uuid: str,
                                   wanted: List[int]) -> int:
        import file_storage
        size = self.chunk_size(video_uuid)
        indexed_at_ms = None
        try:
            import database
            indexed_at_ms = (database.get_video_entity(video_uuid)
                             or {}).get("indexed_at_ms")
        except Exception:
            indexed_at_ms = None
        by_chunk: Dict[int, List[int]] = {}
        for n in wanted:
            by_chunk.setdefault(n // size, []).append(n)
        written = 0
        for chunk_index, nums in by_chunk.items():
            try:
                header, frames = self.get_chunk(video_uuid, chunk_index)
            except Exception as exc:
                logging.warning("[VideoIndex] Chunk %s decode failed during materialize: %s",
                                chunk_index, exc)
                continue
            frame_map = {int(entry["frame"]): data
                         for entry, data in zip(header.get("frames", []), frames)}
            for n in nums:
                data = frame_map.get(n)
                if data is None:
                    try:
                        data = self.get_frame_jpeg(video_uuid, n)
                    except Exception:
                        continue
                path = file_storage.get_frame_path(video_uuid, n)
                self._atomic_write(path, data)
                self._touch_after_index(video_uuid, path,
                                        indexed_at_ms=indexed_at_ms)
                written += 1
        if written:
            try:
                import database
                # Actual files on disk, only ever growing: writing a
                # subset must not overwrite the total with `written`.
                database.note_materialized_frame_count(video_uuid)
            except Exception:
                pass
        return written

    def finalize_indexed_video(self, video_uuid: str, video_path: Optional[str] = None) -> Dict[str, Any]:
        """Build the GOP index and create lightweight frame rows."""
        import database
        summary = self.build_index(video_uuid, video_path=video_path)
        frame_count = int(summary.get("frame_count") or 0)
        database.bulk_create_video_frames(video_uuid, frame_count, preserve_annotations=True)
        database.update_video_status(video_uuid, "READY")
        database.set_video_index_status(video_uuid, "READY")
        return {
            "video_uuid": video_uuid,
            "frame_count": frame_count,
            "keyframe_count": summary.get("keyframe_count"),
            "build_seconds": summary.get("build_seconds"),
            "width": summary.get("width"),
            "height": summary.get("height"),
            "fps": summary.get("fps"),
        }

    # ---------- telemetry ----------
    def stats(self, video_uuid: Optional[str] = None) -> Dict[str, Any]:
        result = {
            "memory": self.memory.stats(),
            "disk": self.disk.stats(),
            "decode_count": self.decode_count,
            "decode_seconds": round(self.decode_seconds, 3),
            "last_decode_ms": self.last_decode_ms,
        }
        if video_uuid:
            try:
                manifest = self.get_manifest(video_uuid)
                result["video"] = manifest.summary()
                size = self.chunk_size(video_uuid)
                result["video"]["chunk_size"] = size
                result["video"]["chunk_count"] = (manifest.frame_count + size - 1) // size
            except Exception as exc:
                result["video_error"] = str(exc)
        return result


_service: Optional[VideoIndexService] = None
_service_lock = threading.Lock()


def get_video_index_service() -> VideoIndexService:
    global _service
    with _service_lock:
        if _service is None:
            _service = VideoIndexService()
        return _service


def reset_video_index_service() -> None:
    """Test helper: drop caches and rebuild from current settings."""
    global _service
    with _service_lock:
        _service = None
