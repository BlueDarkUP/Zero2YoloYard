"""Indexed-video (GOP manifest + on-demand chunk decode) package.

The manifest/chunk strategy is a port of CVAT's ``utils/dataset_manifest`` and
``VideoReaderWithManifest``, extended with packet-level fast indexing, packed
browser chunks, and an LRU hot-chunk cache.
"""

from .manifest import (
    VideoIndexError,
    VideoManifest,
    build_manifest,
    probe_video,
    MANIFEST_FILENAME,
    INDEX_FILENAME,
    GOP_INDEX_FILENAME,
)
from .decoder import (
    CHUNK_MAGIC,
    DiskChunkCache,
    ManifestFrameDecoder,
    MemoryChunkCache,
    frame_to_jpeg,
    pack_chunk,
    unpack_chunk,
)
from .service import (
    VideoIndexService,
    get_video_index_service,
    reset_video_index_service,
)

__all__ = [
    "VideoIndexError", "VideoManifest", "build_manifest", "probe_video",
    "MANIFEST_FILENAME", "INDEX_FILENAME", "GOP_INDEX_FILENAME",
    "CHUNK_MAGIC", "DiskChunkCache", "ManifestFrameDecoder", "MemoryChunkCache",
    "frame_to_jpeg", "pack_chunk", "unpack_chunk",
    "VideoIndexService", "get_video_index_service", "reset_video_index_service",
]
