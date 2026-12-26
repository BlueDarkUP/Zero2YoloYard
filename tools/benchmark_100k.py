"""Benchmark 100k-frame indexed video import and random access.

Usage:
    python tools/benchmark_100k.py --video C:/path/to/100k.mp4
    python tools/benchmark_100k.py --generate --frames 100000

Reports JSON with build time, DB row creation time, total import time,
random seek latency, and chunk decode latency.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
import database
import file_storage
from video_index import build_manifest, get_video_index_service, probe_video
from video_index.decoder import unpack_chunk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', default='')
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--frames', type=int, default=100000)
    parser.add_argument('--fps', type=int, default=100)
    parser.add_argument('--gop', type=int, default=30)
    args = parser.parse_args()

    tmp = tempfile.mkdtemp(prefix='z2yy_bench_')
    source = args.video
    if args.generate or not source:
        from tests.helpers import make_video
        source = os.path.join(tmp, 'bench_100k.mp4')
        print(f'[bench] generating {args.frames} frames...', file=sys.stderr)
        make_video(source, frames=args.frames, fps=args.fps, gop=args.gop,
                   width=320, height=180)

    database.init_db()
    description = f'z2yy_bench_{int(time.time())}'
    file_size = os.path.getsize(source)
    video_uuid = database.create_video_entry(
        description, os.path.basename(source), file_size, int(time.time() * 1000),
        annotation_type='mixed', storage_mode='video')
    try:
        dest = file_storage.get_video_path(video_uuid)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        t0 = time.perf_counter()
        shutil.copy2(source, dest)
        copy_ms = (time.perf_counter() - t0) * 1000

        service = get_video_index_service()
        t0 = time.perf_counter()
        manifest = build_manifest(dest, service.index_dir(video_uuid))
        index_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        database.bulk_create_video_frames(video_uuid, manifest['frame_count'])
        db_ms = (time.perf_counter() - t0) * 1000
        database.upsert_video_index(
            video_uuid,
            manifest_path=manifest['manifest_path'],
            index_path=manifest['index_path'],
            frame_count=manifest['frame_count'],
            keyframe_count=manifest['keyframe_count'],
            duration_sec=manifest['duration_sec'],
            width=manifest['width'], height=manifest['height'],
            fps=manifest['fps'], codec=manifest['codec'],
            size_bytes=manifest['size_bytes'], builder='benchmark')
        with database.engine.begin() as conn:
            from sqlalchemy import text
            conn.execute(
                text("""UPDATE videos SET width=:w, height=:h, fps=:fps,
                        frame_count=:fc, storage_mode='video', index_status='READY',
                        status='READY' WHERE video_uuid=:u"""),
                {"w": manifest['width'], "h": manifest['height'], "fps": manifest['fps'],
                 "fc": manifest['frame_count'], "u": video_uuid}
            )

        targets = [0, 49999, 50000, 77777, manifest['frame_count'] - 1]
        seek_ms = []
        for target in targets:
            t0 = time.perf_counter()
            jpeg = service.get_frame_jpeg(video_uuid, target)
            elapsed = (time.perf_counter() - t0) * 1000
            seek_ms.append({"frame": target, "ms": round(elapsed, 2), "bytes": len(jpeg)})

        t0 = time.perf_counter()
        chunk = service.get_chunk_bytes(video_uuid, 3125)
        chunk_ms = (time.perf_counter() - t0) * 1000
        header, frames = unpack_chunk(chunk)

        report = {
            "video": os.path.abspath(source),
            "size_bytes": file_size,
            "frame_count": manifest['frame_count'],
            "keyframe_count": manifest['keyframe_count'],
            "gop_size_avg": round(manifest['frame_count'] / manifest['keyframe_count'], 2),
            "copy_ms": round(copy_ms, 2),
            "index_ms": round(index_ms, 2),
            "db_frames_ms": round(db_ms, 2),
            "total_import_ms": round(copy_ms + index_ms + db_ms, 2),
            "random_access": seek_ms,
            "chunk_decode_ms": round(chunk_ms, 2),
            "chunk_frames": header.get("count"),
            "cache": service.stats(video_uuid)["memory"],
        }
        print(json.dumps(report, indent=2))
    finally:
        database.delete_video(video_uuid)
        file_storage.delete_video_files(video_uuid)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
