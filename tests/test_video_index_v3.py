import os
import shutil
import sys
import tempfile
import time
import unittest
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tests.helpers import cleanup_video, create_indexed_project, make_video
from video_index import build_manifest, get_video_index_service, reset_video_index_service
from video_index.decoder import ManifestFrameDecoder, pack_chunk, unpack_chunk
from video_index.manifest import VideoManifest
import config
import database
import file_storage


class TestVideoGopIndexAndChunks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_vid_')
        cls.video_path = os.path.join(cls.tmp, 'sample.mp4')
        make_video(cls.video_path, frames=180, fps=30, gop=15)
        cls.index_dir = os.path.join(cls.tmp, 'index')
        cls.manifest_info = build_manifest(cls.video_path, cls.index_dir)
        cls.manifest = VideoManifest.load(cls.index_dir)
        cls.decoder = ManifestFrameDecoder(cls.video_path, cls.manifest)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_manifest_metadata_and_keyframes(self):
        self.assertEqual(self.manifest_info['frame_count'], 180)
        self.assertGreaterEqual(self.manifest_info['keyframe_count'], 10)
        self.assertEqual(self.manifest.frame_count, 180)
        self.assertEqual((self.manifest.width, self.manifest.height), (160, 90))
        self.assertEqual(self.manifest.fps, 30.0)
        numbers = [kf['number'] for kf in self.manifest.keyframes]
        self.assertEqual(numbers[0], 0)
        self.assertEqual(numbers, sorted(numbers))
        self.assertEqual(len(numbers), len(set(numbers)))
        offsets = [kf.get('pos', -1) for kf in self.manifest.keyframes]
        self.assertTrue(all(offset >= 0 for offset in offsets))
        self.assertEqual(offsets, sorted(offsets))
        self.assertTrue(all('checksum' not in kf for kf in self.manifest.keyframes))
        # CVAT-compatible files exist
        self.assertTrue(os.path.exists(os.path.join(self.index_dir, 'manifest.jsonl')))
        self.assertTrue(os.path.exists(os.path.join(self.index_dir, 'index.json')))
        self.assertTrue(os.path.exists(os.path.join(self.index_dir, 'gop_index.json.gz')))

    def test_random_frame_decode_accuracy(self):
        import cv2
        cap = cv2.VideoCapture(self.video_path)
        reference = []
        for _ in range(180):
            ok, frame = cap.read()
            if not ok:
                break
            reference.append(frame)
        cap.release()
        self.assertEqual(len(reference), 180)
        for target in (0, 1, 14, 15, 89, 179):
            decoded = self.decoder.decode_range(target, 1)
            self.assertEqual(len(decoded), 1, target)
            number, jpeg, width, height = decoded[0]
            self.assertEqual(number, target)
            self.assertEqual((width, height), (160, 90))
            image = cv2.imdecode(__import__('numpy').frombuffer(jpeg, dtype='uint8'), cv2.IMREAD_COLOR)
            self.assertIsNotNone(image)
            # SSIM-like sanity: encoded frame must be close to the reference frame.
            import numpy as np
            ref = reference[target].astype(np.float32)
            diff = float(np.mean(np.abs(image.astype(np.float32) - ref)))
            self.assertLess(diff, 60.0, f'frame {target} differs too much ({diff})')

    def test_range_decode_and_pack(self):
        frames = self.decoder.decode_range(60, 15)
        self.assertEqual([f[0] for f in frames], list(range(60, 75)))
        packed = pack_chunk('vid', 4, 15, frames, meta={'keyframe_byte_offset': 123})
        header, blobs = unpack_chunk(packed)
        self.assertEqual(header['start_frame'], 60)
        self.assertEqual(header['count'], 15)
        self.assertEqual(len(blobs), 15)
        self.assertEqual(header['meta']['keyframe_byte_offset'], 123)
        self.assertTrue(all(blob.startswith(b'\xff\xd8') for blob in blobs))

    def test_service_db_cache_and_chunk_endpoints(self):
        description = f'z2yy_idx_{uuid.uuid4().hex[:8]}'
        video_uuid = create_indexed_project(description, frames=150, gop=15)
        try:
            reset_video_index_service()
            service = get_video_index_service()
            manifest = service.get_manifest(video_uuid)
            self.assertEqual(manifest.frame_count, 150)
            self.assertEqual(service.chunk_size(video_uuid), 16)
            self.assertGreaterEqual(service.chunk_count(video_uuid), 10)

            t0 = time.time()
            first = service.get_chunk_bytes(video_uuid, 5)
            first_ms = (time.time() - t0) * 1000
            self.assertGreater(len(first), 1000)
            header, frames = unpack_chunk(first)
            self.assertEqual(header['chunk_index'], 5)
            self.assertGreaterEqual(len(frames), 1)
            # Hot cache hit must be effectively instantaneous and byte-identical.
            t0 = time.time()
            second = service.get_chunk_bytes(video_uuid, 5)
            hit_ms = (time.time() - t0) * 1000
            self.assertEqual(first, second)
            self.assertLess(hit_ms, max(50.0, first_ms))
            stats = service.stats(video_uuid)
            self.assertGreaterEqual(stats['memory']['hits'], 1)
            self.assertEqual(stats['video']['chunk_count'], service.chunk_count(video_uuid))

            frame_jpeg = service.get_frame_jpeg(video_uuid, 77)
            self.assertTrue(frame_jpeg.startswith(b'\xff\xd8'))
            with self.assertRaises(Exception):
                service.get_frame_jpeg(video_uuid, 150)

            materialized = os.path.join(config.STORAGE_DIR, 'tmp_frames', f'{uuid.uuid4().hex}.jpg')
            service.materialize_frame(video_uuid, 42, materialized)
            self.assertTrue(os.path.exists(materialized))
            os.remove(materialized)

            warm = service.warm_frames(video_uuid, 64, 8)
            self.assertGreaterEqual(warm['count'], 1)
            self.assertEqual(len(warm['chunks']), warm['count'])
        finally:
            cleanup_video(video_uuid)

    def test_large_video_index_speed(self):
        """Optional 100k-frame benchmark (set Z2YY_RUN_100K=1)."""
        if os.environ.get('Z2YY_RUN_100K') != '1':
            self.skipTest('set Z2YY_RUN_100K=1 to run the 100k-frame benchmark')
        tmp = tempfile.mkdtemp(prefix='z2yy_100k_')
        try:
            path = os.path.join(tmp, '100k.mp4')
            make_video(path, frames=100000, fps=100, gop=30, width=320, height=180)
            index_dir = os.path.join(tmp, 'index')
            t0 = time.time()
            info = build_manifest(path, index_dir)
            elapsed = time.time() - t0
            self.assertEqual(info['frame_count'], 100000)
            self.assertGreaterEqual(info['keyframe_count'], 3000)
            self.assertLess(elapsed, 60.0, f'100k index took {elapsed:.1f}s')
            manifest = VideoManifest.load(index_dir)
            decoder = ManifestFrameDecoder(path, manifest)
            for target in (0, 49999, 50000, 99999):
                t0 = time.time()
                frames = decoder.decode_range(target, 1)
                self.assertEqual(frames[0][0], target)
                self.assertLess((time.time() - t0) * 1000, 2000)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
