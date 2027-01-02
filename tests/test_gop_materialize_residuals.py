"""GOP materialized-frame cache residuals.

Covers three review findings:
1. Stale derived frames survived rebuild / overwrite restore / direct
   media reads (cache never invalidated).
2. save_media=False still materialized GOP frames (background
   pre-materialization, nested/string option, format-internal ensure
   calls, native exporters ignoring the option).
3. extracted_frame_count was overwritten by the last materialized
   subset instead of meaning actual frame files on disk.

Solid-color videos make old vs new pixels unambiguous: red source
replaced by blue must never serve red again.
"""
import importlib.abc
import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import uuid
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def _install_missing_dep_stubs():
    """Import stand-ins for heavy optional deps absent in this env.

    Only used when the real package is missing; the code paths under
    test (GOP decode, exporters, media routes) never call them.
    """
    missing = []
    for name in ('torch', 'skimage'):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if not missing:
        return

    class _Stub(types.ModuleType):
        __path__ = []

        def __getattr__(self, key):
            if key.startswith('__'):
                raise AttributeError(key)
            value = _Stub(self.__name__ + '.' + key)
            setattr(self, key, value)
            return value

        def __call__(self, *args, **kwargs):
            return _Stub(self.__name__)

    roots = ('torch', 'torchvision', 'webview', 'skimage')

    class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] in roots:
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            return _Stub(spec.name)

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _Finder())
    if 'torch' in missing:
        torch = _Stub('torch')
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: False, device_count=lambda: 0,
            get_device_name=lambda i=0: 'stub',
            get_device_properties=lambda i=0: types.SimpleNamespace(total_memory=0),
            empty_cache=lambda: None)
        torch.__version__ = '0.0-stub'
        sys.modules['torch'] = torch


_install_missing_dep_stubs()

import cv2
import numpy as np

import config
import database
import file_storage
from annotation_model import AnnotationData, AnnotationObject
from tests.helpers import (
    cleanup_datasets, cleanup_video, ensure_test_user_ready, ffmpeg_bin,
    unique_desc,
)
from video_index import get_video_index_service

FRAMES = 30
WIDTH, HEIGHT = 64, 48


def setUpModule():
    database.init_db()
    file_storage.init_storage()


def make_solid_video(path, color, frames=FRAMES):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cmd = [
        ffmpeg_bin(), '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'color=c={color}:s={WIDTH}x{HEIGHT}:r=10',
        '-frames:v', str(frames), '-c:v', 'libx264', '-preset', 'ultrafast',
        '-g', '10', '-bf', '0', '-pix_fmt', 'yuv420p', '-y', path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE)
    return path


def create_solid_indexed(description, color='red'):
    tmp = os.path.join(config.STORAGE_DIR, 'tmp_videos',
                       f'{uuid.uuid4().hex}.mp4')
    make_solid_video(tmp, color)
    video_uuid = database.create_video_entry(
        description, os.path.basename(tmp), os.path.getsize(tmp),
        int(time.time() * 1000), annotation_type='mixed',
        storage_mode='video')
    shutil.copy2(tmp, file_storage.get_video_path(video_uuid))
    os.remove(tmp)
    get_video_index_service().finalize_indexed_video(video_uuid)
    return video_uuid


def replace_video(video_uuid, color):
    tmp = os.path.join(config.STORAGE_DIR, 'tmp_videos',
                       f'{uuid.uuid4().hex}.mp4')
    make_solid_video(tmp, color)
    shutil.copy2(tmp, file_storage.get_video_path(video_uuid))
    os.remove(tmp)


def mean_bgr_of_file(path):
    image = cv2.imread(path)
    assert image is not None, path
    return image.reshape(-1, 3).mean(axis=0)  # B, G, R


def mean_bgr_of_jpeg(data):
    image = cv2.imdecode(np.frombuffer(data, dtype='uint8'),
                         cv2.IMREAD_COLOR)
    assert image is not None
    return image.reshape(-1, 3).mean(axis=0)


def assert_red(test, mean_bgr):
    test.assertGreater(mean_bgr[2], 150, mean_bgr)
    test.assertLess(mean_bgr[0], 100, mean_bgr)


def assert_blue(test, mean_bgr):
    test.assertGreater(mean_bgr[0], 150, mean_bgr)
    test.assertLess(mean_bgr[2], 100, mean_bgr)


def write_solid_jpg(path, bgr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    image = np.full((HEIGHT, WIDTH, 3), bgr, dtype=np.uint8)
    assert cv2.imwrite(path, image)


def extracted_count(video_uuid):
    return database.get_video_entity(video_uuid)['extracted_frame_count']


def frame_file_count(video_uuid):
    return file_storage.count_frame_files(video_uuid)


def bbox_frame(video_uuid, frame_number=0):
    return {
        'video_uuid': video_uuid,
        'frame_number': frame_number,
        'width': WIDTH,
        'height': HEIGHT,
        'annotations': AnnotationData(objects=[
            AnnotationObject(id='box_1', type='bbox', label='car',
                             bbox=[5, 5, 40, 30]),
        ]),
    }


def image_files_under(root):
    found = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                found.append(os.path.join(dirpath, name))
    return found


class _ProjectMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='z2yy_gop_')
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.videos = []
        self.addCleanup(self._cleanup_videos)

    def _cleanup_videos(self):
        for video_uuid in self.videos:
            cleanup_video(video_uuid)

    def project(self, color='red'):
        video_uuid = create_solid_indexed(unique_desc('z2yy_gop'), color)
        self.videos.append(video_uuid)
        return video_uuid

    def out(self, name):
        return os.path.join(self.tmp, name)


class TestCacheInvalidation(_ProjectMixin, unittest.TestCase):
    def test_rebuild_deletes_derived_keeps_appended_and_ensure_refreshes(self):
        vu = self.project('red')
        path0 = file_storage.ensure_frame_image(vu, 0)
        assert_red(self, mean_bgr_of_file(path0))
        self.assertEqual(extracted_count(vu), 1)

        # Appended imported frame at frame_count: source media, kept.
        appended = file_storage.get_frame_path(vu, FRAMES)
        write_solid_jpg(appended, (0, 200, 0))
        database.note_materialized_frame_count(vu)
        self.assertEqual(extracted_count(vu), 2)

        replace_video(vu, 'blue')
        get_video_index_service().build_index(vu, force=True)

        self.assertFalse(os.path.exists(path0),
                         'derived frame from old index must be deleted')
        self.assertTrue(os.path.exists(appended),
                        'appended imported frame must survive rebuild')
        self.assertEqual(extracted_count(vu), 1)

        path0 = file_storage.ensure_frame_image(vu, 0)
        assert_blue(self, mean_bgr_of_file(path0))
        self.assertEqual(extracted_count(vu), 2)

        # Stale file planted without a rebuild (old mtime): ensure
        # must re-materialize over it, not trust existence.
        stale = file_storage.get_frame_path(vu, 1)
        write_solid_jpg(stale, (0, 0, 255))  # red BGR
        indexed = database.get_video_entity(vu)['indexed_at_ms']
        old = (indexed - 60_000) / 1000.0
        os.utime(stale, (old, old))
        file_storage.ensure_frame_image(vu, 1)
        assert_blue(self, mean_bgr_of_file(stale))

    def test_decode_failure_deletes_stale_instead_of_serving_it(self):
        vu = self.project('blue')
        stale = file_storage.get_frame_path(vu, 25)
        write_solid_jpg(stale, (0, 0, 255))
        indexed = database.get_video_entity(vu)['indexed_at_ms']
        old = (indexed - 60_000) / 1000.0
        os.utime(stale, (old, old))
        # Corrupt the source and drop chunk caches: decode must fail.
        with open(file_storage.get_video_path(vu), 'wb') as fh:
            fh.write(b'not a video')
        get_video_index_service().invalidate(vu)
        result = file_storage.ensure_frame_image(vu, 25)
        self.assertFalse(os.path.exists(result),
                         'stale pixels must not impersonate current video')

    def test_video_lock_identity_and_ensure_blocks_on_it(self):
        vu = self.project('red')
        service = get_video_index_service()
        lock = service.video_lock(vu)
        service.invalidate(vu)
        self.assertIs(service.video_lock(vu), lock,
                      'invalidate must not swap the lock object')

        done = threading.Event()

        def run_ensure():
            file_storage.ensure_frame_image(vu, 3)
            done.set()

        with lock:
            thread = threading.Thread(target=run_ensure)
            thread.start()
            self.assertFalse(done.wait(0.5),
                             'ensure decoded while rebuild/restore lock held')
        thread.join(timeout=10)
        self.assertTrue(done.is_set())
        self.assertTrue(os.path.exists(file_storage.get_frame_path(vu, 3)))

    def test_media_and_annotated_routes_never_serve_stale(self):
        vu = self.project('blue')
        stale = file_storage.get_frame_path(vu, 0)
        write_solid_jpg(stale, (0, 0, 255))  # red, from a previous source
        indexed = database.get_video_entity(vu)['indexed_at_ms']
        old = (indexed - 60_000) / 1000.0
        os.utime(stale, (old, old))
        appended = file_storage.get_frame_path(vu, FRAMES)
        write_solid_jpg(appended, (0, 200, 0))

        import app as app_module
        # After app import (its init may re-seed the admin account).
        ensure_test_user_ready('admin')
        client = app_module.app.test_client()
        resp = client.post('/api/auth/login',
                           json={'username': 'admin', 'password': 'admin123'})
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))

        resp = client.get(f'/media/frames/{vu}/frame_00000.jpg')
        self.assertEqual(resp.status_code, 200)
        assert_blue(self, mean_bgr_of_jpeg(resp.data))

        resp = client.get(f'/media/annotated_frame/{vu}/0.jpg')
        self.assertEqual(resp.status_code, 200)
        assert_blue(self, mean_bgr_of_jpeg(resp.data))
        assert_blue(self, mean_bgr_of_file(stale))

        resp = client.get(f'/media/frames/{vu}/frame_{FRAMES:05d}.jpg')
        self.assertEqual(resp.status_code, 200)
        mean = mean_bgr_of_jpeg(resp.data)
        self.assertGreater(mean[1], 120, mean)  # appended green kept


class TestOverwriteRestoreInvalidation(_ProjectMixin, unittest.TestCase):
    def test_overwrite_restore_replaces_frames_and_bumps_index(self):
        import backup_restore
        vu = self.project('red')
        database.add_class_label('car', vu)
        database.bulk_save_frame_annotations(
            vu, [(0, bbox_frame(vu)['annotations'].to_json())])
        assert_red(self, mean_bgr_of_file(
            file_storage.ensure_frame_image(vu, 0)))
        backup_uuid = database.create_backup_archive(
            'project', unique_desc('z2yy_gop_bak'), 'tester')
        self.addCleanup(database.delete_backup_archive, backup_uuid)
        result = backup_restore.export_backup(
            backup_uuid, scope='project', video_uuids=[vu],
            options={'media_mode': 'full'})
        self.addCleanup(
            lambda: os.path.exists(result['file_path'])
            and os.remove(result['file_path']))
        backup_indexed = database.get_video_entity(vu)['indexed_at_ms']

        # Local state moves on: blue source + appended frame.
        replace_video(vu, 'blue')
        get_video_index_service().build_index(vu, force=True)
        assert_blue(self, mean_bgr_of_file(
            file_storage.ensure_frame_image(vu, 0)))
        appended = file_storage.get_frame_path(vu, FRAMES)
        write_solid_jpg(appended, (0, 200, 0))
        database.note_materialized_frame_count(vu)
        self.assertEqual(frame_file_count(vu), 2)

        restored = backup_restore.restore_backup(
            backup_uuid, zip_path=result['file_path'],
            options={'conflict_policy': 'overwrite'})
        self.assertEqual(restored['videos_restored'], 1)

        # Source replaced: whole frames dir staged, nothing partial
        # retained (backup carries no frame files for indexed video).
        self.assertEqual(frame_file_count(vu), 0)
        self.assertFalse(os.path.exists(appended))
        self.assertEqual(extracted_count(vu), 0)
        entity = database.get_video_entity(vu)
        self.assertGreater(entity['indexed_at_ms'], backup_indexed)

        assert_red(self, mean_bgr_of_file(
            file_storage.ensure_frame_image(vu, 0)))
        self.assertEqual(extracted_count(vu), 1)


class TestExtractedCountSemantics(_ProjectMixin, unittest.TestCase):
    def test_subset_materialize_never_lowers_count(self):
        vu = self.project('red')
        service = get_video_index_service()
        self.assertEqual(service.materialize_frames(vu, [0, 1, 2]), 3)
        self.assertEqual(extracted_count(vu), 3)
        self.assertEqual(service.materialize_frames(vu, [0]), 1)
        self.assertEqual(extracted_count(vu), 3,
                         'subset write overwrote the total')
        file_storage.ensure_frame_image(vu, 5)
        self.assertEqual(extracted_count(vu), 4)
        database.note_materialized_frame_count(vu, 1)
        self.assertEqual(extracted_count(vu), 4, 'note must only grow')

        database.bulk_create_video_frames(vu, FRAMES,
                                          preserve_annotations=True)
        self.assertEqual(extracted_count(vu), 4,
                         'bulk row creation reset the file count')

        # Zero-byte and unrelated files are not frame files.
        open(file_storage.get_frame_path(vu, 7), 'wb').close()
        write_solid_jpg(os.path.join(file_storage.get_frame_dir(vu),
                                     'notes.jpg'), (0, 0, 255))
        self.assertEqual(frame_file_count(vu), 4)

        os.remove(file_storage.get_frame_path(vu, 0))
        os.remove(file_storage.get_frame_path(vu, 1))
        self.assertEqual(database.recount_extracted_frame_count(vu), 2)
        self.assertEqual(extracted_count(vu), 2)


class TestSaveMediaFalseFormats(_ProjectMixin, unittest.TestCase):
    def test_format_exporters_do_not_materialize(self):
        vu = self.project('red')
        frame = bbox_frame(vu)
        cls_frame = bbox_frame(vu)
        cls_frame['annotations'] = AnnotationData(classifications=['cat'])

        from formats.cityscapes_io import CityscapesExporter
        from formats.community_io import (
            CsvExporter, SuperviselyExporter, ViaExporter, Z2YYJsonExporter)
        from formats.cvat_io import CvatJsonExporter, CvatXmlExporter, _frame_path
        from formats.datumaro_bridge import _frame_image_path
        from formats.imagenet_io import ImageNetTxtExporter
        from formats.kitti_io import KittiExporter
        from formats.mot_io import MotExporter

        cases = [
            ('cityscapes', CityscapesExporter(), frame, ['car']),
            ('via', ViaExporter(), frame, ['car']),
            ('supervisely', SuperviselyExporter(), frame, ['car']),
            ('csv', CsvExporter(), frame, ['car']),
            ('z2yy', Z2YYJsonExporter(), frame, ['car']),
            ('cvat_xml', CvatXmlExporter(), frame, ['car']),
            ('cvat_json', CvatJsonExporter(), frame, ['car']),
            ('mot', MotExporter(), frame, ['car']),
            ('kitti', KittiExporter(), frame, ['car']),
            ('imagenet_txt', ImageNetTxtExporter(), cls_frame, ['cat']),
        ]
        for name, exporter, frame_info, classes in cases:
            out = self.out(name)
            # String "false" nested in export_options: the exact shape
            # the background task used to misread as True.
            exporter.export(out, [dict(frame_info)], classes,
                            export_options={'save_media': 'false'})
            self.assertEqual(frame_file_count(vu), 0,
                             f'{name} materialized a GOP frame')
            self.assertEqual(image_files_under(out), [],
                             f'{name} wrote media for save_media=False')

        # Labels actually landed for a few representative formats.
        self.assertTrue(os.path.exists(
            os.path.join(self.out('mot'), 'seqinfo.ini')))
        with open(os.path.join(self.out('mot'), 'seqinfo.ini')) as fh:
            self.assertIn(f'imWidth={WIDTH}', fh.read())
        payload = json.loads(open(os.path.join(
            self.out('z2yy'), 'annotations.json')).read())
        self.assertEqual(payload['frames'][0]['image'],
                         'images/frame_00000.jpg')

        # Helper-level guards (datumaro bridge has no exporter here
        # when the datumaro package is absent).
        self.assertEqual(_frame_path(frame, save_media=False),
                         file_storage.peek_frame_image(vu, 0))
        self.assertEqual(_frame_image_path(frame, save_media=False),
                         file_storage.peek_frame_image(vu, 0))
        self.assertEqual(frame_file_count(vu), 0)


class TestSaveMediaFalseNative(_ProjectMixin, unittest.TestCase):
    def test_native_labels_only(self):
        vu = self.project('red')
        frame = bbox_frame(vu)
        pose_frame = bbox_frame(vu)
        pose_frame['annotations'] = AnnotationData(objects=[
            AnnotationObject(
                id='pose_1', type='keypoint', label='person',
                bbox=[5, 5, 40, 30],
                keypoints=[{'name': 'nose', 'x': 20, 'y': 15, 'v': 2}]),
        ])
        poly_frame = bbox_frame(vu)
        poly_frame['annotations'] = AnnotationData(objects=[
            AnnotationObject(id='poly_1', type='polygon', label='car',
                             points=[[5, 5], [40, 5], [40, 30], [5, 30]]),
        ])
        obb_frame = bbox_frame(vu)
        obb_frame['annotations'] = AnnotationData(objects=[
            AnnotationObject(id='obb_1', type='obb', label='car',
                             points=[[5, 5], [40, 5], [40, 30], [5, 30]]),
        ])

        from exporters.detection.coco_detect import COCODetectionExporter
        from exporters.detection.pascal_voc import PascalVOCExporter
        from exporters.detection.yolo_detect import YoloDetectionExporter
        from exporters.obb.yolo_obb import YoloObbExporter
        from exporters.pose.coco_pose import COCOPoseExporter
        from exporters.pose.yolo_pose import YOLOPoseExporter
        from exporters.segmentation.semantic_mask import SemanticMaskExporter
        from exporters.segmentation.yolo_seg import YoloSegmentationExporter

        cases = [
            ('yolo_detect', YoloDetectionExporter(), frame, ['car']),
            ('coco_detect', COCODetectionExporter(), frame, ['car']),
            ('voc', PascalVOCExporter(), frame, ['car']),
            ('yolo_pose', YOLOPoseExporter(), pose_frame, ['person']),
            ('coco_pose', COCOPoseExporter(), pose_frame, ['person']),
            ('yolo_seg', YoloSegmentationExporter(), poly_frame, ['car']),
            ('yolo_obb', YoloObbExporter(), obb_frame, ['car']),
            ('semantic', SemanticMaskExporter(), poly_frame, ['car']),
        ]
        for name, exporter, frame_info, classes in cases:
            out = self.out(name)
            exporter.export(out, [dict(frame_info)], classes,
                            eval_percent=0, test_percent=0,
                            export_options={'save_media': 'false'})
            self.assertEqual(frame_file_count(vu), 0,
                             f'{name} materialized a GOP frame')
            images = [p for p in image_files_under(out)
                      if f'{os.sep}masks{os.sep}' not in p]
            self.assertEqual(images, [],
                             f'{name} wrote media for save_media=False')
            label_files = []
            for dirpath, _dirs, files in os.walk(out):
                label_files.extend(
                    os.path.join(dirpath, f) for f in files
                    if f.endswith(('.txt', '.json', '.xml', '.yaml')))
            self.assertTrue(label_files, f'{name} wrote no labels')

        # Semantic masks are labels and must still be written.
        masks = [p for p in image_files_under(self.out('semantic'))
                 if f'{os.sep}masks{os.sep}' in p]
        self.assertEqual(len(masks), 1)

    def test_folder_classification_and_augmentation_rejected(self):
        vu = self.project('red')
        frame = bbox_frame(vu)
        cls_frame = bbox_frame(vu)
        cls_frame['annotations'] = AnnotationData(classifications=['cat'])

        from exporters.classification.folder_class import (
            FolderClassificationExporter)
        from exporters.classification.yolo_cls import (
            YoloClassificationExporter)
        from exporters.detection.yolo_detect import YoloDetectionExporter

        for name, exporter in [('folder', FolderClassificationExporter()),
                               ('yolo_cls', YoloClassificationExporter())]:
            out = self.out(name)
            os.makedirs(out)
            sentinel = os.path.join(out, 'keep.txt')
            open(sentinel, 'w').write('keep')
            with self.assertRaises(ValueError) as ctx:
                exporter.export(out, [dict(cls_frame)], ['cat'],
                                save_media=False)
            self.assertIn('save_media=False', str(ctx.exception))
            self.assertTrue(os.path.exists(sentinel),
                            'rejection must happen before clearing output')

        out = self.out('aug')
        os.makedirs(out)
        sentinel = os.path.join(out, 'keep.txt')
        open(sentinel, 'w').write('keep')
        with self.assertRaises(ValueError) as ctx:
            YoloDetectionExporter().export(
                out, [dict(frame)], ['car'], save_media=False,
                augmentation_options={'enabled': True, 'multiply_factor': 2})
        self.assertIn('Augmentation requires save_media=True',
                      str(ctx.exception))
        self.assertTrue(os.path.exists(sentinel))

        import formats
        with self.assertRaises(ValueError):
            formats.export_dataset(
                'via', self.out('via_aug'), [dict(frame)], ['car'],
                save_media=False,
                augmentation_options={'enabled': True})
        self.assertEqual(frame_file_count(vu), 0)


class TestBackgroundDatasetTask(_ProjectMixin, unittest.TestCase):
    def _dataset(self, vu, export_format):
        description = unique_desc('z2yy_gop_ds')
        dataset_uuid = database.create_dataset_entry(
            description, [vu], int(time.time() * 1000),
            eval_percent=0, test_percent=0, export_format=export_format,
            export_options={'save_media': 'false'})
        self.addCleanup(cleanup_datasets, 'z2yy_gop_ds')
        return dataset_uuid

    def test_labels_only_end_to_end_no_materialize(self):
        import background_tasks
        vu = self.project('red')
        database.add_class_label('car', vu)
        database.bulk_save_frame_annotations(
            vu, [(0, bbox_frame(vu)['annotations'].to_json())])

        for export_format in ('yolo_v8_detect', 'via'):
            dataset_uuid = self._dataset(vu, export_format)
            background_tasks.create_dataset_task(
                dataset_uuid, [vu], 0, 0, export_format, {},
                {'save_media': 'false'})
            dataset = database.get_dataset_entity(dataset_uuid)
            self.assertEqual(dataset['status'], 'READY',
                             dataset.get('status_message'))
            self.assertEqual(frame_file_count(vu), 0,
                             f'{export_format} pre-materialized frames')
            with zipfile.ZipFile(dataset['zip_path']) as zf:
                names = zf.namelist()
            self.assertFalse(
                [n for n in names
                 if n.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))],
                f'{export_format} zip contains media: {names}')
            self.assertTrue(names, f'{export_format} zip is empty')

    def test_augmentation_labels_only_rejected_at_entry(self):
        import background_tasks
        vu = self.project('red')
        database.add_class_label('car', vu)
        database.bulk_save_frame_annotations(
            vu, [(0, bbox_frame(vu)['annotations'].to_json())])
        dataset_uuid = self._dataset(vu, 'yolo_v8_detect')
        background_tasks.create_dataset_task(
            dataset_uuid, [vu], 0, 0, 'yolo_v8_detect',
            {'enabled': True, 'multiply_factor': 2},
            {'save_media': 'false'})
        dataset = database.get_dataset_entity(dataset_uuid)
        self.assertEqual(dataset['status'], 'FAILED')
        self.assertIn('Augmentation requires save_media=True',
                      dataset.get('status_message') or '')
        self.assertEqual(frame_file_count(vu), 0)


if __name__ == '__main__':
    unittest.main()
