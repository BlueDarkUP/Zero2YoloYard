import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np

import formats
import formats.service as import_service
from annotation_model import AnnotationData, AnnotationObject
from formats.base import ImportedFrame, ImportedObject, ImportedSequence
from tests.helpers import (
    cleanup_description, cleanup_video, create_frame_project, create_indexed_project,
    make_frame_images, sample_annotations, unique_desc,
)
import database
import file_storage


class TestIndustrialFormats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_fmt_')
        cls.images = make_frame_images(os.path.join(cls.tmp, 'src'), 3)
        cls.frames = []
        for i, image in enumerate(cls.images):
            ann = sample_annotations()
            for obj in ann.objects:
                obj.id = f'{obj.id}_{i}'
            cls.frames.append({
                'video_uuid': 'test', 'frame_number': i, 'image_path': image,
                'width': 128, 'height': 96, 'annotations': ann,
            })
        cls.classification_frames = []
        for i, image in enumerate(cls.images):
            cls.classification_frames.append({
                'video_uuid': 'test', 'frame_number': i, 'image_path': image,
                'width': 128, 'height': 96,
                'annotations': AnnotationData(classifications=['cat']),
            })

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        cleanup_description('z2yy_imp_')

    def _export_import(self, key, frames=None, class_list=None):
        exporter = formats.get_exporter(key)
        importer = formats.get_importer(key)
        out = os.path.join(self.tmp, 'roundtrip', key)
        exporter.export(
            out, frames or self.frames,
            class_list or ['car', 'road', 'lane', 'defect', 'sign', 'truck'],
            save_media=True,
            attribute_schemas={'car': [{'name': 'ocr_text', 'input_type': 'text'}]},
            annotation_type='mixed',
        )
        bundle = importer.parse(out)
        self.assertTrue(bundle.sequences, key)
        sequence = bundle.sequences[0]
        self.assertTrue(sequence.frames, key)
        return bundle, sequence

    def test_registry_breadth(self):
        self.assertGreaterEqual(formats.format_count(), 35)
        self.assertGreaterEqual(len(formats.get_import_formats()), 35)
        self.assertGreaterEqual(len(formats.get_export_formats()), 30)
        for required in ('cvat_xml', 'cvat_json', 'mot', 'kitti_2d', 'kitti_3d',
                         'kitti_tracking', 'cityscapes', 'imagenet', 'tfrecord',
                         'coco_instances', 'voc_detection', 'yolo', 'labelme',
                         'open_images', 'wider_face', 'via', 'supervisely',
                         'z2yy_json', 'generic_csv'):
            self.assertIn(required, formats.IMPORTERS, required)
        required_exporters = ('cvat_xml', 'cvat_json', 'mot', 'kitti_2d', 'kitti_3d',
                              'cityscapes', 'imagenet', 'tfrecord', 'coco_instances',
                              'voc_detection', 'yolo', 'labelme')
        for required in required_exporters:
            self.assertIn(required, formats.EXPORTERS, required)

    def test_native_required_formats_roundtrip(self):
        required = ('cvat_xml', 'cvat_json', 'mot', 'kitti_2d', 'kitti_3d',
                    'cityscapes', 'imagenet', 'via', 'supervisely',
                    'generic_csv', 'z2yy_json')
        for key in required:
            with self.subTest(format=key):
                bundle, sequence = self._export_import(key)
                self.assertTrue(sequence.frames, key)
                if key not in ('imagenet',):
                    self.assertTrue(any(f.objects for f in sequence.frames), key)

    def test_datumaro_required_formats_roundtrip(self):
        cases = {
            'coco_instances': self.frames,
            'coco_keypoints': self.frames,
            'coco_panoptic': self.frames,
            'coco_captions': self.classification_frames,
            'voc_detection': self.frames,
            'voc_segmentation': self.frames,
            'voc_classification': self.classification_frames,
            'yolo': self.frames,
            'yolo_ultralytics': self.frames,
            'labelme': self.frames,
            'open_images': self.frames,
            'wider_face': self.frames,
            'tfrecord': self.frames,
            'datumaro': self.frames,
            'cifar': self.classification_frames,
            'mnist': self.classification_frames,
            'lfw': self.classification_frames,
            'vgg_face2': self.classification_frames,
            'camvid': self.frames,
            'icdar_text_localization': self.frames,
            'icdar_word_recognition': self.classification_frames,
            'arrow': self.frames,
        }
        for key, frames in cases.items():
            with self.subTest(format=key):
                bundle, sequence = self._export_import(key, frames=frames)
                self.assertTrue(sequence.frames, key)

    def test_cvat_video_track_mode_roundtrip(self):
        # Add track ids + a track-level attribute, export CVAT video XML, re-import.
        frames = []
        for i, image in enumerate(self.images):
            ann = sample_annotations()
            for obj in ann.objects:
                obj.id = f'{obj.id}_{i}'
            ann.objects[0].track_id = 7
            ann.objects[0].attributes['ocr_text'] = 'TRACK-7'
            frames.append({'video_uuid': 'v', 'frame_number': i, 'image_path': image,
                           'width': 128, 'height': 96, 'annotations': ann})
        out = os.path.join(self.tmp, 'cvat_video')
        formats.get_exporter('cvat_xml').export(
            out, frames, ['car', 'road', 'lane', 'defect', 'sign', 'truck'],
            save_media=True, cvat_mode='video',
            attribute_schemas={'car': [{'name': 'ocr_text', 'input_type': 'text'}]})
        with open(os.path.join(out, 'annotations.xml'), 'r', encoding='utf-8') as fh:
            xml = fh.read()
        self.assertIn('<track', xml)
        self.assertIn('frame="0"', xml)
        bundle = formats.get_importer('cvat_xml').parse(out)
        seq = bundle.sequences[0]
        self.assertEqual(len(seq.frames), 3)
        boxes = [o for f in seq.frames for o in f.objects if o.track_id == 7]
        self.assertEqual(len(boxes), 3)
        self.assertTrue(all(o.attributes.get('ocr_text') == 'TRACK-7' for o in boxes))

    def test_kitti_tracking_import_fixture(self):
        root = os.path.join(self.tmp, 'kitti_tracking')
        os.makedirs(os.path.join(root, 'label_02'), exist_ok=True)
        os.makedirs(os.path.join(root, 'image_02', '0000'), exist_ok=True)
        for i, image in enumerate(self.images):
            shutil.copy2(image, os.path.join(root, 'image_02', '0000', f'{i:06d}.png'))
        with open(os.path.join(root, 'label_02', '0000.txt'), 'w', encoding='utf-8') as fh:
            for frame in range(3):
                fh.write(f"{frame} 1 Car 0 0 0 10 10 50 40 1.5 1.6 3.9 2.0 1.5 20.0 0.1\n")
        bundle = formats.get_importer('kitti_tracking').parse(root)
        self.assertEqual(len(bundle.sequences), 1)
        seq = bundle.sequences[0]
        cuboids = [o for f in seq.frames for o in f.objects if o.type == 'cuboid']
        self.assertEqual(len(cuboids), 3)
        self.assertTrue(all(o.track_id == 1 for o in cuboids))
        self.assertEqual(len(seq.frames), 3)

    def test_autodetect_formats(self):
        cases = [
            ('cvat_xml', self._export_to_file('cvat_xml', 'annotations.xml')),
            ('cvat_json', self._export_to_file('cvat_json', 'annotations.json')),
            ('mot', self._export_to_file('mot', 'gt/gt.txt')),
            ('cityscapes', self._export_to_file('cityscapes', None)),
            ('tfrecord', self._export_to_file('tfrecord', None)),
        ]
        for expected, path in cases:
            with self.subTest(path=path):
                detected = formats.detect_format(path)
                if expected == 'cvat_json':
                    self.assertIn(detected, ('cvat_json', 'via'))
                elif expected == 'mot':
                    self.assertIn(detected, ('mot', 'generic_csv'))
                else:
                    self.assertEqual(detected, expected)

    def _export_to_file(self, key, relative):
        out = os.path.join(self.tmp, 'detect', key)
        formats.get_exporter(key).export(
            out, self.frames, ['car', 'road', 'lane', 'defect', 'sign', 'truck'],
            save_media=True,
            attribute_schemas={'car': [{'name': 'ocr_text', 'input_type': 'text'}]})
        if relative:
            return os.path.join(out, relative)
        return out

    def test_import_service_attach_to_existing_indexed_video(self):
        description = f'z2yy_imp_target_{uuid.uuid4().hex[:6]}'
        video_uuid = create_indexed_project(description, frames=120)
        try:
            # Export a CVAT XML fixture from synthetic images.
            fixture = os.path.join(self.tmp, 'service_cvat')
            formats.get_exporter('cvat_xml').export(
                fixture, self.frames,
                ['car', 'road', 'lane', 'defect', 'sign', 'truck'],
                save_media=True,
                attribute_schemas={'car': [{'name': 'ocr_text', 'input_type': 'text'}]})
            result = import_service.import_from_source(
                'auto', fixture,
                {'target_video_uuid': video_uuid, 'merge_mode': 'replace'})
            self.assertTrue(result['success'])
            self.assertEqual(result['resolved_format'], 'cvat_xml')
            self.assertEqual(result['frames_imported'], 3)
            ann = database.get_frame_annotations(video_uuid, 0)
            self.assertEqual(len(ann['objects']), 6)
            self.assertTrue(any(o['type'] == 'ellipse' for o in ann['objects']))
            self.assertTrue(any(o['type'] == 'cuboid' for o in ann['objects']))
            self.assertEqual(ann['classifications'], ['day'])
            self.assertTrue(any(o.get('attributes', {}).get('ocr_text') == 'ABC-123'
                                for o in ann['objects']))
            schema = database.get_class_attribute_schema('car', video_uuid=video_uuid)
            self.assertEqual(schema[0]['name'], 'ocr_text')
        finally:
            cleanup_video(video_uuid)

    def test_import_service_create_project_from_image_sequence(self):
        description = f'z2yy_imp_new_{uuid.uuid4().hex[:6]}'
        fixture = os.path.join(self.tmp, 'service_via')
        formats.get_exporter('via').export(
            fixture, self.frames, ['car', 'road', 'lane', 'defect', 'sign', 'truck'],
            save_media=True, attribute_schemas={})
        result = import_service.import_from_source(
            'via', fixture, {'project_name': description})
        self.assertEqual(result['video_count'], 1)
        created = result['videos'][0]['video_uuid']
        try:
            video = database.get_video_entity(created)
            self.assertEqual(video['frame_count'], 3)
            self.assertEqual(video['status'], 'READY')
            ann = database.get_frame_annotations(created, 0)
            self.assertGreaterEqual(len(ann['objects']), 4)
            for i in range(3):
                self.assertTrue(os.path.exists(file_storage.get_frame_path(created, i)))
        finally:
            cleanup_video(created)

    def test_import_cvat_video_bundle_creates_indexed_project(self):
        from tests.helpers import make_video
        description = f'z2yy_imp_cvatvid_{uuid.uuid4().hex[:6]}'
        fixture = os.path.join(self.tmp, 'cvat_video_bundle')
        frames = []
        for i, image in enumerate(self.images):
            ann = sample_annotations()
            ann.objects[0].track_id = 3
            frames.append({'video_uuid': 'v', 'frame_number': i, 'image_path': image,
                           'width': 128, 'height': 96, 'annotations': ann})
        formats.get_exporter('cvat_xml').export(
            fixture, frames, ['car', 'road', 'lane', 'defect', 'sign', 'truck'],
            save_media=True, cvat_mode='video')
        # CVAT video bundle: raw video alongside annotations.xml, no images/.
        shutil.rmtree(os.path.join(fixture, 'images'), ignore_errors=True)
        make_video(os.path.join(fixture, 'movie.mp4'), frames=30, fps=10, gop=5)
        result = import_service.import_from_source(
            'cvat_xml', fixture, {'project_name': description})
        created = result['videos'][0]['video_uuid']
        try:
            video = database.get_video_entity(created)
            self.assertEqual(video['storage_mode'], 'video')
            self.assertEqual(video['frame_count'], 30)
            ann = database.get_frame_annotations(created, 0)
            self.assertEqual(len(ann['objects']), 6)
            self.assertTrue(any(o['type'] == 'cuboid' for o in ann['objects']))
            self.assertEqual(database.get_video_index(created)['frame_count'], 30)
        finally:
            cleanup_video(created)

    def test_dataset_pipeline_with_new_exporter_and_indexed_materialization(self):
        import background_tasks
        description = f'z2yy_imp_ds_{uuid.uuid4().hex[:6]}'
        video_uuid = create_frame_project(description, frames=3)
        try:
            database.bulk_save_frame_annotations(video_uuid, [
                (0, sample_annotations().to_json()),
                (1, sample_annotations().to_json()),
            ])
            dataset_uuid = database.create_dataset_entry(
                f'{description}_ds', [video_uuid], int(time.time() * 1000),
                export_format='cvat_xml')
            background_tasks.create_dataset_task(
                dataset_uuid, [video_uuid], 0, 0,
                export_format='cvat_xml', export_options={})
            dataset = database.get_dataset_entity(dataset_uuid)
            self.assertEqual(dataset['status'], 'READY', dataset.get('status_message'))
            self.assertTrue(os.path.exists(dataset['zip_path']))
            import zipfile
            with zipfile.ZipFile(dataset['zip_path']) as zf:
                names = zf.namelist()
                self.assertIn('annotations.xml', names)
                self.assertTrue(any(n.endswith('.jpg') for n in names))
            database.delete_dataset(dataset_uuid)
            file_storage.delete_dataset_files(dataset_uuid)
        finally:
            cleanup_video(video_uuid)

        # Indexed video: the dataset pipeline must decode required frames on demand.
        indexed = create_indexed_project(unique_desc('z2yy_imp_dsidx'), frames=60)
        try:
            ann = sample_annotations()
            database.bulk_save_frame_annotations(indexed, [(10, ann.to_json())])
            dataset_uuid = database.create_dataset_entry(
                unique_desc('z2yy_imp_dsidx_ds'), [indexed], int(time.time() * 1000),
                export_format='z2yy_json')
            background_tasks.create_dataset_task(
                dataset_uuid, [indexed], 0, 0,
                export_format='z2yy_json', export_options={})
            dataset = database.get_dataset_entity(dataset_uuid)
            self.assertEqual(dataset['status'], 'READY', dataset.get('status_message'))
            import zipfile
            with zipfile.ZipFile(dataset['zip_path']) as zf:
                names = zf.namelist()
                self.assertIn('annotations.json', names)
                payload = json.loads(zf.read('annotations.json').decode('utf-8'))
                self.assertEqual(len(payload['frames']), 1)
                frame = payload['frames'][0]
                self.assertEqual(frame['frame_number'], 10)
                self.assertEqual(len(frame['annotations']['objects']), 6)
                self.assertTrue(any(n.startswith('images/') and n.endswith('.jpg') for n in names))
            database.delete_dataset(dataset_uuid)
            file_storage.delete_dataset_files(dataset_uuid)
        finally:
            cleanup_video(indexed)


if __name__ == '__main__':
    unittest.main()
