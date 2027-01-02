"""R2 backend review residuals: real execution, isolated DB/storage."""
import itertools
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
import uuid
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Heavy optional deps not needed by the paths under test.
try:
    import torch  # noqa: F401
except ImportError:
    import importlib.abc
    import importlib.machinery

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

    class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] in ('torch', 'torchvision', 'skimage'):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            return _Stub(spec.name)

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _Finder())

import config
import database
import file_storage
from annotation_model import AnnotationData, AnnotationObject
from sqlalchemy import create_engine, text


def ann(objects, classifications=None):
    return AnnotationData(objects=objects,
                          classifications=classifications or []).to_json()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_r2_')
        cls.orig_engine = database.engine
        cls.orig_storage = config.STORAGE_DIR
        config.STORAGE_DIR = os.path.join(cls.tmp, 'storage')
        os.makedirs(config.STORAGE_DIR, exist_ok=True)
        cls.engine = create_engine(
            f"sqlite:///{os.path.join(cls.tmp, 'test.db')}")
        database.engine = cls.engine
        database.init_db()

    @classmethod
    def tearDownClass(cls):
        database.engine = cls.orig_engine
        config.STORAGE_DIR = cls.orig_storage
        cls.engine.dispose()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def make_video(self, annotation_type='mixed', frames=8,
                   labels=('car', 'truck', 'day'), storage_mode='frames'):
        vu = uuid.uuid4().hex
        with database.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO videos (video_uuid, description, video_filename,"
                " file_size, create_time_ms, status, width, height, fps,"
                " frame_count, extracted_frame_count, included_frame_count,"
                " labeled_frame_count, annotation_type, storage_mode,"
                " indexed_at_ms, index_status) VALUES (:u,:d,'v.mp4',0,0,"
                "'READY',640,480,30,:fc,:fc,:fc,0,:at,:sm,1000,'READY')"),
                {"u": vu, "d": f"r2_{vu[:10]}", "fc": frames,
                 "at": annotation_type, "sm": storage_mode})
            for fn in range(frames):
                conn.execute(text(
                    "INSERT INTO video_frames (video_uuid, frame_number,"
                    " bboxes_text, suggested_bboxes_text, tags,"
                    " annotations_json, include_frame_in_dataset, version)"
                    " VALUES (:u,:fn,'','','','',1,1)"),
                    {"u": vu, "fn": fn})
            for label in labels:
                conn.execute(text(
                    "INSERT INTO class_labels (video_uuid, label_name,"
                    " create_time_ms) VALUES (:u,:ln,0)"),
                    {"u": vu, "ln": label})
        return vu

    def set_frame(self, vu, fn, aj='', bt='', tags=''):
        with database.engine.begin() as conn:
            conn.execute(text(
                "UPDATE video_frames SET annotations_json=:aj,"
                " bboxes_text=:bt, tags=:tg WHERE video_uuid=:u"
                " AND frame_number=:fn"),
                {"aj": aj, "bt": bt, "tg": tags, "u": vu, "fn": fn})

    def frame_row(self, vu, fn):
        return database.get_frame_row(vu, fn)


class TestInterpolation(Base):
    def test_assign_smaller_side_dimension(self):
        from interpolation import _assign
        rng = random.Random(7)
        for n, m in [(2, 30), (30, 2), (1, 100), (12, 12)]:
            cost = [[rng.random() for _ in range(m)] for _ in range(n)]
            pairs = _assign(cost)
            self.assertEqual(len(pairs), min(n, m))
            self.assertEqual(len({i for i, _ in pairs}), len(pairs))
            self.assertEqual(len({j for _, j in pairs}), len(pairs))
        for n, m in [(4, 6), (6, 4)]:
            cost = [[rng.random() for _ in range(m)] for _ in range(n)]
            pairs = _assign(cost)
            if n <= m:
                best = min(sum(cost[i][p[i]] for i in range(n))
                           for p in itertools.permutations(range(m), n))
            else:
                best = min(sum(cost[p[j]][j] for j in range(m))
                           for p in itertools.permutations(range(n), m))
            self.assertAlmostEqual(
                sum(cost[i][j] for i, j in pairs), best, places=9)

    def test_invalid_interpolation_dropped_not_returned(self):
        from interpolation import interpolate_object
        cases = [
            ({'id': 'a', 'type': 'bbox', 'label': 'car',
              'bbox': [0, 0, 0.5, 10]},
             {'id': 'a', 'type': 'bbox', 'label': 'car',
              'bbox': [5, 0, 5.5, 10]}),
            ({'id': 'a', 'type': 'ellipse', 'label': 'car',
              'ellipse': {'cx': 10, 'cy': 10, 'rx': 0.2, 'ry': 5,
                          'rotation': 0}},
             {'id': 'a', 'type': 'ellipse', 'label': 'car',
              'ellipse': {'cx': 20, 'cy': 10, 'rx': 0.2, 'ry': 5,
                          'rotation': 0}}),
            ({'id': 'a', 'type': 'bbox', 'label': 'nan',
              'bbox': [0, 0, 10, 10]},
             {'id': 'a', 'type': 'bbox', 'label': 'nan',
              'bbox': [5, 0, 15, 10]}),
        ]
        for o1, o2 in cases:
            result, warnings = interpolate_object(o1, o2, 0.5)
            self.assertIsNone(result)
            self.assertTrue(any('dropped' in w for w in warnings))

    def test_plan_track_gap_ghost_and_corrupt(self):
        from interpolation import plan_track_gap_updates
        frames = [
            {'frame_number': 0,
             'annotations_json': ann([AnnotationObject(
                 id='x', type='bbox', label='car', bbox=[0, 0, 10, 10])]),
             'bboxes_text': '0,0,10,10,car,x\n50,50,60,60,car,ghost'},
            {'frame_number': 2,
             'annotations_json': ann([AnnotationObject(
                 id='x', type='bbox', label='car', bbox=[20, 0, 30, 10])]),
             'bboxes_text': '20,0,30,10,car,x'},
            {'frame_number': 4, 'annotations_json': '{corrupt',
             'bboxes_text': '0,0,10,10,car,y'},
            {'frame_number': 6, 'annotations_json': '',
             'bboxes_text': '0,0,10,10,car,y'},
            {'frame_number': 8, 'annotations_json': '',
             'bboxes_text': '20,0,30,10,car,y'},
        ]
        plan = plan_track_gap_updates(frames)
        self.assertEqual([(f, o) for f, o, _ in plan['planned']],
                         [(1, 'x'), (7, 'y')])
        self.assertTrue(any('corrupt' in w for w in plan['warnings']))
        self.assertTrue(any('ghost' in w for w in plan['warnings']))

    def test_ring_valid_cache_and_manual_gap_cap(self):
        from interpolation import _ring_is_valid, _ring_is_valid_cached
        ring = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        _ring_is_valid_cached.cache_clear()
        self.assertTrue(_ring_is_valid(ring))
        self.assertTrue(_ring_is_valid(ring))
        self.assertGreaterEqual(_ring_is_valid_cached.cache_info().hits, 1)
        import agent_hub
        with self.assertRaises(ValueError):
            agent_hub.handle_interpolate_bboxes({
                'video_uuid': 'v', 'start_frame': 0, 'end_frame': 5000,
                'class_name': 'car', 'start_bbox': [0, 0, 10, 10],
                'end_bbox': [20, 0, 30, 10], 'expected_version': 1})


class TestProjectionAndPrediction(Base):
    def test_subpixel_projection_and_comma_rejection(self):
        obj = AnnotationObject(id='a', type='bbox', label='car',
                               bbox=[10.6, 10.2, 11.6, 20.9])
        line = database._project_bboxes_text(AnnotationData(objects=[obj]))
        self.assertEqual(line, '10.6,10.2,11.6,20.9,car,a')
        bad = AnnotationObject(id='a,b', type='bbox', label='ca,r',
                               bbox=[0, 0, 10, 10])
        errors = bad.validate()
        self.assertTrue(any('comma' in e for e in errors))

    def test_validate_bboxes_text_rejections(self):
        from bbox_writer import validate_bboxes_text
        for bad in ('nan,0,10,20,car', 'inf,0,10,20,car',
                    '0,0,0.5,20,car', '0,0,10,10,nan',
                    '10,10,50,50,car,a\n10,10,50,50,car,a'):
            with self.assertRaises(ValueError, msg=bad):
                validate_bboxes_text(bad)

    def test_prediction_validation_alignment(self):
        from prediction_validation import (
            PredictionList, is_valid_polygon, is_valid_prediction,
            valid_holes)
        bowtie = [[0, 0], [10, 10], [10, 0], [0, 10]]
        self.assertFalse(is_valid_polygon(bowtie))
        self.assertEqual(valid_holes([bowtie]), [])
        self.assertFalse(is_valid_prediction(
            {'box': [0, 0, 10, 10], 'label': 'nan'}))
        self.assertTrue(is_valid_prediction(
            {'box': [0, 0, 10, 10], 'label': 'car'}))
        sliced = PredictionList([1, 2, 3], skipped_degenerate=2,
                                skipped_errors=1)[1:]
        self.assertEqual(list(sliced), [2, 3])
        self.assertEqual(sliced.skipped_degenerate, 2)
        self.assertEqual(sliced.skipped_errors, 1)


class TestNormalizeAndMaterialize(Base):
    def test_normalize_merges_tags_counts_ghost(self):
        aj = ann([AnnotationObject(id='x', type='bbox', label='car',
                                   bbox=[0, 0, 10, 10])],
                 classifications=['day'])
        _data, _aj, _bt, tags, report = database.normalize_frame_payload(
            aj, '0,0,10,10,car,x\n50,50,60,60,car,ghost',
            '["day", "night"]', 'mixed')
        self.assertEqual(report.get('merged_tag_classifications'), 1)
        self.assertEqual(report.get('bt_ghost_lines_dropped'), 1)
        self.assertEqual(json.loads(tags), ['day', 'night'])

    def test_pure_text_materialize_keeps_shape(self):
        vu = self.make_video(annotation_type='segmentation')
        suffix = '10;10|40;10|40;40|10;40'
        self.set_frame(vu, 0, bt=f'10,10,40,40,car,poly1,{suffix}')
        result = database.save_frame_tags(vu, 0, '["day"]')
        self.assertTrue(result['success'], result)
        data = AnnotationData.from_json(self.frame_row(vu, 0)['annotations_json'])
        self.assertEqual(data.objects[0].type, 'polygon')
        self.assertEqual(data.classifications, ['day'])

    def test_apply_atomic_materializes_pure_text(self):
        vu = self.make_video(annotation_type='obb')
        suffix = '10;10|40;10|40;40|10;40|0'
        self.set_frame(vu, 0, bt=f'10,10,40,40,car,obb1,{suffix}')

        def mut(data):
            data.classifications.append('day')
            return data
        result = database.apply_atomic_frame_updates([(vu, 0, 1, mut)])
        self.assertTrue(result['success'], result)
        data = AnnotationData.from_json(self.frame_row(vu, 0)['annotations_json'])
        self.assertEqual(data.objects[0].type, 'obb')


class TestAIWritePaths(Base):
    def test_convert_suggestions_corrupt_and_pure_text(self):
        vu = self.make_video(annotation_type='detection')
        # Pure bt + tags frame: existing box and tag survive.
        self.set_frame(vu, 0, bt='0,0,10,10,car,old1', tags='["day"]')
        result = database.convert_suggestions_to_formal_annotations(
            vu, 0, '20,20,40,40,truck')
        self.assertTrue(result['success'], result)
        data = AnnotationData.from_json(self.frame_row(vu, 0)['annotations_json'])
        self.assertEqual({o.label for o in data.objects}, {'car', 'truck'})
        self.assertEqual(data.classifications, ['day'])
        # Corrupt frame: fail, keep corrupt payload untouched.
        self.set_frame(vu, 1, aj='{corrupt', bt='0,0,10,10,car,old1')
        result = database.convert_suggestions_to_formal_annotations(
            vu, 1, '20,20,40,40,truck')
        self.assertFalse(result['success'])
        self.assertEqual(self.frame_row(vu, 1)['annotations_json'], '{corrupt')
        # Tags-only frame in segmentation mode: a box-only suggestion
        # has no real polygon, so it is skipped + counted instead of
        # becoming a rectangle polygon; the tag stays untouched.
        vu2 = self.make_video(annotation_type='segmentation')
        self.set_frame(vu2, 0, tags='["day"]')
        result = database.convert_suggestions_to_formal_annotations(
            vu2, 0, '20,20,40,40,car')
        self.assertTrue(result['success'], result)
        self.assertEqual(result['converted'], 0, result)
        self.assertEqual(result['skipped_degenerate'], 1, result)
        data, load_err = database.load_frame_ann_data(vu2, 0, 'segmentation')
        self.assertIsNone(load_err)
        self.assertEqual(data.classifications, ['day'])
        self.assertEqual(len(data.objects), 0)

    def test_apply_class_corrupt_frame_skipped_counted(self):
        import background_tasks
        vu = self.make_video(annotation_type='detection', frames=2)
        self.set_frame(vu, 0, aj='{corrupt', bt='0,0,10,10,car,old1')
        self.set_frame(vu, 1, bt='0,0,10,10,car,old2', tags='["day"]')
        for fn in range(2):
            file_storage.save_frame_image(vu, fn, b'\xff\xd8fake')
        orig_predict = background_tasks.ai_models.predict_by_class_text
        background_tasks.ai_models.predict_by_class_text = (
            lambda v, f, c, confidence_threshold=None:
            [{'box': [20, 20, 40, 40]}])
        try:
            background_tasks.apply_class_to_videos_task(
                'task-r2', [vu], 'truck', 0.5, None)
        finally:
            background_tasks.ai_models.predict_by_class_text = orig_predict
        session = background_tasks.batch_apply_sessions['task-r2']
        self.assertEqual(session.get('frame_errors'), 1)
        self.assertEqual(self.frame_row(vu, 0)['annotations_json'], '{corrupt')
        data = AnnotationData.from_json(self.frame_row(vu, 1)['annotations_json'])
        self.assertEqual({o.label for o in data.objects}, {'car', 'truck'})
        self.assertEqual(data.classifications, ['day'])


    def test_apply_pose_corrupt_frame_skipped_counted(self):
        import background_tasks
        import gkdt_tasks
        from prediction_validation import PredictionList
        vu = self.make_video(annotation_type='pose', frames=2)
        self.set_frame(vu, 0, aj='{corrupt')
        self.set_frame(vu, 1, tags='["day"]')
        for fn in range(2):
            file_storage.save_frame_image(vu, fn, b'\xff\xd8fake')
        orig = gkdt_tasks.predict_sam3_gkdt_batch_pose
        gkdt_tasks.predict_sam3_gkdt_batch_pose = lambda **kw: PredictionList(
            [{'id': 'p1', 'type': 'keypoint', 'label': 'person',
              'keypoints': [{'name': 'a', 'x': 1, 'y': 2, 'v': 2}]}],
            skipped_errors=1)
        try:
            background_tasks.apply_pose_class_to_videos_task(
                'task-r2-pose', [vu], 'person', 0.5, None)
        finally:
            gkdt_tasks.predict_sam3_gkdt_batch_pose = orig
        session = background_tasks.batch_apply_sessions['task-r2-pose']
        self.assertGreaterEqual(session.get('frame_errors', 0), 1)
        self.assertEqual(self.frame_row(vu, 0)['annotations_json'], '{corrupt')
        data = AnnotationData.from_json(self.frame_row(vu, 1)['annotations_json'])
        self.assertEqual(data.classifications, ['day'])
        self.assertEqual(len(data.objects), 1)


class TestTrackingSave(Base):
    def test_retained_affine_and_holes_follow(self):
        vu = self.make_video()
        poly = AnnotationObject(
            id='p1', type='polygon', label='car',
            points=[[10, 10], [30, 10], [30, 30], [10, 30]],
            holes=[[[15, 15], [20, 15], [20, 20], [15, 20]]],
            bbox=[10, 10, 30, 30])
        self.set_frame(vu, 0, aj=ann([poly]))
        result = database.save_frame_bboxes(vu, 0, '110,60,150,80,car,p1')
        self.assertTrue(result['success'], result)
        data = AnnotationData.from_json(self.frame_row(vu, 0)['annotations_json'])
        moved = data.objects[0]
        self.assertEqual(moved.points[0], [110.0, 60.0])
        self.assertEqual(moved.points[2], [150.0, 80.0])
        self.assertEqual(moved.holes[0][0], [120.0, 65.0])
        # Extra replaces outer ring without holes: holes follow.
        suffix = '200;200|240;200|240;240|200;240'
        result = database.save_frame_bboxes(
            vu, 0, f'200,200,240,240,car,p1,{suffix}')
        self.assertTrue(result['success'], result)
        data = AnnotationData.from_json(self.frame_row(vu, 0)['annotations_json'])
        self.assertEqual(data.objects[0].holes[0][0], [210.0, 210.0])

    def test_idless_dedupe_tolerance_and_degenerate_count(self):
        vu = self.make_video()
        box = AnnotationObject(id='keep', type='bbox', label='car',
                               bbox=[10.4, 10.4, 30.4, 30.4],
                               attributes={'color': 'red'})
        self.set_frame(vu, 0, aj=ann([box]))
        result = database.save_frame_bboxes(
            vu, 0, '10,10,30,30,car\n10,10,30,30,car\n0,0,0,10,car')
        self.assertTrue(result['success'], result)
        self.assertEqual(result.get('skipped_degenerate'), 1)
        data = AnnotationData.from_json(self.frame_row(vu, 0)['annotations_json'])
        self.assertEqual(len(data.objects), 1)
        self.assertEqual(data.objects[0].id, 'keep')
        self.assertEqual(data.objects[0].attributes.get('color'), 'red')
        # All-degenerate command leaves the frame unchanged.
        result = database.save_frame_bboxes(vu, 0, '0,0,0,10,car')
        self.assertTrue(result['success'], result)
        self.assertEqual(result.get('skipped_degenerate'), 1)
        data = AnnotationData.from_json(self.frame_row(vu, 0)['annotations_json'])
        self.assertEqual(len(data.objects), 1)


class TestCountsAndBulk(Base):
    def test_count_frame_files_dedupes_numbers(self):
        vu = uuid.uuid4().hex
        frame_dir = file_storage.get_frame_dir(vu)
        os.makedirs(frame_dir, exist_ok=True)
        for name, data in [('frame_00001.jpg', b'x'), ('frame_1.png', b'y'),
                           ('frame_00002.jpg', b''),
                           ('frame_00003.webp', b'z')]:
            with open(os.path.join(frame_dir, name), 'wb') as fh:
                fh.write(data)
        self.assertEqual(file_storage.count_frame_files(vu), 2)

    def test_save_frame_image_atomic_and_zero_byte_stable(self):
        vu = uuid.uuid4().hex
        path = file_storage.save_frame_image(vu, 0, b'hello')
        with open(path, 'rb') as fh:
            self.assertEqual(fh.read(), b'hello')
        self.assertFalse(any('.tmp' in n for n in
                             os.listdir(os.path.dirname(path))))
        zero = file_storage.get_frame_path(vu, 1)
        open(zero, 'wb').close()
        file_storage.ensure_frame_image(vu, 1)
        self.assertTrue(os.path.exists(zero))  # fresh: write in flight
        old = time.time() - 30
        os.utime(zero, (old, old))
        file_storage.ensure_frame_image(vu, 1)
        self.assertFalse(os.path.exists(zero))

    def test_bulk_rebuild_labels_false_invariant(self):
        vu = self.make_video()
        database.bulk_save_frame_annotations(vu, [(0, ann([
            AnnotationObject(id='a', type='bbox', label='car',
                             bbox=[0, 0, 10, 10])]))])
        written = database.bulk_save_frame_annotations(
            vu, [(0, ann([AnnotationObject(
                id='b', type='bbox', label='unregistered-x',
                bbox=[0, 0, 10, 10])]))], rebuild_labels=False)
        self.assertEqual(written, 1)
        with database.engine.connect() as conn:
            labels = [r[0] for r in conn.execute(text(
                "SELECT fl.label_name FROM frame_labels fl"
                " JOIN video_frames vf ON vf.frame_id=fl.frame_id"
                " WHERE vf.video_uuid=:u"), {"u": vu}).fetchall()]
            registry = [r[0] for r in conn.execute(text(
                "SELECT label_name FROM class_labels WHERE video_uuid=:u"),
                {"u": vu}).fetchall()]
        self.assertEqual(labels, [])  # stale 'car' gone, unregistered out
        self.assertNotIn('unregistered-x', registry)
        self.assertEqual(
            database.get_video_entity(vu)['labeled_frame_count'], 1)

    def test_unique_frame_index_migration_dedupes(self):
        vu = self.make_video(frames=2)
        with database.engine.begin() as conn:
            conn.execute(text("DROP INDEX IF EXISTS uq_video_frames_uuid_frame"))
            conn.execute(text(
                "INSERT INTO video_frames (video_uuid, frame_number,"
                " bboxes_text, suggested_bboxes_text, tags,"
                " annotations_json, include_frame_in_dataset, version)"
                " VALUES (:u,0,'','','','',1,1)"), {"u": vu})
        database.migrate_db()
        with database.engine.connect() as conn:
            count = conn.execute(text(
                "SELECT COUNT(*) FROM video_frames WHERE video_uuid=:u"
                " AND frame_number=0"), {"u": vu}).scalar()
            indexes = [r[1] for r in conn.execute(
                text("PRAGMA index_list(video_frames)")).fetchall()]
        self.assertEqual(count, 1)
        self.assertIn('uq_video_frames_uuid_frame', indexes)

    def test_labeled_definition_consistent(self):
        self.assertFalse(database.frame_row_is_labeled(
            '{"objects":[],"classifications":[]}',
            '0,0,9,9,car,ghost', ''))
        self.assertTrue(database.frame_row_is_labeled(
            '', '0,0,9,9,car,x', ''))
        self.assertTrue(database.frame_row_is_labeled('{corrupt', '', ''))
        self.assertTrue(database.frame_row_is_labeled('', '', '["day"]'))
        self.assertFalse(database.frame_row_is_labeled('', '', '[]'))


class TestGopLocks(Base):
    def _service(self):
        from video_index.service import VideoIndexService
        svc = VideoIndexService.__new__(VideoIndexService)
        svc._manifest_lock = threading.RLock()
        svc._manifests = {}
        svc._video_locks = {}
        svc._chunk_locks = {}
        svc._generations = {}
        return svc

    def test_chunk_and_warm_block_on_video_lock(self):
        svc = self._service()
        svc._get_chunk_bytes_locked = lambda vu, idx, allow_disk=True: b'chunk'
        lock = svc.video_lock('vid1')
        lock.acquire()
        done = []
        thread = threading.Thread(
            target=lambda: done.append(svc.get_chunk_bytes('vid1', 0)))
        thread.start()
        thread.join(timeout=0.3)
        self.assertTrue(thread.is_alive())
        self.assertEqual(done, [])
        lock.release()
        thread.join(timeout=5)
        self.assertEqual(done, [b'chunk'])

    def test_manifest_stale_writeback_rejected(self):
        svc = self._service()
        stale, fresh = object(), object()
        calls = []

        def fake_load(vu):
            calls.append(vu)
            if len(calls) == 1:
                svc.invalidate(vu)  # source swap mid-load
                return stale
            return fresh
        svc._try_load = fake_load
        svc.memory = types.SimpleNamespace(invalidate_video=lambda vu: None)
        svc.disk = types.SimpleNamespace(invalidate_video=lambda vu: None)
        result = svc.get_manifest('vid2')
        self.assertIs(result, fresh)
        self.assertIs(svc._manifests['vid2'], fresh)

    def test_delete_derived_frames_all_extensions(self):
        svc = self._service()
        vu = uuid.uuid4().hex
        frame_dir = file_storage.get_frame_dir(vu)
        os.makedirs(frame_dir, exist_ok=True)
        for name in ('frame_00001.jpg', 'frame_00002.png',
                     'frame_00003.webp', 'frame_00009.png'):
            with open(os.path.join(frame_dir, name), 'wb') as fh:
                fh.write(b'x')
        removed = svc._delete_derived_frames(vu, 5)
        self.assertEqual(removed, 3)
        self.assertEqual(os.listdir(frame_dir), ['frame_00009.png'])


class TestRestore(Base):
    def _bundle(self, vu, arcs):
        entities = {'videos': [{
            'video_uuid': vu, 'description': f'restored_{vu[:6]}',
            'video_filename': 'v.mp4', 'file_size': 10,
            'create_time_ms': 0, 'status': 'READY', 'width': 640,
            'height': 480, 'fps': 30, 'frame_count': 4,
            'extracted_frame_count': 0, 'included_frame_count': 4,
            'labeled_frame_count': 0, 'annotation_type': 'mixed',
            'storage_mode': 'video', 'indexed_at_ms': 1000,
            'chunk_size': 16, 'index_status': 'READY'}],
            'tasks': [], 'datasets': [], 'class_labels': {},
            'review_logs': []}
        path = os.path.join(self.tmp, f'bundle_{vu[:6]}.zip')
        with zipfile.ZipFile(path, 'w') as zf:
            zf.writestr('manifest.json', json.dumps(
                {'format': 'z2yy_backup', 'version': 1, 'checksums': {}}))
            zf.writestr('entities.json', json.dumps(entities))
            for name, data in arcs.items():
                zf.writestr(name, data)
        return path

    def test_source_replaced_drops_preserved_and_stale_index(self):
        import backup_restore
        vu = self.make_video(storage_mode='video', frames=4)
        self.set_frame(vu, 1, aj=ann([AnnotationObject(
            id='old', type='bbox', label='car', bbox=[0, 0, 10, 10])]))
        index_dir = os.path.join(config.STORAGE_DIR, 'video_index', vu)
        os.makedirs(index_dir, exist_ok=True)
        with open(os.path.join(index_dir, 'manifest.jsonl'), 'wb') as fh:
            fh.write(b'old-index')
        path = self._bundle(vu, {f'data/videos/{vu}.mp4': b'new-video-bytes'})
        result = backup_restore.restore_backup(
            '', zip_path=path,
            options={'conflict_policy': 'overwrite',
                     'verify_checksums': False, 'restore_media': True})
        self.assertTrue(result['success'], result)
        self.assertTrue(any('preserved local annotated' in w
                            for w in result['warnings']), result['warnings'])
        self.assertTrue(any('no index files' in w
                            for w in result['warnings']))
        self.assertFalse(os.path.exists(
            os.path.join(index_dir, 'manifest.jsonl')))
        row = self.frame_row(vu, 1)
        self.assertFalse((row['annotations_json'] or '').strip())
        self.assertEqual(
            database.get_video_entity(vu)['index_status'], 'FAILED')
        with open(file_storage.get_video_path(vu), 'rb') as fh:
            self.assertEqual(fh.read(), b'new-video-bytes')

    def test_index_only_archive_removes_old_video(self):
        import backup_restore
        vu = self.make_video(storage_mode='video', frames=4)
        video_path = file_storage.get_video_path(vu)
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        with open(video_path, 'wb') as fh:
            fh.write(b'old-video')
        path = self._bundle(vu, {
            f'data/video_index/{vu}/manifest.jsonl': b'new-index'})
        result = backup_restore.restore_backup(
            '', zip_path=path,
            options={'conflict_policy': 'overwrite',
                     'verify_checksums': False, 'restore_media': True})
        self.assertTrue(result['success'], result)
        self.assertTrue(any('no video file' in w
                            for w in result['warnings']))
        self.assertFalse(os.path.exists(video_path))
        self.assertEqual(
            database.get_video_entity(vu)['index_status'], 'FAILED')

    def test_atomic_write_bytes(self):
        import backup_restore
        dest = os.path.join(self.tmp, 'sub', 'file.bin')
        backup_restore._atomic_write_bytes(dest, b'data')
        with open(dest, 'rb') as fh:
            self.assertEqual(fh.read(), b'data')
        self.assertEqual(os.listdir(os.path.dirname(dest)), ['file.bin'])


class TestDatasetGather(Base):
    def _dataset(self, vu, fmt='yolo_v8_detect'):
        return database.create_dataset_entry(
            f'ds_{uuid.uuid4().hex[:8]}', [vu], int(time.time() * 1000),
            eval_percent=0, test_percent=0, export_format=fmt)

    def test_gather_ghost_corrupt_and_tags(self):
        import background_tasks
        vu = self.make_video(annotation_type='detection', frames=4)
        for fn in range(4):
            file_storage.save_frame_image(vu, fn, b'\xff\xd8fake-jpeg')
        # Frame 0: empty aj + ghost bt -> not labeled.
        self.set_frame(vu, 0, aj='{"objects":[],"classifications":[]}',
                       bt='0,0,10,10,car,ghost')
        # Frame 1: real annotation.
        self.set_frame(vu, 1, aj=ann([AnnotationObject(
            id='a', type='bbox', label='car', bbox=[0, 0, 10, 10])]))
        # Frame 2: corrupt aj + bt -> skipped, bt not resurrected.
        self.set_frame(vu, 2, aj='{corrupt', bt='0,0,10,10,car,ghost2')
        # Frame 3: pure bt -> materialized.
        self.set_frame(vu, 3, bt='5,5,20,20,truck,pure1')
        ds = self._dataset(vu)
        background_tasks.create_dataset_task(
            ds, [vu], 0, 0, export_format='yolo_v8_detect',
            export_options={'include_background': False,
                            'save_media': False})
        entity = database.get_dataset_entity(ds)
        self.assertEqual(entity['status'], 'READY', entity)
        self.assertIn('malformed', entity['status_message'])
        with zipfile.ZipFile(entity['zip_path']) as zf:
            labels = [n for n in zf.namelist()
                      if n.endswith('.txt') and 'labels' in n]
        self.assertEqual(len(labels), 2, labels)

    def test_materialize_failure_frame_not_exported(self):
        import background_tasks
        vu = self.make_video(annotation_type='detection', frames=2,
                             storage_mode='video')
        self.set_frame(vu, 0, aj=ann([AnnotationObject(
            id='a', type='bbox', label='car', bbox=[0, 0, 10, 10])]))
        ds = self._dataset(vu)
        background_tasks.create_dataset_task(
            ds, [vu], 0, 0, export_format='yolo_v8_detect',
            export_options={'include_background': False,
                            'save_media': True})
        entity = database.get_dataset_entity(ds)
        self.assertEqual(entity['status'], 'FAILED', entity)

    def test_auto_cleanup_keeps_tags_only_frame(self):
        import background_tasks
        import settings_manager
        vu = self.make_video(annotation_type='detection', frames=3)
        for fn in range(3):
            file_storage.save_frame_image(vu, fn, b'\xff\xd8fake-jpeg')
        self.set_frame(vu, 0, aj=ann([AnnotationObject(
            id='a', type='bbox', label='car', bbox=[0, 0, 10, 10])]))
        self.set_frame(vu, 1, tags='["day"]')
        ds = self._dataset(vu)
        orig = settings_manager.load_settings
        settings_manager.load_settings = lambda: {
            **orig(), 'auto_cleanup_frames': True}
        try:
            background_tasks.create_dataset_task(
                ds, [vu], 0, 0, export_format='yolo_v8_detect',
                export_options={'include_background': False,
                                'save_media': False})
        finally:
            settings_manager.load_settings = orig
        self.assertTrue(os.path.exists(file_storage.get_frame_path(vu, 1)))
        self.assertFalse(os.path.exists(file_storage.get_frame_path(vu, 2)))


class TestGkdtErrors(Base):
    def test_exception_not_counted_degenerate(self):
        import gkdt_tasks
        import ultralytics_sam_tasks
        orig_query = ultralytics_sam_tasks.sam3_query_frame
        orig_pose = gkdt_tasks.predict_pose_from_text
        ultralytics_sam_tasks.sam3_query_frame = lambda **kw: [
            {'box': [0, 0, 10, 10], 'score': 0.9},
            {'box': None, 'score': 0.5}]

        def boom(**kw):
            raise RuntimeError('model exploded')
        gkdt_tasks.predict_pose_from_text = boom
        try:
            result = gkdt_tasks.predict_sam3_gkdt_batch_pose(
                'vid', 0, 'car')
        finally:
            ultralytics_sam_tasks.sam3_query_frame = orig_query
            gkdt_tasks.predict_pose_from_text = orig_pose
        self.assertEqual(len(result), 0)
        self.assertEqual(result.skipped_errors, 1)
        self.assertEqual(result.skipped_degenerate, 1)


if __name__ == '__main__':
    unittest.main()
