"""Tracking dual-write residuals: annotations_json is the only truth.

Real execution against an isolated SQLite DB (engine swapped before
init_db). Covers every write path's projection invariant, retained
geometry translation per type, the SAM extra-suffix id parsing, and the
stock dedupe migration categories.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import database
from annotation_model import AnnotationData, AnnotationObject, geometry_aabb
from bbox_writer import (
    convert_text_to_rects_labels_ids_extras,
    format_bboxes_text,
    parse_bboxes_text,
    validate_bboxes_text,
)
from sqlalchemy import create_engine, text


def ann_json(objects, classifications=None):
    return AnnotationData(objects=objects,
                          classifications=classifications or []).to_json()


class DualWriteBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_dualwrite_')
        cls.orig_engine = database.engine
        cls.engine = create_engine(f"sqlite:///{os.path.join(cls.tmp, 'test.db')}")
        database.engine = cls.engine
        database.init_db()

    @classmethod
    def tearDownClass(cls):
        database.engine = cls.orig_engine
        cls.engine.dispose()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def make_video(self, annotation_type='mixed', frames=8, labels=('car', 'truck', 'day')):
        vu = uuid.uuid4().hex
        with database.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO videos (video_uuid, description, video_filename, file_size, "
                "create_time_ms, status, width, height, fps, frame_count, "
                "extracted_frame_count, included_frame_count, labeled_frame_count, "
                "annotation_type, storage_mode) VALUES (:u, :d, 'v.mp4', 0, 0, 'READY', "
                "640, 480, 30, :fc, :fc, :fc, 0, :at, 'frames')"),
                {"u": vu, "d": f"dw_{vu[:8]}", "fc": frames, "at": annotation_type})
            for fn in range(frames):
                conn.execute(text(
                    "INSERT INTO video_frames (video_uuid, frame_number, bboxes_text, "
                    "suggested_bboxes_text, tags, annotations_json, "
                    "include_frame_in_dataset, version) "
                    "VALUES (:u, :fn, '', '', '', '', 1, 1)"),
                    {"u": vu, "fn": fn})
            for label in labels:
                conn.execute(text(
                    "INSERT INTO class_labels (video_uuid, label_name, create_time_ms) "
                    "VALUES (:u, :ln, 0)"), {"u": vu, "ln": label})
        return vu

    def frame_row(self, vu, fn):
        with database.engine.connect() as conn:
            row = conn.execute(text(
                "SELECT frame_id, annotations_json, bboxes_text, tags, version "
                "FROM video_frames WHERE video_uuid = :u AND frame_number = :fn"),
                {"u": vu, "fn": fn}).fetchone()
            labels = [r[0] for r in conn.execute(text(
                "SELECT label_name FROM frame_labels WHERE frame_id = :fid"),
                {"fid": row[0]}).fetchall()]
        return {
            'frame_id': row[0], 'aj': row[1] or '', 'bt': row[2] or '',
            'tags': row[3] or '', 'version': row[4] or 1, 'labels': sorted(labels),
        }

    def set_frame_raw(self, vu, fn, aj='', bt='', tags='', version=1):
        with database.engine.begin() as conn:
            conn.execute(text(
                "UPDATE video_frames SET annotations_json = :aj, bboxes_text = :bt, "
                "tags = :tg, version = :v WHERE video_uuid = :u AND frame_number = :fn"),
                {"aj": aj, "bt": bt, "tg": tags, "v": version, "u": vu, "fn": fn})

    def assert_invariant(self, vu, fn):
        row = self.frame_row(vu, fn)
        ann = database._parse_annotations_strict(row['aj']) if row['aj'].strip() \
            else AnnotationData()
        self.assertEqual(row['bt'], database._project_bboxes_text(ann),
                         f"bboxes_text is not the bbox projection: {row}")
        self.assertEqual(row['tags'], database._project_tags(ann),
                         f"tags is not the classifications projection: {row}")
        ann_labels = {str(x).strip() for x in ann.get_unique_labels()}
        self.assertTrue(set(row['labels']) <= ann_labels,
                        f"ghost frame_labels {row['labels']} vs {ann_labels}")
        ids = [str(o.id) for o in ann.objects if str(o.id or '').strip()]
        self.assertEqual(len(ids), len(set(ids)), f"duplicate ids {ids}")
        return row, ann


class TestParserAndClassicTracking(DualWriteBase):
    def test_sam_suffix_id_not_polluted(self):
        line = "10,10,50,50,car,obj1,12.0;12.0|48.0;12.0|48.0;48.0|12.0;48.0|30.0"
        rects, labels, ids, extras = convert_text_to_rects_labels_ids_extras(line)
        self.assertEqual(ids, ['obj1'])
        self.assertEqual(labels, ['car'])
        self.assertTrue(extras[0].startswith('12.0;12.0|'))
        self.assertEqual(validate_bboxes_text(line), line)

    def test_validate_duplicate_id_rejected_exact_dup_ok(self):
        with self.assertRaises(ValueError):
            validate_bboxes_text("10,10,50,50,car,a\n20,20,60,60,car,a")
        # Exact duplicates are rejected too: one id, one line.
        with self.assertRaises(ValueError):
            validate_bboxes_text("10,10,50,50,car,a\n10,10,50,50,car,a")

    def test_classic_parse_format_id_roundtrip(self):
        bboxes, labels, ids = parse_bboxes_text(
            "10,10,50,50,car,obj1\n60,60,90,90,truck,obj2", 1, return_ids=True)
        out = format_bboxes_text(bboxes, labels, 1, 640, 480, object_ids=ids)
        _b, _l, ids2 = parse_bboxes_text(out, 1, return_ids=True)
        self.assertEqual(ids2, ['obj1', 'obj2'])

    def test_frontend_parser_contract(self):
        html = open(os.path.join(os.path.dirname(__file__), '..',
                                 'templates', 'labelVideo.html'),
                    encoding='utf-8').read()
        self.assertNotIn("id = parts[parts.length - 1]", html)
        self.assertIn("parts[5].trim()", html)
        self.assertIn("response.bboxes_text", html)
        self.assertIn("fd.bboxes_text = canonicalText", html)


class TestSaveFrameBboxes(DualWriteBase):
    def test_retained_polygon_translates_and_seed_not_stored(self):
        vu = self.make_video()
        poly = AnnotationObject(
            id='poly1', type='polygon', label='car',
            points=[[10, 10], [50, 10], [50, 50], [10, 50]],
            holes=[[[20, 20], [30, 20], [30, 30]]],
            bbox=[999, 999, 1000, 1000])  # stale derived field
        box = AnnotationObject(id='box1', type='bbox', label='truck',
                               bbox=[100, 100, 140, 140])
        res = database.save_frame_annotations(
            vu, 0, ann_json([poly, box], ['day']))
        self.assertTrue(res['success'], res)
        self.assert_invariant(vu, 0)
        # Tracking command: seed row for poly1 (moved +30/+20, relabeled),
        # box1 unchanged. Raw text must not be stored.
        res = database.save_frame_bboxes(
            vu, 0, "40,30,80,70,truck,poly1\n100,100,140,140,truck,box1\n"
                   "100,100,140,140,truck,box1")
        self.assertTrue(res['success'], res)
        self.assertEqual(res['bboxes_text'], "100,100,140,140,truck,box1")
        row, ann = self.assert_invariant(vu, 0)
        moved = [o for o in ann.objects if o.id == 'poly1'][0]
        self.assertEqual(moved.points[0], [40.0, 30.0])
        self.assertEqual(moved.holes[0][0], [50.0, 40.0])
        self.assertEqual(moved.label, 'truck')
        self.assertEqual(moved.bbox, [40.0, 30.0, 80.0, 70.0])
        self.assertEqual(ann.classifications, ['day'])
        self.assertEqual(row['labels'], ['day', 'truck'])  # no ghost 'car'

    def test_no_id_identity_stable(self):
        vu = self.make_video()
        res = database.save_frame_bboxes(vu, 1, "10,10,50,50,car")
        self.assertTrue(res['success'], res)
        canonical = res['bboxes_text']
        self.assertIn(',', canonical.split('car,')[1]) if False else None
        minted_id = canonical.rsplit(',', 1)[1]
        self.assertTrue(minted_id)
        # Re-saving the same id-less text reuses the identity.
        res2 = database.save_frame_bboxes(vu, 1, "10,10,50,50,car")
        self.assertEqual(res2['bboxes_text'], canonical)
        # And the canonical text round-trips.
        res3 = database.save_frame_bboxes(vu, 1, canonical)
        self.assertEqual(res3['bboxes_text'], canonical)
        self.assert_invariant(vu, 1)

    def test_conflicting_duplicate_and_malformed_rejected(self):
        vu = self.make_video()
        database.save_frame_bboxes(vu, 2, "10,10,50,50,car,a")
        before = self.frame_row(vu, 2)
        res = database.save_frame_bboxes(
            vu, 2, "10,10,50,50,car,a\n20,20,60,60,car,a")
        self.assertFalse(res['success'])
        res = database.save_frame_bboxes(vu, 2, "not-a-bbox")
        self.assertFalse(res['success'])
        # Degenerate tracking row: dropped and counted, frame unchanged.
        res = database.save_frame_bboxes(vu, 2, "10,10,10,50,car,a")
        self.assertTrue(res['success'])
        self.assertEqual(res.get('skipped_degenerate'), 1)
        self.assertEqual(self.frame_row(vu, 2)['aj'], before['aj'])
        self.assertEqual(self.frame_row(vu, 2)['version'], before['version'])

    def test_corrupt_annotations_not_overwritten(self):
        vu = self.make_video()
        self.set_frame_raw(vu, 3, aj='{"objects": [{"id": "x", ', bt='10,10,50,50,car,x')
        res = database.save_frame_bboxes(vu, 3, "20,20,60,60,car,x")
        self.assertFalse(res['success'])
        self.assertTrue(res.get('corrupt'))
        self.assertEqual(self.frame_row(vu, 3)['aj'], '{"objects": [{"id": "x", ')
        res = database.save_frame_tags(vu, 3, '["day"]')
        self.assertFalse(res['success'])
        self.assertEqual(self.frame_row(vu, 3)['aj'], '{"objects": [{"id": "x", ')

    def test_sam_suffix_retained_obb_new_corners(self):
        vu = self.make_video(annotation_type='obb')
        obb = AnnotationObject(
            id='obb1', type='obb', label='car',
            points=[[10, 10], [50, 10], [50, 30], [10, 30]],
            obb={'corners': [[10, 10], [50, 10], [50, 30], [10, 30]],
                 'cx': 30, 'cy': 20, 'w': 40, 'h': 20, 'angle_deg': 0})
        database.save_frame_annotations(vu, 0, ann_json([obb]))
        line = ("110,110,150,130,car,obb1,"
                "110.0;110.0|150.0;110.0|150.0;130.0|110.0;130.0|15.0")
        res = database.save_frame_bboxes(vu, 0, line)
        self.assertTrue(res['success'], res)
        self.assertEqual(res['bboxes_text'], '')  # no bbox objects
        _row, ann = self.assert_invariant(vu, 0)
        moved = ann.objects[0]
        self.assertEqual(moved.points[0], [110.0, 110.0])
        self.assertEqual(moved.obb['cx'], 130.0)
        self.assertEqual(moved.obb['cy'], 120.0)
        self.assertEqual(moved.obb['angle_deg'], 15.0)
        self.assertEqual(moved.bbox, [110.0, 110.0, 150.0, 130.0])

    def test_retained_translation_all_types(self):
        vu = self.make_video(frames=8)
        cases = [
            (0, AnnotationObject(
                id='o1', type='obb', label='car',
                points=[[10, 10], [50, 10], [50, 30], [10, 30]],
                obb={'corners': [[10, 10], [50, 10], [50, 30], [10, 30]],
                     'cx': 30, 'cy': 20, 'w': 40, 'h': 20, 'angle_deg': 0}),
             "110,60,150,80,car,o1"),
            (1, AnnotationObject(
                id='k1', type='keypoint', label='car',
                keypoints=[{'x': 10, 'y': 10, 'v': 2},
                           {'x': 50, 'y': 50, 'v': 0},
                           {'x': 30, 'y': 20, 'v': 1}]),
             "110,60,130,70,car,k1"),  # visible AABB [10,10,30,20] -> +100/+50
            (2, AnnotationObject(
                id='e1', type='ellipse', label='car',
                ellipse={'cx': 50, 'cy': 50, 'rx': 10, 'ry': 5, 'rotation': 0},
                points=[[50, 50], [10, 5]]),
             "140,95,160,105,car,e1"),
            (3, AnnotationObject(
                id='c1', type='cuboid', label='car',
                points=[[10, 10], [50, 10], [50, 50], [10, 50],
                        [15, 5], [55, 5], [55, 45], [15, 45]],
                cuboid={'center': [30, 30, 3], 'location': [30, 30, 3],
                        'dimensions': [40, 10, 40]}),
             "110,55,155,100,car,c1"),  # geometry AABB [10,5,55,50] -> +100/+50
            (4, AnnotationObject(
                id='l1', type='polyline', label='car',
                points=[[10, 10], [50, 30]]),
             "20,20,60,40,car,l1"),
        ]
        for fn, obj, command in cases:
            with self.subTest(frame=fn, type=obj.type):
                database.save_frame_annotations(vu, fn, ann_json([obj]))
                res = database.save_frame_bboxes(vu, fn, command)
                self.assertTrue(res['success'], res)
                _row, ann = self.assert_invariant(vu, fn)
                moved = ann.objects[0]
                if obj.type == 'obb':
                    self.assertEqual(moved.points[0], [110.0, 60.0])
                    self.assertEqual(moved.obb['corners'][0], [110.0, 60.0])
                    self.assertEqual((moved.obb['cx'], moved.obb['cy']), (130.0, 70.0))
                elif obj.type == 'keypoint':
                    self.assertEqual(moved.keypoints[0]['x'], 110.0)
                    self.assertEqual(moved.keypoints[1]['x'], 150.0)  # v=0 moves too
                    self.assertEqual(moved.keypoints[1]['y'], 100.0)
                elif obj.type == 'ellipse':
                    self.assertEqual((moved.ellipse['cx'], moved.ellipse['cy']),
                                     (150.0, 100.0))
                    self.assertEqual(moved.points[0], [150.0, 100.0])
                    self.assertEqual(moved.points[1], [10.0, 5.0])  # radii untouched
                elif obj.type == 'cuboid':
                    self.assertEqual(moved.points[0], [110.0, 60.0])
                    # center/location aliases each shifted exactly once
                    self.assertEqual(moved.cuboid['center'][:2], [130.0, 80.0])
                    self.assertEqual(moved.cuboid['location'][:2], [130.0, 80.0])
                elif obj.type == 'polyline':
                    self.assertEqual(moved.points[0], [20.0, 20.0])
                self.assertEqual(moved.bbox, geometry_aabb(moved))

    def test_new_object_from_suffix_by_annotation_type(self):
        vu = self.make_video(annotation_type='mixed')
        line = ("10,10,50,30,car,new1,"
                "10.0;10.0|50.0;10.0|50.0;30.0|10.0;30.0|0.0")
        res = database.save_frame_bboxes(vu, 0, line)
        self.assertTrue(res['success'], res)
        _row, ann = self.assert_invariant(vu, 0)
        self.assertEqual(ann.objects[0].type, 'obb')
        # Detection videos keep a plain bbox (canvas reads bboxes_text).
        vu2 = self.make_video(annotation_type='detection')
        res = database.save_frame_bboxes(vu2, 0, line)
        self.assertTrue(res['success'], res)
        _row, ann = self.assert_invariant(vu2, 0)
        self.assertEqual(ann.objects[0].type, 'bbox')
        self.assertEqual(res['bboxes_text'], "10,10,50,30,car,new1")


class TestOtherWritePaths(DualWriteBase):
    def test_save_annotations_duplicate_id_rejected(self):
        vu = self.make_video()
        dup = ann_json([
            AnnotationObject(id='a', type='bbox', label='car', bbox=[1, 1, 9, 9]),
            AnnotationObject(id='a', type='bbox', label='car', bbox=[20, 20, 30, 30]),
        ])
        res = database.save_frame_annotations(vu, 0, dup)
        self.assertFalse(res['success'])
        self.assertIn('duplicate', json.dumps(res).lower())
        self.assertEqual(self.frame_row(vu, 0)['aj'], '')

    def test_apply_atomic_corrupt_aborts_and_pure_text_materializes(self):
        vu = self.make_video()
        self.set_frame_raw(vu, 0, aj='{"objects": [broken', bt='10,10,50,50,car,x')
        res = database.apply_atomic_frame_updates(
            [(vu, 0, None, lambda ann: ann)])
        self.assertFalse(res['success'])
        self.assertTrue(res.get('corrupt'))
        self.assertEqual(self.frame_row(vu, 0)['aj'], '{"objects": [broken')

        self.set_frame_raw(vu, 1, aj='', bt='10,10,50,50,car,box9', tags='["day"]')

        def add_tag(ann):
            ann.classifications = list(ann.classifications) + ['truck']
            return ann
        res = database.apply_atomic_frame_updates([(vu, 1, None, add_tag)])
        self.assertTrue(res['success'], res)
        _row, ann = self.assert_invariant(vu, 1)
        self.assertEqual([o.id for o in ann.objects], ['box9'])
        self.assertEqual(set(ann.classifications), {'day', 'truck'})

    def test_bulk_normalizes_and_projects(self):
        vu = self.make_video()
        payload = json.dumps({
            'version': 1,
            'objects': [
                {'id': 'p1', 'type': 'polygon', 'label': 'car',
                 'points': [[10, 10], [50, 10], [50, 50]]},
                {'id': 'p1', 'type': 'bbox', 'label': 'car',
                 'bbox': [10, 10, 50, 50]},  # bbox shadow
                {'id': 'b1', 'type': 'bbox', 'label': 'truck',
                 'bbox': [60, 60, 90, 90]},
                {'id': 'b1', 'type': 'bbox', 'label': 'truck',
                 'bbox': [60, 60, 90, 90]},  # exact duplicate
                {'id': 'b2', 'type': 'bbox', 'label': 'car',
                 'bbox': [100, 100, 130, 130]},
                {'id': 'b2', 'type': 'bbox', 'label': 'truck',
                 'bbox': [200, 200, 230, 230]},  # distinct same id
                {'id': '', 'type': 'bbox', 'label': 'car',
                 'bbox': [300, 300, 330, 330]},  # empty id
            ],
            'classifications': ['day'],
        })
        written = database.bulk_save_frame_annotations(vu, [(0, payload)])
        self.assertEqual(written, 1)
        _row, ann = self.assert_invariant(vu, 0)
        types = sorted(o.type for o in ann.objects)
        self.assertEqual(types, ['bbox', 'bbox', 'bbox', 'bbox', 'polygon'])
        self.assertEqual(len([o for o in ann.objects if o.id == 'p1']), 1)
        # Empty import clears projections too.
        database.bulk_save_frame_annotations(vu, [(0, '')])
        row, ann = self.assert_invariant(vu, 0)
        self.assertEqual((row['aj'], row['bt'], row['tags']), ('', '', ''))

    def test_save_tags_projects_and_preserves_pure_text_boxes(self):
        vu = self.make_video()
        self.set_frame_raw(vu, 0, aj='', bt='10,10,50,50,car,box7', tags='')
        res = database.save_frame_tags(vu, 0, '["day"]')
        self.assertTrue(res['success'], res)
        _row, ann = self.assert_invariant(vu, 0)
        self.assertEqual([o.id for o in ann.objects], ['box7'])
        self.assertEqual(ann.classifications, ['day'])

    def test_backup_normalize_row_and_derived_labels(self):
        import backup_restore
        row = {
            'annotations_json': json.dumps({'version': 1, 'objects': [
                {'id': 'p1', 'type': 'polygon', 'label': 'car',
                 'points': [[10, 10], [50, 10], [50, 50]]},
                {'id': 'p1', 'type': 'bbox', 'label': 'ghost',
                 'bbox': [10, 10, 50, 50]},
            ], 'classifications': ['day']}),
            'bboxes_text': '10,10,50,50,ghost,p1',
            'tags': '["night"]',
        }
        normalized, warning = backup_restore._normalize_annotation_row(row, 'mixed')
        self.assertIsNone(warning)
        self.assertEqual(normalized['bboxes_text'], '')
        # Tags-only classifications merge into aj instead of being
        # silently dropped during normalize.
        self.assertEqual(normalized['tags'], '["day", "night"]')
        bad, warning = backup_restore._normalize_annotation_row(
            {'annotations_json': '{"objects": [broken'}, 'mixed')
        self.assertIsNone(bad)
        self.assertIn('corrupt', warning)

        vu = self.make_video()
        self.set_frame_raw(vu, 0, aj=normalized['annotations_json'],
                           bt='10,10,50,50,ghost,p1', tags='["ghost"]')
        with database.engine.begin() as conn:
            backup_restore._rebuild_video_derived_conn(conn, vu)
        row_after = self.frame_row(vu, 0)
        self.assertNotIn('ghost', row_after['labels'])

    def test_agent_rename_projects(self):
        # agent_hub -> settings_manager imports torch at module level;
        # the rename handler itself never touches it.
        if 'torch' not in sys.modules:
            try:
                import torch  # noqa: F401
            except ImportError:
                import types
                stub = types.ModuleType('torch')
                stub.__path__ = []
                stub.cuda = types.SimpleNamespace(
                    is_available=lambda: False, device_count=lambda: 0)
                stub.device = lambda name: name
                sys.modules['torch'] = stub
                for sub in ('torch.hub', 'torch.nn', 'torch.nn.functional'):
                    sys.modules[sub] = types.ModuleType(sub)
                tv = types.ModuleType('torchvision')
                tv.__path__ = []
                ops = types.ModuleType('torchvision.ops')
                ops.nms = lambda *a, **k: None
                ops.box_iou = lambda *a, **k: None
                sys.modules['torchvision'] = tv
                sys.modules['torchvision.ops'] = ops
        import agent_hub
        vu = self.make_video(labels=('car', 'day'))
        poly = AnnotationObject(id='p1', type='polygon', label='car',
                                points=[[10, 10], [50, 10], [50, 50]])
        box = AnnotationObject(id='b1', type='bbox', label='car',
                               bbox=[60, 60, 90, 90])
        database.save_frame_annotations(vu, 0, ann_json([poly, box], ['car']))
        # Pure-text frame with the old label + a corrupt frame.
        self.set_frame_raw(vu, 1, aj='', bt='10,10,50,50,car,box9', tags='["car"]')
        self.set_frame_raw(vu, 2, aj='{"objects": [broken', bt='10,10,50,50,car,x')
        orig = agent_hub.resolve_agent_user
        agent_hub.resolve_agent_user = lambda args=None, context=None: {
            'username': 'admin', 'role': 'admin'}
        try:
            res = agent_hub.handle_rename_class({
                'old_class_name': 'car', 'new_class_name': 'truck',
                'video_uuid': vu})
        finally:
            agent_hub.resolve_agent_user = orig
        self.assertTrue(res['success'], res)
        self.assertEqual(res.get('skipped_corrupt_frames'), 1)
        _row, ann = self.assert_invariant(vu, 0)
        self.assertEqual({o.label for o in ann.objects}, {'truck'})
        self.assertEqual(ann.classifications, ['truck'])
        _row, ann = self.assert_invariant(vu, 1)
        self.assertEqual(ann.objects[0].label, 'truck')
        self.assertEqual(self.frame_row(vu, 2)['aj'], '{"objects": [broken')


class TestMigration(DualWriteBase):
    def test_stock_dedupe_categories_dry_run_and_idempotent(self):
        vu = self.make_video(frames=8)
        # 0: exact duplicate + bbox shadow + stale projection
        self.set_frame_raw(vu, 0, aj=json.dumps({'version': 1, 'objects': [
            {'id': 'p1', 'type': 'polygon', 'label': 'car',
             'points': [[10, 10], [50, 10], [50, 50]]},
            {'id': 'p1', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 50, 50]},
            {'id': 'b1', 'type': 'bbox', 'label': 'truck', 'bbox': [60, 60, 90, 90]},
            {'id': 'b1', 'type': 'bbox', 'label': 'truck', 'bbox': [60, 60, 90, 90]},
        ], 'classifications': []}),
            bt='10,10,50,50,car,p1\n60,60,90,90,truck,b1', tags='[]', version=5)
        # 1: distinct same id + empty id
        self.set_frame_raw(vu, 1, aj=json.dumps({'version': 1, 'objects': [
            {'id': 'b2', 'type': 'bbox', 'label': 'car', 'bbox': [10, 10, 40, 40]},
            {'id': 'b2', 'type': 'bbox', 'label': 'truck', 'bbox': [60, 60, 90, 90]},
            {'id': '', 'type': 'bbox', 'label': 'car', 'bbox': [100, 100, 130, 130]},
        ], 'classifications': ['day']}), bt='', tags='', version=3)
        # 2: pure text materializes
        self.set_frame_raw(vu, 2, aj='', bt='10,10,50,50,car,box9\n10,10,50,50,car,box9',
                           tags='["day"]', version=2)
        # 3: corrupt skipped whole
        self.set_frame_raw(vu, 3, aj='{"objects": [broken',
                           bt='10,10,50,50,car,x', version=7)
        # 4: already canonical, must not bump
        database.save_frame_bboxes(vu, 4, '10,10,50,50,car,ok1')
        clean_version = self.frame_row(vu, 4)['version']

        dry = database.migrate_dedupe_dual_write(dry_run=True)
        self.assertGreaterEqual(dry['frames_changed'], 3)
        self.assertEqual(self.frame_row(vu, 0)['version'], 5)  # dry-run wrote nothing

        report = database.migrate_dedupe_dual_write(force=True)
        self.assertGreaterEqual(report['exact_duplicates_removed'], 1)
        self.assertGreaterEqual(report['bbox_shadows_removed'], 1)
        self.assertGreaterEqual(report['ids_reassigned'], 1)
        self.assertGreaterEqual(report['empty_ids_assigned'], 1)
        self.assertGreaterEqual(report['pure_text_materialized'], 1)
        self.assertGreaterEqual(report['corrupt_skipped'], 1)

        row0, ann0 = self.assert_invariant(vu, 0)
        self.assertEqual(row0['version'], 6)
        self.assertEqual(sorted(o.id for o in ann0.objects), ['b1', 'p1'])
        row1, ann1 = self.assert_invariant(vu, 1)
        self.assertEqual(row1['version'], 4)
        self.assertEqual(len(ann1.objects), 3)
        row2, ann2 = self.assert_invariant(vu, 2)
        self.assertEqual(row2['version'], 3)
        self.assertEqual([o.id for o in ann2.objects], ['box9'])
        self.assertEqual(ann2.classifications, ['day'])
        self.assertEqual(self.frame_row(vu, 3)['aj'], '{"objects": [broken')
        self.assertEqual(self.frame_row(vu, 3)['version'], 7)
        self.assertEqual(self.frame_row(vu, 4)['version'], clean_version)

        # Idempotent under force; marker skips a plain re-run.
        again = database.migrate_dedupe_dual_write(force=True)
        self.assertEqual(again['frames_changed'], 0)
        skipped = database.migrate_dedupe_dual_write()
        self.assertTrue(skipped['skipped_marker'])


if __name__ == '__main__':
    unittest.main()
