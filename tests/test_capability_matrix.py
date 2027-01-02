"""Capability-matrix checks: sidebar skeleton order / duplicate ids /
zero Han in rendered sidebars, and detection attribute persistence
across the bboxes_text <-> annotations_json dual write."""
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    import database
    from tests.helpers import cleanup_video, create_frame_project, unique_desc
    _DB_AVAILABLE = True
except Exception:  # flask/sqlalchemy not installed in this env
    _DB_AVAILABLE = False

HAN = re.compile(r'[\u4e00-\u9fff]')


def render_sidebar(annotation_type):
    from jinja2 import Environment, FileSystemLoader
    templates_dir = os.path.join(os.path.dirname(__file__), '..', 'templates')
    env = Environment(loader=FileSystemLoader(templates_dir))
    template_name = {
        'segmentation': '_label_segmentation.html',
        'classification': '_label_classification.html',
        'pose': '_label_pose.html',
        'obb': '_label_obb.html',
        'detection': '_label_detection.html',
    }.get(annotation_type, '_label_mixed.html')
    template = env.get_template(template_name)
    return template.render(
        video_entity={'annotation_type': annotation_type},
        task_entity={'start_frame': 0, 'end_frame': 9},
    )


class TestSidebarSkeleton(unittest.TestCase):
    MODES = ['detection', 'segmentation', 'classification', 'pose', 'obb',
             'mixed', 'polyline', 'points', 'ellipse', 'cuboid']

    def test_no_duplicate_ids_and_no_han(self):
        for mode in self.MODES:
            with self.subTest(mode=mode):
                html = render_sidebar(mode)
                ids = re.findall(r'id="([^"]+)"', html)
                dupes = sorted({i for i in ids if ids.count(i) > 1})
                self.assertEqual(dupes, [], f'{mode}: duplicate ids {dupes}')
                self.assertIsNone(HAN.search(html), f'{mode}: Han text in sidebar')

    def test_section_order_tools_list_ai_attributes(self):
        # tools -> object/category list -> AI -> attributes
        expectations = {
            'segmentation': ['Polygon Tools', 'Objects (', 'Inference Tools', 'Object Attributes'],
            'obb': ['OBB Tools', 'Objects (', 'Inference Tools', 'Object Attributes'],
            'pose': ['Pose Tools', 'Objects (', 'Inference Tools', 'Object Attributes'],
            'detection': ['Detection Tools', 'Objects', 'Inference Tools', 'Object Attributes'],
            'classification': ['Classification Tools', 'Categories', 'Frame Attributes'],
            'mixed': ['Mixed Shape Tools', 'Objects (', 'Inference Tools', 'Object Attributes'],
        }
        for mode, markers in expectations.items():
            with self.subTest(mode=mode):
                html = render_sidebar(mode)
                positions = [html.index(m) for m in markers]
                self.assertEqual(positions, sorted(positions),
                                 f'{mode}: section order {list(zip(markers, positions))}')

    def test_new_capability_controls_present(self):
        mixed = render_sidebar('mixed')
        for marker in ('mixed-btn-brush', 'mixed-btn-eraser', 'mixed-btn-add-hole',
                       'mixed-brush-size-slider', 'btn-points-append',
                       'mixed-ellipse-tools-panel', 'ellipse-angle-slider',
                       'mixed-cuboid-tools-panel', 'cuboid-center-z',
                       'cuboid-rotation-y', 'cuboid-coordinate-system',
                       'mixed-frame-tags-panel', 'btn-frame-tag-add'):
            self.assertIn(marker, mixed)
        self.assertIn('btn-add-keypoint-selected', render_sidebar('pose'))
        det = render_sidebar('detection')
        for marker in ('det-attribute-occluded', 'det-attribute-zorder',
                       'det-attribute-add-field'):
            self.assertIn(marker, det)
        cls = render_sidebar('classification')
        for marker in ('frame-attr-list', 'btn-frame-attr-add',
                       'btn-copy-tags-prev', 'btn-copy-tags-next'):
            self.assertIn(marker, cls)


@unittest.skipUnless(_DB_AVAILABLE, 'database dependencies not installed')
class TestDetectionAttributePersistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.init_db()
        cls.tmp = tempfile.mkdtemp(prefix='z2yy_cap_')
        cls.video = create_frame_project(
            unique_desc('z2yy_cap'), frames=3, annotation_type='detection')

    @classmethod
    def tearDownClass(cls):
        cleanup_video(cls.video)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_bbox_attributes_survive_bboxes_text_save(self):
        # Attribute-panel write path: annotations_json with attributes.
        ann = {
            'objects': [{
                'id': 'box-attr-1', 'type': 'bbox', 'label': 'car',
                'bbox': [10, 10, 60, 60], 'occluded': True, 'z_order': 0,
                'attributes': {'ocr_text': 'ABC123'},
            }],
            'classifications': [],
            'attributes': {'scene': 'rain'},
        }
        meta = database.get_frame_annotations_meta(self.video, 0)
        res = database.save_frame_annotations(
            self.video, 0, json.dumps(ann),
            expected_version=meta.get('version') or 1)
        self.assertTrue(res.get('success'), res)

        # Geometry save through bboxes_text (moved box, same id) must
        # not wipe occluded / attributes / frame attributes.
        res2 = database.save_frame_bboxes(
            self.video, 0, '20,20,80,80,car,box-attr-1')
        self.assertTrue(res2.get('success'), res2)
        after = database.get_frame_annotations(self.video, 0)
        self.assertEqual(len(after['objects']), 1)
        obj = after['objects'][0]
        self.assertEqual(obj['bbox'], [20.0, 20.0, 80.0, 80.0])
        self.assertTrue(obj.get('occluded'))
        self.assertEqual((obj.get('attributes') or {}).get('ocr_text'), 'ABC123')
        self.assertEqual((after.get('attributes') or {}).get('scene'), 'rain')


if __name__ == '__main__':
    unittest.main()
