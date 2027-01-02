"""Pose notify completeness + degenerate AI prediction filtering.

Backend scenarios run in fresh subprocesses with stub modules for the
heavy deps (torch/cv2/sqlalchemy/...) so the real task code executes
without a GPU stack; JS scenarios run the real annotator / labelVideo
functions under node with DOM stubs.
"""

import json
import os
import subprocess
import sys
import textwrap
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from prediction_validation import (  # noqa: E402
    PredictionList, is_valid_box, is_valid_obb, is_valid_polygon,
    is_valid_pose_object, is_valid_prediction, partition_predictions,
    prediction_centroid, rounded_box, skipped_of,
)


def run_python(script):
    if script.startswith(STUB_PREAMBLE):
        script = STUB_PREAMBLE + textwrap.dedent(script[len(STUB_PREAMBLE):])
    else:
        script = textwrap.dedent(script)
    proc = subprocess.run(
        [sys.executable, '-c', script],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def run_node(script):
    proc = subprocess.run(
        ['node', '-e', script], cwd=PROJECT_ROOT,
        capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError(
            f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


class TestUnifiedValidation(unittest.TestCase):
    def test_box_rules(self):
        self.assertTrue(is_valid_box([0, 0, 1, 1]))
        self.assertFalse(is_valid_box([0, 0, 0, 10]))       # zero width
        self.assertFalse(is_valid_box([0, 0, 10, 0.5]))     # h < 1
        self.assertFalse(is_valid_box([10, 10, 5, 20]))     # reversed
        self.assertFalse(is_valid_box([0, 0, float('nan'), 10]))
        self.assertFalse(is_valid_box([0, 0, float('inf'), 10]))
        self.assertFalse(is_valid_box([0, 0, True, 10]))    # bool coord
        self.assertFalse(is_valid_box(None))
        self.assertEqual(rounded_box([10.2, 10.2, 10.8, 30]), [10, 10, 11, 30])
        self.assertIsNone(rounded_box([10.1, 10, 10.4, 30]))  # rounds to zero width

    def test_polygon_rules(self):
        self.assertTrue(is_valid_polygon([[0, 0], [10, 0], [10, 10]]))
        self.assertFalse(is_valid_polygon([[0, 0], [5, 5], [10, 10]]))  # collinear
        self.assertFalse(is_valid_polygon([[0, 0], [10, 0], [10, 0]]))  # 2 distinct
        self.assertFalse(is_valid_polygon([[0, 0], [0.1, 0], [0, 0.1]]))  # area <= 0.01
        self.assertFalse(is_valid_polygon([[0, 0], [10, 0], [float('nan'), 5]]))

    def test_obb_rules(self):
        rect = [[0, 0], [20, 0], [20, 10], [0, 10]]
        self.assertTrue(is_valid_obb(rect))
        self.assertTrue(is_valid_obb(rect, 20, 10))
        self.assertFalse(is_valid_obb(rect, 20, 0.5))        # h < 1
        thin = [[0, 0], [20, 0], [20, 0.5], [0, 0.5]]
        self.assertFalse(is_valid_obb(thin))                 # side < 1
        diag_thin = [[0, 0], [14, 14], [14.4, 13.6], [0.4, -0.4]]
        self.assertFalse(is_valid_obb(diag_thin))            # hull ok, side < 1
        self.assertFalse(is_valid_obb([[0, 0], [5, 5], [10, 10], [15, 15]]))

    def test_centroid_only_from_valid_source(self):
        # Collinear polygon must not average into a point.
        self.assertIsNone(prediction_centroid(
            {'polygon': [[0, 0], [5, 5], [10, 10]]}))
        self.assertIsNone(prediction_centroid({'box': [0, 0, 0, 0]}))
        # Degenerate polygon + valid box: box centroid is legitimate.
        self.assertEqual(prediction_centroid(
            {'polygon': [[0, 0], [5, 5], [10, 10]], 'box': [0, 0, 20, 10]}),
            [10, 5])
        self.assertEqual(prediction_centroid(
            {'polygon': [[0, 0], [20, 0], [20, 10], [0, 10]]}), [10, 5])

    def test_pose_and_partition(self):
        self.assertFalse(is_valid_pose_object(
            {'keypoints': [{'x': 1, 'y': 2, 'v': 0}, {'x': 3, 'y': 4, 'v': 0}]}))
        self.assertTrue(is_valid_pose_object(
            {'keypoints': [{'x': 1, 'y': 2, 'v': 0}, {'x': 3, 'y': 4, 'v': 1}]}))
        self.assertFalse(is_valid_pose_object(
            {'keypoints': [{'x': float('nan'), 'y': 2, 'v': 2}]}))
        valid, skipped = partition_predictions([
            {'box': [0, 0, 10, 10]},
            {'box': [0, 0, 0, 10]},
            {'polygon': [[0, 0], [5, 5], [10, 10]]},
            {'box': [0, 0, 10, 10], 'polygon': [[0, 0], [5, 5], [10, 10]]},
        ], 'polygon')
        self.assertEqual(len(valid), 2)
        self.assertEqual(skipped, 2)
        self.assertEqual(skipped_of(valid), 2)
        self.assertEqual(json.loads(json.dumps(
            PredictionList([1], skipped_degenerate=3))), [1])
        self.assertFalse(is_valid_prediction({'box': [0, 0, 0.5, 10]}, 'obb'))
        self.assertTrue(is_valid_prediction(
            {'obb': {'corners': [[0, 0], [9, 0], [9, 9], [0, 9]], 'w': 9, 'h': 9}}, 'obb'))


class TestBboxWriterTracking(unittest.TestCase):
    def test_format_skips_degenerate_and_rounds(self):
        import numpy as np
        import bbox_writer
        text = bbox_writer.format_bboxes_text(
            [np.array([10.2, 10.2, 0.6, 20.0]),   # rounds to w=1, kept
             np.array([10.0, 10.0, 0.2, 20.0]),   # degenerate, dropped
             np.array([95.0, 10.0, 20.0, 20.0])],  # clamped to edge w=5
            ['a', 'b', 'c'], 1.0, 100, 100)
        lines = [ln for ln in text.split('\n') if ln.strip()]
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith(',a'))
        self.assertTrue(lines[1].endswith(',c'))

    def test_convert_text_rounds_and_skips(self):
        import bbox_writer
        rects, labels, _ = bbox_writer.convert_text_to_rects_and_labels(
            '10.2,10,10.8,30,car\n10,10,10,30,dog\n0,0,20,20,cat')
        self.assertEqual(labels, ['car', 'cat'])
        self.assertEqual(list(rects[0]), [10, 10, 11, 30])


STUB_PREAMBLE = textwrap.dedent("""
    import sys, types, os
    sys.path.insert(0, os.getcwd())
    def stub(name, **attrs):
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        return mod
    def stub_cv2():
        # Stand-in scope: only the cv2 surface the code under test
        # touches. Real albumentations must not import against this
        # fake cv2 (it reads cv2 constants at import time), and
        # augmentation is not under test here, so block it: the
        # import in background_tasks then takes its documented
        # ImportError path (A = None) instead of crashing.
        sys.modules['albumentations'] = None
        return stub('cv2')
""")


class TestConvertSuggestions(unittest.TestCase):
    def test_convert_validates_and_keeps_on_save_failure(self):
        out = run_python(STUB_PREAMBLE + """
            import contextlib
            executed = []
            class FakeConn:
                def execute(self, *a, **k):
                    executed.append(a)
                    return types.SimpleNamespace(fetchone=lambda: None, rowcount=1)
            class FakeEngine:
                @contextlib.contextmanager
                def begin(self):
                    yield FakeConn()
            stub('werkzeug')
            stub('werkzeug.security', generate_password_hash=lambda x: x,
                 check_password_hash=lambda a, b: True)
            stub('sqlalchemy', create_engine=lambda *a, **k: FakeEngine(),
                 text=lambda s: s, event=types.SimpleNamespace(
                     listens_for=lambda *a, **k: (lambda fn: fn)))
            stub('sqlalchemy.pool', QueuePool=object)
            stub('file_storage')
            import database

            database.get_video_annotation_type = lambda vu: 'segmentation'
            database.get_frame_annotations = lambda vu, fn: None
            from annotation_model import AnnotationData as _AD
            database.load_frame_ann_data = lambda vu, fn, at=None: (_AD(), None)
            saved = {}
            def save_ann(vu, fn, js):
                saved['json'] = js
                return {'success': True}
            database.save_frame_annotations = save_ann
            text = "\\n".join([
                "0,0,0,10,car,0.9",                                  # zero-width box, no poly
                "0,0,20,20,dog,0.8,0;0|5;5|10;10",                  # collinear poly: no rectangle fallback
                "30,30,60,60,cat,0.7,30;30|60;30|60;60|30;60",      # valid
                "nan,0,10,10,bird,0.6",                              # non-finite
            ])
            res = database.convert_suggestions_to_formal_annotations('v', 0, text)
            assert res['success'] is True and res['converted'] == 1 and res['added'] == 1, res
            assert res['skipped_degenerate'] == 3, res
            import json as _json
            objs = _json.loads(saved['json'])['objects']
            assert [o['label'] for o in objs] == ['cat'], objs
            assert len(executed) == 1  # suggestions cleared after success

            # Save failure: suggestions must be kept (no clear executed).
            executed.clear()
            database.save_frame_annotations = lambda vu, fn, js: {'success': False, 'message': 'boom'}
            res = database.convert_suggestions_to_formal_annotations(
                'v', 0, "0,0,20,20,cat,0.7,0;0|20;0|20;20|0;20")
            assert res['success'] is False and res['converted'] == 0, res
            assert executed == [], executed

            # Detection: rounding + degenerate skip.
            database.get_video_annotation_type = lambda vu: 'detection'
            database.get_frame_bboxes = lambda vu, fn: None
            saved_b = {}
            database.save_frame_annotations = lambda vu, fn, js: saved_b.update(json=js) or {'success': True}
            res = database.convert_suggestions_to_formal_annotations(
                'v', 0, "10.2,10,10.8,30,car,0.9\\n10,10,10,30,dog,0.8")
            assert res['success'] is True and res['converted'] == 1, res
            assert res['skipped_degenerate'] == 1, res
            _objs = _json.loads(saved_b['json'])['objects']
            assert _objs[0]['bbox'] == [10.0, 10.0, 11.0, 30.0], _objs
            print('OK')
        """)
        self.assertIn('OK', out)


class TestBackgroundTasks(unittest.TestCase):
    def test_apply_class_and_pose_validate_count_and_check_save(self):
        out = run_python(STUB_PREAMBLE + """
            import numpy as np
            from prediction_validation import PredictionList
            stub_cv2()
            stub('torch', cuda=types.SimpleNamespace(is_available=lambda: False,
                                                     empty_cache=lambda: None))
            ai = stub('ai_models')
            db = stub('database')
            fs = stub('file_storage', ensure_frame_image=lambda vu, fn: os.path.abspath('README.md'))
            stub('settings_manager', load_settings=lambda: {}, get_device=lambda: 'cpu')
            stub('bbox_writer', extract_labels=lambda t: [])
            stub('ultralytics_sam_tasks')
            stub('exporters'); stub('exporters.detection')
            stub('exporters.detection.yolo_detect',
                 build_augmentation_pipeline=lambda *a, **k: None,
                 build_augmentation_pipeline_for_keypoints=lambda *a, **k: None)
            import background_tasks as bg

            state = {'ann_type': 'segmentation', 'saved': [], 'status': []}
            db.get_video_frames = lambda vu: [{'frame_number': 0, 'bboxes_text': '', 'annotations_json': ''}]
            db.get_video_entity = lambda vu: {'status': 'READY'}
            db.update_video_status = lambda vu, st, msg='': state['status'].append((st, msg))
            db.get_video_annotation_type = lambda vu: state['ann_type']
            db.get_frame_annotations = lambda vu, fn: None
            db.get_frame_bboxes = lambda vu, fn: None
            from annotation_model import AnnotationData as _AD
            db.load_frame_ann_data = lambda vu, fn, at=None: (_AD(), None)
            db.frame_row_is_labeled = lambda aj, bt, tg: bool((aj or '').strip() or (bt or '').strip() or (tg or '').strip() not in ('', '[]'))
            db.save_frame_annotations = lambda vu, fn, js: state['saved'].append(js) or {'success': True}
            db.save_frame_bboxes = lambda vu, fn, t: state['saved'].append(t) or {'success': True}
            ai.predict_by_class_text = lambda vu, fn, cls, confidence_threshold=None: PredictionList([
                {'box': [0, 0, 0, 10], 'polygon': [[0, 0], [5, 5], [10, 10]], 'holes': []},
                {'box': [0, 0, 20, 20], 'polygon': [[0, 0], [20, 0], [20, 20], [0, 20]], 'holes': []},
            ], skipped_degenerate=3)
            bg.apply_class_to_videos_task('t1', ['video1'], 'car', 0.25, None)
            sess = bg.batch_apply_sessions['t1']
            assert sess['status'] == 'COMPLETED', sess
            assert sess['skipped_degenerate'] == 4, sess  # 3 upstream + 1 here
            assert '4 degenerate' in sess['message'], sess
            import json as _json
            assert len(_json.loads(state['saved'][0])['objects']) == 1

            # All saves fail -> FAILED, not fake COMPLETED.
            state['saved'].clear()
            db.save_frame_annotations = lambda vu, fn, js: {'success': False, 'message': 'conflict'}
            bg.apply_class_to_videos_task('t2', ['video2'], 'car', 0.25, None)
            sess = bg.batch_apply_sessions['t2']
            assert sess['status'] == 'FAILED' and sess['save_failures'] == 1, sess

            # Pose task: all-v0 pose skipped, valid kept, counts surface.
            db.save_frame_annotations = lambda vu, fn, js: state['saved'].append(js) or {'success': True}
            gk = stub('gkdt_tasks')
            gk.predict_sam3_gkdt_batch_pose = lambda **k: PredictionList([
                {'id': 'p1', 'type': 'keypoint', 'label': 'person',
                 'keypoints': [{'name': 'a', 'x': 1, 'y': 2, 'v': 0}]},
                {'id': 'p2', 'type': 'keypoint', 'label': 'person',
                 'keypoints': [{'name': 'a', 'x': 1, 'y': 2, 'v': 2}]},
            ], skipped_degenerate=2)
            bg.apply_pose_class_to_videos_task('t3', ['video3'], 'person', 0.25, None)
            sess = bg.batch_apply_sessions['t3']
            assert sess['status'] == 'COMPLETED' and sess['skipped_degenerate'] == 3, sess
            objs = _json.loads(state['saved'][-1])['objects']
            assert [o['id'] for o in objs] == ['p2'], objs
            print('OK')
        """)
        self.assertIn('OK', out)

    def test_pre_annotate_filters_and_checks_save(self):
        out = run_python(STUB_PREAMBLE + """
            import numpy as np, tempfile, os
            cv2 = stub_cv2()
            cv2.imread = lambda p: np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.cvtColor = lambda img, code: img
            cv2.COLOR_BGR2RGB = 4
            stub('torch', cuda=types.SimpleNamespace(is_available=lambda: False,
                                                     empty_cache=lambda: None))
            stub('ai_models')
            db = stub('database')
            label_file = tempfile.NamedTemporaryFile('w', delete=False, suffix='.txt')
            label_file.write('car\\ndog\\n'); label_file.close()
            fs = stub('file_storage', ensure_frame_image=lambda vu, fn: os.path.abspath('README.md'),
                      get_model_path=lambda mu: 'model.pt',
                      get_label_file_path=lambda mu: label_file.name)
            stub('settings_manager', load_settings=lambda: {}, get_device=lambda: 'cpu')
            stub('bbox_writer', extract_labels=lambda t: [])
            stub('ultralytics_sam_tasks')
            stub('exporters'); stub('exporters.detection')
            stub('exporters.detection.yolo_detect',
                 build_augmentation_pipeline=lambda *a, **k: None,
                 build_augmentation_pipeline_for_keypoints=lambda *a, **k: None)

            class Arr:
                def __init__(self, a): self._a = np.array(a, dtype=float)
                def cpu(self): return self
                def numpy(self): return self._a
                def __len__(self): return len(self._a)
            class Boxes:
                xyxy = Arr([[0, 0, 0, 10], [10, 10, 40, 40], [50, 50, 50.2, 80]])
                conf = Arr([0.9, 0.9, 0.9]); cls = Arr([0, 1, 0])
                def __len__(self): return 3
            res0 = types.SimpleNamespace(boxes=Boxes(), masks=None, keypoints=None,
                                         probs=None, obb=None)
            class YOLO:
                def __init__(self, path): pass
                def to(self, dev): pass
                def __call__(self, img, conf=None, verbose=None): return [res0]
            stub('ultralytics', YOLO=YOLO)
            import background_tasks as bg

            state = {'saved': [], 'status': []}
            db.get_video_entity = lambda vu: {'status': 'READY', 'annotation_type': 'detection',
                                              'frame_count': 1}
            db.get_model_entity = lambda mu: {'model_type': 'float32', 'description': 'm'}
            db.update_video_status = lambda vu, st, msg='': state['status'].append((st, msg))
            db.update_pre_annotation_info = lambda *a: None
            db.get_video_frames = lambda vu: [{'frame_number': 0, 'bboxes_text': '', 'annotations_json': ''}]
            db.save_frame_bboxes = lambda vu, fn, t: state['saved'].append(t) or {'success': True}
            db.save_frame_annotations = lambda vu, fn, js: state['saved'].append(js) or {'success': True}
            bg.pre_annotate_video_task('video1', 'model1', {'confidence': 0.5})
            # Detection pre-annotation writes a bbox object through
            # annotations_json (bboxes_text is its projection).
            import json as _json
            assert len(state['saved']) == 1, state
            _objs = _json.loads(state['saved'][0])['objects']
            assert len(_objs) == 1 and _objs[0]['type'] == 'bbox', _objs
            assert _objs[0]['label'] == 'dog' and _objs[0]['bbox'] == [10.0, 10.0, 40.0, 40.0], _objs
            assert '2 degenerate' in state['status'][-1][1], state['status']

            state['saved'].clear(); state['status'].clear()
            db.save_frame_annotations = lambda vu, fn, js: {'success': False, 'message': 'conflict'}
            bg.pre_annotate_video_task('video1', 'model1', {'confidence': 0.5})
            assert 'FAILED' in state['status'][-1][1], state['status']
            print('OK')
        """)
        self.assertIn('OK', out)


class TestGkdtAndSam3Sources(unittest.TestCase):
    def test_gkdt_all_absent_raises_and_nan_is_absent(self):
        out = run_python(STUB_PREAMBLE + """
            import numpy as np
            stub('torch', inference_mode=lambda: __import__('contextlib').nullcontext(),
                 cuda=types.SimpleNamespace(is_available=lambda: False))
            cv2 = stub_cv2()
            cv2.imread = lambda p: np.zeros((100, 100, 3), dtype=np.uint8)
            stub('file_storage', ensure_frame_image=lambda vu, fn: os.path.abspath('README.md'))
            db = stub('database', get_class_keypoint_schema=lambda *a, **k: None,
                      get_class_sam3_prompt=lambda *a, **k: None)
            stub('settings_manager', load_settings=lambda: {}, get_device=lambda: 'cpu')
            demo_state = {}
            lib = stub('gkd_inference_lib'); lib.__path__ = []
            stub('gkd_inference_lib.gkd_inference',
                 demo=lambda *a: (demo_state['pred'], demo_state['score'], None))
            import gkdt_tasks
            gkdt_tasks.load_gkdt_model = lambda *a, **k: object()

            demo_state['pred'] = np.array([[10.0, 10.0], [20.0, 20.0]])
            demo_state['score'] = np.array([0.01, 0.02])
            try:
                gkdt_tasks.predict_pose_from_text('v', 0, 'person',
                    custom_kps_texts=['a', 'b'])
                raise AssertionError('all-v0 pose must raise')
            except ValueError as e:
                assert 'no visible keypoints' in str(e), e

            demo_state['pred'] = np.array([[float('nan'), 10.0], [20.0, 20.0]])
            demo_state['score'] = np.array([0.99, 0.99])
            obj = gkdt_tasks.predict_pose_from_text('v', 0, 'person',
                custom_kps_texts=['a', 'b'])
            assert obj['keypoints'][0]['v'] == 0, obj
            assert obj['keypoints'][1]['v'] == 2, obj
            print('OK')
        """)
        self.assertIn('OK', out)

    def test_sam3_query_filters_truncation_degenerate(self):
        out = run_python(STUB_PREAMBLE + """
            import contextlib
            torch = stub('torch')
            torch.is_tensor = lambda x: False
            torch.cuda = types.SimpleNamespace(is_available=lambda: False,
                                               empty_cache=lambda: None)
            torch.inference_mode = lambda: contextlib.nullcontext()
            torch.autocast = lambda **k: contextlib.nullcontext()
            torch.bfloat16 = torch.float16 = torch.float32 = object()
            stub_cv2()
            stub('database')
            stub('file_storage', ensure_frame_image=lambda vu, fn: os.path.abspath('README.md'))
            stub('settings_manager', load_settings=lambda: {}, get_device=lambda: 'cpu')
            for name in ['sam2', 'sam2.build_sam', 'sam2.automatic_mask_generator',
                         'sam2.sam2_image_predictor', 'sam3', 'sam3.model_builder',
                         'sam3.model', 'sam3.model.sam3_image_processor']:
                stub(name)
            sys.modules['sam2.build_sam'].build_sam2_video_predictor = lambda *a, **k: None
            sys.modules['sam2.build_sam'].build_sam2 = lambda *a, **k: None
            sys.modules['sam2.automatic_mask_generator'].SAM2AutomaticMaskGenerator = object
            sys.modules['sam2.sam2_image_predictor'].SAM2ImagePredictor = object
            sys.modules['sam3.model_builder'].build_sam3_multiplex_video_predictor = lambda *a, **k: None
            sys.modules['sam3.model_builder'].build_sam3_image_model = lambda *a, **k: None
            sys.modules['sam3.model.sam3_image_processor'].Sam3Processor = object
            import ultralytics_sam_tasks as sam

            processor = types.SimpleNamespace(
                confidence_threshold=0.25,
                reset_all_prompts=lambda state: None,
                set_text_prompt=lambda prompt, state: state)
            sam._load_sam3_models = lambda mode='image': processor
            state = {'original_width': 100, 'original_height': 100,
                     'boxes': [[10.2, 10, 10.4, 30],      # rounds to zero width
                               [10.2, 10, 10.8, 30],      # rounds to w=1, kept
                               [0, 0, 40, 40],
                               [0, 0, float('nan'), 40]],
                     'scores': [0.9, 0.8, 0.7, 0.6], 'masks': None}
            sam._get_sam3_frame_state = lambda *a, **k: state
            results = sam.sam3_query_frame('v', 0, text_prompt='car')
            assert [r['box'] for r in results] == [[10, 10, 11, 30], [0, 0, 40, 40]], results
            assert results.skipped_degenerate == 2, results.skipped_degenerate
            print('OK')
        """)
        self.assertIn('OK', out)


POSE_HARNESS = r"""
const fs = require('fs');
let notifyCount = 0, saveFrames = [], toasts = [];
let keydownHandler = null;
global.window = {
  addEventListener: (ev, fn) => { if (ev === 'keydown') keydownHandler = fn; },
  showToast: (m) => toasts.push(m),
  innerWidth: 1200,
};
global.document = {
  getElementById: () => null,
  createElement: () => ({ style: {}, classList: { add(){} }, appendChild(){}, remove(){} }),
  body: { appendChild(){} },
};
const chain = new Proxy(function(){}, {
  get: (t, k) => (k === 'length' ? 0 : (k === 'is' ? () => false : chain)),
  apply: () => chain,
});
global.$ = (sel) => (typeof sel === 'string' ? chain : { is: () => false });
eval(fs.readFileSync('static/js/annotation/annotator_pose.js', 'utf8')
  + '\nglobal.PoseAnnotator = PoseAnnotator;');

function makeCore(objects) {
  return {
    annotations: { objects: objects || [] },
    selectedObjectId: null, currentFrame: 5, _canvasFrame: 5,
    canvas: { style: {} }, zoom: 1, image: { naturalWidth: 100, naturalHeight: 100 },
    render() {}, saveAnnotations() { saveFrames.push(this.currentFrame); },
  };
}
function makePose(core) {
  const pose = Object.create(PoseAnnotator.prototype);
  Object.assign(pose, {
    core, embedded: true, isActiveFn: null,
    onObjectsChanged: () => { notifyCount++; },
    selectedKeypointIndex: null, hoveredKeypoint: null,
    draggedKeypointIndex: null, isDraggingPoint: false,
    draggedPointSnapshot: null, draggedPointStartPt: null, draggedPointMoved: false,
    isPlacingNewInstance: false, armedClass: null,
    isFreeformAdding: false, activeNewInstance: null,
    isGkdtModeActive: false, hoverPoint: null, nameInputEl: null,
  });
  pose.updateSidebarList = () => {};
  pose.updateVisibilityButtonsUI = () => {};
  return pose;
}
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
const obj = () => ({ id: 'p1', type: 'keypoint', label: 'person', bbox: null,
  keypoints: [{ name: 'a', x: 10, y: 10, v: 2 }, { name: 'b', x: 20, y: 20, v: 2 }] });

// confirmName / visibility / delete point / drag end notify
{
  const core = makeCore([obj()]); const pose = makePose(core);
  pose.activeNewInstance = core.annotations.objects[0];
  pose.nameInputEl = { value: 'nose', remove() {} };
  let n = notifyCount; pose.confirmNameInput();
  assert(notifyCount === n + 1, 'confirmName notify');
  core.selectedObjectId = 'p1'; pose.selectedKeypointIndex = 0;
  n = notifyCount; pose.setSelectedKeypointVisibility(1);
  assert(notifyCount === n + 1, 'visibility notify');
  n = notifyCount; pose.deleteSelection();
  assert(notifyCount === n + 1, 'delete point notify');
  pose.selectedKeypointIndex = 0; pose.isDraggingPoint = true;
  pose.draggedKeypointIndex = 0; pose.draggedPointMoved = true;
  n = notifyCount; pose.onMouseUp({ x: 30, y: 30 }, {});
  assert(notifyCount === n + 1, 'drag end notify');
  n = notifyCount; pose.onContextMenu({ x: 20, y: 20 }, {});
  assert(notifyCount === n + 1, 'context delete notify');
}
// freeform add unnamed + cancelName refresh
{
  const core = makeCore([]); const pose = makePose(core);
  const inst = { id: 'p9', type: 'keypoint', label: 'person', bbox: null, keypoints: [] };
  core.annotations.objects.push(inst);
  pose.isFreeformAdding = true; pose.activeNewInstance = inst;
  pose.showNameInput = () => { pose.nameInputEl = { value: '', remove() {} }; };
  let n = notifyCount;
  pose.onMouseDown({ x: 5, y: 5 }, { button: 0, clientX: 5, clientY: 5 });
  assert(inst.keypoints.length === 1 && notifyCount === n + 1, 'freeform add notify');
  n = notifyCount; pose.cancelNameInput();
  assert(inst.keypoints.length === 0 && notifyCount === n + 1, 'cancelName notify');
}
// cancelCurrent: emptied pose spliced AND saved on its own frame
{
  const core = makeCore([obj()]); const pose = makePose(core);
  const inst = core.annotations.objects[0];
  inst.keypoints = [];
  pose.isFreeformAdding = true; pose.activeNewInstance = inst;
  core.selectedObjectId = 'p1';
  saveFrames = []; let n = notifyCount;
  pose.cancelCurrent();
  assert(core.annotations.objects.length === 0, 'ghost spliced');
  assert(saveFrames.length === 1 && saveFrames[0] === 5, 'cancel saves own frame: ' + saveFrames);
  assert(notifyCount === n + 1, 'cancel notify');
  assert(core.selectedObjectId === null, 'selection cleared');
}
// cancelCurrent after a frame switch must not save to the wrong frame
{
  const core = makeCore([obj()]); const pose = makePose(core);
  const inst = core.annotations.objects[0];
  inst.keypoints = [];
  pose.isFreeformAdding = true; pose.activeNewInstance = inst;
  core.currentFrame = 6; core._canvasFrame = 5;  // switch already happened
  saveFrames = [];
  pose.cancelCurrent();
  assert(saveFrames.length === 0, 'no wrong-frame save');
}
// cancel with named points: kept + toast says so
{
  const core = makeCore([obj()]); const pose = makePose(core);
  pose.isFreeformAdding = true; pose.activeNewInstance = core.annotations.objects[0];
  toasts = [];
  pose.cancelCurrent();
  assert(core.annotations.objects[0].keypoints.length === 2, 'named points kept');
  assert(toasts.some(t => /named keypoint\(s\) kept/.test(t)), 'kept toast: ' + toasts);
}
// selection four places: hit select, empty deselect (Escape covered by code path parity)
{
  const core = makeCore([obj()]); const pose = makePose(core);
  let n = notifyCount;
  pose.onMouseDown({ x: 10, y: 10 }, { button: 0, clientX: 10, clientY: 10 });
  assert(core.selectedObjectId === 'p1' && notifyCount === n + 1, 'hit select notify');
  pose.isDraggingPoint = false;
  n = notifyCount;
  pose.onMouseDown({ x: 90, y: 90 }, { button: 0, clientX: 90, clientY: 90 });
  assert(core.selectedObjectId === null && notifyCount === n + 1, 'empty deselect notify');
}
// Escape: keypoint deselect, then object deselect, both notify
{
  const core = makeCore([obj()]); const pose = makePose(core);
  pose.bindShortcuts();
  core.selectedObjectId = 'p1'; pose.selectedKeypointIndex = 1;
  let n = notifyCount;
  keydownHandler({ key: 'Escape', target: {} });
  assert(pose.selectedKeypointIndex === null && notifyCount === n + 1, 'escape kp notify');
  n = notifyCount;
  keydownHandler({ key: 'Escape', target: {} });
  assert(core.selectedObjectId === null && notifyCount === n + 1, 'escape obj notify');
}
console.log('POSE-OK');
"""


class TestTrackingAndSam2Point(unittest.TestCase):
    def test_tracking_skips_degenerate_and_sam2_point_validates(self):
        out = run_python(STUB_PREAMBLE + """
            import contextlib
            import numpy as np
            torch = stub('torch')
            torch.is_tensor = lambda x: False
            torch.cuda = types.SimpleNamespace(is_available=lambda: False,
                                               empty_cache=lambda: None)
            torch.inference_mode = lambda: contextlib.nullcontext()
            torch.autocast = lambda **k: contextlib.nullcontext()
            torch.bfloat16 = torch.float16 = torch.float32 = object()
            cv2 = stub_cv2()
            cv2.imread = lambda p: np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.cvtColor = lambda img, code: img
            cv2.COLOR_BGR2RGB = 4
            cv2.RETR_CCOMP = 1; cv2.CHAIN_APPROX_SIMPLE = 2
            cv2.findContours = lambda m, mode, method: (
                [np.array([[[10, 10]], [[10, 39]]], dtype=np.int32)],
                np.array([[[-1, -1, -1, -1]]]))
            cv2.contourArea = lambda c: 0.0
            cv2.arcLength = lambda c, closed: 60.0
            cv2.approxPolyDP = lambda c, eps, closed: c
            stub('database', get_video_entity=lambda vu: {'width': 100, 'height': 100})
            stub('file_storage', ensure_frame_image=lambda vu, fn: os.path.abspath('README.md'))
            stub('settings_manager', load_settings=lambda: {}, get_device=lambda: 'cpu')
            for name in ['sam2', 'sam2.build_sam', 'sam2.automatic_mask_generator',
                         'sam2.sam2_image_predictor', 'sam3', 'sam3.model_builder',
                         'sam3.model', 'sam3.model.sam3_image_processor']:
                stub(name)
            sys.modules['sam2.build_sam'].build_sam2_video_predictor = lambda *a, **k: None
            sys.modules['sam2.build_sam'].build_sam2 = lambda *a, **k: None
            sys.modules['sam2.automatic_mask_generator'].SAM2AutomaticMaskGenerator = object
            sys.modules['sam2.sam2_image_predictor'].SAM2ImagePredictor = object
            sys.modules['sam3.model_builder'].build_sam3_multiplex_video_predictor = lambda *a, **k: None
            sys.modules['sam3.model_builder'].build_sam3_image_model = lambda *a, **k: None
            sys.modules['sam3.model.sam3_image_processor'].Sam3Processor = object
            import ultralytics_sam_tasks as sam

            # --- SAM2 point click: 1px-wide mask polygon falls back to box rect
            class Predictor:
                def set_image(self, img): pass
                def predict(self, point_coords=None, point_labels=None, multimask_output=None):
                    mask = np.zeros((100, 100), dtype=bool)
                    mask[10:40, 10] = True
                    return np.array([mask]), np.array([0.9]), np.zeros((1, 256, 256))
            sam._load_sam2_models = lambda mode='image': Predictor()
            sam._sam2_cached_state = {'image_path': None, 'mtime': None}
            bbox = sam.predict_box_from_point_ultralytics(
                os.path.abspath('README.md'), (10, 20))
            assert bbox is not None and bbox['x2'] - bbox['x1'] >= 1, bbox
            from prediction_validation import is_valid_polygon
            assert is_valid_polygon(bbox['polygon']), bbox

            # --- Tracking: thin track at small scale rounds to zero width -> skipped
            class FakeTensor:
                def __init__(self, arr): self._arr = arr
                def __gt__(self, v): return FakeTensor(self._arr > v)
                def squeeze(self): return self
                def cpu(self): return self
                def numpy(self): return self._arr
            masks = [FakeTensor(np.ones((10, 10))), FakeTensor(np.ones((10, 10)))]
            class TrackPredictor:
                def init_state(self, video_path=None): return {}
                def add_new_points_or_box(self, **k): pass
                def reset_state(self, state): pass
                def propagate_in_video(self, state):
                    yield 1, [1, 2], masks
            sam._load_sam2_models = lambda mode='video': TrackPredictor()
            sam.prepare_chunk_images = lambda *a, **k: ([0, 1], 100, 100)
            rects = {'n': 0}
            def fake_contours(mask, mode, method):
                rects['n'] += 1
                return [np.zeros((4, 1, 2), dtype=np.int32)], None
            cv2.findContours = fake_contours
            cv2.contourArea = lambda c: 100.0
            cv2.RETR_CCOMP = 1; cv2.CHAIN_APPROX_SIMPLE = 2
            boxes = [(10, 10, 1, 20), (10, 10, 30, 30)]  # scale 100/1024: first degenerates
            cv2.boundingRect = lambda c: boxes.pop(0)
            cv2.minAreaRect = lambda c: ((25, 25), (30, 30), 0.0)
            cv2.boxPoints = lambda r: np.array([[10, 10], [40, 10], [40, 40], [10, 40]], dtype=float)
            session = {'status': 'PROCESSING', 'results': {}, 'stop_requested': False}
            sam.track_video_ultralytics(
                'v', 0, 1, '10,10,40,40,car,id1\\n50,50,80,80,dog,id2', session)
            lines = [ln for ln in session['results'][1].split('\\n') if ln.strip()]
            assert len(lines) == 1 and ',dog,id2' in lines[0], session['results']
            assert session.get('skipped_degenerate') == 1, session
            print('OK')
        """)
        self.assertIn('OK', out)


class TestPoseNotifyJs(unittest.TestCase):
    def test_pose_notify_and_cancel_semantics(self):
        self.assertIn('POSE-OK', run_node(POSE_HARNESS))

    def test_load_frame_cancels_before_switching(self):
        with open(os.path.join(
                PROJECT_ROOT, 'static/js/annotation/annotation_core.js')) as fh:
            src = fh.read()
        body = src[src.index('    loadFrame(frameNumber, imageUrl) {'):]
        self.assertLess(body.index('this._cancelAnnotatorInteraction(true);'),
                        body.index('this.currentFrame = frameNumber;'))


LABELVIDEO_HARNESS = r"""
const fs = require('fs');
const html = fs.readFileSync('templates/labelVideo.html', 'utf8');
function slice(startMarker, endMarker) {
  const a = html.indexOf(startMarker);
  const b = html.indexOf(endMarker, a);
  if (a < 0 || b < 0) throw new Error('slice markers missing: ' + startMarker);
  return html.slice(a, b);
}
let toasts = [];
global.window = { annotationCore: null };
global.showToast = (m) => toasts.push(m);
let effectiveType = 'polygon';
global.getEffectiveTargetType = () => effectiveType;
global.syncAnnotationCoreAfterAdd = () => {};
const code = [
  slice('        // === Degenerate AI prediction validation',
        '        function parseSuggestionsFromString'),
  slice('        function parseSuggestionsFromString',
        '        function loadBboxesForFrame'),
  slice('        function computePredictionCentroid',
        '        function getEffectiveTargetType'),
  slice('        function buildAnnotationObjectFromPrediction',
        '        function syncAnnotationCoreAfterAdd'),
].join('\n').replace(/\{\{.*?\}\}/g, 'mixed');
eval(code);
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };

// centroid: degenerate sources give null, never an origin point
assert(computePredictionCentroid({ polygon: [[0,0],[5,5],[10,10]] }) === null, 'collinear centroid');
assert(computePredictionCentroid({ box: [0,0,0,0] }) === null, 'zero box centroid');
assert(JSON.stringify(computePredictionCentroid({ box: [0,0,20,10] })) === '[10,5]', 'box centroid');

// build: null instead of [0,0] ghost for every target type
for (const t of ['obb', 'points', 'bbox', 'polygon']) {
  effectiveType = t;
  assert(buildAnnotationObjectFromPrediction({}, 'car') === null, t + ' empty pred');
  assert(buildAnnotationObjectFromPrediction({ box: [0,0,0,10] }, 'car') === null, t + ' zero box');
  assert(buildAnnotationObjectFromPrediction(
    { polygon: [[0,0],[5,5],[10,10]] }, 'car') === null, t + ' collinear');
}
effectiveType = 'points';
const ptObj = buildAnnotationObjectFromPrediction({ box: [0,0,20,10] }, 'car');
assert(JSON.stringify(ptObj.points) === '[[10,5]]', 'points object');
effectiveType = 'polygon';
assert(buildAnnotationObjectFromPrediction(
  { polygon: [[0,0],[5,5],[10,10]], box: [0,0,20,10],
    holes: [[[0,0],[1,1],[2,2]]] }, 'car') === null,
  'collinear polygon never becomes a rectangle');
assert(buildAnnotationObjectFromPrediction(
  { polygon: [[0,0],[20,0],[20,10],[0,10]], box: [0,0,20,10],
    polygon_source: 'box_fallback' }, 'car') === null,
  'box_fallback polygon refused');
const polyObj = buildAnnotationObjectFromPrediction(
  { polygon: [[0,0],[20,0],[10,10]], box: [0,0,20,10],
    holes: [[[0,0],[1,1],[2,2]]] }, 'car');
assert(polyObj && polyObj.polygon.length === 3 && polyObj.holes.length === 0,
  'real polygon kept, degenerate hole filtered');
effectiveType = 'obb';
assert(buildAnnotationObjectFromPrediction(
  { obb: { corners: [[0,0],[20,0],[20,0.5],[0,0.5]], w: 20, h: 0.5 } }, 'car') === null,
  'thin obb rejected');
assert(buildAnnotationObjectFromPrediction(
  { obb: { corners: [[0,0],[20,0],[20,0.5],[0,0.5]], w: 20, h: 0.5 },
    box: [0,0,20,10] }, 'car') === null,
  'thin obb never becomes an axis-aligned fallback');
assert(buildAnnotationObjectFromPrediction(
  { obb: { corners: [[0,0],[20,0],[20,10],[0,10]], w: 20, h: 10,
           method_used: 'BBOX_FALLBACK' }, box: [0,0,20,10] }, 'car') === null,
  'BBOX_FALLBACK obb refused');

// parseSuggestions: degenerate lines dropped, valid kept
const sugs = parseSuggestionsFromString([
  '0,0,0,10,car,0.9',
  '0,0,20,20,dog,0.8,0;0|5;5|10;10',
  'nan,0,10,10,bird,0.7',
  '30,30,60,60,cat,0.6,30;30|60;30|60;60|30;60',
].join('\n'));
assert(sugs.length === 2 && sugs[0].label === 'dog' && sugs[1].label === 'cat',
  'suggestions filtered: ' + JSON.stringify(sugs));

// commitPredictionPoints: partition + skipped count
window.annotationCore = {
  annotations: { objects: [] }, selectedObjectId: null,
  getSelectedObject: () => null, nextZOrder: () => 0,
};
const info = commitPredictionPoints([
  { box: [0,0,20,10] }, { box: [0,0,0,0] },
  { polygon: [[0,0],[5,5],[10,10]] },
], 'car');
assert(info && info.count === 1 && info.skipped === 2, 'commit partition: ' + JSON.stringify(info));
assert(window.annotationCore.annotations.objects[0].points.length === 1, 'one point committed');
assert(commitPredictionPoints([{ box: [0,0,0,0] }], 'car') === null, 'all degenerate null');
console.log('LABELVIDEO-OK');
"""


class TestLabelVideoJs(unittest.TestCase):
    def test_degenerate_filtering(self):
        self.assertIn('LABELVIDEO-OK', run_node(LABELVIDEO_HARNESS))


if __name__ == '__main__':
    unittest.main()
