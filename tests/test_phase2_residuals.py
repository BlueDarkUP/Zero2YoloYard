"""Regression tests for the 5 Phase 2 live-test residuals:

1. H-11: AnnotationCore frame switch during in-flight save never drops pending edits.
2. H-02: 5 AI Agent tools match real backend signatures, import_trained_model rejects
   disallowed extensions & preserves real extension, and model_id aliases resolve.
3. H-18: NaN/Infinity rejected with HTTP 400 (never 500) and blocked from bulk_save.
4. Exports: KITTI 3D canonical [l, w, h] & projection accuracy, Datumaro classification
   does not fabricate class 0 on background frames, Datumaro arrow/datumaro handle OBB
   without crashing, and YOLO-OBB clears stale labels before exporting.
5. Settings atomic HTTP POST updates (no lost keys under concurrency), backup partial
   checksums bypass detection, and non-dict JSON payloads returning 400 instead of 500.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import agent_hub
import app as web_app
import auth_tokens
import backup_restore
import config
import database
import file_storage
import local_model_manager
import settings_manager
from annotation_model import AnnotationData, AnnotationObject, cuboid3d_corners
from exporters.obb.yolo_obb import YoloObbExporter
from formats.datumaro_bridge import DatumaroExporter
from formats.kitti_io import Kitti3DExporter, Kitti3DImporter, _kitti_corners, _project_box
from tests.helpers import cleanup_video, create_frame_project, ensure_test_user_ready, unique_desc


class TestPhase2Residuals(unittest.TestCase):
    def setUp(self):
        self.created_videos = []
        self.created_models = []
        self.tmpdir = tempfile.mkdtemp(prefix='z2yy_p2res_')
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        self.orig_settings = settings_manager.load_settings()
        admin = database.get_user_with_hash_by_username('admin')
        self.admin_token = auth_tokens.generate_auth_token(admin, config.STORAGE_DIR)
        self.client = web_app.app.test_client()

    def tearDown(self):
        for vu in self.created_videos:
            cleanup_video(vu)
        for mu in self.created_models:
            try:
                database.delete_model(mu)
            except Exception:
                pass
            file_storage.delete_model_file(mu)
            file_storage.delete_label_file(mu)
        settings_manager.save_settings(self.orig_settings, overwrite=True)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _auth_headers(self):
        return {'Authorization': f'Bearer {self.admin_token}', 'Content-Type': 'application/json'}

    # ==================== 1. H-11 pending-save drop ====================

    def test_h11_frame_switch_preserves_pending_save(self):
        js_path = os.path.join(PROJECT_ROOT, 'static', 'js', 'annotation', 'annotation_core.js')
        # First verify syntax
        chk = subprocess.run(['node', '--check', js_path], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        harness = r"""
const fs = require('fs');
const vm = require('vm');

const calls = [];
let resolveFirstSave;
const firstSavePromise = new Promise((resolve) => { resolveFirstSave = resolve; });

global.window = { currentSettings: {}, showToast: () => {}, addEventListener: () => {} };
global.document = {
  getElementById: () => ({
    getContext: () => ({}),
    addEventListener: () => {},
    getBoundingClientRect: () => ({ width: 100, height: 100, left: 0, top: 0 }),
    width: 100, height: 100
  })
};
global.Image = class {};
global.fetch = (url, opts) => {
  if (url === '/saveFrameAnnotations') {
    const body = JSON.parse(opts.body);
    calls.push(body);
    if (calls.length === 1) {
      return firstSavePromise;
    }
    return Promise.resolve({
      ok: true,
      status: 200,
      json: () => Promise.resolve({ success: true, version: body.expected_version + 1 })
    });
  }
  return Promise.resolve({
    status: 200,
    json: () => Promise.resolve({ success: true, annotations: { objects: [], classifications: [] }, version: 1 })
  });
};

const code = fs.readFileSync(process.argv[1], 'utf8') + '\nglobal.AnnotationCore = AnnotationCore;\n';
vm.runInThisContext(code);

(async () => {
  const core = Object.create(global.AnnotationCore.prototype);
  core.videoUuid = 'vid1';
  core.currentFrame = 1;
  core.currentVersion = 5;
  core._frameVersions = new Map([[1, 5], [2, 1]]);
  core._pendingSaves = new Map();
  core._failedSaves = new Map();
  core._conflictSaves = new Map();
  core._inFlightSaveFrame = null;
  core._inFlightSaveSnapshot = null;
  core._isSaving = false;
  core._fetchSeq = 0;
  core.annotations = { objects: [{ id: 'a1' }], classifications: [] };
  core.history = [];
  core.historyIndex = -1;
  core.saveStateToHistory = () => {};
  core.updateSidebarList = () => {};
  core.render = () => {};

  // Start first save on Frame 1 (in flight)
  const p = core.saveAnnotations(false);
  // Edit Frame 1 again while first save is still in flight
  core.annotations = { objects: [{ id: 'a1' }, { id: 'a2' }], classifications: [] };
  core.saveAnnotations(false);
  // Immediately switch to Frame 2 BEFORE first save resolves
  core.currentFrame = 2;
  core.currentVersion = 1;
  core.annotations = { objects: [{ id: 'b1' }], classifications: [] };

  // Complete first save on Frame 1 -> version bumps to 6
  resolveFirstSave({ ok: true, status: 200, json: () => Promise.resolve({ success: true, version: 6 }) });
  await p;

  console.log(JSON.stringify(calls));
})().catch((e) => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(['node', '-e', harness, js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = json.loads(proc.stdout.strip())
        self.assertEqual(len(calls), 2, f'Expected both Frame 1 saves to be sent, got: {calls}')
        self.assertEqual(calls[0]['frame_number'], 1)
        self.assertEqual(calls[0]['expected_version'], 5)
        self.assertEqual(calls[1]['frame_number'], 1)
        self.assertEqual(calls[1]['expected_version'], 6)
        objs_second = json.loads(calls[1]['annotations_json'])['objects']
        self.assertEqual([o['id'] for o in objs_second], ['a1', 'a2'])

    # ==================== 2. H-02 AI agent tools + model import + aliases ====================

    def test_h02_model_id_aliases_resolve(self):
        self.assertEqual(local_model_manager.resolve_model_id('sam2.1_t'), 'sam2_tiny')
        self.assertEqual(local_model_manager.resolve_model_id('sam2.1_s'), 'sam2_small')
        self.assertEqual(local_model_manager.resolve_model_id('sam2.1_b'), 'sam2_base')
        self.assertEqual(local_model_manager.resolve_model_id('sam2.1_l'), 'sam2_large')
        self.assertEqual(local_model_manager.resolve_model_id('clip_vit_b32'), 'clip_b32')
        self.assertEqual(local_model_manager.resolve_model_id('clip_vit_b16'), 'clip_b16')
        self.assertEqual(local_model_manager.resolve_model_id('clip_vit_l14'), 'clip_l14')
        self.assertEqual(local_model_manager.resolve_model_id('sam3'), 'sam3_image')
        self.assertEqual(local_model_manager.resolve_model_id('sam2_tiny'), 'sam2_tiny')

    def test_h02_import_trained_model_rejects_txt_and_preserves_pt(self):
        bad_file = os.path.join(self.tmpdir, 'not_a_model.txt')
        with open(bad_file, 'w', encoding='utf-8') as f:
            f.write('hello')
        with self.assertRaises(ValueError):
            agent_hub.handle_import_trained_model({
                'description': unique_desc('bad_model'),
                'model_path': bad_file,
                'model_type': 'yolo_detect',
            })

        good_file = os.path.join(self.tmpdir, 'weights.pt')
        with open(good_file, 'wb') as f:
            f.write(b'fake-pt-weights')
        res = agent_hub.handle_import_trained_model({
            'description': unique_desc('good_model'),
            'model_path': good_file,
            'model_type': 'yolo_detect',
        })
        self.assertTrue(res['success'])
        self.created_models.append(res['model_uuid'])
        self.assertTrue(res['path'].endswith('.pt'), f"Expected .pt path, got {res['path']}")
        self.assertTrue(os.path.exists(res['path']))

    def test_h02_five_ai_agent_tools_wired_to_real_functions(self):
        vu = create_frame_project(unique_desc('agent_ai'), frames=1, with_media=True)
        self.created_videos.append(vu)

        import ai_models
        import clip_model
        import gkdt_tasks
        import ultralytics_sam_tasks

        with mock.patch.object(ultralytics_sam_tasks, 'predict_box_from_point_ultralytics',
                               return_value={'x1': 1, 'y1': 2, 'x2': 10, 'y2': 20}) as m_sam:
            r = agent_hub.handle_sam_prompt_predict({
                'video_uuid': vu, 'frame_number': 0,
                'points': [[15, 25]], 'point_labels': [1],
            })
            self.assertTrue(r['success'])
            m_sam.assert_called_once()
            _, kw = m_sam.call_args
            self.assertEqual(kw['points'], [{'x': 15.0, 'y': 25.0, 'label': 1}])

        with mock.patch.object(ultralytics_sam_tasks, 'sam3_query_frame',
                               return_value=[{'box': [1, 2, 10, 20], 'score': 0.9}]) as m_sam3:
            r = agent_hub.handle_sam_prompt_predict({
                'video_uuid': vu, 'frame_number': 0, 'box': [1, 2, 10, 20],
            })
            self.assertTrue(r['success'])
            m_sam3.assert_called_once()

        with mock.patch.object(ai_models, 'predict_by_class_text',
                               return_value=[{'box': [1, 2, 10, 20], 'score': 0.8}]) as m_lam_txt:
            r = agent_hub.handle_lam_predict({
                'video_uuid': vu, 'frame_number': 0, 'text_prompt': 'car', 'confidence': 0.3,
            })
            self.assertTrue(r['success'])
            m_lam_txt.assert_called_once_with(vu, 0, 'car', confidence_threshold=0.3)

        with mock.patch.object(ai_models, 'lam_predict',
                               return_value=({'bbox': {'x1': 1}, 'suggestions': []}, None)) as m_lam_pt:
            r = agent_hub.handle_lam_predict({
                'video_uuid': vu, 'frame_number': 0, 'point': [12, 34],
            })
            self.assertTrue(r['success'])
            m_lam_pt.assert_called_once_with(vu, 0, [12.0, 34.0])

        with mock.patch.object(gkdt_tasks, 'predict_pose_from_text',
                               return_value={'type': 'keypoint', 'keypoints': []}) as m_pose:
            r = agent_hub.handle_pose_predict({
                'video_uuid': vu, 'frame_number': 0, 'text_prompt': 'person', 'bbox': [0, 0, 50, 50],
            })
            self.assertTrue(r['success'])
            m_pose.assert_called_once_with(vu, 0, class_label='person', bbox=[0, 0, 50, 50])

        with mock.patch.object(clip_model.clip_manager, 'predict_zero_shot',
                               return_value=[{'class_name': 'cat', 'score': 0.8}, {'class_name': 'dog', 'score': 0.2}]):
            r = agent_hub.handle_clip_zero_shot({
                'video_uuid': vu, 'frame_number': 0, 'candidate_classes': ['cat', 'dog'],
            })
            self.assertEqual(r['best_class'], 'cat')
            self.assertAlmostEqual(r['probabilities']['cat'], 0.8)

        with mock.patch.object(clip_model, 'cluster_video_objects',
                               return_value=[{'cluster_id': 0, 'frame_numbers': [0], 'count': 1}]) as m_cls:
            r = agent_hub.handle_cluster_images({'video_uuid': vu, 'k_clusters': 1})
            self.assertEqual(r['video_uuid'], vu)
            m_cls.assert_called_once_with(vu, 1)

    # ==================== 3. H-18 NaN / Inf ====================

    def test_h18_nan_rejected_with_400_and_blocked_in_bulk_save(self):
        vu = create_frame_project(unique_desc('nan_test'), frames=2, with_media=False)
        self.created_videos.append(vu)

        bad_json = '{"objects":[{"id":"o1","type":"bbox","label":"car","bbox":[NaN,1,20,30]}],"classifications":[]}'
        resp = self.client.post(
            '/saveFrameAnnotations',
            data=json.dumps({
                'video_uuid': vu,
                'frame_number': 0,
                'annotations_json': bad_json,
                'expected_version': 1,
            }),
            headers=self._auth_headers(),
        )
        self.assertEqual(resp.status_code, 400, resp.get_data(as_text=True))

        inf_json = '{"objects":[{"id":"o1","type":"bbox","label":"car","bbox":[0,1,Infinity,30]}],"classifications":[]}'
        db_res = database.save_frame_annotations(vu, 0, inf_json, user='admin')
        self.assertFalse(db_res.get('success', False))

        # bulk_save must reject NaN string and NaN float dict
        written = database.bulk_save_frame_annotations(vu, [
            (0, bad_json),
            (1, {'objects': [{'id': 'o2', 'type': 'bbox', 'label': 'car', 'bbox': [float('nan'), 0, 10, 10]}], 'classifications': []}),
        ], user='admin')
        self.assertEqual(written, 0)
        self.assertEqual((database.get_frame_annotations(vu, 0) or {}).get('objects', []), [])
        self.assertEqual((database.get_frame_annotations(vu, 1) or {}).get('objects', []), [])

    # ==================== 4. Export silent-corruption residuals ====================

    def test_kitti3d_canonical_lwh_and_projection_alignment(self):
        # Standard KITTI line: h=1.50 w=1.80 l=4.00, loc=[1.0, 1.65, 12.0], ry=0.35
        kitti_root = os.path.join(self.tmpdir, 'kitti_in')
        lbl_dir = os.path.join(kitti_root, 'label_2')
        calib_dir = os.path.join(kitti_root, 'calib')
        os.makedirs(lbl_dir, exist_ok=True)
        os.makedirs(calib_dir, exist_ok=True)
        p2 = [721.5377, 0.0, 609.5593, 0.0,
              0.0, 721.5377, 172.854, 0.0,
              0.0, 0.0, 1.0, 0.0]
        with open(os.path.join(calib_dir, '000000.txt'), 'w', encoding='utf-8') as f:
            f.write('P2: ' + ' '.join(str(x) for x in p2) + '\n')
        with open(os.path.join(lbl_dir, '000000.txt'), 'w', encoding='utf-8') as f:
            f.write('Car 0.00 0 0.00 500.00 100.00 700.00 220.00 1.50 1.80 4.00 1.00 1.65 12.00 0.35\n')

        bundle = Kitti3DImporter().parse(kitti_root)
        obj = bundle.sequences[0].frames[0].objects[0]
        # Canonical internal dimensions must be [l, w, h]
        self.assertEqual(obj.cuboid['dimensions'], [4.0, 1.8, 1.5])
        # cuboid3d_corners must match KITTI reference _kitti_corners + _project_box within 0.1px
        ref_pts = _project_box(_kitti_corners([1.0, 1.65, 12.0], [1.5, 1.8, 4.0], 0.35), p2)
        got_pts = cuboid3d_corners(obj.cuboid)
        self.assertEqual(len(got_pts), 8)
        for p_ref, p_got in zip(ref_pts, got_pts):
            self.assertLess(math.hypot(p_ref[0] - p_got[0], p_ref[1] - p_got[1]), 0.1)

        # Re-export must emit KITTI standard h w l order (1.50 1.80 4.00)
        kitti_out = os.path.join(self.tmpdir, 'kitti_out')
        ann = AnnotationData(objects=[
            AnnotationObject(id='c1', type='cuboid', label='Car', bbox=obj.bbox, cuboid=obj.cuboid)
        ])
        Kitti3DExporter().export(kitti_out, [{'frame_number': 0, 'annotations': ann}], ['Car'], save_media=False)
        out_line = open(os.path.join(kitti_out, 'label_2', '000000.txt'), 'r', encoding='utf-8').read().strip()
        parts = out_line.split()
        self.assertEqual(parts[8:11], ['1.50', '1.80', '4.00'])

    def test_datumaro_cls_no_fabricated_label_and_arrow_obb_no_crash(self):
        # 1) Classification background frame must NOT fabricate Label(0)
        cls_out = os.path.join(self.tmpdir, 'dm_cls')
        frames_cls = [
            {'frame_number': 0, 'width': 32, 'height': 32, 'annotations': AnnotationData(classifications=['cat'])},
            {'frame_number': 1, 'width': 32, 'height': 32, 'annotations': AnnotationData.empty()},
        ]
        DatumaroExporter('datumaro', 'Datumaro', 'datumaro', classification_mode=True).export(
            cls_out, frames_cls, ['cat', 'dog'], save_media=False
        )
        ann_json = json.load(open(os.path.join(cls_out, 'annotations', 'train.json'), 'r', encoding='utf-8'))
        by_id = {item['id']: item['annotations'] for item in ann_json['items']}
        self.assertEqual(len(by_id['0']), 1)
        self.assertEqual(by_id['1'], [], 'Background frame must not have a fabricated class 0 label')

        # 2) Arrow & Datumaro exporters must succeed on OBB without NotImplementedError
        obb_ann = AnnotationData(objects=[
            AnnotationObject(
                id='o1', type='obb', label='car',
                points=[[10, 10], [30, 10], [30, 20], [10, 20]],
                angle_deg=30.0,
                obb={'cx': 20.0, 'cy': 15.0, 'w': 20.0, 'h': 10.0, 'angle_deg': 30.0},
            )
        ])
        for key in ('arrow', 'datumaro'):
            out_dir = os.path.join(self.tmpdir, f'dm_{key}')
            DatumaroExporter(key, key, key).export(
                out_dir, [{'frame_number': 0, 'width': 64, 'height': 64, 'annotations': obb_ann}],
                ['car'], save_media=False,
            )
            self.assertTrue(os.path.isdir(out_dir))

    def test_yolo_obb_clears_stale_labels(self):
        out_dir = os.path.join(self.tmpdir, 'yolo_obb_out')
        stale_lbl = os.path.join(out_dir, 'labels', 'train', 'stale_old_frame.txt')
        os.makedirs(os.path.dirname(stale_lbl), exist_ok=True)
        with open(stale_lbl, 'w', encoding='utf-8') as f:
            f.write('0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n')
        YoloObbExporter().export(out_dir, [], ['car'], eval_percent=0, test_percent=0)
        self.assertFalse(os.path.exists(stale_lbl), 'Stale label file should be removed on re-export')

    # ==================== 5. Settings race, Backup partial checksums, Route 500 guards ====================

    def test_settings_http_concurrent_updates_preserve_all_keys(self):
        updates = [
            {'canvas_line_width': 3},
            {'canvas_point_radius': 6},
            {'canvas_history_limit': 75},
            {'default_preannotation_conf': 0.65},
            {'sam_mask_confidence': 0.82},
            {'gkdt_bbox_padding': 0.25},
        ]
        barrier = threading.Barrier(len(updates))
        statuses = []

        def worker(payload):
            c = web_app.app.test_client()
            barrier.wait()
            r = c.post('/api/settings', data=json.dumps(payload), headers=self._auth_headers())
            statuses.append(r.status_code)

        threads = [threading.Thread(target=worker, args=(u,)) for u in updates]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(statuses, [200] * len(updates))
        final = settings_manager.load_settings()
        for u in updates:
            for k, v in u.items():
                self.assertEqual(final.get(k), v, f'Lost concurrent HTTP update for key {k}')

    def test_backup_partial_checksums_rejected(self):
        zip_path = os.path.join(self.tmpdir, 'partial.zip')
        entities_bytes = b'{"videos":[]}'
        ann_bytes = b'tampered-content'
        manifest = {
            'format': backup_restore.BACKUP_FORMAT,
            'version': backup_restore.BACKUP_VERSION,
            'checksums': {
                'entities.json': hashlib.sha256(entities_bytes).hexdigest(),
                # annotations.jsonl.gz intentionally omitted
            },
        }
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('manifest.json', json.dumps(manifest))
            zf.writestr('entities.json', entities_bytes)
            zf.writestr('annotations.jsonl.gz', ann_bytes)

        result = backup_restore.validate_checksums(zip_path)
        self.assertFalse(result['ok'])
        self.assertTrue(
            any(f.get('path') == 'annotations.jsonl.gz' and f.get('error') == 'missing_from_checksums'
                for f in result['failures']),
            f'Expected missing_from_checksums failure, got: {result}'
        )

    def test_non_dict_json_payloads_return_400_not_500(self):
        routes = [
            '/api/settings',
            '/createTask',
            '/updateTaskStatus',
            '/deleteVideo',
            '/deleteTask',
            '/deleteDataset',
            '/deleteModel',
            '/createDataset',
            '/cancelTask',
            '/api/complete_setup',
        ]
        for route in routes:
            r = self.client.post(route, data='["not-a-dict"]', headers=self._auth_headers())
            self.assertEqual(r.status_code, 400, f'Expected 400 for {route}, got {r.status_code}: {r.get_data(as_text=True)}')


if __name__ == '__main__':
    unittest.main()
