import os
import sys
import time
import unittest
import torch
from PIL import Image

import config
import settings_manager
import local_model_manager
import ai_models
from app import app


class TestMobileNetSettingsIntegration(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.original_settings = settings_manager.load_settings()

    def tearDown(self):
        settings_manager.save_settings(self.original_settings)
        ai_models.clear_mobilenet_qc_cache()

    def test_01_registry_contains_mobilenet(self):
        """Verify get_model_registry contains mobilenet_v3_large and mobilenet_v3_small."""
        registry = local_model_manager.get_model_registry()
        reg_ids = [m["id"] for m in registry]
        self.assertIn("mobilenet_v3_large", reg_ids)
        self.assertIn("mobilenet_v3_small", reg_ids)

        m_large = next(m for m in registry if m["id"] == "mobilenet_v3_large")
        self.assertEqual(m_large["engine"], "MobileNet")
        self.assertEqual(m_large["ext"], ".pth")
        self.assertEqual(m_large["type"], "file")
        self.assertIn("mobilenet_v3_large", m_large["path"])
        self.assertEqual(m_large["url"], "https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth")

        m_small = next(m for m in registry if m["id"] == "mobilenet_v3_small")
        self.assertEqual(m_small["engine"], "MobileNet")
        self.assertEqual(m_small["ext"], ".pth")
        self.assertEqual(m_small["type"], "file")
        self.assertIn("mobilenet_v3_small", m_small["path"])
        self.assertEqual(m_small["url"], "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth")

    def test_02_settings_manager_mobilenet_configuration(self):
        """Verify settings_manager defaults, sanitization, and persistence for mobilenet_model_name."""
        self.assertIn("mobilenet_model_name", settings_manager.DEFAULT_SETTINGS)
        self.assertEqual(settings_manager.DEFAULT_SETTINGS["mobilenet_model_name"], "mobilenet_v3_large")

        # Test sanitize valid values
        sanitized_small = settings_manager.sanitize_settings({"mobilenet_model_name": "mobilenet_v3_small"})
        self.assertEqual(sanitized_small["mobilenet_model_name"], "mobilenet_v3_small")

        sanitized_large = settings_manager.sanitize_settings({"mobilenet_model_name": "mobilenet_v3_large"})
        self.assertEqual(sanitized_large["mobilenet_model_name"], "mobilenet_v3_large")

        # Test sanitize invalid fallback
        sanitized_invalid = settings_manager.sanitize_settings({"mobilenet_model_name": "invalid_arch"})
        self.assertEqual(sanitized_invalid["mobilenet_model_name"], "mobilenet_v3_large")

        # Test persistence
        settings_manager.save_settings({"mobilenet_model_name": "mobilenet_v3_small"})
        loaded = settings_manager.load_settings()
        self.assertEqual(loaded["mobilenet_model_name"], "mobilenet_v3_small")

    def test_03_flask_api_settings_endpoints(self):
        """Verify /api/settings GET and POST endpoints include mobilenet_model_name and clear cache on change."""
        res = self.client.get('/api/settings')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertIn('mobilenet_model_name', data['settings'])

        # Pre-populate cache
        ai_models.get_mobilenet_qc_model()
        self.assertIsNotNone(ai_models._mobilenet_qc_cache["model"])

        # POST change setting
        post_res = self.client.post('/api/settings', json={
            'mobilenet_model_name': 'mobilenet_v3_small'
        })
        self.assertEqual(post_res.status_code, 200)
        post_data = post_res.get_json()
        self.assertTrue(post_data['success'])

        # Verify cache was cleared
        self.assertIsNone(ai_models._mobilenet_qc_cache["model"])

        # Reset endpoint test
        reset_res = self.client.post('/api/settings/reset')
        self.assertEqual(reset_res.status_code, 200)
        reset_data = reset_res.get_json()
        self.assertEqual(reset_data['settings']['mobilenet_model_name'], 'mobilenet_v3_large')

    def test_04_flask_local_models_status_and_download(self):
        """Verify /api/local_models/status returns mobilenet models and download starts."""
        res = self.client.get('/api/local_models/status')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data['success'])
        ids = [m['id'] for m in data['models']]
        self.assertIn('mobilenet_v3_large', ids)
        self.assertIn('mobilenet_v3_small', ids)

        # Trigger download of mobilenet_v3_small
        dl_res = self.client.post('/api/local_models/download', json={
            'model_id': 'mobilenet_v3_small',
            'use_mirror': True
        })
        self.assertIn(dl_res.status_code, [200, 400])  # 200 if started, 400 if already running

        # Wait briefly for download/adoption to finish
        for _ in range(30):
            st_res = self.client.get('/api/local_models/download_status/mobilenet_v3_small')
            self.assertEqual(st_res.status_code, 200)
            st_data = st_res.get_json()
            if st_data['status']['status'] in ['ready', 'error']:
                break
            time.sleep(0.5)

        self.assertEqual(st_data['status']['status'], 'ready')

        # Check model presence
        m_def = next(m for m in local_model_manager.get_model_registry() if m["id"] == "mobilenet_v3_small")
        present, size_mb = local_model_manager.check_model_presence(m_def)
        self.assertTrue(present)
        self.assertGreaterEqual(size_mb, 9.0)

    def test_05_local_weights_loaded_by_ai_models(self):
        """Verify ai_models loads from local checkpoint and produces correct embeddings."""
        settings_manager.save_settings({"mobilenet_model_name": "mobilenet_v3_small"})
        ai_models.clear_mobilenet_qc_cache()

        model = ai_models.get_mobilenet_qc_model()
        self.assertIsNotNone(model)

        # Create dummy image and extract features
        img = Image.new('RGB', (100, 100), color=(120, 150, 200))
        features = ai_models.extract_mobilenet_features(img, [[10, 10, 60, 60]])
        self.assertEqual(len(features), 1)
        self.assertEqual(features[0].shape[0], 576)  # MobileNetV3-Small is 576-dim

        # Test Large download and load
        local_model_manager.start_download('mobilenet_v3_large', use_mirror=True)
        for _ in range(30):
            status = local_model_manager.get_download_status('mobilenet_v3_large')
            if status and status.get('status') in ['ready', 'error']:
                break
            time.sleep(0.5)

        self.assertEqual(status['status'], 'ready')
        settings_manager.save_settings({"mobilenet_model_name": "mobilenet_v3_large"})
        ai_models.clear_mobilenet_qc_cache()
        large_model = ai_models.get_mobilenet_qc_model()
        self.assertIsNotNone(large_model)
        large_features = ai_models.extract_mobilenet_features(img, [[10, 10, 60, 60]])
        self.assertEqual(len(large_features), 1)
        self.assertEqual(large_features[0].shape[0], 960)  # MobileNetV3-Large features+avgpool is 960-dim

    def test_06_root_template_contains_mobilenet_ui_elements(self):
        """Verify templates/root.html includes required select fields, badges, and download buttons."""
        with open(os.path.join(config.BASE_DIR, 'templates', 'root.html'), 'r', encoding='utf-8') as f:
            content = f.read()

        self.assertIn('setting-mobilenet-model', content)
        self.assertIn('setting-mobilenet-model-qc', content)
        self.assertIn('mobilenet-status-badge', content)
        self.assertIn('mobilenet-qc-status-badge', content)
        self.assertIn('btn-download-mobilenet-now', content)
        self.assertIn('btn-download-mobilenet-qc', content)
        self.assertIn('mobilenet-quick-download-status', content)
        self.assertIn('mobilenet-qc-quick-download-status', content)
        self.assertIn('updateMobileNetBadges', content)
        self.assertIn('SEMANTIC_WEIGHT (MobileNetV3)', content)

    def test_07_agent_tool_reset_settings_clears_cache(self):
        """Verify agent_hub reset tool clears MobileNet QC cache."""
        import agent_hub
        # Pre-populate cache
        ai_models.get_mobilenet_qc_model()
        self.assertIsNotNone(ai_models._mobilenet_qc_cache["model"])

        # Reset via agent tool
        res = agent_hub.handle_reset_settings({})
        self.assertTrue(res["success"])
        self.assertIsNone(ai_models._mobilenet_qc_cache["model"])

    def test_08_check_model_presence_auto_adoption(self):
        """Verify check_model_presence automatically adopts weights from torch hub cache."""
        m_def = next(m for m in local_model_manager.get_model_registry() if m["id"] == "mobilenet_v3_small")
        present, size_mb = local_model_manager.check_model_presence(m_def)
        self.assertTrue(present)
        self.assertGreaterEqual(size_mb, 9.0)


if __name__ == '__main__':
    unittest.main()

