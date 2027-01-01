import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import app as application


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
STATIC_JS = [
    'static/js/annotation/annotation_core.js',
    'static/js/annotation/annotator_multishape.js',
    'static/js/annotation/attribute_panel.js',
    'static/js/video/video_chunk_client.js',
]


class TestFrontendContracts(unittest.TestCase):
    def test_javascript_syntax(self):
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        for rel in STATIC_JS:
            with self.subTest(file=rel):
                result = subprocess.run([node, '--check', os.path.join(ROOT, rel)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr[:1000])

    def test_mixed_template_contract(self):
        # _label_mixed.html includes _attribute_panel.html; the
        # attribute markers live in the included file, so assert over
        # the merged content of both.
        html = ''
        for name in ('_label_mixed.html', '_attribute_panel.html'):
            path = os.path.join(ROOT, 'templates', name)
            with open(path, 'r', encoding='utf-8') as fh:
                html += fh.read()
        self.assertIn("_attribute_panel.html", html)
        for tool in ('bbox', 'polygon', 'polyline', 'points', 'ellipse', 'cuboid', 'select'):
            self.assertIn(f'data-tool="{tool}"', html)
        for marker in ('segmentation-object-list', 'attribute-occluded', 'attribute-zorder',
                       'attribute-new-name', 'attribute-save-schema'):
            self.assertIn(marker, html)

    def test_label_template_contract(self):
        with open(os.path.join(ROOT, 'templates', 'labelVideo.html'), 'r', encoding='utf-8') as fh:
            html = fh.read()
        for marker in ('_label_mixed.html', 'MultiShapeAnnotator', 'annotator_multishape.js',
                       'attribute_panel.js', 'video_chunk_client.js', 'setFrameImage',
                       'gop-cache-badge', 'loadAttributeSchemas'):
            self.assertIn(marker, html)
        self.assertIn("=== \"mixed\"", html)

    def test_upload_ui_contract(self):
        with open(os.path.join(ROOT, 'templates', 'root.html'), 'r', encoding='utf-8') as fh:
            html = fh.read()
        for marker in ('value="mixed"', 'id="storage-mode"', 'id="chunk-size"',
                       'importAnnotationsModal', 'backupRestoreModal',
                       '/api/backup/upload_restore', 'IMPORT_ANNOTATIONS',
                       'BACKUP_&_RESTORE'):
            self.assertIn(marker, html)

    def test_js_contracts(self):
        with open(os.path.join(ROOT, 'static/js/annotation/annotator_multishape.js'), 'r', encoding='utf-8') as fh:
            js = fh.read()
        for marker in ('class MultiShapeAnnotator', 'polyline', 'newObject(\'cuboid\'',
                       'pointInPolygon', 'finishCurrent'):
            self.assertIn(marker, js)
        with open(os.path.join(ROOT, 'static/js/annotation/annotation_core.js'), 'r', encoding='utf-8') as fh:
            core_js = fh.read()
        for marker in ('reorderSelected', 'getSortedObjects', 'nextZOrder'):
            self.assertIn(marker, core_js)
        with open(os.path.join(ROOT, 'static/js/annotation/attribute_panel.js'), 'r', encoding='utf-8') as fh:
            js = fh.read()
        for marker in ('renderAttributePanel', 'occluded', 'z_order', 'classes/attributes',
                       'attribute-save-schema'):
            self.assertIn(marker, js)
        with open(os.path.join(ROOT, 'static/js/video/video_chunk_client.js'), 'r', encoding='utf-8') as fh:
            js = fh.read()
        for marker in ('Z2YYCHK1', 'getFrameUrl', 'prefetchAround', 'URL.createObjectURL',
                       '/chunks/'):
            self.assertIn(marker, js)

    def test_templates_compile(self):
        env = application.app.jinja_env
        for name in ('root.html', 'labelVideo.html', '_label_mixed.html', '_attribute_panel.html'):
            with self.subTest(template=name):
                env.get_template(name)


if __name__ == '__main__':
    unittest.main()
