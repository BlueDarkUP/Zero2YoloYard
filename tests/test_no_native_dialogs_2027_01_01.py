import os, re, glob, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

def sources():
    for pat in ('templates/*.html', 'static/js/**/*.js'):
        for p in glob.glob(os.path.join(ROOT, pat), recursive=True):
            with open(p, encoding='utf-8') as f:
                yield os.path.relpath(p, ROOT), f.read()

class TestNoNativeDialogs(unittest.TestCase):
    def test_no_native_alert_confirm_prompt(self):
        bad = []
        for name, src in sources():
            for i, line in enumerate(src.splitlines(), 1):
                if re.search(r'(?<![\w.])(?:window\.)?(alert|confirm|prompt)\s*\(', line):
                    # allow our own helpers sysConfirm/sysPrompt/z2yConfirm etc (word boundary excludes)
                    bad.append(f'{name}:{i}: {line.strip()[:100]}')
        self.assertEqual(bad, [], 'native dialogs remain:\n' + '\n'.join(bad))

    def test_promise_helpers_defined(self):
        with open(os.path.join(ROOT, 'templates/layout.html'), encoding='utf-8') as f:
            layout = f.read()
        for name in ('window.z2yConfirm', 'window.z2yPrompt', 'window.z2yAlert'):
            self.assertIn(name, layout)

    def test_confirm_modal_keyboard_and_focus(self):
        with open(os.path.join(ROOT, 'templates/layout.html'), encoding='utf-8') as f:
            layout = f.read()
        self.assertIn('sysConfirmModal', layout)
        self.assertRegex(layout, r"e\.key === 'Enter'")

if __name__ == '__main__':
    unittest.main()
