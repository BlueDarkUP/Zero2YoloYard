import os, re, unittest
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
def read(p):
    with open(os.path.join(ROOT,p),encoding='utf-8') as f: return f.read()

class TestGlobalLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.layout=read('templates/layout.html'); cls.login=read('templates/login.html')
    def test_showtoast_defined_in_layout(self):
        self.assertIn('window.showToast', self.layout)
    def test_no_fake_telemetry(self):
        self.assertNotIn('Math.random() * (18 - 8', self.layout)
        self.assertNotIn('SYSTEM_LOAD', self.layout)
    def test_sysalert_escapes_and_info(self):
        self.assertIn('escapeHtmlText(message)', self.layout)
        self.assertIn("type === 'info'", self.layout)
    def test_sysconfirm_options_and_cancel(self):
        self.assertIn('onCancel', self.layout); self.assertIn('confirmText', self.layout)
    def test_sysprompt_ime_and_empty(self):
        self.assertIn('isComposing', self.layout)
    def test_splash_guarded(self):
        self.assertIn('dismissSplash', self.layout)
    def test_switch_user_logs_out(self):
        self.assertRegex(self.layout, r'href="/api/auth/logout"[^>]*>\s*<i[^>]*></i> Switch User')
    def test_login_autofocus_caps(self):
        self.assertIn('autofocus', self.login); self.assertIn('CapsLock', self.login)
    def test_lang_zh(self):
        self.assertIn('lang="zh-CN"', self.layout)

if __name__=='__main__': unittest.main()
