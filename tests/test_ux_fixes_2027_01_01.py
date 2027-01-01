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
        self.assertNotIn('telemetry-splash', self.layout)
    def test_switch_user_logs_out(self):
        self.assertRegex(self.layout, r'href="/api/auth/logout"[^>]*>\s*<i[^>]*></i> Switch User')
    def test_login_autofocus_caps(self):
        self.assertIn('autofocus', self.login); self.assertIn('CapsLock', self.login)
    def test_lang_zh(self):
        self.assertIn('lang="en"', self.layout)

class TestSetup(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s=read('templates/setup.html')
    def test_hardware_fail_branch(self): self.assertIn('Hardware detection failed',self.s)
    def test_no_auto_override_user_preset(self): self.assertIn('userTouchedPreset',self.s)
    def test_preset_copy_matches_params(self):
        self.assertIn('Res: 720p',self.s); self.assertNotIn('Workers:',self.s)
    def test_enter_does_not_submit_early(self): self.assertIn("e.key === 'Enter'",self.s)
    def test_autosave_default_on_speedrun_off(self):
        self.assertIn('id="wizard-autosave" checked',self.s)
        self.assertNotIn('id="wizard-speedrun" checked',self.s)
    def test_review_full(self): self.assertIn('rev-autosave',self.s); self.assertIn('rev-mirror',self.s)

class TestRoot(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s=read('templates/root.html')
    def test_settings_load_guard(self): self.assertIn('settingsLoaded',self.s)
    def test_class_colors_guard(self): self.assertIn('classColorsLoaded',self.s)
    def test_restore_confirm(self): self.assertIn('Confirm restore',self.s)
    def test_import_default_merge(self): self.assertNotIn('value="replace" selected',self.s)
    def test_no_ghost_users(self): self.assertNotIn('<option value="annotator">annotator</option>',self.s)
    def test_qa_yield_not_fake100(self): self.assertNotIn('pass_rate || 100',self.s)
    def test_video_annotate_entry(self): self.assertIn('btn-annotate-video',self.s)
    def test_aug_val_display(self): self.assertIn(".aug-val-display",self.s)

class TestDatasetAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s=read('templates/dataset_analysis.html')
    def test_save_disabled_until_loaded(self): self.assertIn('analysisLoaded',self.s)
    def test_chart_pinned(self): self.assertIn('chart.js@4',self.s)
    def test_preview_seq(self): self.assertIn('previewSeq',self.s)
    def test_dirty_guard(self): self.assertIn('augDirty',self.s)

class TestLabelVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s=read('templates/labelVideo.html')
    def test_no_fake_clip_classes(self): self.assertNotIn('GREEN_BALL',self.s)
    def test_suggestions_not_auto_saved(self): self.assertNotIn('saveCurrentFrameAnnotations(true);\n            } else {\n                window.suggestionBboxes = [];',self.s)
    def test_no_prefilled_qa_notes(self):
        self.assertNotIn('All requested frames annotated.',self.s)
        self.assertNotIn('High quality annotation pass certified.',self.s)
    def test_speedrun_partial_post(self): self.assertIn('speedrun_auto_next: newState',self.s)

if __name__=='__main__': unittest.main()
