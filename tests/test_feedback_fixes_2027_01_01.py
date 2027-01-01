import os, unittest
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
def read(p):
    with open(os.path.join(ROOT,p),encoding='utf-8') as f: return f.read()

class TestFeedbackFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=read('templates/root.html'); cls.label=read('templates/labelVideo.html')
        cls.db=read('database.py'); cls.app=read('app.py')
    def test_admin_self_review_allowed_reviewer_not(self):
        # self-review ban must exempt admin (single-user), keep for reviewer
        self.assertIn("operator == assigned_to and op_role != 'admin'", self.db)
    def test_approve_reject_not_silently_disabled(self):
        # buttons clickable with explanation instead of disabled-no-reaction
        self.assertNotIn('disabled title="Only pending-review tasks can be approved"', self.label)
        self.assertIn('Click SUBMIT QA first', self.label)
    def test_quick_annotate_vs_task_labels(self):
        self.assertIn('Quick Annotate', self.root)
        self.assertIn('Tasks/Assign', self.root)
    def test_nonadmin_settings_no_sys_error(self):
        self.assertIn("CURRENT_ROLE !== 'admin'", self.root)
        self.assertIn('Settings are admin-only', self.root)
    def test_loadsettings_clears_dirty_after_fill(self):
        i=self.root.index('loadClassColorManager();')
        self.assertIn('setSettingsDirty(false)', self.root[i:i+200])
    def test_quick_entry_prefers_own_task(self):
        self.assertIn("assigned_to') == current_username", self.app)

if __name__=='__main__': unittest.main()
