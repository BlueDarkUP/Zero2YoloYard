import unittest
from html.parser import HTMLParser
import app as main_app
import database

class ModalNestingDetector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.modal_stack = []
        self.nested_modal_errors = []
        self.all_modals = []
        self.tag_stack = []

    def handle_starttag(self, tag, attrs):
        attr_dict = dict(attrs)
        classes = attr_dict.get('class', '').split()
        element_id = attr_dict.get('id', '')
        
        is_modal = (tag == 'div' and 'modal' in classes)
        self.tag_stack.append((tag, is_modal, element_id))
        
        if is_modal:
            self.all_modals.append(element_id)
            if self.modal_stack:
                parent_modal = self.modal_stack[-1]
                self.nested_modal_errors.append(
                    f"Modal '{element_id}' is nested inside modal '{parent_modal}'"
                )
            self.modal_stack.append(element_id)

    def handle_endtag(self, tag):
        for i in range(len(self.tag_stack) - 1, -1, -1):
            t_tag, is_modal, element_id = self.tag_stack[i]
            if t_tag == tag:
                popped = self.tag_stack[i:]
                self.tag_stack = self.tag_stack[:i]
                for p_tag, p_is_modal, p_id in popped:
                    if p_is_modal and p_id in self.modal_stack:
                        self.modal_stack.remove(p_id)
                break

class TestModalHierarchyAndEndToEnd(unittest.TestCase):
    def setUp(self):
        self.client = main_app.app.test_client()
        main_app.app.config['TESTING'] = True
        admin = database.get_user_by_username('admin')
        if not admin:
            database.create_user('admin', 'Admin@123', 'System Administrator', 'admin', 'admin@example.com')
        from tests.helpers import ensure_test_user_ready
        ensure_test_user_ready('admin')
        with self.client.session_transaction() as sess:
            sess['user'] = {'user_id': 1, 'username': 'admin', 'role': 'admin'}

    def test_rendered_root_page_modal_hierarchy(self):
        resp = self.client.get('/')
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode('utf-8')
        
        detector = ModalNestingDetector()
        detector.feed(html)

        print(f"Total modals found on rendered / page: {len(detector.all_modals)}")
        for m_id in detector.all_modals:
            print(f"  - #{m_id}")

        self.assertIn('manageTasksModal', detector.all_modals)
        self.assertIn('createQaTaskModal', detector.all_modals)
        self.assertIn('reviewDecisionModal', detector.all_modals)
        self.assertIn('taskHistoryModal', detector.all_modals)
        self.assertIn('createUserModal', detector.all_modals)
        self.assertIn('editUserRoleModal', detector.all_modals)
        self.assertIn('resetUserPasswordModal', detector.all_modals)
        self.assertIn('selfChangePasswordModal', detector.all_modals)
        self.assertIn('sysConfirmModal', detector.all_modals)
        self.assertIn('sysPromptModal', detector.all_modals)

        self.assertEqual(
            len(detector.nested_modal_errors), 0,
            f"Detected nested modals causing grey screen: {detector.nested_modal_errors}"
        )
        print("PASS: Verified 0 nested modals. All modals are top-level and isolated!")

    def test_team_management_api_crud_full_cycle(self):
        test_username = 'test_qa_worker_99'
        existing = database.get_user_by_username(test_username)
        if existing:
            database.delete_user(existing['user_id'])

        create_payload = {
            'username': test_username,
            'password': 'Password@123',
            'display_name': 'Test QA Worker',
            'role': 'annotator',
            'email': 'qa_worker@example.com'
        }
        resp = self.client.post('/api/users', json=create_payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get('success'))
        created_user_id = data.get('user_id')
        self.assertIsNotNone(created_user_id)

        resp = self.client.get('/api/users')
        self.assertEqual(resp.status_code, 200)
        users = resp.get_json().get('users', [])
        found = next((u for u in users if u['username'] == test_username), None)
        self.assertIsNotNone(found)
        self.assertEqual(found['role'], 'annotator')
        self.assertTrue(found['is_active'])

        resp = self.client.put(f'/api/users/{created_user_id}', json={'role': 'reviewer'})
        self.assertEqual(resp.status_code, 200)
        resp = self.client.get('/api/users')
        users = resp.get_json().get('users', [])
        found = next((u for u in users if u['user_id'] == created_user_id), None)
        self.assertEqual(found['role'], 'reviewer')

        resp = self.client.post(f'/api/users/{created_user_id}/password', json={'password': 'NewPassword@456'})
        self.assertEqual(resp.status_code, 200)

        resp = self.client.put(f'/api/users/{created_user_id}', json={'is_active': False})
        self.assertEqual(resp.status_code, 200)
        resp = self.client.get('/api/users')
        users = resp.get_json().get('users', [])
        found = next((u for u in users if u['user_id'] == created_user_id), None)
        self.assertFalse(found['is_active'])

        resp = self.client.put(f'/api/users/{created_user_id}', json={'is_active': True})
        self.assertEqual(resp.status_code, 200)

        resp = self.client.delete(f'/api/users/{created_user_id}')
        self.assertEqual(resp.status_code, 200)
        resp = self.client.get('/api/users')
        users = resp.get_json().get('users', [])
        found = next((u for u in users if u['user_id'] == created_user_id), None)
        self.assertIsNone(found)

        print("PASS: Team Management API CRUD full cycle verified successfully!")

if __name__ == '__main__':
    unittest.main()
