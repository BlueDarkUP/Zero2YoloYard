"""
Automated Integration Test Suite for Commercial RBAC & QA APIs in app.py
Using Flask Test Client
"""
import unittest
import json
import app as main_app
import database

class TestAppCommercialAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        main_app.app.config['TESTING'] = True
        from tests.helpers import ensure_test_user_ready
        ensure_test_user_ready('admin', 'reviewer', 'annotator')
        cls.client = main_app.app.test_client()

    def test_01_unauthenticated_access(self):
        # /api/auth/me should return 401 when not logged in
        res = self.client.get('/api/auth/me')
        self.assertEqual(res.status_code, 401)
        data = res.get_json()
        self.assertFalse(data['success'])

        # Admin route should return 401 when not logged in
        res = self.client.get('/api/users')
        self.assertEqual(res.status_code, 401)

    def test_02_login_and_logout(self):
        # Bad login
        res = self.client.post('/api/auth/login', json={'username': 'admin', 'password': 'wrongpassword'})
        self.assertEqual(res.status_code, 401)

        # Successful login as admin
        res = self.client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['user']['role'], 'admin')

        # Check me
        res_me = self.client.get('/api/auth/me')
        self.assertEqual(res_me.status_code, 200)
        self.assertEqual(res_me.get_json()['user']['username'], 'admin')

        # Logout
        res_out = self.client.post('/api/auth/logout')
        self.assertEqual(res_out.status_code, 200)

        # Me should now fail
        res_after = self.client.get('/api/auth/me')
        self.assertEqual(res_after.status_code, 401)

    def test_03_rbac_permissions(self):
        # Login as annotator
        self.client.post('/api/auth/login', json={'username': 'annotator', 'password': 'annotator123'})

        # Annotator attempting to access admin route /api/users
        res_forbidden = self.client.get('/api/users')
        self.assertEqual(res_forbidden.status_code, 403)

        # Annotator attempting to review a task
        res_rev = self.client.post('/api/tasks/fake_task_id/review', json={'decision': 'APPROVED'})
        self.assertEqual(res_rev.status_code, 403)

        # Logout annotator
        self.client.post('/api/auth/logout')

        # Login as admin
        self.client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        res_users = self.client.get('/api/users')
        self.assertEqual(res_users.status_code, 200)
        self.assertIn('users', res_users.get_json())
        self.client.post('/api/auth/logout')

    def test_04_user_management_crud(self):
        # Login as admin
        self.client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})

        # Create user via API
        new_username = 'qa_specialist_99'
        res_create = self.client.post('/api/users', json={
            'username': new_username,
            'password': 'mypassword123',
            'display_name': 'QA Specialist 99',
            'role': 'reviewer',
            'email': 'qa99@example.com'
        })
        self.assertEqual(res_create.status_code, 200)
        user_id = res_create.get_json()['user_id']

        # Update user
        res_up = self.client.put(f'/api/users/{user_id}', json={
            'display_name': 'QA Master 99'
        })
        self.assertEqual(res_up.status_code, 200)

        # Password change: short password rejected
        res_pw_short = self.client.post(f'/api/users/{user_id}/password', json={
            'password': '123'
        })
        self.assertEqual(res_pw_short.status_code, 400)

        # Password change: non-existent user rejected
        res_pw_nonexist = self.client.post('/api/users/999999/password', json={
            'password': 'validpassword123'
        })
        self.assertEqual(res_pw_nonexist.status_code, 400)

        # Password change: valid
        res_pw = self.client.post(f'/api/users/{user_id}/password', json={
            'password': 'brandnewpassword123'
        })
        self.assertEqual(res_pw.status_code, 200)

        # Delete user
        res_del = self.client.delete(f'/api/users/{user_id}')
        self.assertEqual(res_del.status_code, 200)

        self.client.post('/api/auth/logout')

    def test_05_qa_workflow_api(self):
        # 1. Login as admin to create task
        self.client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
        import time
        test_desc = f"qa_test_vid_{int(time.time()*1000)}"
        database.create_video_entry(test_desc, "test.mp4", 1024, int(time.time()*1000))
        all_vids = database.get_all_video_list()
        vid = [v for v in all_vids if v['description'] == test_desc][0]
        vid_uuid = vid['video_uuid']
        with database.engine.begin() as conn:
            conn.execute(database.text("UPDATE videos SET frame_count = 100, status = 'READY' WHERE video_uuid = :u"), {"u": vid_uuid})

        res_task = self.client.post('/createTask', json={
            'video_uuid': vid_uuid,
            'assigned_to': 'annotator',
            'reviewer': 'reviewer',
            'priority': 'URGENT',
            'description': 'Integration QA Test Task',
            'start_frame': 10,
            'end_frame': 20
        })
        self.assertEqual(res_task.status_code, 200)
        task_uuid = res_task.get_json()['task_uuid']
        self.client.post('/api/auth/logout')

        # 2. Login as annotator and submit task
        self.client.post('/api/auth/login', json={'username': 'annotator', 'password': 'annotator123'})
        res_submit = self.client.post(f'/api/tasks/{task_uuid}/submit', json={
            'notes': 'Annotated all 5 frames with bbox'
        })
        self.assertEqual(res_submit.status_code, 200)
        self.client.post('/api/auth/logout')

        # 3. Login as reviewer and reject task
        self.client.post('/api/auth/login', json={'username': 'reviewer', 'password': 'reviewer123'})
        res_reject = self.client.post(f'/api/tasks/{task_uuid}/review', json={
            'decision': 'REJECTED',
            'notes': 'Frame 88882 has loose bounding box'
        })
        self.assertEqual(res_reject.status_code, 200)

        # Check task state
        res_history = self.client.get(f'/api/tasks/{task_uuid}/history')
        self.assertEqual(res_history.status_code, 200)
        self.assertGreaterEqual(len(res_history.get_json()['history']), 2)
        self.client.post('/api/auth/logout')

        # 3b. Annotator fixes and re-submits after rejection (strict state machine)
        self.client.post('/api/auth/login', json={'username': 'annotator', 'password': 'annotator123'})
        res_resubmit = self.client.post(f'/api/tasks/{task_uuid}/submit', json={
            'notes': 'Fixed bounding box on frame 88882'
        })
        self.assertEqual(res_resubmit.status_code, 200)
        self.client.post('/api/auth/logout')

        # 4. Reviewer approves re-submitted task
        self.client.post('/api/auth/login', json={'username': 'reviewer', 'password': 'reviewer123'})
        res_approve = self.client.post(f'/api/tasks/{task_uuid}/review', json={
            'decision': 'APPROVED',
            'notes': 'Re-verified and approved!'
        })
        self.assertEqual(res_approve.status_code, 200)

        # 5. Check QA Statistics
        res_stats = self.client.get('/api/qa/statistics')
        self.assertEqual(res_stats.status_code, 200)
        stats = res_stats.get_json()['statistics']
        self.assertIn('approved_count', stats)
        self.assertIn('pass_rate', stats)

        # Cleanup
        database.delete_task(task_uuid)
        database.delete_video(vid_uuid)
        self.client.post('/api/auth/logout')

    def test_06_self_change_password_api(self):
        # 1. Unauthenticated attempt -> 401
        res_unauth = self.client.post('/api/auth/change_password', json={
            'old_password': 'any',
            'new_password': 'newpassword123'
        })
        self.assertEqual(res_unauth.status_code, 401)

        # 2. Login as annotator
        self.client.post('/api/auth/login', json={'username': 'annotator', 'password': 'annotator123'})

        # 3. Missing old_password -> 400
        res_missing = self.client.post('/api/auth/change_password', json={
            'new_password': 'newpassword123'
        })
        self.assertEqual(res_missing.status_code, 400)

        # 4. Short new_password (< 6) -> 400
        res_short = self.client.post('/api/auth/change_password', json={
            'old_password': 'annotator123',
            'new_password': '123'
        })
        self.assertEqual(res_short.status_code, 400)

        # 4b. Whitespace new_password -> 400
        res_ws = self.client.post('/api/auth/change_password', json={
            'old_password': 'annotator123',
            'new_password': '      ',
            'confirm_password': '      '
        })
        self.assertEqual(res_ws.status_code, 400)

        # 5. Mismatched confirm_password -> 400
        res_mismatch = self.client.post('/api/auth/change_password', json={
            'old_password': 'annotator123',
            'new_password': 'validpassword123',
            'confirm_password': 'differentpassword123'
        })
        self.assertEqual(res_mismatch.status_code, 400)

        # 6. Wrong old password -> 400
        res_wrong = self.client.post('/api/auth/change_password', json={
            'old_password': 'incorrect_current_pw',
            'new_password': 'validpassword123',
            'confirm_password': 'validpassword123'
        })
        self.assertEqual(res_wrong.status_code, 400)

        # 7. Valid change password (with Unicode and emojis) -> 200
        unicode_pw = '🔒新密码_2026_🚀'
        res_ok = self.client.post('/api/auth/change_password', json={
            'old_password': 'annotator123',
            'new_password': unicode_pw,
            'confirm_password': unicode_pw
        })
        self.assertEqual(res_ok.status_code, 200)
        self.assertTrue(res_ok.get_json()['success'])

        # 8. Logout
        self.client.post('/api/auth/logout')

        # 9. Verify old password fails
        res_old_fail = self.client.post('/api/auth/login', json={
            'username': 'annotator',
            'password': 'annotator123'
        })
        self.assertEqual(res_old_fail.status_code, 401)

        # 10. Verify new Unicode password succeeds
        res_new_login = self.client.post('/api/auth/login', json={
            'username': 'annotator',
            'password': unicode_pw
        })
        self.assertEqual(res_new_login.status_code, 200)

        # 11. Restore original password for test idempotency
        res_restore = self.client.post('/api/auth/change_password', json={
            'old_password': unicode_pw,
            'new_password': 'annotator123',
            'confirm_password': 'annotator123'
        })
        self.assertEqual(res_restore.status_code, 200)
        self.client.post('/api/auth/logout')

    def test_07_unauthenticated_views_and_context(self):
        # 1. Unauthenticated GET / must redirect (302) to /login under global auth guard
        res_root = self.client.get('/')
        self.assertEqual(res_root.status_code, 302)
        self.assertIn('/login', res_root.headers.get('Location', ''))
        res_login_page = self.client.get('/login')
        self.assertEqual(res_login_page.status_code, 200)
        login_html = res_login_page.get_data(as_text=True)
        self.assertIn('Sign In', login_html)
        self.assertNotIn('userNavDropdown', login_html)

        # 2. Login as reviewer
        self.client.post('/api/auth/login', json={'username': 'reviewer', 'password': 'reviewer123'})
        res_logged = self.client.get('/')
        self.assertEqual(res_logged.status_code, 200)
        logged_html = res_logged.get_data(as_text=True)
        self.assertIn('userNavDropdown', logged_html)
        self.assertIn('REVIEWER', logged_html)
        self.client.post('/api/auth/logout')


if __name__ == '__main__':
    unittest.main()
