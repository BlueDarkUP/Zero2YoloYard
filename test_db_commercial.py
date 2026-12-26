"""
Automated Unit Test Suite for Zero2YoloYard Commercial RBAC & QA Database Methods
"""
import unittest
import database

class TestDatabaseCommercial(unittest.TestCase):
    def setUp(self):
        database.init_db()

    def test_default_users_exist(self):
        users = database.list_users()
        usernames = [u['username'] for u in users]
        self.assertIn('admin', usernames)
        self.assertIn('reviewer', usernames)
        self.assertIn('annotator', usernames)

    def test_user_authentication(self):
        # Correct credentials
        admin = database.authenticate_user('admin', 'admin123')
        self.assertIsNotNone(admin)
        self.assertEqual(admin['role'], 'admin')
        self.assertNotIn('password_hash', admin)

        # Wrong password
        wrong = database.authenticate_user('admin', 'wrong_pass')
        self.assertIsNone(wrong)

        # Non-existent user
        none_user = database.authenticate_user('nonexistent', 'pass')
        self.assertIsNone(none_user)

    def test_user_crud(self):
        # Create new user
        test_user_id = database.create_user('test_annotator_1', 'pass1234', 'Test User 1', 'annotator', 'test1@test.com')
        self.assertIsNotNone(test_user_id)

        # Check duplicate username rejection
        with self.assertRaises(ValueError):
            database.create_user('test_annotator_1', 'pass1234')

        # Check invalid role rejection
        with self.assertRaises(ValueError):
            database.create_user('test_bad_role', 'pass1234', role='superhacker')

        # Update user
        database.update_user(test_user_id, display_name='Updated Name', email='updated@test.com')
        updated = database.get_user_by_id(test_user_id)
        self.assertEqual(updated['display_name'], 'Updated Name')
        self.assertEqual(updated['email'], 'updated@test.com')

        # Change password
        database.change_user_password(test_user_id, 'newpass5678')
        self.assertIsNone(database.authenticate_user('test_annotator_1', 'pass1234'))
        self.assertIsNotNone(database.authenticate_user('test_annotator_1', 'newpass5678'))

        # Deactivate user
        database.update_user(test_user_id, is_active=0)
        self.assertIsNone(database.authenticate_user('test_annotator_1', 'newpass5678'))

        # Cleanup test user
        database.delete_user(test_user_id)
        self.assertIsNone(database.get_user_by_username('test_annotator_1'))

    def test_qa_task_lifecycle(self):
        # Find or create a video for test
        videos = database.get_all_video_list()
        if not videos:
            self.skipTest("No videos in db to test tasks")
        vid_uuid = videos[0]['video_uuid']
        max_frame = max(10, videos[0].get('frame_count') or 10)

        # Pick safe range
        test_start = 99990
        test_end = 99995

        # Create task
        task_uuid = database.create_annotation_task(
            vid_uuid,
            assigned_to='annotator',
            description='Unit Test QA Task',
            start_frame=test_start,
            end_frame=test_end,
            reviewer='reviewer',
            priority='HIGH'
        )
        self.assertIsNotNone(task_uuid)

        task = database.get_task_entity(task_uuid)
        self.assertEqual(task['status'], 'PENDING')
        self.assertEqual(task['review_status'], 'UNREVIEWED')
        self.assertEqual(task['priority'], 'HIGH')
        self.assertEqual(task['reviewer'], 'reviewer')

        # Submit task for QA review
        database.submit_task_for_review(task_uuid, operator='annotator', notes='Finished annotations')
        task = database.get_task_entity(task_uuid)
        self.assertEqual(task['status'], 'SUBMITTED')
        self.assertEqual(task['review_status'], 'PENDING_REVIEW')
        self.assertIsNotNone(task['submitted_at'])

        # Reviewer rejects task with notes
        database.review_task(task_uuid, operator='reviewer', decision='REJECTED', notes='Missing label on frame 99992')
        task = database.get_task_entity(task_uuid)
        self.assertEqual(task['status'], 'REJECTED')
        self.assertEqual(task['review_status'], 'REJECTED')
        self.assertEqual(task['review_notes'], 'Missing label on frame 99992')

        # Annotator fixes and resubmits
        database.submit_task_for_review(task_uuid, operator='annotator', notes='Fixed frame 99992')
        task = database.get_task_entity(task_uuid)
        self.assertEqual(task['status'], 'SUBMITTED')
        self.assertEqual(task['review_status'], 'PENDING_REVIEW')

        # Reviewer approves
        database.review_task(task_uuid, operator='reviewer', decision='APPROVED', notes='All clean!')
        task = database.get_task_entity(task_uuid)
        self.assertEqual(task['status'], 'COMPLETED')
        self.assertEqual(task['review_status'], 'APPROVED')

        # Audit logs check
        logs = database.get_review_logs(task_uuid=task_uuid)
        self.assertGreaterEqual(len(logs), 4)

        # QA stats check
        stats = database.get_qa_statistics()
        self.assertIn('pass_rate', stats)
        self.assertIn('annotator_stats', stats)

        # Cleanup task
        database.delete_task(task_uuid)

    def test_change_self_password_and_admin_reset_edge_cases(self):
        uid = database.create_user('edge_case_user', 'init_pass_123', 'Edge Case User', 'annotator')
        try:
            # 1. Wrong old password
            with self.assertRaises(ValueError) as ctx:
                database.change_self_password(uid, 'wrong_pass', 'new_valid_pass_123')
            self.assertIn('Current password is incorrect', str(ctx.exception))

            # 2. Short password (< 6 chars)
            with self.assertRaises(ValueError) as ctx:
                database.change_self_password(uid, 'init_pass_123', '12345')
            self.assertIn('at least 6 characters', str(ctx.exception))

            # 3. Pure whitespace password
            with self.assertRaises(ValueError) as ctx:
                database.change_self_password(uid, 'init_pass_123', '      ')
            self.assertIn('at least 6 characters', str(ctx.exception))

            # 4. Valid Unicode / emoji password
            unicode_pw = '🔒安全密码2026_🚀'
            database.change_self_password(uid, 'init_pass_123', unicode_pw)
            self.assertIsNotNone(database.authenticate_user('edge_case_user', unicode_pw))
            self.assertIsNone(database.authenticate_user('edge_case_user', 'init_pass_123'))

            # 5. Extremely long password (1500 chars)
            long_pw = 'A' * 1500
            database.change_self_password(uid, unicode_pw, long_pw)
            self.assertIsNotNone(database.authenticate_user('edge_case_user', long_pw))

            # 6. Admin password reset on non-existent user ID -> must raise ValueError
            with self.assertRaises(ValueError) as ctx:
                database.change_user_password(999999, 'reset_pw_12345')
            self.assertIn('User account not found', str(ctx.exception))

            # 7. Admin password reset with short password -> must raise ValueError
            with self.assertRaises(ValueError) as ctx:
                database.change_user_password(uid, '12345')
            self.assertIn('at least 6 characters', str(ctx.exception))

            # 8. Admin password reset with valid password -> succeeds
            database.change_user_password(uid, 'admin_override_pw_123')
            self.assertIsNotNone(database.authenticate_user('edge_case_user', 'admin_override_pw_123'))
            self.assertIsNone(database.authenticate_user('edge_case_user', long_pw))
        finally:
            database.delete_user(uid)

if __name__ == '__main__':
    unittest.main()
