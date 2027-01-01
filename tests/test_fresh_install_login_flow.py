"""P0 regression: fresh-install default account must not login-loop.

Seeded admin (must_change_password=1) logs in, is redirected to
/login?must_change_password=1, the login page must offer a change-password
form, submitting it must land on the home page.
"""
import json
import unittest

import app as app_module
import database
import settings_manager
from tests.helpers import ensure_test_user_ready


class TestFreshInstallLoginFlow(unittest.TestCase):
    def setUp(self):
        ensure_test_user_ready('admin')
        self.app = app_module.app
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()
        # Home also walls on the setup wizard; this test is about the
        # login wall, so mark setup done (restored in tearDown).
        self._orig_setup_done = settings_manager.load_settings().get(
            'initial_setup_done', False)
        settings_manager.update_settings({'initial_setup_done': True})
        # Put admin back into the fresh-install state.
        user = database.get_user_with_hash_by_username('admin')
        self._orig_hash = user['password_hash']
        from sqlalchemy import text
        from werkzeug.security import generate_password_hash
        with database.engine.begin() as conn:
            conn.execute(text("UPDATE users SET password_hash=:h, must_change_password=1 WHERE username='admin'"), {'h': generate_password_hash('admin123')})

    def tearDown(self):
        settings_manager.update_settings(
            {'initial_setup_done': bool(self._orig_setup_done)})
        user = database.get_user_with_hash_by_username('admin')
        with database.engine.begin() as conn:
            from sqlalchemy import text
            conn.execute(text("UPDATE users SET password_hash=:h, must_change_password=0 WHERE username='admin'"),
                         {'h': self._orig_hash})

    def test_login_page_has_change_password_form(self):
        html = self.client.get('/login?must_change_password=1').get_data(as_text=True)
        self.assertIn('change-password-form', html)
        self.assertIn('/api/auth/change_password', html)
        self.assertIn('must_change_password', html)

    def test_seeded_admin_login_change_password_home(self):
        resp = self.client.post('/api/auth/login', data=json.dumps(
            {'username': 'admin', 'password': 'admin123'}),
            content_type='application/json')
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        self.assertTrue(resp.get_json().get('must_change_password'))
        # Home is walled until the password changes.
        resp = self.client.get('/')
        self.assertEqual(resp.status_code, 302)
        self.assertIn('must_change_password=1', resp.headers.get('Location', ''))
        # The page we land on must let the user actually change it.
        html = self.client.get('/login?must_change_password=1').get_data(as_text=True)
        self.assertIn('change-password-form', html)
        resp = self.client.post('/api/auth/change_password', data=json.dumps(
            {'old_password': 'admin123', 'new_password': 'newpass123',
             'confirm_password': 'newpass123'}), content_type='application/json')
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        self.assertTrue(resp.get_json().get('success'))
        # Now home loads instead of looping back to login.
        resp = self.client.get('/')
        self.assertEqual(resp.status_code, 200)


if __name__ == '__main__':
    unittest.main()
