import unittest
import settings_manager as sm


class TestRound5(unittest.TestCase):
    def test_colors_modern_and_named(self):
        for c in ('aliceblue', 'currentColor', 'rgb(255 0 0)', 'rgb(255 0 0 / 50%)',
                  'hsl(120 50% 50%)', '#ff0000'):
            self.assertTrue(sm._is_valid_class_color(c), c)
        self.assertFalse(sm._is_valid_class_color('x' * 100))

    def test_huge_digit_string_rejected(self):
        self.assertIsNotNone(sm.validate_settings_delta({'max_workers': '9' * 400}))
        self.assertIsNone(sm.validate_settings_delta({'max_workers': '8'}))

    def test_unknown_null_dropped_per_key(self):
        cleaned, dropped = sm.strip_null_known_keys({'bogus_key': None, 'max_workers': 4})
        self.assertEqual(cleaned, {'max_workers': 4})
        self.assertEqual(dropped, ['bogus_key'])

    def test_login_next_same_site_only(self):
        html = open('templates/login.html', encoding='utf-8').read()
        self.assertIn(r"/^\/(?![\\/])/", html)

    def test_change_password_rejects_default(self):
        src = open('app.py', encoding='utf-8').read()
        self.assertIn("new_password in ('admin123'", src)


if __name__ == '__main__':
    unittest.main()
