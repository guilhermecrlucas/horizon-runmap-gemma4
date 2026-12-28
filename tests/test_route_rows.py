import os
import unittest
from unittest.mock import patch

from horizon_gemma4.hardware import route_rows


class RouteRowsTests(unittest.TestCase):
    def test_automatic(self):
        with patch.dict(os.environ, {}, clear=True):
            for sms, expected in [(24, 2), (32, 2), (33, 1), (48, 1)]:
                self.assertEqual(route_rows(sms), expected)

    def test_override(self):
        for setting in ("1", "2"):
            with patch.dict(os.environ, HORIZON_ROUTE_ROWS=setting):
                self.assertEqual(route_rows(24), int(setting))
                self.assertEqual(route_rows(48), int(setting))

    def test_invalid(self):
        for setting in ("", "0", "3", "01", "2 ", "auto"):
            with patch.dict(os.environ, HORIZON_ROUTE_ROWS=setting):
                with self.assertRaisesRegex(ValueError, "HORIZON_ROUTE_ROWS must be 1 or 2"):
                    route_rows(48)
