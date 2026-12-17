"""Automatic cache headroom. No GPU use."""
import contextlib
import io
import unittest
from unittest.mock import Mock

from horizon_gemma4.__main__ import parser
from horizon_gemma4.session import Session
from horizon_gemma4.vmm import slot_ceiling


class SlotReserveTests(unittest.TestCase):
    def test_cli_reserve(self):
        cli = parser()
        for args in (["chat"], ["selftest", "--quick"], ["bench", "--llama-zip", "test.zip"]):
            self.assertEqual(cli.parse_args(args).reserve_slots, 1)
            for n in (0, 2, 46):
                self.assertEqual(cli.parse_args([*args, "--reserve-slots", str(n)]).reserve_slots, n)
            for n in ("-1", "47", "1.5"):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.parse_args([*args, "--reserve-slots", n])

    def test_short_path_ends_at_191(self):
        from horizon_gemma4.workspace import SHORT_MAX_TOKENS

        session = Mock()
        session.pre.layer_threshold = SHORT_MAX_TOKENS
        for n in (160, 191, 192, 224, 256):
            self.assertEqual(Session.request_path(session, n), "short-shared" if n < 192 else "native")

    def test_zero_preserves_automatic_ceiling(self):
        for available in range(60, 1024):
            self.assertEqual(slot_ceiling(available, 64, 10, 63, 0),
                             min(63, (available - 64) // 10))

    def test_extra_slots_include_capped_and_floor_cases(self):
        for n in (1, 2):
            self.assertEqual(slot_ceiling(644, 64, 10, 63, n), 58 - n)
            self.assertEqual(slot_ceiling(999, 64, 10, 63, n), 63 - n)
            self.assertLess(slot_ceiling(234, 64, 10, 63, n), 17)

    def test_conflicts_fail_before_device_initialization(self):
        for value in (-1, 47, 1.5, True):
            with self.assertRaises(ValueError):
                Session(None, 32768, True, None, reserve_slots=value)
        with self.assertRaises(ValueError):
            Session(None, 32768, True, None, slots=58, reserve_slots=1)
