"""Automatic cache headroom. No GPU use."""
import unittest
from horizon_gemma4.session import Session
from horizon_gemma4.vmm import slot_ceiling


class SlotReserveTests(unittest.TestCase):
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
