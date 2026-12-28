import os
import unittest
from unittest.mock import patch

from horizon_gemma4.host_bank import HostBank


class BlocksTests(unittest.TestCase):
    def test_grouping_before_first_allocation(self):
        specs = [(k, f"blk.{i}.ffn_{k}_exps.weight", (513,))
                 for i in range(30) for k in ("gate_up", "down")]
        for setting, count in [(None, 30), ("30", 30), ("1", 1)]:
            with patch.dict(os.environ, {} if setting is None else
                            {"HORIZON_GATE_UP_BLOCKS": setting}, clear=True):
                bank = HostBank(None, None)
                with self.assertRaises(AttributeError):
                    bank.allocate(iter(specs))
                self.assertEqual(bank.gate_up_blocks, count)
                for i in range(30):
                    gate = bank[f"blk.{i}.ffn_gate_up_exps.weight"]
                    self.assertEqual(gate.index, i if count == 30 else 0)
                    self.assertEqual(gate.offset, 0 if count == 30 else 1024 * i)
                    self.assertEqual(bank[f"blk.{i}.ffn_down_exps.weight"].index, count)

    def test_bad_setting(self):
        with patch.dict(os.environ, {"HORIZON_GATE_UP_BLOCKS": "2"}):
            with self.assertRaises(ValueError):
                HostBank(None, None)
