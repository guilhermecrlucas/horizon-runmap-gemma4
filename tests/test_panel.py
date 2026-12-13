import unittest

from horizon_gemma4.preview import CELLS, panel
from horizon_gemma4.corpus import token_digest


class ScheduleTests(unittest.TestCase):
    def test_public_panel(self):
        rows = [(ids, row) for b in range(2) for ids, row in panel(b)]
        self.assertEqual(len(rows), 74)
        for ids, row in rows:
            self.assertEqual(row["input"], token_digest(ids))
            self.assertEqual(len(ids), row["n"])
            self.assertLessEqual(len(ids) + row["limit"], row["context"])
        for n, limit in CELLS:
            jobs = [r for _, r in rows if (r["n"], r["limit"]) == (n, limit)]
            self.assertEqual([r["block"] for r in jobs if r["warmup"]], [0, 1])
            count = 10 if limit == 128 else 5
            self.assertEqual([r["iteration"] for r in jobs if not r["warmup"]], list(range(count)))
            self.assertEqual(len({r["input"] for r in jobs}), count + 2)
