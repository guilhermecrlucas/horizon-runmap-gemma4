import unittest

from horizon_gemma4.selftest import matrix


class MatrixTests(unittest.TestCase):
    def test_admission(self):
        for auto in range(17, 64):
            plan = matrix(32768, auto)
            self.assertEqual(plan[0], auto)
            self.assertEqual(len(plan), len(set(plan)))
            self.assertEqual([s for s in plan if s <= auto],
                             sorted({auto} | {s for s in (17, 40, 50, 56, 62) if s <= auto},
                                    reverse=True))
            for c in (8192, 16384):
                self.assertEqual(matrix(c, auto), sorted({auto, 17}, reverse=True))
