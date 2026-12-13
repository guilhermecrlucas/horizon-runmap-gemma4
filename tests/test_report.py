import unittest
from unittest.mock import patch

import numpy as np

from horizon_gemma4.report import comparisons, interval, paired, validate
from horizon_gemma4.preview import ARMS, CONFIGS, panel
from horizon_gemma4.official import CUDA_SHA, LLAMA_SHA
from horizon_gemma4.paths import DATA, SHA, digest


class ReportTests(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(paired([1, 20], [2, 21], np.random.default_rng(1)),
                         "-1.000 [-1.000, -1.000]")
        self.assertEqual(interval([3, 1, 2], 1), "2.0 [1.5–2.5]")
        self.assertEqual(interval(["UNSUPPORTED", 2]), "UNSUPPORTED")

    def test_best_profile_per_metric(self):
        rows = []
        for n in (125, 4096):
            for arm, total, first, rate in zip(ARMS, (4, 6, 5), (2, 1, 3), (12, 8, 6), strict=True):
                for warmup, factor in [(True, 100), (False, 1)]:
                    rows.append(dict(engine=arm, n=n, limit=128, warmup=warmup,
                                     total_s=total * factor, decode_tps=rate * factor,
                                     ttft_s=(first if n == 125 or arm == "horizon" else first * 3) * factor))
        with patch("horizon_gemma4.report.CELLS", [(125, 128), (4096, 128)]):
            tables, ranges = comparisons(rows)
        self.assertIn("| 4.000 | 6.000 | 5.000 | 1.25× |", tables["total"])
        self.assertEqual(ranges["total"], [1.25, 1.25])
        self.assertEqual(ranges["decode"], [1.5, 1.5])
        self.assertEqual(ranges["ttft_short"], [0.5, 0.5])
        self.assertEqual(ranges["ttft_4k"], [1.5, 1.5])

    def test_contract(self):
        rows = [dict(phase="environment", schema=2, model=SHA, llama_zip=LLAMA_SHA,
                     cudart_zip=CUDA_SHA, corpus=digest(DATA / "bench.json.gz"),
                     configs=CONFIGS, commit="test", manifest="test")]
        for block, arms in enumerate((ARMS, ARMS[::-1])):
            for arm in arms:
                for _, meta in panel(block):
                    limit = meta["limit"]
                    rows.append(dict(**meta, engine=arm, total_s=2, ttft_s=1, decode_s=1,
                                     decode_tps=limit - 1, tokens=[0] * limit, slots=40,
                                     commit="test", manifest="test", config=CONFIGS.get(arm),
                                     server_timings=dict(prompt_n=meta["n"], predicted_n=limit)))
                if arm in CONFIGS:
                    rows.append(dict(phase="load", engine=arm, block=block))
        rows.extend(dict(phase="cold", iteration=i, within_budget=True) for i in range(3))
        self.assertEqual(len(validate(rows)[1]), 222)
        with self.assertRaises(ValueError):
            validate(rows[:-1])
        rows[10]["input"] = "different"
        with self.assertRaises(ValueError):
            validate(rows)
