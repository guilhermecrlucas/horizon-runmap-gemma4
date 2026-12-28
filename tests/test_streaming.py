import hashlib
import io
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_loading import Runtime

from horizon_gemma4.source import Stream, Tensor


class StreamingTests(unittest.TestCase):
    def test_tied_embedding_and_experts_across_windows(self):
        from horizon_gemma4.host_bank import HostBank
        from horizon_gemma4.ram import Trace
        from horizon_gemma4.transfer import transfer

        rt = Runtime()
        with ExitStack() as stack:
            trace = Trace(None, "D")
            bank = HostBank(rt, rt.sync)
            stack.callback(bank.close)
            tensors = [
                Tensor("token_embd.weight", (32, 200), 8, 0),
                Tensor("blk.0.ffn_down_exps.weight", (704, 4, 5), 7, 6816),
                Tensor("blk.0.ffn_gate_up_exps.weight", (256, 4, 5), 12, 17376),
                Tensor("blk.0.attn_q.weight", (512, 20), 8, 20256),
            ]
            bank.allocate([(t.kind, t.name, t.packed) for t in tensors[:3]])
            data = np.random.default_rng(5).bytes(31136)
            src = Stream(io.BytesIO(data), len(data), hashlib.sha256(data).hexdigest())
            dense = {}

            def send(t, first, w, s):
                dense.setdefault(t.name, []).append((first, w.copy(), s.copy()))

            transfer(src, tensors, bank, send, trace, window=4224)
            self.assertTrue(src.verified)
            self.assertEqual(bank[tensors[0].name]._array().tobytes(), data[:6800])
            self.assertEqual(bank[tensors[2].name]._array().tobytes(), data[17376:20256])
            a = np.frombuffer(data, np.uint8, 10560, 6816).reshape(5, 88, 24)
            expected = b"".join(
                row[:, part].tobytes()
                for row in a
                for part in (slice(8, 24), slice(4, 8), slice(0, 4))
            )
            self.assertEqual(bank[tensors[1].name]._array().tobytes(), expected)
            for t in (tensors[0], tensors[-1]):
                pieces = dense[t.name]
                self.assertGreater(len(pieces), 1)
                w = np.concatenate([x[1] for x in pieces])
                s = np.concatenate([x[2] for x in pieces])
                if t is tensors[-1]:
                    w = w.reshape(-1, 32, 4, 4).transpose(0, 2, 1, 3).reshape(-1, 32)
                self.assertEqual(
                    np.column_stack((s, w)).tobytes(), data[t.offset : t.offset + t.nbytes]
                )
            self.assertEqual(trace.h2d, 17680)
            self.assertEqual(trace.peak, 8448)

    def test_corrupt_payload_unwinds_before_publication(self):
        from horizon_gemma4.host_bank import HostBank
        from horizon_gemma4.ram import Trace
        from horizon_gemma4.transfer import transfer

        rt = Runtime()
        t = Tensor("blk.0.ffn_gate_up_exps.weight", (256, 2, 1), 12, 0)
        src = Stream(io.BytesIO(bytes(288)), 288, "0" * 64)
        with self.assertRaisesRegex(ValueError, "SHA"), ExitStack() as stack:
            bank = HostBank(rt, rt.sync)
            stack.callback(bank.close)
            bank.allocate([(t.kind, t.name, t.packed)])
            transfer(src, [t], bank, None, Trace(None, "D"), window=512)
        self.assertFalse(src.verified)
        self.assertFalse(rt.live)

    def test_residency_reports_only_valid_pages_in_the_mapping(self):
        import os

        from horizon_gemma4.ram import mapped_pages

        buf = np.ones(1024 * 1024, np.uint8)
        result = mapped_pages(buf)
        if os.name == "nt":
            self.assertGreater(result, 0)
            self.assertLessEqual(result, buf.nbytes)
        else:
            self.assertEqual(result, "UNSUPPORTED")

    def test_private_commit_is_not_working_set_and_phase_file_exclusive(self):
        import json

        from horizon_gemma4.ram import Trace

        with TemporaryDirectory() as tmp:
            path = Path(tmp, "run.jsonl")
            trace = Trace(path, "C")
            with trace.sampling(), trace.scratch(1024):
                trace.mark("read")
                with self.assertRaises(MemoryError), trace.scratch(256 << 20):
                    pass
            trace.mark("closed")
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            row = next(r for r in rows if r["phase"] == "read")
            self.assertGreater(row["working_set"], 0)
            self.assertIn("private_commit", row)
            self.assertEqual(row["nvml_free"], "UNKNOWN")
            self.assertEqual(rows[-1]["temporary_live"], 0)
            self.assertEqual(rows[-1]["temporary_peak"], 1024)
            with self.assertRaises(FileExistsError):
                Trace(path, "D")
