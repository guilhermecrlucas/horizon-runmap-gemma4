"""E0: the shared greedy core on CPU doubles."""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path

import fakes

from horizon_gemma4 import requests as core

fakes.install()


def run(session, ids=None, limit=10_000, variant="B", cancelled=core._never, emit=None):
    t = fakes.tokenizer()
    ids = ids if ids is not None else t.chat_messages([{"role": "user", "content": "Olá"}])
    got = []

    def collect(text, block):
        got.append((text, list(block)))

    result = core.generate(session, ids, limit, t.stream(), emit or collect, variant=variant,
                           cancelled=cancelled)
    return result, got


class CoreTests(unittest.TestCase):
    def test_blocks_of_at_most_eight_and_text_matches_ids(self):
        s = fakes.session()
        result, got = run(s)
        blocks = [b for _, b in got]
        self.assertEqual(blocks[0], result["ids"][:1])
        self.assertTrue(all(len(b) <= 8 for b in blocks))
        self.assertEqual(sum(blocks, []), result["ids"])
        self.assertEqual(blocks[-1], [])  # decoder flush
        self.assertEqual(result["finish"], "EOG")
        self.assertEqual(result["ids"][-1], 106)
        text = "".join(t for t, _ in got)
        self.assertIn("ação 🚀 ok", text)
        self.assertNotIn("\ufffd", text)

    def test_utf8_split_across_blocks_is_held_until_complete(self):
        s = fakes.session(reply=lambda _: "ab🚀" * 5)
        _, got = run(s)
        pieces = [t for t, _ in got]
        self.assertEqual("".join(pieces), "ab🚀" * 5)
        # The four bytes of each rocket straddle eight-ID blocks and never leak as U+FFFD.
        self.assertTrue(all("\ufffd" not in p for p in pieces))
        self.assertGreater(len([b for _, b in got if b]), 2)

    def test_eog_at_first_position(self):
        s = fakes.session(reply=lambda _: "")
        result, got = run(s)
        self.assertEqual(result["ids"], [106])
        self.assertEqual(result["finish"], "EOG")
        self.assertEqual(result["tokens"], 1)
        self.assertEqual("".join(t for t, _ in got), "")
        self.assertEqual(s.clock.launches, 0)

    def test_limit_of_one_token(self):
        s = fakes.session()
        result, _ = run(s, limit=1)
        self.assertEqual(result["tokens"], 1)
        self.assertEqual(result["finish"], "limit")
        self.assertEqual(s.clock.launches, 0)

    def test_limit_cuts_inside_a_block(self):
        s = fakes.session(endless=True)
        result, got = run(s, limit=13)
        self.assertEqual(result["tokens"], 13)
        self.assertEqual([len(b) for _, b in got if b], [1, 8, 4])
        self.assertEqual(result["finish"], "limit")

    def test_variant_a_issues_one_synthetic_and_one_real_prefill(self):
        s = fakes.session()
        result, _ = run(s, variant="A")
        n = result["n"]
        self.assertEqual(s.clock.prefills, [("synthetic", n), ("real", n)])
        self.assertEqual(result["synthetic_prefills"], 1)

    def test_variant_b_issues_exactly_one_real_prefill(self):
        # Guard against reintroducing the per-request warm in B.
        s = fakes.session()
        t = fakes.tokenizer()
        short = t.chat_messages([{"role": "user", "content": "curta"}])
        long_ = t.chat_messages([{"role": "user", "content": "y" * 300}])
        for ids in (short, long_, short, long_, long_):
            run(s, ids=ids, variant="B")
        self.assertEqual([k for k, _ in s.clock.prefills], ["real"] * 5)
        self.assertEqual([n for _, n in s.clock.prefills],
                         [len(short), len(long_), len(short), len(long_), len(long_)])

    def test_route_boundary_191_192(self):
        s = fakes.session()
        for n, path in ((191, "short-shared"), (192, "native")):
            ids = [2] + [fakes.ASCII0] * (n - 1)
            result, _ = run(s, ids=ids, variant="B")
            self.assertEqual((result["n"], result["prefill"]), (n, path))
        self.assertEqual(s.clock.prefills, [("real", 191), ("real", 192)])

    def test_cancel_right_after_prefill_emits_nothing(self):
        s = fakes.session()
        result, got = run(s, cancelled=lambda: True)
        self.assertEqual(result["finish"], "cancelled")
        self.assertEqual(got, [])
        self.assertEqual(s.clock.launches, 0)
        self.assertEqual(s.monitor.samples, 1)  # measure() completed its checks
        self.assertFalse(getattr(s, "compromised", False))

    def test_cancel_mid_decode_collects_the_pending_block(self):
        s = fakes.session(endless=True)
        calls = {"n": 0}

        def cancelled():
            calls["n"] += 1
            return calls["n"] >= 3

        result, got = run(s, cancelled=cancelled)
        self.assertEqual(result["finish"], "cancelled")
        self.assertEqual(s.clock.launches, 2)
        self.assertIsNone(s.model.pending_stop)
        self.assertEqual(result["tokens"], 17)
        self.assertNotIn([], [b for _, b in got])  # no success flush after cancel
        # The next request on the same session works.
        result, _ = run(s, limit=5)
        self.assertEqual(result["finish"], "limit")

    def test_exception_inside_measure_marks_the_session_compromised(self):
        # measure() checks budget, allocations and spill after its yield. An
        # exception in the body skips them, so the session must leave service.
        s = fakes.session()

        def explode(text, block):
            raise OSError("client write failed")

        with self.assertRaises(OSError):
            run(s, emit=explode)
        self.assertTrue(s.compromised)
        self.assertEqual(s.trace.requests, 0)  # the post-yield accounting never ran
        with self.assertRaisesRegex(RuntimeError, "out of service"):
            run(s)

    def test_cuda_failure_during_prefill_marks_the_session_compromised(self):
        s = fakes.session(fail="prefill")
        with self.assertRaisesRegex(RuntimeError, "injected"):
            run(s)
        self.assertTrue(s.compromised)

    def test_memory_policy_violation_fails_and_retires(self):
        for inject in ("free", "alloc", "spill"):
            s = fakes.session()
            if inject == "free":
                s.monitor.free_min = 400 * fakes.MIB
            elif inject == "alloc":
                fakes.CUDA.inject = 1
            else:
                s.pre.spill = 1
            try:
                with self.assertRaisesRegex(RuntimeError, "memory policy"):
                    run(s)
            finally:
                fakes.CUDA.inject = 0
            self.assertTrue(s.compromised, inject)

    def test_boundary_runs_before_and_after_each_request(self):
        s = fakes.session()
        run(s)
        self.assertEqual(len(s.boundaries), 2)
        self.assertEqual(s.boundaries[0], ())
        self.assertEqual(len(s.boundaries[1]), 3)


def load_rc_requests():
    """The RC's requests.py, imported beside the tree's package for parity checks."""
    root = Path(__file__).resolve().parents[2] / "rc-base" / "horizon_gemma4" / "requests.py"
    if not root.is_file():
        return None
    spec = importlib.util.spec_from_file_location("horizon_gemma4._rc_requests", root)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.torch = core.torch
    return module


class CliParityTests(unittest.TestCase):
    def test_chat_prints_the_same_bytes_and_row_as_the_rc(self):
        rc = load_rc_requests()
        if rc is None:
            self.skipTest("rc-base is not beside this tree")
        t = fakes.tokenizer()
        for reply in ("", "Horizonte", "ab🚀" * 9, "linha 1\nlinha 2"):
            for limit in (1, 9, 10_000):
                outputs = []
                for chat in (rc.chat, core.chat):
                    s = fakes.session(reply=lambda _, r=reply: r)
                    ids = t.chat("pergunta")
                    buffer = io.StringIO()
                    with contextlib.redirect_stdout(buffer):
                        # Compare like-for-like with the RC, which always ran the synthetic prefill.
                        options = {"variant": "A"} if chat is core.chat else {}
                        result = chat(s, ids, limit, t, **options)
                    printed = buffer.getvalue()
                    timing = printed.rsplit("TTFT", 1)
                    for key in ("ttft_s", "decode_s", "total_s", "memory", "peak_rss"):
                        result.pop(key)
                    outputs.append((timing[0], timing[1].split("|", 2)[2], result,
                                    s.clock.prefills, s.clock.launches))
                self.assertEqual(outputs[0], outputs[1], (reply, limit))


if __name__ == "__main__":
    unittest.main()
