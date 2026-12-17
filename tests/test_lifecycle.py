"""Exercise the actual Session ExitStack ordering without a GPU."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from horizon_gemma4.ram import Trace
from horizon_gemma4.session import Session


class Monitor:
    def __init__(self, events):
        self.events = events

    def close(self):
        self.events.append("monitor")

    def read(self):
        return {"nonlocal_usage": 0}


class LifecycleTests(unittest.TestCase):
    def test_output_decoder_does_not_keep_encoder_tables_alive(self):
        import weakref

        from horizon_gemma4.text import Tokenizer

        t = Tokenizer.__new__(Tokenizer)
        t.tokens = ["▁ok"]
        reference = weakref.ref(t)
        decode = t.stream()
        del t
        self.assertIsNone(reference())
        self.assertEqual(decode([0], True), " ok")

    def test_reopen_after_failed_install_releases_in_order(self):
        events = []
        trace = Trace(None, "D")

        @contextmanager
        def opening(path, trace):
            try:
                yield SimpleNamespace(tensors=())
            finally:
                events.append("handle")

        def install(session, slots, loader):
            session.resources = ExitStack()
            session.resources.callback(events.append, "bank")
            session.resources.callback(events.append, "graph")
            session.slots = slots

        with (
            patch("horizon_gemma4.session.current", return_value=trace),
            patch("horizon_gemma4.session.Monitor", side_effect=lambda: Monitor(events)),
            patch("horizon_gemma4.paths.model_path", return_value=None),
            patch("horizon_gemma4.loading.opening", opening),
            patch.object(Session, "open", install),
            patch.object(Session, "prime", side_effect=ValueError("warmup")) as prime,
            ExitStack() as owner,
        ):
            with self.assertRaisesRegex(ValueError, "warmup"):
                Session(owner, 8192, False, None, 17)
            self.assertEqual(events, ["handle", "graph", "bank", "monitor"])
            self.assertIsNone(trace.monitor)
            prime.side_effect = None
            for _ in range(2):
                with ExitStack() as scope:
                    session = Session(scope, 8192, False, None, 17)
                    with self.assertRaises(RuntimeError):
                        Session(owner, 8192, False, None, 17)
                    self.assertEqual(session.slots, 17)
                self.assertIsNone(session.resources)
                self.assertIsNone(trace.monitor)
            self.assertEqual(events, ["handle", "graph", "bank", "monitor"] * 3)
