"""CPU regressions for the actual CLI entry point and its two chat defaults."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import fakes

from horizon_gemma4 import __main__ as cli, hardware, ram, requests, session, text


class Output(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


class ChatDefaults(unittest.TestCase):
    def setUp(self):
        fakes.install()

    def test_cli_prefill_order_and_unchanged_log(self):
        for override, expected in ((None, "B"), ("A", "A"), ("B", "B"), ("bad", None)):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
                os.environ.pop("HORIZON_LAB_VARIANT", None)
                if override is not None:
                    os.environ["HORIZON_LAB_VARIANT"] = override
                log = Path(tmp) / "chat.jsonl"
                t = fakes.tokenizer()
                ids = t.chat("teste")
                s = fakes.session(reply=lambda _: "36")
                calls = []
                reset, first = s.model.reset, s.pre.first

                def observe_reset():
                    calls.append("reset")
                    reset()

                def observe_first(values, fixed):
                    calls.append("prompt" if values == ids else "other")
                    first(values, fixed)

                s.model.reset, s.pre.first = observe_reset, observe_first
                with (
                    patch.object(sys, "argv", ["horizon_gemma4", "chat", "teste", "--log", str(log)]),
                    patch.object(cli, "CACHE", Path(tmp)),
                    patch.object(cli, "check_native", return_value="cpu"),
                    patch.object(cli, "model_path", return_value=Path(tmp)),
                    patch.object(hardware, "check"),
                    patch.object(ram, "current", return_value=s.trace),
                    patch.object(text, "Tokenizer", return_value=t),
                    patch.object(session, "Session", return_value=s),
                    redirect_stdout(Output()) as output,
                ):
                    if expected is None:
                        with self.assertRaisesRegex(ValueError, "HORIZON_LAB_VARIANT"):
                            cli.main()
                        self.assertEqual(calls, [])
                        continue
                    cli.main()
                prefix = ["reset", "other", "reset"] if expected == "A" else []
                self.assertEqual(calls, prefix + ["reset", "prompt"])
                warm = [("synthetic", len(ids))] if expected == "A" else []
                self.assertEqual(s.clock.prefills, warm + [("real", len(ids))])
                self.assertEqual(output.getvalue().splitlines()[0], "36")
                identity, row = map(json.loads, log.read_text("utf8").splitlines())
                self.assertEqual((identity["command"], row["finish"]), ("chat", "EOG"))
                self.assertFalse({"ids", "variant", "warm_s", "synthetic_prefills", "real_prefills"} & row.keys())

    def test_chat_without_variant_only_prefills_the_prompt(self):
        t = fakes.tokenizer()
        ids = t.chat("teste")
        s = fakes.session()
        with redirect_stdout(Output()):
            requests.chat(s, ids, 128, t)
        self.assertEqual(s.clock.prefills, [("real", len(ids))])

    def test_generate_default_survives_cancellation_and_route_changes(self):
        t = fakes.tokenizer()
        s = fakes.session()
        for n, cancel, path in ((191, False, "short-shared"), (192, True, "native"),
                                (192, False, "native"), (191, False, "short-shared")):
            ids = [2] + [fakes.ASCII0] * (n - 1)
            row = requests.generate(s, ids, 128, t.stream(), lambda *_: None, cancelled=lambda: cancel)
            self.assertEqual((row["variant"], row["prefill"]), ("B", path))
            self.assertEqual((row["synthetic_prefills"], row["real_prefills"], row["warm_s"]), (0, 1, 0))
            self.assertEqual(row["finish"], "cancelled" if cancel else "EOG")
        self.assertEqual(s.clock.prefills, [("real", n) for n in (191, 192, 192, 191)])
        self.assertEqual(s.monitor.samples, 4)
