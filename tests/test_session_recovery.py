"""CPU-only regressions. Real request, owner, journal and capacity policy, simulated resources."""
import contextlib
import io
import json
import time
import types
import unittest
from unittest.mock import patch

import fakes
from test_request_outcome import FailingLog
from horizon_gemma4 import requests as core, server
from horizon_gemma4.memory import Monitor, MIB
from horizon_gemma4.session import Session

BEGIN = dict(local_budget=11350966272, local_usage=10326376448, nonlocal_budget=50486939648,
             nonlocal_usage=15265169408, nvml_free=1359962112, timestamp=1798069850.7206593)


def job(n=1259):
    j = server.Job("synthetic", fakes.text_ids("x" * n), 256, True, 2**22, 0.0)
    j.started_ns = time.perf_counter_ns()
    return j


@contextlib.contextmanager
def fixture(log=None, **kwargs):
    engine = fakes.FakeEngine(variant="B", log_raw=log, **kwargs)
    engine.open()
    o = server.Owner(lambda: engine, server.Limits())
    o.engine, o.state = engine, "ready"
    try:
        yield o, engine.session
    finally:
        engine.close()


def execute(o, j):
    buf = io.StringIO()
    o.counts["accepted"] += 1
    with contextlib.redirect_stderr(buf):
        o._execute(j)
    assert sum(o.counts[k] for k in ("completed", "cancelled", "failed", "withdrawn", "unavailable")) == o.counts["accepted"]
    return buf.getvalue()


def inject(s, faults):
    @contextlib.contextmanager
    def measure():
        obs = {"begin": dict(BEGIN)}
        yield obs
        obs.update(first_observed=dict(local_over_budget=None, nonlocal_growth=None, nvml_below_500=None),
                   end=dict(BEGIN), free_min=(500*MIB - int("nvml_floor" in faults)
                                              if "floor" in faults or "nvml_floor" in faults else BEGIN["nvml_free"]),
                   headroom_min=-1 if "local" in faults else 977*MIB,
                   nonlocal_peak=BEGIN["nonlocal_usage"], samples=2)
    s.slots = 51
    s.monitor.request = measure
    s.shared_ready = BEGIN["nonlocal_usage"] - int("nonlocal_ready" in faults)
    s.pre.spill = int("spill" in faults)
    stats = [dict(num_device_alloc=0, num_device_free=0),
             dict(num_device_alloc=int("device_allocations" in faults),
                  num_device_free=int("device_frees" in faults))]
    return patch.object(core.torch.cuda, "memory_stats", side_effect=stats)


def console(data):
    rows = [json.loads(line.split("[horizon] ", 1)[1]) for line in data.splitlines()
            if line.startswith("[horizon] {")]
    assert len(rows) == 1, "expected exactly one bounded diagnostic"
    return rows[0]


def elastic(s, raw, after=False):
    """Use Session's real boundary selection, change_capacity, snapshots and request routing."""
    s.slots, s.context, s.log = 55, 32768, raw
    s.bank = types.SimpleNamespace(ceiling=55, unmapped_bytes=lambda n: (55-n)*MIB,
                                   resize=lambda n: None)
    s.model.graph = types.SimpleNamespace(raw_cuda_graph=lambda: 1)
    s.pre.transfer = s.model.stream
    s.model.pools, s.pre.saved = [], []
    s.free_goal = s.budget_goal = 800*MIB
    s.margin = 0
    s.monitor.read = lambda: dict(BEGIN, nonlocal_usage=0, nvml_free=(851-s.slots if s.trace.requests >= int(after)
                                                                    else 800)*MIB)
    for k in ("boundary", "elastic_boundary", "change_capacity", "request_path", "snapshot", "mask_retired"):
        setattr(s, k, types.MethodType(getattr(Session, k), s))


class Recovery(unittest.TestCase):
    def test_ten_incident_controls_with_and_without_journal(self):
        for kind in ("", "nonlocal_ready", "device_allocations", "device_frees", "spill"):
            for stop in (False, True):
                for logged in (False, True):
                    raw = FailingLog() if logged else None
                    with self.subTest(kind=kind, stop=stop, logged=logged), fixture(raw) as (o, s):
                        j = job()
                        if stop:
                            j.stop("client_disconnected")
                        with inject(s, {kind}):
                            stderr = execute(o, j)
                        self.assertEqual(j.outcome, "failed" if kind else "cancelled" if stop else "completed")
                        self.assertEqual(o.state, "failed" if kind else "ready")
                        self.assertEqual(o.counts["cancelled"], int(stop and not kind))
                        if kind:
                            with self.assertRaises(server.api.APIError) as caught:
                                o.submit(job())
                            self.assertEqual(caught.exception.code, "session_failed")
                        if logged:
                            self.assertTrue(raw.rows, "missing failure diagnostic")
                            row = json.loads(raw.rows[-1])
                            self.assertIn("diagnostic", row)
                            if kind:
                                self.assertEqual(row["phase"], "request_failure")
                                self.assertEqual(console(stderr)["diagnostic"], row["diagnostic"])
                        else:
                            row = console(stderr)
                        d = row["diagnostic"]
                        self.assertEqual(d["schema"], "gemma4.diagnostic.v1")
                        self.assertEqual((row["request"], d["prefill"], d["slots"], d["input_tokens"]),
                                         ("synthetic", "native", 51, 1259))
                        self.assertEqual(d["violations"], [kind] if kind else [])
                        self.assertEqual(d["memory"]["growth_begin_bytes"], 0)
                        self.assertEqual(d["memory"]["growth_ready_bytes"], int(kind == "nonlocal_ready"))
                        self.assertEqual(d["signal"], stop)
                        self.assertEqual(d["observed_at"], "after_prefill" if stop else "UNKNOWN")
                        self.assertLess(len(stderr), 8192)

    def test_combined_and_floor(self):
        faults = ["nonlocal_ready", "nvml_floor", "device_allocations", "device_frees", "spill"]
        for names in (faults, ["floor", "local"]):
            with self.subTest(names=names), fixture() as (o, s), inject(s, names):
                d = console(execute(o, job()))["diagnostic"]
                self.assertEqual(d["violations"], faults if names == faults else [])
                self.assertEqual(d["memory"]["nvml_min_bytes"], 500*MIB - int(names == faults))
                self.assertEqual(d["indicators"], [] if names == faults else ["local_over_budget"])

    def test_primary_survives_broken_failure_journal(self):
        raw = FailingLog(b"request_failure")
        with fixture(raw, fail="prefill") as (o, s):
            j = job()
            row = console(execute(o, j))
            self.assertEqual((row["code"], row["exception"]), ("generation_failed", "RuntimeError"))
            self.assertEqual(row["journal"], "failed")
            self.assertEqual(row["diagnostic"]["stage"], "prefill")
            self.assertEqual(row["diagnostic"]["violations"], "UNKNOWN")
            self.assertEqual((raw.attempts, raw.after_failure, j.outcome), (1, 0, "failed"))

    def test_primary_survives_monitor_exit_error(self):
        mon = Monitor.__new__(Monitor)
        mon.read = unittest.mock.Mock(side_effect=[BEGIN, OSError("secondary")])
        with self.assertRaisesRegex(RuntimeError, "primary"):
            with mon.request():
                raise RuntimeError("primary")

    def test_first_eog_race_is_natural(self):
        with fixture(reply=lambda _: "") as (o, s):
            j = job()
            j.stop("client_disconnected")
            data = execute(o, j)
            self.assertEqual(j.outcome, "completed")
            self.assertEqual(console(data)["finish"], "EOG")

    def test_route_cancel_collect_reset_and_reuse(self):
        for n, path in ((191, "short-shared"), (192, "native"), (1259, "native")):
            for when in ("prefill", "decode", "last"):
                with self.subTest(n=n, when=when), fixture(reply=lambda _: "a" if when == "last" else "ok"*40) as (o, s):
                    j = job(n)
                    launch = s.model.launch
                    def signal(*a, **kw):
                        launch(*a, **kw)
                        j.stop("client_disconnected")
                    if when == "prefill":
                        j.stop("client_disconnected")
                    with patch.object(s.model, "launch", signal):
                        out = execute(o, j)
                    self.assertIsNone(s.model.pending_stop)
                    self.assertEqual(j.outcome, "completed" if when == "last" else "cancelled")
                    self.assertEqual(s.clock.launches, int(when != "prefill"))
                    s.model.reply = lambda _: "RECUPERADO"
                    follow = job(33)
                    with patch.object(s.model, "reset", wraps=s.model.reset) as reset:
                        execute(o, follow)
                        self.assertEqual(reset.call_count, 1)
                    self.assertEqual(follow.outcome, "completed")
                    events = [follow.events.get() for _ in range(follow.events.qsize())]
                    self.assertEqual("".join(v for k, v in events if k == "text"), "RECUPERADO")
                    self.assertEqual(s.clock.prefills, [("real", n), ("real", 33)])
                    d = console(out)["diagnostic"]
                    self.assertEqual((d["slots"], d["prefill"]), (58, path))
                    self.assertEqual(d["observed_at"], "after_prefill" if when == "prefill" else "after_collect")

    def test_real_elastic_boundaries(self):
        for after in (False, True):
            raw = FailingLog()
            with self.subTest(after=after), fixture(raw) as (o, s):
                elastic(s, o.engine.log, after)
                j = job()
                j.stop("client_disconnected")
                execute(o, j)
                self.assertEqual((j.outcome, s.slots), ("cancelled", 51))
                follow = job(33)
                execute(o, follow)
                self.assertEqual(follow.outcome, "completed")
                records = [json.loads(r) for r in raw.rows]
                changes = [r for r in records if r["phase"] == "capacity_change"]
                self.assertEqual(len(changes), 1)
                self.assertEqual(changes[0]["physical_delta_bytes"], -4*MIB)
                d = next(r for r in records if r["phase"] == "http_request")
                self.assertIn("diagnostic", d)
                edge = d["diagnostic"]["boundaries"][int(after)]
                self.assertEqual((edge["old_slots"], edge["new_slots"], edge["reason"]), (55, 51, "nvml_goal"))
                self.assertEqual(d["diagnostic"]["ceiling"], 55)

    def test_missing_stats_fail_closed_without_disclosing_text(self):
        with fixture() as (o, s), patch.object(core.torch.cuda, "memory_stats", return_value={}):
            j = job()
            d = console(execute(o, j))["diagnostic"]
            self.assertEqual(d["memory"]["device_allocations"], "UNKNOWN")
            self.assertEqual((d["violations"], o.state, j.outcome), ("UNKNOWN", "failed", "failed"))

    def test_secondary_console_or_serialization_fault_keeps_primary(self):
        for target in ("status_line", "Diagnostic.snapshot"):
            with self.subTest(target=target), fixture(fail="launch") as (o, s):
                j = job()
                with patch("horizon_gemma4.server." + target, side_effect=OSError("SECRET")):
                    stderr = execute(o, j)
                self.assertNotIn("SECRET", stderr)
                self.assertNotIn("injected", stderr)
                self.assertEqual((o.state, j.outcome, o.counts["failed"]), ("failed", "failed", 1))
                terminal = [j.events.get() for _ in range(j.events.qsize())][-1]
                self.assertEqual(terminal[1].code, "generation_failed")

    def test_post_resize_failures_beat_cancellation(self):
        with fixture() as (o, s):
            elastic(s, None, after=True)
            read = s.monitor.read
            s.monitor.read = lambda: read() if s.slots == 55 else dict(BEGIN, nvml_free=0, local_budget=1)
            j = job()
            j.stop("client_disconnected")
            row = console(execute(o, j))
            self.assertEqual((j.outcome, o.counts["cancelled"]), ("failed", 0))
            edge = row["diagnostic"]["boundaries"][-1]
            self.assertEqual(edge["violations"], ["nvml_floor", "local_margin", "nonlocal_ready"])

    def test_sse_clock_and_request_id_without_content(self):
        from test_server import chat_body, running, ready, stream
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), running(variant="B") as (svc, _):
            status, headers, events, raw = stream(ready(svc), chat_body("PRIVATE", stream=True))
        self.assertEqual(status, 200)
        self.assertNotIn("PRIVATE", buf.getvalue())
        rows = [json.loads(line[10:]) for line in buf.getvalue().splitlines() if line.startswith("[horizon] {")]
        observed = [r for r in rows if r["phase"] == "sse_transport"]
        self.assertEqual(len(observed), 1)
        row = observed[0]
        self.assertEqual(row["request"], headers["x-request-id"])
        self.assertLessEqual(row["role_ns"], row["first_text_ns"])
        self.assertLessEqual(row["first_text_ns"], row["end_ns"])
        self.assertTrue(row["done"])
        self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))

    def test_waiting_cancel_does_not_reach_the_model(self):
        with fixture() as (o, s):
            j = job()
            o.submit(j)
            self.assertTrue(o.withdraw(j, "client_disconnected"))
            self.assertFalse(o.withdraw(j, "client_disconnected"))
            self.assertEqual((j.outcome, o.counts["withdrawn"], len(o.waiting)), ("withdrawn", 1, 0))
            execute(o, job(33))
            self.assertEqual(s.clock.prefills, [("real", 33)])
            self.assertEqual(o.counts["accepted"], 2)
