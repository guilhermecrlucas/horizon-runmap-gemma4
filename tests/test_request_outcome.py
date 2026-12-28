"""E0: every accepted request ends with one outcome, even when its mandatory log row fails.

CPU only: the fake engine over real loopback HTTP. Log failures are injected by a binary file
stand-in that raises OSError(ENOSPC) for one chosen row; no disk is filled. Client timeouts only
bound the tests: each assertion also checks that the server answered well before them.
"""

import errno
import http.client
import json
import os
import socket
import threading
import time
import unittest
from contextlib import contextmanager

import fakes
from test_server import QUESTION, call, chat_body, stream

from horizon_gemma4.server import Job, Limits, Owner, Service

FIRST = b'{"phase": "request",'  # the engine's row, written inside generate()
LAST = b'"phase": "http_request"'  # the owner's row, written after generate() returned
CLIENT_BOUND = 8.0  # seconds; a server that needs this long has failed the test
PROMPT_LIMIT = 1.5  # seconds a correct server takes, at most, to answer here


class FailingLog:
    """Binary file stand-in. Raises ENOSPC on rows containing `marker`, from the `after`-th one."""

    def __init__(self, marker=None, after=1):
        self.marker, self.after = marker, after
        self.rows, self.attempts, self.after_failure = [], 0, 0
        self.failed = False
        self.closed = False
        self.lock = threading.Lock()

    def write(self, data):
        data = bytes(data)
        with self.lock:
            if self.failed:
                self.after_failure += 1  # Nothing may reach a destination that already failed.
            if self.marker is not None and self.marker in data:
                self.attempts += 1
                if self.attempts >= self.after:
                    self.failed = True
                    raise OSError(errno.ENOSPC, "No space left on device (injected)")
            self.rows.append(data)
        return len(data)

    def close(self):
        self.closed = True

    def phases(self):
        return [json.loads(r)["phase"] for r in b"".join(self.rows).splitlines() if r.strip()]


class GatedEngine(fakes.FakeEngine):
    """Holds the first generate() until the test opens the gate."""

    def __init__(self, *a, gate=None, **k):
        super().__init__(*a, **k)
        self.gate, self.calls = gate, 0

    def generate(self, ids, limit, emit, cancelled):
        self.calls += 1
        if self.gate is not None and self.calls == 1:
            assert self.gate.wait(CLIENT_BOUND), "gate never opened"
        return super().generate(ids, limit, emit, cancelled)


@contextmanager
def service(log=None, gate=None, limits=Limits(), **engine):
    engines = []

    def factory():
        e = GatedEngine(variant="B", log_raw=log, gate=gate, **engine)
        engines.append(e)
        return e

    svc = Service(factory, "127.0.0.1", 0, limits, variant="B")
    svc.start()
    try:
        assert svc.wait_ready(10)
        yield svc, engines
    finally:
        stopper = threading.Thread(target=svc.stop, daemon=True)
        stopper.start()
        stopper.join(CLIENT_BOUND)
        assert not stopper.is_alive(), "Service.stop() did not return"


def health(port):
    return call(port, "GET", "/health", timeout=CLIENT_BOUND)


def wait_for(predicate, bound=CLIENT_BOUND):
    deadline = time.perf_counter() + bound
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def timed_call(port, body):
    t = time.perf_counter()
    status, headers, payload = call(port, "POST", "/v1/chat/completions", body, timeout=CLIENT_BOUND)
    return status, headers, payload, time.perf_counter() - t


def sse_events(events):
    return [json.loads(d) if d != "[DONE]" else d for _, d in events]


def server_threads():
    return [t for t in threading.enumerate()
            if t.name.startswith("horizon") or "process_request_thread" in t.name]


class Accounting(unittest.TestCase):
    def assertBalanced(self, counts, **expected):
        settled = sum(counts[k] for k in ("completed", "cancelled", "failed", "withdrawn", "unavailable"))
        self.assertEqual(settled, counts["accepted"], counts)
        for key, value in expected.items():
            self.assertEqual(counts[key], value, (key, counts))

    def assertNoInternals(self, text):
        for leak in ("OSError", "Errno", "No space", "Traceback", "injected", "\\", "server.jsonl"):
            self.assertNotIn(leak, text)


class OwnerQueueTests(Accounting):
    """The owner's event queue, without HTTP."""

    def owner(self, log, gate=None):
        engine = GatedEngine(variant="B", log_raw=log, gate=gate)
        owner = Owner(lambda: engine, Limits())
        owner.thread.start()
        self.assertTrue(owner.ready.wait(10))
        return owner, engine

    def job(self, engine, text="Oi"):
        return Job("chatcmpl-test", engine.tokenize([{"role": "user", "content": text}]), 64, False, 1 << 20, 0.0)

    def drain(self, job):
        events = []
        while True:
            kind, value = job.events.get(timeout=CLIENT_BOUND)
            events.append((kind, value))
            if kind in ("done", "cancelled", "error"):
                return events

    def test_final_record_failure_ends_the_job_once_and_retires_the_session(self):
        log = FailingLog(LAST)
        owner, engine = self.owner(log)
        job = self.job(engine)
        owner.submit(job)
        events = self.drain(job)
        kinds = [k for k, _ in events]
        self.assertEqual(kinds[0], "start")
        self.assertIn("text", kinds)
        self.assertEqual(kinds[-1], "error")
        self.assertEqual(kinds.count("error") + kinds.count("done") + kinds.count("cancelled"), 1)
        err = events[-1][1]
        self.assertEqual((err.status, err.code), (500, "request_log_failed"))
        owner.thread.join(CLIENT_BOUND)
        self.assertFalse(owner.thread.is_alive())
        self.assertTrue(engine.closed.is_set())
        self.assertTrue(job.events.empty())  # nothing after the terminal event
        self.assertEqual(owner.state, "failed")
        self.assertBalanced(owner.counts, accepted=1, failed=1, completed=0)
        self.assertEqual((log.attempts, log.after_failure), (1, 0))  # no retry into the broken log
        self.assertEqual(log.phases(), ["request"])

    def test_first_record_failure_is_a_log_failure_too(self):
        log = FailingLog(FIRST)
        owner, engine = self.owner(log)
        job = self.job(engine)
        owner.submit(job)
        err = self.drain(job)[-1][1]
        self.assertEqual((err.status, err.code), (500, "request_log_failed"))
        owner.thread.join(CLIENT_BOUND)
        self.assertBalanced(owner.counts, accepted=1, failed=1)
        self.assertEqual((log.attempts, log.after_failure, log.phases()), (1, 0, []))

    def test_waiting_job_gets_unavailable_after_the_failure(self):
        log, gate = FailingLog(LAST), threading.Event()
        owner, engine = self.owner(log, gate)
        first, second = self.job(engine), self.job(engine, "Segundo")
        owner.submit(first)
        self.assertTrue(wait_for(lambda: owner.snapshot()["running"]))
        owner.submit(second)
        self.assertEqual(owner.snapshot()["waiting"], 1)
        gate.set()
        self.assertEqual(self.drain(first)[-1][1].code, "request_log_failed")
        events = self.drain(second)
        self.assertEqual([k for k, _ in events], ["error"])
        self.assertEqual((events[0][1].status, events[0][1].code), (503, "session_failed"))
        owner.thread.join(CLIENT_BOUND)
        self.assertEqual(engine.clock.prefills.count(("real", len(second.ids))), 0)  # never ran
        self.assertBalanced(owner.counts, accepted=2, failed=1, unavailable=1)

    def test_success_records_before_it_counts(self):
        log = FailingLog()
        owner, engine = self.owner(log)
        job = self.job(engine)
        seen = []
        original = engine.record

        def record(row):
            seen.append(dict(owner.counts))  # the success must not be counted yet
            original(row)

        engine.record = record
        owner.submit(job)
        self.assertEqual(self.drain(job)[-1][0], "done")
        self.assertEqual(seen[0]["completed"], 0)
        self.assertBalanced(owner.counts, accepted=1, completed=1)
        self.assertEqual(log.phases(), ["request", "http_request"])
        owner.stop()
        owner.thread.join(CLIENT_BOUND)
        self.assertEqual(owner.state, "stopped")


class HTTPOutcomeTests(Accounting):
    def test_json_final_record_failure_is_a_structured_500(self):
        log = FailingLog(LAST, after=2)  # the second http_request row fails
        with service(log) as (svc, engines):
            self.assertEqual(timed_call(svc.port, chat_body())[0], 200)  # control, log intact
            status, headers, body, took = timed_call(svc.port, chat_body())
            self.assertEqual(status, 500)
            self.assertLess(took, PROMPT_LIMIT)
            self.assertEqual(body["error"]["code"], "request_log_failed")
            self.assertEqual(body["error"]["type"], "server_error")
            self.assertNoInternals(json.dumps(body))
            status, _, h = health(svc.port)
            self.assertEqual((status, h["status"], h["ready"], h["error"]["code"]), (503, "failed", False, "session_failed"))
            self.assertIn("request log", h["error"]["message"])
            self.assertBalanced(h["requests"], accepted=2, completed=1, failed=1)
            status, _, body, took = timed_call(svc.port, chat_body())
            self.assertEqual((status, body["error"]["code"]), (503, "session_failed"))
            self.assertTrue(wait_for(engines[0].closed.is_set))
            self.assertEqual((log.attempts, log.after_failure), (2, 0))
        self.assertEqual(server_threads(), [])

    def test_sse_final_record_failure_ends_with_an_error_event(self):
        log = FailingLog(LAST)
        with service(log) as (svc, _):
            t = time.perf_counter()
            status, headers, events, raw = stream(svc.port, chat_body(stream=True, stream_options={"include_usage": True}),
                                                  timeout=CLIENT_BOUND)
            self.assertLess(time.perf_counter() - t, PROMPT_LIMIT)
            self.assertEqual(status, 200)
            rows = sse_events(events)
            self.assertNotIn("[DONE]", rows)
            self.assertNotIn(b"[DONE]", raw)
            self.assertEqual(rows[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
            text = "".join(r["choices"][0]["delta"].get("content", "") for r in rows[:-1])
            self.assertEqual(text, "Horizonte")  # the partial output already sent
            self.assertTrue(all(r["choices"][0]["finish_reason"] is None for r in rows[:-1]))
            self.assertNotIn("usage", rows[-1])
            self.assertEqual(set(rows[-1]), {"error"})
            self.assertEqual(rows[-1]["error"]["code"], "request_log_failed")
            self.assertNoInternals(raw.decode())
            self.assertEqual(headers.get("connection"), "close")
            self.assertBalanced(health(svc.port)[2]["requests"], accepted=1, failed=1)

    def test_first_record_failure_over_json_and_sse(self):
        for streamed in (False, True):
            with self.subTest(stream=streamed):
                log = FailingLog(FIRST)
                with service(log) as (svc, _):
                    if streamed:
                        status, _, events, raw = stream(svc.port, chat_body(stream=True), timeout=CLIENT_BOUND)
                        rows = sse_events(events)
                        self.assertEqual((status, rows[-1]["error"]["code"]), (200, "request_log_failed"))
                        self.assertNotIn(b"[DONE]", raw)
                        self.assertNotIn(b'"finish_reason":"stop"', raw)
                    else:
                        status, _, body, took = timed_call(svc.port, chat_body())
                        self.assertEqual((status, body["error"]["code"]), (500, "request_log_failed"))
                        self.assertLess(took, PROMPT_LIMIT)
                    h = health(svc.port)[2]
                    self.assertEqual(h["status"], "failed")
                    self.assertBalanced(h["requests"], accepted=1, failed=1)
                    self.assertEqual(log.after_failure, 0)

    def test_waiting_request_is_answered_503_after_the_failure(self):
        log, gate = FailingLog(LAST), threading.Event()
        results = {}
        with service(log, gate) as (svc, engines):
            def send(name, body):
                results[name] = timed_call(svc.port, body)

            first = threading.Thread(target=send, args=("first", chat_body()))
            first.start()
            self.assertTrue(wait_for(lambda: health(svc.port)[2]["queue"]["running"]))
            second = threading.Thread(target=send, args=("second", chat_body("Outra conversa")))
            second.start()
            self.assertTrue(wait_for(lambda: health(svc.port)[2]["queue"]["waiting"] == 1))
            gate.set()
            first.join(CLIENT_BOUND)
            second.join(CLIENT_BOUND)
            self.assertEqual((results["first"][0], results["first"][2]["error"]["code"]), (500, "request_log_failed"))
            self.assertEqual((results["second"][0], results["second"][2]["error"]["code"]), (503, "session_failed"))
            self.assertLess(max(results["first"][3], results["second"][3]), CLIENT_BOUND / 2)
            self.assertBalanced(health(svc.port)[2]["requests"], accepted=2, failed=1, unavailable=1)
            self.assertEqual(len([k for k, _ in engines[0].clock.prefills if k == "real"]), 1)

    def test_log_disabled_is_a_normal_success(self):
        with service(None) as (svc, engines):
            self.assertIsNone(engines[0].log)
            status, _, body, _ = timed_call(svc.port, chat_body())
            self.assertEqual((status, body["choices"][0]["message"]["content"]), (200, "Horizonte"))
            status, _, events, raw = stream(svc.port, chat_body(stream=True))
            self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))
            h = health(svc.port)[2]
            self.assertEqual(h["status"], "ready")
            self.assertBalanced(h["requests"], accepted=2, completed=2)

    def test_cancellation_and_disconnect_keep_one_outcome(self):
        log = FailingLog()
        with service(log, block_s=0.02) as (svc, _):
            status, _, events, _ = stream(svc.port, chat_body("LONG", stream=True), stop_after=2)
            self.assertEqual(status, 200)
            self.assertTrue(wait_for(lambda: health(svc.port)[2]["requests"]["cancelled"] == 1))
            status, _, body, _ = timed_call(svc.port, chat_body())
            self.assertEqual((status, body["choices"][0]["message"]["content"]), (200, "Horizonte"))
            h = health(svc.port)[2]
            self.assertBalanced(h["requests"], accepted=2, cancelled=1, completed=1)
            rows = [json.loads(r) for r in b"".join(log.rows).splitlines()]
            finishes = [r["finish"] for r in rows if r["phase"] == "http_request"]
            self.assertEqual(finishes, ["cancelled", "EOG"])

    def test_disconnected_consumer_and_record_failure_count_once(self):
        log, gate = FailingLog(LAST), threading.Event()
        with service(log, gate) as (svc, _):
            conn = http.client.HTTPConnection("127.0.0.1", svc.port, timeout=CLIENT_BOUND)
            conn.request("POST", "/v1/chat/completions", json.dumps(chat_body()), {"Content-Type": "application/json"})
            self.assertTrue(wait_for(lambda: health(svc.port)[2]["queue"]["running"]))
            conn.sock.shutdown(socket.SHUT_RDWR)
            conn.close()
            gate.set()
            self.assertTrue(wait_for(lambda: health(svc.port)[2]["status"] == "failed"))
            h = health(svc.port)[2]
            self.assertBalanced(h["requests"], accepted=1)
            self.assertEqual(h["requests"]["failed"] + h["requests"]["cancelled"], 1)
            self.assertEqual(log.after_failure, 0)

    def test_shutdown_during_a_stream_releases_port_and_threads(self):
        log = FailingLog()
        with service(log, block_s=0.02) as (svc, engines):
            port = svc.port
            got = {}

            def reader():
                got["result"] = stream(port, chat_body("LONG", stream=True), timeout=CLIENT_BOUND)

            th = threading.Thread(target=reader)
            th.start()
            self.assertTrue(wait_for(lambda: health(port)[2]["queue"]["running"]))
            svc.stop()
            th.join(CLIENT_BOUND)
            status, _, events, raw = got["result"]
            rows = sse_events(events)
            self.assertEqual(rows[-1]["error"]["code"], "server_shutting_down")
            self.assertNotIn(b"[DONE]", raw)
            self.assertTrue(engines[0].closed.is_set())
            self.assertBalanced(svc.owner.counts, accepted=1, cancelled=1)
        self.assertEqual(server_threads(), [])
        probe = socket.socket()
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        with probe:
            probe.bind(("127.0.0.1", port))  # the port is free again

    def test_failure_then_stop_releases_port_and_threads(self):
        log = FailingLog(LAST)
        with service(log) as (svc, engines):
            port = svc.port
            self.assertEqual(timed_call(port, chat_body())[0], 500)
        self.assertEqual(server_threads(), [])
        self.assertTrue(engines[0].closed.is_set())
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))

    def test_a_dead_owner_never_strands_a_consumer(self):
        """The owner thread dies after taking the job, without any outcome. HTTP must still end it."""
        with service(None) as (svc, engines):
            owner = svc.owner
            done = threading.Event()

            def die():  # what a crashed owner leaves: the job taken, a start event, nothing else
                with owner.cv:
                    while not owner.waiting:
                        owner.cv.wait()
                    job = owner.current = owner.waiting.popleft()
                    job.started_ns = time.perf_counter_ns()
                job.events.put(("start", None))
                done.set()

            # Replace the live owner loop: stop it first, then start the crashing stand-in.
            owner.stop()
            owner.thread.join(CLIENT_BOUND)
            with owner.cv:
                owner.state = "ready"
            owner.thread = threading.Thread(target=die, name="horizon-crashing-owner")
            owner.thread.start()
            for streamed in (False, True):
                if streamed:
                    with owner.cv:
                        owner.state = "ready"
                    owner.thread = threading.Thread(target=die, name="horizon-crashing-owner")
                    done.clear()
                    owner.thread.start()
                t = time.perf_counter()
                if streamed:
                    status, _, events, raw = stream(svc.port, chat_body(stream=True), timeout=CLIENT_BOUND)
                    self.assertEqual((status, sse_events(events)[-1]["error"]["code"]), (200, "generation_failed"))
                    self.assertNotIn(b"[DONE]", raw)
                else:
                    status, _, body, _ = timed_call(svc.port, chat_body())
                    self.assertEqual((status, body["error"]["code"]), (500, "generation_failed"))
                self.assertLess(time.perf_counter() - t, PROMPT_LIMIT)
                self.assertTrue(done.is_set())
            self.assertEqual(owner.counts["failed"], 2)
            self.assertEqual(owner.state, "failed")


class JournalTests(unittest.TestCase):
    def test_broken_journal_never_writes_again(self):
        from horizon_gemma4.composition import emit
        from horizon_gemma4.engine import Journal, LogWriteError

        raw = FailingLog(b"two")
        journal = Journal(raw=raw)
        emit(journal, {"phase": "one"})
        with self.assertRaises(LogWriteError) as cm:
            emit(journal, {"phase": "two"})
        self.assertIsInstance(cm.exception.__cause__, OSError)
        self.assertFalse(journal)
        emit(journal, {"phase": "three"})  # skipped: emit() tests the journal first
        with self.assertRaises(LogWriteError):
            journal.write("x")
        journal.close()
        self.assertTrue(raw.closed)
        self.assertEqual((raw.attempts, raw.after_failure, raw.phases()), (1, 0, ["one"]))

    def test_one_write_per_row_and_close_flushes_nothing_twice(self):
        from horizon_gemma4.composition import emit
        from horizon_gemma4.engine import Journal

        raw = FailingLog()
        with Journal(raw=raw) as journal:
            emit(journal, {"phase": "a", "text": "ação 🚀"})
            emit(journal, {"phase": "b"})
        self.assertEqual(len(raw.rows), 2)
        self.assertEqual(raw.phases(), ["a", "b"])
        # The same bytes the earlier text-mode log file produced, line separator included.
        self.assertTrue(all(r.endswith(os.linesep.encode()) and r.count(b"\n") == 1 for r in raw.rows))
        self.assertTrue(raw.closed)

    def test_engine_record_refuses_a_broken_log_without_writing(self):
        from horizon_gemma4.engine import LogWriteError

        raw = FailingLog(LAST)
        engine = fakes.FakeEngine(variant="B", log_raw=raw)
        engine.open()
        with self.assertRaises(LogWriteError):
            engine.record({"phase": "http_request"})
        self.assertTrue(engine.log_failed)
        with self.assertRaises(LogWriteError):
            engine.record({"phase": "other"})
        self.assertEqual((raw.attempts, raw.after_failure), (1, 0))
        engine.close()


if __name__ == "__main__":
    unittest.main()
