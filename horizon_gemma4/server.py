"""Local OpenAI-compatible HTTP server: one CUDA owner thread and one bounded FIFO.

Standard library only. Binds to loopback. The owner thread opens, uses and
closes the engine; HTTP threads validate, tokenize, queue and relay output.
"""

import hmac
import json
import os
import queue
import select
import signal
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from urllib.parse import urlsplit

from . import openai_api as api
from .diagnostic import UNKNOWN, Diagnostic, active, report

# Server default until variant B passes its validation. HORIZON_LAB_VARIANT
# overrides it at startup only; no request field can change it.
DEFAULT_VARIANT = "B"
LOOPBACK = {"127.0.0.1": socket.AF_INET, "localhost": socket.AF_INET, "::1": socket.AF_INET6}
PEERS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
now_ns = time.perf_counter_ns


@dataclass(frozen=True)
class Limits:
    max_queue: int = 4  # waiting requests, besides the one running
    queue_timeout: float = 300.0  # seconds a request may wait before 503
    body: int = 4 << 20  # bytes per request body
    pending: int = 4 << 20  # undelivered output bytes per client before cancelling
    write_timeout: float = 30.0  # seconds a client may stall a write
    send_buffer: int = 64 << 10  # kernel send buffer of a streaming socket
    idle_timeout: float = 30.0  # keep-alive and body read timeout
    connections: int = 32  # concurrent sockets


_console_lock = threading.Lock()


def status_line(text):
    with _console_lock:
        print(f"[horizon] {text}", file=sys.stderr, flush=True)


def unavailable(state, failure=None):
    messages = {
        "loading": ("The model is still loading. Retry when /health reports ready.", "model_loading"),
        "failed": (failure or "The inference session is out of service. Restart the server.", "session_failed"),
        "stopping": ("The server is shutting down.", "server_shutting_down"),
        "stopped": ("The server is shutting down.", "server_shutting_down"),
    }
    message, code = messages[state]
    headers = (("Retry-After", "5"),) if state == "loading" else ()
    return api.APIError(503, message, type="server_error", code=code, headers=headers)


# Why a session left service: the request's 500 and the later /health 503. No internal details.
FAILURES = {
    "generation_failed": ("Generation failed. The session was taken out of service.",
                          "The inference session failed and was taken out of service. Restart the server."),
    "request_log_failed": ("The request log could not be written. The session was taken out of service.",
                           "The request log could not be written, so the session was taken out of service. "
                           "Restart the server."),
}


def failed(code):
    return api.APIError(500, FAILURES[code][0], type="server_error", code=code)


class Job:
    """One accepted request. The owner produces events; one HTTP thread consumes them.

    Every accepted job gets exactly one outcome (completed, cancelled, failed, withdrawn or
    unavailable), claimed once through conclude(), whether or not its client is still there.
    """

    def __init__(self, rid, ids, limit, stream, pending_limit, tokenize_s):
        self.id, self.ids, self.limit, self.stream = rid, ids, limit, stream
        self.events = queue.SimpleQueue()
        self.cancel = threading.Event()
        self.reason = None
        self.signal_ns = self.disconnect_ns = self.disconnect_source = UNKNOWN
        self.diagnostic = Diagnostic()
        self.role_ns = self.first_text_ns = UNKNOWN
        self.done_sent = False
        self.outcome = None
        self.pending = 0
        self.pending_limit = pending_limit
        self.lock = threading.Lock()
        self.tokenize_s = tokenize_s
        self.enqueued_ns = now_ns()
        self.started_ns = None

    def conclude(self, outcome):
        """Claim the single outcome. True only for the first caller."""
        with self.lock:
            if self.outcome is not None:
                return False
            self.outcome = outcome
            return True

    def emit(self, text, block):
        """Owner thread, inside the measured request. Never blocks or raises."""
        if not text:
            return
        with self.lock:
            self.pending += len(text.encode("utf-8"))
            over = self.pending > self.pending_limit
        if over:
            self.stop("client_too_slow")
        else:
            self.events.put(("text", text))

    def delivered(self, text):
        with self.lock:
            self.pending -= len(text.encode("utf-8"))

    def stop(self, reason, source=UNKNOWN):
        with self.lock:
            if reason == "client_disconnected" and self.disconnect_ns == UNKNOWN:
                self.disconnect_ns, self.disconnect_source = now_ns(), source
            if not self.cancel.is_set():
                self.signal_ns = now_ns()
                self.reason = reason
                self.cancel.set()


class Owner:
    """The single thread that opens, uses and closes the engine.

    counts: accepted = completed + cancelled + failed + withdrawn + unavailable once the queue is
    empty and nothing runs; queue_full requests were never accepted.
    """

    def __init__(self, factory, limits):
        self.factory, self.limits = factory, limits
        self.cv = threading.Condition()
        self.waiting = deque()
        self.current = None
        self.state = "loading"
        self.failure = None
        self.engine = None
        self.ready = threading.Event()
        self.closed = threading.Event()
        self.counts = dict(accepted=0, completed=0, cancelled=0, failed=0, withdrawn=0, unavailable=0,
                           queue_full=0)
        self.thread = threading.Thread(target=self._run, name="horizon-cuda-owner")

    def snapshot(self):
        with self.cv:
            return dict(state=self.state, waiting=len(self.waiting), running=self.current is not None,
                        counts=dict(self.counts))

    def submit(self, job):
        with self.cv:
            if self.state != "ready":
                raise unavailable(self.state, self.failure)
            if len(self.waiting) >= self.limits.max_queue:
                self.counts["queue_full"] += 1
                raise api.APIError(429, "The request queue is full. Retry later.", type="server_error",
                                   code="queue_full", headers=(("Retry-After", "1"),))
            self.waiting.append(job)
            self.counts["accepted"] += 1
            self.cv.notify_all()

    def withdraw(self, job, reason):
        """Remove and cancel a waiting job. False, and no effect, if the owner already took it."""
        with self.cv:
            try:
                self.waiting.remove(job)
            except ValueError:
                return False
            job.conclude("withdrawn")  # A waiting job has no outcome yet.
            self.counts["withdrawn"] += 1
        job.stop(reason, "socket" if reason == "client_disconnected" else UNKNOWN)
        report(status_line, dict(phase="queue_exit", schema="gemma4.server.v1", request=job.id,
                                 outcome=job.outcome, reason=job.reason, input_tokens=len(job.ids),
                                 signal_ns=job.signal_ns, disconnect_ns=job.disconnect_ns,
                                 observed_at=UNKNOWN))
        return True

    def stop(self):
        with self.cv:
            if self.state in ("loading", "ready"):
                self.state = "stopping"
            job = self.current
            self.cv.notify_all()
        if job is not None:
            job.stop("shutdown")

    def _finish(self, job, outcome, kind, value=None):
        """Count the job's single outcome and deliver its single terminal event."""
        if not job.conclude(outcome):
            return False
        with self.cv:
            self.counts[outcome] += 1
        job.events.put((kind, value))
        return True

    def _retire(self, job, code, exc):
        """Take the session out of service before attempting any diagnostics."""
        with self.cv:
            self.state = "failed"
            self.failure = FAILURES[code][1]
            self.cv.notify_all()
        row = dict(schema="gemma4.server.v1", phase="request_failure", request=job.id,
                   code=code, exception=type(exc).__name__[:64], outcome="failed",
                   started_ns=job.started_ns, enqueued_ns=job.enqueued_ns, failed_ns=now_ns(),
                   diagnostic=UNKNOWN, journal="disabled")
        try:
            row["diagnostic"] = job.diagnostic.snapshot(job)
            if code == "request_log_failed" or getattr(self.engine, "log_failed", False):
                row["journal"] = "failed"
            elif getattr(self.engine, "log", None) is not None:
                row["journal"] = "enabled"
                self.engine.record(row)
        except BaseException:  # An error writing the failure is secondary. Never retry it.
            row["journal"] = "failed"
        report(status_line, row)

    def abandoned(self, job):
        """HTTP side: give a job its outcome if the owner thread died without one. True if done."""
        if job.outcome is not None or self.thread.ident is None or self.thread.is_alive():
            return False
        with self.cv:
            if job in self.waiting:
                self.waiting.remove(job)
            if self.state not in ("failed", "stopped"):
                self.state = "failed"
                self.failure = FAILURES["generation_failed"][1]
            state, failure = self.state, self.failure
        if job.started_ns is None:
            return self._finish(job, "unavailable", "error", unavailable(state, failure))
        return self._finish(job, "failed", "error", failed("generation_failed"))

    def _run(self):
        try:
            engine = self.factory()
            engine.open()
        except BaseException as exc:  # noqa: BLE001 - reported to the main thread
            with self.cv:
                self.state = "failed"
                self.failure = "The model could not be loaded."
                self.error = exc
            self.ready.set()
            self.closed.set()
            return
        self.engine = engine
        with self.cv:
            if self.state == "loading":
                self.state = "ready"
        self.ready.set()
        job = None
        try:
            while True:
                with self.cv:
                    while not self.waiting and self.state == "ready":
                        self.cv.wait()
                    if self.state != "ready":
                        break
                    job = self.current = self.waiting.popleft()
                    job.started_ns = now_ns()
                try:
                    if job.cancel.is_set():
                        job.diagnostic.observe("before_generation")
                        job.diagnostic.session = getattr(engine, "session_id", UNKNOWN)
                        job.diagnostic.variant = getattr(engine, "variant", UNKNOWN)
                        info = dict(phase="queue_exit", schema="gemma4.server.v1", request=job.id,
                                    outcome="cancelled", diagnostic=job.diagnostic.snapshot(job))
                        try:
                            engine.record(info)
                        except BaseException as exc:
                            self._retire(job, "request_log_failed", exc)
                            self._finish(job, "failed", "error", failed("request_log_failed"))
                            continue
                        report(status_line, info)
                        self._finish(job, "cancelled", "cancelled")
                    else:
                        self._execute(job)
                except BaseException as exc:  # noqa: BLE001 - a defect here must not strand the job
                    self._retire(job, "generation_failed", exc)
                    self._finish(job, "failed", "error", failed("generation_failed"))
                finally:
                    with self.cv:
                        self.current = None
        finally:
            with self.cv:
                if self.state == "ready":
                    self.state = "stopping"
                left = list(self.waiting)
                self.waiting.clear()
                state, failure = self.state, self.failure
            if job is not None and job.outcome is None:
                self._finish(job, "failed", "error", failed("generation_failed"))
            for waiting in left:
                self._finish(waiting, "unavailable", "error", unavailable(state, failure))
            try:
                engine.close()
            except BaseException as exc:  # noqa: BLE001
                status_line(f"Session close reported {type(exc).__name__}.")
            with self.cv:
                if self.state == "stopping":
                    self.state = "stopped"
            self.closed.set()

    def _execute(self, job):
        """Generation, final checks, the result, its mandatory record, then the outcome. In that order."""
        job.diagnostic.session = getattr(self.engine, "session_id", UNKNOWN)
        token = active.set(job.diagnostic)
        try:
            self._generate(job)
        finally:
            active.reset(token)

    def _generate(self, job):
        job.events.put(("start", None))
        try:
            result = self.engine.generate(job.ids, job.limit, job.emit, job.cancel.is_set)
            free_ns = now_ns()
            job.diagnostic.stage = "result"
            finish = result["finish"]
            if finish not in ("EOG", "limit", "cancelled") or type(result["tokens"]) is not int:
                raise RuntimeError(f"Malformed generation result {finish!r}")
            row = dict(
                schema="gemma4.server.v1", phase="http_request", request=job.id, stream=job.stream,
                finish=finish, cancel_reason=job.reason if finish == "cancelled" else None,
                input_tokens=len(job.ids), output_tokens=result["tokens"], limit=job.limit,
                queue_s=(job.started_ns - job.enqueued_ns) / 1e9, tokenize_s=job.tokenize_s,
                warm_s=result.get("warm_s", "UNKNOWN"), ttft_s=result["ttft_s"], decode_s=result["decode_s"],
                inference_s=result["total_s"], owner_s=(free_ns - job.started_ns) / 1e9,
                enqueued_ns=job.enqueued_ns, started_ns=job.started_ns, free_ns=free_ns,
                clock="perf_counter_ns", slots=result.get("slots", "UNKNOWN"),
                prefill=result.get("prefill", "UNKNOWN"), variant=result.get("variant", "UNKNOWN"),
                synthetic_prefills=result.get("synthetic_prefills", "UNKNOWN"),
                real_prefills=result.get("real_prefills", "UNKNOWN"),
                within_budget=result.get("within_budget", "UNKNOWN"),
            )
        except BaseException as exc:  # noqa: BLE001 - any failure retires the session
            code = "request_log_failed" if getattr(self.engine, "log_failed", False) else "generation_failed"
            self._retire(job, code, exc)
            self._finish(job, "failed", "error", failed(code))
            return
        try:
            job.diagnostic.stage = "http_log"
            row["diagnostic"] = job.diagnostic.snapshot(job)
            self.engine.record(row)
        except BaseException as exc:  # noqa: BLE001 - an unrecorded request is not a success
            self._retire(job, "request_log_failed", exc)
            self._finish(job, "failed", "error", failed("request_log_failed"))
            return
        if getattr(self.engine, "log", None) is None:
            report(status_line, dict(phase="http_request", request=job.id, finish=finish,
                                     diagnostic=row["diagnostic"]))
        self._finish(job, "cancelled" if finish == "cancelled" else "completed", "done", result)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HorizonGemma4"
    sys_version = ""

    def version_string(self):
        return self.server_version

    def setup(self):
        self.timeout = self.server.limits.idle_timeout
        super().setup()

    def log_message(self, *_):
        pass  # Operational lines below never include bodies, keys or paths of local files.

    def log_request(self, code="-", size="-"):
        pass

    # Responses

    def _json(self, status, body, headers=()):
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(raw)
        self.status = status

    def _fail(self, err):
        if err.status in (411, 413, 415):
            self.close_connection = True
            self._json(err.status, err.body(), err.headers + (("Connection", "close"),))
            self._finish_rejection()
            return
        if err.status >= 500:
            self.close_connection = True
        self._json(err.status, err.body(), err.headers)

    def _finish_rejection(self):
        # Closing with unread data can reset the connection on Windows before
        # the client sees the error. Send the response first, then discard
        # in-flight bytes with fixed time and size limits.
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            deadline = time.monotonic() + 0.25
            remaining = 8 << 20
            while remaining:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                self.connection.settimeout(timeout)
                chunk = self.rfile.read1(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass  # The peer disconnected or the drain timed out.

    # Guards

    def _guard(self):
        srv = self.server
        host = self.headers.get("Host")
        if host is not None and host.lower() not in srv.hosts:
            raise api.APIError(403, "The Host header must name this loopback server.", code="host_not_allowed")
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in srv.origins:
            raise api.APIError(403, "Cross-origin requests are not allowed.", code="origin_not_allowed")

    def _authorize(self):
        key = self.server.api_key
        if key is None:
            return  # No local key configured: any Authorization header is accepted and ignored.
        got = self.headers.get("Authorization", "")
        if not (got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), key.encode())):
            raise api.APIError(401, "Invalid or missing local API key.", code="invalid_api_key",
                               headers=(("WWW-Authenticate", "Bearer"),))

    # Dispatch

    def _handle(self, method):
        self.status = None
        started = time.perf_counter()
        path = urlsplit(self.path).path
        try:
            self._guard()
            if path == "/health":
                if method != "GET":
                    raise api.APIError(405, "Use GET.", code="method_not_allowed")
                return self._health()
            if path == "/v1/models" or path.startswith("/v1/models/"):
                if method != "GET":
                    raise api.APIError(405, "Use GET.", code="method_not_allowed")
                self._authorize()
                return self._models(path)
            if path == "/v1/chat/completions":
                if method != "POST":
                    raise api.APIError(405, "Use POST.", code="method_not_allowed")
                self._authorize()
                return self._chat()
            raise api.APIError(404, "Unknown endpoint.", code="not_found")
        except api.APIError as err:
            self._fail(err)
        except (ConnectionError, TimeoutError, OSError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001 - never return stack traces or paths
            status_line(f"Unexpected {type(exc).__name__} while handling a request.")
            self._fail(api.APIError(500, "Internal server error.", type="server_error", code="internal_error"))
        finally:
            if not (path == "/health" and self.status in (200, 503)):
                status_line(f"{method} {path[:40]} {self.status or 'closed'} "
                            f"{time.perf_counter() - started:.3f}s")

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_DELETE(self):
        self._handle("DELETE")

    def do_PATCH(self):
        self._handle("PATCH")

    def do_OPTIONS(self):
        self._handle("OPTIONS")  # No CORS: a browser preflight is refused.

    # Routes

    def _health(self):
        srv = self.server
        snap = srv.owner.snapshot()
        body = dict(status=snap["state"], ready=snap["state"] == "ready", model=api.MODEL_ID,
                    variant=srv.variant, context=srv.context,
                    queue=dict(waiting=snap["waiting"], running=snap["running"], max=srv.limits.max_queue),
                    requests=snap["counts"])
        if snap["state"] == "ready" and srv.owner.engine is not None:
            body["slots"] = srv.owner.engine.status()["slots"]
        if snap["state"] != "ready":
            err = unavailable(snap["state"], srv.owner.failure)
            body.update(err.body())
            return self._json(503, body, err.headers)
        self._json(200, body)

    def _models(self, path):
        created = self.server.created()
        if path == "/v1/models":
            return self._json(200, api.models(created))
        if path[len("/v1/models/"):] != api.MODEL_ID:
            raise api.APIError(404, "The model does not exist.", param="model", code="model_not_found")
        self._json(200, api.model(created))

    def _read_json(self):
        if self.headers.get("Transfer-Encoding"):
            raise api.APIError(411, "Send the body with Content-Length. Chunked bodies are not supported.",
                               code="length_required")
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1 or not lengths[0].strip().isdigit():
            raise api.APIError(411, "One numeric Content-Length header is required.", code="length_required")
        size = int(lengths[0])
        if size > self.server.limits.body:
            raise api.APIError(413, f"The request body exceeds {self.server.limits.body} bytes.",
                               code="request_too_large")
        if self.headers.get_content_type() != "application/json":
            raise api.APIError(415, "Use Content-Type: application/json.", code="unsupported_media_type")
        raw = self.rfile.read(size)
        if len(raw) != size:
            raise api.APIError(400, "Incomplete request body.", code="invalid_body")

        def constant(name):
            raise ValueError(name)

        try:
            return json.loads(raw.decode("utf-8"), parse_constant=constant)
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise api.APIError(400, "The body is not valid UTF-8 JSON.", code="invalid_json") from None

    def _chat(self):
        from .text import TemplateError

        srv = self.server
        request = api.parse_chat(self._read_json())
        owner = srv.owner
        if owner.state != "ready":
            raise unavailable(owner.state, owner.failure)
        t = time.perf_counter()
        try:
            ids = owner.engine.tokenize(list(request.messages))
        except TemplateError as exc:
            raise api.invalid(str(exc), exc.param) from None
        tokenize_s = time.perf_counter() - t
        limit = api.resolve_limit(request, len(ids), srv.context)
        job = Job(api.new_id(), ids, limit, request.stream, srv.limits.pending, tokenize_s)
        owner.submit(job)
        try:
            self._relay(job, request)
        finally:
            # A finished job ignores this. A waiting or running one is withdrawn or
            # stopped at the next safe point, so no output is produced for nobody.
            owner.withdraw(job, "handler_exit")
            job.stop("handler_exit")
            if job.stream:
                # Transport progress only. The owner records the generation outcome.
                report(status_line, dict(schema="gemma4.transport.v1", phase="sse_transport",
                                         request=job.id, role_ns=job.role_ns, first_text_ns=job.first_text_ns,
                                         done=job.done_sent, end_ns=now_ns(), clock="perf_counter_ns"))

    def _client_gone(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def _write(self, data, job):
        try:
            self.wfile.write(data)
        except OSError:
            job.stop("client_disconnected", "write")
            self.close_connection = True
            raise

    def _relay(self, job, request):
        srv = self.server
        created = api.now()
        prompt_tokens = len(job.ids)
        deadline = job.enqueued_ns + int(srv.limits.queue_timeout * 1e9)
        streaming = False
        text = []
        while True:
            try:
                kind, value = job.events.get(timeout=0.05)
            except queue.Empty:
                if srv.owner.abandoned(job):
                    continue  # The owner died without an outcome; its error event is queued now.
                if self._client_gone():
                    if not srv.owner.withdraw(job, "client_disconnected"):
                        job.stop("client_disconnected", "socket")
                    self.close_connection = True
                    return
                if job.started_ns is None and now_ns() > deadline and srv.owner.withdraw(job, "queue_timeout"):
                    raise api.APIError(503, "The request waited too long in the queue.", type="server_error",
                                       code="queue_timeout", headers=(("Retry-After", "5"),))
                continue
            if kind == "start" and request.stream:
                self.connection.settimeout(srv.limits.write_timeout)
                # Bound kernel buffering too, so a stalled reader is noticed promptly.
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, srv.limits.send_buffer)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Request-Id", job.id)
                self.end_headers()
                self.close_connection = True
                self.status = 200
                streaming = True
                self._write(api.sse(api.chunk(job.id, created, {"role": "assistant", "content": ""},
                                              include_usage=request.include_usage)), job)
                job.role_ns = now_ns()
            elif kind == "text":
                if streaming:
                    self._write(api.sse(api.chunk(job.id, created, {"content": value},
                                                  include_usage=request.include_usage)), job)
                    if job.first_text_ns == UNKNOWN:
                        job.first_text_ns = now_ns()
                else:
                    text.append(value)
                job.delivered(value)
            elif kind in ("done", "cancelled"):
                finish = value["finish"] if value else "cancelled"
                if finish == "cancelled":
                    err = (unavailable("stopping") if job.reason == "shutdown" else
                           api.APIError(499, "The request was cancelled.", code="request_cancelled"))
                    if streaming:
                        self._write(api.sse(err.body()), job)
                        return
                    if job.reason in ("client_disconnected", "handler_exit"):
                        self.close_connection = True
                        return
                    raise err
                completion = value["tokens"]
                if streaming:
                    self._write(api.sse(api.chunk(job.id, created, {}, finish,
                                                  include_usage=request.include_usage)), job)
                    if request.include_usage:
                        self._write(api.sse(api.usage_chunk(job.id, created, prompt_tokens, completion)), job)
                    self._write(api.DONE, job)
                    job.done_sent = True
                else:
                    self._json(200, api.completion(job.id, created, "".join(text), finish, prompt_tokens,
                                                   completion), (("X-Request-Id", job.id),))
                return
            elif kind == "error":
                if streaming:
                    self._write(api.sse(value.body()), job)
                    return
                raise value


class LocalHTTPServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True
    allow_reuse_address = False  # On Windows SO_REUSEADDR would let two servers share a port.
    request_queue_size = 16

    def __init__(self, address, family, owner, limits, *, api_key, variant, context, created):
        self.address_family = family
        self.owner, self.limits, self.api_key = owner, limits, api_key
        self.variant, self.context, self.created = variant, context, created
        self.admission = threading.BoundedSemaphore(limits.connections)
        self.sockets = set()
        self.sockets_lock = threading.Lock()
        super().__init__(address, Handler, bind_and_activate=False)
        try:
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise
        port = self.server_address[1]
        names = ["127.0.0.1", "localhost", "[::1]"]
        # Loopback names only, with or without this port. A rebinding attack carries its own name.
        self.hosts = {f"{n}:{port}" for n in names} | set(names)
        self.origins = {f"http://{n}:{port}" for n in names}

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        TCPServer.server_bind(self)  # Skip HTTPServer's reverse DNS lookup.
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if not isinstance(error, (ConnectionError, TimeoutError)):
            status_line(f"Connection handler error: {type(error).__name__}.")

    def verify_request(self, request, client_address):
        return client_address[0] in PEERS

    def process_request(self, request, client_address):
        if not self.admission.acquire(blocking=False):
            try:
                request.settimeout(0.5)
                body = json.dumps(api.APIError(503, "Too many connections.", type="server_error",
                                               code="too_many_connections").body()).encode()
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                                b"Connection: close\r\nContent-Length: " + str(len(body)).encode()
                                + b"\r\n\r\n" + body)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        with self.sockets_lock:
            self.sockets.add(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._forget(request)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._forget(request)

    def _forget(self, request):
        with self.sockets_lock:
            if request in self.sockets:
                self.sockets.discard(request)
                self.admission.release()

    def close_connections(self):
        with self.sockets_lock:
            live = list(self.sockets)
        for sock in live:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def local_key():
    key = os.environ.get("HORIZON_API_KEY")
    if key is None or key == "":
        return None
    if len(key) < 16 or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("HORIZON_API_KEY must be at least 16 printable ASCII characters without spaces")
    return key


def _interrupt(*_):
    raise KeyboardInterrupt


class Service:
    """Socket, HTTP threads and the owner, started and stopped in a fixed order."""

    def __init__(self, factory, host="127.0.0.1", port=8000, limits=Limits(), *, api_key=None,
                 variant=DEFAULT_VARIANT, context=32768):
        host = host.lower()
        if host not in LOOPBACK:
            raise ValueError("Bind only to 127.0.0.1, ::1 or localhost. Network exposure is not supported.")
        if not 0 <= port <= 65535:
            raise ValueError("Port must be between 0 and 65535")
        self.owner = Owner(factory, limits)
        self.variant, self.context = variant, context
        self.bind = "127.0.0.1" if host == "localhost" else host
        self._created = api.now()
        try:
            self.httpd = LocalHTTPServer((self.bind, port), LOOPBACK[host], self.owner, limits,
                                         api_key=api_key, variant=variant, context=context,
                                         created=lambda: self._created)
        except OSError as exc:
            raise RuntimeError(f"Cannot listen on {self.bind} port {port}: the port is in use or reserved "
                               f"({exc.strerror or type(exc).__name__}).") from None
        self.port = self.httpd.server_address[1]
        shown = f"[{self.bind}]" if ":" in self.bind else self.bind
        self.base = f"http://{shown}:{self.port}/v1"
        self.listener = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1},
                                         name="horizon-http")
        self.stopped = False

    def start(self):
        """Answer /health at once, then load the model on the owner thread."""
        self.listener.start()
        self.owner.thread.start()
        return self

    def wait_ready(self, timeout=None):
        """True when ready, False when loading failed or stopped."""
        if not self.owner.ready.wait(timeout):
            raise TimeoutError("The model is still loading")
        if self.owner.state == "ready":
            self._created = self.owner.engine.identity.get("created", self._created)
            return True
        return False

    def stop(self):
        """Stop admission, cancel at the next safe point, close the session, release the port."""
        if self.stopped:
            return
        self.stopped = True
        self.owner.stop()
        if self.owner.thread.is_alive():
            self.owner.thread.join()
        if self.listener.is_alive():
            self.httpd.shutdown()
            self.listener.join()
        self.httpd.close_connections()
        self.httpd.server_close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()


def serve(args, factory=None):
    """Run until Ctrl+C. Returns a process exit code."""
    from .requests import lab_variant

    if not 1 <= args.max_queue <= 64:
        raise ValueError("--max-queue must be between 1 and 64")
    if not 1 <= args.queue_timeout <= 3600:
        raise ValueError("--queue-timeout must be between 1 and 3600 seconds")
    variant = lab_variant(DEFAULT_VARIANT)
    key = local_key()
    limits = Limits(max_queue=args.max_queue, queue_timeout=args.queue_timeout,
                    **getattr(args, "limits", {}))
    if factory is None:
        from .engine import Engine

        def factory():
            return Engine(args.context, args.reserve_slots, variant, args.log)

    service = Service(factory, args.host, args.port, limits, api_key=key, variant=variant,
                      context=args.context)
    previous = None
    if hasattr(signal, "SIGBREAK") and threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGBREAK, _interrupt)  # Ctrl+Break and console close
    code = 0
    try:
        status_line(f"Loading the model. Listening on {service.base}; /health answers 503 until ready.")
        service.start()
        while True:
            try:
                ready = service.wait_ready(0.2)
                break
            except TimeoutError:
                continue
        if not ready:
            error = getattr(service.owner, "error", None)
            detail = f"{type(error).__name__}: {error}" if error is not None else service.owner.state
            status_line(f"Startup failed. {detail}")
            code = 1
        else:
            slots = service.owner.engine.status()["slots"]
            status_line(f"Ready. Base URL {service.base} | model {api.MODEL_ID} | variant {variant} | "
                        f"C={args.context} | S={slots}. Press Ctrl+C to stop.")
            print(json.dumps(dict(event="ready", base_url=service.base, port=service.port,
                                  model=api.MODEL_ID, variant=variant)), flush=True)
            while True:
                time.sleep(0.2)
    except KeyboardInterrupt:
        status_line("Stopping: closing admission, finishing the queue and releasing the session.")
    finally:
        service.stop()
        if previous is not None:
            signal.signal(signal.SIGBREAK, previous)
        status_line(f"Stopped. Port {service.port} released.")
    return code
