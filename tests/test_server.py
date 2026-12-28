"""E0: the HTTP server over real loopback sockets, with the fake engine."""

import http.client
import json
import socket
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

import fakes

from horizon_gemma4 import openai_api as api
from horizon_gemma4.server import Limits, Service

QUESTION = "Meu projeto se chama Horizonte. Responda apenas com o nome do projeto."


def chat_body(text=QUESTION, **extra):
    body = {"model": api.MODEL_ID, "messages": [{"role": "user", "content": text}], "temperature": 0}
    body.update(extra)
    return body


@contextmanager
def running(variant="A", limits=Limits(), api_key=None, context=32768, **engine):
    engines = []

    def factory():
        e = fakes.FakeEngine(variant=variant, context=context, **engine)
        engines.append(e)
        return e

    svc = Service(factory, "127.0.0.1", 0, limits, api_key=api_key, variant=variant, context=context)
    svc.start()
    try:
        yield svc, engines
    finally:
        svc.stop()


def call(port, method, path, body=None, headers=None, timeout=10, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"Content-Type": "application/json"} if data is not None else {}
    h.update(headers or {})
    conn.request(method, path, body=data, headers=h)
    r = conn.getresponse()
    payload = r.read()
    conn.close()
    try:
        decoded = json.loads(payload)
    except ValueError:
        decoded = payload
    return r.status, {k.lower(): v for k, v in r.getheaders()}, decoded


def stream(port, body, timeout=10, stop_after=None):
    """Read SSE incrementally. Returns headers, [(perf_counter, data)], raw bytes."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                 headers={"Content-Type": "application/json"})
    sock = conn.sock
    r = conn.getresponse()
    headers = {k.lower(): v for k, v in r.getheaders()}
    events, raw = [], b""
    if r.status != 200:
        out = r.read()
        conn.close()
        return r.status, headers, json.loads(out), out
    buffer = b""
    while True:
        line = r.readline()
        if not line:
            break
        raw += line
        buffer += line
        if buffer.endswith(b"\n\n"):
            data = buffer.decode()[len("data: "):].strip()
            events.append((time.perf_counter(), data))
            buffer = b""
            if stop_after is not None and len(events) >= stop_after:
                sock.shutdown(socket.SHUT_RDWR)
                sock.close()
                conn.close()
                return r.status, headers, events, raw
    conn.close()
    return r.status, headers, events, raw


def ready(svc):
    assert svc.wait_ready(10)
    return svc.port


class LifecycleTests(unittest.TestCase):
    def test_health_reports_loading_then_ready(self):
        with running(open_s=0.6) as (svc, _):
            status, headers, body = call(svc.port, "GET", "/health")
            self.assertEqual(status, 503)
            self.assertEqual((body["status"], body["ready"], body["error"]["code"]), ("loading", False, "model_loading"))
            self.assertIn("retry-after", headers)
            status, _, body = call(svc.port, "POST", "/v1/chat/completions", chat_body())
            self.assertEqual((status, body["error"]["code"]), (503, "model_loading"))
            ready(svc)
            status, _, body = call(svc.port, "GET", "/health")
            self.assertEqual((status, body["status"], body["slots"], body["variant"]), (200, "ready", 58, "A"))
            status, _, body = call(svc.port, "GET", "/v1/models")
            self.assertEqual(body["data"][0]["id"], "gemma-4-26b-a4b-it")
            self.assertEqual(body["data"][0]["created"], 1765000000)
            status, _, body = call(svc.port, "GET", "/v1/models/gemma-4-26b-a4b-it")
            self.assertEqual((status, body["object"]), (200, "model"))
            self.assertEqual(call(svc.port, "GET", "/v1/models/other")[0], 404)

    def test_load_failure_is_reported_and_releases_everything(self):
        with running(fail_open=True) as (svc, engines):
            self.assertFalse(svc.wait_ready(5))
            status, _, body = call(svc.port, "GET", "/health")
            self.assertEqual((status, body["status"]), (503, "failed"))
            self.assertEqual(call(svc.port, "POST", "/v1/chat/completions", chat_body())[0], 503)
            port = svc.port
        self.assertPortFree(port)

    def test_busy_port_fails_fast(self):
        with running() as (svc, _):
            with self.assertRaisesRegex(RuntimeError, "in use"):
                Service(lambda: None, "127.0.0.1", svc.port)

    def test_network_bind_is_refused(self):
        for host in ("0.0.0.0", "192.168.0.10", "::"):
            with self.assertRaisesRegex(ValueError, "loopback|127.0.0.1"):
                Service(lambda: None, host, 0)

    def test_stop_cancels_running_fails_waiting_and_releases(self):
        with running(endless=True, block_s=0.01, limits=Limits(max_queue=2)) as (svc, engines):
            port = ready(svc)
            box = {}
            t1 = threading.Thread(target=lambda: box.update(a=stream(port, chat_body(stream=True))))
            t1.start()
            time.sleep(0.3)
            t2 = threading.Thread(target=lambda: box.update(b=call(port, "POST", "/v1/chat/completions",
                                                                    chat_body("segunda"))))
            t2.start()
            time.sleep(0.3)
            svc.stop()
            t1.join(10)
            t2.join(10)
        status, _, events, raw = box["a"]
        self.assertEqual(status, 200)
        self.assertNotIn(b"[DONE]", raw)
        self.assertEqual(json.loads(events[-1][1])["error"]["code"], "server_shutting_down")
        self.assertEqual(box["b"][0], 503)
        self.assertTrue(engines[0].closed.is_set())
        self.assertEqual(len(engines[0].clock.inputs), 1)
        self.assertPortFree(port)
        alive = [t.name for t in threading.enumerate() if t.name.startswith("horizon-")]
        self.assertEqual(alive, [])

    def test_one_owner_thread_for_open_and_every_request(self):
        with running() as (svc, engines):
            port = ready(svc)
            for _ in range(3):
                self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body())[0], 200)
        threads = engines[0].threads
        self.assertEqual(len(threads), 1)
        self.assertNotEqual(next(iter(threads)), threading.get_ident())

    def assertPortFree(self, port):
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", port))
        finally:
            s.close()


class ProtocolTests(unittest.TestCase):
    def test_acceptance_example_json_and_stream_agree(self):
        with running() as (svc, engines):
            port = ready(svc)
            status, headers, body = call(port, "POST", "/v1/chat/completions", chat_body())
            self.assertEqual(status, 200)
            self.assertTrue(body["id"].startswith("chatcmpl-"))
            self.assertEqual(headers["x-request-id"], body["id"])
            self.assertEqual(body["object"], "chat.completion")
            choice = body["choices"][0]
            self.assertEqual((choice["index"], choice["message"]["role"], choice["message"]["content"],
                              choice["finish_reason"]), (0, "assistant", "Horizonte", "stop"))
            ids = fakes.tokenizer().chat_messages(chat_body()["messages"])
            self.assertEqual(body["usage"], {"prompt_tokens": len(ids), "completion_tokens": 10,
                                             "total_tokens": len(ids) + 10})
            self.assertEqual(engines[0].clock.inputs[-1], ids)

            status, headers, events, raw = stream(port, chat_body(stream=True, stream_options={"include_usage": True}))
            self.assertEqual(status, 200)
            self.assertTrue(headers["content-type"].startswith("text/event-stream"))
            datas = [d for _, d in events]
            self.assertEqual(datas[-1], "[DONE]")
            self.assertEqual(datas.count("[DONE]"), 1)
            chunks = [json.loads(d) for d in datas[:-1]]
            self.assertEqual(len({c["id"] for c in chunks}), 1)
            self.assertNotEqual(chunks[0]["id"], body["id"])
            self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
            self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
            content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
            self.assertEqual(content, "Horizonte")
            self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(chunks[-1]["choices"], [])
            self.assertEqual(chunks[-1]["usage"], body["usage"])
            self.assertTrue(all(c["usage"] is None for c in chunks[:-1]))
            self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))

    def test_stream_without_usage_and_two_turn_history(self):
        with running() as (svc, engines):
            port = ready(svc)
            _, _, events, _ = stream(port, chat_body(stream=True))
            chunks = [json.loads(d) for _, d in events[:-1]]
            self.assertTrue(all("usage" not in c for c in chunks))
            answer = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            history = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": answer},
                       {"role": "user", "content": "Repita em maiúsculas."}]
            status, _, body = call(port, "POST", "/v1/chat/completions",
                                   {"model": api.MODEL_ID, "messages": history})
            self.assertEqual(status, 200)
            sent = fakes.decode_prompt(engines[0].clock.inputs[-1])
            self.assertIn("<|turn>model\nHorizonte<turn|>", sent)
            self.assertEqual(engines[0].clock.inputs[-1], fakes.tokenizer().chat_messages(history))
            # An independent conversation carries none of the first one.
            call(port, "POST", "/v1/chat/completions", chat_body("Qual é a capital do Peru?"))
            self.assertNotIn("Horizonte", fakes.decode_prompt(engines[0].clock.inputs[-1]))

    def test_first_fragment_arrives_long_before_the_end(self):
        with running(block_s=0.02, reply=lambda _: "palavra " * 60) as (svc, _):
            port = ready(svc)
            _, _, events, _ = stream(port, chat_body(stream=True))
            content = [t for t, d in events if d != "[DONE]" and json.loads(d)["choices"]
                       and json.loads(d)["choices"][0]["delta"].get("content")]
            self.assertGreater(len(content), 20)
            self.assertGreater(events[-1][0] - content[0], 0.5)

    def test_utf8_eog_first_and_one_token(self):
        with running(reply=lambda p: "" if "vazio" in p else "ação 🚀 東京 " * 4) as (svc, _):
            port = ready(svc)
            _, _, events, _ = stream(port, chat_body("texto", stream=True))
            text = "".join(json.loads(d)["choices"][0]["delta"].get("content", "")
                           for _, d in events[:-1] if json.loads(d)["choices"])
            self.assertEqual(text, "ação 🚀 東京 " * 4)
            status, _, body = call(port, "POST", "/v1/chat/completions", chat_body("vazio"))
            self.assertEqual((body["choices"][0]["message"]["content"], body["choices"][0]["finish_reason"],
                              body["usage"]["completion_tokens"]), ("", "stop", 1))
            _, _, events, _ = stream(port, chat_body("vazio", stream=True))
            chunks = [json.loads(d) for _, d in events[:-1]]
            self.assertEqual([c["choices"][0]["delta"] for c in chunks], [{"role": "assistant", "content": ""}, {}])
            for key in ("max_completion_tokens", "max_tokens"):
                status, _, body = call(port, "POST", "/v1/chat/completions", chat_body("texto", **{key: 1}))
                self.assertEqual((body["choices"][0]["finish_reason"], body["usage"]["completion_tokens"]),
                                 ("length", 1))

    def test_rejections_happen_before_prefill(self):
        with running(context=8192) as (svc, engines):
            port = ready(svc)
            cases = [
                (chat_body("x" * 9000), 400, "context_length_exceeded"),
                (chat_body(max_completion_tokens=8192), 400, "context_length_exceeded"),
                (chat_body(max_tokens=3, max_completion_tokens=4), 400, "conflicting_parameters"),
                (chat_body(temperature=0.8), 400, "unsupported_value"),
                (chat_body(n=2), 400, "unsupported_value"),
                (chat_body(tools=[{"type": "function", "function": {"name": "f"}}]), 400, "unsupported_parameter"),
                (dict(chat_body(), model="gpt-4o"), 404, "model_not_found"),
                ({"model": api.MODEL_ID, "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:,"}}]}]}, 400, "invalid_value"),
                ({"model": api.MODEL_ID, "messages": [{"role": "user", "content": "a <|turn> b"}]}, 400, "invalid_value"),
                ({"model": api.MODEL_ID, "messages": [{"role": "tool", "content": "x"}]}, 400, "invalid_value"),
            ]
            for body, status, code in cases:
                got, _, err = call(port, "POST", "/v1/chat/completions", body)
                self.assertEqual((got, err["error"]["code"]), (status, code), body)
                self.assertEqual(set(err["error"]), {"message", "type", "param", "code"})
            self.assertEqual(engines[0].clock.prefills, [])

    def test_http_level_errors(self):
        with running(limits=Limits(body=2048)) as (svc, _):
            port = ready(svc)
            self.assertEqual(call(port, "POST", "/v1/chat/completions", raw=b"x" * 4096)[0], 413)
            self.assertEqual(call(port, "POST", "/v1/chat/completions", raw=b"{}",
                                  headers={"Content-Type": "text/plain"})[0], 415)
            status, _, body = call(port, "POST", "/v1/chat/completions", raw=b"{nope")
            self.assertEqual((status, body["error"]["code"]), (400, "invalid_json"))
            self.assertEqual(call(port, "POST", "/v1/chat/completions", raw=b'{"model": NaN}')[0], 400)
            self.assertEqual(call(port, "POST", "/v1/chat/completions", raw=b"\xff\xfe")[0], 400)
            self.assertEqual(call(port, "GET", "/v1/chat/completions")[0], 405)
            self.assertEqual(call(port, "GET", "/v1/responses")[0], 404)
            status, headers, _ = call(port, "OPTIONS", "/v1/chat/completions",
                                      headers={"Origin": f"http://127.0.0.1:{port}"})
            self.assertEqual(status, 405)
            self.assertNotIn("access-control-allow-origin", headers)
            for raw in (b"x" * 4096, b"{nope"):
                _, _, body = call(port, "POST", "/v1/chat/completions", raw=raw)
                text = json.dumps(body)
                self.assertNotIn("Traceback", text)
                self.assertNotIn("\\\\", text)

    def test_early_rejection_with_body_in_flight(self):
        with running(limits=Limits(body=2048)) as (svc, engines):
            port = ready(svc)
            for data, media, status, code in (
                (b"x" * 4096, "application/json", 413, "request_too_large"),
                (b"{}", "text/plain", 415, "unsupported_media_type"),
            ):
                with self.subTest(status=status):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                    try:
                        conn.putrequest("POST", "/v1/chat/completions")
                        conn.putheader("Content-Type", media)
                        conn.putheader("Content-Length", str(len(data)))
                        conn.endheaders()
                        # Wait for the early response without consuming it.
                        self.assertTrue(conn.sock.recv(1, socket.MSG_PEEK))
                        conn.send(data)
                        response = conn.getresponse()
                        self.assertEqual(response.status, status)
                        self.assertEqual(response.getheader("Connection"), "close")
                        self.assertEqual(json.loads(response.read())["error"]["code"], code)
                    finally:
                        conn.close()
            self.assertEqual(engines[0].clock.prefills, [])
            self.assertTrue(call(port, "GET", "/health")[2]["ready"])

    def test_host_origin_and_local_key(self):
        with running(api_key="local-key-0123456789") as (svc, _):
            port = ready(svc)
            self.assertEqual(call(port, "GET", "/health", headers={"Host": "evil.example"})[0], 403)
            self.assertEqual(call(port, "GET", "/health", headers={"Origin": "http://evil.example"})[0], 403)
            self.assertEqual(call(port, "GET", "/health", headers={"Host": f"localhost:{port}"})[0], 200)
            self.assertEqual(call(port, "GET", "/v1/models")[0], 401)
            self.assertEqual(call(port, "GET", "/v1/models", headers={"Authorization": "Bearer sk-dummy"})[0], 401)
            ok = {"Authorization": "Bearer local-key-0123456789"}
            self.assertEqual(call(port, "GET", "/v1/models", headers=ok)[0], 200)
            self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body(), headers=ok)[0], 200)
        with running() as (svc, _):
            port = ready(svc)
            # Without HORIZON_API_KEY any dummy bearer value is accepted and ignored.
            self.assertEqual(call(port, "GET", "/v1/models", headers={"Authorization": "Bearer sk-dummy"})[0], 200)
            self.assertEqual(call(port, "GET", "/v1/models")[0], 200)


class SchedulingTests(unittest.TestCase):
    def test_two_clients_are_served_in_order_and_independently(self):
        with running(block_s=0.01) as (svc, engines):
            port = ready(svc)
            out = {}

            def go(name, text):
                out[name] = call(port, "POST", "/v1/chat/completions", chat_body(text))

            a = threading.Thread(target=go, args=("a", "primeiro cliente"))
            b = threading.Thread(target=go, args=("b", "segundo cliente"))
            a.start()
            time.sleep(0.05)
            b.start()
            a.join(10)
            b.join(10)
            self.assertIn("primeiro cliente", out["a"][2]["choices"][0]["message"]["content"])
            self.assertIn("segundo cliente", out["b"][2]["choices"][0]["message"]["content"])
            inputs = [fakes.decode_prompt(i) for i in engines[0].clock.inputs]
            self.assertIn("primeiro", inputs[0])
            self.assertNotIn("primeiro", inputs[1])

    def test_full_queue_is_rejected_before_prefill(self):
        with running(endless=True, block_s=0.01, limits=Limits(max_queue=1)) as (svc, engines):
            port = ready(svc)
            results = []
            body = chat_body(max_completion_tokens=800)
            threads = [threading.Thread(target=lambda: results.append(call(port, "POST", "/v1/chat/completions", body)))
                       for _ in range(2)]
            for t in threads:
                t.start()
                time.sleep(0.1)
            status, headers, err = call(port, "POST", "/v1/chat/completions", body)
            self.assertEqual((status, err["error"]["code"]), (429, "queue_full"))
            self.assertIn("retry-after", headers)
            for t in threads:
                t.join(10)
            self.assertEqual(sorted(r[0] for r in results), [200, 200])
            self.assertEqual(len(engines[0].clock.inputs), 2)
            _, _, health = call(port, "GET", "/health")
            self.assertEqual(health["requests"]["queue_full"], 1)

    def test_queue_timeout(self):
        with running(endless=True, block_s=0.01, limits=Limits(queue_timeout=0.3)) as (svc, engines):
            port = ready(svc)
            t = threading.Thread(target=call, args=(port, "POST", "/v1/chat/completions",
                                                    chat_body(max_completion_tokens=800)))
            t.start()
            time.sleep(0.1)
            status, _, err = call(port, "POST", "/v1/chat/completions", chat_body("depois", max_tokens=5))
            self.assertEqual((status, err["error"]["code"]), (503, "queue_timeout"))
            t.join(10)
            self.assertEqual(len(engines[0].clock.inputs), 1)

    def test_cancel_while_waiting_withdraws_the_request(self):
        with running(endless=True, block_s=0.01) as (svc, engines):
            port = ready(svc)
            t = threading.Thread(target=call, args=(port, "POST", "/v1/chat/completions",
                                                    chat_body(max_completion_tokens=800)))
            t.start()
            time.sleep(0.1)
            s = socket.create_connection(("127.0.0.1", port))
            body = json.dumps(chat_body("abandonado")).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            time.sleep(0.2)
            s.close()
            t.join(10)
            time.sleep(0.2)
            _, _, health = call(port, "GET", "/health")
            self.assertEqual(health["requests"]["withdrawn"], 1)
            self.assertEqual(len(engines[0].clock.inputs), 1)

    def test_disconnect_during_generation_stops_at_a_safe_point_then_recovers(self):
        with running(endless=True, block_s=0.02) as (svc, engines):
            port = ready(svc)
            status, _, events, _ = stream(port, chat_body(stream=True), stop_after=4)
            self.assertEqual(status, 200)
            clock = engines[0].clock
            deadline = time.time() + 3
            while time.time() < deadline and call(port, "GET", "/health")[2]["requests"]["cancelled"] < 1:
                time.sleep(0.05)
            launches = clock.launches
            time.sleep(0.2)
            self.assertEqual(clock.launches, launches)
            self.assertLess(launches, 100)
            self.assertFalse(engines[0].session.compromised if hasattr(engines[0].session, "compromised") else False)
            status, _, body = call(port, "POST", "/v1/chat/completions", chat_body(max_completion_tokens=3))
            self.assertEqual((status, body["choices"][0]["finish_reason"]), (200, "length"))

    def test_slow_client_cannot_block_the_server(self):
        limits = Limits(pending=4096, write_timeout=1.0)
        with running(endless=True, block_s=0.0005, limits=limits) as (svc, engines):
            port = ready(svc)
            s = socket.socket()
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
            s.connect(("127.0.0.1", port))
            body = json.dumps(chat_body(stream=True)).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            started = time.time()
            while time.time() - started < 0.5:
                t = time.perf_counter()
                self.assertEqual(call(port, "GET", "/health")[0], 200)
                self.assertLess(time.perf_counter() - t, 0.5)
                time.sleep(0.05)
            status, _, reply = call(port, "POST", "/v1/chat/completions", chat_body(max_completion_tokens=2),
                                    timeout=30)
            self.assertEqual(status, 200)
            self.assertLess(time.time() - started, 20)
            _, _, health = call(port, "GET", "/health")
            self.assertEqual(health["requests"]["cancelled"], 1)
            s.close()

    def test_health_answers_during_generation(self):
        with running(endless=True, block_s=0.01) as (svc, _):
            port = ready(svc)
            t = threading.Thread(target=call, args=(port, "POST", "/v1/chat/completions",
                                                    chat_body(max_completion_tokens=200)))
            t.start()
            time.sleep(0.2)
            begin = time.perf_counter()
            status, _, body = call(port, "GET", "/health")
            self.assertLess(time.perf_counter() - begin, 0.3)
            self.assertEqual((status, body["queue"]["running"]), (200, True))
            t.join(10)


class FailureTests(unittest.TestCase):
    def test_failure_after_the_stream_started_is_not_reported_as_success(self):
        with running(fail="launch") as (svc, engines):
            port = ready(svc)
            status, _, events, raw = stream(port, chat_body("texto", stream=True))
            self.assertEqual(status, 200)
            self.assertNotIn(b"[DONE]", raw)
            self.assertEqual(json.loads(events[0][1])["choices"][0]["delta"]["role"], "assistant")
            last = json.loads(events[-1][1])
            self.assertEqual(last["error"]["code"], "generation_failed")
            self.assertFalse(any(json.loads(d).get("choices", [{}])[0].get("finish_reason")
                                 for _, d in events[:-1]))
            status, _, body = call(port, "GET", "/health")
            self.assertEqual((status, body["status"]), (503, "failed"))
            status, _, body = call(port, "POST", "/v1/chat/completions", chat_body())
            self.assertEqual((status, body["error"]["code"]), (503, "session_failed"))
            self.assertTrue(engines[0].closed.wait(5))
            self.assertTrue(engines[0].session is None)

    def test_fatal_failure_without_stream(self):
        with running(fail="prefill") as (svc, engines):
            port = ready(svc)
            status, _, body = call(port, "POST", "/v1/chat/completions", chat_body())
            self.assertEqual((status, body["error"]["code"]), (500, "generation_failed"))
            self.assertNotIn("injected", json.dumps(body))
            self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body())[0], 503)

    def test_memory_violation_retires_the_session(self):
        with running() as (svc, engines):
            port = ready(svc)
            self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body())[0], 200)
            engines[0].session.monitor.free_min = 100 * fakes.MIB
            self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body())[0], 500)
            self.assertEqual(call(port, "GET", "/health")[2]["status"], "failed")


class VariantTests(unittest.TestCase):
    def test_prefill_counts_over_http(self):
        for variant, kinds in (("A", ["synthetic", "real"]), ("B", ["real"])):
            with running(variant=variant) as (svc, engines):
                port = ready(svc)
                texts = ["curta", "y" * 400, "curta", "z" * 400]
                for text in texts:
                    self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body(text))[0], 200)
                got = [k for k, _ in engines[0].clock.prefills]
                self.assertEqual(got, kinds * len(texts), variant)
                self.assertEqual(call(port, "GET", "/health")[2]["variant"], variant)

    def test_public_default_is_b_without_synthetic_prefill(self):
        # B-01 adopted B for the server. Reintroducing the per-request warm in the default fails here.
        import os

        from horizon_gemma4.requests import lab_variant
        from horizon_gemma4.server import DEFAULT_VARIANT

        self.assertEqual(DEFAULT_VARIANT, "B")
        saved = os.environ.pop("HORIZON_LAB_VARIANT", None)
        try:
            variant = lab_variant(DEFAULT_VARIANT)
        finally:
            if saved is not None:
                os.environ["HORIZON_LAB_VARIANT"] = saved
        with running(variant=variant) as (svc, engines):
            port = ready(svc)
            for text in ("curta", "y" * 400):
                self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body(text))[0], 200)
            self.assertEqual([k for k, _ in engines[0].clock.prefills], ["real", "real"])

    def test_request_cannot_choose_the_variant(self):
        with running(variant="A") as (svc, engines):
            port = ready(svc)
            status, _, _ = call(port, "POST", "/v1/chat/completions", chat_body(variant="B"))
            self.assertEqual(status, 400)
            self.assertEqual(call(port, "POST", "/v1/chat/completions", chat_body(),
                                  headers={"X-Horizon-Variant": "B"})[0], 200)
            self.assertEqual([k for k, _ in engines[0].clock.prefills], ["synthetic", "real"])

    def test_telemetry_rows_carry_no_conversation_text(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "server.jsonl"
            with running(log_path=log) as (svc, _):
                port = ready(svc)
                call(port, "POST", "/v1/chat/completions", chat_body("segredo-exclusivo-123"))
            rows = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
            text = log.read_text(encoding="utf8")
            self.assertNotIn("segredo-exclusivo-123", text)
            self.assertNotIn("Horizonte", text)
            http_rows = [r for r in rows if r.get("phase") == "http_request"]
            self.assertEqual(len(http_rows), 1)
            row = http_rows[0]
            self.assertEqual((row["finish"], row["synthetic_prefills"], row["real_prefills"]), ("EOG", 1, 1))
            self.assertLessEqual(row["started_ns"], row["free_ns"])
            self.assertTrue(all(k not in row for k in ("ids", "text", "messages")))


if __name__ == "__main__":
    unittest.main()
