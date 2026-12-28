"""E0: the serve process itself. Startup, Ctrl+Break shutdown, load failure and a busy port."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"


def launch(*extra, env=None):
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0
    environment = dict(os.environ, **(env or {}))
    environment["PYTHONUNBUFFERED"] = "1"
    return subprocess.Popen([sys.executable, "-B", str(HERE / "fake_serve.py"), *extra],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags,
                            env=environment, cwd=HERE.parent)


def ready_line(proc, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        row = json.loads(line)
        if row.get("event") == "ready":
            return row
    raise AssertionError("no ready line")


def get(url, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def interrupt(proc):
    if WINDOWS:
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        proc.send_signal(signal.SIGINT)


def free(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


class ProcessTests(unittest.TestCase):
    def test_start_serve_and_stop_with_ctrl_break(self):
        proc = launch(env={"HORIZON_LAB_VARIANT": "B"})
        try:
            row = ready_line(proc)
            base = row["base_url"]
            self.assertEqual((row["model"], row["variant"]), ("gemma-4-26b-a4b-it", "B"))
            status, health = get(base.replace("/v1", "/health"))
            self.assertEqual((status, health["status"], health["variant"]), (200, "ready", "B"))
            status, body = get(base + "/chat/completions", {
                "model": "gemma-4-26b-a4b-it",
                "messages": [{"role": "user", "content": "Responda apenas com o nome do projeto"}]})
            self.assertEqual(body["choices"][0]["message"]["content"], "Horizonte")
            interrupt(proc)
            out, err = proc.communicate(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertEqual(proc.returncode, 0, err)
        text = err.decode()
        self.assertIn("Stopping", text)
        self.assertIn(f"Port {row['port']} released", text)
        self.assertNotIn("Responda apenas", text)  # no conversation text in operational logs
        self.assertTrue(free(row["port"]))

    def test_ctrl_break_while_streaming_stops_cleanly(self):
        proc = launch("--endless", "--block-s", "0.01")
        try:
            row = ready_line(proc)
            req = urllib.request.Request(row["base_url"] + "/chat/completions", data=json.dumps({
                "model": "gemma-4-26b-a4b-it", "stream": True,
                "messages": [{"role": "user", "content": "longa"}]}).encode(),
                headers={"Content-Type": "application/json"})
            r = urllib.request.urlopen(req, timeout=10)
            r.readline()
            interrupt(proc)
            rest = r.read().decode()
            out, err = proc.communicate(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertEqual(proc.returncode, 0, err)
        self.assertIn("server_shutting_down", rest)
        self.assertNotIn("[DONE]", rest)
        self.assertTrue(free(row["port"]))

    def test_load_failure_exits_nonzero_and_frees_the_port(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        proc = launch("--port", str(port), "--fail-open")
        out, err = proc.communicate(timeout=20)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("Startup failed", err.decode())
        self.assertNotIn(b'"event": "ready"', out)
        self.assertTrue(free(port))

    def test_busy_port_is_reported(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        try:
            proc = launch("--port", str(port))
            out, err = proc.communicate(timeout=20)
        finally:
            s.close()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("in use", err.decode())

    def test_network_host_is_refused(self):
        proc = launch("--host", "0.0.0.0")
        out, err = proc.communicate(timeout=20)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Network exposure is not supported", err.decode())

    def test_health_during_slow_load(self):
        proc = launch("--open-s", "1.5")
        try:
            deadline = time.time() + 10
            port = None
            while time.time() < deadline and port is None:
                # The listener is bound before loading starts; find it from the status line.
                line = proc.stderr.readline().decode()
                if "Listening on" in line:
                    port = int(line.split("Listening on ")[1].split(";")[0].rsplit(":", 1)[1].split("/")[0])
            status, body = get(f"http://127.0.0.1:{port}/health")
            self.assertEqual((status, body["status"]), (503, "loading"))
            row = ready_line(proc)
            self.assertEqual(get(row["base_url"].replace("/v1", "/health"))[0], 200)
            interrupt(proc)
            proc.communicate(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
