"""E0: the official `openai` Python SDK against the local server with the CPU fake engine.

Runs in its own environment that has `openai` and not the product dependencies:

    <sdk-python> -I -B tests/sdk/test_openai_sdk.py

HORIZON_SERVER_PYTHON names the product's Python, which starts tests/fake_serve.py.
HORIZON_SDK_REPORT optionally names a new JSON file for what the SDK accepted.
No request may leave loopback; credentials and proxies from the environment are ignored.
"""

import json
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parent.parent
for name in list(os.environ):
    if name.upper().startswith("OPENAI_") or name.upper() in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        del os.environ[name]
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"

_connect = socket.socket.connect


def loopback_only(sock, address):
    host = address[0] if isinstance(address, tuple) else address
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise AssertionError(f"Blocked a non-loopback connection to {host!r}")
    return _connect(sock, address)


socket.socket.connect = loopback_only

import httpx2  # noqa: E402
import openai  # noqa: E402

MODEL = "gemma-4-26b-a4b-it"
QUESTION = "Meu projeto se chama Horizonte. Responda apenas com o nome do projeto."
REPORT = {"openai": openai.__version__, "httpx2": httpx2.__version__, "python": sys.version, "checks": {}}


def setUpModule():
    global SERVER, CLIENT, BASE
    python = os.environ["HORIZON_SERVER_PYTHON"]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("OPENAI_")}
    SERVER = subprocess.Popen([python, "-B", str(TREE / "tests" / "fake_serve.py"), "--port", "0"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=TREE, env=env,
                              creationflags=flags)
    row = json.loads(SERVER.stdout.readline())
    assert row["event"] == "ready"
    BASE = row["base_url"]
    assert BASE.startswith("http://127.0.0.1:") and BASE.endswith("/v1")
    CLIENT = openai.OpenAI(base_url=BASE, api_key="sk-local-dummy", organization=None, project=None,
                           max_retries=0, timeout=20.0,
                           http_client=httpx2.Client(trust_env=False, timeout=20.0))
    REPORT["base_url"] = BASE


def tearDownModule():
    import signal

    CLIENT.close()
    if os.name == "nt":
        SERVER.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        SERVER.send_signal(signal.SIGINT)
    try:
        SERVER.wait(20)
    finally:
        if SERVER.poll() is None:
            SERVER.kill()
    REPORT["server_exit"] = SERVER.returncode
    out = os.environ.get("HORIZON_SDK_REPORT")
    if out:
        with open(out, "x", encoding="utf8") as f:
            json.dump(REPORT, f, ensure_ascii=False, indent=2)


class SDKTests(unittest.TestCase):
    def test_models_list(self):
        models = CLIENT.models.list()
        ids = [m.id for m in models.data]
        self.assertEqual(ids, [MODEL])
        self.assertEqual(models.data[0].object, "model")
        REPORT["checks"]["models.list"] = {"ids": ids, "owned_by": models.data[0].owned_by}

    def test_completion_stream_and_two_turns(self):
        raw = CLIENT.chat.completions.with_raw_response.create(
            model=MODEL, messages=[{"role": "user", "content": QUESTION}], temperature=0)
        whole = raw.parse()
        self.assertEqual(raw.headers["x-request-id"], whole.id)
        self.assertEqual(whole.choices[0].message.content, "Horizonte")
        self.assertEqual(whole.choices[0].finish_reason, "stop")
        self.assertGreater(whole.usage.prompt_tokens, 0)

        chunks = list(CLIENT.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": QUESTION}], temperature=0, stream=True,
            stream_options={"include_usage": True}))
        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        self.assertEqual(text, whole.choices[0].message.content)
        self.assertEqual(chunks[0].choices[0].delta.role, "assistant")
        self.assertEqual(chunks[-1].choices, [])
        self.assertEqual(chunks[-1].usage.completion_tokens, whole.usage.completion_tokens)
        finish = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
        self.assertEqual(finish, ["stop"])

        # The client resends the assistant message exactly as the SDK parsed it.
        echoed = whole.choices[0].message.model_dump()
        second = CLIENT.chat.completions.create(model=MODEL, messages=[
            {"role": "user", "content": QUESTION}, echoed, {"role": "user", "content": "Repita."}])
        self.assertEqual(second.object, "chat.completion")
        self.assertGreater(second.usage.prompt_tokens, whole.usage.prompt_tokens)
        REPORT["checks"]["chat.completions"] = {
            "json_text": whole.choices[0].message.content, "stream_text": text,
            "stream_chunks": len(chunks), "usage": whole.usage.model_dump(),
            "echoed_fields": sorted(echoed), "second_turn_prompt_tokens": second.usage.prompt_tokens}

    def test_limits_and_errors_surface_as_sdk_exceptions(self):
        one = CLIENT.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "x"}],
                                             max_completion_tokens=1)
        self.assertEqual((one.choices[0].finish_reason, one.usage.completion_tokens), ("length", 1))
        legacy = CLIENT.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "x"}],
                                                max_tokens=2)
        self.assertEqual(legacy.usage.completion_tokens, 2)
        with self.assertRaises(openai.BadRequestError) as cm:
            CLIENT.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "x"}],
                                           temperature=0.7)
        self.assertEqual(cm.exception.code, "unsupported_value")
        with self.assertRaises(openai.NotFoundError):
            CLIENT.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "x"}])
        with self.assertRaises(openai.BadRequestError):
            CLIENT.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "x"}],
                                           tools=[{"type": "function", "function": {"name": "f"}}])
        REPORT["checks"]["errors"] = {"temperature_0.7": "BadRequestError/unsupported_value",
                                      "unknown_model": "NotFoundError", "tools": "BadRequestError",
                                      "max_completion_tokens=1": "length", "max_tokens alias": "accepted"}

    def test_remote_destinations_are_blocked(self):
        # The guard refuses before any packet leaves; the with block closes the socket.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            with self.assertRaises(AssertionError) as cm:
                sock.connect(("192.0.2.1", 80))
        self.assertIn("Blocked a non-loopback connection to '192.0.2.1'", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
