"""E0: request validation and response shapes of the Chat Completions subset."""

import json
import unittest

from horizon_gemma4 import openai_api as api

BASE = {"model": api.MODEL_ID, "messages": [{"role": "user", "content": "Oi"}]}


def body(**extra):
    out = dict(BASE)
    out.update(extra)
    return out


class ParseTests(unittest.TestCase):
    def rejects(self, payload, status=400, code=None, param=None):
        with self.assertRaises(api.APIError) as cm:
            api.parse_chat(payload)
        err = cm.exception
        self.assertEqual(err.status, status)
        if code:
            self.assertEqual(err.code, code)
        if param:
            self.assertEqual(err.param, param)
        return err

    def test_minimal_and_neutral_parameters(self):
        r = api.parse_chat(body(temperature=0, n=1, top_p=1, presence_penalty=0, frequency_penalty=0,
                                logprobs=False, user="ignored", seed=7, tool_choice="none", tools=[],
                                response_format={"type": "text"}, modalities=["text"], stop=None,
                                store=False, parallel_tool_calls=False, service_tier="auto"))
        self.assertEqual((r.stream, r.include_usage, r.limit), (False, False, None))
        self.assertEqual(api.parse_chat(body(temperature=0.0)).limit, None)

    def test_limits(self):
        self.assertEqual(api.parse_chat(body(max_completion_tokens=5)).limit, 5)
        self.assertEqual(api.parse_chat(body(max_tokens=6)).limit, 6)
        self.assertEqual(api.parse_chat(body(max_tokens=6, max_completion_tokens=6)).limit, 6)
        self.rejects(body(max_tokens=6, max_completion_tokens=7), code="conflicting_parameters")
        for bad in (0, -1, 1.5, "3", True):
            self.rejects(body(max_completion_tokens=bad), param="max_completion_tokens")

    def test_stream_options(self):
        r = api.parse_chat(body(stream=True, stream_options={"include_usage": True}))
        self.assertTrue(r.stream and r.include_usage)
        self.rejects(body(stream_options={"include_usage": True}), param="stream_options")
        self.rejects(body(stream=True, stream_options={"include_usage": "yes"}), param="stream_options")
        self.rejects(body(stream="true"), param="stream")

    def test_unsupported_features_are_explicit(self):
        self.rejects(body(temperature=0.7), code="unsupported_value", param="temperature")
        self.rejects(body(n=2), code="unsupported_value", param="n")
        self.rejects(body(top_p=0.9), code="unsupported_value")
        self.rejects(body(tools=[{"type": "function", "function": {"name": "f"}}]), code="unsupported_parameter")
        self.rejects(body(stop=["\n"]), code="unsupported_parameter", param="stop")
        self.rejects(body(stop="none"), code="unsupported_parameter", param="stop")
        self.rejects(body(response_format={"type": "json_object"}), code="unsupported_parameter")
        self.rejects(body(modalities=["text", "audio"]), code="unsupported_parameter")
        self.rejects(body(logprobs=True), code="unsupported_value")
        self.rejects(body(reasoning_effort="low"), code="unsupported_parameter")
        self.rejects(body(foo=1), code="unsupported_parameter", param="foo")

    def test_model_and_messages(self):
        self.rejects({"messages": BASE["messages"]}, code="missing_required_parameter")
        self.rejects(body(model="gpt-4o"), status=404, code="model_not_found")
        self.rejects(body(messages=[]), param="messages")
        self.rejects(body(messages=[{"role": "user", "content": "x", "tool_calls": [{"id": "1"}]}]),
                     code="unsupported_parameter")
        self.rejects(body(messages=[{"role": "user", "content": "x", "extra": 1}]))
        self.rejects(body(messages=[{"role": "user", "content": None}]))
        echoed = api.parse_chat(body(messages=[
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b", "refusal": None, "annotations": [], "tool_calls": None},
            {"role": "user", "content": "c"}]))
        self.assertEqual(echoed.messages[1], {"role": "assistant", "content": "b"})

    def test_resolve_limit_never_truncates(self):
        r = api.parse_chat(BASE)
        self.assertEqual(api.resolve_limit(r, 100, 32768), 32668)
        with self.assertRaises(api.APIError) as cm:
            api.resolve_limit(r, 32768, 32768)
        self.assertEqual(cm.exception.code, "context_length_exceeded")
        r = api.parse_chat(body(max_completion_tokens=32669))
        with self.assertRaises(api.APIError):
            api.resolve_limit(r, 100, 32768)
        self.assertEqual(api.resolve_limit(api.parse_chat(body(max_completion_tokens=32668)), 100, 32768), 32668)


class ShapeTests(unittest.TestCase):
    def test_completion(self):
        c = api.completion("chatcmpl-x", 5, "Horizonte", "EOG", 30, 4)
        self.assertEqual(c["object"], "chat.completion")
        self.assertEqual(c["choices"][0]["message"], {"role": "assistant", "content": "Horizonte", "refusal": None})
        self.assertEqual(c["choices"][0]["finish_reason"], "stop")
        self.assertEqual(c["usage"], {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34})
        self.assertEqual(api.completion("i", 1, "", "limit", 1, 1)["choices"][0]["finish_reason"], "length")

    def test_chunks_and_sse(self):
        row = api.chunk("chatcmpl-x", 5, {"content": "ção"}, include_usage=True)
        self.assertIsNone(row["usage"])
        self.assertIsNone(row["choices"][0]["finish_reason"])
        raw = api.sse(row)
        self.assertTrue(raw.startswith(b"data: {") and raw.endswith(b"\n\n"))
        self.assertEqual(json.loads(raw[6:]), row)
        self.assertIn("ção".encode(), raw)
        u = api.usage_chunk("chatcmpl-x", 5, 3, 2)
        self.assertEqual((u["choices"], u["usage"]["total_tokens"]), ([], 5))
        self.assertEqual(api.DONE, b"data: [DONE]\n\n")

    def test_models_and_errors(self):
        m = api.models(123)
        self.assertEqual(m["object"], "list")
        self.assertEqual(m["data"][0], {"id": api.MODEL_ID, "object": "model", "created": 123,
                                        "owned_by": api.OWNER})
        e = api.APIError(429, "full", type="server_error", code="queue_full").body()
        self.assertEqual(set(e["error"]), {"message", "type", "param", "code"})


if __name__ == "__main__":
    unittest.main()
