"""The text subset of OpenAI Chat Completions served by `python -m horizon_gemma4 serve`.

Pure functions: request validation and response shapes. No I/O, no model access.
"""

import json
import time
import uuid
from dataclasses import dataclass

MODEL_ID = "gemma-4-26b-a4b-it"
OWNER = "horizon-local"

# Accepted only with the neutral value of greedy decoding. Anything else is an
# explicit error instead of a silently ignored setting.
NEUTRAL = {
    "temperature": (0,),
    "top_p": (1,),
    "n": (1,),
    "presence_penalty": (0,),
    "frequency_penalty": (0,),
    "logprobs": (False,),
    "parallel_tool_calls": (False,),
    "store": (False,),
}
# Accepted when null, absent or (for lists) empty.
UNSUPPORTED = (
    "tools", "tool_choice", "functions", "function_call", "logit_bias", "top_logprobs",
    "stop", "audio", "prediction", "reasoning_effort", "web_search_options", "metadata",
    "service_tier", "verbosity", "modalities", "response_format",
)
# Accepted and without effect on a greedy local server.
IGNORED = ("user", "seed", "safety_identifier", "prompt_cache_key")
FIELDS = {"model", "messages", "stream", "stream_options", "max_completion_tokens", "max_tokens",
          *NEUTRAL, *UNSUPPORTED, *IGNORED}
# Fields a client may echo back from an earlier assistant message.
ECHO = {"refusal", "annotations", "audio", "function_call", "tool_calls", "name"}


class APIError(Exception):
    def __init__(self, status, message, *, type="invalid_request_error", param=None, code=None,
                 headers=()):
        super().__init__(message)
        self.status, self.message, self.type, self.param, self.code = status, message, type, param, code
        self.headers = tuple(headers)

    def body(self):
        return {"error": {"message": self.message, "type": self.type, "param": self.param,
                          "code": self.code}}


def invalid(message, param=None, code="invalid_value"):
    return APIError(400, message, param=param, code=code)


@dataclass(frozen=True)
class ChatRequest:
    messages: tuple
    stream: bool
    include_usage: bool
    limit: int | None


def _number(value):
    return type(value) in (int, float)


def _neutral(key, value):
    if key in ("logprobs", "parallel_tool_calls", "store"):
        return type(value) is bool and value in NEUTRAL[key]
    if key == "n":
        return type(value) is int and value == 1
    return _number(value) and value in NEUTRAL[key]


# Non-null values that still request nothing this server lacks.
HARMLESS = {
    "tool_choice": ("none", "auto"),
    "service_tier": ("auto", "default"),
    "response_format": ({"type": "text"},),
    "modalities": (["text"],),
}


def _empty(value, key=None):
    if value is None or (isinstance(value, (list, dict)) and not value):
        return True
    return value in HARMLESS.get(key, ())


def _messages(raw):
    if not isinstance(raw, list) or not raw:
        raise invalid("messages must be a nonempty array.", "messages")
    out = []
    for i, message in enumerate(raw):
        where = f"messages[{i}]"
        if not isinstance(message, dict):
            raise invalid("Each message must be an object.", where)
        extra = set(message) - {"role", "content"} - ECHO
        if extra:
            raise invalid(f"Unsupported message field {sorted(extra)[0]!r}.", where)
        for key in sorted(ECHO & set(message)):
            if not _empty(message[key]):
                raise invalid(f"Message field {key!r} is not supported by this server.", f"{where}.{key}",
                              "unsupported_parameter")
        if message.get("content") is None:
            raise invalid("Message content is required.", f"{where}.content")
        out.append({"role": message.get("role"), "content": message["content"]})
    return tuple(out)


def parse_chat(body):
    """Validate one decoded JSON body. Role and template rules are checked by text.validate_messages."""
    if not isinstance(body, dict):
        raise invalid("The request body must be a JSON object.")
    extra = set(body) - FIELDS
    if extra:
        key = sorted(extra)[0]
        raise invalid(f"Unsupported parameter {key!r}.", key, "unsupported_parameter")
    if "model" not in body:
        raise invalid("model is required.", "model", "missing_required_parameter")
    if body["model"] != MODEL_ID:
        raise APIError(404, f"The model {str(body['model'])[:64]!r} does not exist. Use {MODEL_ID!r}.",
                       param="model", code="model_not_found")
    for key in NEUTRAL:
        if key in body and body[key] is not None and not _neutral(key, body[key]):
            raise invalid(
                f"{key}={body[key]!r} is not supported. This server decodes greedily "
                f"and accepts only {NEUTRAL[key][0]!r}.", key, "unsupported_value")
    for key in UNSUPPORTED:
        if key in body and not _empty(body[key], key):
            raise invalid(f"{key} is not supported by this server.", key, "unsupported_parameter")
    stream = body.get("stream", False)
    if stream is None:
        stream = False
    if type(stream) is not bool:
        raise invalid("stream must be a boolean.", "stream")
    options = body.get("stream_options")
    include_usage = False
    if options is not None:
        if not stream:
            raise invalid("stream_options requires stream=true.", "stream_options")
        if not isinstance(options, dict) or set(options) - {"include_usage", "include_obfuscation"}:
            raise invalid("stream_options accepts include_usage.", "stream_options")
        include_usage = options.get("include_usage", False)
        if type(include_usage) is not bool or options.get("include_obfuscation") not in (None, False):
            raise invalid("stream_options.include_usage must be a boolean.", "stream_options")
    limits = {k: body[k] for k in ("max_completion_tokens", "max_tokens") if body.get(k) is not None}
    for key, value in limits.items():
        if type(value) is not int or value < 1:
            raise invalid(f"{key} must be a positive integer.", key)
    if len(set(limits.values())) > 1:
        raise invalid("max_completion_tokens and max_tokens disagree.", "max_tokens", "conflicting_parameters")
    limit = next(iter(limits.values()), None)
    return ChatRequest(_messages(body.get("messages")), stream, include_usage, limit)


def resolve_limit(request, prompt_tokens, context):
    """Output budget after the template. Never truncates history."""
    room = context - prompt_tokens
    if room < 1:
        raise invalid(
            f"The conversation uses {prompt_tokens} tokens after the template, leaving no room "
            f"in the context window of {context}.", "messages", "context_length_exceeded")
    if request.limit is None:
        return room
    if request.limit > room:
        raise invalid(
            f"{prompt_tokens} input tokens plus max_completion_tokens={request.limit} exceed the "
            f"context window of {context}. At most {room} output tokens fit.",
            "max_completion_tokens", "context_length_exceeded")
    return request.limit


FINISH = {"EOG": "stop", "limit": "length"}


def new_id():
    return "chatcmpl-" + uuid.uuid4().hex


def usage(prompt_tokens, completion_tokens):
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens}


def completion(cid, created, text, finish, prompt_tokens, completion_tokens):
    return {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text, "refusal": None},
            "logprobs": None,
            "finish_reason": FINISH[finish],
        }],
        "usage": usage(prompt_tokens, completion_tokens),
    }


def chunk(cid, created, delta, finish=None, include_usage=False):
    row = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": delta, "logprobs": None,
                     "finish_reason": FINISH[finish] if finish else None}],
    }
    if include_usage:
        row["usage"] = None
    return row


def usage_chunk(cid, created, prompt_tokens, completion_tokens):
    return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
            "choices": [], "usage": usage(prompt_tokens, completion_tokens)}


def sse(value):
    return b"data: " + json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"


def models(created):
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": created,
                                        "owned_by": OWNER}]}


def model(created):
    return models(created)["data"][0]


def now():
    return int(time.time())
