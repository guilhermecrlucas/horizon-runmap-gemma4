# Local Chat Completions server · v0.2.2

`.\horizon.cmd serve` keeps one Gemma 4 session loaded and answers the text subset of OpenAI Chat Completions on loopback. Client compatibility depends on the fields sent.

~~~powershell
.\horizon.cmd serve --host 127.0.0.1 --port 8000 --context 32768 --reserve-slots 1
~~~

| | |
|---|---|
| Base URL | `http://127.0.0.1:8000/v1` |
| Model ID | `gemma-4-26b-a4b-it` |
| Decoding | Greedy, thinking off, batch 1, one request at a time |
| Dependencies | The HTTP layer uses the Python standard library. Install the runtime dependencies via `setup.cmd`. The optional Python SDK runs in a separate client environment |

`/health` answers `503` with `"status": "loading"` until the session has passed admission, then `200`. The console prints one `Ready.` line, and stdout carries a JSON ready event for scripts. **Ctrl+C** (or Ctrl+Break) stops admission, ends the running response at its next safe point, fails waiting requests with `503`, closes the CUDA session and releases the port.

## Routes

| Route | Behavior |
|---|---|
| `GET /health` | `200` with `status: ready`, variant, context, slots and queue state; `503` with an `error` object while loading, after a failure or while stopping. Reads session status without generating text. |
| `GET /v1/models` | `{"object": "list", "data": [{"id": "gemma-4-26b-a4b-it", "object": "model", "created": <GGUF mtime>, "owned_by": "horizon-local"}]}` |
| `GET /v1/models/gemma-4-26b-a4b-it` | The model object. Other IDs return `404 model_not_found`. |
| `POST /v1/chat/completions` | One greedy response per request, JSON or server-sent events. |

The router handles GET, POST, PUT, DELETE, PATCH and OPTIONS. It returns 404 for unknown paths and 405 for a handled method on the wrong known route. The HTTP layer can reject other methods before routing. Browser preflights are refused.

## Chat Completions subset

**Required:** `model` (exactly `gemma-4-26b-a4b-it`) and `messages`.

**Messages.** Send the whole history on every request; the server keeps no conversation state and never reuses KV between requests or clients. Roles: one optional `system` or `developer` message first, then `user` and `assistant`, ending with `user`. Content is a string or a list of `{"type": "text", "text": ...}` parts. Parts are joined in order, byte for byte, before the template sees them, so a list renders and tokenizes exactly like the equivalent string: no separator is added, removed or trimmed between parts (the GGUF template would otherwise trim each part on its own). Validation, including the control-sequence rule below, applies to the joined text. The GGUF's own Jinja template renders the conversation with thinking off; earlier assistant turns lose `<|channel>…<channel|>` thinking blocks, as the template specifies. Fields an SDK echoes back from an assistant message (`refusal`, `annotations`, `audio`, `function_call`, `tool_calls`) are accepted when null or empty. Content containing `<bos>`, `<|turn>` or `<turn|>` (and, outside assistant turns, `<|channel>` or `<channel|>`) is rejected, because the tokenizer would turn that text into control IDs. Look-alikes such as `<turn>` stay plain text.

**Output limit.** `max_completion_tokens`, or the legacy alias `max_tokens`; both may be sent only with equal values. Without a limit the response runs to end of generation or to the rest of the context window. Input is counted after the template. A request whose input plus limit exceeds the window is rejected with `400 context_length_exceeded`; history is never truncated.

**Streaming.** `stream: true` returns `text/event-stream`: a first chunk with `{"role": "assistant", "content": ""}`, then `delta.content` fragments as blocks of up to eight tokens are decoded (UTF-8 is held until complete), then a chunk with `finish_reason`, then `data: [DONE]`. With `stream_options: {"include_usage": true}` every chunk carries `"usage": null` and a final chunk with `"choices": []` carries the counts, before `[DONE]`. Success is signalled only after the request's memory checks. If generation fails after the stream started, the stream ends with one `data: {"error": ...}` event and no `[DONE]`.

**Accepted without effect** (greedy only): `temperature` 0, `top_p` 1, `n` 1, `presence_penalty` 0, `frequency_penalty` 0, `logprobs` false, `parallel_tool_calls` false, `store` false, `tool_choice` `"none"`/`"auto"` without tools, `tools: []`, `response_format: {"type": "text"}`, `modalities: ["text"]`, `service_tier` `"auto"`/`"default"`, `stop: null`; `user`, `seed`, `safety_identifier` and `prompt_cache_key` are ignored. Null neutral fields and null or empty unsupported options are tolerated. Nonempty stop sequences and actual tools are rejected. See [the validator](../horizon_gemma4/openai_api.py) for the full list.

**Not in this version:** sampling, `n` > 1, stop sequences, tools and function calls, images, audio, files, logprobs, JSON modes, the Responses API, embeddings, continuous batching, network exposure.

**Usage counts.** `prompt_tokens` counts every ID after the template, including `<bos>` and the turn markers. `completion_tokens` counts every generated ID, including the end-of-turn ID that stops a natural response. Neither includes the laboratory variant A's synthetic prefill or startup work. `finish_reason` is `stop` at end of generation and `length` at the limit.

## Errors

API errors use an `error` object with `message`, `type`, `param` and `code`.

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_json`, `invalid_value`, `unsupported_parameter`, `unsupported_value`, `conflicting_parameters`, `missing_required_parameter`, `context_length_exceeded` | Invalid input, rejected before any inference |
| 401 | `invalid_api_key` | `HORIZON_API_KEY` is set and the bearer token differs |
| 403 | `host_not_allowed`, `origin_not_allowed` | Non-loopback `Host`, or a cross-origin `Origin` |
| 404 | `model_not_found`, `not_found` | Unknown model or path |
| 411, 413, 415 | `length_required`, `request_too_large`, `unsupported_media_type` | No `Content-Length`, body above 4 MiB, not `application/json` |
| 429 | `queue_full` | No room in the waiting queue (default 4). Retry according to `Retry-After` |
| 500 | `generation_failed`, `request_log_failed` | The session failed, or a `--log` row could not be written; it is taken out of service |
| 503 | `model_loading`, `queue_timeout`, `session_failed`, `server_shutting_down`, `too_many_connections` | Not ready, waited longer than `--queue-timeout` (default 300 s), failed, stopping |

The waiting queue accepts `--max-queue` from 1 to 64. Set `--queue-timeout` from 1 to 3,600 seconds. Neither changes the single running request limit.

## Scheduling, cancellation and failure

One thread owns CUDA: it opens the tokenizer and the session, runs every request and closes them. HTTP threads validate, tokenize, queue FIFO and relay output; `/health` keeps answering during a response. A client that disconnects while waiting is withdrawn; during a response the owner stops at the next safe point (after the prefill returns or after a block is collected), drains pending work and completes the request's memory checks, and permits reuse only if checks pass. A streaming client that stops reading is cancelled once 4 MiB of output is pending or a write stalls for 30 s. Any exception inside a request, a memory-policy violation or a CUDA error retires the session: `/health` reports `failed`, new requests get `503`, and the server must be restarted. No other mode is tried on an uncertain state.

Every accepted request ends with exactly one outcome, counted once in `/health` under `requests` even if its client has gone: `completed`, `cancelled`, `failed`, `withdrawn` (left the queue before running) or `unavailable` (still queued when the session failed or the server stopped); `accepted` is their sum once the queue is empty and no request is running, and `queue_full` counts requests refused before acceptance. With `--log`, the request's rows are part of its result: a request succeeds only after its last row is written. If a row cannot be written (a full disk, for example), the request ends with `500 request_log_failed` before any headers, or, once a stream has started, with one `data: {"error": ...}` event and no `finish_reason` or `[DONE]`; queued requests get `503 session_failed`, the session is closed and `/health` answers `503` while the server keeps listening. Stop the listening process, fix the log destination and restart before sending another request. Nothing more is written to the broken log; the reason appears on the console. Should the owner thread itself die, waiting HTTP threads notice and end their requests with the same errors instead of waiting.

## Local request diagnostics

With a journal configured, the required `http_request` row includes `diagnostic` (schema `gemma4.diagnostic.v1`).
Without a journal the console reports the result instead. A failed generation
emits a bounded `request_failure` on the console and to a healthy journal if
configured. A broken journal is never retried. The primary error category
survives secondary monitor and reporting failures. The API has no diagnostic
fields. The session identifier is random per opening. Request identifiers
come from the server. Neither exception messages nor conversation data belong
in the diagnostic.

All `*_ns` values use the host performance counter. A socket EOF/error or a
write error, a latched signal and the owner's observation are distinct. A
disconnect observed after the snapshot is unknown. An already generated EOG
or limit wins a race with cancellation. The owner still collects every
pending block and runs memory checks. A waiting withdrawal is only a queue
event. A failure overrides a stop. Only the next request resets the decoder.

`violations` lists every failing request check. The NVML floor is inclusive
at 500 MiB. DXGI nonlocal growth is relative to the ready session. Device
allocation and free deltas are event counts. Spill is the fallback allocator's
peak in bytes since its initialization, not a delta. All three must be zero.
`indicators` separately tracks negative local headroom and nonlocal growth
against the beginning of the request. The elastic policy can respond to
pressure at a boundary. Each boundary records the limiting term, available
bytes, old and selected slots, signed physical change and any failed resize
checks. A stable boundary has no after-resize sample. The two boundaries
surround the measured interval. Missing observations are `UNKNOWN`. No
extra memory probe, prefill or GPU synchronization is required.

The console also reports `gemma4.transport.v1` for SSE. Role, first text and
end timestamps describe the HTTP handler on the server. A successful socket
write does not establish what the client displayed. Correlate by request ID
and use the owner's outcome to determine whether generation stopped.

## Local protection

The server binds only to `127.0.0.1`, `::1` or `localhost` and refuses other addresses at startup. It accepts loopback peers only, checks that `Host` names this loopback server and refuses any `Origin` other than its own loopback origin. Without `HORIZON_API_KEY`, the `Authorization` header is ignored: clients that insist on a key can send any placeholder, such as `sk-local`, and it grants nothing because there is no authentication. With a nonempty `HORIZON_API_KEY` set (16+ printable ASCII characters without spaces), `/v1/*` requires exactly `Authorization: Bearer <key>`; `/health` stays open. Operational logs include the method, a path prefix, status and timings. Keep sensitive data out of URLs. `--log` telemetry also records identifiers, outcomes, memory and diagnostic fields. Protect these files.

## Examples

Run these examples in a second PowerShell window after the server prints `Ready.`. The example sets UTF-8 for this session so accents work in both JSON and streaming responses. It uses the default loopback address with no configured key. When a key is configured, add a matching bearer header for both `/v1` calls. Never put a cloud credential in a local example.

~~~powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/v1/models"

$OutputEncoding = [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$body = '{"model":"gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Name one planet."}],"temperature":0,"max_completion_tokens":96}'
$body | curl.exe -sS "$base/v1/chat/completions" -H "Content-Type: application/json" --data-binary "@-" | ConvertFrom-Json

$stream = $body | ConvertFrom-Json
$stream | Add-Member -NotePropertyName stream -NotePropertyValue $true
$stream | Add-Member -NotePropertyName stream_options -NotePropertyValue @{include_usage=$true}
$stream | ConvertTo-Json -Depth 6 -Compress | curl.exe -sSN "$base/v1/chat/completions" -H "Content-Type: application/json" --data-binary "@-"
~~~

The JSON request body is shown separately for other clients.

~~~json
{"model":"gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Name one planet."}],"temperature":0,"max_completion_tokens":96}
~~~

For SSE add `"stream":true` and `"stream_options":{"include_usage":true}`. This abbreviated example shows selected fields with illustrative text and counts. Actual events also carry identifiers and metadata.

~~~text
data: {"choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}],"usage":null}

data: {"choices":[{"delta":{"content":"Mars"},"finish_reason":null}],"usage":null}

data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":null}

data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":2,"total_tokens":22}}

data: [DONE]
~~~

## After stopping a response

Closing the connection requests cancellation. In an earlier Open WebUI session, stopping a long prompt left the session unavailable. The cause is unknown.

Check `/health` before sending another request. If the session reports `failed`, check the console for the cause, resolve it and restart `.\horizon.cmd serve`.

## Session preparation

Both `serve` and `chat` default to variant B. Each session primes once. Each message then runs one real prefill. For diagnostics, set `HORIZON_LAB_VARIANT=A` before startup to add a synthetic prefill before each message. Leave the variable unset for normal use. Engine TTFT starts just before the real prefill and excludes startup, queueing and any diagnostic warmup. The [startup prime](TECHNICAL.md#opening-a-session) and memory checks apply to both paths.

## Native compatibility workspace

During the existing startup prime, the server prepares one reusable block in
the preallocated native workspace pool. At the default context the 32,000-token fused path by itself
does not exercise the unfused intermediates used by native prompts through
2,048 tokens. The ready record reports the requested block size as
`compat_workspace_bytes`. The block must be inside the existing arena. The
startup check does not add a prefill, write the workspace, grow the expert
bank or change request-time memory limits. It is a shape-based provision,
not a guarantee against fragmentation.

The optional torch_reserved_delta_bytes and torch_allocated_delta_bytes
fields in diagnostic memory use the same two allocator observations as the
event counters. These deltas measure allocator accounting, not physical
VRAM. Missing observations are UNKNOWN. A nonzero device allocation or free
count still retires the session even when a cancellation was signaled.
