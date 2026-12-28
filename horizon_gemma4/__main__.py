"""Horizon RunMap for Gemma 4 26B-A4B. Windows technical preview."""

import argparse
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from .paths import (
    BIN,
    CACHE,
    CONTEXTS,
    SHA,
    check_native,
    fetch,
    model_path,
)


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive number")
    return n


def parser():
    p = argparse.ArgumentParser(prog="python -m horizon_gemma4", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    download = sub.add_parser("fetch", help="Download or verify the pinned GGUF")
    chat = sub.add_parser(
        "chat",
        help="Stream greedy output in blocks",
        description="Use greedy decoding from the first token. Native prefill selects the first token by argmax. No sampling.",
    )
    chat.add_argument("prompt", nargs="?", help="Prompt text or standard input")
    chat.add_argument("--max-tokens", type=positive, default=128)
    chat.add_argument("--context", choices=CONTEXTS, type=int, default=32768)
    test = sub.add_parser("selftest", help="Check token IDs, logits and the first token")
    mode = test.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    bench = sub.add_parser("bench", help="Compare against llama.cpp b13077")
    bench.add_argument("--preview", action="store_true", help="Run the fixed benchmark matrix in both orders and measure cold starts")
    bench.add_argument("--llama-zip", type=Path, required=True)
    bench.add_argument(
        "--cudart-zip",
        type=Path,
        help="CUDA 13.5 ZIP from the same release (default: next to the main ZIP)",
    )
    bench.add_argument("--threads-prefill", type=positive, default=20)
    bench.add_argument("--threads-decode", type=positive, default=28)
    bench.add_argument("--warmups", type=positive)
    bench.add_argument("--repeats", type=positive)
    bench.add_argument("--output", type=Path, default=Path("outputs/bench.jsonl"))
    serve = sub.add_parser(
        "serve",
        help="Keep the model loaded behind a local OpenAI-compatible API",
        description="Serve the text subset of OpenAI Chat Completions on loopback, one greedy request at a time. "
        "Set HORIZON_API_KEY to require a local bearer key.",
    )
    serve.add_argument("--host", default="127.0.0.1", help="127.0.0.1 (default), ::1 or localhost")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--context", choices=CONTEXTS, type=int, default=32768)
    serve.add_argument("--max-queue", type=positive, default=4, help="Waiting requests besides the running one")
    serve.add_argument("--queue-timeout", type=positive, default=300, help="Seconds a request may wait")
    for command in (download, chat, test, bench, serve):
        command.add_argument("--gguf", type=Path, help="Use a verified local GGUF")
    for command in (chat, test, bench, serve):
        command.add_argument(
            "--reserve-slots", type=int, choices=range(47), default=1, metavar="N",
            help="Leave N extra expert slots per layer free in automatic mode (0–46, default 1).",
        )
    for command in (chat, test, serve):
        command.add_argument("--log", type=Path, help="New JSONL telemetry file")
    return p


def validate(n, limit, context):
    if n + limit > context:
        raise ValueError(f"Input ({n}) + output ({limit}) exceeds the context window C={context}.")


def main():
    from .ram import current

    trace = current()
    sys.stdout.reconfigure(encoding="utf-8")
    args = parser().parse_args()
    if args.command == "fetch":
        return fetch(args.gguf)
    if args.gguf:
        os.environ["HORIZON_GGUF"] = str(args.gguf.resolve())
    CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_CACHE_PATH"] = str(CACHE / "cuda")
    (CACHE / "cuda").mkdir(exist_ok=True)
    if args.command == "bench":
        if args.preview:
            if (args.warmups or args.repeats or args.threads_prefill != 20
                    or args.threads_decode != 28 or args.reserve_slots != 1):
                raise ValueError("--preview uses fixed profiles, run counts and --reserve-slots 1")
            from .preview import run
        else:
            args.warmups = args.warmups or 1
            args.repeats = args.repeats or 2
            from .bench import run

        return run(args)
    if args.command == "serve":
        from .server import serve

        sys.exit(serve(args))
    from .hardware import check

    check()
    manifest = check_native()
    model = model_path()
    trace.mark("dependencies_initialized")
    commit = (BIN / "commit.txt").read_text().strip() if (BIN / "commit.txt").exists() else "UNKNOWN"
    from .composition import emit

    with ExitStack() as stack:
        log = stack.enter_context(args.log.open("x", encoding="utf8")) if args.log else None
        emit(
            log,
            dict(
                schema=1,
                phase="identity",
                commit=commit,
                manifest=manifest,
                model=SHA,
                command=args.command,
            ),
        )
        if args.command == "selftest":
            from .selftest import run

            print(f"commit={commit} manifest={manifest}", flush=True)
            run(model, args.full, log, reserve_slots=args.reserve_slots)
            emit(
                log,
                dict(
                    phase="qualified",
                    mode="full" if args.full else "quick",
                    commit=commit,
                    manifest=manifest,
                ),
            )
            return
        from .text import Tokenizer

        prompt = args.prompt if args.prompt is not None else sys.stdin.read()
        if not prompt.strip():
            raise ValueError("Provide a prompt.")
        t = Tokenizer(model)
        trace.mark("tokenizer_ready")
        ids = t.chat(prompt)
        validate(len(ids), args.max_tokens, args.context)
        from .requests import chat, lab_variant
        from .session import Session

        variant = lab_variant()
        decode = t.stream()
        del t
        trace.mark("encoder_released")
        session = Session(stack, args.context, False, log, reserve_slots=args.reserve_slots)
        result = chat(session, ids, args.max_tokens, decode, variant=variant)
        emit(log, dict(phase="request", **result))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, MemoryError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")
