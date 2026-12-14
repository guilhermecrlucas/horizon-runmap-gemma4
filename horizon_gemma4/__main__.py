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
    verify_model,
)


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("Use um número positivo")
    return n


def parser():
    p = argparse.ArgumentParser(prog="python -m horizon_gemma4", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    download = sub.add_parser("fetch", help="Baixa ou verifica o GGUF fixado")
    chat = sub.add_parser(
        "chat",
        help="Geração greedy em blocos",
        description="Greedy desde o primeiro token. O prefill nativo fixa argmax no primeiro token. Sem amostragem.",
    )
    chat.add_argument("prompt", nargs="?", help="Texto ou entrada padrão")
    chat.add_argument("--max-tokens", type=positive, default=128)
    chat.add_argument("--context", choices=CONTEXTS, type=int, default=32768)
    test = sub.add_parser("selftest", help="Verifica IDs, logits e primeiro token")
    mode = test.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    bench = sub.add_parser("bench", help="Compara com llama.cpp b13077")
    bench.add_argument("--preview", action="store_true", help="Matriz fixa espelhada e partidas a frio")
    bench.add_argument("--llama-zip", type=Path, required=True)
    bench.add_argument(
        "--cudart-zip",
        type=Path,
        help="ZIP CUDA 13.5 da mesma release, por padrão ao lado do ZIP principal",
    )
    bench.add_argument("--threads-prefill", type=positive, default=20)
    bench.add_argument("--threads-decode", type=positive, default=28)
    bench.add_argument("--warmups", type=positive)
    bench.add_argument("--repeats", type=positive)
    bench.add_argument("--output", type=Path, default=Path("outputs/bench.jsonl"))
    for command in (download, chat, test, bench):
        command.add_argument("--gguf", type=Path, help="Usa um GGUF local verificado")
    for command in (chat, test):
        command.add_argument("--log", type=Path, help="Novo arquivo JSONL de telemetria")
    return p


def validate(n, limit, context):
    if n + limit > context:
        raise ValueError(f"Entrada ({n}) + saída ({limit}) excede o contexto C={context}.")


def main():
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
                    or args.threads_decode != 28):
                raise ValueError("--preview usa perfis e contagens fixos")
            from .preview import run
        else:
            args.warmups = args.warmups or 1
            args.repeats = args.repeats or 2
            from .bench import run

        return run(args)
    from .hardware import check

    check()
    manifest = check_native()
    model = model_path()
    verify_model(model)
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

            print(f"commit={commit} manifesto={manifest}", flush=True)
            run(model, args.full, log)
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
            raise ValueError("Informe o texto de entrada.")
        t = Tokenizer(model)
        ids = t.chat(prompt)
        validate(len(ids), args.max_tokens, args.context)
        from .requests import chat
        from .session import Session

        session = Session(stack, args.context, False, log)
        result = chat(session, ids, args.max_tokens, t)
        emit(log, dict(phase="request", **result))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, MemoryError, RuntimeError) as exc:
        sys.exit(f"Erro: {exc}")
