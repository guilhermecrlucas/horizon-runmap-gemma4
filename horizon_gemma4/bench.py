"""Alternate engines in balanced blocks. Rebuild every statistic from the request log."""

import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

from .composition import emit
from .corpus import read, token_digest
from .official import CUDA_SHA, LLAMA_SHA, extract, server
from .paths import BIN, CACHE, SHA, check_native, model_path, verify_model

DOMAINS = (("pt", "en"), ("code", "chat"))
LENGTHS = (125, 749, 4096, 16384, 32000)


def panel(index, warmups, repeats):
    inputs = {(r["domain"], r["n"]): r for r in read("bench")}
    for i in range(-warmups, repeats):
        for n in LENGTHS:
            for domain in DOMAINS[index]:
                row = inputs[domain, n]
                if token_digest(row["ids"]) != row["sha256"] or len(row["ids"]) != n:
                    raise ValueError("Corpus mismatch")
                yield (
                    row["ids"],
                    dict(
                        schema=1,
                        block=index,
                        domain=domain,
                        n=n,
                        iteration=i,
                        warmup=i < 0,
                        input=row["sha256"],
                        model=SHA,
                        context=32768,
                        greedy=True,
                    ),
                )


def horizon(index, warmups, repeats, output, *, jobs=None, reserve_slots=1):
    from .hardware import check
    from .ram import current

    current()
    check()
    import torch

    from .generation import generate
    from .requests import measure, warm
    from .session import Session

    manifest = check_native()
    with ExitStack() as stack, output.open("a", encoding="utf8") as log:
        session = Session(stack, 32768, True, None, reserve_slots=reserve_slots)
        host = torch.empty(512 if jobs is not None else 128, dtype=torch.long, pin_memory=True)
        for n in LENGTHS:
            warm(session, n)
        for ids, meta in (jobs if jobs is not None else panel(index, warmups, repeats)):
            limit = meta.get("limit", 128)
            session.boundary()
            with measure(session, len(ids)) as stats:
                result = generate(session.pre, ids, host[:limit])
            session.trace.mark("bench_timing", ttft_s=result["ttft_s"],
                               decode_s=result["total_s"]-result["ttft_s"],
                               total_s=result["total_s"], decode_tps=result["decode_tps"])
            if len(result["tokens"]) != limit:
                raise ValueError("Incomplete decode")
            emit(
                log,
                {
                    **meta,
                    **stats,
                    **result,
                    "engine": "horizon",
                    "pid": os.getpid(),
                    "decode_s": result["total_s"] - result["ttft_s"],
                    "manifest": manifest,
                    "commit": (BIN / "commit.txt").read_text().strip()
                    if (BIN / "commit.txt").exists()
                    else "UNKNOWN",
                },
            )


def table(output, expected):
    cells = defaultdict(list)
    seen = set()
    for line in output.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["engine"], row["domain"], row["n"], row["iteration"]
        if key in seen:
            raise ValueError(f"Duplicate request {key}")
        seen.add(key)
        if not row["warmup"]:
            cells[row["n"], row["engine"]].append(row)
    if len(cells) != 15 or any(len(rows) != 4 * expected for rows in cells.values()):
        raise ValueError("Incomplete benchmark matrix")
    lines = ["tokens engine          N   TTFT_s  decode_tok/s   total_s"]
    for (n, arm), rows in sorted(cells.items()):
        a, b, c = (mean(r[k] for r in rows) for k in ("ttft_s", "decode_tps", "total_s"))
        lines.append(f"{n:6d} {arm:14s} {len(rows):2d} {a:8.3f} {b:13.2f} {c:9.3f}")
    return "\n".join(lines)


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Choose a new output file")
    print("Warning: the optimal thread count depends on the CPU.", file=sys.stderr)
    model = model_path()
    verify_model(model)
    check_native()
    output.parent.mkdir(parents=True, exist_ok=True)
    configs = {
        "llama-prefill": dict(cpu_moe=20, batch=2048, threads=args.threads_prefill),
        "llama-decode": dict(cpu_moe=16, batch=512, threads=args.threads_decode),
    }
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        exe = extract(args.llama_zip, args.cudart_zip, tmp)
        output.touch(exist_ok=False)
        for index, order in enumerate(
            [("horizon", "llama-prefill", "llama-decode"), ("llama-decode", "llama-prefill", "horizon")]
        ):
            for arm in order:
                if arm == "horizon":
                    env = dict(os.environ, HORIZON_GGUF=str(model))
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "horizon_gemma4.bench",
                            str(index),
                            str(args.warmups),
                            str(args.repeats),
                            str(output),
                            str(args.reserve_slots),
                        ],
                        env=env,
                        check=True,
                    )
                    continue
                config = configs[arm]
                logpath = output.with_name(f"{output.stem}-{index}-{arm}.log")
                with (
                    server(exe, model, config, logpath) as send,
                    output.open("a", encoding="utf8") as log,
                ):
                    ready = None
                    for ids, meta in panel(index, args.warmups, args.repeats):
                        result = send(ids)
                        mem = result["memory"]
                        after = mem["nonlocal_after"]
                        growth = (
                            after - ready
                            if isinstance(ready, int) and isinstance(after, int)
                            else "UNKNOWN"
                        )
                        stable = (
                            (mem["free_min"] >= 300 * 2**20 and growth <= 0)
                            if isinstance(growth, int)
                            else "UNKNOWN"
                        )
                        emit(
                            log,
                            dict(
                                **meta,
                                **result,
                                engine=arm,
                                config=config,
                                llama_zip=LLAMA_SHA,
                                cudart_zip=CUDA_SHA,
                                nonlocal_from_ready=growth,
                                stable=stable,
                            ),
                        )
                        if ready is None:
                            ready = after
    summary = table(output, args.repeats)
    with output.with_suffix(".table.txt").open("x") as f:
        print(summary, file=f)
    print(summary)


if __name__ == "__main__":
    horizon(*map(int, sys.argv[1:4]), Path(sys.argv[4]),
            reserve_slots=int(sys.argv[5]) if len(sys.argv) > 5 else 1)
