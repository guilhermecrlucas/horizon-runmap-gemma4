"""Fixed, paired public benchmark. Only child processes perform inference."""

import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import psutil
import pynvml as nv

from .bench import DOMAINS, LENGTHS, horizon
from .composition import emit
from .corpus import read, token_digest
from .official import CUDA_SHA, LLAMA_SHA, extract, server
from .paths import BIN, CACHE, DATA, ROOT, SHA, check_native, digest, model_path, verify_model

CONFIGS = {
    "llama-prefill": dict(cpu_moe=20, batch=2048, threads=20),
    "llama-decode": dict(cpu_moe=16, batch=512, threads=28),
}
ARMS = ("horizon", *CONFIGS)
CELLS = [(n, 128) for n in LENGTHS] + [(4096, 512), (32000, 512)]
COLD_PROMPT = "What is 2 + 2? Reply with a single digit."


def variants():
    """Keep the question and template. Rotate the supplied record stream."""
    source = {}
    for row in read("bench"):
        ids = row["ids"]
        if token_digest(ids) != row["sha256"] or len(ids) != row["n"]:
            raise ValueError("Invalid input")
        start = next(i + 2 for i in range(len(ids)) if ids[i:i + 2] == [107, 107])
        body = ids[start:-9]
        for i in range(3):
            cut = len(body) * i // 3
            # Prefer a line boundary without collapsing short inputs into duplicates.
            for j in range(cut, cut + len(body) // 4):
                if i and body[j] in (107, 108):
                    cut = j + 1
                    break
            key = row["domain"], row["n"], i
            source[key] = ids[:start] + body[cut:] + body[:cut] + ids[-9:]
    if len({token_digest(ids) for ids in source.values()}) != 60:
        raise ValueError("Duplicate or missing variants")
    return source


def panel(block):
    source = variants()
    domains = sum(DOMAINS, ())
    # One warmup per cell in each fresh process, then 5+5 or 3+2 observations.
    for offset in range(-1, 5):
        for n, limit in CELLS:
            first, stop = ((0, 5), (5, 10))[block] if limit == 128 else ((0, 3), (3, 5))[block]
            if first + offset >= stop:
                continue
            i = first + offset if offset >= 0 else 10 + block
            domain = domains[i % len(domains)]
            ids = source[domain, n, i // len(domains)]
            yield ids, dict(
                schema=2, phase="request", block=block, domain=domain, n=n, limit=limit,
                iteration=i, warmup=offset < 0, input=token_digest(ids), model=SHA,
                context=32768, greedy=True, ignore_eos=True,
            )


def environment(exe):
    import winreg

    def registry(key, field):
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return winreg.QueryValueEx(k, field)[0]

    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        board = dict(name=nv.nvmlDeviceGetName(gpu), driver=nv.nvmlSystemGetDriverVersion(),
                     bytes=nv.nvmlDeviceGetMemoryInfo(gpu).total)
    finally:
        nv.nvmlShutdown()
    return dict(
        schema=2, phase="environment", utc=datetime.now(timezone.utc).isoformat(),
        gpu=board, cpu=registry(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString").strip(),
        cores=psutil.cpu_count(logical=False), threads=psutil.cpu_count(), ram=psutil.virtual_memory().total,
        windows=platform.version(), ubr=registry(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "UBR"),
        edition=platform.win32_edition(), python=platform.python_version(),
        packages={pkg: version(pkg) for pkg in ("torch", "numpy", "gguf", "psutil", "nvidia-ml-py")},
        commit=(BIN / "commit.txt").read_text().strip(), manifest=check_native(),
        binaries={p.relative_to(BIN).as_posix(): digest(p) for p in sorted(BIN.rglob("*.dll"))},
        comparator={p.name: digest(p) for p in sorted(exe.parent.iterdir())
                    if p.suffix.lower() in (".exe", ".dll")},
        llama="b13077", llama_zip=LLAMA_SHA, cudart_zip=CUDA_SHA, model=SHA,
        corpus=digest(DATA / "bench.json.gz"), lock=digest(ROOT / "requirements.lock"),
        archive=(BIN / "archive.sha256").read_text().strip() if (BIN / "archive.sha256").is_file() else "UNKNOWN",
        configs=CONFIGS, sampling="UNSUPPORTED", file_cache="UNKNOWN",
    )


def cold(index, folder, env):
    path = folder / f"cold-{index}.jsonl"
    cmd = [sys.executable, "-m", "horizon_gemma4", "chat", COLD_PROMPT,
           "--max-tokens", "1", "--log", str(path)]
    start = time.perf_counter()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, env=env) as child:
        first = child.stdout.read(1)
        elapsed = time.perf_counter() - start
        child.communicate(timeout=120)
        if child.returncode or first in (b"", b"\r", b"\n"):
            raise RuntimeError("Cold run did not emit a visible first token")
    row = json.loads(path.read_bytes().splitlines()[-1])
    if row["phase"] != "request" or row["tokens"] != 1:
        raise ValueError("Invalid cold run")
    return dict(schema=2, phase="cold", iteration=index, prompt=COLD_PROMPT,
                first_byte=first.hex(), process_to_first_s=elapsed, **{
                    k: row[k] for k in ("n", "slots", "peak_rss", "ttft_s", "within_budget")})


def load_seconds(log):
    stamps = {}
    for line in log.read_text(encoding="utf8", errors="replace").splitlines():
        for marker in ("loading model '", "model loaded"):
            if marker in line:
                match = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", line)
                if match:
                    minutes, seconds, ms, us = map(int, match.groups())
                    stamps[marker] = 60 * minutes + seconds + ms / 1000 + us / 1e6
    return stamps["model loaded"] - stamps["loading model '"] if len(stamps) == 2 else "UNKNOWN"


def run(args):
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    model = model_path()
    verify_model(model)
    env = dict(os.environ, HORIZON_GGUF=str(model))
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp, output.open("x", encoding="utf8") as log:
        folder = Path(tmp)
        exe = extract(args.llama_zip, args.cudart_zip, tmp)
        emit(log, environment(exe))
        for block, order in enumerate((ARMS, ARMS[::-1])):
            for arm in order:
                print(block, arm, flush=True)
                if arm == "horizon":
                    subprocess.run([sys.executable, "-m", "horizon_gemma4.preview",
                                    str(block), str(output)], env=env, check=True)
                    log.seek(0, 2)
                    continue
                config = CONFIGS[arm]
                path = output.with_name(f"{output.stem}-{block}-{arm}.log")
                start = time.perf_counter()
                with server(exe, model, config, path) as send:
                    ready_s = time.perf_counter() - start
                    ready = None
                    for ids, meta in panel(block):
                        result = send(ids, meta["limit"])
                        mem = result["memory"]
                        after = mem["nonlocal_after"]
                        growth = after - ready if isinstance(ready, int) and isinstance(after, int) else "UNKNOWN"
                        if ready is None:
                            ready = after
                        emit(log, dict(**meta, **result, engine=arm, config=config,
                                       nonlocal_from_ready=growth))
                emit(log, dict(schema=2, phase="load", engine=arm, block=block,
                               load_s=load_seconds(path), process_to_health_s=ready_s))
        for i in range(3):
            print("cold", i, flush=True)
            emit(log, cold(i, folder, env))


if __name__ == "__main__":
    horizon(int(sys.argv[1]), 1, 5, Path(sys.argv[2]), jobs=panel(int(sys.argv[1])))
