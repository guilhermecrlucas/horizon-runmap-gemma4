"""Run the unmodified b13077 Windows server as a local, single-slot comparator."""

import ctypes as C
import json
import socket
import subprocess
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import psutil
import pynvml as nv

from .paths import digest

LLAMA_SHA = "553194b3c8a9206aa686b2afe26b7f1ee8fe77194cd5ab6fb71888bcd37c4e09"
CUDA_SHA = "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"
CUDA_ZIP = "cudart-llama-bin-win-cuda-13.5-x64.zip"
HTTP = build_opener(ProxyHandler({}))


def extract(archive, runtime, folder):
    for path, expected in [(archive, LLAMA_SHA), (runtime or archive.with_name(CUDA_ZIP), CUDA_SHA)]:
        if digest(path) != expected:
            raise ValueError(f"SHA-256 divergente em {path.name}")
        with zipfile.ZipFile(path) as z:
            z.extractall(folder)
    return Path(folder) / "llama-server.exe"


class NonLocal:
    """WDDM counter for the external process. Never substitute the controller's DXGI readings."""

    def __init__(self, pid):
        self.api = C.WinDLL("pdh")
        self.query = C.c_void_p()
        self.counters = []
        size = C.c_uint32()
        pattern = rf"\GPU Process Memory(pid_{pid}_*)\Non Local Usage"
        self.api.PdhExpandWildCardPathW(None, pattern, None, C.byref(size), 0)
        if not size.value:
            return
        buf = C.create_unicode_buffer(size.value)
        if self.api.PdhExpandWildCardPathW(None, pattern, buf, C.byref(size), 0):
            return
        if self.api.PdhOpenQueryW(None, 0, C.byref(self.query)):
            return
        for path in buf[:].split("\0"):
            if not path:
                continue
            counter = C.c_void_p()
            if not self.api.PdhAddCounterW(self.query, path, 0, C.byref(counter)):
                self.counters.append(counter)

    def read(self):
        if not self.counters or self.api.PdhCollectQueryData(self.query):
            return "UNSUPPORTED"
        total = 0
        for counter in self.counters:
            value = (C.c_uint64 * 2)()
            if (
                self.api.PdhGetFormattedCounterValue(counter, 0x400, None, value)
                or value[0] & 0xFFFFFFFF > 1
            ):
                return "UNKNOWN"
            total += value[1]
        return total

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)


@contextmanager
def server(exe, model, config, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [
        str(exe),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        "1",
        "--no-webui",
        "--fit",
        "off",
        "--load-mode",
        "none",
        "-fa",
        "on",
        "-ngl",
        "99",
        "-c",
        "32768",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "-b",
        str(config["batch"]),
        "-ub",
        str(config["batch"]),
        "-ncmoe",
        str(config["cpu_moe"]),
        "-t",
        str(config["threads"]),
        "-tb",
        str(config["threads"]),
    ]
    with (
        log.open("xb") as sink,
        subprocess.Popen(
            args, cwd=exe.parent, stdout=sink, stderr=sink, creationflags=subprocess.CREATE_NO_WINDOW
        ) as proc,
    ):
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with HTTP.open(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"Servidor indisponível. Consulte {log}")
            counter = NonLocal(proc.pid)
            nv.nvmlInit()
            try:
                gpu = nv.nvmlDeviceGetHandleByIndex(0)
                yield lambda ids, limit=128: request(url, ids, proc.pid, counter, gpu, limit)
            finally:
                counter.close()
                nv.nvmlShutdown()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def request(url, ids, pid, counter, gpu, limit=128):
    body = json.dumps(
        dict(
            prompt=ids,
            cache_prompt=False,
            n_predict=limit,
            temperature=0,
            ignore_eos=True,
            return_tokens=True,
            stream=False,
            seed=1,
        )
    ).encode()
    req = Request(url + "/completion", body, {"Content-Type": "application/json"})
    stop = threading.Event()
    readings = []
    errors = []

    def sample():
        try:
            while not stop.is_set():
                readings.append(nv.nvmlDeviceGetMemoryInfo(gpu).free)
                stop.wait(0.02)
        except Exception as exc:
            errors.append(exc)

    before = counter.read()
    worker = threading.Thread(target=sample)
    worker.start()
    try:
        with HTTP.open(req, timeout=300) as res:
            result = json.load(res)
    finally:
        stop.set()
        worker.join()
    if errors:
        raise errors[0]
    after = counter.read()
    t = result["timings"]
    tokens = result["tokens"]
    if (
        len(tokens) != limit
        or t["predicted_n"] != limit
        or t["prompt_n"] != len(ids)
        or t.get("cache_n", 0) != 0
    ):
        raise RuntimeError(f"Pedido divergente. Esperado {len(ids)}+{limit} sem cache, recebido {t}")
    ttft = t["prompt_ms"] / 1000
    decode = t["predicted_ms"] / 1000
    return dict(
        pid=pid,
        tokens=tokens,
        ttft_s=ttft,
        decode_s=decode,
        total_s=ttft + decode,
        decode_tps=(limit - 1) / decode,
        peak_rss=psutil.Process(pid).memory_info().peak_wset,
        memory=dict(
            free_min=min(readings), samples=len(readings), nonlocal_before=before, nonlocal_after=after
        ),
        server_timings=t,
    )
