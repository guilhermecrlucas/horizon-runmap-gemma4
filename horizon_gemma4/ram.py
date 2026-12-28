"""Optional JSONL sidecar. Bytes are process, system, allocator or transfer observations."""

import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

UNKNOWN = "UNKNOWN"
LIMIT = 256 << 20
_current = None


def mapped_pages(array):
    """Count intersecting resident bytes in this range, without touching the pages."""
    if os.name != "nt":
        return "UNSUPPORTED"
    import ctypes as C
    import mmap

    import numpy as np

    query = C.WinDLL("psapi").QueryWorkingSetEx
    query.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32]
    query.restype = C.c_int
    page = mmap.PAGESIZE
    lo = array.ctypes.data
    hi = lo + array.nbytes
    # PSAPI_WORKING_SET_EX_INFORMATION = VA followed by a pointer-sized bitfield.
    table = np.empty((16384, 2), dtype=np.uintp)
    valid = 0
    for start in range(lo - lo % page, hi, page * len(table)):
        addresses = np.arange(start, min(hi, start + page * len(table)), page, dtype=np.uintp)
        chunk = table[: len(addresses)]
        chunk[:, 0] = addresses
        if not query(-1, chunk.ctypes.data, chunk.nbytes):
            return UNKNOWN
        bits = chunk[:, 1] & 1
        overlap = np.minimum(hi, addresses + page) - np.maximum(lo, addresses)
        valid += int(np.dot(bits, overlap))
    return valid


def current():
    global _current
    if _current is None:
        mode = os.environ.get("HORIZON_RAM_MODE", "D")
        if mode not in ("B", "C", "D"):
            raise ValueError("Expected HORIZON_RAM_MODE=B, C or D")
        _current = Trace(os.environ.get("HORIZON_RAM_LOG"), mode)
        _current.mark("process_entry")
    return _current


class Trace:
    def __init__(self, path, mode):
        self.mode = mode
        self.start = time.perf_counter()
        self.path = Path(str(path).replace("{pid}", str(os.getpid()))) if path else None
        if self.path:
            self.path.touch(exist_ok=False)
        self.lock = threading.Lock()
        self.monitor = None
        self.tokenizer_bytes = 0
        self.reset()

    def reset(self):
        self.bank = self.source = None
        self.live = self.peak = self.h2d = self.cache_upload = 0
        self.useful = self.expert_bytes = self.dense_bytes = self.requests = 0
        self.torch_requested = UNKNOWN
        self.operation = "startup"
        self.session_start = time.perf_counter()

    @contextmanager
    def scratch(self, size):
        if size < 0 or self.live + size > LIMIT:
            raise MemoryError("Load scratch budget exceeded")
        self.live += size
        self.peak = max(self.peak, self.live)
        try:
            yield
        finally:
            self.live -= size

    def mark(self, phase, **fields):
        if not self.path:
            return
        import psutil

        with self.lock:
            now = time.perf_counter()
            mem = psutil.Process().memory_info()
            values = dict.fromkeys(
                ("nvml_free", "local_budget", "local_usage", "nonlocal_budget", "nonlocal_usage"),
                UNKNOWN,
            )
            if self.monitor:
                values.update(self.monitor.read())
            cuda = getattr(sys.modules.get("torch"), "cuda", None)
            pin = active = allocated = reserved = UNKNOWN
            if cuda and cuda.is_initialized():
                allocated, reserved = cuda.memory_allocated(), cuda.memory_reserved()
                stats = cuda.memory.host_memory_stats()
                pin = stats.get("allocated_bytes.current", UNKNOWN)
                active = stats.get("active_bytes.current", UNKNOWN)
            bank = self.bank
            mapped = bank.reserved if bank else 0
            useful = bank.useful if bank else 0
            known = mapped + pin if isinstance(pin, int) else UNKNOWN
            requested = (
                mapped + self.torch_requested if isinstance(self.torch_requested, int) else UNKNOWN
            )
            row = dict(
                schema="gemma4.ram.v1",
                pid=os.getpid(),
                phase=phase,
                mode=self.mode,
                elapsed_s=now - self.start,
                session_s=now - self.session_start,
                operation=self.operation,
                working_set=mem.rss,
                peak_working_set=getattr(mem, "peak_wset", UNKNOWN),
                private_commit=getattr(mem, "private", UNKNOWN),
                available_ram=psutil.virtual_memory().available,
                torch_vram_allocated=allocated,
                torch_vram_reserved=reserved,
                torch_pin_reserved=pin,
                torch_pin_active=active,
                torch_session_pin_requested=self.torch_requested,
                mapped_pin_requested=mapped,
                mapped_weight_bytes=useful if mapped else 0,
                known_session_pin_requested=requested,
                pin_outside_session_requests=(
                    known - requested
                    if isinstance(known, int) and isinstance(requested, int)
                    else UNKNOWN
                ),
                mapped_alignment=bank.padding if bank else 0,
                known_pin_reserved=known,
                driver_pin_overhead=UNKNOWN,
                process_pin_total=UNKNOWN,
                weight_bytes=self.useful,
                experts_loaded=self.expert_bytes,
                dense_loaded=self.dense_bytes,
                gguf_stream_bytes=self.source.position if self.source else 0,
                gguf_tokenizer_bytes=self.tokenizer_bytes,
                physical_disk_bytes=UNKNOWN,
                loader_h2d=self.h2d,
                warm_cache_h2d=self.cache_upload,
                temporary_live=self.live if self.mode != "B" else UNKNOWN,
                temporary_peak=self.peak if self.mode != "B" else UNKNOWN,
                **values,
                **fields,
            )
            with self.path.open("a", encoding="utf8") as out:
                print(json.dumps(row, allow_nan=False), file=out)

    @contextmanager
    def sampling(self):
        if not self.path:
            yield
            return
        event = threading.Event()
        errors = []

        def run():
            try:
                while not event.wait(0.05):
                    self.mark("load_sample")
            except Exception as exc:  # noqa: BLE001 - relay sampler failure to owner
                errors.append(exc)

        worker = threading.Thread(target=run, name="gemma-load-sampler")
        worker.start()
        try:
            yield
        finally:
            event.set()
            worker.join()
        if errors:
            raise errors[0]
