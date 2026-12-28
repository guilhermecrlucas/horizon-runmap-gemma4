"""Process-local WDDM segment information and device-wide NVML, sampled together."""

import ctypes as C
import threading
import time
from contextlib import contextmanager

import pynvml as nv

from .diagnostic import active
from .paths import BIN

MIB = 2**20


class Monitor:
    def __init__(self):
        from .hardware import monitor_dll

        self.dll = monitor_dll(BIN)
        if isinstance(self.dll, C.CDLL):
            self.dll.read_memory.argtypes = [C.POINTER(C.c_uint64)]
            self.dll.dxgi_close.argtypes = []
            self.dll.dxgi_close.restype = None
        if self.dll.dxgi_init():
            raise RuntimeError("DXGI is unavailable for the RTX GPU")
        nv.nvmlInit()
        self.gpu = nv.nvmlDeviceGetHandleByIndex(0)

    def read(self):
        values = (C.c_uint64 * 4)()
        if self.dll.read_memory(values):
            raise RuntimeError("QueryVideoMemoryInfo")
        free = nv.nvmlDeviceGetMemoryInfo(self.gpu).free
        return dict(
            local_budget=values[0],
            local_usage=values[1],
            nonlocal_budget=values[2],
            nonlocal_usage=values[3],
            nvml_free=free,
            timestamp=time.time(),
        )

    def close(self):
        self.dll.dxgi_close()
        nv.nvmlShutdown()

    @contextmanager
    def request(self):
        values = []
        stop = threading.Event()
        errors = []

        def sample():
            try:
                while not stop.wait(0.02):
                    values.append(self.read())
            except Exception as exc:
                errors.append(exc)

        values.append(self.read())
        result = {"begin": values[0]}
        worker = threading.Thread(target=sample)
        worker.start()
        primary = False
        try:
            yield result
        except BaseException:
            primary = True
            raise
        finally:
            try:
                stop.set()
                worker.join()
                self._finish(result, values, errors)
            except BaseException as exc:
                d = active.get()
                if d is not None:
                    d.monitor_error = type(exc).__name__[:64]
                if not primary:
                    raise

    def _finish(self, result, values, errors):
        values.append(self.read())
        if errors:
            raise errors[0]
        signals = {
            "local_over_budget": lambda x: x["local_usage"] > x["local_budget"],
            "nonlocal_growth": lambda x: x["nonlocal_usage"] > values[0]["nonlocal_usage"],
            "nvml_below_500": lambda x: x["nvml_free"] < 500 * MIB,
        }
        first = {k: next((x for x in values if test(x)), None) for k, test in signals.items()}
        result.update(
            first_observed=first,
            end=values[-1],
            free_min=min((x["nvml_free"] for x in values)),
            headroom_min=min((x["local_budget"] - x["local_usage"] for x in values)),
            nonlocal_peak=max((x["nonlocal_usage"] for x in values)),
            local_peak=max((x["local_usage"] for x in values)),
            local_min=min((x["local_usage"] for x in values)),
            samples=len(values),
            max_gap_s=max((b["timestamp"] - a["timestamp"] for a, b in zip(values, values[1:]))),
        )
