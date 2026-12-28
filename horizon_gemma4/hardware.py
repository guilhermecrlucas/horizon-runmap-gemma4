"""Check the selected NVIDIA adapter before reading the model."""

import ctypes as C
import os
import sys
from uuid import UUID

import psutil
import pynvml as nv


def classify(name, capability, size):
    if "RTX" not in name or tuple(capability) != (12, 0) or size < 12_000_000_000:
        raise ValueError(
            f"An sm_120 RTX GPU with at least 12 GB is required. Detected {name}, {capability}, {size / 1e9:.2f} GB"
        )
    return "certified" if name == "NVIDIA GeForce RTX 5070" else "experimental"


def route_rows(sm_count):
    """Select independent router rows per block at graph construction."""
    setting = os.environ.get("HORIZON_ROUTE_ROWS")
    if setting is None:
        return 2 if sm_count <= 32 else 1
    if setting not in ("1", "2"):
        raise ValueError("HORIZON_ROUTE_ROWS must be 1 or 2")
    return int(setting)


def check():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. An sm_120 RTX GPU with at least 12 GB is required.")
    props = torch.cuda.get_device_properties(0)
    route_rows(props.multi_processor_count)  # Reject invalid overrides before loading weights.
    status = classify(props.name, (props.major, props.minor), props.total_memory)
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByIndex(0)
        if nv.nvmlDeviceGetName(device) != props.name:
            raise RuntimeError("CUDA and NVML must use the same primary GPU")
        free = nv.nvmlDeviceGetMemoryInfo(device).free
    finally:
        nv.nvmlShutdown()
    if status == "experimental":
        print(
            "Experimental GPU. A different SM count may affect bitwise results. Run selftest.",
            file=sys.stderr,
        )
    if psutil.virtual_memory().total < 60 * 2**30:
        print(
            "Warning: the published preview used 64 GiB RAM. Smaller hosts remain unqualified.",
            file=sys.stderr,
        )
    print(f"{props.name} ({status})", file=sys.stderr)
    return free


def monitor_dll(folder):
    import torch

    if torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5070":
        return C.CDLL(str(folder / "dxgi-memory-v2.dll"))
    return Adapter()


def method(obj, index, *args):
    table = C.cast(obj, C.POINTER(C.POINTER(C.c_void_p))).contents
    return C.WINFUNCTYPE(C.c_long, C.c_void_p, *args)(table[index])


class Adapter:
    """Match the CUDA device by LUID on experimental RTX boards."""

    def dxgi_init(self):
        luid, mask = C.c_uint64(), C.c_uint()
        if C.WinDLL("nvcuda.dll").cuDeviceGetLuid(C.byref(luid), C.byref(mask), 0):
            return -1
        factory = C.c_void_p()
        guid = UUID("1bc6ea02-ef36-464f-bf0c-21ca39e5168a").bytes_le
        if C.WinDLL("dxgi.dll").CreateDXGIFactory1(guid, C.byref(factory)):
            return -2
        try:
            self.ptr = C.c_void_p()
            iid = UUID("645967a4-1392-4310-a798-8053ce3e93fd").bytes_le
            enum = method(factory, 26, C.c_uint64, C.c_char_p, C.c_void_p)
            return enum(factory, luid, iid, C.byref(self.ptr))
        finally:
            method(factory, 2)(factory)

    def read_memory(self, values):
        query = method(self.ptr, 14, C.c_uint, C.c_uint, C.c_void_p)
        info = (C.c_uint64 * 4)()
        for segment in range(2):
            if query(self.ptr, 0, segment, info):
                return -1
            values[2 * segment : 2 * segment + 2] = info[:2]
        return 0

    def dxgi_close(self):
        method(self.ptr, 2)(self.ptr)
