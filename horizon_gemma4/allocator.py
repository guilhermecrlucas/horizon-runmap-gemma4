import ctypes as C
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from .paths import BIN


@contextmanager
def donor_allocator():
    original = torch.cuda.memory.CUDAPluggableAllocator
    path = BIN / "packed" / "arena.dll"
    legacy = C.CDLL(str(path))
    extended = BIN / "context/arena.dll"
    dll = C.CDLL(str(extended))
    dll.bind_arena.argtypes = [C.c_void_p, C.c_void_p]
    dll.fallback_peak.restype = C.c_size_t
    if dll.bind_arena(legacy.arena_alloc, legacy.arena_free):
        raise RuntimeError("previous donor allocator still owns storage")

    def factory(filename, allocate, release):
        if Path(filename) == path:
            return original(str(extended), "allocate", "relinquish")
        return original(filename, allocate, release)

    with patch.object(torch.cuda.memory, "CUDAPluggableAllocator", factory):
        yield dll
