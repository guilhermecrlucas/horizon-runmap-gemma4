"""Session-owned mapped allocations. Host addresses serve DMA, device aliases serve UVA."""

import ctypes as C
import os
import weakref
from dataclasses import dataclass
from math import prod

import numpy as np


def check(status):
    if status:
        raise RuntimeError(f"CUDA host allocation status {status}")


@dataclass(frozen=True)
class Plane:
    owner: object
    index: int
    offset: int
    shape: tuple

    def _address(self, alias):
        if self.owner.closed:
            raise RuntimeError("Host bank closed")
        return self.owner.regions[self.index][alias].value + self.offset

    def data_ptr(self):
        return self._address(0)

    @property
    def device_ptr(self):
        return self._address(1)

    def _array(self):
        # Only borrowed inside synchronous load/copy operations. No Torch
        # storage or ndarray is kept in a pool, closure or graph.
        raw = (C.c_uint8 * prod(self.shape)).from_address(self.data_ptr())
        self.owner.borrowed += 1
        # A slice or torch.from_numpy may retain the ctypes exporter after
        # an exception. Its last reference retires before storage is freed.
        weakref.finalize(raw, self.owner.return_view).atexit = False
        return np.ctypeslib.as_array(raw).reshape(self.shape)

    def upload(self, dst, count):
        import torch

        if not 0 < count <= min(self.shape[0], len(dst)):
            raise ValueError("Invalid cache prefix")
        dst[:count].copy_(torch.from_numpy(self._array()[:count]), non_blocking=True)
        if self.owner.trace:
            self.owner.trace.cache_upload += count * prod(self.shape[1:])


class HostBank:
    def __init__(self, cuda, synchronize, trace=None):
        blocks = os.environ.get("HORIZON_GATE_UP_BLOCKS", "30")
        if blocks not in ("1", "30"):
            raise ValueError("HORIZON_GATE_UP_BLOCKS must be 1 or 30")
        self.gate_up_blocks = int(blocks)
        self.trace = trace
        self.cuda, self.synchronize = cuda, synchronize
        self.regions = []
        self.planes = {}
        self.useful = self.reserved = self.padding = 0
        self.closed = False
        self.borrowed = 0

    def __getitem__(self, name):
        return self.planes[name]

    def allocate(self, specs):
        if self.closed or self.regions:
            raise RuntimeError("Host bank already used")
        # Preserve allocation order by kind even when the layer specs interleave.
        by_kind = {}
        for key, name, shape in specs:
            by_kind.setdefault(key, []).append((name, shape))
        groups = {}
        for group, name, shape in (
            ((key, name) if self.gate_up_blocks == 30 and name.endswith(".ffn_gate_up_exps.weight")
             else key, name, shape)
            for key, items in by_kind.items() for name, shape in items
        ):
            if not shape or min(shape) < 1 or name in self.planes:
                raise ValueError("Invalid host plane")
            index, offset = groups.get(group, (len(groups), 0))
            self.planes[name] = Plane(self, index, offset, shape)
            length = prod(shape)
            self.useful += length
            groups[group] = index, offset + ((length + 511) & -512)
        self.padding = sum(size for _, size in groups.values()) - self.useful
        try:
            for _, size in groups.values():
                host, alias = C.c_void_p(), C.c_void_p()
                check(self.cuda.cudaHostAlloc(C.byref(host), size, 2))  # cudaHostAllocMapped
                self.regions.append((host, alias, size))
                self.reserved += size
                check(self.cuda.cudaHostGetDevicePointer(C.byref(alias), host, 0))
                if not host or not alias or host.value % 512 or alias.value % 512:
                    raise RuntimeError("Invalid mapped allocation alignment")
            for plane in self.planes.values():
                if (
                    plane.offset % 512
                    or plane.offset + prod(plane.shape) > self.regions[plane.index][2]
                ):
                    raise ValueError("Host plane outside arena")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        if self.regions:
            self.synchronize()
        self.closed = True
        if not self.borrowed:
            self._release()

    def return_view(self):
        self.borrowed -= 1
        if self.closed and not self.borrowed:
            self._release()

    def _release(self):
        failures = []
        while self.regions:
            host, _, size = self.regions.pop()
            rc = self.cuda.cudaFreeHost(host)
            if rc:
                failures.append(rc)
            else:
                self.reserved -= size
        if failures:
            raise RuntimeError(f"cudaFreeHost failed: {failures}")
