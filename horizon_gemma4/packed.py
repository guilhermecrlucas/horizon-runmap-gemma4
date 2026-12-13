"""Packed experts, one reusable dense unpack buffer and grouped-query causal tiles."""

import ctypes as C

import torch
import torch.nn.functional as F

from .dense import ptr
from .paths import BIN
from .prefill import NativePrefill
from .weights import act_q8, check


class PackedPrefill(NativePrefill):
    bounded_slabs = False
    needs_dense_workspace = True

    def __init__(self, model, method):
        if method != "ordered":
            raise ValueError(method)
        self.borrow = self.pipeline = self.faithful = self.bulk = True
        self.donors = {id(p) for p in model.pools[::3]} if model.pools[0].capacity >= 48 else set()
        self.reference_attention = False
        self.slab_owners = set()
        self.arena = None
        super().__init__(model, "lru-dma")
        self.ops = C.CDLL(str(BIN / "packed" / "packed.dll"))
        self.ops.dense_weights.argtypes = [ptr, ptr, ptr, C.c_int, ptr]
        self.ops.retain.argtypes = [ptr] * 7 + [C.c_int, C.c_int, C.c_int, ptr]
        size = max(
            (
                w.rows * w.cols
                for layer in model.layers
                for w in layer.values()
                if hasattr(w, "cols") and hasattr(w, "rows")
            )
        )
        if self.donors:
            self.arena_lib = C.CDLL(str(BIN / "packed" / "arena.dll"))
            self.arena_lib.arena_span.argtypes = [ptr, C.c_size_t]
            check(self.arena_lib.arena_reset())
            if self.reference_attention and model.capacity > 4096:
                owners = [
                    p
                    for p in model.pools
                    if id(p) in self.donors and p.gpu[0].nbytes >= 16 * 4096 * 512 * 4
                ][:2]
                if len(owners) == 2:
                    self.gqa_slabs = [p.gpu[0].view(torch.float32).flatten() for p in owners]
                    self.slab_owners = {id(p) for p in owners}
            for pool in model.pools:
                if id(pool) in self.donors:
                    for ix, plane in enumerate(pool.gpu):
                        if ix == 0 and id(pool) in self.slab_owners:
                            continue
                        tail = plane[16:]
                        check(self.arena_lib.arena_span(tail.data_ptr(), tail.nbytes))
            self.alloc = torch.cuda.memory.CUDAPluggableAllocator(
                str(BIN / "packed" / "arena.dll"), "arena_alloc", "arena_free"
            )
            self.arena = torch.cuda.MemPool(self.alloc.allocator())
            with torch.cuda.use_mem_pool(self.arena):
                self.weight = (
                    torch.empty(size, device="cuda", dtype=torch.float16)
                    if self.needs_dense_workspace
                    else None
                )
                if self.faithful:
                    self.slab_stages = super().make_stages("dma", 8)
        else:
            self.weight = (
                torch.empty(size, device="cuda", dtype=torch.float16)
                if self.needs_dense_workspace
                else None
            )
            if self.faithful:
                self.slab_stages = self.stages or super().make_stages("dma", 8)
        if self.reference_attention and self.gqa_slabs is None and (model.capacity > 4096):
            self.gqa_slabs = [torch.empty(16 * 4096 * 512, device="cuda") for _ in range(2)]
        self.donor_freq = {
            id(p): torch.empty(128, dtype=torch.long, device="cuda")
            for p in model.pools
            if id(p) in self.donors
        }
        self.loaded = [torch.cuda.Event() for _ in model.layers]
        self.freq = torch.empty(128, dtype=torch.long, device="cuda")

    def make_stages(self, method, width):
        return [] if self.borrow else super().make_stages(method, width)

    def dense(self, x, w):
        weights = self.weight[: w.rows * w.cols].view(w.rows, w.cols)
        check(
            self.ops.dense_weights(
                w.w.data_ptr(), w.s.data_ptr(), weights.data_ptr(), weights.numel(), self.model.cstream
            )
        )
        return F.linear(act_q8(x).half(), weights).float()

    def attend_tiles(self, q, ks, vs, pos, arange, left, start, n, window):
        return super().attend_tiles(q, ks, vs, pos, arange, left, start, n, window)
