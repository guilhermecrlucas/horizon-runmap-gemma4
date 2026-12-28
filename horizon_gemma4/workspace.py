"""Request phases share a load-time reservation. KV suffixes are dead during the <=4k prefill."""

import ctypes as C

import torch

from .context import ContextPrefill
from .paths import BIN
from .weights import check


SHORT_MAX_TOKENS = 191


class ArenaPrefill(ContextPrefill):
    def warmup(self):
        super().warmup()
        m = self.model
        capacity = m.capacity
        phase_mib = getattr(self, "long_workspace_mib", 384) if capacity > 4096 else 128
        mid_mib = (0 if capacity >= 16384 else 192) if self.donors else 1856
        if self.donors and getattr(self, "expanded_mid", False):
            mid_mib += {8192: 64, 16384: 192}.get(capacity, 0)
        storage = getattr(self, "phase_storage", None)
        if storage is None:
            size_mib = phase_mib + mid_mib
            storage = torch.empty(size_mib * 2**20 + 512, device="cuda", dtype=torch.uint8)
            warm_lengths = (4096, 749, *((4608,) if capacity > 4096 else ()), 125, 256)
        else:
            if storage.dtype != torch.uint8 or storage.numel() != phase_mib * 2**20 + 512:
                raise ValueError("fixed prefill workspace size")
            if not self.layer_enabled or self.layer_threshold != SHORT_MAX_TOKENS:
                raise ValueError("unexpected short bucket for fixed prefill workspace")
            warm_lengths = (125, 256)
        self.workspace_bank = storage[512 : 512 + phase_mib * 2**20]
        mid = storage[512 + phase_mib * 2**20 :]
        path = BIN / "workspace.dll"
        self.workspace_api = C.CDLL(str(path))
        self.workspace_api.arena_span.argtypes = [C.c_void_p, C.c_size_t]
        check(self.workspace_api.arena_reset())
        check(self.workspace_api.arena_span(self.workspace_bank.data_ptr(), self.workspace_bank.nbytes))
        self.workspace_allocator = torch.cuda.memory.CUDAPluggableAllocator(
            str(path), "arena_alloc", "arena_free"
        )
        self.workspace_pool = torch.cuda.MemPool(self.workspace_allocator.allocator())
        if self.arena is None:
            path = BIN / "packed" / "arena.dll"
            self.arena_lib = C.CDLL(str(path))
            self.arena_lib.arena_span.argtypes = [C.c_void_p, C.c_size_t]
            check(self.arena_lib.arena_reset())
            self.alloc = torch.cuda.memory.CUDAPluggableAllocator(str(path), "arena_alloc", "arena_free")
            self.arena = torch.cuda.MemPool(self.alloc.allocator())
        for pair in m.kv[5::6]:
            for plane in pair:
                suffix = plane[4096:]
                if suffix.numel():
                    check(self.arena_lib.arena_span(suffix.data_ptr(), suffix.nbytes))
        if mid.numel():
            check(self.arena_lib.arena_span(mid.data_ptr(), mid.nbytes))
        offset = 0
        self.bucket_cache = []
        for pair in m.kv:
            views = []
            for plane in pair:
                span = plane[:512].nbytes
                views.append(
                    self.workspace_bank[offset : offset + span].view(plane.dtype).view_as(plane[:512])
                )
                offset += span
            self.bucket_cache.append(views)
        if capacity > 4096 and getattr(self, "phase_storage", None) is None:
            with torch.cuda.use_mem_pool(self.workspace_pool):
                self.long_buffers = (torch.empty_like(self.weight), self.make_long_stages())
        for n in warm_lengths:
            m.reset()
            ArenaPrefill.first(self, [2 + i % 511 for i in range(n)], True)
            m.stream.synchronize()
        self.transfer.synchronize()
        m.reset()
        for p, saved in zip(m.pools, self.saved, strict=True):
            for device, host in zip(p.gpu, p.host, strict=True):
                host.upload(device, p.capacity)
            p.state.zero_()
            p.state[:128].fill_(-1)
            identity = torch.arange(p.capacity, dtype=torch.int32, device="cuda")
            p.state[: p.capacity].copy_(identity)
            p.state[128 : 128 + p.capacity].copy_(identity + 1)
            p.state[272].fill_(p.capacity)
            saved.copy_(p.state)
        m.stream.synchronize()

    def first(self, ids, fixed):
        if len(ids) <= 512:
            bucket = next((n for n in (64, 125, 256, 512) if n >= len(ids)))
            self.short_kv = [[v[:bucket] for v in pair] for pair in self.bucket_cache]
            self.kv_bucket = bucket
        if len(ids) > 4096:
            with torch.cuda.use_mem_pool(self.workspace_pool):
                return super().first(ids, fixed)
        return super().first(ids, fixed)
