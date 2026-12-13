"""Short-prompt graphs with a read-only expert cache and conditional mapped fills."""

import ctypes as C
import math

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as Q

from .dense import ptr
from .packed import PackedPrefill
from .paths import BIN
from .prefill import NativePrefill
from .weights import check, norm

OUT = BIN / "pipeline"


class ResidentPrefill(PackedPrefill):
    def __init__(self, model, method):
        super().__init__(model, method)
        self.resident = C.CDLL(str(OUT / "resident.dll"))
        self.resident.resident_map.argtypes = [ptr, ptr, C.c_int, ptr]
        self.resident.resident_stage.argtypes = [ptr] * 6 + [C.c_int, C.c_bool, ptr]
        self.resident.resident_group.argtypes = [ptr] * 12 + [C.c_int, ptr, C.c_bool, ptr]
        self.saved = [torch.empty_like(p.state) for p in model.pools]
        self.map = torch.empty(128, device="cuda", dtype=torch.int32)
        self.original_kv = model.kv
        planes = [v for pair in model.kv for v in pair]
        raw = planes[0].view(torch.uint8).reshape(-1)
        total = 0
        for v in planes:
            if v.data_ptr() != raw.data_ptr() + total:
                raise ValueError("resident prefill requires contiguous packed KV allocation")
            total += v.nbytes
        raw = raw.as_strided((total,), (1,))
        used = 0

        def take(shape, dtype):
            nonlocal used
            size = math.prod(shape) * dtype.itemsize
            data = raw[used : used + size].view(dtype).view(shape)
            used += size
            return data

        self.short_weight = take(self.weight.shape, self.weight.dtype)
        self.short_stage = [
            (take((8 * 1408 * 1584,), torch.uint8), take((8 * 2816 * 22 * 34,), torch.uint8))
            for _ in range(2)
        ]
        self.arena_api = C.CDLL(str(OUT / "shortarena.dll"))
        self.arena_api.arena_span.argtypes = [ptr, C.c_size_t]
        check(self.arena_api.arena_reset())
        check(self.arena_api.arena_span(raw.data_ptr() + used, total - used))
        self.short_alloc = torch.cuda.memory.CUDAPluggableAllocator(
            str(OUT / "shortarena.dll"), "arena_alloc", "arena_free"
        )
        self.short_pool = torch.cuda.MemPool(self.short_alloc.allocator())
        self.last = torch.zeros(1, device="cuda", dtype=torch.long)
        self.graph_key = None
        self.capture_short = False
        self.request_short = False

    def warmup(self):
        super().warmup()
        m = self.model
        for p in m.pools:
            for gpu, host in zip(p.gpu, p.host, strict=True):
                gpu[: p.capacity].copy_(host[: p.capacity], non_blocking=True)
            p.state.zero_()
            p.state[:128].fill_(-1)
            ids = torch.arange(p.capacity, dtype=torch.int32, device="cuda")
            p.state[: p.capacity].copy_(ids)
            p.state[128 : 128 + p.capacity].copy_(ids + 1)
            p.state[272].fill_(p.capacity)
        for p, saved in zip(m.pools, self.saved, strict=True):
            saved.copy_(p.state)
        self.reset_original = m.reset

        def reset():
            for p, saved in zip(m.pools, self.saved, strict=True):
                saved.copy_(p.state)
            self.reset_original()

        m.reset = reset

    def routes(self, x, layer, start):
        route = norm(x) * layer["ffn_gate_inp.scale"] / math.sqrt(2816)
        weights, ids = F.linear(route.half(), layer["ffn_gate_inp"]).float().softmax(-1).topk(8)
        weights = weights / weights.sum(-1, keepdim=True) * layer["ffn_down_exps.scale"][ids]
        ordered, entries = ids.flatten().sort(stable=True)
        offset = torch.searchsorted(ordered, self.expert_ids)
        return (weights, ids, offset, entries)

    def experts(self, x, layer, start):
        return NativePrefill.experts(self, x, layer, start)

    def mmq(self, a, layer, offset, entries, start):
        n = len(a)
        m, p = (self.model, layer["pool"])
        q5 = layer["down_type"] == Q.Q5_1
        q = torch.empty_like(a, dtype=torch.int8)
        scale = torch.empty((n, 88), device="cuda")
        act = torch.empty((n * 8, 704), device="cuda")
        qa = torch.empty_like(act, dtype=torch.int8)
        sa = torch.empty((n * 8, 22), device="cuda")
        out = torch.empty((n, 8, 2816), device="cuda")
        check(
            self.lib.quant_prompt(
                a.data_ptr(), q.data_ptr(), scale.data_ptr(), n, layer["cpu_reference"], m.cstream
            )
        )
        check(self.resident.resident_map(p.state.data_ptr(), self.map.data_ptr(), p.capacity, m.cstream))
        self.ready.record(m.stream)
        self.transfer.wait_event(self.ready)
        for group in range(16):
            bank = group % 2
            stage = self.short_stage[bank]
            self.transfer.wait_event(self.used[bank])
            check(
                self.resident.resident_stage(
                    *p.host_addr,
                    *(t.data_ptr() for t in stage),
                    offset.data_ptr(),
                    self.map.data_ptr(),
                    8 * group,
                    q5,
                    self.transfer.cuda_stream,
                )
            )
            self.copied[bank].record(self.transfer)
            m.stream.wait_event(self.copied[bank])
            buffers = (*p.gpu, *stage, offset, entries, q, scale, act, qa, sa, out)
            check(
                self.resident.resident_group(
                    *(t.data_ptr() for t in buffers), 8 * group, self.map.data_ptr(), q5, m.cstream
                )
            )
            self.used[bank].record(m.stream)
        return out

    def compute_short(self, bucket, fixed):
        m = self.model
        x = torch.empty((bucket, 2816), device="cuda")
        check(
            self.lib.embed_prompt(
                m.mapped, self.prompt_device.data_ptr(), x.data_ptr(), bucket, m.cstream
            )
        )
        for i, layer in enumerate(m.layers):
            self.evaluate_layer(x, i, layer)
        logits = m.logits(x.index_select(0, self.last)[0])
        pick = logits
        if fixed:
            pick = logits.clone()
            for e in (1, 50, 106):
                pick[e].fill_(float("-inf"))
        m.graph_pick(pick)
        return logits

    def first(self, ids, fixed):
        m = self.model
        m.require_stream()
        n = len(ids)
        values = np.asarray(ids)
        if (
            not 1 <= n <= min(512, m.capacity)
            or m.position
            or m.pending_stop is not None
            or (values.ndim != 1)
            or (values.dtype.kind not in "iu")
            or (values.min() < 0)
            or (values.max() >= 262144)
        ):
            raise ValueError("invalid short prefill")
        bucket = next((b for b in (64, 125, 256, 512) if b >= n))
        if self.host_in_flight:
            self.host_copy_done.synchronize()
        self.prompt_host[:bucket].fill_(0)
        np.copyto(self.prompt_host.numpy()[:n], values, casting="unsafe")
        self.prompt_device[:bucket].copy_(self.prompt_host[:bucket], non_blocking=True)
        self.host_copy_done.record(m.stream)
        self.host_in_flight = True
        self.last.fill_(n - 1)
        m.pos.fill_(n - 1)
        for p, saved in zip(m.pools, self.saved, strict=True):
            p.state.copy_(saved)
        self.request_short = True
        self.prompt_length = n
        previous = self.weight
        self.weight = self.short_weight
        self.long_prompt = False
        try:
            if not self.capture_short:
                if getattr(self, "kv_bucket", None) != bucket:
                    self.short_kv = [
                        [
                            torch.empty((bucket, *v.shape[1:]), dtype=v.dtype, device=v.device)
                            for v in pair
                        ]
                        for pair in self.original_kv
                    ]
                    self.kv_bucket = bucket
                m.kv = self.short_kv
                with torch.cuda.use_mem_pool(self.short_pool):
                    eager_logits = self.compute_short(n, fixed)
                logits = eager_logits.clone()
            for srcpair, dstpair in zip(self.short_kv, self.original_kv, strict=True):
                for src, dst in zip(srcpair, dstpair, strict=True):
                    dst[:n].copy_(src[:n])
                    dst[n:].zero_()
            m.pos.fill_(n)
            m.position, m.seeded, m.has_result = (n, True, False)
            return logits
        finally:
            self.request_short = False
            m.kv = self.original_kv
            self.weight = previous

    def close(self):
        self.model.stream.synchronize()
        if hasattr(self, "reset_original"):
            self.model.reset = self.reset_original
        self.short_graph = None
        super().close()
