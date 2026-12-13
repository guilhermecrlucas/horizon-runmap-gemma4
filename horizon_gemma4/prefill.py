"""Batched request prefill for the device decoder. The KV ring and LRU feed the captured decode."""

import ctypes as C

import torch
import torch.nn.functional as F

from .dense import ptr
from .paths import BIN
from .weights import gelu, norm


class NativePrefill:
    bounded_slabs = True

    def __init__(self, model, method):
        model.require_stream()
        self.model, self.method = model, "dma"
        self.lib = C.CDLL(str(BIN / "decode" / "prefill.dll"))
        self.lib.embed_prompt.argtypes = [ptr] * 3 + [C.c_int, ptr]
        self.lib.plan_experts.argtypes = [ptr] * 4 + [C.c_int] * 3 + [ptr]
        self.lib.stage_group.argtypes = [ptr] * 7 + [C.c_int] * 2 + [C.c_bool, ptr]
        self.lib.mmq_group.argtypes = [ptr] * 12 + [C.c_int] * 2 + [C.c_bool, ptr]
        self.lib.quant_prompt.argtypes = [ptr] * 3 + [C.c_int, C.c_bool, ptr]
        self.transfer = torch.cuda.Stream()
        self.ready = torch.cuda.Event()
        self.host_copy_done = torch.cuda.Event()
        self.host_in_flight = False
        self.copied = [torch.cuda.Event() for _ in range(2)]
        self.used = [torch.cuda.Event() for _ in range(2)]
        if self.method in ("dma", "stream-dma"):
            self.dma = C.CDLL(str(BIN / "decode" / "dma.dll"))
            self.dma.stage_dma.argtypes = [ptr] * 6 + [C.c_int] * 2 + [C.c_bool] * 2 + [ptr]
        self.handoff = None
        if method == "lru-dma":
            self.handoff = C.CDLL(str(BIN / "decode" / "handoff.dll"))
            self.handoff.choose_last_use.argtypes = [ptr] * 4 + [C.c_int, ptr]
            self.handoff.keep_last_use.argtypes = [ptr] * 5 + [C.c_int] * 2 + [C.c_bool, ptr]
            self.slot_for = torch.empty(128, device="cuda", dtype=torch.int32)
        width = 1 if method == "union" else 8
        self.stages = self.make_stages(method, width)
        self.gqa_slabs = None
        self.spill = None
        self.expert_ids = torch.arange(129, device="cuda", dtype=torch.long)
        self.need = torch.empty(128, device="cuda", dtype=torch.int32)
        self.prompt_host = torch.empty(model.capacity, dtype=torch.int32, pin_memory=True)
        self.prompt_device = torch.empty_like(self.prompt_host, device="cuda")

    def make_stages(self, method, width):
        return [
            (
                torch.empty(width * 1408 * 1584, dtype=torch.uint8, device="cuda"),
                torch.empty(width * 2816 * 22 * 34, dtype=torch.uint8, device="cuda"),
            )
            for _ in range(1 if method == "union" else 2)
        ]

    def warmup(self):
        self.model.require_stream()
        for event in [self.ready, *self.copied, *self.used]:
            event.record(self.model.stream)

    def close(self):
        self.transfer.synchronize()
        self.model.stream.synchronize()

    def attention(self, x, i, layer, start):
        model = self.model
        n = len(x)
        local = (i + 1) % 6 != 0
        width = 256 if local else 512
        a = norm(x, layer["attn_norm"])
        dense = self.dense
        q = dense(a, layer["attn_q"]).view(n, 16, width)
        k = dense(a, layer["attn_k"]).view(n, -1, width)
        if not local and hasattr(model, "save_raw_global"):
            model.save_raw_global(k, start, n)
        v = dense(a, layer["attn_v"]).view(n, -1, width) if local else k
        cos, sin = (t[start : start + n, None, :] for t in model.angles[local])

        def rope(t, w):
            even, odd = norm(t, w).chunk(2, dim=-1)
            return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)

        q = rope(q, layer["attn_q_norm"])
        k = rope(k, layer["attn_k_norm"]).half()
        v = norm(v).half()
        keys, values = model.kv[i]
        window = len(keys)
        left = max(0, start + 1 - window)
        pos = model.arange[start : start + n]
        old = model.arange[left:start].remainder(window)
        ks = torch.cat((keys.index_select(0, old), k)).transpose(0, 1).float()
        vs = torch.cat((values.index_select(0, old), v)).transpose(0, 1).float()
        keys.index_copy_(0, pos.remainder(window), k)
        values.index_copy_(0, pos.remainder(window), v)
        attended = self.attend_tiles(q, ks, vs, pos, model.arange, left, start, n, window)
        return norm(dense(attended.reshape(n, -1), layer["attn_output"]), layer["post_attention_norm"])

    def attend_tiles(self, q, ks, vs, pos, arange, left, start, n, window):
        outputs = []
        for j in range(0, n, 64):
            stop = min(n, j + 64)
            first = max(left, start + j + 1 - window)
            limits = slice(first - left, start + stop - left)
            delta = pos[j:stop, None] - arange[None, first : start + stop]
            kt, vt = (ks[:, limits], vs[:, limits])
            grouped = self.gqa_slabs is None or not self.long_prompt
            if not grouped:
                kvheads, extent, dim = kt.shape
                repeated = []
                for slab, src in zip(self.gqa_slabs, (kt, vt)):
                    dst = slab[: 16 * extent * dim].view(kvheads, 16 // kvheads, extent, dim)
                    dst.copy_(src[:, None])
                    repeated.append(dst.view(16, extent, dim))
                kt, vt = repeated
            outputs.append(
                F.scaled_dot_product_attention(
                    q[j:stop].transpose(0, 1),
                    kt,
                    vt,
                    attn_mask=(delta >= 0) & (delta < window),
                    scale=1.0,
                    enable_gqa=grouped,
                ).transpose(0, 1)
            )
        return torch.cat(outputs)

    def experts(self, x, layer, start):
        weights, ids, offset, entries = self.routes(x, layer, start)
        a = norm(x, layer["pre_ffw_norm_2"])
        y = (self.mmq(a, layer, offset, entries, start) * weights[:, :, None]).sum(1)
        return norm(y, layer["post_ffw_norm_2"])

    def attention_shared(self, chunk, i, layer, start):
        dense = self.dense
        v = chunk + self.attention(chunk, i, layer, start)
        a = norm(v, layer["ffn_norm"])
        y = gelu(dense(a, layer["ffn_gate"])) * dense(a, layer["ffn_up"])
        return (v, norm(dense(y, layer["ffn_down"]), layer["post_ffw_norm_1"]))

    def evaluate_layer(self, x, i, layer):
        model = self.model
        n = len(x)
        for start in range(0, n, 512):
            chunk = x[start : start + 512]
            v, shared = self.attention_shared(chunk, i, layer, start)
            routed = self.experts(v, layer, start)
            chunk.copy_(model.finish_layer(v, shared, routed, layer))
