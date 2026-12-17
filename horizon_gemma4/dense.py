import ctypes as C
from collections import OrderedDict
from contextlib import nullcontext
from math import prod

import torch
from gguf import GGMLQuantizationType as Q

from .packing import OUT
from .weights import Decoder, check

ptr = C.c_void_p
lib = C.CDLL(str(OUT / "fast.dll"))


class Slots(C.Structure):
    _fields_ = [("rank", C.c_int * 8)]


lib.gemv.argtypes = [ptr] * 6 + [C.c_int, C.c_int, ptr]
lib.routed.argtypes = [ptr, ptr, Slots, ptr, ptr, ptr, ptr, ptr, C.c_bool, C.c_bool, ptr]


class Dense:
    def __init__(self, data, shape, scratch):
        self.rows, self.cols = shape
        blocks = data.reshape(-1, 34)
        self.w = torch.from_numpy(blocks[:, 2:].copy()).cuda()
        self.s = torch.from_numpy(blocks[:, :2].copy()).cuda()
        self.q, self.sc, self.stream = scratch
        self.out = torch.empty(self.rows, device="cuda")

    def gemv(self, x):
        assert x.dtype == torch.float32 and x.is_contiguous() and (x.numel() == self.cols)
        check(
            lib.gemv(
                self.w.data_ptr(),
                self.s.data_ptr(),
                x.data_ptr(),
                self.out.data_ptr(),
                self.q.data_ptr(),
                self.sc.data_ptr(),
                self.rows,
                self.cols,
                self.stream,
            )
        )
        return self.out


class ExpertPool:
    def __init__(self, layer, capacity):
        self.capacity = capacity
        self.host = [layer[k] for k in ("ffn_gate_up_exps", "ffn_down_exps")]
        width = {Q.Q5_1: 24, Q.Q8_0: 34}.get(layer["down_type"])
        if (
            width is None
            or tuple(self.host[0].shape) != (128, 1408, 1584)
            or tuple(self.host[1].shape) != (128, 2816, 22 * width)
        ):
            raise ValueError("unexpected Gemma 26B routed weight geometry")
        self.gpu = [
            torch.empty((capacity or 8, *t.shape[1:]), device="cuda", dtype=torch.uint8)
            for t in self.host
        ]
        self.bytes_per_expert = sum(prod(t.shape[1:]) for t in self.host)
        self.clear()

    def clear(self):
        self.lru = OrderedDict()


class CachedDecoder(Decoder):
    def __init__(self, capacity, max_context):
        if not 17 <= capacity <= 63:
            raise ValueError("expected S=17..63")
        self.pools = []
        self.spans = None
        self.qx = torch.empty(8192, device="cuda", dtype=torch.int8)
        self.sx = torch.empty(8192 // 32, device="cuda")
        self.cstream = torch.cuda.current_stream().cuda_stream
        scratch = (self.qx, self.sx, self.cstream)
        super().__init__(None, max_context, lambda data, shape: Dense(data, shape, scratch))
        self.act = torch.empty((8, 704), device="cuda")
        self.down = torch.empty((8, 2816), device="cuda")
        for layer in self.layers:
            pool = ExpertPool(layer, capacity)
            self.pools.append(pool)
            layer["pool"] = pool

    def reset(self):
        super().reset()
        for pool in self.pools:
            pool.clear()

    def span(self, key):
        return nullcontext()

    def attention(self, x, i, layer):
        with self.span("attention"):
            return super().attention(x, i, layer)

    def shared(self, x, layer):
        with self.span("dense_router"):
            return super().shared(x, layer)

    def logits(self, x):
        with self.span("lm_head"):
            return super().logits(x)

    def step(self, token, output=True):
        if torch.cuda.current_stream().cuda_stream != self.cstream:
            raise RuntimeError("single-stream decoder used on a different stream")
        self.host_id_ms = 0.0
        self.misses = self.hit_bytes = self.expert_bytes = self.hot_layer_bytes = 0
        return super().step(token, output)
