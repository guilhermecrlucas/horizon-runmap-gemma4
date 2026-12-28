import ctypes as C
import math

import torch
from gguf import GGMLQuantizationType as Q

from .dense import CachedDecoder, ptr
from .paths import BIN
from .weights import check, cuda, linear, norm

native = C.CDLL(str(BIN / "decode/cache.dll"))
native.cached.argtypes = [ptr, C.c_int] + [ptr] * 10 + [C.c_bool, C.c_bool, ptr]
native.embed_token.argtypes = [ptr] * 4
native.make_loop.argtypes = [ptr] * 7
cuda.cudaGraphLaunch.argtypes = [ptr, ptr]
cuda.cudaGraphExecDestroy.argtypes = [ptr]


class DeviceDecoder(CachedDecoder):
    def __init__(self, slots, context):
        super().__init__(slots, context)
        self.dynamic = False
        self.token_id = torch.zeros(1, dtype=torch.long, device="cuda")
        self.pos = torch.zeros_like(self.token_id)
        self.emb = torch.empty(2816, device="cuda")
        self.arange = torch.arange(context, device="cuda")
        self.loop = ptr()
        for pool in self.pools:
            pool.state = torch.zeros(274, device="cuda", dtype=torch.int32)
            pool.host_addr = [src.device_ptr for src in pool.host]
        self.reset()

    def require_stream(self):
        if self.closed:
            raise RuntimeError("Decoder closed")
        if torch.cuda.current_stream().cuda_stream != self.cstream:
            raise RuntimeError("use the decoder's construction stream")

    def step(self, token, output=True):
        result = super().step(token, output)
        if hasattr(self, "graph"):
            self.pos.fill_(self.position)
        return result

    def reset(self):
        self.require_stream()
        super().reset()
        if not hasattr(self, "pos"):
            return
        self.pos.zero_()
        for pool in self.pools:
            pool.state.zero_()
            pool.state[:128].fill_(-1)
        for keys, vals in self.kv:
            keys.zero_()
            vals.zero_()

    def experts(self, x, layer):
        pool = layer["pool"]
        with self.span("dense_router"):
            w, ids = self.route(x, layer)
            a = norm(x, layer["pre_ffw_norm_2"])
        with self.span("experts_and_fill"):
            check(
                native.cached(
                    ids.data_ptr(),
                    pool.capacity,
                    pool.state.data_ptr(),
                    *pool.host_addr,
                    *(v.data_ptr() for v in pool.gpu),
                    a.data_ptr(),
                    self.act.data_ptr(),
                    self.down.data_ptr(),
                    self.qx.data_ptr(),
                    self.sx.data_ptr(),
                    layer["cpu_reference"],
                    layer["down_type"] == Q.Q5_1,
                    self.cstream,
                )
            )
            return norm((self.down * w[:, None]).sum(0), layer["post_ffw_norm_2"])

    def route(self, x, layer):
        logits = linear(
            norm(x) * layer["ffn_gate_inp.scale"] / math.sqrt(2816), layer["ffn_gate_inp"], False
        )
        w, ids = logits.softmax(0).topk(8)
        return (w / w.sum() * layer["ffn_down_exps.scale"][ids], ids)

    def rope(self, x, local):
        if not self.dynamic:
            return super().rope(x, local)
        a, b = x.chunk(2, dim=-1)
        c, s = (v.index_select(0, self.pos) for v in self.angles[local])
        return torch.cat((a * c - b * s, b * c + a * s), -1)

    def attention(self, x, i, layer):
        if not self.dynamic:
            return super().attention(x, i, layer)
        local = (i + 1) % 6 != 0
        d = 256 if local else 512
        x = norm(x, layer["attn_norm"])
        q = linear(x, layer["attn_q"]).view(16, d)
        k = linear(x, layer["attn_k"]).view(-1, d)
        v = linear(x, layer["attn_v"]).view(-1, d) if local else k
        q = self.rope(norm(q, layer["attn_q_norm"]), local)
        k = self.rope(norm(k, layer["attn_k_norm"]), local)
        keys, values = self.kv[i]
        slot = self.pos.remainder(len(keys))
        keys.index_copy_(0, slot, k.half().unsqueeze(0))
        values.index_copy_(0, slot, norm(v).half().unsqueeze(0))
        if self.exact_extent:
            n = min(self.exact_extent, len(keys))
            keys, values = (keys[:n], values[:n])
        scores = q.view(keys.shape[1], -1, d) @ keys.permute(1, 2, 0).float()
        probs = scores.masked_fill(self.arange[: len(keys)] > self.pos, float("-inf")).softmax(-1)
        y = probs @ values.transpose(0, 1).float()
        return norm(linear(y.flatten(), layer["attn_output"]), layer["post_attention_norm"])

    def capture(self, suppress_eog=False, exact_extent=False):
        self.require_stream()
        if hasattr(self, "graph"):
            raise RuntimeError("already captured")
        self.exact_extent = self.position + 1 if exact_extent else 0
        self.dynamic = True
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        self.count, self.limit, self.stop = (
            torch.ones(1, dtype=torch.int32, device="cuda") for _ in range(3)
        )
        self.history = torch.empty(8, dtype=torch.long, device="cuda")
        self.pos.fill_(self.position)
        with torch.cuda.graph(self.graph, stream=self.stream):
            check(
                native.embed_token(
                    self.mapped, self.token_id.data_ptr(), self.emb.data_ptr(), self.cstream
                )
            )
            x = self.emb
            for i, layer in enumerate(self.layers):
                x = self.attention_with_residual(x, i, layer)
                x = self.graph_ffn(x, layer)
            self.graph_logits = self.logits(x)
            masked = self.graph_logits.clone() if suppress_eog else self.graph_logits
            if suppress_eog:
                for idx in (1, 50, 106):
                    masked[idx].fill_(float("-inf"))
            self.graph_pick(masked)
            self.pos.add_(1)
        self.dynamic = False

    def attention_with_residual(self, x, i, layer):
        return x + self.attention(x, i, layer)

    def graph_pick(self, logits):
        torch.argmax(logits.view(-1, 1), dim=0, out=self.token_id)

    def close(self):
        self.closed = True
        if getattr(self, "loop", None):
            torch.cuda.synchronize()
            check(cuda.cudaGraphExecDestroy(self.loop))
            self.loop = ptr()
        if hasattr(self, "graph"):
            self.graph.reset()
            del self.graph
        super().close()
