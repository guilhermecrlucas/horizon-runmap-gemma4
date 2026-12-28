import ctypes as C

import torch

from .dense import ptr
from .graph import OverlapDecoder
from .hardware import route_rows
from .paths import BIN, abi
from .weights import check, linear, norm


class SharedDecoder(OverlapDecoder):
    def __init__(self, *args):
        super().__init__(*args)
        self.shared_lib = C.CDLL(str(BIN / "decode" / "shared.dll"))
        self.route_rows = route_rows(torch.cuda.get_device_properties(self.stream.device).multi_processor_count)
        self.shared_lib.shared_route_rows.argtypes = [ptr] * 12 + [C.c_int]
        self.shared_lib.gemv.argtypes = [ptr] * 6 + [C.c_int, C.c_int, ptr]
        self.branch = torch.cuda.Stream()
        self.branch_ready = torch.cuda.Event()
        self.branch_done = torch.cuda.Event()
        for fence in (self.branch_ready, self.branch_done):
            fence.record(self.stream)
        self.shared_q = torch.empty(2816, dtype=torch.int8, device="cuda")
        self.shared_s = torch.empty(88, device="cuda")

    def route(self, x, layer):
        if not self.dynamic:
            return super().route(x, layer)
        weights = torch.empty(8, device="cuda")
        ids = torch.empty(8, device="cuda", dtype=torch.long)
        buffers = (
            x,
            layer["ffn_norm"],
            layer["ffn_gate_inp.scale"],
            layer["ffn_gate_inp"],
            layer["ffn_down_exps.scale"],
            self.shared_q,
            self.shared_s,
            self.router_activation,
            self.router_scores,
            weights,
            ids,
        )
        check(self.shared_lib.shared_route_rows(
            *(t.data_ptr() for t in buffers), self.cstream, self.route_rows
        ))
        return (weights, ids)

    def shared(self, x, layer):
        if not self.dynamic:
            return super().shared(x, layer)
        gate, up = (layer["ffn_gate"], layer["ffn_up"])
        buffers = (gate.w, gate.s, up.w, up.s, self.shared_q, self.shared_s, up.out)
        # In graph_ffn, start_fills has already queued acquisition on the
        # compute stream. Keep its head start, then fork the shared products.
        self.branch_ready.record(self.stream)
        self.branch.wait_event(self.branch_ready)
        stream = self.branch.cuda_stream
        check(self.fusion.fused_shared_gate_up(
            *(t.data_ptr() for t in buffers), up.rows, up.cols, stream
        ))
        # The branch owns its Q8 scratch until the join. The gate has consumed
        # the shared input before down quantizes the GELU product in its place.
        down = layer["ffn_down"]
        args = (down.w, down.s, up.out, down.out, self.shared_q, self.shared_s)
        check(self.shared_lib.gemv(
            *(t.data_ptr() for t in args), down.rows, down.cols, stream
        ))
        out = torch.empty_like(down.out)
        check(self.norm_lib.vector_norm(
            down.out.data_ptr(), layer["post_ffw_norm_1"].data_ptr(), out.data_ptr(), stream
        ))
        self.branch_done.record(self.branch)
        return out

    def wait_shared(self):
        self.stream.wait_event(self.branch_done)

    def finish_layer(self, x, shared, routed, layer):
        # The routed reductions and miss service are independent of shared.
        # Join before the original post kernel consumes both partial outputs.
        if self.dynamic:
            self.wait_shared()
        return super().finish_layer(x, shared, routed, layer)


class LongAttention:
    def __init__(self, *args):
        super().__init__(*args)
        self.att_lib = abi(C.CDLL(str(BIN / "decode" / "attention.dll")))
        self.att_lib.local_attend.argtypes = [ptr] * 4 + [C.c_int] * 2 + [ptr] * 3 + [C.c_bool, ptr]
        self.score_workspace = torch.empty((16, self.capacity), device="cuda")
        self.score_den = torch.empty(16, device="cuda")

    def attention(self, x, i, layer, residual=None):
        if not self.dynamic:
            return super().attention(x, i, layer)
        local = (i + 1) % 6 != 0
        width = 256 if local else 512
        x = self.vector_norm(x, layer["attn_norm"])
        q, k = (layer["attn_q"], layer["attn_k"])
        v = layer["attn_v"] if local else k
        buffers = (q.w, q.s, k.w, k.s, v.w, v.s, x, self.qx, self.sx, q.out, k.out, v.out)
        check(
            self.fusion.qkv_projection(
                *(t.data_ptr() for t in buffers), q.rows, k.rows, v.rows if local else 0, self.cstream
            )
        )
        query = torch.empty_like(q.out).view(-1, width)
        keys, values = self.kv[i]
        buffers = (
            q.out,
            k.out,
            v.out,
            layer["attn_q_norm"],
            layer["attn_k_norm"],
            *self.angles[local],
            self.pos,
            query,
            keys,
            values,
        )
        y = self.cached_attention(buffers, width, k.rows // width, query, keys, values, layer)
        if residual is not None:
            return self.project_with_residual(y, layer, residual)
        return self.vector_norm(linear(y.flatten(), layer["attn_output"]), layer["post_attention_norm"])

    def cached_attention(self, buffers, width, heads, query, keys, values, layer):
        check(
            self.fusion.fused_qkv_cache(
                *(t.data_ptr() for t in buffers), len(keys), width, heads, self.cstream
            )
        )
        y = torch.empty_like(query)
        check(
            self.att_lib.local_attend(
                query.data_ptr(),
                keys.data_ptr(),
                values.data_ptr(),
                y.data_ptr(),
                width,
                len(keys),
                self.pos.data_ptr(),
                self.score_workspace.data_ptr(),
                self.score_den.data_ptr(),
                "attention" in self.features,
                self.cstream,
            )
        )
        return y


class ExactNorm:
    def __init__(self, *args):
        super().__init__(*args)
        self.norm_lib = C.CDLL(str(BIN / "decode" / "norm.dll"))
        self.norm_lib.vector_norm.argtypes = [ptr] * 4

    def vector_norm(self, x, w):
        if not self.dynamic:
            return norm(x, w)
        out = torch.empty_like(x)
        check(self.norm_lib.vector_norm(x.data_ptr(), w.data_ptr(), out.data_ptr(), self.cstream))
        return out


def decoder_for(name):
    return type(
        "PlanarDecoder",
        (ExactNorm, LongAttention, SharedDecoder),
        {"features": frozenset(("planes", "norm", "long"))},
    )
