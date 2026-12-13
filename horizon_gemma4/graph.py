import ctypes as C

import torch
from gguf import GGMLQuantizationType as Q

from .dense import ptr
from .device_decode import DeviceDecoder
from .paths import BIN
from .weights import check, gelu, linear, norm

lib = C.CDLL(str(BIN / "decode/graph.dll"))
lib.attention_position.argtypes = [ptr] * 4 + [C.c_int, C.c_int, ptr, C.c_bool, ptr]
lib.request_graph.argtypes = [ptr] * 5
lib.run_request.argtypes = [ptr, ptr, C.c_int, C.c_int, C.c_bool, ptr]
lib.start_fills.argtypes = [ptr, C.c_int] + [ptr] * 5 + [C.c_bool] + [ptr] * 4
lib.expert_partition.argtypes = [ptr] * 8 + [C.c_bool] * 3 + [ptr] * 2


class RequestDecoder(DeviceDecoder):
    vector_norm = staticmethod(norm)

    def __init__(self, slots, context, normalize_first, fusions=(), sampled=False):
        super().__init__(slots, context)
        self.normalize_first = normalize_first
        self.fusions = frozenset(fusions)
        self.sampled = sampled
        self.request = torch.zeros(4, dtype=torch.int32, device="cuda")
        self.result = torch.empty(context, dtype=torch.long, device="cuda")
        if self.fusions:
            library = "fusions-tuned.dll"
            fusion = self.fusion = C.CDLL(str(BIN / library))
            fusion.norm_q.argtypes = [ptr] * 4 + [C.c_bool, ptr]
            fusion.quant_only.argtypes = [ptr] * 4
            fusion.gemv_prequantized.argtypes = [ptr] * 5 + [C.c_int, C.c_int, ptr]
            fusion.fused_shared_gate_up.argtypes = [ptr] * 7 + [C.c_int, C.c_int, ptr]
            fusion.router.argtypes = [ptr] * 7
            if "router_parallel" in self.fusions:
                fusion.router_parallel.argtypes = [ptr] * 9
                self.router_activation = torch.empty(2816, dtype=torch.float16, device="cuda")
                self.router_scores = torch.empty(128, device="cuda")
            fusion.finish_layer.argtypes = [ptr] * 7
            fusion.fused_qkv_cache.argtypes = [ptr] * 11 + [C.c_int] * 3 + [ptr]
            if "matqkv" in self.fusions:
                fusion.qkv_projection.argtypes = [ptr] * 12 + [C.c_int] * 3 + [ptr]

    def attention(self, x, i, layer, residual=None):
        if not self.dynamic:
            return super().attention(x, i, layer)
        local = (i + 1) % 6 != 0
        width = 256 if local else 512
        a = self.vector_norm(x, layer["attn_norm"])
        if "matqkv" in self.fusions:
            query, key = (layer["attn_q"], layer["attn_k"])
            value = layer["attn_v"] if local else key
            weights = (query.w, query.s, key.w, key.s, value.w, value.s)
            buffers = (a, self.qx, self.sx, query.out, key.out, value.out)
            check(
                self.fusion.qkv_projection(
                    *(t.data_ptr() for t in (*weights, *buffers)),
                    query.rows,
                    key.rows,
                    value.rows if local else 0,
                    self.cstream,
                )
            )
            q, k, v = (p.out.view(-1, width) for p in (query, key, value))
        else:
            q = linear(a, layer["attn_q"]).view(16, width)
            k = linear(a, layer["attn_k"]).view(-1, width)
            v = linear(a, layer["attn_v"]).view(-1, width) if local else k
        keys, values = self.kv[i]
        if "qkv" in self.fusions:
            query = torch.empty_like(q)
            args = (
                q,
                k,
                v,
                layer["attn_q_norm"],
                layer["attn_k_norm"],
                *self.angles[local],
                self.pos,
                query,
                keys,
                values,
            )
            check(
                self.fusion.fused_qkv_cache(
                    *(t.data_ptr() for t in args), len(keys), width, k.size(0), self.cstream
                )
            )
            q = query
        else:
            q = self.rope(norm(q, layer["attn_q_norm"]), local)
            k = self.rope(norm(k, layer["attn_k_norm"]), local)
            slot = self.pos.remainder(len(keys))
            keys.index_copy_(0, slot, k.half().unsqueeze(0))
            values.index_copy_(0, slot, norm(v).half().unsqueeze(0))
        y = torch.empty_like(q)
        check(
            lib.attention_position(
                q.data_ptr(),
                keys.data_ptr(),
                values.data_ptr(),
                y.data_ptr(),
                width,
                len(keys),
                self.pos.data_ptr(),
                self.normalize_first,
                self.cstream,
            )
        )
        if residual is not None:
            return self.project_with_residual(y, layer, residual)
        return self.vector_norm(linear(y.flatten(), layer["attn_output"]), layer["post_attention_norm"])

    def shared(self, x, layer):
        if not self.dynamic or not self.fusions.intersection(("rms", "gate")):
            return super().shared(x, layer)
        gate, up = (layer["ffn_gate"], layer["ffn_up"])
        w = layer["ffn_norm"]
        if "rms" in self.fusions:
            check(
                self.fusion.norm_q(
                    x.data_ptr(),
                    w.data_ptr(),
                    self.qx.data_ptr(),
                    self.sx.data_ptr(),
                    False,
                    self.cstream,
                )
            )
        else:
            a = norm(x, w)
            check(
                self.fusion.quant_only(
                    a.data_ptr(), self.qx.data_ptr(), self.sx.data_ptr(), self.cstream
                )
            )
        if "gate" in self.fusions:
            args = (gate.w, gate.s, up.w, up.s, self.qx, self.sx, up.out)
            check(
                self.fusion.fused_shared_gate_up(
                    *(t.data_ptr() for t in args), up.rows, up.cols, self.cstream
                )
            )
            product = up.out
        else:
            for w in (gate, up):
                args = (w.w, w.s, self.qx, self.sx, w.out)
                check(
                    self.fusion.gemv_prequantized(
                        *(t.data_ptr() for t in args), w.rows, w.cols, self.cstream
                    )
                )
            product = gelu(gate.out) * up.out
        return self.vector_norm(linear(product, layer["ffn_down"]), layer["post_ffw_norm_1"])

    def route(self, x, layer):
        if not self.dynamic or not self.fusions.intersection(("router", "router_parallel")):
            return super().route(x, layer)
        weights = torch.empty(8, device="cuda")
        ids = torch.empty(8, device="cuda", dtype=torch.long)
        args = (
            x,
            layer["ffn_gate_inp.scale"],
            layer["ffn_gate_inp"],
            layer["ffn_down_exps.scale"],
            weights,
            ids,
        )
        if "router_parallel" in self.fusions:
            args = (*args, self.router_activation, self.router_scores)
            check(self.fusion.router_parallel(*(t.data_ptr() for t in args), self.cstream))
        else:
            check(self.fusion.router(*(t.data_ptr() for t in args), self.cstream))
        return (weights, ids)

    def finish_layer(self, x, shared, routed, layer):
        if not self.dynamic or "residual" not in self.fusions:
            return super().finish_layer(x, shared, routed, layer)
        out = torch.empty_like(x)
        args = (x, shared, routed, layer["post_ffw_norm"], layer["layer_output_scale"], out)
        check(self.fusion.finish_layer(*(t.data_ptr() for t in args), self.cstream))
        return out

    def prepare(self, fixed_length):
        self.require_stream()
        if self.loop or hasattr(self, "graph"):
            raise ValueError("request graph already prepared")
        self.capture(suppress_eog=fixed_length)
        check(
            lib.request_graph(
                self.graph.raw_cuda_graph(),
                self.request.data_ptr(),
                self.token_id.data_ptr(),
                self.result.data_ptr(),
                C.byref(self.loop),
            )
        )

    def launch(self, count, stop=False):
        self.require_stream()
        if (
            self.pending_stop is not None
            or not self.seeded
            or (not self.loop)
            or (not 1 <= count <= self.capacity - self.position)
        ):
            raise ValueError("invalid device decode request")
        check(
            lib.run_request(
                self.loop, self.request.data_ptr(), count, self.result.numel(), stop, self.cstream
            )
        )
        self.has_result = True
        if stop:
            self.pending_stop = count
        else:
            self.position += count

    def reset(self):
        super().reset()
        self.pending_stop = None
        self.has_result = False
        self.draw_origin = None
        self.seeded = False

    def step(self, token, output=True):
        if self.pending_stop is not None:
            raise ValueError("collect the pending request before stepping")
        self.has_result = False
        self.seeded = False
        return super().step(token, output)

    def collect(self):
        self.require_stream()
        if not self.has_result:
            raise ValueError("no result in the current request")
        count = int(self.request[0].item())
        if self.pending_stop is not None:
            if not 1 <= count <= self.pending_stop:
                raise RuntimeError("invalid result from conditional graph")
            self.position += count
            self.pending_stop = None
        return self.result[:count].tolist()


class OverlapDecoder(RequestDecoder):
    def __init__(self, slots, context, normalize_first, fusions=(), sampled=False):
        super().__init__(slots, context, normalize_first, fusions, sampled)
        self.transfer = torch.cuda.Stream()
        self.fences = [(torch.cuda.Event(), torch.cuda.Event()) for _ in self.layers]
        for ready, copied in self.fences:
            ready.record(self.stream)
            copied.record(self.stream)
        self.layer_fences = {
            id(layer): pair for layer, pair in zip(self.layers, self.fences, strict=True)
        }

    def graph_ffn(self, x, layer):
        pool = layer["pool"]
        weights, ids = self.route(x, layer)
        q5 = layer["down_type"] == Q.Q5_1
        ready, copied = self.layer_fences[id(layer)]
        check(
            lib.start_fills(
                ids.data_ptr(),
                pool.capacity,
                pool.state.data_ptr(),
                *pool.host_addr,
                *(v.data_ptr() for v in pool.gpu),
                q5,
                ready.cuda_event,
                copied.cuda_event,
                self.cstream,
                self.transfer.cuda_stream,
            )
        )
        if hasattr(self, "after_demand"):
            self.after_demand(x, layer)
        shared = self.shared(x, layer)
        a = self.vector_norm(x, layer["pre_ffw_norm_2"])
        buffers = (*pool.gpu, a, self.act, self.down, self.qx, self.sx)
        for misses in (False, True):
            check(
                lib.expert_partition(
                    pool.state.data_ptr(),
                    *(v.data_ptr() for v in buffers),
                    layer["cpu_reference"],
                    q5,
                    misses,
                    copied.cuda_event,
                    self.cstream,
                )
            )
        routed = self.vector_norm((self.down * weights[:, None]).sum(0), layer["post_ffw_norm_2"])
        return self.finish_layer(x, shared, routed, layer)
