import ctypes as C
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .paths import BIN
from .weights import check, cuda, ptr


def library():
    down = C.CDLL(str(BIN / "planar" / "down.dll"))
    vec = C.CDLL(str(BIN / "planar" / "projection.dll"))
    op = SimpleNamespace(
        partition10=down.partition10,
        convert_cache=down.convert_cache,
        vec_qkv=vec.vec_qkv,
        vec_output=vec.vec_output,
        vec_unpack=vec.vec_unpack,
    )
    op.vec_qkv.argtypes = [ptr] * 12 + [C.c_int] * 3 + [ptr]
    op.vec_output.argtypes = [ptr] * 6 + [C.c_int, C.c_int, ptr]
    op.vec_unpack.argtypes = [ptr] * 3 + [C.c_int, C.c_int, ptr]
    op.convert_cache.argtypes = [ptr, C.c_int, C.c_bool, ptr]
    op.partition10.argtypes = [ptr] * 8 + [C.c_bool] * 3 + [ptr] * 2
    return op


def projections(m, op):
    m.vector_width = {}
    for layer in m.layers:
        for key in ("attn_q", "attn_k", "attn_v", "attn_output"):
            w = layer.get(key)
            if w is None:
                continue
            words = w.w.cpu().numpy().view(np.int32).reshape(w.rows, w.cols // 4)
            n = words.shape[1] // 128 * 128
            vec = words[:, :n].reshape(w.rows, -1, 4, 32).transpose(0, 1, 3, 2).copy()
            words[:, :n] = vec.reshape(w.rows, n)
            w.w.copy_(torch.from_numpy(words.view(np.uint8).reshape(w.w.shape)))
            m.vector_width[w.w.data_ptr()] = w.cols

            def gemv(a, w=w):
                check(
                    op.vec_output(
                        *(t.data_ptr() for t in (w.w, w.s, a, w.out, w.q, w.sc)),
                        w.rows,
                        w.cols,
                        m.cstream,
                    )
                )
                return w.out

            w.gemv = gemv
    m.fusion.qkv_projection = op.vec_qkv


def expert_layout(m, op, stack, in_place=False):
    from gguf import GGMLQuantizationType as Q

    m.planar_sources = []
    addresses = {}
    m.stream.synchronize()
    scratch = np.empty((704, 88, 24), np.uint8)
    for l, p in zip(m.layers, m.pools, strict=True):
        if l["down_type"] != Q.Q5_1:
            continue
        src = p.host[1].numpy().reshape(-1, 88, 24)
        packed = p.host[1]
        dst = packed.numpy().reshape(-1, 88 * 24)
        for start in range(0, len(dst), 704):
            a = src[start : start + 704]
            np.copyto(scratch[: len(a)], a)
            a = scratch[: len(a)]
            b = dst[start : start + 704]
            for left, right, part in [
                (0, 1408, slice(8, 24)),
                (1408, 1760, slice(4, 8)),
                (1760, 2112, slice(0, 4)),
            ]:
                b[:, left:right].reshape(len(b), 88, -1)[:] = a[:, :, part]
        address = ptr()
        check(cuda.cudaHostGetDevicePointer(C.byref(address), packed.data_ptr(), 0))
        addresses[p.host_addr[1]] = address.value
        m.planar_sources.append((p, packed))
    from .graph import lib

    own = hasattr(m, "fills")
    original_fill, original_partition = (
        (m.fills, m.partition) if own else (lib.start_fills, lib.expert_partition)
    )

    def fills(ids, cap, state, gate, down, *rest):
        return original_fill(ids, cap, state, gate, addresses.get(down, down), *rest)

    def partition(*args):
        return (op.partition10 if args[9] else original_partition)(*args)

    if own:
        m.fills, m.partition = (fills, partition)
    else:
        m.fills, m.partition = (fills, partition)
        stack.enter_context(patch.object(lib, "start_fills", fills))
        stack.enter_context(patch.object(lib, "expert_partition", partition))


def enable(stack, in_place=False):
    from . import dense_layer, history

    factory = history.decoder
    op = library()

    def decoder(*args):
        parent = factory(*args)

        class Candidate(parent):
            def experts(self, x, layer):
                from gguf import GGMLQuantizationType as Q

                from .weights import norm

                if not in_place or layer["down_type"] != Q.Q5_1:
                    return super().experts(x, layer)
                weights, ids = self.route(x, layer)
                pool = layer["pool"]
                ready, copied = self.layer_fences[id(layer)]
                check(
                    self.fills(
                        ids.data_ptr(),
                        pool.capacity,
                        pool.state.data_ptr(),
                        *pool.host_addr,
                        *(t.data_ptr() for t in pool.gpu),
                        True,
                        ready.cuda_event,
                        copied.cuda_event,
                        self.cstream,
                        self.transfer.cuda_stream,
                    )
                )
                a = norm(x, layer["pre_ffw_norm_2"])
                tensors = (pool.state, *pool.gpu, a, self.act, self.down, self.qx, self.sx)
                for miss in (False, True):
                    check(
                        self.partition(
                            *(t.data_ptr() for t in tensors),
                            layer["cpu_reference"],
                            True,
                            miss,
                            copied.cuda_event,
                            self.cstream,
                        )
                    )
                return norm((self.down * weights[:, None]).sum(0), layer["post_ffw_norm_2"])

            def __init__(self, *args):
                super().__init__(*args)
                projections(self, op)
                expert_layout(self, op, stack, in_place)

        return Candidate

    stack.enter_context(patch.object(history, "decoder", decoder))

    class Prefill(dense_layer.FastLayer):
        long_workspace_mib = 512

        def __init__(self, *args):
            super().__init__(*args)
            resident = C.CDLL(str(BIN / "planar" / "resident.dll"))
            resident.resident_group.argtypes = self.resident.resident_group.argtypes
            self.resident.resident_group = resident.resident_group
            guarded = C.CDLL(str(BIN / "planar" / "guarded.dll"))
            guarded.guarded_table.argtypes = self.table_op.argtypes
            self.table_op = guarded.guarded_table
            self.cache_encoded = False
            self.model.layout_owner = self
            original = self.ops.dense_weights
            widths = self.model.vector_width

            def unpack(w, s, y, n, st):
                if w in widths:
                    return op.vec_unpack(w, s, y, n, widths[w], st)
                return original(w, s, y, n, st)

            self.ops.dense_weights = unpack

        def first(self, ids, fixed):
            return super().first(ids, fixed)

    stack.enter_context(patch.object(dense_layer, "FastLayer", Prefill))
