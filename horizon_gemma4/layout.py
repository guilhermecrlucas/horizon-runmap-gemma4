import ctypes as C
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .host_bank import HostBank
from .paths import BIN
from .transfer import VECTOR, planar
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


def _transpose(w):
    words = w.w.cpu().numpy().view(np.int32).reshape(w.rows, w.cols // 4)
    n = words.shape[1] // 128 * 128
    vec = words[:, :n].reshape(w.rows, -1, 4, 32).transpose(0, 1, 3, 2).copy()
    words[:, :n] = vec.reshape(w.rows, n)
    w.w.copy_(torch.from_numpy(words.view(np.uint8).reshape(w.w.shape)))


def projections(m, op):
    m.vector_width = {}
    for layer in m.layers:
        for key in VECTOR:
            w = layer.get(key)
            if w is None:
                continue
            if not m.fused_layout:
                with m.loader.trace.scratch(w.w.nbytes * 2):
                    _transpose(w)
                m.loader.trace.h2d += w.w.nbytes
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

    m.stream.synchronize()
    if not m.fused_layout:
        with m.loader.trace.scratch(704 * 88 * 24):
            scratch = np.empty((704, 88, 24), np.uint8)
            for layer, pool in zip(m.layers, m.pools, strict=True):
                if layer["down_type"] == Q.Q5_1:
                    dst = pool.host[1]._array().reshape(-1, 88, 24)
                    for start in range(0, len(dst), 704):
                        part = dst[start:start + 704]
                        np.copyto(scratch[:len(part)], part)
                        planar(scratch[:len(part)], part)
    from .graph import lib

    own = hasattr(m, "fills")
    original_fill, original_partition = (
        (m.fills, m.partition) if own else (lib.start_fills, lib.expert_partition)
    )

    def partition(*args):
        return (op.partition10 if args[9] else original_partition)(*args)

    m.fills, m.partition = original_fill, partition
    if not own:
        stack.enter_context(patch.object(lib, "expert_partition", partition))


def enable(stack, loader, in_place=False):
    from . import dense_layer, history

    bank = HostBank(cuda, torch.cuda.synchronize, loader.trace)
    stack.callback(bank.close)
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
                self.loader, self.host_bank = loader, bank
                super().__init__(*args)
                loader.trace.mark("repack_begin", fused=self.fused_layout)
                projections(self, op)
                loader.trace.mark("projections_ready")
                expert_layout(self, op, stack, in_place)
                loader.trace.mark("repack_end")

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
