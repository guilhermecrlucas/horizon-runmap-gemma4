import ctypes as C
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from .layers import Slots
from .operators import Operators
from .paths import BIN, abi
from .weights import check
from .workspace import ArenaPrefill

P, I = (C.c_void_p, C.c_int)
DENSE = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
PARAMS = (
    "attn_norm",
    "attn_q_norm",
    "attn_k_norm",
    "post_attention_norm",
    "ffn_norm",
    "post_ffw_norm_1",
    "ffn_gate_inp.scale",
    "ffn_gate_inp",
    "ffn_down_exps.scale",
    "pre_ffw_norm_2",
    "post_ffw_norm_2",
    "post_ffw_norm",
    "layer_output_scale",
)


class Matrix(C.Structure):
    _fields_ = [
        ("codes", P),
        ("scales", P),
        ("storage", P),
        ("rows", I),
        ("cols", I),
        ("vector_layout", I),
        ("method", I),
    ]


class Layer(C.Structure):
    _fields_ = (
        [("dense", Matrix * 7)]
        + [(f"param_{i}", P) for i in range(len(PARAMS))]
        + [
            ("key", P),
            ("value", P),
            ("saved", P),
            ("state", P),
            ("host", P * 2),
            ("gpu", P * 2),
            ("fetched", P),
            ("finished", P),
            ("slots", I),
            ("overwritten_slots", I),
            ("down_type", I),
        ]
    )


class Functions(C.Structure):
    _fields_ = [
        (name, P)
        for name in (
            "matrix",
            "attention",
            "embed",
            "map",
            "fetch",
            "restore",
            "gemv",
            "unpack",
            "vec_unpack",
            "blas",
        )
    ]


class Aux(C.Structure):
    _fields_ = [
        (key, P)
        for key in ("ctx", "norm", "geglu", "reduce", "convert", "converted_host", "converted_device")
    ] + [("stock", I)]


class Plan(C.Structure):
    _fields_ = (
        [("fn", Functions), ("layers", Layer * 30), ("residual", P * 64), ("cos", P * 2), ("sin", P * 2)]
        + [
            (key, P)
            for key in (
                "positions",
                "mask",
                "local_k",
                "local_v",
                "group_in",
                "group_ids",
                "group_out",
                "mix",
                "attended",
                "shared",
                "token_pos",
                "token_id",
                "output_norm",
                "logits",
                "head_w",
                "head_s",
                "head_q",
                "head_scale",
                "head_out",
                "ctx",
                "blas_handle",
                "embedding",
                "host_input",
                "device_input",
                "device_directory",
                "saved_directory",
                "host_directory",
                "host_table",
                "device_table",
                "stages",
                "compute",
                "transfer",
                "ready",
            )
        ]
        + [
            ("capacity", I),
            ("group_size", I),
            ("fetch_bytes", C.c_uint64),
            ("restore_bytes", C.c_uint64),
        ]
    )


def address(fn):
    return C.cast(fn, P).value


def install(stack, context, slots, fixed):
    from . import dense_layer
    from .composition import install as original
    from .dense import lib as headlib
    from .layout import library

    parent = dense_layer.FastLayer
    reserved = []

    class NativePrefill(parent):
        layer_threshold = 159  # Inclusive short path. Native starts at 160.
        long_workspace_mib = 448

        def warmup(self):
            m = self.model
            self.layer_enabled = True
            if len(reserved) != 1:
                raise RuntimeError("packed prefill reservation")
            self.phase_storage = reserved.pop()
            ArenaPrefill.warmup(self)
            self.native = abi(C.CDLL(str(BIN / "prefill-compat.dll")))
            self.native.prefill_request.argtypes = [
                C.POINTER(Plan),
                P,
                I,
                C.c_bool,
                C.c_char_p,
                C.c_size_t,
            ]
            self.native.prefill_plan_size.restype = C.c_size_t
            if self.native.prefill_plan_size() != C.sizeof(Plan):
                raise RuntimeError("native plan ABI")
            self.native_plan = p = Plan()
            self.keep = []

            def handle(t):
                self.keep.append(t)
                return t._cdata

            bank = Slots(self)
            from .staging import take

            bank.take = partial(take, bank)

            def buffer(name, shape, dtype):
                t = bank.take(shape, dtype)
                setattr(p, name, handle(t))
                return t

            stage_base = {}
            for parity in range(2):
                for plane, stride in enumerate((1408 * 1584, 2816 * 22 * 34)):
                    stage = take(bank, (stride * 128 + 512,), torch.uint8)
                    stage[-512:].zero_()
                    stage_base[parity, plane] = stage.data_ptr()
                    self.keep.append(stage)
            group = 2048
            buffer("group_out", (group * 8 * 2816,), torch.float32)
            self.group_size = group
            self.residual = [bank.take((512, 2816), torch.float16) for _ in range(64)]
            for i, t in enumerate(self.residual):
                p.residual[i] = handle(t)
            table = np.empty((2, 2, 128), dtype=np.uintp)
            for parity in range(2):
                for plane, bytes_ in enumerate((1408 * 1584, 2816 * 22 * 34)):
                    for eid in range(128):
                        table[parity, plane, eid] = stage_base[parity, plane] + eid * bytes_
            self.stage_ptrs = table
            p.stages = table.ctypes.data
            p.group_size = group
            buffer("mask", (32768 * 512,), torch.float16)
            for name in ("local_k", "local_v"):
                buffer(name, (1536, 8, 256), torch.float16)
            for name, shape, dtype in (
                ("group_in", (group, 2816), torch.float32),
                ("group_ids", (group, 8), torch.int32),
                ("mix", (group, 8), torch.float32),
                ("attended", (group, 2816), torch.float32),
                ("shared", (group, 2816), torch.float32),
            ):
                buffer(name, shape, dtype)
            workspace = bank.take((64 << 20,), torch.uint8)
            self.operator = Operators(stack, workspace, m.cstream)
            p.ctx = self.operator.ctx
            self.projection = library()
            self.aux = Aux()
            self.native.prefill_aux_size.restype = C.c_size_t
            if self.native.prefill_aux_size() != C.sizeof(self.aux):
                raise RuntimeError("native auxiliary ABI")
            self.native.prefill_request_fused.argtypes = [
                C.POINTER(Plan),
                C.POINTER(type(self.aux)),
                P,
                I,
                C.c_bool,
                C.c_char_p,
                C.c_size_t,
            ]
            self.aux.ctx = self.operator.ctx
            self.aux.stock = 1
            for key in ("norm", "geglu", "reduce"):
                setattr(self.aux, key, address(getattr(self.operator.lib, "prefill_" + key)))
            self.aux.convert = address(self.projection.convert_cache)
            self.blas = abi(C.CDLL(str(BIN / "blas-gemm.dll")))
            self.b3 = C.CDLL(str(BIN / "planar/blas.dll"))
            tmp = bank.take((4 << 20,), torch.uint8)
            self.b3.init_blas.argtypes = [C.POINTER(P), P, P]
            self.b3.free_blas.argtypes = [P]
            h = P()
            check(self.b3.init_blas(C.byref(h), tmp.data_ptr(), m.cstream))
            stack.callback(self.b3.free_blas, h)
            p.blas_handle = h.value
            self.raw_ops = C.CDLL(self.ops._name)
            fn = (
                self.operator.lib.prefill_matrix,
                self.operator.lib.prefill_attention,
                self.lib.embed_prompt,
                self.resident.resident_map,
                self.fetcher.fetch_layer,
                self.install.copy_dest,
                headlib.gemv,
                self.raw_ops.dense_weights,
                self.projection.vec_unpack,
                self.blas.prefill_cublas,
            )
            p.fn = Functions(*(address(f) for f in fn))
            storage = {}
            for key in DENSE:
                size = max((w.rows * w.cols for layer in m.layers if (w := layer.get(key)) is not None))
                storage[key] = bank.take((size,), torch.float16)
            self.packed_inputs = bank.take((32768,), torch.int32)
            self.directories = bank.take((30, 128), torch.int32)
            self.table = bank.take((30, 2, 128), torch.int64)
            if any(
                (
                    span[1].untyped_storage().data_ptr()
                    != self.workspace_bank.untyped_storage().data_ptr()
                    for span in bank.free
                )
            ):
                raise RuntimeError("native workspace spans multiple device banks")
            self.borrowed = sorted(bank.borrowed)
            overwritten_slots = [0] * len(m.pools)
            for i, view, used in bank.free:
                if used:
                    plane = next(t for t in m.pools[i].gpu if t.data_ptr() == view.data_ptr())
                    stride = plane[0].nbytes
                    overwritten_slots[i] = max(overwritten_slots[i], (used + stride - 1) // stride)
            self.borrowed_bytes = sum((used for _, _, used in bank.free))
            for i, (info, pool) in enumerate(zip(m.layers, m.pools, strict=True)):
                target = p.layers[i]
                for j, key in enumerate(DENSE):
                    w = info.get(key)
                    if w is not None:
                        method = 1
                        target.dense[j] = Matrix(
                            handle(w.w),
                            handle(w.s),
                            handle(storage[key]),
                            w.rows,
                            w.cols,
                            int(w.w.data_ptr() in m.vector_width),
                            method,
                        )
                for j, key in enumerate(PARAMS):
                    setattr(target, f"param_{j}", handle(info[key]))
                target.key, target.value = map(handle, m.kv[i])
                target.saved, target.state = (handle(self.saved[i]), handle(pool.state))
                target.host[:] = [t.data_ptr() for t in pool.host]
                target.gpu[:] = [t.data_ptr() for t in pool.gpu]
                self.fetched[i].record(m.stream)
                self.finished[i].record(m.stream)
                target.fetched, target.finished = (
                    self.fetched[i].cuda_event,
                    self.finished[i].cuda_event,
                )
                target.slots, target.overwritten_slots, target.down_type = (
                    pool.capacity,
                    overwritten_slots[i],
                    int(info["down_type"]),
                )
            self.ready.record(m.stream)
            p.ready = self.ready.cuda_event
            for local in (False, True):
                p.cos[local], p.sin[local] = map(handle, m.angles[local])
            for name, t in (
                ("positions", m.arange),
                ("token_pos", m.pos),
                ("token_id", m.token_id),
                ("output_norm", m.output_norm),
            ):
                setattr(p, name, handle(t))
            p.head_w, p.head_s, p.head_q, p.head_scale, p.head_out = [
                t.data_ptr() for t in (m.head.w, m.head.s, m.head.q, m.head.sc, m.head.out)
            ]
            p.embedding = m.mapped.value
            self.host_inputs = torch.empty(32768, dtype=torch.int32, pin_memory=True)
            self.device_inputs = self.packed_inputs
            self.saved_dir = torch.empty_like(self.host_dir, pin_memory=True)
            (
                p.host_input,
                p.device_input,
                p.device_directory,
                p.saved_directory,
                p.host_directory,
                p.host_table,
                p.device_table,
            ) = [
                t.data_ptr()
                for t in (
                    self.host_inputs,
                    self.device_inputs,
                    self.directories,
                    self.saved_dir,
                    self.host_dir,
                    self.host_table,
                    self.table,
                )
            ]
            p.compute, p.transfer, p.capacity = (m.cstream, self.transfer.cuda_stream, m.capacity)
            self.plan_error = C.create_string_buffer(1024)
            self.native_failed = False

        def first(self, ids, fixed):
            m = self.model
            if getattr(self, "native_failed", False):
                raise RuntimeError("Recreate the session after the native failure")
            if not self.layer_enabled or len(ids) <= self.layer_threshold:
                return super().first(ids, fixed)
            m.require_stream()
            a = np.asarray(ids)
            if (
                m.position
                or m.pending_stop is not None
                or a.ndim != 1
                or (not 0 < len(a) <= m.capacity)
                or (a.dtype.kind not in "ui")
                or (a.min() < 0)
                or (a.max() >= 262144)
            ):
                raise ValueError("Invalid native prefill IDs or state")
            a = np.ascontiguousarray(a, dtype=np.int32)
            logits = torch.empty_like(m.head.out)
            self.native_plan.logits = logits._cdata
            with torch.cuda.use_mem_pool(self.workspace_pool):
                args = (a.ctypes.data, len(a), fixed, self.plan_error, 1024)
                rc = self.native.prefill_request_fused(
                    C.byref(self.native_plan), C.byref(self.aux), *args
                )
            if rc:
                self.native_failed = True

                def failed(*args, **kwargs):
                    raise RuntimeError("Native prefill failure invalidated the session")

                for name in ("reset", "step", "launch", "collect", "require_stream"):
                    setattr(m, name, failed)
                raise RuntimeError(
                    f"Native prefill error {rc}: {self.plan_error.value.decode(errors='replace')}"
                )
            self.expert_fetch_bytes = self.native_plan.fetch_bytes
            self.expert_restore_bytes = self.native_plan.restore_bytes
            m.position, m.seeded, m.has_result = (len(a), True, False)
            return logits

    with ExitStack() as setup:
        setup.enter_context(patch.object(dense_layer, "FastLayer", NativePrefill))
        from . import history

        packed = history.packed_storage

        @contextmanager
        def with_workspace(s, c):
            size = NativePrefill.long_workspace_mib * 2**20 + 512
            with packed(s, c, workspace_bytes=size) as area:
                reserved.append(area)
                yield

        setup.enter_context(patch.object(history, "packed_storage", with_workspace))
        return original(stack, context, slots, fixed)
