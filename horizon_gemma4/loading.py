"""Build private Gemma weights, publish only after the entire stream is verified."""

import ctypes as C
import os
from contextlib import contextmanager

import numpy as np
import torch
from gguf import GGMLQuantizationType as Q

from .paths import SIZE
from .source import HEADER_BYTES, WINDOW, Stream, guarded, header, inventory
from .transfer import host_specs, transfer


@contextmanager
def opening(path, trace):
    with guarded(path) as file:
        if os.fstat(file.fileno()).st_size != SIZE:
            raise ValueError("Unexpected Gemma GGUF size")
        stream = trace.source = Stream(file)
        trace.mark("gguf_open")
        with trace.scratch(HEADER_BYTES):
            tensors = inventory(header(stream))
        trace.useful = sum(t.nbytes for t in tensors)
        trace.mark("metadata", tensors=len(tensors))
        yield Loader(stream, tensors, trace)
        if not stream.verified:
            raise RuntimeError("Cannot publish unauthenticated weights")


def target(model, name):
    if name.startswith("blk."):
        _, index, name = name.split(".", 2)
        return model.layers[int(index)], name.removesuffix(".weight")
    return vars(model), name.removesuffix(".weight")


class Loader:
    def __init__(self, stream, tensors, trace):
        self.stream, self.tensors, self.trace = stream, tensors, trace

    def load(self, model, bank, factory, pack, unpack):
        import psutil

        trace = self.trace
        trace.bank = bank
        specs = tuple(host_specs(self.tensors))
        required = sum((int(np.prod(shape)) + 511) & -512 for _, _, shape in specs)
        if psutil.virtual_memory().available < required + (4 << 30) + (256 << 20):
            raise MemoryError("Insufficient available RAM for mapped weights and load headroom")
        trace.mark("host_alloc_begin", planned_bytes=required)
        trace.operation = "allocate"
        bank.allocate(specs)
        trace.mark("host_allocated", arenas=len(bank.regions))
        model.host_bank = bank
        model.fused_layout = trace.mode == "D"
        for t in self.tensors:
            dst, key = target(model, t.name)
            if key in ("ffn_gate_up_exps", "ffn_down_exps"):
                dst[key] = bank[t.name]
                if key == "ffn_down_exps":
                    dst["down_type"] = Q(t.kind)
            elif key == "token_embd":
                model.embed_stride = t.packed[-1]
                model.mapped = C.c_void_p(bank[t.name].device_ptr)

        def send(t, offset, w, s):
            dst, key = target(model, t.name)
            if key == "token_embd":
                key = "head"
            if offset == 0:
                dst[key] = factory(None, t.shape[::-1])
            dense = dst[key]
            dense.w.narrow(0, offset, len(w)).copy_(torch.from_numpy(w))
            dense.s.narrow(0, offset, len(s)).copy_(torch.from_numpy(s))

        if trace.mode == "B":
            small = self.mapped(model, bank, factory)
        else:
            small = transfer(self.stream, self.tensors, bank, send, trace)
        if not self.stream.verified:
            raise RuntimeError("Unauthenticated parameters")
        trace.mark("sha_verified", sha256=self.stream.digest.hexdigest())
        trace.operation = "small_weights"
        with trace.scratch(sum(v.nbytes for v in small.values())):
            for name, data in small.items():
                self.small_weight(model, name, data, pack, unpack)
        trace.mark("dense_loaded_all")
        trace.operation = "gpu_setup"

    def small_weight(self, model, name, data, pack, unpack):
        dst, key = target(model, name)
        if key != "ffn_gate_inp" and "norm" not in key:
            dst[key] = torch.from_numpy(data).cuda()
            self.trace.h2d += data.nbytes
            return
        # One small matrix at a time. Include both sort permutations, abs,
        # gathered float values and packed Q8 scratch in the bound.
        with self.trace.scratch(data.size * (32 if "norm" in key else 2)):
            perm = np.argsort(abs(data), kind="stable") if "norm" in key else None
            packed = pack(data[perm] if perm is not None else data, Q.Q8_0)
            raw = torch.from_numpy(packed).cuda()
            self.trace.h2d += packed.nbytes
            if self.trace.mode != "D":
                model.raw.append(raw)
            decoded = unpack(raw.data_ptr(), Q.Q8_0, data.shape)
            if perm is not None:
                inverse = np.argsort(perm)
                decoded = decoded[torch.from_numpy(inverse).cuda()]
                self.trace.h2d += inverse.nbytes
            dst[key] = decoded.float() if decoded.ndim == 1 else decoded

    def mapped(self, model, bank, factory):
        """B only. Retain the preview's mapped reader and full dense copies."""
        from gguf import GGUFReader

        buf = memoryview(bytearray(WINDOW))
        stream = self.stream
        while stream.position < stream.size:
            stream.read(buf[: stream.size - stream.position])
        stream.finish()
        del buf
        stream.file.seek(0)
        from .ram import mapped_pages

        reader = GGUFReader(stream.file)
        if self.trace.path:
            self.trace.mark("mapped_start", mapped_resident_bytes=mapped_pages(reader.data))
        small = {}
        for t in reader.tensors:
            dst, key = target(model, t.name)
            if t.name in bank.planes:
                np.copyto(bank[t.name]._array(), t.data)
                if key != "token_embd":
                    self.trace.expert_bytes += t.data.nbytes
                    continue
                key = "head"
            if t.tensor_type == Q.Q8_0:
                dst[key] = factory(t.data, tuple(map(int, t.shape[::-1])))
                self.trace.h2d += t.data.nbytes
                self.trace.dense_bytes += t.data.nbytes
            else:
                small[t.name] = t.data.copy()
        if self.trace.path:
            self.trace.mark(
                "mapped_weights_loaded", mapped_resident_bytes=mapped_pages(reader.data)
            )
        return small
