"""Byte-preserving A2 and A3 transforms on bounded, whole-row windows."""

import numpy as np

from .source import WINDOW

VECTOR = ("attn_q", "attn_k", "attn_v", "attn_output")


def host_specs(tensors):
    for t in tensors:
        if t.name == "token_embd.weight":
            yield "embedding", t.name, t.packed
        elif t.name.endswith("_exps.weight"):
            yield t.kind, t.name, t.packed


def planar(src, dst):
    a = src.reshape(-1, 88, 24)
    b = dst.reshape(len(a), 2112)
    for lo, hi, part in (
        (0, 1408, slice(8, 24)),
        (1408, 1760, slice(4, 8)),
        (1760, 2112, slice(0, 4)),
    ):
        b[:, lo:hi].reshape(len(a), 88, -1)[:] = a[:, :, part]


def split(src, scratch, vector):
    rows, blocks, _ = src.shape
    count = rows * blocks
    codes = scratch[: count * 32].reshape(rows, blocks, 32)
    scales = scratch[count * 32 : count * 34].reshape(count, 2)
    scales[:] = src[:, :, :2].reshape(count, 2)
    full = blocks // 16 * 16 if vector else 0
    if full:
        # 16 Q8 blocks = 128 words. Keep bytes within each word together.
        words = src[:, :full, 2:].reshape(rows, -1, 4, 4, 8, 4)
        codes[:, :full].reshape(rows, -1, 4, 8, 4, 4)[:] = words.transpose(0, 1, 3, 4, 2, 5)
    codes[:, full:] = src[:, full:, 2:]
    return codes.reshape(count, 32), scales


def _load_dense(stream, t, bank, send, trace, source, output):
    width = t.packed[-1]
    rows = len(source) // width
    if not rows:
        raise ValueError("Dense row exceeds input window")
    key = t.name.split(".")[-2]
    vector = trace.mode == "D" and key in VECTOR
    target = bank[t.name]._array() if t.name == "token_embd.weight" else None
    for i in range(0, t.shape[1], rows):
        n = min(rows, t.shape[1] - i)
        raw = target[i : i + n] if target is not None else source[: n * width]
        stream.read(memoryview(raw).cast("B"))
        w, s = split(raw.reshape(n, -1, 34), output, vector)
        # Both copies are blocking. No window can be reused by a pending DMA.
        send(t, i * (width // 34), w, s)
        trace.h2d += w.nbytes + s.nbytes
    trace.dense_bytes += t.nbytes


def _load_expert(stream, t, bank, trace, source):
    dst = bank[t.name]._array().reshape(-1)
    if t.kind == 7 and trace.mode == "D":
        size = len(source) // 2112 * 2112
        if not size or t.nbytes % 2112:
            raise ValueError("Invalid A2 geometry")
        for i in range(0, len(dst), size):
            part = dst[i : i + size]
            raw = source[: len(part)]
            stream.read(memoryview(raw))
            planar(raw, part)
    else:
        for i in range(0, len(dst), len(source)):
            stream.read(memoryview(dst[i : i + len(source)]))
    trace.expert_bytes += t.nbytes


def transfer(stream, tensors, bank, send, trace, window=WINDOW):
    """Write unpublished storage. Defer native float conversion until the final SHA passes."""
    if not 32 <= window <= WINDOW:
        raise ValueError("Invalid read window")
    floats = sum(t.nbytes for t in tensors if t.kind == 0)
    with trace.scratch(window * 2 + floats):
        raw = np.empty(window, np.uint8)
        output = np.empty_like(raw)
        pending = np.empty(floats, np.uint8)
        small = {}
        pos = 0
        for t in tensors:
            gap = t.offset - stream.position
            if not 0 <= gap < 32:
                raise ValueError("Unexpected GGUF padding")
            if gap:
                stream.read(memoryview(raw[:gap]))
            if t.kind == 0:
                part = pending[pos : pos + t.nbytes]
                stream.read(memoryview(part))
                small[t.name] = part.view("<f4").reshape(t.shape[::-1])
                pos += t.nbytes
            elif t.name.endswith("_exps.weight"):
                trace.operation = (
                    "expert_a2" if trace.mode == "D" and t.kind == 7 else "expert_direct"
                )
                if not trace.expert_bytes:
                    trace.mark("experts_begin")
                _load_expert(stream, t, bank, trace, raw)
            elif t.kind == 8 and len(t.shape) == 2:
                trace.operation = (
                    "dense_a3"
                    if trace.mode == "D" and t.name.split(".")[-2] in VECTOR
                    else "dense_q8"
                )
                if not trace.dense_bytes:
                    trace.mark("dense_begin")
                _load_dense(stream, t, bank, send, trace, raw, output)
            else:
                raise ValueError(f"Unexpected GGUF tensor {t.name}")
        tail = stream.size - stream.position
        if not 0 <= tail < 32:
            raise ValueError("Invalid GGUF tail")
        if tail:
            stream.read(memoryview(raw[:tail]))
        trace.operation = "verify"
        stream.finish()
        trace.mark("experts_loaded")
        trace.mark("dense_q8_loaded")
        return small
