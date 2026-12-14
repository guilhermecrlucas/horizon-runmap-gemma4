from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from unittest.mock import patch


def span(shape, dtype):
    return (prod(shape) * dtype.itemsize + 511) // 512 * 512


@dataclass
class Layout:
    planes: tuple
    shapes: tuple
    kv: tuple

    @property
    def strides(self):
        return tuple((prod(shape) for shape in self.planes))

    @property
    def static_bytes(self):
        return sum((span(*key) for key in (*self.shapes, *self.kv)))


@lru_cache(maxsize=4)
def layout(capacity):
    import torch
    from gguf import GGMLQuantizationType as Q
    from gguf import GGUFReader

    from .packing import MODEL

    planes = []
    shapes = []
    for t in GGUFReader(str(MODEL)).tensors:
        if t.name.endswith(("ffn_gate_up_exps.weight", "ffn_down_exps.weight")):
            index = int(t.name.split(".")[1])
            planes.append((index, "ffn_down_exps" in t.name, tuple(map(int, t.data.shape[1:]))))
        elif (
            len(t.shape) == 2
            and t.tensor_type == Q.Q8_0
            and (not t.name.endswith("ffn_gate_inp.weight"))
        ):
            blocks = prod(map(int, t.shape)) // 32
            shapes.extend([((blocks, 32), torch.uint8), ((blocks, 2), torch.uint8)])
    kv = (((min(capacity, 1024), 8, 256), torch.float16),) * 50 + (
        ((capacity, 2, 512), torch.float16),
    ) * 10
    return Layout(tuple((s for _, _, s in sorted(planes))), tuple(shapes), kv)


@contextmanager
def packed_storage(slots, capacity, *, workspace_bytes=0, external=None):
    import torch

    from . import dense as fast

    geom = layout(capacity)
    originals = Counter((((slots or 8, *shape), torch.uint8) for shape in geom.planes))
    originals.update(geom.kv)
    size = geom.static_bytes + sum((span((slots or 8, *shape), torch.uint8) for shape in geom.planes))
    if external is None:
        bank = torch.empty(size + workspace_bytes, device="cuda", dtype=torch.uint8)
        area = bank.narrow(0, size, workspace_bytes) if workspace_bytes else None
    else:
        bank, area = (external.packed, external.workspace)
        if bank.numel() != size or area.numel() != workspace_bytes:
            raise ValueError("Invalid virtual reservation geometry")
    offset = 0

    def take(shape, dtype):
        nonlocal offset
        length = prod(shape) * dtype.itemsize
        data = bank.narrow(0, offset, length).view(dtype).view(shape)
        offset += span(shape, dtype)
        return data

    class Dense(fast.Dense):
        def __init__(self, data, shape, scratch):
            self.rows, self.cols = shape
            blocks = data.reshape(-1, 34)
            self.w = take((len(blocks), 32), torch.uint8)
            self.s = take((len(blocks), 2), torch.uint8)
            self.w.copy_(torch.from_numpy(blocks[:, 2:].copy()))
            self.s.copy_(torch.from_numpy(blocks[:, :2].copy()))
            self.q, self.sc, self.stream = scratch
            self.out = torch.empty(self.rows, device="cuda")

    create = torch.empty

    def empty(*args, **kwargs):
        if (
            len(args) == 1
            and isinstance(args[0], (tuple, list))
            and (kwargs.get("device") == "cuda")
            and ("dtype" in kwargs)
        ):
            key = (tuple(args[0]), kwargs["dtype"])
            if originals[key]:
                originals[key] -= 1
                return take(*key)
        return create(*args, **kwargs)

    with patch.object(fast, "Dense", Dense), patch.object(torch, "empty", empty):
        yield area
    if offset != size or any(originals.values()):
        raise RuntimeError(f"persistent storage manifest mismatch: {offset}/{size}")
