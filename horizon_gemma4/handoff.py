"""Install the exact ranked slot layout with coalesced copy-engine transfers."""

import ctypes as C

import torch

from .dense import ptr
from .packed import PackedPrefill
from .paths import BIN


class DMAHandoff(PackedPrefill):
    def __init__(self, model, method):
        super().__init__(model, method)
        self.install = C.CDLL(str(BIN / "pipeline/handoff.dll"))
        self.install.rank_dest.argtypes = [ptr] * 3 + [C.c_int] * 2 + [ptr]
        self.install.copy_dest.argtypes = [ptr] * 5 + [C.c_int] * 3 + [ptr]
        self.dest_gpu = torch.empty((len(model.pools), 128), device="cuda", dtype=torch.int32)
        self.dest_host = torch.empty_like(self.dest_gpu, device="cpu", pin_memory=True)
        self.pool_index = {id(p): i for i, p in enumerate(model.pools)}
        self.pending = []
