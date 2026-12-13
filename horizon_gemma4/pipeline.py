"""Fetch all nonresident weights of L+1 while computing L on the previous banks."""

import ctypes as C

import torch

from .dense import ptr
from .handoff import DMAHandoff
from .prefill import NativePrefill
from .resident import OUT, ResidentPrefill


class LayerPipeline(ResidentPrefill, DMAHandoff):
    def __init__(self, model, method, guarded=False):
        super().__init__(model, method)
        self.fetcher = C.CDLL(str(OUT / "pipeline.dll"))
        self.fetcher.fetch_layer.argtypes = [ptr] * 4 + [C.c_int, ptr]
        self.table_lib = C.CDLL(str(OUT / "guarded.dll")) if guarded else self.fetcher
        self.table_op = self.table_lib.guarded_table if guarded else self.table_lib.table_group
        self.table_op.argtypes = self.lib.mmq_group.argtypes
        count = len(model.layers)
        self.directories = torch.empty((count, 128), device="cuda", dtype=torch.int32)
        self.host_dir = torch.empty_like(self.directories, device="cpu", pin_memory=True)
        self.table = torch.empty((count, 2, 128), device="cuda", dtype=torch.int64)
        self.host_table = torch.empty_like(self.table, device="cpu", pin_memory=True)
        self.ring = []
        self.fetched = [torch.cuda.Event() for _ in range(count)]
        self.finished = [torch.cuda.Event() for _ in range(count)]
        self.current = None

    def first(self, ids, fixed):
        return super().first(ids, fixed)

    def attention_shared(self, x, i, layer, start):
        return NativePrefill.attention_shared(self, x, i, layer, start)

    def evaluate_layer(self, x, i, layer):
        return super().evaluate_layer(x, i, layer)

    def routes(self, x, layer, start):
        return super().routes(x, layer, start)
