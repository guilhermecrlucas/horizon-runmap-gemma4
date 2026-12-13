"""Layer-major prefill. Stage L+1 on the copy stream and sort all assignments on device."""

import torch

from .workspace import ArenaPrefill


class Slots:
    """Views over cache planes that can be restored from their directory before decode."""

    def __init__(self, pre):
        pools = pre.model.pools
        order = sorted(range(len(pools)), key=lambda i: id(pools[i]) not in pre.donors)
        self.free = [[i, t.view(torch.uint8).flatten(), 0] for i in order for t in pools[i].gpu]
        self.borrowed = set()


class LayerPrefill(ArenaPrefill):
    layer_threshold = 4096

    def first(self, ids, fixed):
        self.expert_fetch_bytes = self.expert_restore_bytes = None
        return super().first(ids, fixed)
