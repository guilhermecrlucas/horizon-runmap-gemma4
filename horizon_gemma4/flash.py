"""Bind the selected long-only kernels before CUDA graph capture."""

import ctypes as C
from unittest.mock import patch

import torch

from . import history
from .layers import LayerPrefill
from .paths import BIN


def kernels(arm, parent=LayerPrefill, tiles=True):
    original = history.decoder

    def decoder(variant, capacity, split):
        base = original(variant, capacity, split)
        if capacity <= 4096:
            return base

        class Treated(base):
            def __init__(self, *args):
                super().__init__(*args)
                dll = C.CDLL(str(BIN / "decoding.dll"))
                flash = dll.flash_decode
                flash.argtypes = [C.c_void_p] * 7 + [C.c_int, C.c_void_p]
                self.partials = torch.empty((16, capacity // 256, 514), device="cuda")

                def run(q, k, v, y, pos, scratch, den, c, split, stream):
                    return flash(q, k, v, y, pos, scratch, self.partials.data_ptr(), c, stream)

                self.long_ops.long_decode = run

        return Treated

    return (parent, patch.object(history, "decoder", decoder))
