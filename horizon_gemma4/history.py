import ctypes as C

import torch

from .decode import decoder_for
from .dense import ptr
from .paths import BIN, CONTEXTS
from .storage import packed_storage
from .weights import check


def library():
    dll = C.CDLL(str(BIN / "context/attention.dll"))
    dll.long_decode.argtypes = [ptr] * 7 + [C.c_int, C.c_bool, ptr]
    dll.long_prefill.argtypes = [ptr] * 4 + [C.c_int] * 3 + [ptr]
    return dll


def decoder(variant, capacity, split=False):
    if capacity not in CONTEXTS:
        raise ValueError("unsupported configured context")
    parent = decoder_for(variant if "long" in variant.split("+") else variant + "+long")

    class FullHistory(parent):
        kv_limit = capacity

        def __init__(self, slots, context, *args):
            if context != capacity:
                raise ValueError("configured context mismatch")
            with packed_storage(slots, context):
                super().__init__(slots, context, *args)
            self.long_ops = library()

        def cached_attention(self, buffers, width, heads, query, keys, values, layer):
            if width == 256:
                return super().cached_attention(buffers, width, heads, query, keys, values, layer)
            check(
                self.fusion.fused_qkv_cache(
                    *(t.data_ptr() for t in buffers), capacity, width, heads, self.cstream
                )
            )
            out = torch.empty_like(query)
            tensors = (query, keys, values, out, self.pos, self.score_workspace, self.score_den)
            check(
                self.long_ops.long_decode(
                    *(t.data_ptr() for t in tensors), capacity, split, self.cstream
                )
            )
            return out

    return FullHistory
