"""Block conversion through the local GGML implementation, preserving GGUF matrix orientation."""

import ctypes as C

import numpy as np

from .paths import BIN, model_path

MODEL = model_path()
OUT = BIN
base = C.CDLL(str(BIN / "ggml-base.dll"))
convert = C.CFUNCTYPE(None, C.c_void_p, C.c_void_p, C.c_int64)


class Traits(C.Structure):
    _fields_ = [
        ("name", C.c_char_p),
        ("block", C.c_int64),
        ("interleave", C.c_int64),
        ("size", C.c_size_t),
        ("quant", C.c_bool),
        ("to_float", convert),
    ]


base.ggml_get_type_traits.argtypes = [C.c_int]
base.ggml_get_type_traits.restype = C.POINTER(Traits)
quant = base.ggml_quantize_chunk
quant.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64, C.c_void_p]
quant.restype = C.c_size_t


def pack(x, q):
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows = x.reshape(-1, x.shape[-1])
    tr = base.ggml_get_type_traits(q).contents
    assert rows.shape[1] % tr.block == 0
    raw = np.empty((len(rows), rows.shape[1] // tr.block * tr.size), np.uint8)
    actual = quant(q, x.ctypes.data, raw.ctypes.data, 0, *rows.shape, None)
    assert actual == raw.nbytes
    return raw
