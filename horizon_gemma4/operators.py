"""Borrow an RC CUDA stream and a fixed workspace for b13077 operators."""

import ctypes as C

from .paths import BIN, abi

P = C.c_void_p
I = C.c_int


class Operators:
    def __init__(self, stack, workspace, stream):
        self.lib = abi(C.CDLL(str(BIN / "stock.dll")))
        self.lib.prefill_open.argtypes = [P, C.c_size_t, P]
        self.lib.prefill_open.restype = P
        self.lib.prefill_close.argtypes = [P]
        self.lib.prefill_close.restype = None
        self.lib.prefill_peak.argtypes = [P]
        self.lib.prefill_peak.restype = C.c_size_t
        self.lib.prefill_matrix.argtypes = [P] * 5 + [I] * 5
        self.lib.prefill_attention.argtypes = [P] * 6 + [I] * 4
        self.workspace = workspace
        self.ctx = self.lib.prefill_open(workspace.data_ptr(), workspace.nbytes, stream)
        if not self.ctx:
            raise RuntimeError("fixed ggml workspace")
        stack.callback(self.lib.prefill_close, self.ctx)
