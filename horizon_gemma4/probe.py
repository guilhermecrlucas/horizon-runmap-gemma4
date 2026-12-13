"""Hash all 128 x vocabulary FP32 logits after native teacher-forced replay."""

import ctypes as C
import hashlib

import numpy as np
import torch

from .paths import BIN


def probe(pre, host, ids, prefix):
    m = pre.model
    m.reset()
    first = pre.first(ids[:prefix], False)
    truth = torch.tensor(ids[prefix:], device="cuda", dtype=torch.int64)
    if len(truth) != 127:
        raise ValueError("teacher span")
    dll = C.CDLL(str(BIN / "context/probe.dll"))
    dll.teacher_logits.argtypes = [C.c_void_p] * 6 + [C.c_int, C.c_int, C.c_void_p]
    buffers = (m.token_id, truth, first, m.graph_logits, host)
    rc = dll.teacher_logits(
        m.graph.raw_cuda_graph(), *(v.data_ptr() for v in buffers), *host.shape, m.cstream
    )
    if rc:
        raise RuntimeError(f"teacher logits {rc}")
    logits = host.numpy()
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    return dict(positions=len(logits), sha256=hashlib.sha256(logits.view("u4")).hexdigest())
