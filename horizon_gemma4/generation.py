"""Benchmark-only timer for fixed-output greedy requests."""

import hashlib
from time import perf_counter_ns


def generate(pre, ids, host):
    import torch

    steps = len(host) - 1
    m = pre.model
    m.reset()
    m.stream.synchronize()
    start = perf_counter_ns()
    first_logits = pre.first(ids, True)
    host[:1].copy_(m.token_id, non_blocking=True)
    m.stream.synchronize()
    boundary = perf_counter_ns()

    def misses():
        return torch.stack([p.state[273] for p in m.pools]).sum()

    before = misses()

    def decode(lo, hi):
        m.launch(hi - lo)
        host[1 + lo : 1 + hi].copy_(m.result[: hi - lo], non_blocking=True)

    if hasattr(pre, "after_first"):
        pre.after_first(steps, decode)
    else:
        decode(0, steps)
    m.stream.synchronize()
    finish = perf_counter_ns()

    def fingerprint(logits):
        return hashlib.sha256(logits.cpu().numpy().view("u4")).hexdigest()

    return dict(
        first_logits=fingerprint(first_logits),
        last_logits=fingerprint(m.graph_logits),
        total_s=(finish - start) / 1e9,
        ttft_s=(boundary - start) / 1e9,
        decode_tps=steps * 1e9 / (finish - boundary),
        misses_per_token=(misses() - before).item() / steps,
        copies=getattr(pre, "last_copies", 0),
        tokens=host.tolist(),
    )
