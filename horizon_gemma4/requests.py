"""Request boundaries, memory policy and greedy output."""

import time
from contextlib import contextmanager

import psutil
import torch

from .memory import MIB
from .text import EOG


def warm(session, n):
    session.model.reset()
    session.pre.first([2 + i % 511 for i in range(n)], session.fixed)
    session.model.stream.synchronize()
    session.model.reset()


@contextmanager
def measure(session, n, *, qualify=False):
    path = session.request_path(n)
    stats = {"slots": session.slots, "prefill": path, "n": n}
    before = torch.cuda.memory_stats()
    with session.monitor.request() as mem:
        yield stats
    after = torch.cuda.memory_stats()
    growth = mem["nonlocal_peak"] - (mem["begin"]["nonlocal_usage"] if qualify else session.shared_ready)
    stats.update(
        memory=mem,
        dxgi_growth=growth,
        peak_rss=psutil.Process().memory_info().peak_wset,
        device_allocations=after["num_device_alloc"] - before["num_device_alloc"],
        device_frees=after["num_device_free"] - before["num_device_free"],
        spill=session.pre.donor_fallback.fallback_peak(),
    )
    stats["within_budget"] = (
        growth <= 0
        and mem["free_min"] >= 500 * MIB
        and not stats["device_allocations"]
        and not stats["device_frees"]
        and not stats["spill"]
    )
    session.trace.requests += 1
    session.trace.mark(
        "first_inference" if session.trace.requests == 1 else "subsequent_inference",
        input_tokens=n, slots=session.slots,
        prefill_fetch_h2d=session.pre.expert_fetch_bytes if path == "native" else "UNKNOWN",
        prefill_restore_h2d=session.pre.expert_restore_bytes if path == "native" else "UNKNOWN",
        decode_uva_bytes="UNKNOWN",
    )
    if not qualify and not stats["within_budget"]:
        raise RuntimeError(f"Request violated the memory policy. {stats}")
    if session.auto:
        session.boundary(mem["nonlocal_peak"], mem["headroom_min"], mem["free_min"])


def chat(session, ids, limit, tokenizer):
    session.boundary()
    warm(session, len(ids))
    decode = tokenizer.stream() if hasattr(tokenizer, "stream") else tokenizer
    m = session.model
    with measure(session, len(ids)) as result:
        m.reset()
        m.stream.synchronize()
        start = time.perf_counter()
        session.pre.first(ids, False)
        token = int(m.token_id.item())
        first = time.perf_counter()
        count = 1
        print(decode([token]), end="", flush=True)
        while count < limit and token not in EOG:
            m.launch(min(8, limit - count), stop=True)
            block = m.collect()
            token = block[-1]
            count += len(block)
            print(decode(block), end="", flush=True)
        m.stream.synchronize()
        finish = time.perf_counter()
        print(decode([], True))
    result.update(
        ttft_s=first - start,
        decode_s=finish - first,
        total_s=finish - start,
        tokens=count,
        finish="EOG" if token in EOG else "limit",
    )
    session.trace.mark("chat_timing", ttft_s=first-start, decode_s=finish-first,
                       total_s=finish-start, output_tokens=count)
    rate = f"{(count - 1) / (finish - first):.2f}" if count > 1 else "UNKNOWN"
    print(
        f"TTFT {first - start:.3f} s | decode {rate} tok/s | S={result['slots']} | prefill {result['prefill']}"
    )
    return result
