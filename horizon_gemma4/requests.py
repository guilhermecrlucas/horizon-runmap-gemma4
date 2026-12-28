"""Request boundaries, memory policy and greedy output."""

import time
from contextlib import contextmanager

import psutil
import torch

from .diagnostic import active, difference, stage
from .memory import MIB
from .text import EOG

# Laboratory selector, fixed once per process at startup and never by a client.
# A keeps the RC's synthetic prefill before every chat request; B removes only
# that call. Session.prime(), the 125/256 workspace checks, capture, restores and
# every guard below are identical in both.
VARIANTS = ("A", "B")
DEFAULT_CHAT_VARIANT = "B"


def lab_variant(default=DEFAULT_CHAT_VARIANT):
    """Read HORIZON_LAB_VARIANT once at process startup."""
    import os

    value = os.environ.get("HORIZON_LAB_VARIANT", default)
    if value not in VARIANTS:
        raise ValueError("HORIZON_LAB_VARIANT must be A or B")
    return value


def warm(session, n):
    session.model.reset()
    session.pre.first([2 + i % 511 for i in range(n)], session.fixed)
    session.model.stream.synchronize()
    session.model.reset()


@contextmanager
def measure(session, n, *, qualify=False):
    stage("request_path")
    path = session.request_path(n)
    d = active.get()
    if d is not None:
        d.slots, d.prefill = session.slots, path
    stage("memory_begin")
    stats = {"slots": session.slots, "prefill": path, "n": n}
    before = torch.cuda.memory_stats()
    with session.monitor.request() as mem:
        if d is not None:
            d.mem = mem
        try:
            yield stats
        except BaseException:
            # The checks below would be skipped. Nothing may run on this
            # session again; the owner closes it.
            session.compromised = True
            raise
        stage("monitor_end")
    stage("memory_end")
    after = torch.cuda.memory_stats()
    growth = mem["nonlocal_peak"] - (mem["begin"]["nonlocal_usage"] if qualify else session.shared_ready)
    stats.update(memory=mem, dxgi_growth=growth)
    if d is not None:
        d.stats = stats
    stats["device_allocations"] = after["num_device_alloc"] - before["num_device_alloc"]
    stats["device_frees"] = after["num_device_free"] - before["num_device_free"]
    if d is not None:
        for name in ("allocated", "reserved"):
            key = f"{name}_bytes.all.current"
            stats[f"torch_{name}_delta_bytes"] = difference(after.get(key), before.get(key))
    stats["spill"] = session.pre.donor_fallback.fallback_peak()
    violations = [name for name, violated in (
        ("nonlocal_begin" if qualify else "nonlocal_ready", not growth <= 0),
        ("nvml_floor", not mem["free_min"] >= 500 * MIB),
        ("device_allocations", stats["device_allocations"] != 0),
        ("device_frees", stats["device_frees"] != 0),
        ("spill", stats["spill"] != 0),
    ) if violated]
    stats["within_budget"] = not violations
    if d is not None:
        d.stats = stats.copy()  # The result later gains IDs. Keep only the measurement fields.
        d.violations = violations
        d.stage = "accounting"
    stats["peak_rss"] = psutil.Process().memory_info().peak_wset
    session.trace.requests += 1
    session.trace.mark(
        "first_inference" if session.trace.requests == 1 else "subsequent_inference",
        input_tokens=n, slots=session.slots,
        prefill_fetch_h2d=session.pre.expert_fetch_bytes if path == "native" else "UNKNOWN",
        prefill_restore_h2d=session.pre.expert_restore_bytes if path == "native" else "UNKNOWN",
        decode_uva_bytes="UNKNOWN",
    )
    if not qualify and not stats["within_budget"]:
        session.compromised = True
        stage("memory_policy")
        raise RuntimeError("Request violated the memory policy. " + ", ".join(violations))
    if session.auto:
        stage("boundary_after")
        session.boundary(mem["nonlocal_peak"], mem["headroom_min"], mem["free_min"])


def _never():
    return False


def generate(session, ids, limit, decode, emit, *, variant=DEFAULT_CHAT_VARIANT, cancelled=_never):
    """The one greedy chat path shared by the CLI and HTTP.

    emit(text, block) receives each decoded block of at most eight IDs as soon
    as it is collected, then the decoder's final flush with an empty block. It
    runs inside measure() and must not raise. cancelled() is polled only at safe
    points: after the prefill returns and after each collected block. A pending
    conditional launch is always collected before stopping. The result is
    returned only after the memory checks and the capacity boundary.
    """
    if variant not in VARIANTS:
        raise ValueError("variant must be A or B")
    if getattr(session, "compromised", False):
        raise RuntimeError("The session is out of service")
    d = active.get()
    if d is not None:
        d.variant, d.slots = variant, session.slots
        d.shared_ready = session.shared_ready
        d.free_goal = getattr(session, "free_goal", d.free_goal)
        d.budget_goal = getattr(session, "budget_goal", d.budget_goal)
        d.ceiling = getattr(getattr(session, "bank", None), "ceiling", d.ceiling)
        d.stage = "boundary_before"
    session.boundary()
    warm_s = 0.0
    if variant == "A":
        stage("warm")
        t = time.perf_counter()
        warm(session, len(ids))
        warm_s = time.perf_counter() - t
    m = session.model
    generated = []
    stopped = False
    with measure(session, len(ids)) as result:
        stage("reset")
        m.reset()
        m.stream.synchronize()
        start = time.perf_counter()
        stage("prefill")
        session.pre.first(ids, False)
        token = int(m.token_id.item())
        first = time.perf_counter()
        generated.append(token)
        if d is not None:
            d.generated = 1
            d.stage = "decode"
        if cancelled():
            if d is not None:
                d.observe("after_prefill")
            # The same natural-finish precedence as a collected block.
            stopped = token not in EOG and len(generated) < limit
        if not stopped:
            emit(decode([token]), [token])
        while not stopped and len(generated) < limit and token not in EOG:
            m.launch(min(8, limit - len(generated)), stop=True)
            block = m.collect()
            token = block[-1]
            generated.extend(block)
            if d is not None:
                d.generated = len(generated)
            emit(decode(block), block)
            if cancelled():
                if d is not None:
                    d.observe("after_collect")
                stopped = len(generated) < limit and token not in EOG
        stage("drain")
        m.stream.synchronize()
        finish = time.perf_counter()
        tail = decode([], True)
        if not stopped:
            emit(tail, [])
    stage("timing")
    count = len(generated)
    result.update(
        ttft_s=first - start,
        decode_s=finish - first,
        total_s=finish - start,
        tokens=count,
        finish="cancelled" if stopped else "EOG" if token in EOG else "limit",
        ids=generated,
        variant=variant,
        warm_s=warm_s,
        synthetic_prefills=int(variant == "A"),
        real_prefills=1,
    )
    session.trace.mark("chat_timing", ttft_s=first-start, decode_s=finish-first,
                       total_s=finish-start, output_tokens=count)
    return result


def chat(session, ids, limit, tokenizer, *, variant=DEFAULT_CHAT_VARIANT):
    decode = tokenizer.stream() if hasattr(tokenizer, "stream") else tokenizer

    def show(text, block):
        print(text, end="", flush=True)

    result = generate(session, ids, limit, decode, show, variant=variant)
    print()
    rate = (
        f"{(result['tokens'] - 1) / result['decode_s']:.2f}" if result["tokens"] > 1 else "UNKNOWN"
    )
    print(
        f"TTFT {result['ttft_s']:.3f} s | decode {rate} tok/s | S={result['slots']} | prefill {result['prefill']}"
    )
    # The RC request row carried no IDs or lab fields. Keep the CLI log unchanged.
    for key in ("ids", "variant", "warm_s", "synthetic_prefills", "real_prefills"):
        result.pop(key)
    return result
