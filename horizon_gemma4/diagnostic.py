"""Bounded owner-local observations. Never store prompts, generated IDs or exception text."""

import json
import time
from contextvars import ContextVar

UNKNOWN = "UNKNOWN"
active = ContextVar("generation_diagnostic", default=None)


def stage(name):
    d = active.get()
    if d is not None:
        d.stage = name


def difference(peak, baseline):
    return peak - baseline if isinstance(peak, int) and isinstance(baseline, int) else UNKNOWN


class Diagnostic:
    def __init__(self):
        self.stage = "dispatch"
        self.session = self.variant = self.slots = self.ceiling = self.prefill = UNKNOWN
        self.generated = self.shared_ready = self.violations = UNKNOWN
        self.observed_at = self.observed_ns = self.monitor_error = UNKNOWN
        self.free_goal = self.budget_goal = UNKNOWN
        self.boundaries = []
        self.mem = {}
        self.stats = {}

    def observe(self, where):
        self.observed_at = where
        self.observed_ns = time.perf_counter_ns()

    def snapshot(self, job):
        mem, stats = self.mem, self.stats
        peak = mem.get("nonlocal_peak", UNKNOWN)
        begin = mem.get("begin", {}).get("nonlocal_usage", UNKNOWN)
        headroom = mem.get("headroom_min", UNKNOWN)
        delta = difference(peak, begin)
        flags = []
        if isinstance(headroom, int) and headroom < 0:
            flags.append("local_over_budget")
        if isinstance(delta, int) and delta > 0:
            flags.append("nonlocal_growth_begin")
        memory = dict(shared_ready_bytes=self.shared_ready, nonlocal_begin_bytes=begin,
                      nvml_goal_bytes=self.free_goal, local_goal_bytes=self.budget_goal,
                      nonlocal_peak_bytes=peak, growth_begin_bytes=delta,
                      growth_ready_bytes=stats.get("dxgi_growth", UNKNOWN),
                      local_headroom_min_bytes=headroom, nvml_min_bytes=mem.get("free_min", UNKNOWN),
                      torch_reserved_delta_bytes=stats.get("torch_reserved_delta_bytes", UNKNOWN),
                      torch_allocated_delta_bytes=stats.get("torch_allocated_delta_bytes", UNKNOWN),
                      device_allocations=stats.get("device_allocations", UNKNOWN),
                      device_frees=stats.get("device_frees", UNKNOWN), spill_peak_bytes=stats.get("spill", UNKNOWN),
                      samples=mem.get("samples", UNKNOWN), monitor_error=self.monitor_error)
        with job.lock:
            return dict(schema="gemma4.diagnostic.v1", stage=self.stage, session=self.session,
                        variant=self.variant, input_tokens=len(job.ids), generated_tokens=self.generated,
                        slots=self.slots, ceiling=self.ceiling, prefill=self.prefill,
                        boundaries=self.boundaries, memory=memory, violations=self.violations,
                        indicators=flags if UNKNOWN not in (headroom, delta) else UNKNOWN,
                        disconnect_ns=job.disconnect_ns, disconnect_source=job.disconnect_source,
                        signal=job.cancel.is_set(), signal_ns=job.signal_ns, reason=job.reason or UNKNOWN,
                        observed_at=self.observed_at, observed_ns=self.observed_ns, clock="perf_counter_ns")


def report(write, row):
    try:
        write(json.dumps(row, separators=(",", ":"), allow_nan=False))
    except Exception:
        # A broken console cannot change a generation outcome or mask the primary failure.
        pass
