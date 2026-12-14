"""Manage fixed sessions and the VMM-backed automatic expert cache."""

import gc
from contextlib import ExitStack

from .composition import emit
from .memory import MIB, Monitor


class Session:
    def __init__(self, outer, context, fixed, log, slots=None):
        from .composition import candidate

        self.installer = candidate
        self.context = context
        self.fixed = fixed
        self.log = log
        self.monitor = Monitor()
        outer.callback(self.monitor.close)
        import psutil

        self.snapshot(
            "load",
            available_host_ram=psutil.virtual_memory().available,
            installed_host_ram=psutil.virtual_memory().total,
        )
        self.resources = None
        outer.callback(self.drop)
        self.auto = slots is None
        self.margin = 0
        self.bank = None
        if self.auto:
            self.open_elastic(outer)
            return
        if not 17 <= slots <= 63:
            raise ValueError("S must be between 17 and 63")
        self.open(slots)
        self.prime()
        self.shared_ready = self.monitor.read()["nonlocal_usage"]

    def open_elastic(self, outer):
        from .storage import layout
        from .vmm import CacheBank

        self.bank = CacheBank(layout(self.context), 448 * MIB + 512, self.monitor, 63, 17, self.margin)
        outer.callback(self.bank.close)
        outer.callback(self.drop)
        self.snapshot("capacity_selected", slots=self.bank.ceiling, after_fixed=self.bank.after_fixed)
        self.open(self.bank.ceiling)
        self.bank.configure(self.pre)
        before_prime = self.monitor.read()
        warm = self.prime()
        ready = self.monitor.read()
        if (
            warm["free_min"] < 500 * MIB
            or warm["headroom_min"] < self.margin
            or warm["nonlocal_peak"] > before_prime["nonlocal_usage"]
        ):
            raise MemoryError("Warmup violated the memory policy")
        self.shared_ready = ready["nonlocal_usage"]
        self.free_goal = max(500 * MIB, ready["nvml_free"] - 96 * MIB)
        self.budget_goal = max(self.margin, ready["local_budget"] - ready["local_usage"] - 96 * MIB)
        original = self.pre.first

        def first(ids, fixed):
            value = original(ids, fixed)
            if self.slots < self.bank.ceiling:
                self.mask_retired()
            return value

        self.pre.first = first
        original_reset = self.model.reset

        def reset():
            original_reset()
            if self.slots < self.bank.ceiling:
                self.mask_retired()

        self.model.reset = reset

    def mask_retired(self):
        for pool in self.model.pools:
            state = pool.state
            ages = state[128 : 128 + self.slots]
            ages.sub_(state[272]).clamp_(-1000000, 0).add_(1000000)
            state[272].fill_(1000000)
            state[self.slots : self.bank.ceiling].fill_(-1)
            state[128 + self.slots : 128 + self.bank.ceiling].fill_(16777215)

    def elastic_boundary(self, previous_peak, previous_headroom, previous_free):
        MIN_SLOTS = 17
        state = self.monitor.read()
        current = self.slots
        headroom = state["local_budget"] - state["local_usage"]
        delta = min(state["nvml_free"] - self.free_goal, headroom - self.budget_goal)
        if previous_free is not None and previous_free < 500 * MIB:
            delta = min(delta, previous_free - 500 * MIB)
        if previous_headroom is not None and previous_headroom < self.margin:
            delta = min(delta, previous_headroom - self.margin)
        growth = max(state["nonlocal_usage"], previous_peak or 0) - self.shared_ready
        if growth > 0:
            delta = min(delta, -growth)
        released = self.bank.unmapped_bytes(current)
        target = None
        for s in range(self.bank.ceiling, MIN_SLOTS - 1, -1):
            needed = released - self.bank.unmapped_bytes(s)
            if needed <= delta:
                target = s
                break
        if target is None:
            raise MemoryError("Memory pressure exceeds the amount of physical memory that can be released")
        self.change_capacity(target)
        if target != current:
            observed = self.monitor.read()
            if (
                observed["nvml_free"] < 500 * MIB
                or observed["local_usage"] > observed["local_budget"] - self.margin
                or observed["nonlocal_usage"] > self.shared_ready
            ):
                raise MemoryError("Insufficient headroom after resizing physical memory")

    def change_capacity(self, target):
        import time

        MIN_SLOTS = 17
        current = self.slots
        if self.bank is None or not MIN_SLOTS <= target <= self.bank.ceiling:
            raise ValueError("Capacity outside the reserved range")
        if target == current:
            return
        state = self.monitor.read()
        released = self.bank.unmapped_bytes(current)
        if self.model.pending_stop is not None:
            raise RuntimeError("Collect the pending request before changing S")
        start = time.perf_counter()
        try:
            self.model.stream.synchronize()
            self.pre.transfer.synchronize()
            self.bank.resize(target)
            for i, (pool, saved) in enumerate(zip(self.model.pools, self.pre.saved, strict=True)):
                lo, hi = sorted((target, current))
                for directory in (pool.state, saved):
                    directory[lo:hi].fill_(-1)
                    directory[128 + lo : 128 + hi].fill_(0 if target > current else 16777215)
                pool.capacity = target
                self.pre.native_plan.layers[i].slots = target
            self.slots = target
            if target < self.bank.ceiling:
                self.mask_retired()
            self.model.stream.synchronize()
        except BaseException:
            self.drop()
            raise
        self.snapshot(
            "capacity_change",
            old_slots=current,
            new_slots=target,
            seconds=time.perf_counter() - start,
            physical_delta_bytes=released - self.bank.unmapped_bytes(target),
            graph=self.model.graph.raw_cuda_graph(),
            before=state,
            mechanism="CUDA VMM",
        )

    def prime(self):
        import torch

        m, pre = (self.model, self.pre)
        n = min(32000, self.context - 128)
        ids = [2 + i % 511 for i in range(n)]
        m.reset()
        with self.monitor.request() as mem:
            pre.first(ids, self.fixed)
            m.launch(1)
            m.stream.synchronize()
            pre.transfer.synchronize()
            m.reset()
            for p, saved in zip(m.pools, pre.saved, strict=True):
                for dst, host in zip(p.gpu, p.host, strict=True):
                    dst[: p.capacity].copy_(host[: p.capacity], non_blocking=True)
                p.state.zero_()
                p.state[:128].fill_(-1)
                ids_device = torch.arange(p.capacity, dtype=torch.int32, device="cuda")
                p.state[: p.capacity].copy_(ids_device)
                p.state[128 : 128 + p.capacity].copy_(ids_device + 1)
                p.state[272].fill_(p.capacity)
                saved.copy_(p.state)
            m.stream.synchronize()
        self.snapshot("ready", slots=self.slots, warmup=mem, synthetic_tokens=n)
        return mem

    def request_path(self, n, reason=None):
        path = "native" if n > self.pre.layer_threshold else "short-shared"
        self.snapshot(
            "request_path", prefill_path=path, slots=self.slots, context=self.context, input_tokens=n
        )
        return path

    def snapshot(self, phase, **extra):
        row = dict(phase=phase, **self.monitor.read(), **extra)
        emit(self.log, row)
        return row

    def drop(self):
        if self.resources is None:
            return
        import torch

        try:
            self.resources.close()
        finally:
            self.resources = None
            self.pre = self.model = None
            gc.collect()
            torch.cuda.empty_cache()

    def open(self, slots):
        import torch

        from .layout import enable

        self.drop()
        stack = ExitStack()
        try:
            if self.bank is not None:
                from functools import partial
                from unittest.mock import patch

                from . import history
                from .storage import packed_storage

                stack.enter_context(
                    patch.object(history, "packed_storage", partial(packed_storage, external=self.bank))
                )
            enable(stack, in_place=True)
            self.model, self.pre = self.installer(stack, self.context, slots, self.fixed)
            self.slots = slots
            self.slot_bytes = sum((p.bytes_per_expert for p in self.model.pools))
            self.snapshot("arena", slots=slots, bytes_per_slot=self.slot_bytes)
            self.resources = stack
        except BaseException:
            stack.close()
            self.model = self.pre = None
            gc.collect()
            torch.cuda.empty_cache()
            raise

    def boundary(self, previous_peak=None, previous_headroom=None, previous_free=None):
        if self.auto:
            self.elastic_boundary(previous_peak, previous_headroom, previous_free)
