"""Manage fixed sessions and the VMM-backed automatic expert cache."""

import gc
import time
from contextlib import ExitStack

from .composition import emit
from .diagnostic import UNKNOWN, active
from .memory import MIB, Monitor
from .ram import current


class Session:
    def __init__(self, outer, context, fixed, log, slots=None, *, reserve_slots=None):
        """Keep extra whole expert slots free in automatic mode. Zero preserves D."""
        if reserve_slots is None:
            reserve_slots = int(slots is None)
        if type(reserve_slots) is not int or not 0 <= reserve_slots <= 46:
            raise ValueError("reserve_slots must be an integer from 0 to 46")
        if slots is not None and reserve_slots:
            raise ValueError("reserve_slots requires automatic capacity")
        self.reserve_slots = reserve_slots
        with ExitStack() as building:
            self._initialize(building, context, fixed, log, slots)
            outer.enter_context(building.pop_all())

    def _initialize(self, outer, context, fixed, log, slots):
        from .composition import candidate
        from .loading import opening
        from .paths import model_path
        from .storage import layout

        self.trace = trace = current()
        if trace.monitor is not None:
            raise RuntimeError("Close the active Gemma session before opening another")
        trace.reset()
        self.installer = candidate
        self.context = context
        self.fixed = fixed
        self.log = log
        self.monitor = Monitor()
        outer.callback(self.monitor.close)
        trace.monitor = self.monitor
        outer.callback(self._closed)
        trace.mark("dependencies_ready", context=context)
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
        if not self.auto and not 17 <= slots <= 63:
            raise ValueError("S must be between 17 and 63")
        with trace.sampling(), opening(model_path(), trace) as loader:
            self.geom = layout(context, loader.tensors)
            if self.auto:
                self.open_elastic(outer, loader)
            else:
                self.open(slots, loader)
                self.prime()
                self.shared_ready = self.monitor.read()["nonlocal_usage"]
        trace.mark("session_ready", slots=self.slots, startup_s=time.perf_counter()-trace.start)

    def _closed(self):
        try:
            self.trace.torch_requested = 0
            self.trace.mark("closed")
        finally:
            self.trace.monitor = None
            self.trace.bank = self.trace.source = None

    def open_elastic(self, outer, loader):
        from .vmm import CacheBank

        self.bank = CacheBank(
            self.geom, 448 * MIB + 512, self.monitor, 63, 17, self.margin,
            reserve_slots=self.reserve_slots,
        )
        outer.callback(self.bank.close)
        outer.callback(self.drop)
        self.snapshot("capacity_selected", slots=self.bank.ceiling, after_fixed=self.bank.after_fixed)
        self.open(self.bank.ceiling, loader)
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
        limits = dict(nvml_goal=state["nvml_free"] - self.free_goal, local_goal=headroom - self.budget_goal)
        if previous_free is not None and previous_free < 500 * MIB:
            limits["previous_free"] = previous_free - 500 * MIB
        if previous_headroom is not None and previous_headroom < self.margin:
            limits["previous_headroom"] = previous_headroom - self.margin
        growth = max(state["nonlocal_usage"], previous_peak or 0) - self.shared_ready
        if growth > 0:
            limits["nonlocal_ready"] = -growth
        reason = min(limits, key=limits.get)
        delta = limits[reason]
        d = active.get()
        if d is not None:
            edge = dict(stage=d.stage, old_slots=current, new_slots=UNKNOWN, target=UNKNOWN,
                        reason=reason, limits_bytes=limits, available_bytes=delta,
                        physical_delta_bytes=UNKNOWN, before=state, after=UNKNOWN, violations=UNKNOWN)
            d.boundaries.append(edge)
        released = self.bank.unmapped_bytes(current)
        target = None
        for s in range(self.bank.ceiling, MIN_SLOTS - 1, -1):
            needed = released - self.bank.unmapped_bytes(s)
            if needed <= delta:
                target = s
                break
        if target is None:
            if d is not None:
                edge["violations"] = ["no_feasible_capacity"]
            raise MemoryError("Memory pressure exceeds the amount of physical memory that can be released")
        if d is not None:
            edge.update(target=target, unmapped_before_bytes=released, unmapped_after_bytes=released-needed)
        self.change_capacity(target)
        if d is not None:
            edge.update(new_slots=self.slots, physical_delta_bytes=needed)
            d.slots = self.slots
        if target != current:
            observed = self.monitor.read()
            violations = [name for name, violated in (
                ("nvml_floor", observed["nvml_free"] < 500 * MIB),
                ("local_margin", observed["local_usage"] > observed["local_budget"] - self.margin),
                ("nonlocal_ready", observed["nonlocal_usage"] > self.shared_ready),
            ) if violated]
            if d is not None:
                edge.update(after=observed, violations=violations)
            if violations:
                raise MemoryError("Insufficient headroom after resizing physical memory")
        elif d is not None:
            edge["violations"] = []

    def change_capacity(self, target):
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

    @staticmethod
    def _prepare_compat_workspace(pre, torch):
        """Cache a reusable block inside the existing native arena, without touching its contents."""
        # PREFILL_COMPAT=2048. The long fused prime misses the unfused intermediates.
        # At most two gate halves, or one live gate plus a 512-row product and its sum.
        gate = pre.group_size * 8 * 704 * 4
        reduce = 512 * (8 + 1) * 2816 * 4
        size = (max(2 * gate, gate + reduce) + MIB - 1) // MIB * MIB
        bank = pre.workspace_bank
        with torch.cuda.use_mem_pool(pre.workspace_pool):
            block = torch.empty(size, dtype=torch.uint8, device="cuda")
            offset = block.data_ptr() - bank.data_ptr()
            if not 0 <= offset <= bank.nbytes - size:
                raise RuntimeError("Compatibility block outside prefill workspace")
            del block  # Return to this pool before the first request.
        return size

    def prime(self):
        import torch

        m, pre = (self.model, self.pre)
        self.trace.mark("warmup_begin")
        n = min(32000, self.context - 128)
        ids = [2 + i % 511 for i in range(n)]
        m.reset()
        with self.monitor.request() as mem:
            pre.first(ids, self.fixed)
            m.launch(1)
            m.stream.synchronize()
            pre.transfer.synchronize()
            m.reset()
            compat_bytes = Session._prepare_compat_workspace(pre, torch)
            for p, saved in zip(m.pools, pre.saved, strict=True):
                for dst, host in zip(p.gpu, p.host, strict=True):
                    host.upload(dst, p.capacity)
                p.state.zero_()
                p.state[:128].fill_(-1)
                ids_device = torch.arange(p.capacity, dtype=torch.int32, device="cuda")
                p.state[: p.capacity].copy_(ids_device)
                p.state[128 : 128 + p.capacity].copy_(ids_device + 1)
                p.state[272].fill_(p.capacity)
                saved.copy_(p.state)
            m.stream.synchronize()
        self.trace.mark("warmup_end")
        self.snapshot("ready", slots=self.slots, warmup=mem, synthetic_tokens=n,
                      compat_workspace_bytes=compat_bytes)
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
        try:
            self.trace.mark("close_begin")
        finally:
            self._release_resources()

    def _release_resources(self):
        import torch

        try:
            self.resources.close()
        finally:
            self.resources = None
            self.pre = self.model = None
            gc.collect()
            torch.cuda.empty_cache()

    def open(self, slots, loader):
        import torch

        from .layout import enable

        self.drop()
        stack = ExitStack()
        try:
            from functools import partial
            from unittest.mock import patch

            from . import history
            from .storage import packed_storage

            factory = partial(packed_storage, geom=self.geom, external=self.bank)
            stack.enter_context(patch.object(history, "packed_storage", factory))
            enable(stack, loader, in_place=True)
            self.model, self.pre = self.installer(stack, self.context, slots, self.fixed)
            self.trace.torch_requested = sum(
                getattr(self.pre, name).nbytes for name in (
                    "prompt_host", "host_dir", "host_table", "dest_host", "host_inputs", "saved_dir"
                ) if hasattr(self.pre, name)
            )
            self.trace.mark("gpu_resources_ready")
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
