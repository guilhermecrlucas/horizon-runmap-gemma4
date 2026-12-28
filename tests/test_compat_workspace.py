"""CPU-only workspace contract and replay of the failed 1,259-token memory measurement."""
import contextlib
import sys
import types
import unittest
import weakref
from unittest.mock import patch

import fakes
from horizon_gemma4 import requests as core
from horizon_gemma4.memory import MIB
from horizon_gemma4.session import Session
from test_session_recovery import console, execute, fixture, job


class Buffer:
    def __init__(self, size, address):
        self.nbytes = size
        self.data_ptr = lambda: address


class CompatibilityWorkspace(unittest.TestCase):
    def prime(self, mode="normal"):
        s = fakes.session()
        s.context = 32768
        s.model.pools, s.pre.saved = [], []
        s.pre.transfer = s.model.stream
        s.pre.workspace_pool = object()
        s.pre.workspace_bank = Buffer(448 * MIB, 512)
        s.pre.group_size = 2048
        snapshots = []
        s.snapshot = lambda name, **k: snapshots.append((name, k))
        calls = []
        held = []
        active = []

        @contextlib.contextmanager
        def pool(which):
            self.assertIs(which, s.pre.workspace_pool)
            active.append(which)
            try:
                yield
            finally:
                active.pop()

        def empty(size, *, dtype, device):
            self.assertEqual(active, [s.pre.workspace_pool])
            self.assertEqual((device, dtype), ("cuda", torch.uint8))
            self.assertEqual(s.model.clock.prefills, [("synthetic", 32000)])
            self.assertEqual(s.monitor.samples, 0)
            calls.append(size)
            if mode == "oom":
                raise MemoryError("no workspace")
            b = Buffer(size, 512 + (420 if mode == "outside" else 146) * MIB)
            held.append(weakref.ref(b))
            return b

        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(use_mem_pool=pool), empty=empty, uint8=object())
        with patch.dict(sys.modules, torch=torch):
            Session.prime(s)
        self.assertEqual(calls, [94 * MIB])
        self.assertEqual(snapshots[0][0], "ready")
        self.assertEqual(snapshots[0][1]["compat_workspace_bytes"], 94 * MIB)
        self.assertIsNone(held[0]())
        self.assertFalse(active)
        return s

    def test_one_reservation_no_extra_prefill(self):
        s = self.prime()
        self.assertEqual(s.model.clock.prefills, [("synthetic", 32000)])
        self.assertEqual(s.monitor.samples, 1)
        self.assertEqual(s.model.position, 0)

    def test_outside_bank_refuses_open(self):
        with self.assertRaisesRegex(RuntimeError, "workspace"):
            self.prime("outside")

    def test_allocation_failure_refuses_open(self):
        with self.assertRaisesRegex(MemoryError, "no workspace"):
            self.prime("oom")

    def test_recorded_violation_still_retires(self):
        # Reproduce the measured deltas, not their unobserved call sites.
        for stop in (False, True):
            with self.subTest(stop=stop), fixture(reply=lambda _: "x" * 230) as (owner, session):
                session.slots = 55
                j = job(1259)
                if stop:
                    j.stop("client_disconnected")
                samples = [{"num_device_alloc": i * 2, "num_device_free": 0,
                            "reserved_bytes.all.current": 557842432 + i * 72 * MIB,
                            "allocated_bytes.all.current": 262633472} for i in (0, 1)]
                with patch.object(core.torch.cuda, "memory_stats", side_effect=samples):
                    d = console(execute(owner, j))["diagnostic"]
                self.assertEqual((j.outcome, owner.state), ("failed", "failed"))
                self.assertEqual((owner.counts["failed"], owner.counts["cancelled"]), (1, 0))
                self.assertEqual(d["generated_tokens"], 1 if stop else 231)
                self.assertEqual(d["violations"], ["device_allocations"])
                self.assertEqual(d["memory"]["device_allocations"], 2)
                self.assertEqual(d["memory"]["torch_reserved_delta_bytes"], 72 * MIB)
                self.assertEqual(d["memory"]["torch_allocated_delta_bytes"], 0)

    def test_shape_bound(self):
        # Float32 intermediates in prefill_native.cpp, not a model of allocator fragmentation.
        for n in (192, 256, 512, 1259, 2047, 2048):
            gate = n * 8 * 704 * 4
            reduction = min(n, 512) * (8 + 1) * 2816 * 4
            self.assertLessEqual(max(2 * gate, gate + reduction), 94 * MIB)
