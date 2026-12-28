"""CPU contracts for the single supported GGUF. No CUDA context or model payload."""

import ctypes as C
import hashlib
import io
import unittest

import numpy as np


class SourceTests(unittest.TestCase):
    def test_digest_covers_padding_and_tail_in_order(self):
        from horizon_gemma4.source import Stream

        data = b"abc--12345!"
        for raw in (data, b"abC--12345!", b"abc+-12345!", data[:-1], data + b"!"):
            src = Stream(io.BytesIO(raw), len(data), hashlib.sha256(data).hexdigest())
            view = memoryview(bytearray(5))

            def load(src=src, view=view):
                src.read(view[:3])
                src.read(view[:2])
                src.read(view)
                self.assertEqual(view, b"12345")
                src.read(view[:1])
                src.finish()

            if raw == data:
                load()
                self.assertTrue(src.verified)
                with self.assertRaises(RuntimeError):
                    src.read(view[:1])
            else:
                with self.assertRaises(ValueError):
                    load()
                self.assertFalse(src.verified)

    def test_rejects_oversized_and_incomplete_reads(self):
        from horizon_gemma4.source import Stream

        src = Stream(io.BytesIO(b"abc"), 3, hashlib.sha256(b"abc").hexdigest())
        with self.assertRaises(ValueError):
            src.read(memoryview(bytearray(4)))
        with self.assertRaises(ValueError):
            src.finish()

    def test_corrupt_metadata_rejected_before_parsing(self):
        from horizon_gemma4.source import HEADER_BYTES, header

        with self.assertRaisesRegex(ValueError, "SHA"):
            header(StreamForTest(bytes(HEADER_BYTES)))

    def test_bad_offsets(self):
        from horizon_gemma4.source import Tensor, validate

        for offset in (1, 32, 96):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                validate(
                    (Tensor("a", (8,), 0, 0), Tensor("b", (8,), 0, offset)),
                    0,
                    64 if offset != 32 else 63,
                )
        with self.assertRaises(ValueError):
            validate((Tensor("a", (8,), 0, 0), Tensor("a", (8,), 0, 32)), 0, 64)


def StreamForTest(data):
    from horizon_gemma4.source import Stream

    return Stream(io.BytesIO(data), len(data), hashlib.sha256(data).hexdigest())


class Runtime:
    """Small aligned CPU allocations with deliberately different device aliases."""

    def __init__(self, fail=0):
        self.live = {}
        self.fail = fail
        self.synced = False

    def cudaHostAlloc(self, out, size, flags):
        assert flags == 2
        data = C.create_string_buffer(size + 511)
        address = (C.addressof(data) + 511) & -512
        self.live[address] = data
        out._obj.value = address
        return 0

    def cudaHostGetDevicePointer(self, out, host, flags):
        assert host.value in self.live and flags == 0
        out._obj.value = host.value + 4096
        return 1 if len(self.live) == self.fail else 0

    def cudaFreeHost(self, host):
        assert self.synced
        del self.live[host.value]
        return 0

    def sync(self):
        self.synced = True


class BankTests(unittest.TestCase):
    def test_alias_alignment_and_close(self):
        from horizon_gemma4.host_bank import HostBank

        rt = Runtime()
        bank = HostBank(rt, rt.sync)
        bank.allocate([("gate", "a", (513,)), ("gate", "b", (512,))])
        a, b = bank["a"], bank["b"]
        self.assertEqual(b.data_ptr() - a.data_ptr(), 1024)
        self.assertEqual(b.device_ptr, b.data_ptr() + 4096)
        self.assertEqual((bank.useful, bank.reserved), (1025, 1536))
        self.assertEqual(len(rt.live), 1)
        bank.close()
        bank.close()
        self.assertFalse(rt.live)
        with self.assertRaises(RuntimeError):
            b.data_ptr()

    def test_retained_view_cannot_outlive_storage(self):
        from horizon_gemma4.host_bank import HostBank

        rt = Runtime()
        bank = HostBank(rt, rt.sync)
        bank.allocate([("gate", "x", (512,))])
        view = bank["x"]._array()[::2]
        bank.close()
        self.assertTrue(rt.live)
        with self.assertRaises(RuntimeError):
            bank["x"]._array()
        del view
        self.assertFalse(rt.live)

    def test_partial_allocation_rollback(self):
        from horizon_gemma4.host_bank import HostBank

        rt = Runtime(fail=2)
        bank = HostBank(rt, rt.sync)
        with self.assertRaises(RuntimeError):
            bank.allocate([("q4", "a", (512,)), ("q5", "b", (512,))])
        self.assertFalse(rt.live)
        bank.close()

    def test_sync_failure_does_not_free_in_flight(self):
        from horizon_gemma4.host_bank import HostBank

        rt = Runtime()

        def failed():
            raise RuntimeError("pending")

        bank = HostBank(rt, failed)
        bank.allocate([("q4", "a", (512,))])
        with self.assertRaises(RuntimeError):
            bank.close()
        self.assertTrue(rt.live)


class PackingTests(unittest.TestCase):
    def test_a2_matches_old_in_place_grouping(self):
        from horizon_gemma4.transfer import planar

        a = np.random.default_rng(6).integers(256, size=(1411, 88, 24), dtype=np.uint8)
        dst = np.empty_like(a)
        for i in range(0, len(a), 704):
            planar(a[i : i + 704], dst[i : i + 704])
        expected = np.concatenate(
            [a[:, :, s].reshape(len(a), -1) for s in [slice(8, 24), slice(4, 8), slice(0, 4)]],
            axis=1,
        )
        self.assertEqual(hashlib.sha256(dst).digest(), hashlib.sha256(expected).digest())

    def test_a3_preserves_partial_tile_and_scales(self):
        from horizon_gemma4.transfer import split

        for width in (1024, 2048, 2816, 4096, 8192):
            a = np.random.default_rng(2).integers(256, size=(7, width // 32, 34), dtype=np.uint8)
            codes = a[:, :, 2:].copy().view(np.int32).reshape(7, -1)
            n = width // 512 * 128
            vec = codes[:, :n].reshape(7, -1, 4, 32).transpose(0, 1, 3, 2).copy()
            codes[:, :n] = vec.reshape(7, n)
            dst = np.empty(a.size, dtype=np.uint8)
            w, s = split(a, dst, True)
            self.assertTrue(np.shares_memory(w, dst))
            self.assertTrue(np.shares_memory(s, dst))
            self.assertEqual(w.tobytes(), codes.tobytes())
            self.assertEqual(s.tobytes(), a[:, :, :2].tobytes())
            w, s = split(a, dst, False)
            self.assertEqual(w.tobytes(), a[:, :, 2:].tobytes())
