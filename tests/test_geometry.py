import hashlib
import io
import unittest
from types import SimpleNamespace

import numpy as np
from test_loading import Runtime

from horizon_gemma4.host_bank import HostBank
from horizon_gemma4.ram import Trace
from horizon_gemma4.source import Stream, Tensor


class GeometryTests(unittest.TestCase):
    def test_capacity_geometry_has_no_payload_dependency(self):
        from horizon_gemma4.storage import layout

        tensors = (
            Tensor("token_embd.weight", (2816, 262144), 8, 0),
            Tensor("blk.0.ffn_down_exps.weight", (704, 2816, 128), 7, 0),
            Tensor("blk.0.ffn_gate_up_exps.weight", (2816, 1408, 128), 12, 0),
        )
        for capacity in (8192, 16384, 32768):
            geom = layout(capacity, tensors)
            self.assertEqual(geom.strides, (2230272, 1486848))
            self.assertEqual(
                geom.static_bytes, 784334848 + 50 * 1024 * 8 * 256 * 2 + 10 * capacity * 2 * 512 * 2
            )

    def test_mapped_and_streamed_embedding_match_including_padding(self):
        import struct
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torch

        from horizon_gemma4.loading import Loader
        from horizon_gemma4.source import guarded

        name = b"token_embd.weight"
        prefix = (
            struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name))
            + name
            + struct.pack("<IQQIQ", 2, 32, 2, 8, 0)
        )
        prefix += bytes(-len(prefix) % 32)
        data = prefix + bytes(range(68)) + bytes(28)
        t = Tensor(name.decode(), (32, 2), 8, len(prefix))

        def dense(raw, shape):
            if raw is None:
                raw = np.zeros((2, 34), dtype=np.uint8)
            return SimpleNamespace(
                w=torch.from_numpy(raw[:, 2:].copy()), s=torch.from_numpy(raw[:, :2].copy())
            )

        with TemporaryDirectory() as tmp:
            path = Path(tmp, "tiny.gguf")
            path.write_bytes(data)
            for mode in ("B", "C", "D"):
                rt = Runtime()
                bank = HostBank(rt, rt.sync)
                with self.subTest(mode=mode), guarded(path) as f:
                    stream = Stream(f, len(data), hashlib.sha256(data).hexdigest())
                    stream.read(memoryview(bytearray(len(prefix))))
                    model = SimpleNamespace()
                    Loader(stream, [t], Trace(None, mode)).load(model, bank, dense, None, None)
                    self.assertEqual(model.head.w[1].numpy().tobytes(), bytes(range(36, 68)))
                    self.assertEqual(model.head.s[0].numpy().tobytes(), bytes([0, 1]))
                    self.assertTrue(stream.verified)
                    bank.close()
                    self.assertFalse(rt.live)

    def test_load_dense_and_router_after_authentication(self):
        from unittest.mock import patch

        import torch

        from horizon_gemma4.loading import Loader

        raw = bytes(range(128)) + bytes(range(68)) + bytes(28)
        tensors = (
            Tensor("blk.0.ffn_gate_inp.weight", (32, 1), 0, 0),
            Tensor("token_embd.weight", (32, 2), 8, 128),
        )
        rt = Runtime()
        trace = Trace(None, "D")
        stream = Stream(io.BytesIO(raw), len(raw), hashlib.sha256(raw).hexdigest())
        loader = Loader(stream, tensors, trace)
        model = SimpleNamespace(layers=[{}], raw=[])

        def factory(data, shape):
            return SimpleNamespace(
                w=torch.empty((2, 32), dtype=torch.uint8), s=torch.empty((2, 2), dtype=torch.uint8)
            )

        def pack(data, kind):
            self.assertTrue(stream.verified)
            self.assertEqual(data.tobytes(), raw[:128])
            return np.arange(34, dtype=np.uint8)

        def unpack(ptr, kind, shape):
            return torch.ones(shape, dtype=torch.float16)

        bank = HostBank(rt, rt.sync)
        self.addCleanup(bank.close)
        with patch.object(torch.Tensor, "cuda", lambda self: self):
            loader.load(model, bank, factory, pack, unpack)
        self.assertEqual(model.mapped.value, bank["token_embd.weight"].device_ptr)
        self.assertEqual(model.head.w[0].numpy().tobytes(), raw[130:162])
        self.assertEqual(model.head.s[1].numpy().tobytes(), raw[162:164])
        self.assertEqual(tuple(model.layers[0]["ffn_gate_inp"].shape), (1, 32))
        self.assertFalse(model.raw)
        self.assertEqual(trace.h2d, 102)
