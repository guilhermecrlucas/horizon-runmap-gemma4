import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from horizon_gemma4 import paths
from horizon_gemma4.__main__ import validate
from horizon_gemma4.bench import panel
from horizon_gemma4.corpus import read, token_digest
from horizon_gemma4.hardware import classify
from horizon_gemma4.text import Tokenizer


class PreviewTests(unittest.TestCase):
    def test_hardware(self):
        self.assertEqual(classify("NVIDIA GeForce RTX 5070", (12, 0), 12226 << 20), "certified")
        self.assertEqual(classify("NVIDIA GeForce RTX 5090", (12, 0), 32 << 30), "experimental")
        for name, sm, gb in [("RTX 5070", (12, 0), 8), ("RTX 4090", (8, 9), 24), ("Other", (12, 0), 24)]:
            with self.assertRaises(ValueError):
                classify(name, sm, gb << 30)

    def test_limit(self):
        validate(32640, 128, 32768)
        with self.assertRaises(ValueError):
            validate(32641, 128, 32768)

    def test_utf8_across_blocks(self):
        t = Tokenizer.__new__(Tokenizer)
        t.tokens = ["<0xF0>", "<eos>", "<0x9F>", "<0x8C>", "<0xB1>", "▁\u00e9"]
        stream = t.stream()
        self.assertEqual(stream([0, 2]), "")
        self.assertEqual(stream([3, 4, 5, 1], True), "🌱 \u00e9")

    def test_download_publication(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {}, clear=True),
            patch.multiple(paths, CACHE=Path(tmp), SIZE=4, SHA=hashlib.sha256(b"good").hexdigest()),
        ):
            dest = Path(tmp) / paths.NAME
            for data in (b"bad", b"fake"):
                with (
                    patch.object(paths, "urlopen", return_value=BytesIO(data)),
                    self.assertRaises(ValueError),
                ):
                    paths.fetch(None)
                self.assertFalse(dest.exists())
            with patch.object(paths, "urlopen", return_value=BytesIO(b"good")):
                paths.fetch(None)
            self.assertEqual(dest.read_bytes(), b"good")
            paths.fetch(dest)
            self.assertEqual(paths.model_path(), dest.resolve())

    def test_inputs(self):
        self.assertEqual(len(read("chat")), 22)
        rows = read("oracle")
        self.assertEqual([r["n"] for r in rows[10:]], [8064] * 4 + [32640] * 2 + [4096])
        for row in rows:
            self.assertEqual(token_digest(row["ids"]), row["input"])
            self.assertEqual(len(row["positions_sha256"]), 128)
            if row["suite"] == "short":
                self.assertEqual(row["sha256"], row["zero_slot_sha256"])
        jobs = [m for block in range(2) for _, m in panel(block, 1, 2)]
        self.assertEqual(len(jobs), 60)
        self.assertEqual(len({m["input"] for m in jobs}), 20)
        self.assertEqual(sum(m["warmup"] for m in jobs), 20)
