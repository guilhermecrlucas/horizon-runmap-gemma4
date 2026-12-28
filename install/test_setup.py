"""No device or model needed. Run with Python 3.13 on Windows."""
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup as s
import windows as w
import assets
import model
import verify


class Chunk(io.BytesIO):
    status = 200
    headers = {}


class Setup(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.item = dict(url="https://files.pythonhosted.org/example", file="wheel", size=6,
                         sha256=hashlib.sha256(b"123456").hexdigest())
        self.opener = Mock()

    def get(self):
        with patch.object(assets.time, "sleep"):
            return assets.retrieve(self.item, self.home, Mock(), Mock(), self.opener)

    def test_interrupted_download_resumes_exact_range_and_reuses(self):
        rest = Chunk(b"456")
        rest.status, rest.headers = 206, {"Content-Range": "bytes 3-5/6"}
        self.opener.open.side_effect = [Chunk(b"123"), rest]
        self.assertEqual(self.get().read_bytes(), b"123456")
        self.assertEqual(self.opener.open.call_args.args[0].get_header("Range"), "bytes=3-")
        self.get()
        self.assertEqual(self.opener.open.call_count, 2)

    def test_bad_digest_and_untrusted_url(self):
        self.opener.open.return_value = Chunk(b"123457")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            self.get()
        self.assertFalse((self.home / "wheel").exists())
        self.item["url"] = "http://files.pythonhosted.org/file"
        with self.assertRaises(ValueError):
            self.get()

    def test_disk_full(self):
        with patch.object(assets.shutil, "disk_usage", return_value=Mock(free=0)):
            with self.assertRaisesRegex(OSError, "Free"):
                self.get()
            self.opener.open.assert_not_called()

    def test_decline_missing_prerequisite(self):
        for key in ("vs", "cuda", "VC"):
            download = Mock()
            with self.assertRaises(RuntimeError):
                w.ensure(key, lambda: None, key, download, Mock(), ask=lambda _: False)
            download.assert_not_called()

    def test_assisted_return_and_reboot_are_synthetic(self):
        launch = Mock(return_value=0)
        self.assertEqual(w.ensure("vs", Mock(side_effect=[None, "ready"]), "test", Mock(), Mock(),
                                 w.OPTIONS, lambda _: True, launch), "ready")
        self.assertIn("14.44", launch.call_args.args[2])
        with self.assertRaisesRegex(RuntimeError, "restart"):
            w.ensure("cuda", lambda: None, "test", Mock(), Mock(), ask=lambda _: True,
                     launch=lambda *_: 3010)

    def test_parallel_setup_blocked(self):
        lock = self.home / "guard"
        with s.exclusive(lock):
            with self.assertRaises(RuntimeError):
                with s.exclusive(lock):
                    self.fail()

    def test_real_failed_child_stop_and_last_pointer(self):
        p = self.home / "active"
        p.write_bytes(b"previous")
        with patch.multiple(s, ACTIVE=p, HOME=self.home, LOG=self.home / "log", TRACE=self.home / "trace"):
            with self.assertRaisesRegex(RuntimeError, "code 23"):
                s.run([w.CMD, "/d", "/c", "exit 23"], self.home, s.safe_env(self.home))
            (self.home / "STOP").touch()
            with self.assertRaises(KeyboardInterrupt):
                s.activate(self.home / "new", self.home / "partial")
            self.assertEqual(p.read_bytes(), b"previous")

    def test_reject_matching_partial_manifest(self):
        (self.home / "stock.dll").touch()
        (self.home / "build-manifest.json").write_text('{"schema":1,"dlls":{"stock.dll":{}}}')
        with self.assertRaisesRegex(ValueError, "Incorrect DLL set"):
            verify.inventory(self.home)

    def test_path_traversal_and_case(self):
        for index, names in enumerate((("../a",), ("A", "a"), ("C:/tmp",), ("nul",))):
            f = self.home / str(index)
            with zipfile.ZipFile(f, "w") as z:
                for name in names:
                    z.writestr(name, b"x")
            with self.assertRaises(ValueError):
                assets.extract(f, self.home / "output", assets.digest(f))

    def test_model_choices_only_with_dummy_data(self):
        fake = Mock(CACHE=self.home, SIZE=4, SHA="dummy", URL="https://example.invalid")
        fake.NAME = "sample"
        record = self.home / "model.json"
        record.write_bytes(b"previous")
        self.assertFalse(model.select(fake, lambda _: "", Mock(), Mock()))
        self.assertEqual(record.read_bytes(), b"previous")
        payload = self.home / "dummy"
        payload.write_bytes(b"test")
        ask = Mock(side_effect=["1", str(payload)])
        fake.verify_model.side_effect = ValueError
        with self.assertRaises(ValueError):
            model.select(fake, ask, Mock(), Mock())
        self.assertEqual(record.read_bytes(), b"previous")
        fake.verify_model.side_effect = None
        self.assertTrue(model.select(fake, Mock(side_effect=["1", str(payload)]), Mock(), Mock()))
        with patch.object(model, "retrieve", return_value=payload) as network:
            self.assertFalse(model.select(fake, Mock(side_effect=["2", "n"]), Mock(), Mock()))
            network.assert_not_called()
            self.assertTrue(model.select(fake, Mock(side_effect=["2", "y"]), Mock(), Mock()))
        self.assertEqual(json.loads(record.read_bytes())["path"], str(self.home / "sample"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
