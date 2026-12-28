"""CPU-only checks for private tools. No installer, GPU or registry writes."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assets
import build
import setup as s
import verify
import windows as w


class Private(unittest.TestCase):
    def test_real_consent_reader(self):
        import io
        for interactive, answer, allowed in [(False, "y", False), (True, "", False),
                                             (True, "n", False), (True, "\n", False),
                                             (True, "yes\n", True), (True, "Y\n", True)]:
            stream = io.StringIO(answer)
            with patch.object(stream, "isatty", return_value=interactive), patch.object(sys, "stdin", stream), \
                    patch.object(sys, "stdout", io.StringIO()):
                self.assertEqual(w.approve("Simulated prompt"), allowed)
                stream.seek(0)
                launch, get = Mock(return_value=0), Mock()
                args = ("vs", Mock(side_effect=[None, "ready"]), "reason", get, Mock())
                if allowed:
                    self.assertEqual(w.ensure(*args, launch=launch), "ready")
                else:
                    with self.assertRaisesRegex(RuntimeError, "Permission"):
                        w.ensure(*args, launch=launch)
                self.assertEqual(launch.call_count, int(allowed))
                self.assertEqual(get.call_count, int(allowed))

    def test_new_pc_preselected(self):
        launch, event, get, ask = Mock(return_value=0), Mock(), Mock(), Mock(return_value=True)
        ready = (Path("VS"), "Microsoft", "18.0")
        with patch.object(w, "instances", return_value=[]), patch.object(w, "studio", side_effect=[None, None, ready]):
            real = w.ensure
            with patch.object(w, "ensure", side_effect=lambda *a: real(*a, ask=ask, launch=launch)):
                self.assertEqual(w.devtools(get, event), ready)
        self.assertIn("eligible", ask.call_args.args[0])
        get.assert_called_once_with("vs")
        self.assertEqual(launch.call_args.args[1], "Microsoft Corporation")
        args = launch.call_args.args[2].split()
        self.assertEqual(args.count("--add"), 3)
        for item in ["--wait", "--passive", "--norestart", "Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64",
                     "Microsoft.VisualStudio.Component.Windows11SDK.26100", "Microsoft.VisualStudio.Component.VC.Redist.14.Latest"]:
            self.assertIn(item, args)

    def test_no_system_cuda_or_cuda_installer(self):
        self.assertEqual(set(s.PINS["assisted"]), {"vs", "VC"})
        self.assertEqual(tuple(i["id"] for i in s.PINS["cuda"]["archives"]), build.COMPONENTS)
        with patch.object(w, "studio", return_value="ok"), patch.object(w, "ensure") as dialog:
            self.assertEqual(w.devtools(Mock(), Mock()), "ok")
            dialog.assert_not_called()

    def test_partial_community(self):
        row = dict(installationPath=r"C:\Program Files\VS", channelId="VisualStudio.18.Release",
                   productId="Microsoft.VisualStudio.Product.Community")
        options = w.studio_options([row])
        self.assertTrue(options.startswith(r'modify --installPath "C:\Program Files\VS" --channelId VisualStudio.18.Release '))
        self.assertTrue(options.endswith(w.OPTIONS))
        with self.assertRaises(RuntimeError):
            w.studio_options([dict(row, channelId="bad --other")])

    def test_block_missing_driver_before_devtools(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, SystemRoot=temp):
            with self.assertRaisesRegex(RuntimeError, "graphics driver"):
                verify.check_driver()
            with patch.object(verify, "pe", return_value=({"cuGetErrorString"}, {})):
                with self.assertRaisesRegex(RuntimeError, "graphics driver"):
                    verify.check_driver()

    def test_no_consent_or_failed_setup(self):
        launch = Mock(return_value=1602)
        for answer in (False, True):
            with self.assertRaisesRegex(RuntimeError, "1602" if answer else "Permission"):
                w.ensure("vs", lambda: None, "VS", Mock(), Mock(), w.OPTIONS, lambda _: answer, launch)
        self.assertEqual(launch.call_count, 1)
        with self.assertRaisesRegex(RuntimeError, "files are missing"):
            w.ensure("VC", lambda: False, "VC", Mock(), Mock(), ask=lambda _: True, launch=Mock(return_value=0))

    def test_restart_only_if_approved(self):
        path = Path(r"C:\Instalação rápida\setup.cmd")
        with patch.object(w, "winreg") as reg:
            self.assertFalse(w.offer_resume(path, Mock(), lambda _: False))
            reg.CreateKeyEx.assert_not_called()
            self.assertTrue(w.offer_resume(path, Mock(), lambda _: True))
            reg.SetValueEx.assert_called_once()
            self.assertIn("RunOnce", reg.CreateKeyEx.call_args.args[1])
            self.assertIn(str(path), reg.SetValueEx.call_args.args[-1])
        self.assertIsNone(w.resume_command(Path(r"C:\%bad%\setup.cmd")))
        for code in (3010, 1641):
            with self.assertRaises(w.RestartRequired):
                w.ensure("vs", lambda: None, "VS", Mock(), Mock(), w.OPTIONS, lambda _: True, Mock(return_value=code))

    def test_no_real_elevation(self):
        with patch.object(w.sp, "run", return_value=Mock(returncode=0)) as run:
            w.launch_signed("signed.exe", "Microsoft Corporation", w.OPTIONS)
            args = run.call_args.args[0]
            self.assertIn("Get-AuthenticodeSignature", args[-1])
            self.assertIn("RunAs", args[-1])
            self.assertEqual(run.call_args.kwargs["env"]["HR_ARGS"], w.OPTIONS)

    def test_component_archive_guards(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            for j, name in enumerate(("other/bin/x", "pkg/../x", "pkg/bin/x:bad", "pkg/c:/bad")):
                src = base / f"{j}" / "pkg.zip"
                src.parent.mkdir()
                with zipfile.ZipFile(src, "w") as z:
                    z.writestr(name, b"x")
                pin = dict(file="pkg.zip", members=1, unpacked=1, id="cuda_cccl")
                with self.assertRaises(ValueError):
                    assets.extract(src, base / "out", assets.digest(src), component=pin)
            self.assertFalse((base / "out").exists())
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                build.private_cuda(base, {"cuda": {"archives": []}}, Mock())

    def test_external_compiler_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "CMakeCache.txt").write_text("CMAKE_CUDA_COMPILER:FILEPATH=C:/system/nvcc.exe")
            with self.assertRaisesRegex(RuntimeError, "CMAKE_CUDA_COMPILER"):
                build.check_cuda_paths(p, p / "private")

    def test_package_needs_no_developer_shell(self):
        outer = (s.ROOT / "setup.cmd").read_text()
        self.assertNotIn("Get-ItemProperty", outer)
        self.assertIn(s.PINS["python"]["sha256"].upper(), outer)
        self.assertIn(s.PINS["python"]["exe_sha256"].upper(), outer)
        self.assertIn(s.PINS["python"]["url"], outer)
        for i in s.PINS["cuda"]["archives"]:
            self.assertTrue(i["url"].startswith("https://developer.download.nvidia.com/compute/cuda/redist/"))
            self.assertEqual(len(i["sha256"]), 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
