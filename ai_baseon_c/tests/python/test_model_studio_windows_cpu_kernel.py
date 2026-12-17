"""Check the one-file CPU kernel installer with tiny, synthetic Windows files."""
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

HOOK = Path(__file__).resolve().parents[2] / "packaging/windows/cpu_kernel.py"
RESTORE = (
    "import runpy,sys; sys._MEIPASS=sys.argv[2]; "
    "runpy.run_path(sys.argv[1])['CpuKernel'].restore()"
)


class DeferredSourceTests(unittest.TestCase):
    def test_restore_only_requested_sources_and_keep_real_paths(self):
        with tempfile.TemporaryDirectory() as name, patch.object(sys, "_MEIPASS", name, create=True):
            root = Path(name)
            archive = root / "torch_modules.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("torch/feature/__init__.py", "flag = 1")
                bundle.writestr("torch/feature/model.py", "value = 42")
                bundle.writestr("torch/unrelated.py", "unused = True")
                bundle.writestr("torch/invalid/outside.py", "invalid = True")
            with patch.object(sys, "meta_path", sys.meta_path.copy()):
                finder = runpy.run_path(str(HOOK))["CpuKernel"]()
            with zipfile.ZipFile(archive) as finder.sources:
                self.assertIsNone(finder.find_spec("torch.unknown", None))
                self.assertIsNone(finder.find_spec("torch.invalid/outside", None))
                package = finder.find_spec("torch.feature", None)
                self.assertEqual(package.submodule_search_locations, [str(root / "torch/feature")])
                self.assertFalse((root / "torch/feature/model.py").exists())
                spec = finder.find_spec("torch.feature.model", None)
                self.assertEqual(spec.loader.get_source(spec.name), "value = 42")
                self.assertEqual(finder.find_spec(spec.name, None).origin, spec.origin)
                self.assertFalse((root / "torch/unrelated.py").exists())
                self.assertFalse((root / "torch/invalid/outside.py").exists())
                self.assertFalse(list(root.rglob("*.partial")))


@unittest.skipUnless(os.name == "nt" and find_spec("zstandard"), "needs Windows and zstandard")
class WindowsCpuKernelTests(unittest.TestCase):
    def setUp(self):
        import zstandard
        self.scratch = tempfile.TemporaryDirectory(prefix="内核 测试-")
        self.addCleanup(self.scratch.cleanup)
        root = Path(self.scratch.name)
        self.command = [sys.executable, "-B", "-c", RESTORE, str(HOOK), str(root)]
        directory = root / "torch/lib"
        directory.mkdir(parents=True)
        self.dll = directory / "torch_cpu.dll"
        self.partial = directory / "torch_cpu.dll.partial"
        self.checksum = directory / "torch_cpu.dll.sha256"
        self.packed = directory / "torch_cpu.dll.zst"
        self.contents = bytes(range(256)) * 300
        self.packed.write_bytes(zstandard.ZstdCompressor(write_checksum=True).compress(self.contents))
        self.digest = hashlib.sha256(self.contents).hexdigest()
        self.checksum.write_text(self.digest, encoding="ascii")

    def test_checksum_failure_and_retry(self):
        self.checksum.write_text("0" * 64, encoding="ascii")
        failed = subprocess.run(self.command, capture_output=True, timeout=30)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn(b"integrity check", failed.stderr)
        self.assertFalse(self.dll.exists())
        self.assertFalse(self.partial.exists())
        self.assertTrue(self.packed.exists())
        self.checksum.write_text(self.digest, encoding="ascii")
        subprocess.run(self.command, check=True, timeout=30)
        self.assertEqual(self.dll.read_bytes(), self.contents)

    def test_concurrent_workers_recover_incomplete_write(self):
        import msvcrt
        self.partial.write_bytes(b"abandoned by an interrupted worker")
        workers = []
        try:
            with (self.dll.parent / "cpu.lock").open("a+b") as lock:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                for _ in range(3):
                    workers.append(subprocess.Popen(self.command))
                # The slow variant also crosses msvcrt.LK_LOCK's ten-second limit.
                time.sleep(12 if os.environ.get("AI4C_SLOW_TESTS") == "1" else .3)
                self.assertTrue(all(worker.poll() is None for worker in workers))
                self.assertFalse(self.dll.exists())
            for worker in workers:
                self.assertEqual(worker.wait(timeout=30), 0)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait(timeout=10)
        self.assertEqual(self.dll.read_bytes(), self.contents)
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.packed.exists())


if __name__ == "__main__":
    unittest.main()
