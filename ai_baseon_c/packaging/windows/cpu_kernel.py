"""Make the bundled CPU kernel available when the first model needs PyTorch."""
import os
from pathlib import Path
import sys


class CpuKernel:
    def find_spec(self, fullname, path, target=None):
        if fullname != "torch":
            return None
        self.restore()
        return None  # Let the standard torch loader import the original package.

    @staticmethod
    def restore():
        import errno
        import hashlib
        import msvcrt
        import time

        directory = Path(sys._MEIPASS) / "torch" / "lib"
        dll = directory / "torch_cpu.dll"
        if dll.is_file():
            return
        # Workers started by this one-file process can share its extraction
        # directory. The OS releases this lock when the owner's file closes.
        with (directory / "cpu.lock").open("a+b") as lock:
            lock.seek(0)
            # LK_LOCK gives up after ten seconds. A slow drive or virus scanner
            # can legitimately keep a second startup waiting longer than that.
            deadline = time.monotonic() + 300
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EDEADLK) or getattr(error, "winerror", None) not in (None, 33):
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for the bundled PyTorch CPU kernel.") from error
                    time.sleep(0.2)
            if dll.is_file():
                return
            from zstandard import ZstdDecompressor
            packed = dll.with_suffix(".dll.zst")
            expected = dll.with_suffix(".dll.sha256").read_text(encoding="ascii")
            digest = hashlib.sha256()
            # An interrupted worker can leave this file. The next lock owner
            # truncates it and never exposes partial bytes under the DLL name.
            tmp = dll.with_suffix(".dll.partial")
            try:
                with packed.open("rb") as source, ZstdDecompressor().stream_reader(source) as reader:
                    with tmp.open("wb") as dest:
                        while chunk := reader.read(512 * 1024):
                            dest.write(chunk)
                            digest.update(chunk)
                if digest.hexdigest() != expected:
                    raise ImportError("Bundled PyTorch CPU kernel failed its integrity check.")
                os.replace(tmp, dll)
            finally:
                tmp.unlink(missing_ok=True)
            # Keep only the decoded DLL while the model is in use. One-file
            # shutdown removes this whole process-private temporary directory.
            try:
                packed.unlink(missing_ok=True)
            except PermissionError:
                pass  # Windows will release a scanner's handle during/after use.


sys.meta_path.insert(0, CpuKernel())
