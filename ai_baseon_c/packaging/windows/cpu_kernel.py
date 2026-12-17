"""Make the bundled CPU kernel available when the first model needs PyTorch."""
import os
from pathlib import Path
import sys


class CpuKernel:
    """Keep ordinary PyTorch imports on the stock loader and restore rare sources on demand."""

    def __init__(self):
        self.sources = None

    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" and self.sources is None:
            self.restore()
            from zipfile import ZipFile
            self.sources = ZipFile(Path(sys._MEIPASS) / "torch_modules.zip")
        elif fullname.startswith("torch.") and self.sources is not None:
            return self._source_spec(fullname)
        return None

    def _source_spec(self, fullname):
        """Preserve real source paths for inspection, relative imports and FX."""
        base = fullname.replace(".", "/")
        for name in (base + "/__init__.py", base + ".py"):
            try:
                entry = self.sources.getinfo(name)
            except KeyError:
                continue
            break
        else:
            return None

        if not all(part.isidentifier() for part in fullname.split(".")):
            return None
        from importlib.util import spec_from_file_location
        source = Path(sys._MEIPASS) / name
        if not source.is_file():
            # Workers can share a directory. Only publish a complete, CRC-checked
            # file and let the first writer win if two processes import it.
            source.parent.mkdir(parents=True, exist_ok=True)
            temporary = source.with_suffix(f".{os.getpid()}.partial")
            try:
                temporary.write_bytes(self.sources.read(entry))
                try:
                    temporary.rename(source)
                except FileExistsError:
                    if not source.is_file():
                        raise
            finally:
                temporary.unlink(missing_ok=True)
        return spec_from_file_location(fullname, source)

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
