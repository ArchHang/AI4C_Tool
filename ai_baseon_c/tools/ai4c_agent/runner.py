"""Supervise one offline model operation without holding PyTorch in the client."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from . import interface, limits


@dataclass(frozen=True)
class Runner:
    """One operator-selected root and resource policy, never set by MCP arguments."""

    root: Path
    timeout: int = 120
    memory_mib: int = interface.DEFAULT_MEMORY

    def __post_init__(self) -> None:
        if not self.root.is_dir() or not self.root.is_absolute():
            raise interface.RequestError("Choose an existing absolute root")
        if not 1 <= self.timeout <= 900 or not 512 <= self.memory_mib <= 16384:
            raise interface.RequestError("Allowed limits: 1..900 seconds, 512..16384 MiB")

    def run(self, action: str, args: dict, cancel: threading.Event | None = None) -> dict:
        """Validate, stage and publish a single operation. No partial package on failure."""
        try:
            values = interface.validate(action, args, self.root)
            if cancel is not None and cancel.is_set():
                return interface.failure("cancelled", "Cancelled before worker startup")
            if action == "info":
                return dict(ok=True, **interface.capabilities(
                    self.root, self.timeout, self.memory_mib))
            name = values.pop("output_dir", None)
            # Export on the destination volume for a single final rename. Plans
            # use the OS temp dir and work even on a read-only model volume.
            parent = self.root if name else None
            with tempfile.TemporaryDirectory(prefix=".ai4c-", dir=parent) as folder:
                work = Path(folder).resolve()
                result = self._worker(action, values, work, cancel)
                if not result["ok"] or not name:
                    return result
                if not result.get("fits_budget"):
                    return interface.failure("budget_exceeded", "Final package exceeds budget")
                if cancel is not None and cancel.is_set():
                    return interface.failure("cancelled", "Cancelled before publication")
                dest = self.root / name
                if os.path.lexists(dest):
                    raise interface.RequestError("Destination appeared during export")
                (work / "package").rename(dest)
                result["output_dir"] = name
                return result
        except interface.RequestError as error:
            return interface.failure("invalid_arguments", str(error))
        except (OSError, subprocess.SubprocessError) as error:
            return interface.failure("io_error", str(error))

    def _worker(self, action: str, args: dict, work: Path, cancel: threading.Event | None) -> dict:
        request = interface.encode(dict(action=action, args=args, work=str(work),
                                        memory_mib=self.memory_mib))
        if len(request) > interface.MAX_PACKET:
            return interface.failure("invalid_arguments", "Request exceeds worker limit")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   TMP=str(work), TEMP=str(work), TMPDIR=str(work))
        worker = Path(__file__).resolve().with_name("worker.py")
        start = time.monotonic()
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-X", "utf8", str(worker)],
            cwd=worker.parent, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            with limits.supervise(process, self.memory_mib):
                # EOF releases the worker only after its resource guard is active.
                with process.stdin:
                    process.stdin.write(request)
                while process.poll() is None:
                    if cancel is not None and cancel.is_set():
                        return interface.failure("cancelled", "Worker cancelled")
                    if time.monotonic() - start >= self.timeout:
                        return interface.failure("timeout", "Worker exceeded its time limit")
                    try:
                        process.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        continue
        finally:
            if process.poll() is None:
                process.kill()
            process.stdin.close()
            process.wait()
        output = work / "result.json"
        if process.returncode or not output.is_file() or output.stat().st_size > interface.MAX_PACKET:
            return interface.failure("worker_failed", f"Worker exited ({process.returncode}). "
                                     "Check the Python environment and memory limit.")
        try:
            return json.loads(output.read_bytes())
        except ValueError:
            return interface.failure("worker_failed", "Invalid worker response")
