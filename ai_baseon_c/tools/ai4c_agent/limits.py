"""Bound each short-lived conversion before allowing it to import PyTorch."""

from __future__ import annotations

from contextlib import contextmanager
import os
import signal
import subprocess
import sys
from typing import Iterator


def limit_address_space(mib: int) -> None:
    """Apply a per-process ceiling inherited by GCC and its children on Linux."""
    if sys.platform.startswith("linux"):
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = mib * 1024**2
        if hard != resource.RLIM_INFINITY:
            cap = min(hard, cap)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


@contextmanager
def supervise(process: subprocess.Popen, mib: int) -> Iterator[None]:
    """Own just this worker tree, including any optional compiler processes."""
    if os.name == "nt":
        with _windows_job(process, mib):
            yield
        return
    try:
        yield
    finally:
        # The worker always has a new session. Never signal the caller's group.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@contextmanager
def _windows_job(process: subprocess.Popen, mib: int) -> Iterator[None]:
    """Attach while the child is blocked on stdin. Close kills all descendants."""
    import ctypes as c
    from ctypes import wintypes as w

    class Basic(c.Structure):
        _fields_ = [
            ("process_time", c.c_int64), ("job_time", c.c_int64),
            ("flags", w.DWORD), ("working_min", c.c_size_t),
            ("working_max", c.c_size_t), ("active", w.DWORD),
            ("affinity", c.c_size_t), ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class Extended(c.Structure):
        _fields_ = [
            ("basic", Basic), ("io_counters", c.c_uint64 * 6),
            ("process_bytes", c.c_size_t), ("job_bytes", c.c_size_t),
            ("process_peak", c.c_size_t), ("job_peak", c.c_size_t),
        ]

    win = c.WinDLL("kernel32", use_last_error=True)
    win.CreateJobObjectW.argtypes = (w.LPVOID, w.LPCWSTR)
    win.CreateJobObjectW.restype = w.HANDLE
    win.SetInformationJobObject.argtypes = (w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
    win.AssignProcessToJobObject.argtypes = (w.HANDLE, w.HANDLE)
    win.CloseHandle.argtypes = (w.HANDLE,)
    job = win.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    try:
        limits = Extended()
        # ACTIVE_PROCESS | JOB_MEMORY | KILL_ON_JOB_CLOSE
        limits.basic.flags = 0x8 | 0x200 | 0x2000
        limits.basic.active = 12
        limits.job_bytes = mib * 1024**2
        if not win.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        if not win.AssignProcessToJobObject(job, int(process._handle)):
            raise c.WinError(c.get_last_error())
        yield
    finally:
        win.CloseHandle(job)
