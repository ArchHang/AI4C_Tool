"""Preserve redirected output for CLI and factory workers in the windowed executable."""
import os
import sys


def _redirected_stream(handle_id):
    import _winapi
    import msvcrt
    try:
        handle = _winapi.GetStdHandle(handle_id)
        process = _winapi.GetCurrentProcess()
        copy = _winapi.DuplicateHandle(process, handle, process, 0, False, _winapi.DUPLICATE_SAME_ACCESS)
        try:
            descriptor = msvcrt.open_osfhandle(copy, os.O_WRONLY | os.O_BINARY)
        except OSError:
            _winapi.CloseHandle(copy)
            raise
        return os.fdopen(descriptor, "w", encoding="utf-8", errors="backslashreplace", buffering=1)
    except (OSError, TypeError, ValueError):
        return open(os.devnull, "w", encoding="utf-8")


if sys.stdout is None:
    sys.stdout = _redirected_stream(-11)  # STD_OUTPUT_HANDLE
if sys.stderr is None:
    sys.stderr = _redirected_stream(-12)  # STD_ERROR_HANDLE
