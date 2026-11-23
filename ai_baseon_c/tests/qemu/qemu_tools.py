"""Locate Vitis executables and keep guest output separate from tool diagnostics."""

import os
from pathlib import Path
import subprocess


def vitis_binary(vitis, name, paths):
    binary = name + (".exe" if os.name == "nt" else "")
    for directory in paths:
        candidate = Path(vitis) / directory / binary
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"{binary} missing from {vitis} ({', '.join(paths)})")


def qemu_binary(vitis, arch):
    return vitis_binary(vitis, "qemu-system-" + arch,
                        ["data/emulation/qemu_win/qemu", "data/emulation/qemu/comp/qemu_win",
                         "data/emulation/qemu/comp/qemu", "data/emulation/qemu/comp/qemu/lin64",
                         "data/emulation/qemu/lnx64", "bin/unwrapped/lnx64.o"])


def run_command(command, *, cwd, timeout):
    try:
        proc = subprocess.run(command, cwd=cwd, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{Path(command[0]).name} timed out after {timeout}s in {cwd}") from error
    if proc.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited {proc.returncode}:\n"
                           f"{proc.stdout}{proc.stderr}")
    return proc.stdout
