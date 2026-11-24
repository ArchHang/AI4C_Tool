"""Run a converter export on the big-endian PetaLogix MicroBlaze system model."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from qemu_tools import qemu_binary, run_command, vitis_binary


HERE = Path(__file__).resolve().parent
TARGETS = {"spartan3a-microblaze": "petalogix-s3adsp1800"}


def _run_uart(qemu, machine, work, timeout):
    # This board has no Arm-style semihosting exit. Its startup prints a distinct
    # UART record after the test function returns, then idles indefinitely.
    uart = work / "guest-uart.log"
    diagnostics = work / "qemu.log"
    uart.write_bytes(b"")
    command = [qemu, "-no-user-config", "-M", machine, "-display", "none", "-serial",
               "file:guest-uart.log", "-monitor", "none", "-nic", "none", "-device",
               "loader,file=guest.elf,cpu-num=0"]
    success, failure = b"GUEST EXIT OK\n", b"GUEST EXIT FAILED\n"
    deadline = time.monotonic() + timeout
    with diagnostics.open("wb") as log:
        with subprocess.Popen(command, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=log) as proc:
            try:
                transcript = bytearray()
                with uart.open("rb") as output:
                    while True:
                        transcript.extend(output.read())
                        if transcript.endswith((success, failure)):
                            break
                        if proc.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError(f"{machine} did not return from run_models:\n"
                                               + transcript.decode("ascii", errors="replace")
                                               + diagnostics.read_text(errors="replace"))
                        time.sleep(0.02)
                if proc.poll() not in (None, 0) or transcript.endswith(failure):
                    raise RuntimeError(f"{machine} failed:\n" + transcript.decode("ascii"))
                records = transcript[:-len(success)].decode("ascii")
                lines = records.splitlines()
                if lines[-1:] != ["END"] or any(line.startswith("FAIL") for line in lines):
                    raise RuntimeError(f"{machine} returned without a successful result stream:\n"
                                       + records)
                return records
            finally:
                # The guest verdict above is complete. Reap only this emulator instance;
                # no monitor or console input is necessary to shut down the idle CPU.
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def run_target(target, work, package, harness, *, vitis, timeout=120, extra_cflags=()):
    """Return UART scores and build identity for an unmodified converter export."""
    machine = TARGETS[target]
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    package = Path(package).resolve()
    osdir = "nt" if os.name == "nt" else "lin"
    compiler = vitis_binary(vitis, "mb-gcc", [f"gnu/microblaze/{osdir}/bin"])
    qemu = qemu_binary(vitis, "microblaze")
    runtime = json.loads((package / "manifest.json").read_text(encoding="utf-8"))["bundled_runtime"]
    sources = [package / "runtime" / file for file in runtime["sources"]]
    flags = ["-mbig-endian", "-msoft-float", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
             "-fno-fast-math", "-ffp-contract=off", "-ffunction-sections", "-fdata-sections", *extra_cflags]
    elf = work / "guest.elf"
    run_command([compiler, *flags, "-I", package, "-I", package / "runtime", HERE / "mb_start.S",
                 HERE / "mb_uart.c", Path(harness).resolve(), package / "model.c", *sources,
                 "-nostdlib", "-T", HERE / "mb_layout.ld", "-Wl,--gc-sections", "-Wl,--start-group",
                 "-lm", "-lc", "-lgcc", "-lnosys", "-Wl,--end-group", "-o", elf],
                cwd=work, timeout=timeout)
    image = elf.read_bytes()
    # ELFCLASS32, ELFDATA2MSB and EM_MICROBLAZE independently confirm the ABI.
    if image[:6] != b"\x7fELF\x01\x02" or int.from_bytes(image[18:20], "big") != 189:
        raise ValueError("Toolchain did not produce a big-endian 32-bit MicroBlaze executable")
    guest = _run_uart(qemu, machine, work, timeout)
    return {"machine": machine, "cpu": "microblaze", "endianness": "big", "flags": flags,
            "completion": "guest END and return status over UART; host stops idle emulator",
            "elf_sha256": hashlib.sha256(image).hexdigest(), "expected_backend": 1, "stdout": guest,
            "compiler_version": run_command([compiler, "--version"], cwd=work, timeout=10).splitlines()[0],
            "qemu_version": run_command([qemu, "--version"], cwd=work, timeout=10).splitlines()[0]}
