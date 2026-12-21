"""Build one unmodified converter package and execute it on a Vitis Arm machine."""

import hashlib
import json
import os
from pathlib import Path

from qemu_tools import qemu_binary, run_command, vitis_binary


HERE = Path(__file__).resolve().parent
# The virtual A7 board has RAM at 0x40000000. The Xilinx boards have RAM at 0.
# Leave 1 MiB below the ELF so the emulator's reset/boot data remains separate.
TARGETS = {
    "zynq-a9": ("xilinx-zynq-a9", "cortex-a9", 32, 0x00100000),
    "zynqmp-a53": ("xlnx-zcu102", "cortex-a53", 64, 0x00100000),
    "versal-a72": ("xlnx-versal-virt", "cortex-a72", 64, 0x00100000),
    "virt-a7": ("virt", "cortex-a7", 32, 0x40100000),
}


def compiler_path(vitis, target):
    """Locate the same A-profile toolchain for compilation and ELF inspection."""
    bits = TARGETS[target][2]
    osdir = "nt" if os.name == "nt" else "lin"
    tool = "aarch64-none-elf" if bits == 64 else "arm-none-eabi"
    gccdir = (f"gnu/aarch64/{osdir}/aarch64-none/bin" if bits == 64 else
              f"gnu/aarch32/{osdir}/gcc-arm-none-eabi/bin")
    return vitis_binary(vitis, tool + "-gcc", [gccdir])


def run_target(target, work, package, harness, *, vitis, timeout=120, extra_cflags=(),
               dotprod=False, harness_includes_model=False):
    """Return the guest's full output and the build identity for one exported model."""
    machine, cpu, bits, base = TARGETS[target]
    if dotprod:
        if bits != 64:
            raise ValueError("The dot-product guest requires an AArch64 toolchain")
        machine, cpu, base = "virt", "max", 0x40100000
    package = Path(package).resolve()
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    vitis = Path(vitis).resolve()
    arch = "aarch64" if bits == 64 else "arm"
    compiler = compiler_path(vitis, target)
    qemu = qemu_binary(vitis, arch)
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    runtime = manifest["bundled_runtime"]
    sources = [package / "runtime" / file for file in runtime["sources"]]
    if not harness_includes_model:
        sources.insert(0, package / "model.c")
    arch_flag = "-march=armv8.2-a+dotprod" if dotprod else "-mcpu=" + cpu
    flags = [arch_flag, "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror",
             "-fno-fast-math", "-ffp-contract=off", "-ffunction-sections", "-fdata-sections", *extra_cflags]
    if bits == 32:
        flags.extend(["-marm", "-mfpu=neon", "-mfloat-abi=hard"])
    elf = work / "guest.elf"
    link = ["-nostdlib", "-Wl,--gc-sections", f"-Wl,--defsym,ram_base={base:#x}",
            "-T", HERE / "arm_layout.ld", "-Wl,--start-group", "-lm", "-lc",
            "-lgcc", "-lnosys", "-Wl,--end-group"]
    run_command([compiler, *flags, "-I", package, "-I", package / "runtime", HERE / "arm_start.S",
                 Path(harness).resolve(), *sources, *link, "-o", elf],
                cwd=work, timeout=timeout)
    image = elf.read_bytes()
    elf_class, elf_machine = (2, 183) if bits == 64 else (1, 40)
    if (image[:4] != b"\x7fELF" or image[4:6] != bytes((elf_class, 1)) or
            int.from_bytes(image[18:20], "little") != elf_machine):
        raise ValueError(f"Toolchain did not produce the expected little-endian Arm ELF for {cpu}")
    guest = run_command([qemu, "-no-user-config", "-M", machine, "-cpu", cpu, "-display", "none", "-serial", "none",
                         "-monitor", "none", "-nic", "none", "-chardev", "stdio,id=guest,signal=off",
                         "-semihosting-config", "enable=on,target=native,chardev=guest",
                         "-device", "loader,file=guest.elf,cpu-num=0"], cwd=work, timeout=timeout)
    return {"machine": machine, "cpu": cpu, "endianness": "little", "flags": flags,
            "elf_sha256": hashlib.sha256(image).hexdigest(),
            "compiler_version": run_command([compiler, "--version"], cwd=work, timeout=10).splitlines()[0],
            "qemu_version": run_command([qemu, "--version"], cwd=work, timeout=10).splitlines()[0],
            "expected_backend": 1 if runtime["target"] == "portable" else 3, "stdout": guest}
