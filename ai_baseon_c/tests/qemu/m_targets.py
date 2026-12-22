"""Run a generated C model as bare-metal Cortex-M firmware under Vitis QEMU."""

from bisect import bisect_right
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from qemu_tools import qemu_binary, run_command, vitis_binary


HERE = Path(__file__).resolve().parent
TARGETS = {
    "m3": ("mps2-an385", "cortex-m3", 0, 1),
    "m4": ("mps2-an386", "cortex-m4", 0, 2),
    "m7": ("mps2-an500", "cortex-m7", 0, 2),
    "m55": ("mps3-an547", "cortex-m55", 0, 2),
    "f407-no-dsp": ("netduinoplus2", "cortex-m4", 0x08000000, 1),
}

# These instruction families lie outside the ARMv7-M integer / soft-float contract.
DSP_MNEMONIC = re.compile(
    r"q(?:d?add|d?sub)|sel|pkh(?:bt|tb)|[us]xt(?:ab|b)16|"
    r"(?:s|q|sh|u|uq|uh)(?:add16|asx|sax|sub16|add8|sub8)|[us]sat16|"
    r"sml(?:a|s)(?:ldx?|dx?)|smm(?:ul|la|ls)r?|smu(?:ad|sd)x?|"
    r"sm(?:ul|la)(?:l?(?:bb|bt|tb|tt)|w[bt])|usada?8|umaal"
)


def _compiler_path(vitis, compiler):
    if compiler is not None:
        found = shutil.which(str(compiler))
        if found is None:
            raise FileNotFoundError(f"Cortex-M compiler not found: {compiler}")
        return Path(found).resolve()
    osdir = "nt" if os.name == "nt" else "lin"
    return vitis_binary(vitis, "arm-none-eabi-gcc", [f"gnu/aarch32/{osdir}/gcc-arm-none-eabi/bin"])


def _audit_elf(elf, gcc, target, multilib, timeout, abi="soft"):
    """Check the *linked* image because GCC flags cannot constrain prebuilt libgcc/newlib."""
    cwd = elf.parent
    readelf = gcc.with_name(gcc.name.replace("gcc", "readelf"))
    attributes = run_command([readelf, "-A", elf], cwd=cwd, timeout=timeout)
    symbols = run_command([readelf, "-sW", elf], cwd=cwd, timeout=timeout)
    mappings = sorted((int(address, 16), kind) for address, kind in re.findall(
        r"^\s*\d+:\s*([\da-fA-F]+)\s+\d+\s+NOTYPE\s+LOCAL\s+\w+\s+\d+\s+\$([adt])(?:\.[^\s]+)?$",
        symbols, re.M))
    if not mappings or not any(kind == "t" for _, kind in mappings):
        raise ValueError("GNU ARM mapping symbols missing from the Cortex-M validation ELF")
    if "Tag_ARM_ISA_use: Yes" in attributes or any(kind == "a" for _, kind in mappings):
        raise ValueError(f"{target} linked A32 instructions from multilib '{multilib}'. "
                         "Use --m-compiler or ARM_NONE_EABI_GCC to select a Cortex-M Thumb toolchain")
    audit = {"a32_mapping_symbols": 0}
    if target != "f407-no-dsp":
        return audit
    allowed_arch = "v7" if abi == "soft" else "v7(?:E-M)?"
    if (not re.search(rf"Tag_CPU_arch:\s*(?:{allowed_arch})\s*$", attributes, re.M)
            or "Microcontroller" not in attributes
            or ("Tag_FP_arch:" in attributes) != (abi != "soft")
            or ("Tag_ABI_VFP_args: VFP registers" in attributes) != (abi == "hard")):
        raise ValueError(f"Unexpected F407 {abi} ELF attributes:\n{attributes}")
    objdump = gcc.with_name(gcc.name.replace("gcc", "objdump"))
    asm = run_command([objdump, "-d", "--no-show-raw-insn", "-j", ".text", elf],
                      cwd=cwd, timeout=timeout)
    # Skip literal pools, constant arrays and jump tables intermixed with Thumb instructions.
    locations = [address for address, _ in mappings]
    instructions = vfp = 0
    for address, mnemonic in re.findall(r"^\s*([0-9a-f]+):[ \t]+([a-z][a-z0-9]*)\b", asm, re.M):
        index = bisect_right(locations, int(address, 16)) - 1
        if index >= 0 and mappings[index][1] == "t":
            # IT blocks may append a condition to a DSP mnemonic.
            dsp = DSP_MNEMONIC.fullmatch(mnemonic)
            if mnemonic[-2:] in ("eq", "ne", "cs", "cc", "hs", "lo", "mi", "pl",
                                 "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"):
                dsp = dsp or DSP_MNEMONIC.fullmatch(mnemonic[:-2])
            if mnemonic.startswith("v"):
                vfp += 1
            if dsp or (abi == "soft" and vfp):
                raise ValueError(f"Unexpected DSP/FPU instruction at {address}: {mnemonic}")
            instructions += 1
    if not instructions:
        raise ValueError("No Thumb instructions found in F407 validation image")
    audit.update(thumb_instructions_checked=instructions, dsp_instructions=0,
                 vfp_instructions=vfp, float_abi=abi)
    return audit


def run_target(target, work, package, harness, *, vitis, timeout=120, compiler=None,
               extra_cflags=(), soft_float=False, harness_includes_model=False):
    """Compile and run one bundle. Use an M-profile Arm GCC for its matching newlib."""
    machine, cpu, rom, backend = TARGETS[target]
    work, package, vitis = (Path(item).resolve() for item in (work, package, vitis))
    work.mkdir(parents=True, exist_ok=True)
    gcc = _compiler_path(vitis, compiler or os.environ.get("ARM_NONE_EABI_GCC"))
    qemu = qemu_binary(vitis, "arm")
    runtime = json.loads((package / "manifest.json").read_text(encoding="utf-8"))["bundled_runtime"]
    abi = "soft"
    if target == "f407-no-dsp":
        if runtime["target"] not in ("stm32f407-no-dsp", "cortex-m4-no-dsp",
                                      "cortex-m4-no-dsp-soft", "cortex-m4-no-dsp-softfp"):
            raise ValueError("f407-no-dsp requires the STM32F407 no-DSP converter bundle")
        flags = list(runtime["arm_gcc_target_flags"])
        abi = runtime.get("arm_float_abi", "soft")
    else:
        flags = ["-mthumb", "-mcpu=" + cpu]
        # The Vitis AN547 machine faults on FP instructions. DSP is independent.
        if target in ("m3", "m55") or soft_float:
            flags += ["-mfloat-abi=soft"]
        else:
            fpu = "fpv4-sp-d16" if target == "m4" else "fpv5-sp-d16"
            flags += ["-mfpu=" + fpu, "-mfloat-abi=hard"]
    flags += ["-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fno-fast-math",
              "-ffp-contract=off", "-ffunction-sections", "-fdata-sections", *extra_cflags]
    link_flags = (runtime.get("arm_gcc_link_flags", flags)
                  if target == "f407-no-dsp" else flags)
    multilib = run_command([gcc, *link_flags, "-print-multi-directory"],
                           cwd=work, timeout=timeout).strip()
    elf = work / "guest.elf"
    sources = [package / "runtime" / name for name in runtime["sources"]]
    link = ["-nostdlib", "-Wl,--gc-sections", "-Wl,--build-id=none",
            f"-Wl,--defsym,qemu_rom_base={rom:#x}", "-T", HERE / "m_image.ld",
            "-Wl,--start-group", "-lm", "-lc", "-lgcc", "-lnosys", "-Wl,--end-group"]
    try:
        units = [HERE / "m_start.S", Path(harness).resolve()]
        if not harness_includes_model:
            units.append(package / "model.c")
        units.extend(sources)
        compile_cmd = [gcc, *flags, "-I", package, "-I", package / "runtime", *units]
        if target == "f407-no-dsp":
            run_command([*compile_cmd, "-c"], cwd=work, timeout=timeout)
            objects = [path.stem + ".o" for path in units]
            command = [gcc, *link_flags, *objects]
        else:
            command = compile_cmd
        run_command([*command, *link, "-o", elf], cwd=work, timeout=timeout)
    except RuntimeError as error:
        if "uses VFP register arguments" in str(error):
            raise RuntimeError(f"{cpu} hard-float ABI conflicts with GCC multilib '{multilib}'. "
                               f"Select a Cortex-M GCC with --m-compiler.\n{error}") from error
        raise

    audit = _audit_elf(elf, gcc, target, multilib, timeout, abi)
    guest = run_command([qemu, "-no-user-config", "-M", machine, "-cpu", cpu,
                         "-display", "none", "-monitor", "none",
                         "-serial", "none", "-nic", "none", "-chardev", "stdio,id=guest,signal=off",
                         "-semihosting-config", "enable=on,target=native,chardev=guest",
                         "-kernel", elf], cwd=work, timeout=timeout)
    return {"stdout": guest, "machine": machine, "cpu": cpu, "flags": flags, "multilib": multilib,
            "elf_audit": audit,
            "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(), "expected_backend": backend,
            "compiler_version": run_command([gcc, "--version"], cwd=work, timeout=timeout).splitlines()[0],
            "qemu_version": run_command([qemu, "--version"], cwd=work, timeout=timeout).splitlines()[0]}
