"""Bounded Arm GCC compilation and inspection of a single generated model object."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

from .model_types import ConversionError


def _run(command: list, work: Path) -> str:
    """Execute only the explicitly requested host tools, never the target binary."""
    try:
        result = subprocess.run(
            command, cwd=work, env={**os.environ, "LC_ALL": "C"},
            capture_output=True, timeout=120, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ConversionError(f"Cannot run {command[0]}: {exc}") from exc
    if result.returncode:
        message = result.stderr.decode("utf-8", "replace")[-1600:]
        raise ConversionError(f"{Path(command[0]).name} failed: {message}")
    return result.stdout.decode("utf-8", "replace")


@dataclass(frozen=True)
class Toolchain:
    """User-selected compiler and the adjacent matching binutils."""

    gcc: Path
    objdump: Path
    version: str

    @classmethod
    def locate(cls, compiler: str, work: Path, *, aarch64: bool = False) -> "Toolchain":
        path = shutil.which(str(compiler))
        if not path:
            raise ConversionError("Arm GCC not found. Supply --compiler with its full path.")
        gcc = Path(path).absolute()
        machine = "aarch64-none-elf" if aarch64 else "arm-none-eabi"
        if gcc.name.lower() not in (machine + "-gcc", machine + "-gcc.exe"):
            raise ConversionError(f"Select {machine}-gcc for this core")
        objdump = gcc.with_name(machine + "-objdump" + gcc.suffix)
        if not objdump.is_file():
            raise ConversionError(f"Missing {objdump.name} next to the compiler")
        # Vitis ships the same bare-metal ABI with a vendor triplet.
        vendor = "aarch64-xilinx-elf" if aarch64 else "arm-xilinx-eabi"
        if _run([gcc, "-dumpmachine"], work).strip() not in (machine, vendor):
            raise ConversionError(f"Compiler target must be {machine} or {vendor}")
        version = _run([gcc, "-dumpfullversion"], work).strip()
        if not re.fullmatch(r"\d+(?:\.\d+){1,2}", version):
            raise ConversionError("Unrecognized Arm GCC version")
        return cls(gcc, objdump, version)

    def build(self, folder: Path, flags: list[str], *, account_memory: bool = False) -> dict:
        """Return static metrics and identity for exactly the object that was built."""
        # A tool that exits successfully without emitting fresh stack data must fail.
        (folder / "model.su").unlink(missing_ok=True)
        (folder / "model.o").unlink(missing_ok=True)
        _run([self.gcc, *flags, "-fstack-usage", "-c", "model.c", "-o", "model.o"], folder)
        obj = (folder / "model.o").read_bytes()
        asm = _run([self.objdump, "-h", "-d", "--no-show-raw-insn", "model.o"], folder)
        stack = (folder / "model.su").read_text(encoding="utf-8", errors="replace")
        metrics = {"object_sha256": hashlib.sha256(obj).hexdigest(),
                   **inspect_sections(asm), **inspect_stack(stack)}
        if account_memory:
            metrics.update(memory_cost(asm, stack, metrics["load_bytes"]))
        return metrics

    def dispatch(self, folder: Path, flags: list[str]) -> dict:
        """Read the selected object's compile-time gates using the same GCC flags.

        Evaluate expressions with the target preprocessor. A macro such as
        GRAPH_USE_DUAL_ROW may expand to an expression, not a literal 0 or 1.
        No target code is linked or executed, and no weight arrays are printed.
        """
        gates = {
            "dsp": "GRAPH_USE_ARM_DSP",
            "neon": "GRAPH_USE_NEON",
            "m4": "NN_GRAPH_M_CORE == 4",
            "m7": "NN_GRAPH_M_CORE == 7",
            "dual_row": "GRAPH_USE_DUAL_ROW",
            "dynamic_pair": "defined(GRAPH_USE_DYNAMIC_DSP)",
            "dynamic_quad": "defined(GRAPH_USE_DYNAMIC_QUAD)",
            "input_panel": "defined(GRAPH_USE_DYNAMIC_QUAD) && NN_GRAPH_USE_INPUT_PANEL",
            "direct_layout": "defined(GRAPH_DIRECT_LAYOUT)",
            "m7_feed": "defined(GRAPH_M7_FEED)",
            "channel_pipeline": "defined(GRAPH_CHANNEL_PIPE)",
            "vector_encoding": "defined(GRAPH_VECTOR_INPUT)",
        }
        lines = ['#include "model.c"', "#define AI4C_PROBE_READY 1"]
        for name, condition in gates.items():
            lines.extend((f"#if {condition}", f"#define AI4C_DISPATCH_{name} 1", "#endif"))
        probe = folder / "dispatch.c"
        probe.write_text("\n".join(lines) + "\n", encoding="ascii")
        macros = _run([self.gcc, *flags, "-E", "-dM", probe.name], folder)
        definitions = set(macros.splitlines())
        if "#define AI4C_PROBE_READY 1" not in definitions:
            raise ConversionError("Incomplete Arm preprocessor report")
        enabled = {name for name in gates if f"#define AI4C_DISPATCH_{name} 1" in definitions}
        return {
            "backend": "neon" if "neon" in enabled else "arm_dsp" if "dsp" in enabled else "c",
            "core_hint": next((core for core in ("m4", "m7") if core in enabled), None),
            "gates": sorted(enabled.difference(("dsp", "neon", "m4", "m7"))),
            "scope": "Preprocessor gates only. Bounds, shapes and tails may use generic code.",
        }


def memory_cost(asm: str, stack: str, load_bytes: int) -> dict:
    """Charge the model's own sections and nonrecursive C frames.

    The link order is unknown. Allow up to alignment-1 bytes for each
    nonempty section. A writable initializer consumes both Flash and RAM.
    Invalid or unbounded GCC records do not pass a resource budget.
    """
    flash = writable = checked = 0
    lines = asm.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Disassembly of section "):
            break
        match = re.match(r"^\s*\d+\s+\S+\s+([\da-fA-F]+)\s+", line)
        if not match or i + 1 == len(lines):
            continue
        attributes = set(lines[i + 1].replace(",", " ").split())
        size = int(match[1], 16)
        if not size or "ALLOC" not in attributes:
            continue
        align = re.search(r"2\*\*(\d+)\s*$", line)
        if not align or int(align[1]) > 31:
            raise ConversionError("Unknown Arm section alignment")
        padded = size + (1 << int(align[1])) - 1
        if "LOAD" in attributes:
            flash += padded
            checked += size
        if "READONLY" not in attributes:
            writable += padded
    if checked != load_bytes or not checked:
        raise ConversionError("Inconsistent Arm section accounting")
    # Adding all generated frames overestimates sibling call chains. Never
    # present a dynamic frame or an external library as statically bounded.
    inspect_stack(stack)
    frames = 0
    for line in stack.splitlines():
        if not line.strip():
            continue
        _, size, kind = line.rsplit("\t", 2)
        if kind.split(",")[0] != "static":
            frames = None
            break
        frames += (int(size) + 7) & ~7
    return {"flash_bytes": flash, "writable_bytes": writable,
            "model_stack_bytes": frames}


def inspect_stack(text: str) -> dict:
    """Keep compiler qualifications. A single frame is not a call-chain bound."""
    frames = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.rsplit("\t", 2)
        if len(fields) != 3 or not re.fullmatch(r"[0-9]+", fields[1]):
            raise ConversionError("Malformed GCC stack-usage record")
        source, size, kind = fields
        name = source.rsplit(":", 1)[-1]
        if not name or kind.split(",")[0] not in ("static", "dynamic"):
            raise ConversionError("Unknown GCC stack-usage qualifier")
        frames.append((int(size), name, kind))
    if not frames:
        raise ConversionError("Missing GCC stack-usage records")
    largest, name, _ = max(frames)
    return {"max_frame_bytes": largest, "largest_frame_function": name,
            "stack_qualifiers": sorted({kind for _, _, kind in frames})}


def inspect_sections(text: str) -> dict:
    """Count instructions in disassembled code, not dynamic executions or cycles."""
    if not re.search(r"file format (?:elf32-littlearm|elf64-littleaarch64)\s", text):
        raise ConversionError("Expected a little-endian Arm ELF object")
    lines = text.splitlines()
    load = code = instructions = stack = dsp = vector_mac = 0
    in_code = False
    for index, line in enumerate(lines):
        if line.startswith("Disassembly of section "):
            in_code = True
            continue
        if not in_code:
            section = re.match(r"^\s*\d+\s+\S+\s+([\da-fA-F]+)\s+", line)
            if section and index + 1 < len(lines):
                attributes = set(lines[index + 1].replace(",", " ").split())
                if {"ALLOC", "LOAD"} <= attributes:
                    size = int(section[1], 16)
                    load += size
                    if "CODE" in attributes:
                        code += size
            continue
        inst = re.match(r"^\s*[0-9a-f]+:\s+([a-z][a-z0-9.]*)(.*)", line)
        if not inst:
            continue
        mnemonic = inst[1].split(".")[0]
        operands = inst[2].split("@")[0]
        instructions += 1
        stack += int(bool(re.search(r"\[sp(?:\]|,)", operands)))
        dsp += int(mnemonic.startswith(("smlad", "smlald")))
        vector_mac += int(mnemonic in ("vmull", "vmlal", "smull", "smull2", "smlal",
                                      "smlal2", "sdot") and bool(re.search(r"\b[qv]\d+", operands)))
    if not instructions or not code or load < code:
        raise ConversionError("Missing Arm code or load sections in objdump output")
    return {"load_bytes": load, "code_bytes": code, "instructions": instructions,
            "sp_relative_instructions": stack, "dual_mac_instructions": dsp,
            "neon_widen_or_dot_instructions": vector_mac}
