"""Canonical source inventory and deterministic, flat embedded runtime export.

Export rewrites include paths and records compact recurrent ARM DSP settings.
"""

import hashlib
from pathlib import Path
import posixpath
import re
import sys
from typing import NamedTuple

import arm_profiles
from arm_profiles import ARM_TARGETS, arm_preamble


LIBRARY = (Path(sys._MEIPASS) / "source" / "ai_baseon_c" if getattr(sys, "frozen", False)
           else Path(__file__).absolute().parents[1])
COMPONENTS = ("cnn", "rnn", "lstm")


class RiscvTarget(NamedTuple):
    """An ISA and ABI pair. The CPU and the board startup are selected by the user."""

    march: str
    abi: str
    backend: str = "portable"

    @property
    def flags(self) -> list[str]:
        return [f"-march={self.march}", f"-mabi={self.abi}"]


RISCV_TARGETS = {
    "rv32imc": RiscvTarget("rv32imc", "ilp32"),
    "rv32imac": RiscvTarget("rv32imac", "ilp32"),
    "rv32imafc": RiscvTarget("rv32imafc", "ilp32f"),
    "rv32imac-xxldsp": RiscvTarget("rv32imac_xxldsp", "ilp32", "nuclei_dsp"),
    "rv32imafc-zve32x": RiscvTarget("rv32imafc_zve32x", "ilp32f", "rvv"),
    "rv64gc": RiscvTarget("rv64gc", "lp64d"),
    "rv64gcv": RiscvTarget("rv64gcv", "lp64d", "rvv"),
}


RUNTIME_TARGETS = ("auto", "portable", *ARM_TARGETS, *RISCV_TARGETS)
F407_FLAGS = ARM_TARGETS["stm32f407-no-dsp"].flags


def supports_arm_dsp(target: str) -> bool:
    """The automatic bundle can still be compiled for a DSP-capable M core."""
    profile = ARM_TARGETS.get(target)
    return target == "auto" or (profile is not None and profile.backend == "arm_dsp")


def target_metadata(target: str) -> dict:
    """Keep planning, graph emission and bundled runtime build flags identical."""
    if target in ARM_TARGETS:
        return ARM_TARGETS[target].metadata()

    if target in RISCV_TARGETS:
        profile = RISCV_TARGETS[target]
        return {"riscv_gcc_target_flags": profile.flags, "riscv_backend": profile.backend}
    return {}


def riscv_preamble(target: str) -> str:
    """Check RISC-V builds while keeping a scalar host reference possible."""
    profile = RISCV_TARGETS[target]
    abi = {"ilp32": "soft", "ilp32f": "single", "lp64d": "double"}[profile.abi]
    width = profile.march[2:4]
    checks = [f"__riscv_xlen != {width}", f"!defined(__riscv_float_abi_{abi})",
              "!defined(__riscv_mul)", "!defined(__riscv_compressed)"]
    if target != "rv32imc":
        checks.append("!defined(__riscv_atomic)")
    if profile.backend == "nuclei_dsp":
        checks.append("!defined(__riscv_xxldsp)")
    elif profile.backend == "rvv":
        checks.extend(["!defined(__riscv_zve32x)", "!defined(__riscv_v_intrinsic)",
                       "__riscv_v_intrinsic < 12000"])
        if width == "64":
            checks.append("!defined(__riscv_v)")
    conditions = " || \\\n    ".join(checks)
    result = (f"#if defined(__riscv)\n#if {conditions}\n"
              f'#error "RISC-V target mismatch. Use {" ".join(profile.flags)}"\n'
              "#endif\n")
    if profile.backend == "nuclei_dsp":
        result += ('#if !defined(__has_include)\n#error "Need a Nuclei Xxldsp compiler"\n'
                   '#elif !__has_include(<rvp_intrinsic.h>)\n'
                   '#error "Missing Nuclei rvp_intrinsic.h"\n#endif\n')
    return result + "#endif\n"


def bundled_build_notes(runtime):
    sources = " ".join("runtime/" + name for name in runtime["sources"])
    common = "-std=c99 -O3 -ffp-contract=off -fno-fast-math"
    if sources:
        common += " -Iruntime"
        sources = " " + sources
    target = runtime["target"]
    notes = f"Build from the export directory. Target: {target}.\n"
    if target == "auto":
        notes += (
            "Compile for the deployment CPU with its actual ISA, FPU and ABI flags. "
            "No runtime CPU detection is required. Unsupported extensions use C kernels.\n"
        )
        if not sources:
            notes += (
                "For integer graphs, NN_GRAPH_M_CORE=4 or 7 overrides CMSIS __CORTEX_M. "
                "Armv7E-M DSP with double precision can select M7 scheduling in speed builds. "
                "A single-precision FPU alone does not identify the core.\n"
            )
    if target in ARM_TARGETS:
        notes += arm_profiles.build_notes(ARM_TARGETS[target], common, sources)

    if target in RISCV_TARGETS:
        flags = " ".join(runtime["riscv_gcc_target_flags"])
        notes += (f"  riscv64-unknown-elf-gcc {flags} {common} -c model.c{sources}\n"
                  "Use the same ISA, ABI and matching libraries for all objects and the final "
                  "link. Supply board startup, memory map and libm. Do not enable extensions "
                  "absent from the processor. For a scalar reference select portable.\n")
        if runtime["riscv_backend"] == "rvv":
            notes += ("Requires standard RVV intrinsics >= 0.12 and riscv_vector.h. "
                      "Enable vector state before inference and preserve it across RTOS switches.\n")
        if runtime["riscv_backend"] == "nuclei_dsp":
            notes += "Requires the Nuclei RV32 Xxldsp extension and rvp_intrinsic.h.\n"
    return (notes + f"\nHosted example:\n  cc {common} model.c example.c{sources} -lm -o model_example\n"
            "Optional activation approximation: compile all model and runtime C files with "
            "-DNN_FAST_ACTIVATIONS=1. Compare output scores and timing on your target before deployment.")


def source_files(library=LIBRARY, include_tests=False):
    files = []
    for directory in ("include", "src"):
        files.extend(path for path in (library / directory).rglob("*") if path.is_file())
    if include_tests:
        files.extend(path for path in (library / "tests").rglob("*")
                     if path.is_file() and path.suffix in (".c", ".h", ".py"))
    for name in ("Makefile", "CMakeLists.txt"):
        if (library / name).exists():
            files.append(library / name)
    return sorted(files)


def source_hashes(library=LIBRARY, include_tests=False):
    return {path.relative_to(library).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files(library, include_tests)}


def _target_preamble(target, components, recurrent_block):
    """Return the compile-time policy for the bundled platform header."""
    recurrent_targets = tuple(n for n in components if n != "cnn")
    dsp_flags = ()
    if len(recurrent_targets) == 1 and recurrent_block is not None:
        if type(recurrent_block) is not int or recurrent_block not in (1, 2):
            raise ValueError("recurrent_block must be 1 or 2")
        dsp_flags = {
            ("lstm", 1): ('ROTATE', 'TILE'),
            ("lstm", 2): ('ROTATE', 'TILE', 'PAIR', 'FOLD'),
            ("rnn", 1): ('ROTATE',),
            ("rnn", 2): ('ROTATE', 'PAIR', 'FOLD'),
        }[(recurrent_targets[0], recurrent_block)]
    arm = ARM_TARGETS.get(target)
    policy = arm_preamble(target) if arm else ""
    if target == "auto" or (arm and arm.backend != "portable"):
        return policy + "".join(f"#ifndef NN_RECURRENT_DSP_{name}\n#define NN_RECURRENT_DSP_{name} 1\n#endif\n"
                       for name in dsp_flags)
    if target in RISCV_TARGETS:
        policy = riscv_preamble(target)
        if RISCV_TARGETS[target].backend != "portable":
            return policy
    policy += ('#if defined(NN_FORCE_PORTABLE) && NN_FORCE_PORTABLE != 1\n'
              '#error "This model bundle requires the portable backend"\n#endif\n'
              '#ifndef NN_FORCE_PORTABLE\n#define NN_FORCE_PORTABLE 1\n#endif\n')
    return policy


def runtime_sources(architecture: str) -> list[str]:
    """Return the minimal translation units for a single exported model."""
    if architecture == "graph":
        return []
    if architecture not in COMPONENTS:
        raise ValueError("Unknown runtime architecture: " + str(architecture))
    return [architecture + ".c", "platform.c"]


def matches_runtime_sources(architecture: str, sources: object) -> bool:
    """Also accept inventories from recurrent exports that linked cnn.c."""
    if architecture not in COMPONENTS:
        return False
    expected = runtime_sources(architecture)
    return sources == expected or (architecture != "cnn" and sources == ["cnn.c", *expected])


_LOCAL_INCLUDE = re.compile(r'(?m)^([ \t]*#[ \t]*include[ \t]*")([^"\r\n]+)"')


def _bundle_files(library: Path, components: tuple[str, ...]):
    """Traverse project includes across all conditional backends, never system headers."""
    sources = library / "src"
    headers = library / "include/ai_baseon_c"
    pending = {}
    files = {}

    def register(path: Path, extension: str) -> Path:
        source = path.resolve(strict=True)
        if source.suffix != extension or not source.is_file():
            raise ValueError(f"Expected a runtime {extension} file: {source}")
        if source.is_relative_to(sources):
            relative = source.relative_to(sources)
        elif source.is_relative_to(headers):
            relative = source.relative_to(headers)
        else:
            raise ValueError(f"Include outside runtime: {source}")
        if relative in files and files[relative] != source:
            raise ValueError(f"Ambiguous runtime path: {relative}")
        if relative not in files:
            files[relative] = pending[relative] = source
        return relative

    for name in (*components, "platform"):
        register(sources / (name + ".c"), ".c")

    while pending:
        relative, source = pending.popitem()
        original = source.read_bytes()
        text = original.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")

        def rewrite(match: re.Match) -> str:
            name = match[2]
            base = library / "include" if name.startswith("ai_baseon_c/") else source.parent
            dependency = register(base / name, ".h")
            path = posixpath.relpath(dependency.as_posix(), relative.parent.as_posix())
            return f'{match[1]}{path}"'

        yield source, relative, original, _LOCAL_INCLUDE.sub(rewrite, text)


def export_runtime(destination, components=COMPONENTS, library=LIBRARY, *, recurrent_block=None,
                   target="auto"):
    """Write sources to a caller-owned directory and return their identities and build flags."""
    if target not in RUNTIME_TARGETS:
        raise ValueError("Unknown runtime target: " + str(target))
    destination = Path(destination).absolute()
    components = tuple(dict.fromkeys(components))
    if not components or any(name not in COMPONENTS for name in components):
        raise ValueError("components must be cnn, rnn, or lstm")
    library = Path(library).resolve()
    preamble = _target_preamble(target, components, recurrent_block)
    hashes = {}
    for source, relative, original, text in _bundle_files(library, components):
        output_path = destination / relative
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if relative.name == "nn_platform.h":
            text = (preamble + "\n" if preamble else "") + text
        elif relative.name == "nn_status.h":
            # This header travels with every standalone runtime. Keep the
            # complete BSD notices once, inside a file covered by the manifest.
            terms = (library.parent / "LICENSE").read_text(encoding="utf-8")
            if "*/" in terms or not terms.strip():
                raise ValueError("Invalid runtime license text")
            text = "/*\n" + terms.rstrip() + "\n */\n\n" + text
        exported = text.encode("utf-8")
        output_path.write_bytes(exported)
        hashes[relative.as_posix()] = {
            "canonical": source.relative_to(library).as_posix(),
            "canonical_sha256": hashlib.sha256(original).hexdigest(),
            "exported_sha256": hashlib.sha256(exported).hexdigest(),
        }
    result = {"sources": [name + ".c" for name in components] + ["platform.c"], "hashes": hashes}
    result["target"] = target
    result.update(target_metadata(target))
    if "rnn" in components or "lstm" in components:
        result["activation_math_contract"] = "deterministic_float32_v1"
        result["activation_math_override"] = {
            "compile_definition": "NN_FAST_ACTIVATIONS=1", "contract": "approximate_float32"}
        result["required_compile_flags"] = ["-ffp-contract=off", "-fno-fast-math"]
        result["required_fp_environment"] = "binary32_nearest_even_gradual_underflow"
    return result
