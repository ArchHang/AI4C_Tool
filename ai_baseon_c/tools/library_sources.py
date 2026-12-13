"""Canonical source inventory and deterministic, flat embedded runtime export.

Export rewrites include paths and records compact recurrent ARM DSP settings.
"""

import hashlib
from pathlib import Path
import sys


LIBRARY = (Path(sys._MEIPASS) / "source" / "ai_baseon_c" if getattr(sys, "frozen", False)
           else Path(__file__).absolute().parents[1])
COMPONENTS = ("cnn", "rnn", "lstm")
RUNTIME_TARGETS = ("auto", "portable", "stm32f407-no-dsp")
F407_FLAGS = ("-mthumb", "-march=armv7-m", "-mtune=cortex-m4", "-mfloat-abi=soft")


def bundled_build_notes(runtime):
    sources = " ".join("runtime/" + name for name in runtime["sources"])
    common = "-std=c11 -O3 -ffp-contract=off -fno-fast-math"
    if sources:
        common += " -Iruntime"
        sources = " " + sources
    target = runtime["target"]
    notes = f"Build from the export directory. Target: {target}.\n"
    if target == "stm32f407-no-dsp":
        flags = " ".join(runtime["arm_gcc_target_flags"])
        notes += (f"\nSTM32F407 / scalar Thumb-2, software float ABI:\n"
                  f"  arm-none-eabi-gcc {flags} {common} -c model.c{sources}\n"
                  "Apply the same CPU and ABI flags to the firmware build and link. "
                  "Use the board startup and linker script from your F407 project.\n"
                  "Use a Cortex-M toolchain whose libgcc, libc and libm support Thumb "
                  "and the soft-float ABI. CPU flags alone cannot change prebuilt libraries.\n"
                  f"  arm-none-eabi-gcc {flags} -print-libgcc-file-name\n"
                  "Check the linked firmware with arm-none-eabi-readelf -A and -sW: "
                  "Cortex-M executes Thumb, so A32 code ($a mapping symbols) is incompatible.\n")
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
    if target == "auto":
        return "".join(f"#ifndef NN_RECURRENT_DSP_{name}\n#define NN_RECURRENT_DSP_{name} 1\n#endif\n"
                       for name in dsp_flags)
    policy = ('#if defined(NN_FORCE_PORTABLE) && NN_FORCE_PORTABLE != 1\n'
              '#error "This model bundle requires the portable backend"\n#endif\n'
              '#ifndef NN_FORCE_PORTABLE\n#define NN_FORCE_PORTABLE 1\n#endif\n')
    if target == "stm32f407-no-dsp":
        policy += ('#if defined(__arm__) && (!defined(__ARM_ARCH_7M__) || defined(__ARM_FEATURE_DSP) \\\n'
                   '    || defined(__ARM_PCS_VFP) || (defined(__ARM_FP) && __ARM_FP != 0))\n'
                   '#error "Use the Armv7-M soft-float compiler flags in README.txt for this bundle"\n'
                   '#endif\n')
    return policy


def _bundle_files(library, components):
    """Map the canonical files required by these operators to their bundle layout."""
    paths = [(library / "src" / (name + ".c"), Path(name + ".c")) for name in components]
    paths += [(library / "include/ai_baseon_c" / (name + ".h"), Path(name + ".h"))
              for name in components]
    paths += [(library / "src/platform.c", Path("platform.c")),
              (library / "include/ai_baseon_c/nn_platform.h", Path("nn_platform.h")),
              (library / "include/ai_baseon_c/nn_status.h", Path("nn_status.h")),
              (library / "src/quantization.h", Path("quantization.h")),
              (library / "src/nn_math.h", Path("nn_math.h")),
              (library / "src/kernels/nn_fir_f32.h", Path("kernels/nn_fir_f32.h")),
              (library / "src/kernels/nn_silu_s8.h", Path("kernels/nn_silu_s8.h")),
              (library / "src/kernels/nn_round.h", Path("kernels/nn_round.h")),
              (library / "src/kernels/nn_dot.h", Path("kernels/nn_dot.h"))]
    if "rnn" in components or "lstm" in components:
        paths.append((library / "include/ai_baseon_c/nn_recurrent.h", Path("nn_recurrent.h")))
        for name in ("nn_activations.h", "recurrent_internal.h", "kernels/nn_recurrent_projection.h"):
            paths.append((library / "src" / name, Path(name)))
    paths += [(path, Path("kernels/backends") / path.name)
              for path in sorted((library / "src/kernels/backends").glob("*.h"))]
    return paths


def export_runtime(destination, components=COMPONENTS, library=LIBRARY, *, recurrent_block=None,
                   target="auto"):
    """Write sources to a caller-owned directory and return their identities and build flags."""
    if target not in RUNTIME_TARGETS:
        raise ValueError("Unknown runtime target: " + str(target))
    destination = Path(destination).absolute()
    components = tuple(dict.fromkeys(components))
    if any(name not in COMPONENTS for name in components):
        raise ValueError("components must be cnn, rnn, or lstm")
    if "cnn" not in components:
        components = ("cnn",) + components  # recurrent heads use CNN APIs
    preamble = _target_preamble(target, components, recurrent_block)
    hashes = {}
    for source, relative in _bundle_files(library, components):
        output_path = destination / relative
        output_path.parent.mkdir(parents=True, exist_ok=True)
        original = source.read_bytes()
        text = original.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        for name in components:
            text = text.replace('"../include/ai_baseon_c/' + name + '.h"',
                                '"' + name + '.h"')
        text = text.replace('"../../include/ai_baseon_c/nn_platform.h"', '"../nn_platform.h"')
        text = text.replace('"../include/ai_baseon_c/nn_platform.h"', '"nn_platform.h"')
        text = text.replace('"ai_baseon_c/nn_platform.h"', '"nn_platform.h"')
        if relative.name == "nn_platform.h":
            text = (preamble + "\n" if preamble else "") + text
        exported = text.encode("utf-8")
        output_path.write_bytes(exported)
        hashes[relative.as_posix()] = {
            "canonical": source.relative_to(library).as_posix(),
            "canonical_sha256": hashlib.sha256(original).hexdigest(),
            "exported_sha256": hashlib.sha256(exported).hexdigest(),
        }
    result = {"sources": [name + ".c" for name in components] + ["platform.c"], "hashes": hashes}
    result["target"] = target
    if target == "stm32f407-no-dsp":
        result["arm_gcc_target_flags"] = list(F407_FLAGS)
    if "rnn" in components or "lstm" in components:
        result["activation_math_contract"] = "deterministic_float32_v1"
        result["activation_math_override"] = {
            "compile_definition": "NN_FAST_ACTIVATIONS=1", "contract": "approximate_float32"}
        result["required_compile_flags"] = ["-ffp-contract=off", "-fno-fast-math"]
        result["required_fp_environment"] = "binary32_nearest_even_gradual_underflow"
    return result
