"""Build exported models for a RISC-V virt guest and compare against scalar C."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LIBRARY = HERE.parents[1]
sys.path.insert(0, str(LIBRARY / "tools"))

from check_arm_kernels import CASES, RECURRENT, entry_flags, prepare
from library_sources import RISCV_TARGETS
from model_cases import _read_transcript, host_reference, write_inputs
from model_converter import convert_checkpoint
from qemu_tools import run_command
from test_model_converter import make_cnn, make_recurrent


CPUS = {
    "rv32imc": "rv32",
    "rv32imac": "sifive-e31",
    "rv32imafc": "sifive-e34",
    "rv32imac-xxldsp": "nuclei-n300,ext=_xxldsp",
    "rv32imafc-zve32x": "nuclei-n900f,ext=_zve32x",
    # This QEMU build needs Zcd explicitly for compressed fsd/fld in RV64GC.
    "rv64gc": "sifive-u54,zcd=true",
    "rv64gcv": "rv64,v=true,vlen=128,elen=64,vext_spec=v1.0",
}
BUILTINS = ("builtin-cnn", "builtin-rnn", "builtin-lstm")
DEFAULT_CASES = ("dynamic", "adaptive", "auto-ram", "wide", "rnn", "lstm", "separable",
                 "resize-tables", *BUILTINS, "backend")


def _builtin(work: Path, case: str, profile: str) -> tuple[Path, dict]:
    kind = case.removeprefix("builtin-")
    if kind == "cnn":
        state = make_cnn(length=128, channels_per_layer=(4, 6, 9)).state_dict()
        meta = {"schema": "cnn_voice_v1", "input_length": 128}
    else:
        state = make_recurrent(kind, hidden=17, width=35)[0]
        meta = {"schema": "rnn_tanh_v1" if kind == "rnn" else "lstm_ifgo_v1", "seq_length": 5}

    source = work / (case + ".pth")
    torch.save({"state_dict": state, "metadata": meta}, source)
    package = work / case
    report = convert_checkpoint(source, package, precision="both", bundle_runtime=True,
                                runtime_target=profile, optimize="balanced", weight_scaling="refine")
    rng = np.random.default_rng(1717)
    frames = rng.integers(256, size=(8, report["dimensions"]["input_elements"]), dtype=np.uint8)
    frames[0].fill(0)
    frames[1].fill(255)
    frames[2, 0::2], frames[2, 1::2] = 0, 255
    write_inputs(package, frames)
    return package, host_reference(package)


def _executable(path: Path) -> Path:
    return path.with_suffix(".exe") if os.name == "nt" else path


def _build(tc: Path, package: Path, target: str, case: str, scalar: bool) -> tuple[Path, dict]:
    profile = RISCV_TARGETS[target]
    runtime = package / "runtime"
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    bundled = manifest["bundled_runtime"]
    if bundled["target"] != "auto" and bundled["riscv_gcc_target_flags"] != profile.flags:
        raise ValueError("Packaged ISA/ABI does not match the selected build")
    sources = [runtime / name for name in bundled["sources"]]
    flags = [] if case in BUILTINS else list(entry_flags(case))
    if scalar:
        flags.append("-DNN_FORCE_PORTABLE=1")
    bin_dir = tc / "gcc/bin"
    cc = _executable(bin_dir / "riscv64-unknown-elf-gcc")
    dump = _executable(bin_dir / "riscv64-unknown-elf-objdump")
    elf = package / ("scalar.elf" if scalar else "guest.elf")
    # Disable compiler auto-vectorization so the audit checks explicit intrinsic paths.
    args = [cc, *profile.flags, "-O3", "-std=c99", "-ffp-contract=off", "-fno-fast-math",
            "-fno-tree-vectorize", "-mstrict-align", "-mcmodel=medany",
            "-ffunction-sections", "-fdata-sections", "-Wall", "-Wextra", "-Werror",
            *flags, "-I", package, "-I", runtime, "-nostartfiles", "-Wl,--gc-sections",
            "-T", HERE / "riscv_virt.ld", HERE / "riscv_start.S", HERE / "guest_model.c",
            package / "model.c", *sources, "-lm", "-lc", "-lgcc", "-lnosys", "-o", elf]
    run_command(args, cwd=package, timeout=180)
    asm = run_command([dump, "-d", elf], cwd=package, timeout=60)
    ops = re.findall(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+([\w.]+)", asm, re.M)
    counts = {name: ops.count(name) for name in ("smaqa", "smaqa.su", "vwmul.vv",
                                                "vwmulsu.vv", "vwmacc.vx", "vwredsum.vs",
                                                "vwadd.wv", "vredsum.vs", "vslide1up.vx", "vslide1down.vx")}
    return elf, counts


def _console(tc: Path, target: str, elf: Path, cpu: str) -> str:
    qemu = _executable(tc / ("qemu/bin/qemu-system-riscv" + target[2:4]))
    args = [qemu, "-machine", "virt", "-cpu", cpu, "-bios", "none", "-nographic",
            "-monitor", "none", "-kernel", elf]
    return run_command(args, cwd=elf.parent, timeout=90)


def _run(tc: Path, package: Path, target: str, elf: Path, cpu: str) -> dict:
    return _read_transcript(package, _console(tc, target, elf, cpu))


def _backend(tc: Path, work: Path, target: str) -> dict:
    """Run the library's independent int64 oracle, including worst-case row lengths."""
    profile = RISCV_TARGETS[target]
    cc = _executable(tc / "gcc/bin/riscv64-unknown-elf-gcc")
    elf = work / (target + "-dot.elf")
    args = [cc, *profile.flags, "-O3", "-std=c99", "-mcmodel=medany", "-mstrict-align",
            "-fno-tree-vectorize", "-ffp-contract=off", "-fno-fast-math", "-nostartfiles",
            "-Wl,--gc-sections", "-I", LIBRARY / "include", "-I", LIBRARY / "src",
            "-T", HERE / "riscv_virt.ld", HERE / "riscv_start.S", HERE / "riscv_backend.c",
            LIBRARY / "src/platform.c", LIBRARY / "tests/c/test_backend.c",
            "-lm", "-lc", "-lgcc", "-lnosys", "-o", elf]
    run_command(args, cwd=work, timeout=120)
    console = _console(tc, target, elf, CPUS[target]).strip()
    prefix = f"backend={profile.backend} architecture=riscv{target[2:4]} "
    match = re.fullmatch(re.escape(prefix) + r"cases=(\d+) all exact", console)
    if not match or int(match[1]) == 0:
        raise ValueError(f"Unexpected dot test output: {console[-300:]}")
    return {"backend": profile.backend, "exact_dot_cases": int(match[1])}


def _check(tc: Path, package: Path, target: str, case: str, host: dict) -> dict:
    cpu = CPUS[target]
    profile = RISCV_TARGETS[target]
    elf, counts = _build(tc, package, target, case, False)
    actual = _run(tc, package, target, elf, cpu)
    if target == "rv64gcv":
        wide = _run(tc, package, target, elf, cpu.replace("vlen=128", "vlen=256"))
        if wide != actual:
            raise ValueError("Changing VLEN altered the output")
    expected_backend = {"portable": 1, "rvv": 5, "nuclei_dsp": 6}[profile.backend]
    if case in BUILTINS and actual["backend"] != expected_backend:
        raise ValueError("Incorrect library backend")
    if profile.backend != "rvv" and any(v for k, v in counts.items() if k.startswith("v")):
        raise ValueError("Unexpected vector instruction")
    if profile.backend != "nuclei_dsp" and (counts["smaqa"] or counts["smaqa.su"]):
        raise ValueError("Unexpected Xxldsp instruction")
    if case == "narrow" and profile.backend == "rvv":
        if not counts["vslide1up.vx"] or not counts["vslide1down.vx"]:
            raise ValueError("Both horizontal vector shifts must be linked")
    if case in (*BUILTINS, *RECURRENT, "dynamic", "adaptive", "auto-ram"):
        long_rows = counts["vwadd.wv"] and counts["vredsum.vs"]
        if profile.backend == "rvv" and not (counts["vwredsum.vs"] or long_rows):
            raise ValueError("Expected vector reduction was not linked")
        if profile.backend == "nuclei_dsp" and not counts["smaqa.su" if case in BUILTINS else "smaqa"]:
            raise ValueError("Expected Nuclei multiply-accumulate was not linked")

    scalar = host
    if profile.backend != "portable" or case in (*RECURRENT, *BUILTINS):
        reference, ops = _build(tc, package, target, case, True)
        if any(ops.values()):
            raise ValueError("Forced scalar reference contains specialized dot instructions")
        scalar = _run(tc, package, target, reference, cpu)
    for field in ("workspace_bytes", "workspace_alignment", "fp32", "int8"):
        if actual[field] != scalar[field]:
            raise ValueError(f"Target differs from scalar C in {field}")
    y = np.asarray([actual["fp32"], actual["int8"]], np.uint32).view(np.float32)
    ref = np.asarray([host["fp32"], host["int8"]], np.uint32).view(np.float32)
    if not np.isfinite(y).all() or not np.allclose(y, ref, rtol=2e-5, atol=3e-5):
        raise ValueError(f"Host mismatch: {np.abs(y - ref).max()}")
    return {"instructions": counts, "workspace": actual["workspace_bytes"],
            "max_host_error": float(np.abs(y - ref).max())}


def main() -> int:
    """Run with a NucleiStudio toolchain containing gcc/bin and qemu/bin."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=CPUS, default=tuple(CPUS))
    parser.add_argument("--cases", nargs="+", choices=(*CASES, *BUILTINS, "backend"),
                        default=DEFAULT_CASES)
    parser.add_argument("--auto", action="store_true", help="Export once using automatic selection")
    parser.add_argument("--work-parent", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    tc = args.toolchain.resolve()
    results, failures = {}, {}
    with tempfile.TemporaryDirectory(dir=args.work_parent) as temp:
        for case in args.cases:
            packages = {}
            for target in args.targets:
                key = f"{case}/{target}"
                profile = "auto" if args.auto else target
                try:
                    if case == "backend":
                        results[key] = _backend(tc, Path(temp).resolve(), target)
                        print(key, "passed", flush=True)
                        continue
                    if profile not in packages:
                        work = Path(temp).resolve() / case / profile
                        work.mkdir(parents=True)
                        factory = _builtin if case in BUILTINS else prepare
                        packages[profile] = factory(work, case, profile)
                    package, host = packages[profile]
                    results[key] = _check(tc, package, target, case, host)
                    print(key, "passed", flush=True)
                except (OSError, ValueError, RuntimeError) as error:
                    failures[key] = str(error)[-1500:]
                    print(key, failures[key], flush=True)
    if args.report:
        report = {"auto": args.auto, "cpus": CPUS, "results": results, "failed": failures}
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
