"""Compare verified Arm model objects after export, without rewriting model.c."""

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

from arm_profiles import ARM_TARGETS
from arm_profiles import SCHEDULE_CORES as CORES

from . import (
    arm_cost,
    arm_layers,
    arm_object,
    arm_routes,
    kernel_reloads,
    measurements,
    publication,
)
from .budget import WIDTHS, aligned_workspace
from .model_types import ConversionError

FORMAT = "ai4c_arm_schedule_v1"
_LEVELS = ("O3", "O2", "Os")
_GOALS = ("auto", "default", "size", "stack", "measured")


def locate(compiler: str | None, core: str, work: Path) -> arm_object.Toolchain:
    """Require a compiler matching the selected execution state."""
    profile = ARM_TARGETS["cortex-" + core]
    return arm_object.Toolchain.locate(compiler or profile.compiler, work,
                                       aarch64=profile.abi == "aapcs64")


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ConversionError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _read_json(path: Path) -> dict:
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ConversionError(f"JSON file exceeds 16 MiB: {path}")
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"), object_pairs_hook=_unique)
    except ConversionError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ConversionError(f"Invalid JSON in {path}") from exc
    if not isinstance(data, dict):
        raise ConversionError(f"Expected a JSON object in {path}")
    return data


def _package(path: Path) -> tuple[dict, bytes, bytes]:
    meta = _read_json(path / "manifest.json")
    q28 = meta.get("q28")
    nodes = meta.get("nodes")
    if (meta.get("schema") != "torch_graph_v1" or meta.get("precision") != "int8"
            or not isinstance(q28, dict) or q28.get("mode") not in ("dynamic", "static")
            or not isinstance(q28.get("kernel_candidates"), dict)
            or not isinstance(nodes, list) or not nodes
            or not all(isinstance(n, dict) and isinstance(n.get("op"), str) for n in nodes)
            or not any(n["op"] in ("conv1d", "conv2d", "linear") for n in nodes)
            or not re.fullmatch(r"[0-9a-f]{64}", str(meta.get("checkpoint_sha256", "")))):
        raise ConversionError("Expected an INT8 convolution or linear graph with integer rescaling")
    for key in ("workspace_bytes_lower_bound", "parameter_bytes"):
        if type(meta.get(key)) is not int or not 0 < meta[key] <= 0x7fffffff:
            raise ConversionError(f"Invalid manifest field {key}")
    source = (path / "model.c").read_bytes()
    header = (path / "model.h").read_bytes()
    runtime = meta.get("bundled_runtime")
    if (not isinstance(runtime, dict) or runtime.get("target") != "auto"
            or runtime.get("sources") != [] or b"#define GRAPH_ALLOW_SIMD 1" not in source):
        raise ConversionError("Re-export with --runtime-target auto for Arm scheduling")
    mode = b"1" if q28["mode"] == "static" else b"0"
    if (b"#define GRAPH_INT16 0" not in source or not header
            or b"#define GRAPH_Q28_STATIC " + mode not in source):
        raise ConversionError("Check that model.c, model.h and manifest.json are from one export")
    if (not any(n["op"] in ("conv1d", "conv2d") for n in nodes)
            and (q28["mode"] != "dynamic" or b"#define GRAPH_Q28_LINEAR 1" not in source
                 or not q28["kernel_candidates"].get("dense_layers"))):
        raise ConversionError("Re-export a dynamic INT8 graph with linear rescaling")
    return meta, source, header


def _workspace_bytes(meta: dict) -> int:
    """Use the Arm struct size, including padding before and after arrays."""
    members = meta.get("workspace_members")
    if members is None:
        return meta["workspace_bytes_lower_bound"]
    if not isinstance(members, list) or not members:
        raise ConversionError("Invalid Arm workspace declaration")
    for member in members:
        if (not isinstance(member, dict)
                or not isinstance(member.get("type"), str)
                or member["type"] not in WIDTHS
                or type(member.get("elements")) is not int
                or not 0 < member["elements"] <= 0x7fffffff):
            raise ConversionError("Invalid Arm workspace member")
    size = aligned_workspace(members)
    if not meta["workspace_bytes_lower_bound"] <= size <= 0x7fffffff:
        raise ConversionError("Inconsistent Arm workspace size")
    return size


def _variants(meta: dict, source: bytes, core: str, level: str) -> dict:
    """Bound the search to independent switches that never change quantization."""
    flags: dict[str, list[str]] = {"default": []}
    if level == "Os":
        return flags
    q28 = meta["q28"]
    kernels = q28["kernel_candidates"]
    convolution = any(n["op"] in ("conv1d", "conv2d") for n in meta["nodes"])
    if core.startswith("a"):
        if convolution and b"#define GRAPH_NEON_CANDIDATE 1" in source:
            flags["compact"] = ["-DNN_GRAPH_NEON_TUNE=0"]
        return flags
    if not convolution:
        return flags
    if q28["mode"] == "dynamic":
        flags["plain"] = ["-DNN_GRAPH_USE_WINDOW=0"]
        if (b"NN_GRAPH_KEEP_REPLAY" in source and b"#define GRAPH_Q28_REPLAY 0" in source):
            flags["general"] = ["-DNN_GRAPH_KEEP_REPLAY=1"]
            flags["both"] = flags["plain"] + flags["general"]
    else:
        if "static_conv1d" in kernels:
            flags["strip"] = ["-DNN_GRAPH_STATIC_PACK=" + ("0" if core == "m4" else "1")]
        if "dsp_panel" in kernels:
            flags["panel"] = ["-DNN_GRAPH_DSP_PANEL=0"]
        flags["plain"] = ["-DNN_GRAPH_USE_WINDOW=0"]
        if "strip" in flags and core == "m4":
            flags["unpacked"] = flags["strip"] + flags["plain"]
    return flags


def _kernel_trials(meta: dict, source: bytes, core: str) -> dict[str, dict]:
    """Keep the C package and floating-point ABI fixed for all whole-graph trials."""
    if meta["q28"]["mode"] != "dynamic":
        raise ConversionError("Kernel comparison requires a dynamic INT8 graph")

    profile = ARM_TARGETS["cortex-" + core]
    trials: dict[str, dict] = {"default": {"switches": []}}
    portable = ["-DNN_FORCE_SCALAR=1"]
    strict = [*portable, "-fno-tree-vectorize", "-fno-tree-slp-vectorize"]
    # Replace only the ISA option. Keep the selected FPU, float ABI and CPU tuning.
    if core in ("m4", "m7"):
        trials["scalar"] = {"switches": [*strict, "-march=armv7-m", f"-mtune={profile.cpu}"],
                            "replace_cpu": True}
    elif profile.abi == "aapcs64":
        trials["scalar"] = {"switches": [*strict, f"-mcpu={profile.cpu}+nosimd"],
                            "replace_cpu": True}

    if b"#ifndef NN_GRAPH_USE_PIPELINE" in source:
        # The mandatory compressed front end never has a full-size fallback.
        # This switch only splits optional producer/consumer pairs.
        trials["separate"] = {"switches": ["-DNN_GRAPH_USE_PIPELINE=0"]}
    # A retained 1x1 projection can reuse the input even without a pipeline.
    # Change only the layout control implemented by this target.
    if profile.abi == "aapcs64" and b"#define GRAPH_INPUT_REUSE 1" in source:
        trials["planar"] = {"switches": ["-DNN_GRAPH_USE_INPUT_PANEL=0"]}
    elif profile.abi == "aapcs64" and b"#define GRAPH_INPUT_REUSE_TRIAL 1" in source:
        trials["panel"] = {"switches": ["-DNN_GRAPH_USE_INPUT_PANEL=1"]}
    elif profile.schedule == 7 and b"#ifndef NN_GRAPH_USE_M7_FEED" in source:
        trials["planar"] = {"switches": ["-DNN_GRAPH_USE_M7_FEED=0"]}
    if b"#ifndef NN_GRAPH_USE_PIPELINE" not in source:
        # Compiler vectorization is still legal. Do not label this as scalar.
        trials["portable"] = {"switches": portable}
    return trials


def _build_flags(common: list[str], candidate: dict) -> list[str]:
    """Keep the published response file identical to the object build."""
    if candidate.get("replace_cpu"):
        common = [option for option in common if not option.startswith("-mcpu=")]
    return common + candidate["switches"]


def _compile(folder, toolchain, meta, source, header, core, level, mix_layers,
             *, joint=False, compare_kernels=False):
    profile = ARM_TARGETS["cortex-" + core]
    common = [*profile.flags, "-std=c99", "-pedantic-errors", "-ffp-contract=off",
              "-fno-fast-math", "-ffunction-sections", "-fdata-sections",
              "-" + level, "-Wall", "-Wextra", "-Werror"]
    if profile.schedule:
        common.append(f"-DNN_GRAPH_M_CORE={profile.schedule}")
    elif profile.abi != "aapcs64":
        common.append("-marm")
    (folder / "model.c").write_bytes(source)
    (folder / "model.h").write_bytes(header)
    rows, seen = [], {}
    candidates = {key: {"switches": flags}
                  for key, flags in _variants(meta, source, core, level).items()}
    hardware = arm_layers.hardware(meta, source, core, level)
    dense = arm_layers.dense_variants(hardware, core, level, joint or mix_layers)
    if "compact" in candidates:
        dense.pop("pair8", None)  # Same NEON switch, including any convolutions.
    candidates.update(dense)
    windows = meta["q28"]["kernel_candidates"].get("layer_windows")
    if not compare_kernels and profile.schedule and windows and (joint or mix_layers):
        expand = arm_layers.joint_variants if joint else arm_layers.variants
        candidates.update(expand(meta, source, core, level))
    if compare_kernels:
        candidates = _kernel_trials(meta, source, core)
        if mix_layers:
            local = arm_routes.variants(meta, source, core)
            for name, item in {**dense, **local}.items():
                if item.get("layer_overrides") and name not in candidates:
                    candidates[name] = item
            if profile.schedule and windows and not local:
                for name, item in arm_layers.variants(meta, source, core, level).items():
                    if item.get("layer_overrides"):
                        candidates.setdefault(name, item)
    for name, candidate in candidates.items():
        flags = _build_flags(common, candidate)
        if joint:
            result = toolchain.build(folder, flags, account_memory=True)
        else:
            result = toolchain.build(folder, flags)
        identity = result["object_sha256"]
        row = {"id": name, **candidate, **result}
        if identity in seen:
            row["identical_to"] = seen[identity]
        else:
            seen[identity] = name
            (folder / "model.o").rename(folder / (name + ".o"))
        rows.append(row)
    info = {"format": FORMAT, "compiler": "Arm GCC " + toolchain.version,
            "core": core, "flags": common, "model_c_sha256": _hash(source),
            "model_h_sha256": _hash(header), "checkpoint_sha256": meta["checkpoint_sha256"],
            "policy": meta["q28"]["mode"], "precision": meta["precision"],
            "workspace_bytes": _workspace_bytes(meta),
            "parameter_bytes": meta["parameter_bytes"], "candidates": rows}
    if compare_kernels:
        info["comparison"] = "whole_graph_v1"
    info["hardware"] = hardware
    info["study_sha256"] = _hash(json.dumps(info, sort_keys=True).encode())
    return info


def _eligible(row, load_limit, frame_limit, stack_goal):
    if load_limit is not None and row["load_bytes"] > load_limit:
        return False
    if stack_goal or frame_limit is not None:
        if any(k.split(",")[0] != "static" for k in row["stack_qualifiers"]):
            return False
        if frame_limit is not None and row["max_frame_bytes"] > frame_limit:
            return False
    return True


def _choose(report, goal, timings, load_limit, frame_limit, *, nodes=None):
    """Apply hard limits before any estimated or measured ranking."""
    distinct = [c for c in report["candidates"] if "identical_to" not in c]
    allowed = [c for c in distinct if _eligible(c, load_limit, frame_limit, goal == "stack")]
    if not allowed:
        raise ConversionError("No compiled object meets the supplied limits")
    if goal == "measured":
        choose = (kernel_reloads.select if report.get("comparison") == "whole_graph_v1"
                  else measurements.select_compiled)
        evidence = choose(report, timings, allowed)
        report["measurement"] = evidence
        selected = evidence["selected"]
        return next(c for c in allowed if c["id"] == selected)
    if goal == "auto":
        baseline = min(allowed, key=lambda c: (c["id"] != "default", c["load_bytes"], c["id"]))
        return arm_cost.choose(report, allowed, baseline, nodes or [])
    if goal == "default":
        if distinct[0] not in allowed:
            raise ConversionError("Default exceeds limits. Select size, stack or measured.")
        return distinct[0]
    order = ["load_bytes", "max_frame_bytes"]
    if goal == "stack":
        order.reverse()
    return min(allowed, key=lambda c: (c[order[0]], c[order[1]], c["id"] != "default"))


def schedule(package: Path, destination: Path, *, compiler: str | None, core: str,
             level: str = "O3", goal: str = "auto", timings: Path | None = None,
             max_load_bytes: int | None = None, max_frame_bytes: int | None = None,
             emit_trials: bool = False, mix_layers: bool = False,
             compare_kernels: bool = False) -> dict:
    """Compile trusted generated C into a new directory. Never execute target code.

    Raises ConversionError on unsupported options, compiler errors or mismatched
    evidence. The output includes a linkable object and its public model header.
    """
    if core not in CORES or level not in _LEVELS or goal not in _GOALS:
        raise ConversionError("Unsupported Arm target, optimization level or goal")
    if type(compare_kernels) is not bool:
        raise ConversionError("compare_kernels must be a boolean")
    if compare_kernels:
        if level == "Os":
            raise ConversionError("Compare kernels at -O2 or -O3")
        if goal == "auto":
            goal = "measured" if timings is not None else "default"
    if type(mix_layers) is not bool:
        raise ConversionError("mix_layers must be a boolean")
    if mix_layers and level == "Os":
        raise ConversionError("Layer scheduling requires -O2 or -O3")
    if (goal == "measured") != (timings is not None):
        raise ConversionError("Use --timings only and always with --goal measured")
    for limit in (max_load_bytes, max_frame_bytes):
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ConversionError("Expected positive integer byte limits")
    meta, source, header = _package(package)
    records = _read_json(timings) if timings is not None else None
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        toolchain = locate(compiler, core, work)
        report = _compile(work, toolchain, meta, source, header, core, level, mix_layers,
                          compare_kernels=compare_kernels)
        selected = _choose(report, goal, records, max_load_bytes, max_frame_bytes,
                           nodes=meta["nodes"])
        options = _build_flags(report["flags"], selected)
        # Only the chosen object's flags describe the delivered backend. This
        # audit is not a new scheduling input and does not change the study ID.
        if b"#define AI4C_GRAPH_DOT_H_" in source:
            report["compiled_dispatch"] = toolchain.dispatch(work, options)
        report.update(goal=goal, selected=selected["id"], max_load_bytes=max_load_bytes,
                      max_frame_bytes=max_frame_bytes,
                      scope="Object sections and individual GCC frames only. "
                            "No linked size, task stack or measured latency implied.")
        with publication.staged_export(destination) as out:
            if records is not None:
                (out / "timings.json").write_text(
                    json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            if emit_trials:
                trials = out / "trials"
                trials.mkdir()
                # The full study remains available for inspection. Never ask a
                # device to run a trial that violates an explicit resource cap.
                eligible = {c["id"] for c in report["candidates"] if "identical_to" not in c
                            and _eligible(c, max_load_bytes, max_frame_bytes, False)}
                template = (kernel_reloads.template(report, eligible) if compare_kernels
                            else measurements.timing_template(report, eligible=eligible))
                (out / "timings.template.json").write_text(
                    json.dumps(template, indent=2) + "\n", encoding="utf-8")
                for name in sorted(eligible):
                    shutil.copyfile(work / (name + ".o"), trials / (name + ".o"))
            shutil.copyfile(work / (selected["id"] + ".o"), out / "model.o")
            (out / "model.h").write_bytes(header)
            (out / "flags.rsp").write_text("\n".join(options) + "\n", encoding="ascii")
            (out / "schedule.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="AI4C --schedule", description=__doc__,
                                     allow_abbrev=False)
    parser.add_argument("package", type=Path, help="Trusted exported C directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--compiler", help="Bare-metal GCC matching --core")
    parser.add_argument("--core", choices=CORES, required=True)
    parser.add_argument("--level", choices=_LEVELS, default="O3")
    parser.add_argument("--goal", choices=_GOALS, default="auto")
    parser.add_argument("--max-load-bytes", type=int, help="Sum of model.o LOAD+ALLOC sections")
    parser.add_argument("--max-frame-bytes", type=int, help="Largest individual GCC stack frame")
    parser.add_argument("--timings", type=Path, help="Completed timing template for measured mode")
    parser.add_argument("--emit-trials", action="store_true",
                        help="Save distinct objects within the limits and a timing template")
    parser.add_argument("--mix-layers", action="store_true",
                        help="Add shape-aware layer trials, including in measured kernel mode")
    parser.add_argument("--compare-kernels", action="store_true",
                        help="Compare dynamic INT8 implementations on the whole graph. Auto uses paired board "
                             "timings when supplied and keeps the default otherwise.")
    args = parser.parse_args(argv)
    try:
        report = schedule(args.package, args.output_dir, compiler=args.compiler, core=args.core,
                          level=args.level, goal=args.goal, timings=args.timings,
                          max_load_bytes=args.max_load_bytes, max_frame_bytes=args.max_frame_bytes,
                          emit_trials=args.emit_trials, mix_layers=args.mix_layers,
                          compare_kernels=args.compare_kernels)
    except (OSError, ConversionError) as exc:
        print(f"Scheduling failed: {exc}", file=sys.stderr)
        return 2
    print(f"{report['compiler']} {args.core} -{args.level}, selected {report['selected']}")
    for row in report["candidates"]:
        print(f"{row['id']:<10} load={row['load_bytes']:>8} B  frame={row['max_frame_bytes']:>5} B"
              f"  instructions={row['instructions']}  SP-relative={row['sp_relative_instructions']}")
    return 0
