"""Compile contiguous Q28 arena placements and Arm kernels as one study."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shutil
import sys
import tempfile

from . import arm_cost, arm_object, compiler_schedule, deployment, emitter
from . import graph_resources, measurements, publication
from .budget import aligned_workspace
from .loaders import load_checkpoint
from .model_types import ConversionError, ModelSpec
from .schema import parse_spec


@dataclass(frozen=True)
class Limits:
    """Bytes available to one model, excluding the rest of the firmware."""

    ram_bytes: int
    flash_bytes: int
    stack_bytes: int | None = None

    def __post_init__(self) -> None:
        sizes = [self.ram_bytes, self.flash_bytes]
        if self.stack_bytes is not None:
            sizes.append(self.stack_bytes)
        if any(type(n) is not int or not 0 < n <= 0xffffffff for n in sizes):
            raise ConversionError("Use positive 32-bit byte limits")

    def rejected(self, row: dict) -> list[str]:
        """Give every binding limit, even if more than one is exceeded."""
        reasons = []
        stack = row["model_stack_bytes"]
        if stack is None:
            reasons.append("unbounded_stack")
        elif self.stack_bytes is not None and stack > self.stack_bytes:
            reasons.append("stack")
        if row["ram_bytes"] is not None and row["ram_bytes"] > self.ram_bytes:
            reasons.append("ram")
        if row["flash_bytes"] > self.flash_bytes:
            reasons.append("flash")
        return reasons


def _io_bytes(spec: ModelSpec) -> int:
    """One byte input and a distinct float score array on the Arm ABI."""
    inputs = spec.dimensions["input_elements"]
    outputs = spec.dimensions["output_elements"]
    return ((inputs + 3) & ~3) + 4 * outputs


def _layout_info(layout: graph_resources.GraphLayout, info: dict) -> dict:
    q28 = layout.locations["q28"]
    move = q28.get("planning", {}).get("pool_relocation", {})
    replay = {}
    extra = 0
    for node, entry in q28["dynamic_buffers"].items():
        count = entry["recomputed_channels"]
        if count:
            replay[node] = count
            extra += entry["extra_macs"]
    return {
        "hardware": info["hardware"],
        "strategy": move.get("strategy", "replay" if replay else "retain"),
        "copy_bytes": move.get("copy_bytes", 0),
        "recomputed_channels": replay, "extra_macs": extra,
        "workspace_bytes": aligned_workspace(layout.memory["workspace_members"]),
        "model_c_sha256": info["model_c_sha256"],
        "model_h_sha256": info["model_h_sha256"],
        "parameter_bytes": info["parameter_bytes"],
    }


def _add_rows(study: dict, key: str, layout: dict, info: dict,
              limits: Limits, seen: dict) -> None:
    """Keep a single test per byte-identical object and public ABI."""
    for variant in info["candidates"]:
        row = dict(variant)
        row.pop("identical_to", None)
        name = row["id"]
        identity = (row["object_sha256"], layout["model_h_sha256"],
                    layout["workspace_bytes"])
        row.update(id=f"{key}_{name}", layout=key, kernel=name,
                   model_c_sha256=layout["model_c_sha256"],
                   workspace_bytes=layout["workspace_bytes"],
                   parameter_bytes=layout["parameter_bytes"])
        stack = row["model_stack_bytes"]
        storage = row["workspace_bytes"] + study["io_bytes"] + row["writable_bytes"]
        row["ram_bytes"] = None if stack is None else storage + stack
        row["excluded"] = limits.rejected(row)
        if identity in seen:
            row["identical_to"] = seen[identity]
        else:
            seen[identity] = row["id"]
        study["candidates"].append(row)


def _compile_study(work: Path, base: deployment.DeploymentPlan,
                   digest: str, limits: Limits, tool: arm_object.Toolchain,
                   core: str, level: str) -> dict:
    """Generate layouts on the PC and inspect each layout/kernel pair."""
    io = _io_bytes(base.spec)
    ceiling = (limits.ram_bytes - io) & ~3
    if ceiling <= 0:
        raise ConversionError(f"RAM cannot fit {io} B of model I/O and a workspace")
    study = {
        "format": "ai4c_arm_joint_v1", "compiler": "Arm GCC " + tool.version,
        "core": core, "policy": "dynamic", "precision": "int8",
        "checkpoint_sha256": digest, "io_bytes": io,
        "limits": dict(vars(limits)), "layouts": {}, "candidates": [],
    }
    options = replace(base.options, ram_budget_bytes=ceiling)
    seen = {}
    layouts = graph_resources.joint_layouts(base.spec, base.layout, ceiling)
    for i, layout in enumerate(layouts):
        key = f"m{i}"
        plan = deployment.with_layout(base, layout, options)
        package = work / "layouts" / key
        emitter.emit_deployment(plan, package, checkpoint_sha256=digest)
        meta, source, header = compiler_schedule._package(package)
        folder = work / "objects" / key
        folder.mkdir(parents=True)
        info = compiler_schedule._compile(
            folder, tool, meta, source, header, core, level, True, joint=True)
        study["flags"] = info["flags"]
        data = _layout_info(layout, info)
        study["layouts"][key] = data
        _add_rows(study, key, data, info, limits, seen)
    if not seen:
        raise ConversionError(
            f"No integer workspace fits within {ceiling} B after model I/O")
    # Include both the actual objects and the layout-specific model sources.
    # Never accept a timing file for a different graph or resource study.
    study["study_sha256"] = compiler_schedule._hash(
        json.dumps(study, sort_keys=True).encode())
    return study


def _choose(study: dict, records: dict | None, slack_pct: int = 0,
            *, nodes: list[dict] | None = None) -> tuple[dict, list[dict]]:
    unique = [r for r in study["candidates"] if "identical_to" not in r]
    allowed = [r for r in unique if not r["excluded"]]
    if not allowed:
        reasons = sorted({s for row in unique for s in row["excluded"]})
        raise ConversionError("No joint candidate fits. Check " + ", ".join(reasons))
    if records is not None:
        result = measurements.select_joint(study, records, allowed, slack_pct=slack_pct)
        study["measurement"] = result
        best = next(r for r in allowed if r["id"] == result["selected"])
    else:
        # A feasible initial export is useful without a device. Resource
        # costs guide this fallback only, never substitute for elapsed time.
        def cost(row: dict) -> tuple:
            layout = study["layouts"][row["layout"]]
            return (layout["extra_macs"], layout["copy_bytes"],
                    row["kernel"] != "default", row["flash_bytes"],
                    row["ram_bytes"], row["id"])
        best = min(allowed, key=cost)
        if nodes is not None:
            best = arm_cost.choose(study, allowed, best, nodes)
    return best, allowed


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _publish(work: Path, out: Path, study: dict, records: dict | None,
             emit_trials: bool, slack_pct: int, nodes: list[dict] | None) -> None:
    """Ship the exact header, source and object belonging to the winner."""
    best, allowed = _choose(study, records, slack_pct, nodes=nodes)
    study.update(selected=best["id"], eligible_count=len(allowed),
                 selection="measured" if records is not None else "provisional")

    def copy_object(row: dict, target: Path) -> None:
        src = work / "objects" / row["layout"] / (row["kernel"] + ".o")
        shutil.copyfile(src, target)
        if compiler_schedule._hash(target.read_bytes()) != row["object_sha256"]:
            raise ConversionError("Selected object changed during publication")

    package = work / "layouts" / best["layout"]
    shutil.copytree(package, out, dirs_exist_ok=True)
    copy_object(best, out / "model.o")
    flags = study["flags"] + best["switches"]
    (out / "flags.rsp").write_text("\n".join(flags) + "\n", encoding="ascii")
    if records is not None:
        _write_json(out / "timings.json", records)
    if emit_trials:
        trials = out / "trials"
        trials.mkdir()
        for row in allowed:
            copy_object(row, trials / (row["id"] + ".o"))
        for key in sorted({row["layout"] for row in allowed}):
            shutil.copytree(work / "layouts" / key, out / "layouts" / key)
        template = measurements.timing_template(
            study, eligible={row["id"] for row in allowed})
        _write_json(out / "timings.template.json", template)
    _write_json(out / "schedule.json", study)
    with (out / "README.txt").open("a", encoding="utf-8") as notes:
        notes.write(
            f"\nJoint Arm plan: {best['id']} ({study['selection']}).\n"
            "Link model.o with model.h, or compile the root model.c with "
            "@flags.rsp. Do not build both or include trial layouts.\n"
            f"Estimated model RAM: {best['ram_bytes']} B including one byte "
            f"input array, float outputs and {best['model_stack_bytes']} B "
            "of model frames.\n"
            f"Model Flash estimate: {best['flash_bytes']} B. See schedule.json.\n"
            "Reserve separately for libraries, application and interrupts. "
            "Verify linker map and task stack on target.\n")


def schedule(spec: ModelSpec, destination: Path, *, checkpoint_sha256: str,
             limits: Limits, compiler: str | None = None,
             core: str = "m4", level: str = "O3",
             options: deployment.DeploymentOptions = deployment.DeploymentOptions(q28=True),
             timings: Path | None = None, emit_trials: bool = False,
             slack_pct: int = 0, predict: bool = True) -> dict:
    """Search one dynamic INT8 graph. A timing-free selection is provisional.

    Pass a validated, immutable graph and its checkpoint or state SHA-256.
    The caller supplies capacity only. No address map or device I/O is used.
    """
    if type(slack_pct) is not int or not 0 <= slack_pct <= 5 or (slack_pct and timings is None):
        raise ConversionError("Use 0 to 5 percent latency slack with measured timings only")
    if (not isinstance(limits, Limits) or type(emit_trials) is not bool
            or core not in compiler_schedule.CORES or level not in ("O2", "O3")):
        raise ConversionError("Expected a supported Arm core, O2 or O3 and valid limits")
    if (spec.architecture != "graph" or options.precision != "int8"
            or options.activation_policy != "dynamic" or not options.q28
            or options.runtime_target != "auto" or options.usage != "once"
            or options.instances != 1 or options.ram_regions
            or options.optimize not in ("manual", "balanced") or options.ram_budget_bytes is not None
            or options.flash_budget_bytes is not None):
        raise ConversionError(
            "Joint search requires one dynamic INT8 graph with integer rescaling, target auto. "
            "Supply a single RAM and Flash budget through Limits.")
    # Joint search manages its own candidate layouts and compiler budgets.
    options = replace(options, optimize="manual")
    base = deployment.plan_deployment(spec, options)
    if not base.layout.plan.q28 or not any(
            spec.metadata["nodes"][i]["op"] in ("conv1d", "conv2d", "linear")
            for i in base.layout.plan.q28):
        raise ConversionError("No supported integer-rescaled projection found")
    records = compiler_schedule._read_json(timings) if timings is not None else None
    with publication.staged_export(destination) as out:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            tool = compiler_schedule.locate(compiler, core, work)
            study = _compile_study(work, base, checkpoint_sha256,
                                   limits, tool, core, level)
            _publish(work, out, study, records, emit_trials, slack_pct,
                     spec.metadata["nodes"] if predict else None)
    return study


def plan_checkpoint(checkpoint: Path, destination: Path, *, limits: Limits,
                    **settings) -> dict:
    """Load a graph checkpoint without allowing arbitrary pickled modules."""
    state, metadata, digest = load_checkpoint(checkpoint, False)
    spec = parse_spec(state, metadata, "auto", None, None)
    return schedule(spec, destination, checkpoint_sha256=digest, limits=limits,
                    **settings)


def main(argv: list[str]) -> int:
    """Command-line entry for graph checkpoints and the Windows launcher."""
    parser = argparse.ArgumentParser(
        prog="AI4C --joint", description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ram-bytes", type=int, required=True,
                        help="Model RAM including byte input, scores and model frames")
    parser.add_argument("--flash-bytes", type=int, required=True,
                        help="Model load sections with alignment allowance")
    parser.add_argument("--stack-bytes", type=int,
                        help="Optional cap within RAM on summed model frames")
    parser.add_argument("--core", choices=compiler_schedule.CORES, default="m4")
    parser.add_argument("--compiler", help="Bare-metal GCC matching --core")
    parser.add_argument("--level", choices=("O2", "O3"), default="O3")
    parser.add_argument("--emit-trials", action="store_true")
    parser.add_argument("--no-prediction", action="store_true",
                        help="Use the resource-based baseline before measurements")
    parser.add_argument("--timings", type=Path,
                        help="Completed timing template from this exact joint study")
    parser.add_argument("--latency-slack-pct", type=int, choices=range(6), default=0,
                        help="With timings, prefer smaller Flash within median and p95 limits")
    parser.add_argument("--input-scale", type=float, default=1 / 255)
    parser.add_argument("--input-zero-point", type=int, default=0)
    parser.add_argument("--weight-scaling", default="maxabs")
    args = parser.parse_args(argv)
    try:
        options = deployment.DeploymentOptions(
            q28=True, input_scale=args.input_scale,
            input_zero_point=args.input_zero_point, weight_scaling=args.weight_scaling)
        study = plan_checkpoint(
            args.checkpoint, args.output_dir, options=options,
            limits=Limits(args.ram_bytes, args.flash_bytes, args.stack_bytes),
            core=args.core, level=args.level, compiler=args.compiler,
            timings=args.timings, emit_trials=args.emit_trials,
            slack_pct=args.latency_slack_pct, predict=not args.no_prediction)
    except (OSError, ConversionError) as exc:
        print(f"Joint planning failed: {exc}", file=sys.stderr)
        return 2
    row = next(r for r in study["candidates"] if r["id"] == study["selected"])
    print(f"{study['selection']} {row['id']} of {study['eligible_count']} feasible"
          f" | RAM {row['ram_bytes']} B including stack {row['model_stack_bytes']} B"
          f" | Flash {row['flash_bytes']} B")
    if "measurement" in study:
        data = next(r for r in study["measurement"]["candidates"] if r["id"] == row["id"])
        print("Measured median cycles:", data["median_cycles"])
    return 0
