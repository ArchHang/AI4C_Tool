"""Select among complete, directly comparable measurements of generated C."""

import argparse
import json
from pathlib import Path
import re
from statistics import median

from .model_types import ConversionError


# Do not mix numerical contracts, clock domains, linker placements or workloads.
_CONTEXT = ("device", "clock_hz", "compiler", "flags", "memory", "weights_memory",
            "checkpoint_sha256", "input_sha256", "precision", "policy",
            "host_sha256", "timing_protocol")
_HASHES = ("checkpoint_sha256", "input_sha256", "host_sha256", "board_sha256",
           "model_c_sha256", "elf_sha256")


def _positive(value: object) -> bool:
    return type(value) is int and 0 < value <= 0xffffffff


def _validated_run(run: dict) -> tuple:
    """Require exact agreement with host C for this workload, including ties."""
    if not isinstance(run, dict):
        raise ConversionError("Expected a measurement record")
    for field in (*_CONTEXT, *_HASHES, "id"):
        if field == "clock_hz":
            continue
        value = run.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ConversionError(f"Missing measurement field {field}")
        if field in _HASHES and not re.fullmatch("[a-f0-9]{64}", value):
            raise ConversionError(f"Invalid SHA-256 for {field}")
    if (run["board_sha256"] != run["host_sha256"] or run.get("repeat_verified") is not True
            or run.get("guards_verified") is not True):
        raise ConversionError(f"Unverified measurement {run['id']}")
    cycles = run.get("cycles")
    if (not isinstance(cycles, list) or len(cycles) < 5
            or not all(_positive(n) for n in cycles)):
        raise ConversionError("Expected at least five valid cycle counts")
    if (not all(_positive(run.get(f)) for f in ("clock_hz", "workspace_bytes"))
            or type(run.get("parameter_bytes")) is not int
            or not 0 <= run["parameter_bytes"] <= 0xffffffff):
        raise ConversionError("Invalid clock or resource sizes")
    return tuple(run[k] for k in _CONTEXT) + (len(cycles),)


def select_measured(runs: list[dict], *, ram_budget: int | None = None,
                    parameter_budget: int | None = None) -> dict:
    """Rank one-shot candidates. This never predicts latency or changes an export."""
    if not isinstance(runs, list) or not runs:
        raise ConversionError("No measurements supplied")
    if any(v is not None and not _positive(v) for v in (ram_budget, parameter_budget)):
        raise ConversionError("Use positive byte budgets")
    context = _validated_run(runs[0])
    seen = set()
    accepted, rejected = [], []
    for run in runs:
        if _validated_run(run) != context or run["id"] in seen:
            raise ConversionError("Different measurement contexts or duplicate candidate")
        seen.add(run["id"])
        ram, params = run["workspace_bytes"], run["parameter_bytes"]
        if ((ram_budget is not None and ram > ram_budget)
                or (parameter_budget is not None and params > parameter_budget)):
            rejected.append(run["id"])
            continue
        cycles = sorted(run["cycles"])
        accepted.append({
            "id": run["id"], "model_c_sha256": run["model_c_sha256"],
            "elf_sha256": run["elf_sha256"], "workspace_bytes": ram,
            "parameter_bytes": params, "median_cycles": median(cycles),
            "p95_cycles_nearest_rank": cycles[(95 * len(cycles) - 1) // 100],
        })
    if not accepted:
        raise ConversionError("No measured configuration meets the budgets")
    # Within 1% of the best median, prefer lower footprint and tighter tails.
    best = min(row["median_cycles"] for row in accepted)
    near = [row for row in accepted if row["median_cycles"] * 100 <= best * 101]
    selected = min(near, key=lambda row: (
        row["workspace_bytes"], row["p95_cycles_nearest_rank"],
        row["parameter_bytes"], row["median_cycles"], row["id"],
    ))
    return {"selected": selected["id"], "candidates": accepted, "over_budget": rejected,
            "scope": "Exact measured workload only. Task quality is not inferred."}


_TIMING_FORMAT = "ai4c_arm_timings_v1"
_SHARED = ("device", "clock_hz", "memory", "weights_memory", "timing_protocol",
           "input_sha256", "host_sha256")


def timing_template(study: dict, *, eligible: set[str] | None = None) -> dict:
    """Pre-fill identities for distinct objects that can be tested on the device."""
    runs = [{"id": c["id"], "object_sha256": c["object_sha256"], "elf_sha256": None,
             "board_sha256": None, "repeat_verified": False, "guards_verified": False,
             "cycles": []} for c in study["candidates"]
            if "identical_to" not in c and (eligible is None or c["id"] in eligible)]
    return {"format": _TIMING_FORMAT, "study_sha256": study["study_sha256"],
            **dict.fromkeys(_SHARED), "runs": runs}


def speed_rejections(row: dict, reference: dict, wins: int, samples: int) -> list[str]:
    """Identify all missed paired-test gates using the same exact comparisons as ranking."""
    reasons = []
    if row["median_cycles"] * 100 > reference["median_cycles"] * 98:
        reasons.append("median")
    if row["p95_cycles_nearest_rank"] * 100 > reference["p95_cycles_nearest_rank"] * 101:
        reasons.append("p95")
    if wins * 5 < samples * 3:
        reasons.append("paired_wins")
    return reasons


def _faster(row: dict, reference: dict, wins: int, samples: int) -> bool:
    """Protect both typical latency and the tail on paired inputs."""
    return not speed_rejections(row, reference, wins, samples)


def _paired_wins(values: list[int], reference: list[int]) -> int:
    return sum(a < b for a, b in zip(values, reference))


def _compiled_runs(study: dict, timings: dict, allowed: list[dict]):
    """Validate paired measurements, including per-layout source identities."""
    if (not isinstance(timings, dict) or set(timings) != {*_SHARED, "format", "study_sha256", "runs"}
            or timings.get("format") != _TIMING_FORMAT
            or timings.get("study_sha256") != study["study_sha256"]):
        raise ConversionError("Timings belong to a different compilation study")
    distinct = {c["id"]: c for c in study["candidates"] if "identical_to" not in c}
    feasible = {row["id"] for row in allowed}
    raw = timings.get("runs")
    if not feasible or not isinstance(raw, list) or not len(feasible) <= len(raw) <= len(distinct):
        raise ConversionError("Supply one timing series for every object within the limits")
    shared = {key: timings[key] for key in _SHARED}
    common = {key: study[key] for key in (
        "compiler", "checkpoint_sha256", "policy", "precision")}
    runs = []
    fields = {"id", "object_sha256", "elf_sha256", "board_sha256", "repeat_verified",
              "guards_verified", "cycles"}
    for record in raw:
        if not isinstance(record, dict) or set(record) != fields:
            raise ConversionError("Missing or unexpected timing fields")
        name = record["id"]
        if (not isinstance(name, str) or name not in distinct
                or distinct[name]["object_sha256"] != record["object_sha256"]):
            raise ConversionError("Unrecognized or changed model object")
        layout = distinct[name] if "layouts" in study else study
        resources = {key: layout[key] for key in (
            "model_c_sha256", "workspace_bytes", "parameter_bytes")}
        runs.append({**shared, **common, **resources,
                     "flags": " ".join(study["flags"]), **record})
    validated = select_measured(runs)
    metrics = {row["id"]: row for row in validated["candidates"]}
    series = {row["id"]: row["cycles"] for row in runs}
    # A tighter budget can reuse a wider study. Relaxing it requires new
    # measurements for every newly eligible object, including the default.
    if not feasible.issubset(series):
        raise ConversionError("Missing timings for an object within the limits")
    samples = len(runs[0]["cycles"])
    return distinct, feasible, shared, metrics, series, samples


def select_joint(study: dict, timings: dict, allowed: list[dict], *,
                 slack_pct: int = 0) -> dict:
    """Optionally trade bounded median and p95 latency for lower Flash and RAM."""
    if type(slack_pct) is not int or not 0 <= slack_pct <= 5:
        raise ConversionError("Latency slack must be an integer from 0 to 5")
    rows, eligible, context, metrics, _, samples = _compiled_runs(
        study, timings, allowed)

    def rank(name: str) -> tuple:
        return (metrics[name]["median_cycles"],
                metrics[name]["p95_cycles_nearest_rank"],
                rows[name]["ram_bytes"], rows[name]["flash_bytes"], name)

    order = sorted(eligible, key=rank)
    fastest = selected = order[0]
    if slack_pct:
        # Keep the same reference for both limits. A small median must not
        # conceal an unrestricted slowdown on the longest frames.
        near = [key for key in order if all(
            metrics[key][field] * 100 <= metrics[fastest][field] * (100 + slack_pct)
            for field in ("median_cycles", "p95_cycles_nearest_rank"))]
        selected = min(near, key=lambda k: (rows[k]["flash_bytes"], rows[k]["ram_bytes"], rank(k)))
    return {"selected": selected, "fastest": fastest, "latency_slack_pct": slack_pct,
            "samples": samples, "context": context,
            "candidates": [metrics[key] for key in order],
            "scope": "Measured median and p95 for these inputs and eligible objects only."}


def select_compiled(study: dict, timings: dict, allowed: list[dict]) -> dict:
    """Rank kernels for a single fixed layout, retaining its speed guards."""
    distinct, feasible, shared, metrics, series, samples = _compiled_runs(
        study, timings, allowed)
    # Small gains can be noise. Protect median, tail and paired input
    # consistency when the default remains feasible under the user's limits.
    shortlist = []
    for name in sorted(feasible):
        row = metrics[name]
        if "default" in series:
            wins = _paired_wins(series[name], series["default"])
            row["paired_wins"] = wins
            if ("default" in feasible and name != "default"
                    and not _faster(row, metrics["default"], wins, samples)):
                continue
        shortlist.append(name)

    def rank(key: str) -> tuple:
        return (metrics[key]["median_cycles"], metrics[key]["p95_cycles_nearest_rank"],
                distinct[key]["load_bytes"], key)

    # Changing one layer can shift register allocation in other layers. Compare
    # complete objects and require a new win over the best eligible global policy.
    global_ids = [k for k in shortlist if not distinct[k].get("layer_overrides")]
    comparison = {}
    if global_ids and any(c.get("layer_overrides") for c in distinct.values()):
        anchor = min(global_ids, key=rank)
        comparison["global_reference"] = anchor
        for key in shortlist.copy():
            if not distinct[key].get("layer_overrides"):
                continue
            wins = _paired_wins(series[key], series[anchor])
            metrics[key]["wins_over_global"] = wins
            if not _faster(metrics[key], metrics[anchor], wins, samples):
                shortlist.remove(key)
    return {"selected": min(shortlist, key=rank), **comparison,
            "candidates": list(metrics.values()), "context": shared,
            "eligible": sorted(feasible), "shortlist": shortlist, "samples": samples,
            "scope": "User-supplied cycles for this study and workload only."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON object with a runs array")
    parser.add_argument("--case", action="append", help="Select a measured id (repeatable)")
    parser.add_argument("--ram-budget", type=int)
    parser.add_argument("--parameter-budget", type=int)
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        runs = report.get("runs") if isinstance(report, dict) else None
        if not isinstance(runs, list) or not all(isinstance(v, dict) for v in runs):
            raise ConversionError("Expected a runs array")
        if args.case:
            runs = [v for v in runs if v.get("id") in args.case]
            if len(runs) != len(args.case) or sorted(v["id"] for v in runs) != sorted(args.case):
                raise ConversionError("Unknown or duplicate measurement id")
        print(json.dumps(select_measured(runs, ram_budget=args.ram_budget,
                                         parameter_budget=args.parameter_budget), indent=2))
    except (OSError, ValueError, ConversionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
