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
