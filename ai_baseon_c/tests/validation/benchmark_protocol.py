"""Validate one controlled A-B-B-A benchmark pair using only the Python standard library.

The board reader verifies raw captures, scores and placement before constructing
these records. This module rejects mixed workloads and recomputes the latency.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import pathlib
import re
import statistics

_PROTOCOL_FIELDS = {
    "model": ("checkpoint_sha256", "graph_sha256", "weights_sha256", "input_shape",
              "output_shape", "parameters"),
    "corpus": ("samples", "input_sha256", "validation_sha256", "preprocessing"),
    "export": ("precision", "activation", "calibration", "target", "goal", "budget",
               "numeric_sha256", "schedule_sha256"),
    "platform": ("board", "cpu", "clock_hz", "cache", "placements", "compiler", "flags",
                 "linker_sha256", "driver_sha256", "cores"),
    "timing": ("counter", "entry", "warmups", "repeats", "reduction", "trace"),
}
_PROTOCOL_RESOURCES = ("workspace", "stack", "linked", "parameter_bytes")


@dataclass(frozen=True)
class Measurement:
    """Single-core latency in milliseconds and identities for a verified record."""

    model_id: str
    condition_id: str
    mean_ms: float
    calls: int


def fingerprint(document: object) -> str:
    """Hash a canonical, finite JSON value. The display name never enters the identity."""
    payload = json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _integer(value: object, minimum: int = 1) -> bool:
    return type(value) is int and value >= minimum


def _validate_fields(fields: dict, required: tuple[str, ...]) -> None:
    if not isinstance(fields, dict):
        raise ValueError("Expected a record object")
    for name in required:
        value = fields.get(name)
        if value is None or value == "" or value == [] or value == {}:
            raise ValueError(f"Missing benchmark field {name}")
        if name.endswith("_sha256"):
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError(f"Invalid digest for {name}")


def _indices(values: list[int]) -> bool:
    return (isinstance(values, list) and bool(values)
            and all(_integer(value, 0) for value in values) and len(set(values)) == len(values))


def _validate_conditions(conditions: dict) -> None:
    for section, fields in _PROTOCOL_FIELDS.items():
        _validate_fields(conditions.get(section), fields)
    model = conditions["model"]
    for key in ("input_shape", "output_shape"):
        dims = model[key]
        if not isinstance(dims, list) or not all(_integer(size) for size in dims):
            raise ValueError(f"Invalid dimensions in {key}")
    if not _integer(model["parameters"]):
        raise ValueError("Invalid parameter count")

    platform = conditions["platform"]
    if not _indices(platform["cores"]) or not _integer(platform["clock_hz"]):
        raise ValueError("Invalid CPU or clock")
    if not isinstance(platform["flags"], list) or not all(
            isinstance(flag, str) and flag.strip() for flag in platform["flags"]):
        raise ValueError("Expected an ordered list of compiler options")
    if not _indices(conditions["corpus"]["samples"]):
        raise ValueError("Expected unique sample indices")
    timing = conditions["timing"]
    if "counter_hz" in timing and not _integer(timing["counter_hz"]):
        raise ValueError("Invalid hardware counter frequency")
    if (timing["reduction"] != "mean_of_frame_medians" or timing["trace"] is not False
            or not _integer(timing["warmups"], 0) or not _integer(timing["repeats"])):
        raise ValueError("Unexpected timing protocol")

    export = conditions["export"]
    if export["budget"] != "unset" and not _integer(export["budget"]):
        raise ValueError("Invalid workspace ceiling")
    if export["activation"] == "static":
        _validate_fields(export["calibration"], ("method", "samples", "input_sha256"))
        if not _integer(export["calibration"]["samples"]):
            raise ValueError("Invalid calibration sample count")
    elif export["activation"] not in ("dynamic", "float") or export["calibration"] != "none":
        raise ValueError("Unexpected activation policy or calibration")


def measure(record: dict) -> Measurement:
    """Reduce one raw record with equal weight per sample, core and firmware load.

    Each load maps decimal core numbers to samples in the declared order.
    Each sample holds the measured cycles only. Warmups must be excluded.
    """
    _validate_fields(record, ("conditions", "resources", "loads", "firmware_sha256",
                              "scores_sha256", "capture_sha256"))
    conditions = record["conditions"]
    if not isinstance(conditions, dict):
        raise ValueError("Missing benchmark conditions")
    _validate_conditions(conditions)
    resources = record["resources"]
    _validate_fields(resources, _PROTOCOL_RESOURCES)
    if not all(_integer(resources[key], 0) for key in _PROTOCOL_RESOURCES):
        raise ValueError("Invalid resource size")
    budget = conditions["export"]["budget"]
    if budget != "unset" and resources["workspace"] > budget:
        raise ValueError("Workspace exceeds the declared ceiling")

    platform = conditions["platform"]
    cores = {str(core) for core in platform["cores"]}
    count = len(conditions["corpus"]["samples"])
    repeats = conditions["timing"]["repeats"]
    loads = record["loads"]
    if not isinstance(loads, list) or len(loads) != 2:
        raise ValueError("Expected two firmware loads per version")
    medians = []
    for load in loads:
        if not isinstance(load, dict) or set(load) != cores:
            raise ValueError("Core coverage differs from the protocol")
        for frames in load.values():
            if not isinstance(frames, list) or len(frames) != count:
                raise ValueError("Incorrect frame count")
            for cycles in frames:
                if (not isinstance(cycles, list) or len(cycles) != repeats
                        or not all(_integer(value) and value < 2**32 for value in cycles)):
                    raise ValueError("Missing or invalid cycle count")
                medians.append(statistics.median(cycles))

    # A peripheral timer can span a longer interval than the CPU's cycle counter.
    # Keep the processor clock in the conditions even when these rates differ.
    tick_hz = conditions["timing"].get("counter_hz", platform["clock_hz"])
    return Measurement(fingerprint(conditions["model"]), fingerprint(conditions),
                       statistics.mean(medians) * 1000 / tick_hz,
                       repeats * len(medians))


def compare_pair(pair: dict) -> tuple[Measurement, Measurement]:
    """Reject mismatched conditions or score changes before computing a speedup."""
    _validate_fields(pair, ("baseline", "candidate", "order"))
    if pair["order"] != ["A", "B", "B", "A"]:
        raise ValueError("Expected a measured A-B-B-A sequence")
    left, right = pair["baseline"], pair["candidate"]
    baseline, candidate = measure(left), measure(right)
    if baseline.condition_id != candidate.condition_id:
        changed = sorted(key for key in _PROTOCOL_FIELDS
                         if left["conditions"][key] != right["conditions"][key])
        raise ValueError(f"Incomparable benchmark conditions: {changed}")
    if left["capture_sha256"] == right["capture_sha256"]:
        raise ValueError("Reused measurements")
    if left["scores_sha256"] != right["scores_sha256"]:
        raise ValueError("Output scores changed")
    return baseline, candidate


def main() -> int:
    """Check a pair, display all conditions first and optionally enforce a latency limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=pathlib.Path)
    parser.add_argument("--max-slowdown-percent", type=float)
    args = parser.parse_args()
    limit = args.max_slowdown_percent
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("Expected a finite, nonnegative slowdown limit")
    try:
        pair = json.loads(args.pair.read_text(encoding="utf-8"))
        baseline, candidate = compare_pair(pair)
    except (ValueError, OSError, OverflowError) as error:
        parser.error(str(error))

    print(json.dumps(pair["baseline"]["conditions"], ensure_ascii=False, indent=2))
    saving = 100 * (1 - candidate.mean_ms / baseline.mean_ms)
    print(f"Model {baseline.model_id}  Conditions {baseline.condition_id}")
    for key, result in (("baseline", baseline), ("candidate", candidate)):
        print(f"{key}: {result.mean_ms:.6f} ms, {result.calls} calls, {pair[key]['resources']}")
    print(f"Time saved: {saving:.3f}%")
    return 1 if limit is not None and -saving > limit else 0


if __name__ == "__main__":
    raise SystemExit(main())
