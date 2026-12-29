"""Validate mirrored reloads before choosing a dynamic INT8 kernel schedule."""

from __future__ import annotations

import re
from statistics import mean

from . import measurements
from .errors import ConversionError

_FORMAT = "ai4c_arm_reloads_v1"
_LIMITS = ("image_bytes", "stack_bytes", "workspace_plus_stack_bytes")


def template(study: dict, eligible: set[str] | None) -> dict:
    """Extend object identities with per-core captures and linked resource limits."""
    data = measurements.timing_template(study, eligible=eligible)
    data.update(format=_FORMAT, cores=None, counter_hz=None, limits=dict.fromkeys(_LIMITS))
    for run in data["runs"]:
        del run["cycles"]
        run.update(loads=[], image_bytes=None)
    return data


def _positive(value: object) -> int:
    """Reject booleans, zero counters, wraparound values and negative costs."""
    if type(value) is not int or not 0 < value <= 0xFFFFFFFF:
        raise ConversionError("Expected a positive 32-bit counter or byte count")
    return value


def _summarize(run: dict, cores: int, seen: set[str]) -> tuple[list[int], dict]:
    """Reduce three calls per frame, preserving the pairing and reload boundaries."""
    loads = run.pop("loads", None)
    if not isinstance(loads, list) or len(loads) != 2:
        raise ConversionError("Expected two mirrored loads per kernel")
    frames = 0
    medians: list[int] = []
    blocks: list[int] = []
    stack = 0
    for load in loads:
        if not isinstance(load, list) or len(load) != cores:
            raise ConversionError("Inconsistent core count")
        for capture in load:
            if not isinstance(capture, dict) or set(capture) != {
                "sha256", "stack_bytes", "cycles"
            }:
                raise ConversionError("Expected one verified mailbox per core")
            key = capture["sha256"]
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key) or key in seen:
                raise ConversionError("Invalid or repeated capture digest")
            seen.add(key)
            stack = max(stack, _positive(capture["stack_bytes"]))
            rows = capture["cycles"]
            if not isinstance(rows, list) or not rows or (frames and len(rows) != frames):
                raise ConversionError("Mismatched frame counts")
            frames = len(rows)
            for row in rows:
                if not isinstance(row, list) or len(row) != 3:
                    raise ConversionError("Expected three calls per frame")
                medians.append(sorted(_positive(n) for n in row)[1])
            blocks.append(sum(medians[-frames:]))
    costs = {
        "stack_bytes": stack,
        "image_bytes": _positive(run.pop("image_bytes", None)),
        "mean_cycles": mean(medians),
        "load_min_cycles": min(blocks) / frames,
        "load_max_cycles": max(blocks) / frames,
    }
    return medians, costs


def _normalize(study: dict, evidence: dict) -> tuple[dict, dict, dict]:
    """Translate to the existing compiled-object verifier without mutating the input."""
    if not isinstance(evidence, dict) or evidence.get("format") != _FORMAT:
        raise ConversionError("Expected mirrored board captures from --compare-kernels")
    records = dict(evidence)
    # A board may time long inferences with a peripheral counter. Keep its
    # integer readings intact through ranking, even when CPU cycles wrap.
    records.pop("counter_hz", None)
    cores = _positive(records.pop("cores", None))
    limits = records.pop("limits", None)
    if not isinstance(limits, dict) or set(limits) != set(_LIMITS):
        raise ConversionError("Missing kernel memory limits")
    caps = {key: _positive(n) for key, n in limits.items() if n is not None}
    captures = records.get("runs")
    if not isinstance(captures, list) or len(captures) > len(study["candidates"]):
        raise ConversionError("Invalid number of kernel trials")
    seen: set[str] = set()
    normalized = []
    costs = {}
    for item in captures:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or "cycles" in item:
            raise ConversionError("Invalid kernel trial")
        run = dict(item)
        cycles, row = _summarize(run, cores, seen)
        row["workspace_plus_stack_bytes"] = study["workspace_bytes"] + row["stack_bytes"]
        costs[run["id"]] = row
        normalized.append(dict(run, cycles=cycles))
    records.update(format=measurements._TIMING_FORMAT, runs=normalized)
    return records, costs, caps


def select(study: dict, timings: dict, allowed: list[dict]) -> dict:
    """Minimize mean latency subject to accuracy, resource and repeatability guards."""
    records, costs, caps = _normalize(study, timings)
    _, feasible, shared, metrics, series, count = measurements._compiled_runs(
        study, records, allowed
    )
    counter = timings.get("counter_hz")
    counter = shared["clock_hz"] if counter is None else _positive(counter)
    for key, row in metrics.items():
        row.update(costs[key])
        row["mean_ms"] = 1000 * row["mean_cycles"] / counter
    valid = []
    for key in sorted(metrics):
        rejected = [field for field, cap in caps.items() if costs[key][field] > cap]
        if key not in feasible:
            rejected.append("compile_budget")
        metrics[key]["rejected_by"] = rejected
        if not rejected:
            valid.append(key)
    if not valid:
        raise ConversionError("No measured kernel fits the supplied limits")

    def rank(key: str) -> tuple:
        item = metrics[key]
        return (item["mean_cycles"], item["p95_cycles_nearest_rank"],
                item["image_bytes"], item["stack_bytes"], key)

    # A constrained baseline cannot veto a feasible choice. Otherwise a switch
    # must also win across reloads, so one lucky fast capture cannot decide.
    anchor = "default" if "default" in valid else min(valid, key=rank)
    reference = metrics[anchor]
    shortlist = [anchor]
    for key in valid:
        if key == anchor:
            continue
        item = metrics[key]
        wins = measurements._paired_wins(series[key], series[anchor])
        item["paired_wins"] = wins
        rejected = item["rejected_by"]
        if item["load_max_cycles"] >= reference["load_min_cycles"]:
            rejected.append("load_order")
        if item["mean_cycles"] * 100 >= reference["mean_cycles"] * 99:
            rejected.append("mean")
        rejected.extend(measurements.speed_rejections(item, reference, wins, count))
        if not rejected:
            shortlist.append(key)
    return {
        "selected": min(shortlist, key=rank),
        "eligible": valid,
        "reference": anchor,
        "shortlist": shortlist,
        "context": dict(shared, cores=timings["cores"], counter_hz=counter),
        "candidates": [metrics[key] for key in sorted(metrics)],
        "limits": caps,
        "samples": count,
        "scope": ("Two mirrored loads per object. Cycle fields count ticks at counter_hz. "
                  "Stack is an observed high-water mark."),
    }
