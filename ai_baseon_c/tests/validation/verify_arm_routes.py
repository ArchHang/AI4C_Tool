"""Recompute layer trials from public counts. No compiler or board connection required."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import sys

from benchmark_protocol import compare_pair, fingerprint, measure

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ai_baseon_c/tools"))
from model_converter import kernel_reloads


def require(ok: bool, message: str) -> None:
    """Keep evidence validation active even with python -O."""
    if not ok:
        raise ValueError(message)


def _records(group, objects, seen):
    """Restore the common protocol structure from the compact evidence."""
    records = {}
    order = group["order"]
    for run in group["runs"]:
        key = run["id"]
        require(key not in records and objects[key] == run["object_sha256"], "Changed object")
        captures = [[core["sha256"] for core in load] for load in run["loads"]]
        require(fingerprint(captures) == run["capture_sha256"], "Changed capture identity")
        for load in captures:
            for sha in load:
                require(sha not in seen, "Reused capture")
                seen.add(sha)
        loads = [{str(i): core["cycles"] for i, core in enumerate(load)} for load in run["loads"]]
        record = dict(conditions=group["conditions"], loads=loads, resources=run["resources"],
                      capture_sha256=run["capture_sha256"], scores_sha256=run["board_sha256"],
                      firmware_sha256=run["elf_sha256"])
        result = measure(record)
        require(result.model_id == group["model_id"] and result.condition_id == group["condition_id"],
                "Changed model or conditions")
        require(result.calls == run["calls"] and math.isclose(result.mean_ms, run["ms"]),
                "Incorrect reduction")
        rate = record["conditions"]["timing"]["counter_hz"]
        means = [statistics.mean(map(statistics.median, frames)) * 1000 / rate
                 for load in loads for frames in load.values()]
        require(math.isclose(min(means), run["min_ms"]) and math.isclose(max(means), run["max_ms"]),
                "Incorrect dispersion")
        stack = max(core["stack_bytes"] for load in run["loads"] for core in load)
        require(stack == run["resources"]["stack"] and run["image_bytes"] == run["resources"]["linked"],
                "Changed resource figures")
        require(run["board_sha256"] == group["scores_sha256"] and
                run["repeat_verified"] is True and run["guards_verified"] is True, "Unverified output")
        records[key] = record
    require(order == [*records, *reversed(records)], "Missing mirrored loads")
    for left, right in combinations(records, 2):
        compare_pair(dict(baseline=records[left], candidate=records[right],
                          order=["A" if x == left else "B" for x in order if x in (left, right)]))
    return {run["id"]: run for run in group["runs"]}


def _choose(item, rows, *, global_only=False, **limits):
    """Use exactly the same loads to replay global-only and expanded searches."""
    fields = ("id", "object_sha256", "elf_sha256", "board_sha256", "repeat_verified",
              "guards_verified", "loads", "image_bytes")
    choices = [c for c in item["study"]["candidates"] if not global_only or not c.get("layers")]
    runs = [{field: rows[c["id"]][field] for field in fields} for c in choices]
    study = dict(item["study"], candidates=choices)
    caps = dict(item["context"]["limits"], **limits)
    return kernel_reloads.select(study, dict(item["context"], runs=runs, limits=caps), choices)


def _replay_limits(item, rows):
    """Re-evaluate counterfactual memory caps on the original selection inputs only."""
    expected = item["limits_replay"]
    base = rows["default"]
    image, stack = base["image_bytes"], base["resources"]["stack"]
    for field, limits in {
        "cap_image": {"image_bytes": image},
        "cap_stack": {"stack_bytes": stack},
        "cap_both": {"image_bytes": image, "stack_bytes": stack},
        "cap_plus_2048": {"image_bytes": image + 2048},
    }.items():
        require(expected[field] == _choose(item, rows, **limits)["selected"], "Budget decision changed")


def verify(data: dict) -> tuple[int, int]:
    """Check cross-stage isolation and replay the shipped selection rule."""
    require(data["format"] == "ai4c_arm_route_evidence_v1", "Unexpected format")
    cases = {b + "/" + n for b in ("f", "h") for n in data["models"]}
    require(set(data["studies"]) == cases and cases, "Incomplete board coverage")
    calls, seen = 0, set()
    for name, item in data["studies"].items():
        model = data["models"][name.split("/")[1]]
        study = item["study"]
        objects = {c["id"]: c["object_sha256"] for c in study["candidates"]}
        first, second = item["selection"], item["confirmation"]
        require(first["model_id"] == second["model_id"] == fingerprint(model["model"])
                == model["model_id"] and model["bound_sha256"] == study["checkpoint_sha256"],
                "Unmatched checkpoint")
        x, y = first["conditions"], second["conditions"]
        require(x["platform"] == y["platform"] and x["timing"] == y["timing"]
                and dict(x["export"], goal="confirmation") == y["export"], "Changed deployment")
        require(first["scores_sha256"] == item["context"]["host_sha256"]
                and x["corpus"]["input_sha256"] == item["context"]["input_sha256"],
                "Wrong selection split")
        require(not set(x["corpus"]["samples"]).intersection(y["corpus"]["samples"])
                and x["corpus"]["input_sha256"] != y["corpus"]["input_sha256"], "No hold-out split")
        baseline = item["baseline"]
        require(baseline["new"] == objects["default"], "Wrong default")
        if baseline["old"] != baseline["new"]:
            exploratory = item["exploration"]
            prior = {row["id"]: row["object_sha256"] for row in exploratory["runs"]}
            require(prior["default"] == baseline["old"] and exploratory["conditions"] == x
                    and exploratory["scores_sha256"] == first["scores_sha256"], "Unexpected control")
            _records(exploratory, prior, set())
        screen = _records(first, objects, seen)
        test = _records(second, objects, seen)
        require(set(objects) == set(screen), "Incomplete candidate measurements")
        _replay_limits(item, screen)
        old = _choose(item, screen, global_only=True)["selected"]
        decision = _choose(item, screen)
        new = decision["selected"]
        reasons = {row["id"]: row["rejected_by"] for row in decision["candidates"]}
        require(reasons == item["limits_replay"]["rejections"], "Changed selection gates")
        require(old == item["global_pick"] and new == item["selected"], "Selection changed")
        require({"default", old, new} <= set(test), "Missing confirmation")
        for row in [*screen.values(), *test.values()]:
            require(row["resources"]["workspace"] == study["workspace_bytes"]
                    and row["resources"]["parameter_bytes"] == study["parameter_bytes"],
                    "Resource mismatch")
            calls += row["calls"]
        print(f"{name:12} {model['model_id'][:12]}  {old:10} -> {new:10} "
              f"{test['default']['ms']:10.4f} {test[old]['ms']:10.4f} {test[new]['ms']:10.4f} ms")
    return calls, len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=ROOT / "results/arm_layer_trials.json")
    total, captures = verify(json.loads(parser.parse_args().file.read_bytes()))
    print(f"Verified {captures} captures, {total} timed calls")
