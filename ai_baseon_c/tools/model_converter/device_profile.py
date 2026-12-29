"""Profile exact generated programs, never extrapolate timings across models."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zipfile

from .model_types import ConversionError


_SCHEMA = "ai4c_device_profile_v1"
_MAX_PROFILE_BYTES = 64 * 1024
_COSTS = ("p95_cycles", "image_bytes", "stack_bytes")
_RAM = "context_plus_stack_bytes"


@dataclass(frozen=True)
class Request:
    """File inputs and outputs for the optional second deployment pass."""

    checkpoint: str | None
    archive: Path | None = None
    measurements: Path | None = None


def _identity(index, trial):
    return dict(trial=index, model_c_sha256=trial["model_c_sha256"],
                model_h_sha256=trial["model_h_sha256"])


def _signature(report, checkpoint, indices):
    # Commit to the calibration and control stream, not only the weights.
    body = {k: report.get(k) for k in (
        "entry", "inputs_sha256", "stream", "groups_sha256",
        "task_sha256", "protect_correct_labels")}
    body["programs"] = [_identity(i, report["trials"][i]) for i in indices]
    body["checkpoint"] = checkpoint
    if "algebra" in report:
        body["algebra"] = {key: report["algebra"][key] for key in ("target", "goal", "limits")}
    if "joint" in report:
        # Two targets may share source text while requiring different
        # compiler flags. A measurement for one must not rank the other.
        body["joint"] = {
            key: report["joint"][key] for key in ("target", "goal")}
        if report["joint"].get("dynamic_only"):
            body["joint"]["dynamic_only"] = True
        body["costs"] = [
            (report["trials"][i]["ram_bytes"],
             report["trials"][i]["parameter_bytes"]) for i in indices]
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _shortlist(report):
    """One training winner per activation layout, plus the two controls."""
    if "algebra" in report:
        return [i for i, item in enumerate(report["trials"]) if not item.get("fit_veto")]
    winners = {}
    trials = report["trials"]
    for i, trial in enumerate(trials):
        key = tuple(sorted(trial["int16_activations"]))
        if "joint" in report:
            key = (trial["activation_policy"], trial["calibration_method"],
                   trial["optimize"], trial.get("unsigned_head"), trial["ram_bytes"], key)
        if ("task" in trial
                and trial["task"]["fit"] > trials[0]["task"]["fit"]):
            continue
        prior = winners.get(key)
        if prior is None or trial["fit_rmse"] < trials[prior]["fit_rmse"]:
            winners[key] = i
    return sorted({0, report["selected"], *winners.values()})


def _archive(path, report, indices, signature, render):
    """Only write generated programs and a blank timing sheet to staging."""
    rows = []
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for index in indices:
            folder = render(index)
            row = _identity(index, report["trials"][index])
            row.update(dict.fromkeys(_COSTS))
            rows.append(row)
            for name in ("model.c", "model.h", "manifest.json"):
                bundle.write(folder / name, f"{index}/{name}")
        template = dict(schema=_SCHEMA, signature=signature, device="",
                        build="", clock_hz=None, max_rmse_ratio=1.0,
                        min_speedup_percent=0.5,
                        limits=dict.fromkeys(_COSTS), measurements=rows)
        if "algebra" in report:
            template["min_speedup_percent"] = 1.0
        if "joint" in report:
            template["limits"][_RAM] = None
            if report["joint"]["goal"] in ("balanced", "ram", "flash"):
                template["min_cost_reduction_percent"] = template.pop("min_speedup_percent")
        bundle.writestr("profile.json", json.dumps(template, indent=2))


def _integer(value):
    return type(value) is int and 0 < value < 2**53


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ConversionError("Duplicate field in device profile")
    return obj


def _load(path, report, indices, signature):
    try:
        if not path.is_file():
            raise ConversionError("Expected a device profile JSON file")
        with path.open("rb") as src:
            raw = src.read(_MAX_PROFILE_BYTES + 1)
        if len(raw) > _MAX_PROFILE_BYTES:
            raise ConversionError("Device profile exceeds 64 KiB")
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
    except (ValueError, OSError, RecursionError) as exc:
        raise ConversionError(f"Invalid device profile: {exc}") from exc

    fields = {"schema", "signature", "device", "build", "clock_hz",
              "max_rmse_ratio", "limits", "measurements"}
    joint = report.get("joint")
    metric = ("min_cost_reduction_percent"
              if joint and joint["goal"] in ("balanced", "ram", "flash")
              else "min_speedup_percent")
    if isinstance(data, dict) and metric in data:
        fields.add(metric)
    if (not isinstance(data, dict) or set(data) != fields
            or data["schema"] != _SCHEMA or data["signature"] != signature):
        raise ConversionError("Device profile schema or program signature mismatch")
    for key in ("device", "build"):
        value = data[key]
        if (not isinstance(value, str) or not value.strip()
                or len(value) > 256 or not value.isprintable()):
            raise ConversionError(f"Invalid device profile {key}")
    ratio, limits = data["max_rmse_ratio"], data["limits"]
    if not _integer(data["clock_hz"]):
        raise ConversionError("Expected a positive integer clock_hz")
    if type(ratio) not in (int, float) or not 1 <= ratio <= 100:
        raise ConversionError("Expected max_rmse_ratio in [1,100]")
    threshold = data.setdefault(metric, 0.5)
    if type(threshold) not in (int, float) or not 0 <= threshold < 100:
        raise ConversionError(f"Expected {metric} in [0,100)")
    required = set(_COSTS)
    if joint:
        required.add(_RAM)
    if (not isinstance(limits, dict) or set(limits) != required
            or any(v is not None and not _integer(v) for v in limits.values())):
        raise ConversionError("Profile limits require positive integers or null")

    rows = data.pop("measurements")
    if not isinstance(rows, list) or len(rows) != len(indices):
        raise ConversionError("Missing candidate measurements")
    measurements = {}
    for row in rows:
        index = row.get("trial") if isinstance(row, dict) else None
        if type(index) is not int or index not in indices or index in measurements:
            raise ConversionError("Unknown or duplicate device profile trial")
        identity = _identity(index, report["trials"][index])
        if (set(row) != set(identity).union(_COSTS)
                or any(row[k] != v for k, v in identity.items())
                or not all(_integer(row[k]) for k in _COSTS)):
            raise ConversionError(f"Invalid measurements or hashes for trial {index}")
        measurements[index] = row
    data["sha256"] = hashlib.sha256(raw).hexdigest()
    return data, measurements


def _allowed(trial, anchor, ratio, split, *, per_group=False):
    """Bound reconstruction drift and preserve the task metric separately."""
    keys = ("fit_rmse",) if split == "fit" else (
        "holdout_rmse", "holdout_tail_rmse")
    for part in (None, "hidden"):
        if part is not None and part not in anchor:
            continue
        a, b = (trial[part], anchor[part]) if part else (trial, anchor)
        if any(k in b and a[k] > ratio * b[k] for k in keys):
            return False
    if per_group:
        for field in ("groups", "group_task"):
            if field in anchor:
                factor = ratio if field == "groups" else 1.0
                if any(a > factor * b for a, b in zip(
                        trial[field][split], anchor[field][split])):
                    return False
    elif "groups" in anchor:
        if max(trial["groups"][split]) > ratio * max(anchor["groups"][split]):
            return False
    if "task" in anchor:
        for key, loss in anchor["task"].items():
            if key.startswith(split) and trial["task"][key] > loss:
                return False
    return True


def _choose(report, data, rows, approve):
    trials = report["trials"]
    # A device may invalidate a MAC-only forecast. Always compare to unmodified C.
    algebra = "algebra" in report
    prior = 0 if algebra else report["selected"]
    anchor = trials[prior]
    ratio = data["max_rmse_ratio"]
    joint = report.get("joint")
    feasible = []
    for index, row in rows.items():
        if algebra and row["image_bytes"] > rows[0]["image_bytes"]:
            continue
        usage = dict(row)
        if joint:
            usage[_RAM] = trials[index]["ram_bytes"] + row["stack_bytes"]
        if any(limit is not None and usage[k] > limit
               for k, limit in data["limits"].items()):
            continue
        if joint and not _allowed(trials[index], trials[0], 1, "fit", per_group=True):
            continue
        if _allowed(trials[index], anchor, ratio, "fit", per_group=bool(joint)):
            feasible.append(index)
    if not feasible:
        raise ConversionError("No measured program meets resource and fit limits")

    # Select once without consulting the reserved scores. A failed challenge
    # may only revert to the approved export, never to a second challenger.
    def rank(i):
        if joint is not None:
            cycles = rows[i]["p95_cycles"]
            ram = trials[i]["ram_bytes"] + rows[i]["stack_bytes"]
            flash = rows[i]["image_bytes"]
            goal = joint["goal"]
            if goal == "ram":
                return ram, cycles, flash, trials[i]["fit_rmse"], i
            if goal == "flash":
                return flash, cycles, ram, trials[i]["fit_rmse"], i
            if goal == "balanced":
                # The geometric mean has weights 1/2, 1/4, 1/4. Compare
                # integer products without roots or floating-point overflow.
                return (cycles * cycles * ram * flash, cycles, ram, flash,
                        trials[i]["fit_rmse"], i)
        return (*(rows[i][k] for k in _COSTS), trials[i]["fit_rmse"], i)

    chosen = min(feasible, key=rank)
    data.update(previous_selected=prior, proposed=chosen, feasible=sorted(feasible),
                previous_measurement=rows[prior])
    if chosen != prior:
        trial = trials[chosen]
        previous = rows[prior]["p95_cycles"]
        saving = previous - rows[chosen]["p95_cycles"]
        if joint and joint["goal"] in ("ram", "flash", "balanced"):
            cost = rank(prior)[0]
            saved = cost - rank(chosen)[0]
            margin = saved <= 0 or 100 * saved < cost * data["min_cost_reduction_percent"]
            if joint["goal"] == "balanced" and saving < 0:
                margin = True
        else:
            margin = saving <= 0 or 100 * saving < previous * data["min_speedup_percent"]
        if prior in feasible and margin:
            chosen = prior
            data["veto"] = "cost_margin" if joint is not None else "latency_margin"
        elif (not _allowed(trial, anchor, ratio, "holdout", per_group=bool(joint))
                or ("_correct" in anchor
                    and (anchor["_correct"] & ~trial["_correct"]).any())
                or (chosen != 0 and not approve(trials[0], trial))):
            if prior not in feasible:
                raise ConversionError("Device constraints conflict with validation")
            chosen = prior
            data["veto"] = "quality"
    if joint is not None:
        data["objective"] = joint["goal"]
        data["costs"] = [
            dict(context_plus_stack_bytes=trials[i]["ram_bytes"]
                 + rows[i]["stack_bytes"], **rows[i]) for i in sorted(rows)]
    data["measurement"] = rows[chosen]
    if prior != chosen and "veto" in report:
        data["prior_veto"] = report.pop("veto")
    report.update(selected=chosen, device_profile=data)


def apply(request: Request, report: dict, render, approve) -> None:
    """Export the measurement kit or pick the fastest verified program."""
    indices = _shortlist(report)
    signature = _signature(report, request.checkpoint, indices)
    if request.archive is not None:
        _archive(request.archive, report, indices, signature, render)
        report["profiling"] = dict(signature=signature, trials=indices,
                                   archive=request.archive.name)
    else:
        data, rows = _load(request.measurements, report, indices, signature)
        _choose(report, data, rows, approve)
