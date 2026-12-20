"""Shared I/O declarations and independent deployment checks."""

from __future__ import annotations

import json
from pathlib import Path

from .model_types import ConversionError, ModelSpec

_LAYOUTS = {"NC", "NT", "NCL", "NLC", "NTC", "TNC", "NCT", "NCHW", "NHWC", "NCTHW", "NTHWC"}
_FIELDS = {"layout", "channels", "mean", "std", "labels", "state_reset", "unit"}
_LIMIT = 65536


def _read(source: str | Path | dict | None) -> dict:
    if source is None:
        return {}
    try:
        if isinstance(source, dict):
            raw = json.dumps(source, allow_nan=False).encode()
        else:
            with Path(source).open("rb") as stream:
                raw = stream.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            raise ValueError("More than 64 KiB")
        data = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(data, dict) or data.keys() - _FIELDS:
            raise ValueError("Expected an object with keys " + ", ".join(sorted(_FIELDS)))
        return data
    except (ValueError, TypeError, OverflowError, RecursionError, OSError) as exc:
        raise ConversionError(f"Invalid I/O contract: {exc}") from exc


def _names(values: object, count: int, key: str) -> None:
    if (not isinstance(values, list) or len(values) != count
            or any(not isinstance(x, str) or not x.strip() or not x.isprintable() for x in values)
            or len(set(values)) != count):
        raise ConversionError(f"{key} requires {count} unique nonempty names")


def contract(spec: ModelSpec, usage: str, source: str | Path | dict | None = None) -> dict:
    """Validate caller declarations. Never infer semantic axes or transform inputs."""
    d = spec.dimensions
    if "input_shape" in d:
        shape = list(d["input_shape"])
    elif "input_channels" in d:
        shape = [1, d["input_channels"], d["input_length"]]
    else:
        shape = [1, d["seq_length"], d["input_size"]]
    data = _read(source)
    layout = data.get("layout", "")
    if "layout" in data and (not isinstance(layout, str) or layout not in _LAYOUTS
                             or len(layout) != len(shape) or shape[layout.index("N")] != 1):
        raise ConversionError(f"Invalid layout for input shape {shape}")
    if "unit" in data:
        _names([data["unit"]], 1, "unit")
    channels = shape[layout.index("C")] if "C" in layout else 1
    if "channels" in data:
        if "C" not in layout:
            raise ConversionError("Channel order needs a layout with a C axis")
        _names(data["channels"], channels, "channels")
    if "labels" in data:
        if len(spec.metadata.get("ports", {}).get("outputs", ())) > 1:
            raise ConversionError("A single label list cannot describe multiple output heads")
        _names(data["labels"], d["num_classes"], "labels")
    if "mean" in data or "std" in data:
        for key in ("mean", "std"):
            values = data.get(key)
            if (not isinstance(values, list) or len(values) not in (1, channels)
                    or any(type(x) not in (int, float) or not -3.4028235e38 <= x <= 3.4028235e38
                           or (key == "std" and x < 1.17549435e-38) for x in values)):
                raise ConversionError(f"Expected finite mean and positive std, scalar or {channels} values")
        if len(data["mean"]) != len(data["std"]):
            raise ConversionError("mean and std must have equal length")
    reset = "stream_start" if usage == "stream" else "each_call"
    if data.get("state_reset", reset) != reset:
        raise ConversionError(f"state_reset must be {reset} for usage={usage}")
    return dict(data, input_shape=shape, output_shape=list(d.get("output_shape", [1, d["num_classes"]])),
                state_reset=reset, entry_dtype="float32", preprocessing="caller",
                user_fields=sorted(data))


def _status(value: float | None, limit: float | None, *, minimum: bool = False) -> str:
    if value is None:
        return "not_run" if limit is None else "missing"
    if limit is None:
        return "measured"
    passed = value >= limit if minimum else value <= limit
    return "passed" if passed else "failed"


def review(check: dict, resources: dict) -> dict:
    """Keep numerical parity separate from labelled accuracy and hardware evidence."""
    reference = ("reference" if "vs_reference" in check else
                 "fp32_c" if "vs_fp32_c" in check else None)
    error = check["vs_" + reference]["max_abs"] if reference else None
    limit = check.get("max_abs_limit")
    metrics = check.get("candidate", {})
    accuracy = metrics.get("accuracy")
    minimum = check.get("min_accuracy")
    regression = check.get("task_regression", {}).get("candidate_rmse")
    task = _status(accuracy, minimum, minimum=True)
    if regression is not None and minimum is None:
        task = "measured"
    return {
        "host": "executed" if check else "not_run", "entry": check.get("entry"),
        "samples": check.get("samples", 0),
        "numerical": dict(status=_status(error, limit), reference=reference,
                          max_abs=error, limit=limit),
        "task": dict(status=task, accuracy=accuracy, min_accuracy=minimum,
                     correct=metrics.get("correct"), rmse=regression,
                     wrong_samples=metrics.get("wrong_samples", [])),
        "device_budget": resources.get("status", "not_checked"),
        "firmware": "not_linked", "target": "not_measured",
    }


class VerificationError(ConversionError):
    """Bounded evidence remains available even when staging is discarded."""

    def __init__(self, message: str, check: dict, resources: dict):
        super().__init__(message)
        self.acceptance = review(check, resources)
