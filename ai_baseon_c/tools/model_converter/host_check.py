"""Optional CPU replay of freshly staged C before atomic publication."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np

import library_sources
from . import deployment
from . import input_data
from .model_types import ConversionError


# Bound output before allocating the reference, scores and statistics.
_MAX_SCORES = 8_000_000
_FLAGS = ("-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off")


def _digest(values):
    return hashlib.sha256(memoryview(values).cast("B")).hexdigest()


def _reference(path, count, width):
    """Read optional independent FP32 scores after validating the NPY header."""
    if path.suffix.lower() != ".npz":
        return None
    with zipfile.ZipFile(path) as archive:
        if "reference.npy" not in archive.namelist():
            return None
        info = archive.getinfo("reference.npy")
        with archive.open(info) as stream:
            shape, dtype = input_data._read_numpy_header(stream, info.file_size)
            valid = (shape == (count, width) and dtype == np.float32
                     and info.file_size == stream.tell() + count * width * 4)
        if not valid:
            raise ConversionError("reference must be float32 [N, outputs]")
        with archive.open(info) as stream:
            values = np.load(stream, allow_pickle=False)
        if not np.isfinite(values).all():
            raise ConversionError("Non-finite reference scores")
        return np.ascontiguousarray(values)


def _dataset(path, spec):
    limit = input_data.MAX_SAMPLES
    width = spec.dimensions["num_classes"]
    try:
        if path.suffix.lower() == ".csv":
            x, labels = input_data._manifest_data(path, spec, limit)
        elif path.suffix.lower() in (".npy", ".npz"):
            x, labels = input_data._numpy_data(path, spec, limit)
        else:
            raise ConversionError("Expected .npy, .npz or manifest.csv")
        if len(x) * width > _MAX_SCORES:
            raise ConversionError("Too many output scores for CPU verification")
        return x, labels, _reference(path, len(x), width)
    except ConversionError:
        raise
    except (ValueError, TypeError, OSError, EOFError, RuntimeError,
            zipfile.BadZipFile) as error:
        raise ConversionError(f"Invalid verification data: {error}") from error


def _command(args, work):
    try:
        process = subprocess.run(
            args, cwd=work, timeout=180, capture_output=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ConversionError(f"CPU verification failed: {error}") from error
    if process.returncode:
        detail = process.stderr[:1200].decode("utf-8", errors="replace")
        raise ConversionError(
            f"CPU verification exited with {process.returncode}: {detail}"
        )
    return process.stdout.decode("ascii", errors="replace").strip()


def _run(compiler, directory, plan, work, frames, entry):
    """Build an isolated host executable. No user-supplied C or shell flags."""
    prefix = plan.options.prefix
    source = Path(__file__).with_name("host_check.c.in").read_text("utf-8")
    names = dict(prefix=prefix, UPPER=prefix.upper(), count=len(frames),
                 input_type="float" if frames.dtype == np.float32 else "uint8_t",
                 entry=entry)
    for key, value in names.items():
        source = source.replace(f"@{key}@", str(value))
    runner = work / "host.c"
    runner.write_text(source, encoding="utf-8")
    exe = work / ("host.exe" if os.name == "nt" else "host")
    runtime = directory / "runtime"
    sources = library_sources.runtime_sources(plan.spec.architecture)
    library = library_sources.LIBRARY
    root = runtime if runtime.is_dir() else library / "src"
    includes = runtime if runtime.is_dir() else library / "include"
    command = [compiler, *_FLAGS, "-I", str(directory),
               "-I", str(includes), str(directory / "model.c"),
               str(runner), *(str(root / item) for item in sources),
               "-lm", "-o", str(exe)]
    _command(command, work)
    frames.tofile(work / "frames.bin")
    size = _command([str(exe)], work)
    width = plan.spec.dimensions["num_classes"]
    values = np.fromfile(work / "scores.bin", dtype=np.float32)
    if (not size.isdecimal() or values.size != len(frames) * width
            or not np.isfinite(values).all()):
        raise ConversionError("Invalid workspace or non-finite C scores")
    return values.reshape(len(frames), width), int(size)


def _comparison(values, baseline, labels, outputs=()):
    delta = np.abs(values.astype(np.float64) - baseline)
    result = dict(max_abs=float(delta.max()), p95_abs=float(np.quantile(delta, .95)),
                  rmse=float(np.sqrt(np.mean(delta**2))))
    if len(outputs) > 1:
        result["port_max_abs"] = {
            row["name"]: float(delta[:, row["offset"]:row["offset"] + math.prod(row["shape"])].max())
            for row in outputs
        }
    elif values.shape[1] > 1:
        pred, before = values.argmax(1), baseline.argmax(1)
        changed = np.flatnonzero(pred != before)
        result.update(argmax_changed=len(changed),
                      first_changed=changed[:32].tolist())
        if labels is not None:
            result.update(
                recovered=int(np.sum((pred == labels) & (before != labels))),
                lost=int(np.sum((pred != labels) & (before == labels))),
                first_recovered=np.flatnonzero((pred == labels) & (before != labels))[:32].tolist(),
                first_lost=np.flatnonzero((pred != labels) & (before == labels))[:32].tolist(),
            )
    return result


def _metrics(values, labels):
    result = {"scores_sha256": _digest(values)}
    if labels is None:
        return result
    correct = values.argmax(1) == labels
    classes, ids, counts = np.unique(
        labels, return_inverse=True, return_counts=True
    )
    hit = np.bincount(ids.reshape(-1), weights=correct, minlength=len(classes))
    recall = hit / counts
    result.update(
        correct=int(correct.sum()), accuracy=float(correct.mean()),
        macro_recall=float(recall.mean()), covered_classes=len(classes),
        per_class={str(k): {"support": int(n), "recall": float(rate)}
                   for k, n, rate in zip(classes, counts, recall)},
    )
    return result


def _baseline(plan, directory, work, emit_reference):
    if plan.options.precision in ("fp32", "both"):
        return directory, plan
    options = deployment.DeploymentOptions(
        precision="fp32", prefix=plan.options.prefix,
        input_scale=plan.options.input_scale,
        input_zero_point=plan.options.input_zero_point,
    )
    reference = deployment.plan_deployment(plan.spec, options)
    target = work / "reference"
    target.mkdir()
    emit_reference(reference, target)
    return target, reference


def float_inputs(frames, options):
    """Decode the byte API exactly as the generated C entry does."""
    if frames.dtype != np.uint8:
        return frames
    floats = ((frames.astype(np.float32) - options.input_zero_point)
              * np.float32(options.input_scale))
    if not np.isfinite(floats).all():
        raise ConversionError("Input scale overflows float32")
    return floats


def _evaluate(plan, directory, path, compiler, work, emit_reference):
    frames, labels, expected = _dataset(path, plan.spec)
    o = plan.options
    outputs = (plan.spec.metadata.get("ports", {}).get("outputs", ())
               if plan.spec.architecture == "graph" else ())
    if len(outputs) > 1 and labels is not None:
        raise ConversionError("Use reference scores instead of classification labels for multiple outputs")
    if labels is not None and plan.spec.dimensions["num_classes"] < 2:
        raise ConversionError("Classification labels require multiple outputs")
    floats = float_inputs(frames, o)
    ref_dir, reference = _baseline(plan, directory, work, emit_reference)
    base, size = _run(compiler, ref_dir, reference, work, floats, "run_fp32")
    report = dict(
        format="ai4c_host_check_v1", samples=len(frames),
        outputs=base.shape[1], input_type=str(frames.dtype),
        inputs_sha256=_digest(frames), compiler=_command([compiler, "--version"],
                                                        work).splitlines()[0],
        flags=list(_FLAGS), fp32_c=_metrics(base, labels),
        independent_reference=expected is not None,
        target_performance="not_measured", evaluation_mode="independent_frames", entry="run_fp32",
        model_c_sha256=hashlib.sha256((directory / "model.c").read_bytes()).hexdigest(),
    )
    if labels is not None:
        report["labels_sha256"] = _digest(labels)
    if expected is not None:
        report["reference"] = _metrics(expected, labels)
        report["fp32_vs_reference"] = _comparison(base, expected, labels, outputs)
    values = base
    if o.precision != "fp32":
        entry = "run_int8" if frames.dtype == np.uint8 else "run_quantized"
        values, size = _run(compiler, directory, plan, work, frames, entry)
        report["entry"] = entry
        report["vs_fp32_c"] = _comparison(values, base, labels, outputs)
    if expected is not None:
        report["vs_reference"] = _comparison(values, expected, labels, outputs)
    report["candidate"] = _metrics(values, labels)
    report["workspace_bytes"] = size
    if size != plan.budget["workspace_bytes_aligned"]:
        raise ConversionError("Host workspace does not match the plan")
    return report


def verify_staged(plan: deployment.DeploymentPlan, directory: Path,
                  manifest: dict, dataset: str | Path | None,
                  calibration: str | Path | None,
                  max_abs: float | None, min_accuracy: float | None, *,
                  emit_reference, protected: tuple[int, ...] = ()) -> None:
    """Validate newly emitted C only. Fail before publishing on any error."""
    if (not isinstance(protected, tuple)
            or any(type(k) is not int or k < 0 for k in protected)
            or len(set(protected)) != len(protected)):
        raise ConversionError("Expected unique non-negative protected class indices")
    if dataset is None:
        if max_abs is not None or min_accuracy is not None or protected:
            raise ConversionError("Verification thresholds require verify_data")
        return
    for value in (max_abs, min_accuracy):
        if value is not None and (type(value) not in (float, int)
                                  or not math.isfinite(value) or value < 0):
            raise ConversionError("Invalid verification threshold")
    if min_accuracy is not None and min_accuracy > 1:
        raise ConversionError("min_accuracy must lie in [0, 1]")
    path = Path(dataset).expanduser()
    if calibration is not None and path.samefile(Path(calibration).expanduser()):
        raise ConversionError("Use separate calibration and verification data")
    compiler = shutil.which("gcc")
    if not compiler:
        raise ConversionError("Host verification requires GCC on PATH")
    with tempfile.TemporaryDirectory(prefix="ai4c-check-") as tmp:
        report = _evaluate(plan, directory.resolve(), path, compiler,
                           Path(tmp).resolve(), emit_reference)
    comparison = report.get("vs_reference", report.get("vs_fp32_c"))
    if max_abs is not None:
        if comparison is None:
            raise ConversionError("FP32 checks require reference scores")
        if comparison["max_abs"] > max_abs:
            raise ConversionError(
                f"max_abs={comparison['max_abs']:.8g} exceeds {max_abs}"
            )
    if min_accuracy is not None:
        accuracy = report["candidate"].get("accuracy")
        if accuracy is None or accuracy < min_accuracy:
            raise ConversionError(
                f"Labelled accuracy required >= {min_accuracy}, got {accuracy}"
            )
    if protected:
        baseline = report.get("reference", report["fp32_c"])
        if "reference" not in report and plan.options.precision == "fp32":
            raise ConversionError("Protected classes on FP32 require reference scores")
        for k in protected:
            category = str(k)
            if category not in baseline.get("per_class", {}):
                raise ConversionError(f"No labelled samples for protected class {k}")
            rate = report["candidate"]["per_class"][category]["recall"]
            if rate < baseline["per_class"][category]["recall"]:
                raise ConversionError(f"Recall dropped for protected class {k} to {rate:.6g}")
        report["protected_classes"] = list(protected)
    gated = max_abs is not None or min_accuracy is not None or bool(protected)
    report.update(max_abs_limit=max_abs, min_accuracy=min_accuracy,
                  status="passed" if gated else "measured")
    manifest["host_check"] = report
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n", encoding="utf-8",
    )
