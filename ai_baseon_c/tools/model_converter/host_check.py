"""Optional CPU replay of freshly staged C before atomic publication."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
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
from . import feedback_fit
from . import input_data
from . import stream_samples
from .model_types import ConversionError
from .recurrent_schedule import FIXED_GATE_PREAMBLE


# Bound output before allocating the reference, scores and statistics.
_MAX_SCORES = 8_000_000
_FLAGS = ("-std=c99", "-pedantic-errors", "-O3", "-fno-fast-math", "-ffp-contract=off")
_OBJECT_DIR: ContextVar[Path | None] = ContextVar("ai4c_graph_objects", default=None)


@contextmanager
def reuse_graph_objects():
    """Share compilation only within one comparison or diagnostic request."""
    with tempfile.TemporaryDirectory(prefix="ai4c-objects-") as folder:
        token = _OBJECT_DIR.set(Path(folder).resolve())
        try:
            yield
        finally:
            _OBJECT_DIR.reset(token)


def _graph_object(command: list[str], directory: Path, work: Path) -> Path:
    """Reuse a self-contained graph, never the runner, input, scores or timing."""
    source = directory / "model.c"
    cache = _OBJECT_DIR.get()
    if cache is None:
        return source

    # Graph exports include only model.h and system headers. Other architectures
    # depend on additional runtime sources and stay on the normal build path.
    key = hashlib.sha256()
    for arg in command:
        key.update(os.fsencode(arg) + b"\0")
    for path in (directory / "model.h", source):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(256 * 1024):
                digest.update(block)
        key.update(digest.digest())

    target = cache / (key.hexdigest() + ".o")
    if not target.is_file():
        # A failed compilation must not publish a partially written object.
        pending = target.with_suffix(".partial")
        _command([*command, "-I", str(directory), "-c", str(source), "-o", str(pending)], work)
        pending.replace(target)
    return target


def _digest(values):
    return hashlib.sha256(memoryview(values).cast("B")).hexdigest()


def _reference(path, count, width, *, key="reference"):
    """Read optional FP32 scores or regression targets after checking the NPY header."""
    if path.suffix.lower() != ".npz":
        return None
    with zipfile.ZipFile(path) as archive:
        if key + ".npy" not in archive.namelist():
            return None
        info = archive.getinfo(key + ".npy")
        with archive.open(info) as stream:
            shape, dtype = input_data._read_numpy_header(stream, info.file_size)
            valid = (shape == (count, width) and dtype == np.float32
                     and info.file_size == stream.tell() + count * width * 4)
        if not valid:
            raise ConversionError(f"{key} must be float32 [N, outputs]")
        with archive.open(info) as stream:
            values = np.load(stream, allow_pickle=False)
        if not np.isfinite(values).all():
            raise ConversionError(f"Non-finite {key} scores")
        return np.ascontiguousarray(values)


def regression_targets(path, count, width, labels):
    """Keep measured task targets separate from a model's reference predictions."""
    try:
        targets = _reference(path, count, width, key="task_targets")
    except ConversionError:
        raise
    except (KeyError, ValueError, TypeError, OSError, EOFError, RuntimeError,
            zipfile.BadZipFile) as exc:
        raise ConversionError(f"Invalid task_targets: {exc}") from exc
    if targets is not None and labels is not None:
        raise ConversionError("Provide either labels or task_targets, not both")
    return targets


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


def _run(compiler, directory, plan, work, frames, entry, sequence=None, *,
         hidden=None, capture=False, profiling=False):
    """Build an isolated host executable. No user-supplied C or shell flags."""
    prefix = plan.options.prefix
    columns = 0
    if hidden is not None:
        stream = plan.layout.continuation
        if (sequence is None or stream is None or hidden.ndim != 2
                or hidden.shape[0] != len(frames) or hidden.dtype != np.float32
                or not 0 < hidden.shape[1] <= stream.state_elements):
            raise ConversionError("Invalid host hidden-state buffer")
        columns = hidden.shape[1]
    template = "host_profile.c.in" if profiling else "host_check.c.in"
    source = Path(__file__).with_name(template).read_text("utf-8")
    names = dict(prefix=prefix, UPPER=prefix.upper(), count=len(frames),
                 input_type="float" if frames.dtype == np.float32 else "uint8_t",
                 entry=entry, streaming=int(sequence is not None), hidden=columns,
                 capture=int(capture), nodes=len(plan.spec.metadata.get("nodes", ())) + 1,
                 stream_bytes=(plan.memory["streaming"]["total_bytes"]
                               if sequence is not None else 0))
    if sequence is not None:
        sequence.controls.tofile(work / "controls.bin")
    for key, value in names.items():
        source = source.replace(f"@{key}@", str(value))
    runner = work / "host.c"
    runner.write_text(source, encoding="utf-8")
    # A just-exited Windows process can still hold its image open. Never
    # relink on top of it. The enclosing private work directory owns all runs.
    exe = (Path(tempfile.mkdtemp(prefix="run-", dir=work)) / "host.exe"
           if os.name == "nt" else work / "host")
    runtime = directory / "runtime"
    sources = library_sources.runtime_sources(plan.spec.architecture)
    library = library_sources.LIBRARY
    root = runtime if runtime.is_dir() else library / "src"
    includes = runtime if runtime.is_dir() else library / "include"
    command = [compiler, *_FLAGS]
    model = directory / "model.c"
    if plan.spec.architecture == "graph" and not sources:
        model = _graph_object(command, directory, work)
    command.extend(["-I", str(directory), "-I", str(includes), str(model),
                    str(runner), *(str(root / item) for item in sources),
                    "-lm", "-o", str(exe)])
    _command(command, work)
    frames.tofile(work / "frames.bin")
    size = _command([str(exe)], work)
    if os.name == "nt":
        try:
            exe.unlink()
        except PermissionError:
            pass  # Retried when the parent temporary directory is cleaned.
    width = plan.spec.dimensions["num_classes"]
    values = np.fromfile(work / "scores.bin", dtype=np.float32)
    if (not size.isdecimal() or values.size != len(frames) * (width + columns)
            or not np.isfinite(values).all()):
        raise ConversionError("Invalid workspace or non-finite C scores")
    rows = values.reshape(len(frames), width + columns)
    if hidden is not None:
        hidden[:] = rows[:, width:]
    return np.ascontiguousarray(rows[:, :width]), int(size)


def _gate_control(directory: Path, work: Path) -> Path:
    """Make a private control build with identical weights, layout and flags."""
    control = work / "default_gates"
    control.mkdir()
    # The lock precedes all arrays. Stream the rest so a large weight bank
    # is never duplicated in Python memory. The published file is untouched.
    with (directory / "model.c").open(encoding="utf-8") as src, (
            control / "model.c").open("w", encoding="utf-8") as dst:
        header = src.read(4096)
        if header.count(FIXED_GATE_PREAMBLE) != 1:
            raise ConversionError("Expected one Q20 gate selection in staged C")
        dst.write(header.replace(FIXED_GATE_PREAMBLE, "#define NN_GRAPH_FIXED_GATES 0\n"))
        shutil.copyfileobj(src, dst)
    shutil.copyfile(directory / "model.h", control / "model.h")
    return control


def _feedback(values, control, sequence):
    """Compare two time-aligned score or state traces by stream age."""
    delta = values.astype(np.float64) - control
    squared = np.square(delta).mean(axis=1)
    starts = sequence.controls[:, 0].astype(bool)
    peak = int(np.argmax(np.max(np.abs(delta), axis=1)))
    return dict(
        rmse=float(np.sqrt(squared.mean())),
        first_block_rmse=float(np.sqrt(squared[starts].mean())),
        last_quarter_rmse=float(np.sqrt(squared[sequence.tail].mean())),
        max_abs=float(np.abs(delta[peak]).max()), worst_block=peak,
        worst_sequence=int(sequence.ids[peak]),
    )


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
    predicted = values.argmax(1)
    correct = predicted == labels
    classes, ids, counts = np.unique(
        labels, return_inverse=True, return_counts=True
    )
    hit = np.bincount(ids.reshape(-1), weights=correct, minlength=len(classes))
    recall = hit / counts
    result.update(
        correct=int(correct.sum()), accuracy=float(correct.mean()),
        wrong_samples=[dict(index=int(i), label=int(labels[i]), predicted=int(predicted[i]))
                       for i in np.flatnonzero(~correct)[:20]],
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


def _evaluate(plan, directory, path, compiler, work, emit_reference, reference_plan=None):
    frames, labels, expected = _dataset(path, plan.spec)
    o = plan.options
    sequence = stream_samples.load(path, len(frames), plan)
    targets = regression_targets(path, len(frames), plan.spec.dimensions["num_classes"], labels)
    outputs = (plan.spec.metadata.get("ports", {}).get("outputs", ())
               if plan.spec.architecture == "graph" else ())
    if len(outputs) > 1 and labels is not None:
        raise ConversionError("Use reference scores instead of classification labels for multiple outputs")
    if labels is not None and plan.spec.dimensions["num_classes"] < 2:
        raise ConversionError("Classification labels require multiple outputs")
    floats = float_inputs(frames, o)
    # The optimized FP32 graph cannot be its own reference for an algebra rewrite.
    ref_dir, reference = _baseline(reference_plan or plan, directory, work, emit_reference)
    state, reason = feedback_fit.trace_buffer(plan, sequence, verify=True)
    base, size = _run(compiler, ref_dir, reference, work, floats, "run_fp32",
                      sequence, hidden=state)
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
        report["reference_sha256"] = _digest(expected)
        report["reference"] = _metrics(expected, labels)
        report["fp32_vs_reference"] = _comparison(base, expected, labels, outputs)
    values, entry = base, "run_fp32"
    if o.precision != "fp32":
        entry = "run_int8" if frames.dtype == np.uint8 else "run_quantized"
        hidden = np.empty_like(state) if state is not None else None
        values, size = _run(compiler, directory, plan, work, frames, entry,
                            sequence, hidden=hidden)
        if hidden is not None:
            report["hidden_vs_fp32_c"] = _feedback(hidden, state, sequence)
        elif sequence is not None:
            report["hidden_check_skipped"] = reason
        report["entry"] = entry
        report["vs_fp32_c"] = _comparison(values, base, labels, outputs)
    if sequence is not None:
        report.update(evaluation_mode="stream", stream=sequence.describe(),
                      entry="stream_" + entry)
        if o.fixed_gates:
            control_dir = _gate_control(directory, work)
            control, _ = _run(compiler, control_dir, plan, work, frames,
                              entry, sequence)
            report["q20_vs_default_gates"] = _feedback(values, control, sequence)
            report["default_gates_vs_fp32_c"] = _comparison(
                control, base, labels, outputs)
    if expected is not None:
        report["vs_reference"] = _comparison(values, expected, labels, outputs)
    if targets is not None:
        report["task_regression"] = dict(
            targets_sha256=_digest(targets),
            fp32_rmse=float(np.sqrt(np.mean((base.astype(np.float64) - targets) ** 2))),
            candidate_rmse=float(np.sqrt(np.mean((values.astype(np.float64) - targets) ** 2))),
        )
    report["candidate"] = _metrics(values, labels)
    report["workspace_bytes"] = size
    if size != plan.budget["workspace_bytes_aligned"]:
        raise ConversionError("Host workspace does not match the plan")
    return report


def verify_staged(plan: deployment.DeploymentPlan, directory: Path,
                  manifest: dict, dataset: str | Path | None,
                  calibration: str | Path | None,
                  max_abs: float | None, min_accuracy: float | None, *,
                  emit_reference, protected: tuple[int, ...] = (),
                  reference_plan: deployment.DeploymentPlan | None = None) -> None:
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
                           Path(tmp).resolve(), emit_reference, reference_plan)
    from .acceptance import VerificationError

    report.update(max_abs_limit=max_abs, min_accuracy=min_accuracy)
    comparison = report.get("vs_reference", report.get("vs_fp32_c"))
    if max_abs is not None:
        if comparison is None:
            raise VerificationError("FP32 checks require reference scores", report, manifest.get("resources", {}))
        if comparison["max_abs"] > max_abs:
            raise VerificationError(
                f"max_abs={comparison['max_abs']:.8g} exceeds {max_abs}", report, manifest.get("resources", {})
            )
    if min_accuracy is not None:
        accuracy = report["candidate"].get("accuracy")
        if accuracy is None or accuracy < min_accuracy:
            raise VerificationError(
                f"Labelled accuracy required >= {min_accuracy}, got {accuracy}", report, manifest.get("resources", {})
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
    report["status"] = "passed" if gated else "measured"
    manifest["host_check"] = report
