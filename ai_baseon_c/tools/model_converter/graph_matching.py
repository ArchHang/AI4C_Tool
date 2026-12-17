"""Choose per-row weight encoders using compiled graph outputs on training inputs."""

import hashlib
from pathlib import Path
import shutil
import tempfile

import numpy as np

from . import host_check
from .deployment import DeploymentOptions, DeploymentPlan, plan_deployment
from .graph_calibration import _samples
from .graph_emit import emit_graph
from .model_types import ConversionError
from .quantization import WEIGHT_SCALINGS


def _candidates(plan):
    """Bound the search by matrix role count, independent of network depth."""
    keys = sorted(plan.layout.kinds[1])
    baseline = dict.fromkeys(keys, plan.options.weight_scaling)
    yield baseline
    groups = {}
    for node in plan.spec.metadata["nodes"]:
        for role, key in node["params"].items():
            if key in baseline:
                group = ("input" if role.startswith("weight_ih") else
                         "feedback" if role.startswith("weight_hh") else node["op"])
                groups.setdefault(group, set()).add(key)
    for method in WEIGHT_SCALINGS:
        if method == plan.options.weight_scaling:
            continue
        yield dict.fromkeys(keys, method)
        if len(groups) > 1:
            for group in groups.values():
                yield {**baseline, **dict.fromkeys(sorted(group), method)}


def _source_digest(directory):
    with (Path(directory) / "model.c").open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _select(plan, frames, compiler, work):
    options = plan.options
    reference = plan_deployment(plan.spec, DeploymentOptions(
        prefix=options.prefix, precision="fp32", input_scale=options.input_scale,
        input_zero_point=options.input_zero_point,
    ))
    target = work / "reference"
    emit_graph(reference, target)
    expected, _ = host_check._run(compiler, target, reference, work,
                                  host_check.float_inputs(frames, options), "run_fp32")
    entry = "run_int8" if frames.dtype == np.uint8 else "run_quantized"
    holdout = np.arange(len(frames)) % 4 == 3
    target = work / "candidate"
    trials, seen = [], set()
    for methods in _candidates(plan):
        emit_graph(plan, target, row_methods=methods)
        digest = _source_digest(target)
        if digest in seen:
            continue
        seen.add(digest)
        values, size = host_check._run(compiler, target, plan, work, frames, entry)
        if size != plan.budget["workspace_bytes_aligned"]:
            raise ConversionError("Host workspace does not match the plan")
        squared = np.square(values.astype(np.float64) - expected).mean(axis=1)
        trials.append(dict(methods=methods, model_c_sha256=digest,
                           fit_rmse=float(np.sqrt(squared[~holdout].mean())),
                           holdout_rmse=float(np.sqrt(squared[holdout].mean()))))

    # The reserved rows can veto one winner. Never search for another on those rows.
    best = min(range(len(trials)), key=lambda i: trials[i]["fit_rmse"])
    chosen = best if trials[best]["holdout_rmse"] < trials[0]["holdout_rmse"] else 0
    return dict(reference="fp32_c", entry=entry, inputs_sha256=host_check._digest(frames),
                samples=len(frames), holdout_samples=int(holdout.sum()),
                split="every_fourth_reserved", trials=trials, fit_winner=best, selected=chosen)


def emit_matched(deployment: DeploymentPlan, output_dir, *, checkpoint_sha256,
                 calibration_data, calibration_samples) -> dict:
    """Search on the host without changing the selected schedule or activation policy."""
    frames = _samples(deployment.spec, calibration_data, calibration_samples)
    if len(frames) < 16:
        raise ConversionError("Output matching requires at least 16 calibration samples")
    if len(frames) * deployment.spec.dimensions["num_classes"] > host_check._MAX_SCORES:
        raise ConversionError("Output matching exceeds the score budget. Reduce calibration_samples.")
    compiler = shutil.which("gcc")
    if not compiler:
        raise ConversionError("Output matching requires GCC on PATH")
    with tempfile.TemporaryDirectory(prefix="ai4c-match-") as tmp:
        report = _select(deployment, frames, compiler, Path(tmp).resolve())
    trial = report["trials"][report["selected"]]
    manifest = emit_graph(deployment, output_dir, checkpoint_sha256=checkpoint_sha256,
                          row_methods=trial["methods"], matching_report=report)
    if _source_digest(output_dir) != trial["model_c_sha256"]:
        raise ConversionError("Selected model.c differs from the measured candidate")
    return manifest
