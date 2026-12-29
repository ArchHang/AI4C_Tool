"""Compare bounded affine rewrites against the original graph's FP32 and INT8 C."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np

from . import budget, deployment, device_profile, graph_algebra, graph_emit
from . import host_check, model_types, planning


# These are absolute increments in normalized score error, not accuracy tolerances.
_LIMITS = {"relative_l2": 0.003, "relative_peak": 0.02, "decision_rate": 0.01,
           "fp32_relative_peak": 0.0001}
_PRIMARY = graph_algebra.PROJECTIONS
_macs = graph_algebra.projection_macs


def select(
    original: planning.DeploymentPlan,
    frames: np.ndarray,
    compiler: str,
    work: Path,
    *,
    task: np.ndarray | None,
    protect: bool,
    profile: device_profile.Request | None,
) -> tuple[dict, planning.DeploymentPlan]:
    """Choose one deployment on fit rows. Reserved rows can only veto that choice.

    Args:
        original: Budget-checked dynamic INT8 deployment.
        frames: Representative inputs in the selected C entry's units.
        compiler: Native GCC found by the matching workflow.
        work: Private directory owned by this export.
        task: Optional class labels or regression targets.
        protect: Disallow losing even one previously correct class decision.
        profile: Optional device measurement request bound to these exact programs.

    Returns:
        The audit trail and the final plan. The control always occupies trial zero.
    """
    entry = "run_int8" if frames.dtype == np.uint8 else "run_quantized"
    hold = np.arange(len(frames)) % 4 == 3
    context = dict(target=original.options.runtime_target, goal=original.options.optimize,
                   limits=_LIMITS.copy(), excluded=[],
                   speed_proxy="affine_macs_plus_replay_minus_resize_savings")
    trials: list[dict] = []
    plans: list[planning.DeploymentPlan] = []
    report = dict(algebra=context, trials=trials, entry=entry, samples=len(frames),
                  reference="original_fp32_c", holdout_samples=int(hold.sum()),
                  inputs_sha256=host_check._digest(frames), split="every_fourth_reserved",
                  protect_correct_labels=protect)
    if task is not None:
        report["task_sha256"] = host_check._digest(np.ascontiguousarray(task))
        report["task_metric"] = "class_error" if task.ndim == 1 else "regression_rmse"

    floats = host_check.float_inputs(frames, original.options)
    reference = _reference(original, floats, work, compiler)
    anchor = None
    package = work / "trial"
    for plan, edits in _plans(original, context, profile is not None):
        _render(plan, package)
        values, size = host_check._run(compiler, package, plan, work, frames, entry)
        if size != plan.budget["workspace_bytes_aligned"]:
            raise model_types.ConversionError("Graph candidate workspace differs from plan")
        if anchor is None:
            anchor = values
            distortion = 0.0
        else:
            fp32 = _reference(plan, floats, work, compiler)
            distortion = _errors(fp32, reference)["relative_peak"]

        trial = dict(_identity(package), changes=edits, workspace_bytes=size,
                     ram_bytes=plan.budget["ram_required_bytes"],
                     parameter_bytes=plan.budget["parameter_bytes"], macs=_macs(plan),
                     scores_sha256=host_check._digest(values), fp32_relative_peak=distortion)
        for split, mask in (("fit", ~hold), ("holdout", hold)):
            scores = _scores(values, reference, anchor, task, mask)
            trial[split] = scores
            trial[split + "_rmse"] = scores["rmse"]
            if trials:
                trial[split + "_veto"] = _veto(trials[0][split], scores, protect)
        if distortion > _LIMITS["fp32_relative_peak"]:
            trial["numeric_veto"] = "fp32_relative_peak"
        trials.append(trial)
        plans.append(plan)

    _choose(report)
    if profile is not None:
        def render(index: int) -> Path:
            _render(plans[index], package, profile.checkpoint)
            verify_program(package, trials[index])
            return package

        device_profile.apply(profile, report, render, _approve)
    return report, plans[report["selected"]]


def verify_program(directory: Path, trial: dict) -> None:
    """Refuse publication if ABI guards or source have changed since replay."""
    if any(trial[key] != value for key, value in _identity(directory).items()):
        raise model_types.ConversionError("Algebra export differs from its measured candidate")


def _plans(original: planning.DeploymentPlan, context: dict,
           measured: bool) -> Iterator[tuple[planning.DeploymentPlan, tuple[dict, ...]]]:
    """At most two families, their union and one hardware-only normalization trial."""
    yield original, ()
    # Re-evaluate automatic integer scheduling on the rewritten topology. Only
    # an explicit integer request must survive removal of the last internal edge.
    options = original.options
    search = original.memory.get("optimization", {})
    if search.get("require_q28") is False:
        options = replace(options, q28=False)
    primary = graph_algebra.compose(original.spec, _PRIMARY)
    context["skipped"] = primary.skipped
    candidates = [primary]
    if len({edit["family"] for edit in primary.changes}) > 1:
        candidates.extend(graph_algebra.compose(original.spec, frozenset({family}))
                          for family in sorted(_PRIMARY))
    if measured:
        candidates.append(graph_algebra.compose(original.spec, _PRIMARY | {"batchnorm"}))
    seen = set()
    for rewrite in candidates:
        key = tuple(edit["output"] for edit in rewrite.changes)
        if not key or key in seen:
            continue
        seen.add(key)
        try:
            plan = deployment.plan_deployment(rewrite.spec, options)
        except model_types.ConversionError as error:
            context["excluded"].append(dict(nodes=key, reason=str(error)))
            continue
        if (not plan.fits_budget or plan.resources["status"] == "exceeded"
                or plan.budget["ram_required_bytes"] > original.budget["ram_required_bytes"]
                or plan.budget["parameter_bytes"] > original.budget["parameter_bytes"]):
            context["excluded"].append(dict(nodes=key, reason="resource_guard"))
            continue
        yield plan, rewrite.changes


def _render(plan: planning.DeploymentPlan, package: Path, digest: str | None = None) -> None:
    manifest = graph_emit.emit_graph(plan, package, checkpoint_sha256=digest)
    budget.record_budget(package, manifest, plan.budget)


def _reference(plan: planning.DeploymentPlan, floats: np.ndarray, work: Path,
               compiler: str) -> np.ndarray:
    options = plan.options
    reference = deployment.plan_deployment(plan.spec, planning.DeploymentOptions(
        prefix=options.prefix, precision="fp32", input_scale=options.input_scale,
        input_zero_point=options.input_zero_point))
    target = work / "float"
    graph_emit.emit_graph(reference, target)
    values, _ = host_check._run(compiler, target, reference, work, floats, "run_fp32")
    return values


def _identity(package: Path) -> dict:
    result = {}
    for suffix in ("c", "h"):
        digest = hashlib.sha256()
        with (package / f"model.{suffix}").open("rb") as stream:
            while block := stream.read(256 * 1024):
                digest.update(block)
        result[f"model_{suffix}_sha256"] = digest.hexdigest()
    return result


def _errors(values: np.ndarray, reference: np.ndarray) -> dict:
    ref: np.ndarray = reference.astype(np.float64)
    delta = values - ref
    floor = np.finfo(np.float32).tiny
    return dict(rmse=float(np.sqrt(np.square(delta).mean())),
                relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(ref), floor)),
                relative_peak=float(np.abs(delta).max() / max(np.abs(ref).max(), floor)))


def _scores(values: np.ndarray, reference: np.ndarray, anchor: np.ndarray,
            task: np.ndarray | None, mask: np.ndarray) -> dict:
    actual = values[mask]
    scores = _errors(actual, reference[mask])
    if task is not None and task.ndim == 2:
        scores["task_loss"] = _errors(actual, task[mask])["rmse"]
    elif actual.shape[1] > 1:
        before, after = anchor[mask].argmax(1), actual.argmax(1)
        scores["decision_rate"] = float(np.mean(before != after))
        if task is not None:
            labels = task[mask]
            scores["task_loss"] = float(np.mean(after != labels))
            scores["lost_correct"] = int(np.sum((before == labels) & (after != labels)))
    return scores


def _veto(base: dict, scores: dict, protect: bool) -> str | None:
    for metric in ("relative_l2", "relative_peak", "decision_rate"):
        if metric in scores and scores[metric] > base[metric] + _LIMITS[metric]:
            return metric
    if protect and scores.get("lost_correct"):
        return "lost_correct"
    if scores.get("task_loss", 0) > base.get("task_loss", 0):
        return "task_loss"
    return None


def _approve(base: dict, trial: dict) -> bool:
    return not any(trial.get(key) for key in ("fit_veto", "holdout_veto", "numeric_veto"))


def _choose(report: dict) -> None:
    """Do not treat fewer scalar operations as a speedup in already fused BN loops."""
    trials = report["trials"]
    eligible = [0]
    for index, trial in enumerate(trials[1:], 1):
        if not trial["fit_veto"] and trial["macs"] < trials[0]["macs"] and not any(
                edit["family"] == "batchnorm" for edit in trial["changes"]):
            eligible.append(index)
    winner = min(eligible, key=lambda i: (trials[i]["macs"], trials[i]["parameter_bytes"],
                                         trials[i]["ram_bytes"], trials[i]["fit_rmse"]))
    report["fit_winner"] = winner
    report["selected"] = winner if _approve(trials[0], trials[winner]) else 0
    report["algebra"]["automatic"] = report["selected"]
