"""Joint calibration of INT8 weights, activation ranges and projection layouts.

Fit-only data may propose new programs. Only the compiled host comparison
can approve one. A separate target profile can change that decision without
assuming that host latency or an integer instruction count predicts cycles.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterator

import numpy as np

from . import activation_fit
from . import dynamic_trace
from . import feedback_fit
from . import graph_resources
from .deployment import plan_deployment, with_layout
from .model_types import ConversionError
from .planning import DeploymentPlan


def calibration_args(plan: DeploymentPlan, work: Path) -> dict:
    """Keep withheld samples out of every static fit, including final emission."""
    if plan.options.activation_policy == "static":
        return dict(calibration_data=work / "fit.npy",
                    calibration_samples=plan.memory["fit_samples"])
    return {}


def costs(plan: DeploymentPlan) -> dict:
    """Record comparable per-trial costs without double-counting state."""
    options = plan.options
    return dict(
        activation_policy=options.activation_policy,
        unsigned_head=plan.layout.plan.unsigned_head,
        calibration_method=options.calibration_method,
        parameter_bytes=plan.budget["parameter_bytes"],
        ram_bytes=plan.budget["ram_required_bytes"],
        optimize=options.optimize,
    )


def _methods(plan, matrices, method):
    result = dict.fromkeys(sorted(plan.layout.kinds[1]),
                           plan.options.weight_scaling)
    result.update(dict.fromkeys(matrices, method))
    return result


def _static_variants(plan, total, report):
    # Preserve explicit Q28 requests. An automatically chosen dynamic Q28
    # edge does not force the static graph to support the same fusion.
    request = plan.memory.get("optimization", {}).get(
        "require_q28", plan.options.q28)
    for method in ("minmax", "lp3", "reconstruct"):
        if method == "reconstruct" and total < 16:
            continue
        options = replace(plan.options, activation_policy="static",
                          calibration_method=method, q28=request)
        try:
            candidate = plan_deployment(plan.spec, options)
        except ConversionError as exc:
            report["excluded"][method] = str(exc)
            continue
        if not candidate.fits_budget:
            report["excluded"][method] = "budget"
            continue
        yield replace(candidate, memory=dict(candidate.memory, fit_samples=total))


def _spatial(plan, frames, work, measure, report, compiler):
    if not np.any(frames != (plan.options.input_zero_point
                             if frames.dtype == np.uint8 else 0)):
        report["excluded"]["spatial"] = "silent_fit"
        return
    training = work / "fit.npy"
    np.save(training, frames, allow_pickle=False)
    expanded = dynamic_trace.full_range_head(plan) if report["dynamic_only"] else None

    def replay(matrices, bank):
        return dynamic_trace.spatial(expanded or plan, frames, matrices, bank, compiler, work,
                                     report["projection"])

    matrices, alternative = activation_fit.spatial(
        plan, training, len(frames), report["projection"],
        replay=replay if report["dynamic_only"] else None)
    if matrices:
        methods = _methods(plan, matrices, "activation_projection")
        measure(plan, methods, feedback_fit.ProjectionFit(127, matrices))

    if report["dynamic_only"]:
        return expanded, matrices, alternative

    for candidate in _static_variants(plan, len(frames), report):
        name = candidate.options.calibration_method
        methods = _methods(candidate, (), "")
        measure(candidate, methods, None, optional=name)
        if name == "minmax":
            # Compare row fits with a common scale and varying input peaks.
            # Neither proxy replaces verification of the static C program.
            for label, proposal in (("fixed", alternative), ("varying", matrices)):
                if not proposal:
                    continue
                methods = _methods(candidate, proposal, "activation_projection")
                measure(candidate, methods, feedback_fit.ProjectionFit(127, proposal),
                        optional="static_projection_" + label)


def _sequences(plan, reference, inputs, scores, compiler, work, parent,
               measure, report):
    profile = report["projection"]
    result = activation_fit.step_trace(
        plan, reference, inputs, scores, compiler, work, profile)
    if result is None:
        return
    # Refit the best mixed layout from the ordinary training search too.
    # The first step in every example always starts with a zero state.
    variants = [plan]
    if parent.layout.plan.recurrent.get("int16_activations"):
        variants.append(parent)
    for candidate in variants:
        details = profile if candidate is plan else {}
        for projection in feedback_fit.candidates(
                candidate, *result, details, refine=True, last_only=True):
            methods = _methods(candidate, projection.matrices, "stream_projection")
            measure(candidate, methods, projection)


def propose(plan, reference, frames, inputs, expected, holdout, compiler,
            work, parent, measure, report, *, streaming):
    """Use only the fitting subset to generate additional deployment choices."""
    report.update(projection={}, excluded={}, fit_samples=int((~holdout).sum()),
                  dynamic_only=plan.options.calibration_method == "dynamic_fit")
    if streaming:
        # The causal path already collected states using the real lengths,
        # reset flags and padding. Never turn these blocks into independent rows.
        report["projection"]["mode"] = "causal_stream"
    elif not plan.layout.plan.recurrent:
        return _spatial(plan, frames[~holdout], work, measure, report, compiler)
    elif plan.options.recurrent_policy == "dynamic":
        _sequences(plan, reference, inputs[~holdout], expected[~holdout],
                   compiler, work, parent, measure, report)
    else:
        report["projection"]["skip"] = "explicit_recurrent_policy"


def refine_dynamic(plan, samples, measure):
    """Challenge the screened dynamic baseline using training inputs only."""
    expanded, matrices, alternative = samples
    if expanded is not None and matrices:
        methods = _methods(expanded, matrices, "activation_projection")
        measure(expanded, methods, feedback_fit.ProjectionFit(127, matrices))
    if alternative:
        methods = _methods(plan, alternative, "dynamic_replay")
        measure(expanded or plan, methods, feedback_fit.ProjectionFit(127, alternative))


def smaller_layouts(plan: DeploymentPlan) -> Iterator[DeploymentPlan]:
    """Trial up to two smaller exact layouts only when timing was requested."""
    graph = plan.layout.plan
    if (plan.options.precision != "int8" or not graph.q28 or graph.scales
            or graph.recompute or graph.direct_pool is not None or graph.recurrent
            or graph.channel_tiles or plan.layout.continuation is not None):
        return
    peak = plan.budget["workspace_bytes_aligned"]
    candidates = {}
    for layout in graph_resources.joint_layouts(plan.spec, plan.layout, peak):
        candidate = with_layout(plan, layout, plan.options)
        size = candidate.budget["workspace_bytes_aligned"]
        if (candidate.fits_budget and size < peak
                and graph.unsigned_head == layout.plan.unsigned_head):
            candidates.setdefault(size, candidate)
    if candidates:
        # One minimum and one intermediate footprint, without assuming that
        # the fewest dot products translate into the fewest device cycles.
        floor = min(candidates)
        middle = min(candidates, key=lambda n: abs(2 * n - peak - floor))
        for size in dict.fromkeys((floor, middle)):
            yield candidates[size]


def fit_rank(trial: dict, anchor: dict, goal: str) -> tuple:
    """Penalize extra RAM and storage, never reward unverified latency."""
    rmse = trial["fit_rmse"]
    ram = trial["ram_bytes"]
    flash = trial["parameter_bytes"]
    if goal == "ram":
        return ram, rmse, flash
    if goal == "flash":
        return flash, rmse, ram
    overhead = max(1.0, ram / max(1, anchor["ram_bytes"]),
                   flash / max(1, anchor["parameter_bytes"]))
    return rmse * overhead, rmse, ram, flash


def choose(trials, start, previous, report, approve, goal):
    """Compare one fit winner against both the baseline and prior approval."""
    best, approved, veto = previous
    report.update(first_extra_trial=start, previous_selected=approved,
                  previous_fit_winner=best)
    # Apply the same per-condition protection to the fallback as to the
    # new proposals. Earlier searches can approve an aggregate improvement.
    if approved:
        reason = approve(trials[0], trials[approved])
        if reason:
            approved, veto = 0, "joint_" + reason
    options = [best]
    for index in range(start, len(trials)):
        trial = trials[index]
        if ("task" in trial
                and trial["task"]["fit"] > trials[0]["task"]["fit"]):
            continue
        if trial["fit_rmse"] <= trials[0]["fit_rmse"]:
            options.append(index)
    proposed = min(options, key=lambda i: fit_rank(trials[i], trials[0], goal))
    report["proposed"] = proposed
    if proposed == best:
        return best, approved, veto
    for index in dict.fromkeys((0, approved)):
        reason = approve(trials[index], trials[proposed])
        if reason:
            return proposed, approved, "joint_" + reason
    return proposed, proposed, None
