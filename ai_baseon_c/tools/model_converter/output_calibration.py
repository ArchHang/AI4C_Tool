"""Fit a terminal affine projection to the deployed graph's actual errors.

The calibration split supplies paired FP32 and quantized C executions. Only
the quantized output weights may change. Leave all recurrent state transitions,
biases and the floating entry intact. Every proposal still needs a C replay.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import calibration_groups
from . import feedback_fit
from . import quantization

if TYPE_CHECKING:
    from .deployment import DeploymentPlan


_MAX_WEIGHTS = 262_144
_MAX_OBSERVATIONS = 524_288
_MIN_ROWS = 8


def terminal_key(plan: DeploymentPlan) -> str | None:
    """Require an unshared, quantized Linear with exactly one output row."""
    spec = plan.spec
    nodes = spec.metadata["nodes"]
    index = spec.metadata["output"]
    node = nodes[index]
    if node["op"] != "linear" or index != len(nodes) - 1:
        return None
    key = node["params"]["weight"]
    if key not in plan.layout.kinds[1] or key not in plan.layout.kinds[2]:
        return None
    weights = spec.arrays[key]
    if (weights.ndim != 2 or weights.size > _MAX_WEIGHTS
            or weights.shape[0] * _MIN_ROWS > _MAX_OBSERVATIONS
            or weights.shape[0] != spec.dimensions["num_classes"]):
        return None
    uses = sum(key in item["params"].values() for item in nodes)
    return key if uses == 1 else None


def _balanced_step(signal, residual, task_error=None):
    """Minimize the largest relative squared error of two affine objectives.

    With fixed integer codes a relative scale change d adds signal*d to
    the scores. Each loss change is sum(energy*d**2 - 2*dot*d). Solve
    weighted least squares inside a half-code trust region. The normalized
    loss difference decreases along the task-to-reference solution path.
    """
    energy = np.einsum("ij,ij->j", signal, signal)
    dot = np.einsum("ij,ij->j", signal, residual)
    bound = 0.5 / quantization.INT8.limit

    def optimum(numerator):
        step = np.divide(numerator, energy, out=np.zeros_like(energy),
                         where=energy > 0)
        return np.clip(step, -bound, bound)

    if task_error is None:
        return optimum(dot)

    ref_total = np.sum(np.square(residual))
    task_total = np.sum(np.square(task_error))
    if not ref_total or not task_total:
        return np.zeros_like(energy)
    task_dot = np.einsum("ij,ij->j", signal, task_error)
    left, right = 0.0, 1.0
    # One scalar dual variable regardless of the number of output channels.
    for _ in range(48):
        mix = (left + right) / 2
        step = optimum(mix * dot + (1 - mix) * task_dot)
        quad = np.dot(energy, step * step)
        ref_delta = (quad - 2 * np.dot(dot, step)) / ref_total
        task_delta = (quad - 2 * np.dot(task_dot, step)) / task_total
        if ref_delta > task_delta:
            left = mix
        else:
            right = mix
    return step


@dataclass(frozen=True)
class Observations:
    """Bounded fitting rows only. Classification labels stay in the scorer."""

    scores: np.ndarray
    reference: np.ndarray
    targets: np.ndarray | None
    floating: np.ndarray | None
    deployed: np.ndarray | None
    labels: np.ndarray | None = None
    groups: np.ndarray | None = None


def observations(
    fit: np.ndarray,
    scores: np.ndarray,
    reference: np.ndarray,
    task: np.ndarray | None,
    hidden: np.ndarray | None,
    actual: np.ndarray | None,
    groups: np.ndarray | None = None,
) -> Observations:
    """Use identical training indices for both trajectories and all losses."""
    rows = np.flatnonzero(fit)
    limit = min(4096, _MAX_OBSERVATIONS // scores.shape[1])
    if len(rows) > limit:
        rows = rows[np.linspace(0, len(rows) - 1, limit, dtype=np.int64)]
    return Observations(
        scores[rows], reference[rows],
        task[rows] if task is not None and task.ndim == 2 else None,
        hidden[rows] if hidden is not None else None,
        actual[rows] if actual is not None else None,
        task[rows] if task is not None and task.ndim == 1 else None,
        groups[rows] if groups is not None else None,
    )


def _trajectory(plan, key, data):
    """Reconstruct a last-step Linear from matching block-end state pairs."""
    if data.deployed is None:
        return None
    nodes = plan.spec.metadata["nodes"]
    attrs = nodes[0]["attrs"]
    width = attrs["hidden_size"]
    if feedback_fit._head_key(nodes, width, attrs["steps"]) != key:
        return None
    wide = plan.layout.plan.recurrent.get("int16_activations", ())
    return feedback_fit._fit_rows(
        plan.spec.arrays[key], data.floating[:, -width:],
        32767 if key in wide else 127, plan.options.mse_min_ratio,
        refine=True, observed=data.deployed[:, -width:],
    )


def _decision_step(scores, signal, residual, labels):
    """Prefer a common relative gain unless separate gains fix a decision.

    For a shared gain g, a pairwise score gap m becomes
    (1+g)*m - g*(bias_a-bias_b). Bound the loss of every correct
    training margin, including ties, before replaying the actual C.
    """
    correct = scores.argmax(axis=1) == labels
    independent = _balanced_step(signal, residual)
    changed = (scores + signal * independent).argmax(axis=1) == labels
    if np.any(changed & ~correct) and np.all(changed[correct]):
        return independent

    energy = np.sum(signal * signal)
    if energy == 0 or not correct.any():
        return np.zeros(signal.shape[1])
    bound = 0.5 / quantization.INT8.limit
    gain = np.clip(np.sum(signal * residual) / energy, -bound, bound)
    winner = labels[correct].astype(np.intp)
    rows = np.flatnonzero(correct)
    margin = scores[rows, winner, None] - scores[rows]
    change = gain * (signal[rows, winner, None] - signal[rows])
    at_risk = change < -0.5 * margin
    if at_risk.any():
        gain *= np.min(-0.5 * margin[at_risk] / change[at_risk])
    return np.full(signal.shape[1], gain)


def _current_rows(plan, key, trial, projection):
    """Recover the exact integer rows chosen by the upstream search."""
    weights = plan.spec.arrays[key]
    if projection is not None and key in projection.matrices:
        return projection.matrices[key]
    codes, scales, _, _ = quantization.quantize_rows(
        weights, trial["methods"][key], plan.options.mse_min_ratio,
        plan.options.mse_steps)
    return codes, scales


def _bounds(plan, key, scales):
    """Allow the fitted step envelope, always including the current step."""
    with np.errstate(under="ignore"):
        weights = plan.spec.arrays[key]
        base = np.max(np.abs(weights), axis=1) / np.float32(127)
        floor = np.maximum(base * plan.options.mse_min_ratio, 1e-12)
        return np.minimum(scales, floor), np.maximum(scales, base * np.float32(1.08))


def _rescale(plan, key, trial, projection, data):
    """Fit only the last Linear scales using its pre-bias output as signal."""
    codes, scales = _current_rows(plan, key, trial, projection)
    scores = data.scores.astype(np.float64)
    bias = plan.spec.metadata["nodes"][-1]["params"].get("bias")
    signal = scores if bias is None else scores - plan.spec.arrays[bias]
    task = None if data.targets is None else data.targets - scores
    if data.labels is None:
        step = _balanced_step(signal, data.reference - scores, task)
    else:
        step = _decision_step(
            scores, signal, data.reference - scores, data.labels)
    # Preserve the representable scale envelope of the projection fitter.
    with np.errstate(under="ignore"):
        low, high = _bounds(plan, key, scales)
        adjusted = np.clip(scales * (1 + step), low, high).astype(np.float32)
    if np.array_equal(adjusted, scales) or not np.isfinite(adjusted).all():
        return None
    return codes, adjusted


def _refine_head(plan, key, trial, projection, data):
    """Only refine a direct last-state projection with bounded host work."""
    if data.deployed is None:
        return None
    nodes = plan.spec.metadata["nodes"]
    attrs = nodes[0]["attrs"]
    width = attrs["hidden_size"]
    weights = plan.spec.arrays[key]
    if (feedback_fit._head_key(nodes, width, attrs["steps"]) != key
            or weights.size * width * len(data.scores) > 32_000_000):
        return None
    codes, scales = _current_rows(plan, key, trial, projection)
    wide = plan.layout.plan.recurrent.get("int16_activations", ())
    limit = 32767 if key in wide else 127
    h = data.deployed[:, -width:]
    step = np.maximum(np.max(np.abs(h), axis=1, keepdims=True)
                      / np.float32(limit), np.float32(1e-12))
    inputs = np.rint(h / step).astype(np.float64) * step
    target = data.reference.astype(np.float64)
    bias = nodes[-1]["params"].get("bias")
    if bias:
        target -= plan.spec.arrays[bias]
    adjusted = calibration_groups.refine_rows(
        inputs, codes, scales, target, data.groups, _bounds(plan, key, scales))
    if np.array_equal(adjusted[0], codes) and np.array_equal(adjusted[1], scales):
        return None
    return adjusted


def proposals(
    plan: DeploymentPlan,
    key: str,
    trial: dict,
    projection: feedback_fit.ProjectionFit | None,
    data: Observations,
    *,
    grouped: bool = False,
) -> Iterator[tuple[dict, feedback_fit.ProjectionFit]]:
    """Keep the upstream graph frozen for each terminal projection trial."""
    if len(data.scores) < _MIN_ROWS:
        return
    rescale = "decision_guard" if data.labels is not None else "output_balance"
    if grouped:
        changes = [("group_codes", _refine_head(
            plan, key, trial, projection, data))]
    else:
        changes = [
            ("trajectory", _trajectory(plan, key, data)),
            (rescale, _rescale(plan, key, trial, projection, data)),
        ]
    for method, matrix in changes:
        if matrix is None:
            continue
        matrices = dict(projection.matrices) if projection is not None else {}
        matrices[key] = matrix
        fitted = feedback_fit.ProjectionFit(
            limit=projection.limit if projection is not None else 127,
            matrices=matrices,
            refined=bool(projection and projection.refined),
            output_key=key, output_method=method,
        )
        yield {**trial["methods"], key: method}, fitted
