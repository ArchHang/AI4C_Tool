"""Fit INT8 projection rows using bounded training-only activation samples."""

from __future__ import annotations

from math import prod
from pathlib import Path

import numpy as np

from . import feedback_fit
from . import graph_calibration
from . import graph_reconstruction
from . import host_check
from . import stream_samples
from .graph_ops import AFFINE
from .model_types import ConversionError
from .planning import DeploymentPlan
from .quantization import INT8, quantize_rows


# Bound the quadratic moment matrix and cubic work on the conversion host.
_MAX_WIDTH = 256
_MAX_GROUPS = 256
_MAX_WORK = 512_000_000  # Two encoders, each limited to 256M estimated operations.
_MAX_STEP_ROWS = 4096
_MAX_PADDED_INPUTS = 4_194_304


class _Patches:
    """Sample spatial rows while preserving the original activation domain."""

    def __init__(self, plan, counts, total):
        self.bank = graph_reconstruction.Reconstruction(
            plan.spec, counts, total, optional=True)
        self.steps = {
            i: np.empty((data.frames, counts[i]), np.float32)
            for i, data in self.bank.samples.items()
        }

    def observe(self, index, sample, values):
        if index not in self.steps:
            return
        data = self.bank.samples[index]
        pos = data.collect(sample, self.bank.total, values)
        if pos is None:
            return
        # A patch cannot determine the peak of a plane or tensor. Compute
        # the step before discarding the other locations in this frame.
        steps = self.steps[index]
        rows = values.reshape(steps.shape[1], -1)
        peak = np.abs(rows).max(axis=1)
        with np.errstate(under="ignore"):
            steps[pos] = np.maximum(peak / np.float32(127), np.float32(1e-12))

    def fit(self, index, weights, options, static_steps=None, *, observed=None):
        data = self.bank.samples[index]
        groups = data.node["attrs"].get("groups", 1)
        shape = (groups, len(weights) // groups, prod(weights.shape[1:]))
        rows = data.rows.reshape(data.frames, -1, groups, shape[-1])
        if observed is None:
            domain = self.steps[index] if static_steps is None else static_steps
            steps = np.broadcast_to(domain, (data.frames, groups))
        else:
            encoded = observed.rows.reshape(rows.shape)
        codes, scales, _, _ = quantize_rows(
            weights, options.weight_scaling, options.mse_min_ratio,
            options.mse_steps)
        changed = False
        for g in range(groups):
            # Use the signed dynamic encoder of the consumer. Rounding
            # effects of fused upstream operators are checked by compiled C.
            source = rows[:, :, g]
            with np.errstate(under="ignore"):
                if observed is None:
                    step = steps[:, g, None, None]
                    rounded = np.rint(source / step).clip(-127, 127)
                    decoded = rounded.astype(np.float64) * step
                else:
                    decoded = encoded[:, :, g]
                solution = feedback_fit.solve_projection(
                    weights.reshape(shape)[g], source.reshape(-1, shape[-1]),
                    decoded.reshape(-1, shape[-1]), options.mse_min_ratio,
                    refine=True)
            if solution is not None:
                codes.reshape(shape)[g], scales.reshape(groups, -1)[g] = solution
                changed = True
        return (codes, scales) if changed else None


def spatial(
    plan: DeploymentPlan,
    training: Path,
    total: int,
    report: dict,
    *,
    replay=None,
) -> tuple[dict, dict]:
    """Fit row scales twice, using either static ranges or actual dynamic codes."""
    if total < 16:
        report["skip"] = "insufficient_fit_frames"
        return {}, {}
    spec, graph = plan.spec, plan.layout.plan
    options = plan.options
    counts = graph_calibration.scale_counts(spec, graph, options.precision)
    eligible = {}
    for i, node in enumerate(spec.metadata["nodes"]):
        if i not in counts or node["op"] not in AFFINE:
            continue
        weights = spec.arrays[node["params"]["weight"]]
        if (prod(weights.shape[1:]) <= _MAX_WIDTH
                and node["attrs"].get("groups", 1) <= _MAX_GROUPS):
            eligible[i] = counts[i]
    if not eligible:
        report["skip"] = "no_bounded_affine_rows"
        return {}, {}
    patches = _Patches(plan, eligible, total)
    report["layers"] = patches.bank.report
    if not patches.bank.samples:
        return {}, {}
    try:
        steps, _, _ = graph_calibration.calibrate_graph(
            spec, eligible, training, total, np.float32(options.input_scale),
            options.input_zero_point, numeric=INT8, observe_input=patches.observe)
    except ConversionError as exc:
        # An unsupported FP32 observer need not block ordinary C matching.
        # Errors during C compilation or capture below must propagate.
        report["skip"] = str(exc)
        return {}, {}
    matrices, fixed = {}, {}
    remaining = _MAX_WORK
    for key, i in patches.bank.by_weight.items():
        weights = spec.arrays[key]
        data = patches.bank.samples[i]
        name = data.node["name"]
        width = prod(weights.shape[1:])
        cost = 2 * width * (data.rows.size * 2 + weights.size * 55)
        if cost > remaining:
            report["layers"][name] = {"skip": "moment_budget"}
            continue
        remaining -= cost
        result = patches.fit(i, weights, options)
        if replay is None:
            static = patches.fit(i, weights, options, steps[i])
            if static is not None:
                fixed[key] = static
        if result is not None:
            matrices[key] = result
            report["layers"][name] = dict(
                frames=data.frames, sites=data.rows.shape[1],
                scale_domains=eligible[i])
        else:
            report["layers"][name] = {"skip": "no_signal"}
    if replay is None or not matrices:
        return matrices, fixed
    # Same patch positions as the FP32 pass, same budget as the static fit.
    captured = replay(matrices, patches.bank)
    updated = matrices.copy()
    for i, observed in captured.items():
        key = observed.node["params"]["weight"]
        result = patches.fit(i, spec.arrays[key], options, observed=observed)
        if result is not None:
            updated[key] = result
    return matrices, updated if captured else {}


def step_trace(
    plan: DeploymentPlan,
    reference: DeploymentPlan,
    inputs: np.ndarray,
    expected: np.ndarray,
    compiler: str,
    work: Path,
    report: dict,
) -> tuple | None:
    """Recover within-example feedback with the generated FP32 stream API.

    Input rows here are exclusively fitting examples. Check each last score
    against one-shot execution before using any states as fitting targets.
    """
    stream = reference.layout.continuation
    if stream is None or not stream.variable or stream.steps < 2:
        report["skip"] = "no_variable_stream"
        return None
    steps, width = stream.steps, stream.width
    elements = steps * width
    count = min(len(inputs), _MAX_STEP_ROWS // steps,
                _MAX_PADDED_INPUTS // (steps * elements))
    if (count < 8 or inputs.size != len(inputs) * elements
            or count * steps * expected.shape[1] > host_check._MAX_SCORES):
        report["skip"] = "step_trace_budget"
        return None
    indices = np.linspace(0, len(inputs) - 1, count, dtype=np.int64)
    controls = np.ones((count * steps, 2), np.uint32)
    controls[:, 0] = 0
    controls[::steps, 0] = 1
    sequence = stream_samples.StreamSamples(controls)
    hidden, reason = feedback_fit.trace_buffer(plan, sequence, verify=True)
    if hidden is None:
        report["skip"] = reason
        return None
    frames = np.zeros((len(controls), elements), np.float32)
    frames[:, :width] = inputs[indices].reshape(-1, width)
    scores, _ = host_check._run(
        compiler, work / "reference", reference, work, frames, "run_fp32",
        sequence, hidden=hidden)
    if not np.array_equal(scores[steps - 1::steps], expected[indices]):
        report["skip"] = "step_replay_mismatch"
        return None
    report.update(fit_sequences=count, fit_steps=len(controls))
    return frames, sequence, np.ones(len(controls), dtype=bool), hidden
