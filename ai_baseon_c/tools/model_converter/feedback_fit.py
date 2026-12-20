"""Fit INT8 projection rows to dynamic codes seen in causal training streams.

All statistics are local to conversion. The deployed model needs only its
ordinary per-row scales, weights and one compile-time hidden peak code.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .quantization import update_rounding_metrics


# Bound trace memory, moment matrices and grid search independently. Larger
# models retain the existing role-based weight search without a state trace.
_MAX_TRACE = 2_000_000
_MAX_WIDTH = 128
_MAX_ROWS = 4096
_MAX_WEIGHTS = 262_144
_LIMITS = (127, 126, 124)
_GRID = np.linspace(0.98, 1.08, 51, dtype=np.float32)
_RIDGE = 0.02


@dataclass(frozen=True)
class ProjectionFit:
    """Per-matrix INT8 codes and FP32 scales for one measured candidate."""

    limit: int
    matrices: dict[str, tuple[np.ndarray, np.ndarray]]
    refined: bool = False
    output_key: str | None = None
    output_method: str | None = None

    def apply(self, key, weights, codes, scales, metrics):
        """Replace only the quantized branch and report its actual weight error."""
        codes[:], scales[:] = self.matrices[key]
        update_rounding_metrics(weights, codes, scales, metrics)
        rows = weights.reshape(len(scales), -1)
        peaks = np.max(np.abs(rows), axis=1).astype(np.float64)
        ratios = scales / np.maximum(peaks / 127, 1e-12)
        metrics.update(
            scale_selection=(self.output_method if key == self.output_key
                             else "stream_projection"),
            selected_ratio_min=float(ratios.min()), selected_ratio_max=float(ratios.max()),
            clipped_weights=int(np.count_nonzero(
                np.abs(rows) > scales.astype(np.float64)[:, None] * 127)),
        )


def trace_buffer(plan, sequence, *, verify=False):
    """Allocate only the hidden portion of the host's FP32 state bank."""
    if sequence is None or plan.layout.continuation is None:
        return None, "no_stream"
    if plan.options.precision == "fp32":
        return None, "floating_reference"
    if not verify and plan.options.recurrent_policy == "bounded":
        return None, "fixed_hidden_scale"
    node = plan.spec.metadata["nodes"][0]
    attrs = node["attrs"]
    columns = attrs["hidden_size"] * attrs["num_layers"]
    count = len(sequence.controls)
    if attrs["hidden_size"] > _MAX_WIDTH or columns * count > _MAX_TRACE:
        return None, "trace_budget"
    if not verify and any(key not in plan.layout.kinds[1] for role, key in node["params"].items()
                          if role.startswith("weight_hh")):
        return None, "floating_feedback"
    return np.empty((count, columns), np.float32), None


def _even_rows(indices):
    """Downsample in time order without copying an entire recording."""
    if len(indices) <= _MAX_ROWS:
        return indices
    return indices[np.linspace(0, len(indices) - 1, _MAX_ROWS, dtype=np.int64)]


def _input_rows(frames, steps, fit, width):
    """Sample from the union of valid prefixes, never from padding or holdout."""
    ends = np.cumsum(np.where(fit, steps, 0), dtype=np.int64)
    offsets = np.linspace(0, ends[-1] - 1, min(_MAX_ROWS, ends[-1]), dtype=np.int64)
    rows = np.searchsorted(ends, offsets, side="right")
    within = offsets - ends[rows] + steps[rows]
    return frames.reshape(len(frames), -1, width)[rows, within]


def _head_key(nodes, width, steps):
    """Recognize only Linear directly consuming the final sequence row."""
    if len(nodes) < 4:
        return None
    view, last, head = nodes[1:4]
    if ([view["op"], last["op"], head["op"]] != ["recurrent_view", "tensor_slice", "linear"]
            or view["inputs"] != [0] or last["inputs"] != [1] or head["inputs"] != [2]
            or view["attrs"]["start"] != 0 or np.prod(view["shape"]) != width * steps):
        return None
    axis = 1 if nodes[0]["attrs"]["batch_first"] else 0
    attrs = last["attrs"]
    if (attrs["starts"][axis] == steps - 1 and attrs["sizes"][axis] == 1
            and attrs["starts"][-1] == 0 and attrs["sizes"][-1] == width
            and attrs["steps"][-1] == 1):
        return head["params"]["weight"]
    return None


def _samples(plan, frames, sequence, fit, trace, *, last_only=False):
    """Map each observed state to its consumer, including stacked layers."""
    nodes = plan.spec.metadata["nodes"]
    params, attrs = nodes[0]["params"], nodes[0]["attrs"]
    width = attrs["hidden_size"]
    # A recording's final state is never fed into the next recording.
    feedback = _even_rows(np.flatnonzero(fit[:-1] & (sequence.controls[1:, 0] == 0)))
    if len(feedback) < 8:
        return
    rows = _even_rows(np.flatnonzero(fit))
    if attrs["input_size"] <= _MAX_WIDTH:
        x = _input_rows(frames, sequence.controls[:, 1], fit, attrs["input_size"])
        yield params["weight_ih_l0"], x, False
    for layer in range(attrs["num_layers"]):
        hidden = trace[:, layer * width:(layer + 1) * width]
        yield params[f"weight_hh_l{layer}"], hidden[feedback], True
        if layer + 1 < attrs["num_layers"]:
            yield params[f"weight_ih_l{layer + 1}"], hidden[rows], False
    key = _head_key(nodes, width, attrs["steps"])
    if key is not None:
        if last_only:
            # One-shot callers observe only the last readout of each example.
            last = np.r_[sequence.controls[1:, 0] != 0, True]
            rows = _even_rows(np.flatnonzero(fit & last))
        yield key, trace[rows, -width:], False


def _fit_rows(weights, samples, limit, min_ratio, *, refine=False, observed=None):
    """Bound tiny inputs to the same scale floor as the C dynamic encoder."""
    with np.errstate(under="ignore"):
        return _solve_rows(weights, samples, limit, min_ratio, refine=refine,
                           observed=observed)


def _refine_codes(rows, gram, cross, codes, steps, bounds):
    """Minimize the regularized projection loss without changing weight width.

    The residual is C w - G (s q). With s fixed, the best real change
    to code j is residual[j] / (s G[j,j]). Move by at most one code per
    visit, then update the residual for all correlated input channels.
    Two sweeps bound export cost. Only keep improvements after casting
    the final scale back to the FP32 value used by the deployed kernel.
    """
    target = rows @ cross.T
    original = codes * steps[:, None]
    trial = codes.copy()
    scale = steps.astype(np.float64)
    for _ in range(2):
        residual = target - (trial * scale[:, None]) @ gram
        for j, diagonal in enumerate(gram.diagonal()):
            delta = np.rint(residual[:, j] / (scale * diagonal))
            old = trial[:, j].copy()
            trial[:, j] = np.clip(old + np.clip(delta, -1, 1), -127, 127)
            change = (trial[:, j] - old) * scale
            residual -= change[:, None] * gram[j]

        den = np.sum((trial @ gram) * trial, axis=1)
        num = np.sum(target * trial, axis=1)
        optimum = np.divide(num, den, out=scale.copy(), where=den > 0)
        scale = np.clip(optimum, bounds[:, 0], bounds[:, -1])

    stored = scale.astype(np.float32)
    diff = trial * stored[:, None] - original
    # Evaluate the loss difference directly to avoid cancelling two large losses.
    gradient = original @ gram - target
    delta_loss = np.sum(diff * (diff @ gram + 2 * gradient), axis=1)
    keep = np.isfinite(delta_loss) & (delta_loss < 0)
    return np.where(keep[:, None], trial, codes), np.where(keep, stored, steps)


def _solve_rows(weights, samples, limit, min_ratio, *, refine=False, observed=None):
    """Minimize regularized projection error, including dynamic input rounding.

    X is the FP32 reference. Y uses the decoded codes of the measured
    quantized trajectory when supplied, otherwise those of X. For one row w
    and fixed integer codes q, the optimum step is (q C w)/(q G q), where
    G = E[Y'Y] + ridge and C = E[Y'X] + ridge. The ridge discourages fitting
    only a few correlated channels. Accumulate moments in double on the PC.
    """
    source = samples if observed is None else observed
    if source.shape != samples.shape:
        raise ValueError("Quantized and floating traces must have identical shapes")
    step = np.maximum(np.max(np.abs(source), axis=1, keepdims=True)
                      / np.float32(limit), np.float32(1e-12))
    decoded = np.rint(source / step).astype(np.float64) * step
    return solve_projection(weights, samples, decoded, min_ratio, refine=refine)


def solve_projection(
    weights: np.ndarray,
    samples: np.ndarray,
    decoded: np.ndarray,
    min_ratio: float,
    *,
    refine: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a matrix from aligned FP32 reference rows and decoded input rows.

    Callers supply the actual scale domain. A convolution window usually
    shares its step with an entire frame or plane, not just its own taps.
    """
    if (samples.ndim != 2 or not len(samples) or decoded.shape != samples.shape
            or weights.ndim != 2 or weights.shape[1] != samples.shape[1]):
        raise ValueError("Expected aligned input rows and projection weights")
    decoded = np.asarray(decoded, dtype=np.float64)
    gram = decoded.T @ decoded / len(decoded)
    cross = decoded.T @ samples.astype(np.float64) / len(decoded)
    if not np.any(gram):
        return None
    ridge = np.eye(gram.shape[0]) * (_RIDGE * np.diag(gram).mean())
    gram += ridge
    cross += ridge
    codes = np.empty(weights.shape, np.int8)
    scales = np.empty(len(weights), np.float32)
    grid = _GRID[_GRID >= min_ratio]
    # Keep the temporary row-by-grid matrices small even for four LSTM gates.
    for first in range(0, len(weights), 32):
        batch = slice(first, first + 32)
        rows = weights[batch]
        peak = np.maximum(np.max(np.abs(rows), axis=1, keepdims=True)
                          / np.float32(127), np.float32(1e-12))
        trials = np.maximum(peak * grid, np.float32(1e-12))
        q = np.clip(np.rint(rows[:, None, :] / trials[:, :, None]), -127, 127).astype(np.float64)
        den = np.sum((q @ gram) * q, axis=2)
        num = np.sum((rows @ cross.T)[:, None, :] * q, axis=2)
        # For all-zero rows, retain the finite scale floor.
        step = np.divide(num, den, out=trials.astype(np.float64), where=den > 0)
        step = np.clip(step, trials[:, :1], trials[:, -1:]).astype(np.float32)
        error = (den * step - 2 * num) * step
        best = np.arange(len(rows)), np.argmin(error, axis=1)
        selected, stored = q[best], step[best]
        if refine:
            selected, stored = _refine_codes(
                rows, gram, cross, selected, stored, trials)
        codes[batch], scales[batch] = selected, stored
    return codes, scales


def _distribution(samples):
    """Summarize representative states without storing per-recording values."""
    peaks = np.max(np.abs(samples), axis=1).astype(np.float64)
    rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2, axis=0))
    return dict(peak_p50=float(np.median(peaks)), peak_p95=float(np.percentile(peaks, 95)),
                channel_rms_min=float(rms.min()), channel_rms_max=float(rms.max()))


def candidates(plan, frames, sequence, fit, trace, report, *, refine=False,
               last_only=False):
    """Fit only unique matrices. Never select a peak code on reserved rows."""
    references = Counter(key for node in plan.spec.metadata["nodes"]
                         for key in node["params"].values())
    common, feedback = {}, {}
    wide = set(plan.layout.plan.recurrent.get("int16_activations", ()))

    def solve(key, values, limit):
        # Match the accumulator's actual input encoding, including a widened head.
        return _fit_rows(plan.spec.arrays[key], values, 32767 if key in wide else limit,
                         plan.options.mse_min_ratio, refine=refine)

    elements = 0
    for key, values, recurrent in _samples(
            plan, frames, sequence, fit, trace, last_only=last_only):
        weights = plan.spec.arrays[key]
        if (references[key] != 1 or key not in plan.layout.kinds[1]
                or weights.ndim != 2 or weights.shape[1] != values.shape[1]):
            continue
        elements += weights.size
        if elements > _MAX_WEIGHTS:
            report.update(skipped="matrix_budget")
            return
        if recurrent:
            feedback[key] = values
        else:
            result = solve(key, values, 127)
            if result is not None:
                common[key] = result
    depth = plan.spec.metadata["nodes"][0]["attrs"]["num_layers"]
    if len(feedback) != depth:
        report.update(skipped="insufficient_transitions_or_shared_weights")
        return
    limits = (127,) if wide.issuperset(feedback) else _LIMITS
    report.update(fit_states_per_layer=len(next(iter(feedback.values()))),
                  ridge=_RIDGE, code_limits=list(limits),
                  hidden_distribution={key: _distribution(samples)
                                       for key, samples in feedback.items()})
    for limit in limits:
        matrices = common.copy()
        for key, values in feedback.items():
            result = solve(key, values, limit)
            if result is None:
                report.update(skipped="no_feedback_signal")
                return
            matrices[key] = result
        yield ProjectionFit(limit, matrices, refined=refine)
