"""Deterministic float32, per-output-channel symmetric weight quantization."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantizationFormat:
    """Signed symmetric code range and a proven accumulator width."""

    bits: int
    accumulator_bits: int

    @property
    def limit(self):
        return (1 << (self.bits - 1)) - 1

    @property
    def max_terms(self):
        return ((1 << (self.accumulator_bits - 1)) - 1) // (self.limit ** 2)

    @property
    def name(self):
        return f"int{self.bits}"


INT8 = QuantizationFormat(8, 32)
INT16 = QuantizationFormat(16, 64)


# Keep repeated MSE scans cache-sized. Always process whole output rows.
_BLOCK_ELEMENTS = 64 * 1024
SEARCH_SCALINGS = ("maxabs", "mse", "refine")
WEIGHT_SCALINGS = (*SEARCH_SCALINGS, "dc")
_REFINEMENT_STEPS = 8


def _evaluate(rows, scales, codes, squared_error, limit):
    """Round in FP32, then measure reconstruction error in FP64 using reusable buffers."""
    with np.errstate(over="ignore", under="ignore"):
        np.divide(rows, scales[:, None], out=codes)
    np.rint(codes, out=codes)
    np.clip(codes, -limit, limit, out=codes)
    np.multiply(codes, scales[:, None], dtype=np.float64, out=squared_error)
    np.subtract(squared_error, rows, out=squared_error)
    np.square(squared_error, out=squared_error)
    return np.mean(squared_error, axis=1)


def _refine_scales(rows, selected, base, best, codes, errors, ratio, limit):
    """Alternate least squares and integer rounding, accepting strict row improvements.

    The grid solution is a feasible incumbent. Re-evaluate the actual float32
    scale after each projection so a clipped code or a tie cannot make it worse.
    """
    with np.errstate(under="ignore"):
        lower = np.maximum(base * np.float32(ratio), np.float32(1e-12))
    for _ in range(_REFINEMENT_STEPS):
        numerator = np.einsum("ij,ij->i", rows, codes, dtype=np.float64)
        norm = np.einsum("ij,ij->i", codes, codes, dtype=np.float64)
        scales = np.divide(numerator, norm, out=selected.astype(np.float64),
                           where=norm > 0)
        candidate = np.clip(scales, lower, base).astype(np.float32)
        if np.array_equal(candidate, selected):
            break
        score = _evaluate(rows, candidate, codes, errors, limit)
        improves = score < best
        if not np.any(improves):
            break
        np.copyto(selected, candidate, where=improves)
        np.copyto(best, score, where=improves)
        # Keep codes in sync for rejected rows before the next iteration.
        _evaluate(rows, selected, codes, errors, limit)
    _evaluate(rows, selected, codes, errors, limit)


def _protect_dc(rows, selected, base, best, codes, errors, limit):
    """Reduce both row MSE and the response error for a constant input.

    For a fixed MaxAbs code vector q, minimize ||s*q-w||² + k*(sum(s*q-w))².
    Rounding the proposed step and recomputing codes can invalidate that model.
    Compare both actual errors after every round and keep ties at the incumbent.
    """
    dot = np.einsum("ij,ij->i", rows, codes, dtype=np.float64)
    norm = np.einsum("ij,ij->i", codes, codes, dtype=np.float64)
    total = rows.sum(axis=1, dtype=np.float64)
    gain = codes.sum(axis=1, dtype=np.float64)
    dc_error = np.abs(base * gain - total)
    for penalty in (0, 1, 4):
        denominator = norm + penalty * gain * gain
        optimum = np.divide(dot + penalty * total * gain, denominator,
                            out=base.astype(np.float64), where=denominator > 0)
        with np.errstate(under="ignore"):
            candidate = np.maximum(optimum, 1e-12).astype(np.float32)
        mse = _evaluate(rows, candidate, codes, errors, limit)
        response = np.abs(candidate * codes.sum(axis=1, dtype=np.float64) - total)
        improves = ((mse <= best) & (response <= dc_error)
                    & ((mse < best) | (response < dc_error)))
        np.copyto(selected, candidate, where=improves)
        np.copyto(best, mse, where=improves)
        np.copyto(dc_error, response, where=improves)
    _evaluate(rows, selected, codes, errors, limit)


def quantize_rows(weights, weight_scaling="maxabs", mse_min_ratio=0.5, mse_steps=101, *,
                  numeric=INT8):
    """Encode independent rows using FP32 steps and nearest-even rounding."""
    if numeric not in (INT8, INT16):
        raise ValueError("Expected the INT8 or INT16 format")
    limit = numeric.limit
    accumulator = np.dtype(f"int{numeric.accumulator_bits}")
    if weight_scaling not in WEIGHT_SCALINGS:
        raise ValueError(f"weight_scaling must be one of {WEIGHT_SCALINGS}")
    if not np.isfinite(mse_min_ratio) or not 0.0 < mse_min_ratio <= 1.0:
        raise ValueError("mse_min_ratio must be finite in (0,1]")
    if not isinstance(mse_steps, int) or isinstance(mse_steps, bool) or not 2 <= mse_steps <= 10001:
        raise ValueError("mse_steps must be an integer in [2,10001]")
    if np.iscomplexobj(weights):
        raise ValueError("weights must be real-valued")
    with np.errstate(over="ignore", invalid="ignore"):
        weights = np.asarray(weights, dtype=np.float32)
    if weights.ndim < 2 or weights.size == 0:
        raise ValueError("weights must have nonempty finite float32 rows")
    row_count = weights.shape[0]
    width = weights.size // row_count
    if width > np.iinfo(accumulator).max // limit:
        raise ValueError(f"weight row sum may exceed {accumulator} capacity")

    block_rows = min(row_count, max(1, _BLOCK_ELEMENTS // width))
    work = np.empty((block_rows, width), dtype=np.float32)
    errors = np.empty((block_rows, width), dtype=np.float64)
    quantized = np.empty((row_count, width), dtype=numeric.name)
    scales = np.empty(row_count, dtype=np.float32)
    baseline_mse = np.empty(row_count, dtype=np.float64)
    best_mse = np.empty_like(baseline_mse)
    chosen_ratio = np.ones(row_count, dtype=np.float32)
    ratios = ()
    if weight_scaling in ("mse", "refine") and mse_min_ratio < 1.0:
        with np.errstate(under="ignore"):
            ratios = np.linspace(1.0, mse_min_ratio, mse_steps, dtype=np.float32)[1:]

    zero_rows = clipped = refined_rows = 0
    grid_error_sum = 0.0
    max_squared_error = 0.0
    for first in range(0, row_count, block_rows):
        batch = slice(first, min(first + block_rows, row_count))
        rows = weights[batch].reshape(-1, width)
        codes = work[:len(rows)]
        squared_error = errors[:len(rows)]
        np.abs(rows, out=codes)
        peaks = np.max(codes, axis=1)
        if not np.all(np.isfinite(peaks)):
            raise ValueError("weights must have nonempty finite float32 rows")
        zero_rows += int(np.count_nonzero(peaks == 0))
        with np.errstate(under="ignore"):
            base_scale = np.maximum(peaks / np.float32(limit), np.float32(1e-12))
        selected = scales[batch]
        selected[:] = base_scale
        best = best_mse[batch]
        best[:] = _evaluate(rows, selected, codes, squared_error, limit)
        baseline_mse[batch] = best
        if weight_scaling == "dc":
            _protect_dc(rows, selected, base_scale, best, codes, squared_error, limit)
            chosen_ratio[batch] = selected / base_scale
        for ratio in ratios:
            with np.errstate(under="ignore"):
                candidate = np.maximum(base_scale * ratio, np.float32(1e-12))
            score = _evaluate(rows, candidate, codes, squared_error, limit)
            # Strict comparison preserves MaxAbs when errors tie.
            improves = score < best
            np.copyto(best, score, where=improves)
            np.copyto(selected, candidate, where=improves)
            np.copyto(chosen_ratio[batch], ratio, where=improves)
        if len(ratios):
            _evaluate(rows, selected, codes, squared_error, limit)
        if weight_scaling == "refine":
            grid = best.copy()
            grid_error_sum += float(np.sum(grid))
            _refine_scales(rows, selected, base_scale, best, codes, squared_error,
                           mse_min_ratio, limit)
            refined_rows += int(np.count_nonzero(best < grid))
            chosen_ratio[batch] = selected / base_scale
        quantized[batch] = codes
        max_squared_error = max(max_squared_error, float(np.max(squared_error)))
        np.abs(rows, out=codes)
        clipped += int(np.count_nonzero(codes > selected.astype(np.float64)[:, None] * limit))

    mse = float(np.mean(best_mse))
    metrics = {"max_abs_error": float(np.sqrt(max_squared_error)), "rmse": float(np.sqrt(mse)),
               "zero_rows": zero_rows, "scheme": "symmetric_per_output_channel", "range": [-limit, limit],
               "scale_selection": weight_scaling, "mse": mse,
               "maxabs_baseline_mse": float(np.mean(baseline_mse)),
               "improved_rows": int(np.count_nonzero(best_mse < baseline_mse)),
               "selected_ratio_min": float(np.min(chosen_ratio)),
               "selected_ratio_max": float(np.max(chosen_ratio)), "clipped_weights": clipped}
    if weight_scaling == "refine":
        metrics.update(grid_mse=grid_error_sum / row_count, refined_rows=refined_rows,
                       refinement_limit=_REFINEMENT_STEPS)
    return quantized.reshape(weights.shape), scales, quantized.sum(axis=1, dtype=accumulator), metrics


def update_rounding_metrics(weights, codes, scales, metrics):
    """Compare final INT8 codes with MaxAbs, retaining the original scale search diagnostics."""
    width = codes.size // len(scales)
    block = max(1, _BLOCK_ELEMENTS // width)
    improved = 0
    total = peak = 0.0
    for first in range(0, len(scales), block):
        batch = slice(first, first + block)
        rows = weights[batch].reshape(-1, width)
        scratch = np.abs(rows)
        with np.errstate(under="ignore"):
            base = np.maximum(scratch.max(axis=1) / np.float32(INT8.limit), np.float32(1e-12))
        error = np.empty(rows.shape, np.float64)
        reference = _evaluate(rows, base, scratch, error, INT8.limit)
        np.multiply(codes[batch].reshape(rows.shape), scales[batch, None], dtype=np.float64, out=error)
        np.subtract(error, rows, out=error)
        np.square(error, out=error)
        improved += int(np.count_nonzero(error.mean(axis=1) < reference))
        total += float(error.sum())
        peak = max(peak, float(error.max()))

    mse = total / codes.size
    metrics.update(initial_weight_mse=metrics["mse"], initial_improved_rows=metrics["improved_rows"],
                   improved_rows=improved, mse=mse, rmse=float(np.sqrt(mse)),
                   max_abs_error=float(np.sqrt(peak)))


def fold_batch_norm(weight, bias, gamma, beta, mean, variance, epsilon):
    """Fold eval-mode BN including an existing convolution bias."""
    factor = gamma / np.sqrt(variance + np.float32(epsilon))
    folded_weight = weight * factor.reshape((-1,) + (1,) * (weight.ndim - 1))
    folded_bias = (bias - mean) * factor + beta
    return folded_weight.astype(np.float32), folded_bias.astype(np.float32)
