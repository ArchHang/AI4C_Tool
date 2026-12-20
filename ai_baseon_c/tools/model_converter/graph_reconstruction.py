"""Bounded calibration-aware rounding for static INT8 affine operators.

Observe the same FP32 inputs as MinMax. Only the weight codes change. The
second subset of calibration frames checks local error, not task accuracy.
"""

from collections import Counter
from dataclasses import dataclass
from math import prod

import numpy as np

from .graph_ops import AFFINE
from .model_types import ConversionError, ModelSpec
from .quantization import update_rounding_metrics

_MIN_FRAMES = 16
_PATCH_BUDGET = 4_194_304
_MAC_BUDGET = 128_000_000
_MAX_ROWS = 2048


def _patches(node: dict, values: np.ndarray, kernel: tuple, positions: np.ndarray) -> np.ndarray:
    """Gather only selected linear rows or padded NCHW convolution windows."""
    if node["op"] == "linear":
        return values.reshape(-1, values.shape[-1])[positions]

    spatial = node["shape"][2:]
    flat_size = prod(spatial)
    batch, site = np.divmod(positions, flat_size)
    axes = np.unravel_index(site, spatial)
    taps = np.unravel_index(np.arange(prod(kernel)), kernel)
    attrs = node["attrs"]
    indices = 0
    valid = True
    for i, size in enumerate(values.shape[2:]):
        start = axes[i] * attrs["stride"][i] - attrs["padding"][i]
        pixel = start[:, None] + taps[i] * attrs["dilation"][i]
        valid = valid & (pixel >= 0) & (pixel < size)
        indices = indices * size + pixel.clip(0, size - 1)

    channels = values.shape[1]
    image = values.reshape(len(values), channels, -1)
    windows = image[batch[:, None, None], np.arange(channels)[:, None], indices[:, None, :]]
    return np.where(valid[:, None, :], windows, 0).reshape(len(positions), -1)


@dataclass
class _Samples:
    """One sample matrix contains consecutive columns for each input group."""

    node: dict
    kernel: tuple
    sites: int
    frames: int
    rows: np.ndarray

    def collect(self, sample: int, total: int, values: np.ndarray) -> int | None:
        """Sample evenly across frames and shift the spatial grid each frame."""
        index = sample * self.frames // total
        if sample != (index * total + self.frames - 1) // self.frames:
            return
        count = self.rows.shape[1]
        positions = (np.arange(count) * self.sites // count + sample) % self.sites
        self.rows[index] = _patches(self.node, values, self.kernel, positions)
        return index


def _adjust(inputs: np.ndarray, check: np.ndarray, weights: np.ndarray,
            codes: np.ndarray, scales: np.ndarray, step: float) -> tuple:
    """Try the other adjacent code in one coordinate sweep per output row.

    With residual R = XW - Z(Q*s), changing code j by d reduces the squared
    error by 2*d*s*<Z_j,R> - (d*s)^2*||Z_j||^2. Z contains rounded inputs.
    Keep only channels that improve on both disjoint sets of patches.
    """
    with np.errstate(over="ignore", under="ignore"):
        quantized = np.rint(inputs / np.float32(step)).clip(-127, 127)
    z = quantized.astype(np.float64) * float(step)
    w = weights.astype(np.float64)
    s = scales.astype(np.float64)
    residual = inputs.astype(np.float64) @ w.T - z @ (codes * s[:, None]).T
    original = np.square(residual)
    fit = ~check
    train = residual[fit]
    columns = np.ascontiguousarray(z[fit].T)
    candidate = codes.copy()
    # Start at the chosen row scale, preserving exact zero and clipped weights.
    real = w / s[:, None]
    for j, column in enumerate(columns):
        norm = column @ column
        if not norm:
            continue
        gap = real[:, j] - codes[:, j]
        delta = np.sign(gap)
        change = delta * s
        gain = 2 * change * (column @ train) - norm * change**2
        # Regularize toward nearest rounding for weakly supported changes.
        penalty = norm * s**2 * (1 - 2 * np.abs(gap)) / 16
        choose = (np.abs(gap) < 1) & (gain > np.maximum(penalty, 0))
        proposal = codes[:, j].astype(np.int32) + delta.astype(np.int32)
        choose &= (np.abs(proposal) <= 127) & (gap != 0)
        if np.any(choose):
            candidate[choose, j] = proposal[choose]
            train[:, choose] -= column[:, None] * change[choose]

    trial = residual - z @ ((candidate.astype(np.float64) - codes) * s[:, None]).T
    tested = np.square(trial)
    old = original[check].sum(axis=0)
    new = tested[check].sum(axis=0)
    accept = (new < old) & (tested[fit].sum(axis=0) < original[fit].sum(axis=0))
    accept &= np.any(candidate != codes, axis=1)
    changed = int(np.count_nonzero(codes[accept] != candidate[accept]))
    codes[accept] = candidate[accept]
    return changed, int(accept.sum()), float(old.sum()), float(np.where(accept, new, old).sum())


class Reconstruction:
    """Collect bounded training examples without retaining intermediate feature maps."""

    def __init__(self, spec: ModelSpec, counts: dict, total: int, *,
                 optional: bool = False):
        if total < _MIN_FRAMES:
            raise ConversionError("Reconstruction requires at least 16 training samples")
        nodes = spec.metadata["nodes"]
        targets = [i for i in counts if nodes[i]["op"] in AFFINE]
        uses = Counter(n["params"].get("weight") for n in nodes)
        self.total = total
        self.samples = {}
        self.by_weight = {}
        self.report = {}
        for i in targets:
            node = nodes[i]
            key = node["params"]["weight"]
            shape = spec.arrays[key].shape
            groups = node["attrs"].get("groups", 1)
            width = prod(shape[1:]) * groups
            sites = prod(node["shape"]) // shape[0]
            # Account for the patch matrix and bound work even on wide classifiers.
            limit = min(_MAX_ROWS, _PATCH_BUDGET // (len(targets) * width),
                        _MAC_BUDGET // (len(targets) * prod(shape)), 1_048_576 // shape[0])
            if uses[key] > 1 or limit < _MIN_FRAMES:
                reason = "shared_weight" if uses[key] > 1 else "host_budget"
                self.report[node["name"]] = {"skipped": reason}
                continue
            frames = min(limit, total)
            rows = np.empty((frames, min(sites, limit // frames), width), np.float32)
            self.samples[i] = _Samples(node, shape[2:], sites, frames, rows)
            self.by_weight[key] = i
        if not self.samples and not optional:
            raise ConversionError("No eligible Conv/Linear for reconstruction. Use MinMax.")

    def observe(self, index: int, sample: int, values: np.ndarray) -> None:
        """Record patches before the FP32 layer consumes its input."""
        self.samples[index].collect(sample, self.total, values)

    def apply(self, key: str, weights: np.ndarray, codes: np.ndarray,
              scales: np.ndarray, steps: dict, metrics: dict) -> None:
        """Update codes in place. Keep row scales, bias and the FP32 branch intact."""
        if key not in self.by_weight:
            return
        i = self.by_weight[key]
        data = self.samples.pop(i)
        groups = data.node["attrs"].get("groups", 1)
        rows = data.rows.reshape(-1, groups, prod(weights.shape[1:]))
        # Interleaved classes often repeat every fourth frame. Split whole
        # frames with a private, reproducible permutation, never by patch.
        order = np.random.default_rng(0).permutation(data.frames)
        check = np.repeat(order < data.frames // 4, data.rows.shape[1])
        shape = (groups, len(scales) // groups, rows.shape[2])
        changed = accepted = 0
        before = after = 0.0
        for g, step in enumerate(np.broadcast_to(steps[i], (groups,))):
            result = _adjust(rows[:, g], check, weights.reshape(shape)[g],
                             codes.reshape(shape)[g], scales.reshape(groups, -1)[g], step)
            changed += result[0]
            accepted += result[1]
            before += result[2]
            after += result[3]
        elements = int(check.sum()) * len(scales)
        self.report[data.node["name"]] = {
            "fit_frames": data.frames - data.frames // 4,
            "check_frames": data.frames // 4, "patches_per_frame": data.rows.shape[1],
            "changed_codes": changed, "accepted_rows": accepted,
            "check_mse_before": before / elements, "check_mse_after": after / elements,
        }
        if changed:
            update_rounding_metrics(weights, codes, scales, metrics)
