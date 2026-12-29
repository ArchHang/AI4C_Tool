"""Training-input-only classifier projection and optional shared-group pruning."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from model_converter.emitter import quantize_parameters
from model_converter.model_types import ConversionError

from .advanced_pruning import MAX_FIT_ELEMENTS, MAX_FIT_OPERATIONS, _calibration


def validate_projection(spec, amount):
    """Bound the offline matrix products before cloning state or opening inputs."""
    if spec.architecture != "cnn" or "ai4c_linear_head" in spec.metadata:
        raise ConversionError("Classifier projection needs an unprojected two-linear CNN")
    d = spec.dimensions
    width, hidden, classes = d["flatten_size"], d["hidden_size"], d["num_classes"]
    if not 2 <= classes < hidden:
        raise ConversionError("Classifier projection needs 2 <= output classes < hidden width")
    if (width * hidden + hidden * classes > MAX_FIT_ELEMENTS
            or classes * hidden * width > MAX_FIT_OPERATIONS):
        raise ConversionError("Classifier projection exceeds the offline matrix budget")
    if amount:
        if width < 16 or width % 8 or d.get("eca_kernel_size") or spec.schema == "cnn_voice_gap_v1":
            raise ConversionError("Shared groups require a plain CNN head with a multiple of 8 inputs")
        if not 1 <= math.floor(amount * (width // 8)) < width // 8:
            raise ConversionError("Choose a ratio removing at least one group and retaining at least one")


def _affine(features, scale, codes, weight_scale, bias):
    sums = features.astype(np.float64) @ codes.astype(np.float64).T
    return sums.astype(np.float32) * (scale[:, None] * weight_scale) + bias


def _teacher(x, scale, q, arrays):
    """Simulate the two affine operators including the intermediate affine quantizer."""
    hidden = _affine(x, scale, q["fc1_weight_q"], q["fc1_weight_scale"], arrays["fc1_bias"])
    low, high = hidden.min(1), hidden.max(1)
    constant = high - low < np.float32(255e-9)
    magnitude = np.maximum(abs(low), abs(high))
    floor = np.minimum(low, 0)
    step = np.maximum((np.maximum(high, 0) - floor) / 255, np.float32(1e-9))
    zero = np.rint(-floor / step).clip(0, 255)
    step[constant] = np.where(magnitude[constant] > 1e-9, magnitude[constant] / 128, 1e-9)
    zero[constant] = np.where(low[constant] < 0, 255, 0)
    codes = (np.rint(hidden / step[:, None]) + zero[:, None]).clip(0, 255)
    return _affine(codes - zero[:, None], step, q["fc2_weight_q"], q["fc2_weight_scale"], arrays["fc2_bias"])


def _pool(inputs, spec, q, input_scale, zero_point):
    """Mirror the common dynamic INT8 path. Refuse unusual coefficient ranges."""
    scale = np.full((len(inputs), 1, 1), input_scale, np.float32)
    d = spec.dimensions
    raw = inputs.numpy().reshape(len(inputs), d["input_channels"], d["input_length"])
    with np.errstate(over="ignore"):
        values = (np.rint(raw / scale) + zero_point).clip(0, 255) - zero_point

    for index, shape in enumerate(d["conv_shapes"]):
        layer = f"conv{index}"
        # The selected dot products are exact integer sums in a binary32 mantissa.
        if shape[1] * 5 * 255 * 127 > 2**24:
            raise ConversionError("Classifier calibration dot product exceeds exact FP32 range")
        weights = q[layer + "_weight_q"].reshape(*shape[:3]).astype(np.float32)
        sums = F.conv1d(torch.from_numpy(values), torch.from_numpy(weights)).numpy()
        multiplier = scale * q[layer + "_weight_scale"][None, :, None]
        bias = spec.arrays[layer + "_bias"][None, :, None]
        # Pooling discards an odd final position only after it has contributed to the peak.
        peak = (sums.max(2, keepdims=True) * multiplier + bias).max(1, keepdims=True)
        scale = np.maximum(peak / 255, np.float32(1e-9))
        if not np.isfinite(peak).all() or not np.isfinite(multiplier).all():
            raise ConversionError("Non-finite convolution. Check input scale and weight ranges")
        a = multiplier.astype(np.float64) / scale * 2**28
        b = bias.astype(np.float64) / scale * 2**28
        if np.any((peak > 0) & ((a < 4096) | (a > 2**31 - 1) | (abs(b) >= 2**62))):
            raise ConversionError("Unusual dynamic scale. Use projection without group pruning")
        pooled = np.maximum(sums[:, :, :2 * shape[4]:2], sums[:, :, 1::2])
        # Clamp in the integer domain before converting to double for ties-to-even rounding.
        valid = peak > 0
        mul = np.rint(np.where(valid, a, 0)).astype(np.int64)
        offset = np.rint(np.where(valid, b, 0)).astype(np.int64)
        output = (pooled.astype(np.int64) * mul + offset).clip(0, 255 << 28)
        values = np.rint(output / 2**28).astype(np.float32)
    return values.reshape(len(inputs), -1), scale.ravel()


def _reconstruct(features, logits, prior, amount):
    """Rank shared groups by the top-two margin, then fit a sample-space ridge update."""
    order = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    first, second = order.T
    rows = np.arange(len(features))
    weight = 1 + 2 / (1 + logits[rows, first] - logits[rows, second])
    vote = (features - features.mean(0)) * (prior[first] - prior[second])
    groups = vote.reshape(len(vote), -1, 8).sum(2)
    score = weight @ (groups ** 2)
    if not np.isfinite(score).all() or not score.max() > 0:
        raise ConversionError("Calibration inputs do not distinguish classifier groups")
    selected = np.argsort(-score, kind="stable")[:len(score) - math.floor(amount * len(score))]
    keep = (np.sort(selected)[:, None] * 8 + np.arange(8)).ravel()

    xm = np.average(features, axis=0, weights=weight)
    ym = np.average(logits, axis=0, weights=weight)
    full = (features - xm) * np.sqrt(weight[:, None])
    damping = 0.05 * np.square(full).sum() / full.shape[1]
    x = full[:, keep]
    error = (logits - ym) * np.sqrt(weight[:, None]) - x @ prior[:, keep].T
    gram = x @ x.T
    gram.flat[:: len(gram) + 1] += damping
    fitted = np.zeros_like(prior)
    fitted[:, keep] = prior[:, keep] + np.linalg.solve(gram, error).T @ x
    return fitted, ym - fitted @ xm


def project(session, state, amount, data_path, max_samples, scale, zero):
    """Use the same row-wise maxabs weight codes as dynamic INT8 deployment."""
    spec = session.spec
    q, _ = quantize_parameters(spec)
    first, last = (q[k + "_weight_q"].astype(np.float64) * q[k + "_weight_scale"][:, None]
                   for k in ("fc1", "fc2"))
    weight = last @ first
    bias = last @ spec.arrays["fc1_bias"] + spec.arrays["fc2_bias"]
    provenance = None
    if amount:
        inputs, provenance = _calibration(session, data_path, max_samples, scale, zero, ridge_head=False)
        n = len(inputs)
        if n < 16 or n * n * weight.shape[1] > MAX_FIT_OPERATIONS:
            raise ConversionError("Shared groups require at least 16 inputs within the offline CPU budget")
        # Bound simultaneous activations independently of the selected sample count.
        peak = max(rows * length for rows, _, _, length, _ in spec.dimensions["conv_shapes"])
        batch = min(16, (1 << 20) // peak)
        if not batch:
            raise ConversionError("Classifier calibration exceeds the activation memory budget")
        batches = [_pool(inputs[i:i + batch], spec, q, float(scale), zero) for i in range(0, n, batch)]
        pooled, steps = [np.concatenate(items) for items in zip(*batches)]
        target = _teacher(pooled, steps, q, spec.arrays)
        if not np.isfinite(target).all():
            raise ConversionError("Classifier calibration produced non-finite scores")
        try:
            weight, bias = _reconstruct(pooled.astype(np.float64) * steps[:, None],
                                        target.astype(np.float64), weight, amount)
        except np.linalg.LinAlgError as error:
            raise ConversionError("Unstable classifier fit. Check calibration inputs") from error
    if not all(np.isfinite(a).all() and np.max(np.abs(a)) <= np.finfo(np.float32).max for a in (weight, bias)):
        raise ConversionError("Classifier projection exceeds finite float32 range")

    # Retain a standard PyTorch state_dict. Only dynamic INT8 may bypass this exact identity.
    classes, width = weight.shape
    state["fc1.weight"] = torch.tensor(weight, dtype=torch.float32)
    state["fc1.bias"] = torch.tensor(bias, dtype=torch.float32)
    state["fc2.weight"] = torch.eye(classes, dtype=torch.float32)
    state["fc2.bias"] = torch.zeros(classes, dtype=torch.float32)
    removed = 8 * math.floor(amount * (width // 8))
    units = {"features": {"kept": width - removed, "removed": removed}}
    return units, {"criterion": "Quantized projection with shared top-two margin groups",
                   "calibration": provenance, "projected_classes": classes, "group_width": 8}
