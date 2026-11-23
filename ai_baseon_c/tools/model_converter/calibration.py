"""Layerwise static activation PTQ for the supported Conv/ReLU/Pool CNN graph."""

import hashlib
from pathlib import Path
import zipfile

import numpy as np

from .schema import ConversionError


Q28 = 1 << 28
HALF_INT64 = ((1 << 63) - 1) // 2


def _read_frames(path, spec, limit, with_teacher=False, balanced=False):
    # Use the same bounded, pickle-free format checks and CHW layout as Studio validation.
    from model_studio.validation import (MAX_SAMPLES, _evaluation_plan, _manifest_data,
                                          _numpy_data)

    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_SAMPLES:
        raise ConversionError(f"calibration_samples must be an integer in [1, {MAX_SAMPLES}]")
    if not path:
        raise ConversionError("Static activation calibration requires representative training data")
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "manifest.csv"
    if not path.is_file():
        raise ConversionError(f"Calibration data file does not exist: {path}")
    plan = _evaluation_plan(spec)
    # Each convolution is evaluated twice, to observe ranges and propagate quantized output.
    plan["estimated_macs_per_sample"] *= 3 if with_teacher else 2
    readers = {".npy": _numpy_data, ".npz": _numpy_data, ".csv": _manifest_data}
    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise ConversionError("Calibration requires .npy, .npz or a feat_bin manifest.csv")
    try:
        inputs, labels = reader(path, spec, limit, plan, balanced=balanced)
    except ConversionError:
        raise
    except (OSError, ValueError, TypeError, EOFError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        raise ConversionError(f"Cannot read calibration data: {error}") from error
    largest = max(outputs * pooled for outputs, _, _, _, pooled in spec.dimensions["conv_shapes"])
    peak_storage = (inputs.nbytes + len(inputs) * max(2 * largest, spec.dimensions["input_elements"])
                    + plan["estimated_working_bytes_per_sample"])
    if peak_storage > plan["working_bytes_limit"]:
        raise ConversionError("Calibration activation storage exceeds CPU budget; reduce calibration_samples")
    return inputs, labels, path.suffix.lower()


def _pool_sums(frame, weights, zero_point):
    windows = np.lib.stride_tricks.sliding_window_view(frame.astype(np.int32) - zero_point,
                                                       weights.shape[-1], axis=-1)
    sums = np.einsum("cwk,ock->ow", windows, weights, dtype=np.int32)
    width = sums.shape[1] // 2
    return np.maximum(sums[:, :2 * width:2], sums[:, 1:2 * width:2])


def global_avgpool_u8(frames):
    """Match the C kernel in affine code space, including exact half-way cases."""
    width = frames.shape[-1]
    whole, remainder = np.divmod(frames.sum(axis=-1, dtype=np.uint64, keepdims=True), width)
    round_up = (remainder > width - remainder) | ((remainder == width - remainder) & (whole % 2 == 1))
    return (whole + round_up).astype(np.uint8)


def eca_u8(frame, kernel, scale, zero_point):
    """Gate one [C,T] frame in its original affine code space, matching the C kernel."""
    channels, width = frame.shape
    centered_sum = frame.sum(axis=1, dtype=np.int64) - zero_point * width
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        try:
            means = (centered_sum.astype(np.float32) / np.float32(width)) * np.float32(scale)
            padded = np.pad(means, len(kernel) // 2)
            logits = np.zeros(channels, dtype=np.float32)
            for tap, weight in enumerate(kernel):
                logits += padded[tap:tap + channels] * weight
            exp_neg_abs = np.exp(-np.abs(logits))
            denominator = np.float32(1.0) + exp_neg_abs
            gains = np.where(logits < 0, exp_neg_abs / denominator, np.float32(1.0) / denominator)
            centered = frame.astype(np.float32) - zero_point
            return (np.rint(centered * gains[:, None]) + zero_point).clip(0, 255).astype(np.uint8)
        except FloatingPointError as error:
            raise ConversionError("ECA calibration exceeds the float32 activation range") from error


def _requant(sums, coefficients):
    fixed = sums.astype(np.int64) * coefficients[:, 0, None] + coefficients[:, 1, None]
    bounded = np.clip(fixed, 0, 255 * Q28)
    whole, remainder = np.divmod(bounded, Q28)
    return (whole + ((remainder > Q28 // 2) |
                     ((remainder == Q28 // 2) & ((whole & 1) != 0)))).astype(np.uint8)


def _fixed_rows(multipliers, biases, out_scale, out_zp, columns, layer):
    result = []
    limit = HALF_INT64 // (columns * 32640)
    for multiplier, bias in zip(multipliers, biases):
        a = round(float(multiplier) / float(out_scale) * Q28)
        b = round(float(bias) / float(out_scale) * Q28) + out_zp * Q28
        if not 0 <= a <= limit or abs(b) > HALF_INT64:
            raise ConversionError(f"{layer}: Q28 coefficients exceed the safe int64 MAC bound. "
                                  "Use more representative data or dynamic activation quantization")
        result.append((a, b))
    return np.asarray(result, dtype=np.int64)


def _mse_range(samples, minimum, maximum):
    """Search signed endpoint pairs including the observed min/max, keeping real zero."""
    sample = np.asarray(samples, dtype=np.float64).ravel()
    best = (float("inf"), minimum, maximum)
    ratios = (1.0, 0.98, 0.96, 0.92, 0.88, 0.82, 0.75)
    for low_ratio in ratios if minimum < 0 else (1.0,):
        for high_ratio in ratios if maximum > 0 else (1.0,):
            low, high = minimum * low_ratio, maximum * high_ratio
            step = max((high - low) / 255, 1e-9)
            zp = np.clip(np.rint(-low / step), 0, 255)
            reconstruction = (np.clip(np.rint(sample / step) + zp, 0, 255) - zp) * step
            loss = np.mean(np.square(reconstruction - sample))
            if loss < best[0]:
                best = (loss, low, high)
    return best[1], best[2]


def _balanced_offsets(logits, labels):
    """Fit bounded classification intercepts using class-balanced log loss on calibration data."""
    logits = np.asarray(logits, dtype=np.float64)
    count, classes = logits.shape
    weights = 1.0 / (classes * np.bincount(labels, minlength=classes)[labels])
    top = np.partition(logits, -2, axis=1)[:, -2:]
    # Limit the intercept to a small fraction of a typical winning margin. The
    # fraction is fixed for every model, not selected from evaluation labels.
    bound = float(np.median(np.abs(top[:, 1] - top[:, 0])) * 0.05)
    if bound == 0:
        return np.zeros(classes, dtype=np.float32), bound
    offsets = np.zeros(classes)
    for _ in range(48):
        shifted = logits + offsets[None, :]
        probabilities = np.exp(shifted - shifted.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities[np.arange(count), labels] -= 1.0
        gradient = weights @ probabilities
        # The softmax cross-entropy Hessian has operator norm <= 1/2.
        update = np.clip(offsets - 2.0 * gradient, -bound, bound)
        if np.max(np.abs(update - offsets)) < 1e-7:
            break
        offsets = update
    return offsets.astype(np.float32), bound


def _dynamic_teacher(frame, spec, quantized, scale, zp):
    """Dynamic CNN arithmetic used to measure a static classifier's margin error."""
    frame = frame.astype(np.int32)
    for layer in ("conv0", "conv1", "conv2"):
        weight = quantized[layer + "_weight_q"]
        windows = np.lib.stride_tricks.sliding_window_view(frame - zp, weight.shape[-1], axis=-1)
        sums = np.einsum("cwk,ock->ow", windows, weight, dtype=np.int32)
        coeff = quantized[layer + "_weight_scale"] * scale
        bias = spec.arrays[layer + "_bias"]
        maximum = (sums.max(axis=1).astype(np.float32) * coeff + bias).max()
        scale = max(np.float32(1e-9), maximum / np.float32(255))
        zp = 0
        width = sums.shape[1] // 2 * 2
        sums = np.maximum(sums[:, :width:2], sums[:, 1:width:2])
        if maximum <= 0:
            frame = np.zeros_like(sums, dtype=np.int32)
            continue
        a = coeff.astype(np.float64) / float(scale) * Q28
        b = bias.astype(np.float64) / float(scale) * Q28
        bound = weight[0].size * 32640
        fixed = abs(a) * bound + abs(b) + bound + 1 < 9e18
        frame = np.empty_like(sums, dtype=np.int32)
        if fixed.any():
            rows = np.rint(np.stack((a[fixed], b[fixed]), axis=1)).astype(np.int64)
            frame[fixed] = _requant(sums[fixed], rows)
        if not fixed.all():
            real = sums[~fixed].astype(np.float32) * coeff[~fixed, None] + bias[~fixed, None]
            frame[~fixed] = np.clip(np.rint(real / scale), 0, 255)
    if spec.dimensions.get("eca_kernel_size"):
        frame = eca_u8(frame, spec.arrays["eca_weight"], scale, zp)
    if spec.schema == "cnn_voice_gap_v1":
        frame = global_avgpool_u8(frame.astype(np.uint8))
    for layer in ("fc1", "fc2"):
        sums = quantized[layer + "_weight_q"].astype(np.int32) @ (frame.ravel().astype(np.int32) - zp)
        value = (sums.astype(np.float32) * (scale * quantized[layer + "_weight_scale"])
                 + spec.arrays[layer + "_bias"])
        if not np.isfinite(value).all():
            raise ConversionError("Nonfinite dynamic reference output during calibration")
        if layer == "fc2":
            return value
        low, high = value.min(), value.max()
        if high - low < np.float32(255) * np.float32(1e-9):
            mag = max(abs(low), abs(high))
            scale = mag / np.float32(128) if mag > 1e-9 else np.float32(1e-9)
            zp = 255 if low < 0 else 0
        else:
            low, high = min(low, np.float32(0)), max(high, np.float32(0))
            scale = max((high - low) / np.float32(255), np.float32(1e-9))
            zp = int(np.clip(np.rint(-low / scale), 0, 255))
        frame = np.clip(np.rint(value / scale) + zp, 0, 255).astype(np.int32)


def _recall_guard(teacher, student, labels, protected):
    others = np.setdiff1d(np.arange(student.shape[1]), protected)
    predictions = teacher.argmax(1)
    corrections, correct_counts = [], []
    for target in protected:
        selected = (labels == target) & (predictions == target)
        if selected.sum() < 4:
            raise ConversionError(f"Protected class {target} needs four correctly predicted dynamic calibration examples")
        a, b = teacher[selected], student[selected]
        loss = (a[:, target] - a[:, others].max(1)) - (b[:, target] - b[:, others].max(1))
        corrections.append(max(0.0, float(np.quantile(loss, 0.99, method="higher"))))
        correct_counts.append(int(selected.sum()))
    return {"classes": list(protected), "dynamic_correct_samples": correct_counts, "percentile": 99,
            "per_class_margin_shortfall": corrections, "common_positive_offset": max(corrections)}


def calibrate_cnn(spec, quantized, data_path, max_samples, scale, zero_point, method="minmax",
                  protected_classes=None):
    if method not in ("minmax", "balanced"):
        raise ConversionError("calibration_method must be minmax or balanced")
    classes = spec.dimensions["num_classes"]
    if protected_classes is None:
        protected_classes = ()
    if (not isinstance(protected_classes, (list, tuple)) or
            any(type(i) is not int or not 0 <= i < classes for i in protected_classes) or
            len(protected_classes) != len(set(protected_classes)) or len(protected_classes) >= classes or
            (protected_classes and method != "balanced")):
        raise ConversionError("Protected classes require balanced calibration and unique valid output IDs, excluding at least one class")
    inputs, labels, suffix = _read_frames(data_path, spec, max_samples, bool(protected_classes),
                                         balanced=method == "balanced")
    source_dtype = str(inputs.dtype)
    clipped = 0
    if inputs.dtype == np.uint8:
        features = inputs
    else:
        features = np.empty(inputs.shape, np.uint8)
        for index, frame in enumerate(inputs):
            with np.errstate(over="ignore"):
                normalized = frame / scale
            clipped += int(np.count_nonzero((normalized < -zero_point) | (normalized > 255 - zero_point)))
            features[index] = np.rint(np.clip(normalized, -zero_point, 255 - zero_point)) + zero_point
        if clipped == inputs.size:
            raise ConversionError("All calibration inputs clip at the configured input scale/zero point")
    counts = None if labels is None else np.bincount(labels, minlength=spec.dimensions["num_classes"]).tolist()
    if method == "balanced" and (counts is None or len(counts) < 2 or min(counts) < 4):
        raise ConversionError("Balanced calibration requires at least four labeled training examples of every class")
    warnings = []
    if np.min(features) == np.max(features):
        warnings.append("Every selected input has the same uint8 value. Calibration cannot establish "
                        "input diversity; include representative nonconstant training features.")
    if counts is not None and 0 in counts:
        warnings.append("Selected calibration labels omit one or more output classes.")
    if clipped:
        warnings.append("Some float inputs exceed the configured input range and were clipped before calibration.")
    report = {"policy": "static", "samples": len(features), "selection": "first rows in file order",
              "format": suffix, "source_dtype": source_dtype,
              "input_u8_sha256": hashlib.sha256(memoryview(features).cast("B")).hexdigest(),
              "input_clipped_elements": clipped, "input_elements": int(features.size),
              "label_counts": counts, "warnings": warnings,
              "layers": {}, "fractional_bits": 28, "rounding": "nearest, ties to even in output code space",
              "ood_behavior": "Fixed ranges saturate to [0,255]; evaluate on independent held-out data."}
    report["method"] = method
    if method == "balanced":
        report["selection"] = "balanced per-class sample budgets, spread over rows of each class in file order"
    teacher = None
    if protected_classes:
        if len(features) * classes * 64 > 128 * 1024 * 1024:
            raise ConversionError("Protected-class calibration output exceeds CPU budget; reduce calibration_samples")
        teacher = np.stack([_dynamic_teacher(frame, spec, quantized, scale, zero_point) for frame in features])
    del inputs
    tables = {}
    for layer in ("conv0", "conv1", "conv2", "fc1"):
        conv = layer.startswith("conv")
        if layer == "fc1":
            if spec.dimensions.get("eca_kernel_size"):
                for index, frame in enumerate(features):
                    features[index] = eca_u8(frame, spec.arrays["eca_weight"], scale, zero_point)
            if spec.schema == "cnn_voice_gap_v1":
                features = global_avgpool_u8(features)
        weights = quantized[layer + "_weight_q"].astype(np.int32)
        multipliers = quantized[layer + "_weight_scale"] * scale
        if not np.all(np.isfinite(multipliers)) or np.any(multipliers <= 0):
            raise ConversionError(f"{layer}: invalid float32 input/weight scale product")
        biases = spec.arrays[layer + "_bias"]
        minimum, maximum = 0.0, 0.0
        # Limit the search sample independently of input storage, including when
        # the supplied rows are class-ordered. Equal samples per class prevent
        # long recordings of a frequent class from dominating the MSE fit.
        sampled = []
        selected = {}
        if method == "balanced":
            per_class = max(1, 65536 // len(counts))
            for label in range(len(counts)):
                rows = np.flatnonzero(labels == label)
                num_rows = min(len(rows), per_class)
                for index in rows[np.linspace(0, len(rows) - 1, num_rows, dtype=int)]:
                    selected[index] = max(1, per_class // num_rows)
        for index, frame in enumerate(features):
            if conv:
                sums = _pool_sums(frame, weights, zero_point)
                real = sums * multipliers[:, None] + biases[:, None]
            else:
                sums = weights @ frame.reshape(-1).astype(np.int32)
                real = sums * multipliers + biases
                minimum = min(minimum, float(real.min()))
            maximum = max(maximum, float(real.max()))
            if index in selected:
                flat = real.ravel()
                points = np.linspace(0, flat.size - 1, selected[index], dtype=int)
                sampled.append(np.maximum(flat[points], 0) if conv else flat[points])
        observed = (minimum, maximum)
        if sampled:
            minimum, maximum = _mse_range(np.concatenate(sampled), minimum, maximum)
        out_scale = np.float32(max((maximum - minimum) / 255, 1e-9))
        if maximum == minimum:
            warnings.append(f"{layer}: all observed outputs were zero; verify this range on independent data.")
        if not np.isfinite(out_scale):
            raise ConversionError(f"{layer}: calibrated scale exceeds float32 limits")
        out_zp = int(np.clip(np.rint(-minimum / float(out_scale)), 0, 255))
        coefficients = _fixed_rows(multipliers, biases, out_scale, out_zp, weights[0].size, layer)
        tables[layer] = coefficients
        report["layers"][layer] = {"minimum_including_zero": minimum, "maximum_including_zero": maximum,
                                   "scale": float(out_scale), "zero_point": out_zp,
                                   "covered_min": -out_zp * float(out_scale),
                                   "covered_max": (255 - out_zp) * float(out_scale)}
        if sampled:
            report["layers"][layer].update(observed_min=observed[0], observed_max=observed[1],
                                           mse_probe_elements=sum(len(s) for s in sampled))
        if conv:
            output_shape = (len(features), weights.shape[0], sums.shape[1])
            next_features = np.empty(output_shape, dtype=np.uint8)
            for index, frame in enumerate(features):
                next_features[index] = _requant(_pool_sums(frame, weights, zero_point), coefficients)
            features = next_features
        elif method == "balanced":
            output_weights = quantized["fc2_weight_q"].astype(np.int32)
            output_scale = quantized["fc2_weight_scale"] * out_scale
            class_count = len(counts)
            if len(features) * class_count * 64 > 128 * 1024 * 1024:
                raise ConversionError("Balanced calibration output exceeds CPU budget; reduce calibration_samples")
            logits = np.empty((len(features), class_count), np.float32)
            for index, frame in enumerate(features):
                sums = weights @ (frame.reshape(-1).astype(np.int32) - zero_point)
                hidden = _requant(sums[:, None], coefficients).ravel().astype(np.int32) - out_zp
                logits[index] = (output_weights @ hidden).astype(np.float32) * output_scale + spec.arrays["fc2_bias"]
            if not np.isfinite(logits).all():
                raise ConversionError("Nonfinite calibration logits")
            offsets, bound = _balanced_offsets(logits, labels)
            if teacher is not None:
                guard = _recall_guard(teacher, logits + offsets, labels, protected_classes)
                offsets[list(protected_classes)] += np.float32(guard["common_positive_offset"])
                report["protected_calibration"] = guard
            report["classifier_bias_adjustment"] = {"offsets": offsets.tolist(), "class_balancing_bound": bound,
                "objective": "class-balanced cross entropy on labeled calibration rows",
                "pre_fit_correct": int(np.count_nonzero(logits.argmax(1) == labels)),
                "post_fit_correct": int(np.count_nonzero((logits + offsets).argmax(1) == labels))}
        scale, zero_point = out_scale, out_zp
    return report, tables
