"""Bind a training-fitted static CNN output layer to its exact calibrated input graph."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .quantization import quantize_rows
from .schema import ConversionError


_LEGACY_FORMAT = "ai4c_static_head_v1"
_QUANTIZED_FORMAT = "ai4c_static_head_v2"
_MAX_BYTES = 64 * 1024 * 1024


def _array_digest(metadata, arrays):
    digest = hashlib.sha256()

    def add(value):
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)

    add(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    for key in sorted(arrays):
        values = np.asarray(arrays[key])
        canonical = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
        add(key.encode())
        add(canonical.dtype.str.encode())
        add(json.dumps(canonical.shape).encode())
        add(memoryview(canonical).cast("B"))
    return digest.hexdigest()


def _binding(spec, checkpoint_sha256, calibration, tables, quantized, input_scale, input_zero_point):
    if not isinstance(checkpoint_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256):
        raise ConversionError("A static head profile requires an unchanged source checkpoint SHA-256")
    if spec.architecture != "cnn" or calibration.get("method") != "balanced":
        raise ConversionError("A fitted static head requires a balanced static CNN calibration")
    graph = {"architecture": spec.architecture, "schema": spec.schema, "dimensions": spec.dimensions}
    activation = {"scale": float(input_scale), "zero_point": int(input_zero_point),
                  "layers": calibration["layers"], "baseline_offsets": calibration["classifier_bias_adjustment"]["offsets"]}
    return {"format": _LEGACY_FORMAT, "checkpoint_sha256": checkpoint_sha256,
            "graph_sha256": _array_digest(graph, spec.arrays),
            "activation_sha256": _array_digest(activation, {**quantized, **tables}),
            "input_u8_sha256": calibration["input_u8_sha256"]}


def _real_array(value, shape, name):
    try:
        array = np.asarray(value)
        if array.shape != shape or array.dtype.kind not in "fiu":
            raise ValueError("wrong shape or dtype")
        # NumPy promotes a mixed JSON list such as [true, 2.0] to floating point.
        if isinstance(value, (list, tuple)):
            rows = value if len(shape) == 2 else (value,)
            if any(isinstance(item, (bool, np.bool_)) for row in rows for item in row):
                raise ValueError("boolean is not a numeric coefficient")
        with np.errstate(over="raise", invalid="raise"):
            result = array.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite")
        return result
    except (ValueError, TypeError, RuntimeError, OverflowError, FloatingPointError) as error:
        raise ConversionError(f"Static head {name} must contain finite float32 values of shape {shape}") from error


def make_static_head_profile(spec, checkpoint_sha256, calibration, tables, quantized, input_scale,
                             input_zero_point, weight, bias, *, weight_scaling="maxabs",
                             mse_min_ratio=0.5, mse_steps=101):
    """Bind the fitted classifier to its deployed weights, preserving existing maxabs profiles."""
    result = _binding(spec, checkpoint_sha256, calibration, tables, quantized, input_scale, input_zero_point)
    weight = _real_array(weight, spec.arrays["fc2_weight"].shape, "weight")
    if weight_scaling != "maxabs":
        codes, scales, _, _ = quantize_rows(weight, weight_scaling, mse_min_ratio, mse_steps)
        result.update(format=_QUANTIZED_FORMAT, head_quantization_sha256=_head_digest(codes, scales))
    result["weight"] = weight.tolist()
    result["bias"] = _real_array(bias, spec.arrays["fc2_bias"].shape, "bias").tolist()
    return result


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ConversionError("Duplicate keys in static head profile")
    return result


def _head_digest(codes, scales):
    return _array_digest({}, {"codes": codes, "scales": scales})


def resolve_static_head(path, spec, checkpoint_sha256, calibration, tables, quantized,
                        input_scale, input_zero_point, weight_scaling, mse_min_ratio, mse_steps):
    expected = _binding(spec, checkpoint_sha256, calibration, tables, quantized, input_scale, input_zero_point)
    elements = spec.arrays["fc2_weight"].size + spec.arrays["fc2_bias"].size
    budget = min(_MAX_BYTES, 32768 + 96 * elements)
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(budget + 1)
        if len(raw) > budget:
            raise ConversionError("Static head profile exceeds the JSON size budget for this output shape")
        profile = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_keys)
    except (ValueError, OSError, TypeError, RecursionError) as error:
        if isinstance(error, ConversionError):
            raise
        raise ConversionError(f"Cannot read static head profile: {error}") from error
    if not isinstance(profile, dict):
        raise ConversionError("Static head profile must be a JSON object")
    bound_codes = profile.get("format") == _QUANTIZED_FORMAT
    keys = set(expected) | {"weight", "bias"}
    if bound_codes:
        keys.add("head_quantization_sha256")
        expected["format"] = _QUANTIZED_FORMAT
    if set(profile) != keys:
        raise ConversionError("Static head profile requires exact schema and binding keys")
    for key, value in expected.items():
        if type(profile[key]) is not str or profile[key] != value:
            raise ConversionError(f"Static head profile {key} does not match this calibration/export")
    weight = _real_array(profile["weight"], spec.arrays["fc2_weight"].shape, "weight")
    bias = _real_array(profile["bias"], spec.arrays["fc2_bias"].shape, "bias")
    codes, scales, _, error = quantize_rows(weight, weight_scaling, mse_min_ratio, mse_steps)
    if bound_codes:
        expected["head_quantization_sha256"] = _head_digest(codes, scales)
        if profile["head_quantization_sha256"] != expected["head_quantization_sha256"]:
            raise ConversionError("Fitted classifier codes or scales differ from the profile's weight quantization")
    elif weight_scaling != "maxabs" and error["improved_rows"]:
        # Historical profiles recorded the graph before fitting. Its original FC2 may
        # quantize identically even when MSE changes the newly fitted output layer.
        raise ConversionError("Legacy static head cannot verify changed MSE classifier weights. "
                              "Use maxabs or regenerate the profile with the fitted MSE settings.")
    head = calibration["layers"]["fc1"]
    # Bound dequantization and addition for every possible affine hidden code.
    try:
        with np.errstate(over="raise", invalid="raise"):
            multiplier = scales * np.float32(head["scale"])
            bound = np.abs(codes.astype(np.int64)).sum(axis=1) * max(head["zero_point"], 255 - head["zero_point"])
            largest = bound.astype(np.float32) * multiplier + np.abs(bias)
            delta = bias - spec.arrays["fc2_bias"]
    except FloatingPointError as cause:
        raise ConversionError("Static head profile can overflow float32 classification") from cause
    if not np.isfinite(largest).all() or not np.isfinite(delta).all():
        raise ConversionError("Static head profile exceeds finite output bounds")
    calibration["static_head_profile"] = {**expected, "file_sha256": hashlib.sha256(raw).hexdigest(),
        "quantized_shape": list(codes.shape), "bias_semantics": "absolute fitted FP32 output bias",
        "weight_error_reference": "profile output weights before per-row quantization",
        "baseline_classifier_bias_adjustment": calibration["classifier_bias_adjustment"]}
    calibration["classifier_bias_adjustment"] = {
        "offsets": delta.tolist(), "absolute_bias": bias.tolist(), "objective": "training-fitted static head profile"}
    return codes, scales, bias, error
