"""Independent ordered binary32 admission for the supported FP32 graph contracts.

This module imports NumPy and the independent activation recipe only. It never
loads or calls a C neural implementation. CNN equations evaluate converter-folded
weights and biases, so exact agreement does not imply unfused PyTorch bit identity.
The optional admission keeps the original PyTorch discrepancy visible and requires
all supplied frames to match the ordered equations bit for bit.
"""

import numpy as np

from model_converter.schema import ConversionError
from .activation_reference import CONTRACT, hyperbolic_tangent, logistic


ATOL = RTOL = 2e-5


def _inputs(spec, values):
    values = np.asarray(values)
    dimensions = spec.dimensions
    shape = ((dimensions["input_channels"], dimensions["input_length"])
             if spec.architecture == "cnn" else
             (dimensions["seq_length"], dimensions["input_size"]))
    if (values.dtype != np.float32 or values.ndim != 3 or not len(values)
            or values.shape[1:] != shape or not np.isfinite(values).all()):
        raise ConversionError("Ordered FP32 reference requires finite binary32 [batch,graph dimensions]")
    return values


def _cnn(arrays, values, *, global_pool=False):
    feature = values
    for layer in range(3):
        weights, bias = arrays[f"conv{layer}_weight"], arrays[f"conv{layer}_bias"]
        width = feature.shape[2] - weights.shape[2] + 1
        output = np.zeros((len(values), len(weights), width), np.float32)
        for channel in range(weights.shape[1]):
            for tap in range(weights.shape[2]):
                output += (weights[None, :, channel, tap, None]
                           * feature[:, None, channel, tap:tap + width])
        output += bias[None, :, None]
        output = np.where(output >= 0, output, output * np.float32(0))
        pairs = output[:, :, :width // 2 * 2].reshape(
            len(values), len(weights), width // 2, 2)
        # C retains the first value on ties, including the sign of zero.
        feature = np.where(pairs[..., 1] > pairs[..., 0], pairs[..., 1], pairs[..., 0])
    if global_pool:
        feature = feature.mean(axis=-1, dtype=np.float64).astype(np.float32)
    feature = feature.reshape(len(values), -1)
    for layer in (1, 2):
        weights, bias = arrays[f"fc{layer}_weight"], arrays[f"fc{layer}_bias"]
        output = np.broadcast_to(bias[None, :], (len(values), len(bias))).copy()
        for column in range(feature.shape[1]):
            output += weights[None, :, column] * feature[:, column, None]
        feature = output
    return feature


def _recurrent(arrays, values, *, lstm):
    count, steps, columns = values.shape
    hidden = arrays["w_hh"].shape[1]
    previous = None
    bias = arrays["bias"] if lstm else arrays["b_ih"] + arrays["b_hh"]
    cell = np.zeros((count, hidden), dtype=np.float32) if lstm else None
    for step in range(steps):
        output = np.broadcast_to(bias[None, :], (count, len(bias))).copy()
        for column in range(columns):
            output += arrays["w_ih"][None, :, column] * values[:, step, column, None]
        if previous is not None:
            for column in range(hidden):
                output += arrays["w_hh"][None, :, column] * previous[:, column, None]
        if lstm:
            incoming, forget, candidate, outgoing = np.split(output, 4, axis=1)
            cell = logistic(forget) * cell + logistic(incoming) * hyperbolic_tangent(candidate)
            previous = logistic(outgoing) * hyperbolic_tangent(cell)
        else:
            previous = hyperbolic_tangent(output)
    output = np.broadcast_to(arrays["out_bias"][None, :],
                             (count, len(arrays["out_bias"]))).copy()
    for column in range(hidden):
        output += arrays["out_weight"][None, :, column] * previous[:, column, None]
    return output


def ordered_fp32_logits(spec, values, *, activation_contract=None, batch_size=64):
    """Evaluate folded-CNN or deterministic recurrent FP32 equations.

    Every scalar accumulator follows channel/tap or ascending column order;
    independent samples/output rows are vectorized without reassociating sums.
    Four C RNN row accumulators and its tail have the same per-row ordering.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ConversionError("Ordered reference batch_size must be an integer in [1,64]")
    if spec.architecture == "cnn" and spec.schema in ("cnn_voice_v1", "cnn_voice_gap_v1"):
        def function(arrays, batch):
            return _cnn(arrays, batch, global_pool=spec.schema == "cnn_voice_gap_v1")
    elif ((spec.architecture, spec.schema) in (("rnn", "rnn_tanh_v1"), ("lstm", "lstm_ifgo_v1"))
          and activation_contract == CONTRACT):
        def function(arrays, batch):
            return _recurrent(arrays, batch, lstm=spec.architecture == "lstm")
    else:
        raise ConversionError("No independent ordered FP32 contract for this graph/activation")
    values = _inputs(spec, values)
    result = np.concatenate([function(spec.arrays, values[start:start + batch_size])
                             for start in range(0, len(values), batch_size)])
    if not np.isfinite(result).all():
        raise ConversionError("Independent ordered FP32 equations produced NaN/Inf")
    return result


def assess_fp32(spec, values, actual, pytorch, *, allow_ordered=False,
                atol=ATOL, rtol=RTOL, activation_contract=None):
    """Require original PyTorch tolerance, or explicitly enabled exact admission.

    An original PyTorch failure stays reported as a failure of that comparison.
    Optional compatibility additionally requires unchanged classifications and
    exact ordered-FP32 output bits on ALL frames, including already-tolerant ones.
    Target-to-host agreement remains a separate check with its existing contract.
    """
    if type(allow_ordered) is not bool:
        raise ConversionError("allow_ordered must be a boolean")
    if (type(atol) not in (int, float) or type(rtol) not in (int, float)
            or atol != ATOL or rtol != RTOL):
        raise ConversionError("Frozen speaker FP32 atol/rtol must remain 2e-5")
    values = _inputs(spec, values)
    actual, pytorch = np.asarray(actual), np.asarray(pytorch)
    expected = (len(values), spec.dimensions["num_classes"])
    if (actual.dtype != np.float32 or pytorch.dtype != np.float32
            or actual.shape != expected or pytorch.shape != expected
            or not np.isfinite(actual).all() or not np.isfinite(pytorch).all()):
        raise ConversionError("FP32 admission requires aligned finite binary32 logits")
    difference = np.abs(actual.astype(np.float64) - pytorch.astype(np.float64))
    # Use the same NumPy predicate as the historical assert_allclose gate;
    # promoting the tolerance expression could change a boundary decision.
    violations = ~np.isclose(actual, pytorch, rtol=RTOL, atol=ATOL, equal_nan=False)
    indices = np.flatnonzero(violations.any(1))
    class_differences = int((actual.argmax(1) != pytorch.argmax(1)).sum())
    report = {"contract": "pytorch_rtol_atol_2e-5", "fp32_atol": ATOL, "fp32_rtol": RTOL,
              "pytorch_tolerance_passed": not bool(len(indices)),
              "pytorch_violating_values": int(violations.sum()),
              "pytorch_violating_frames": int(len(indices)),
              "max_abs_error_to_pytorch": float(difference.max()),
              "max_abs_error_among_pytorch_violations": float(difference[violations].max())
                  if len(indices) else 0.0,
              "class_disagreements_to_pytorch": class_differences,
              "ordered_reference_frames": 0, "ordered_reference_bitwise_equal_values": 0,
              "challenged_frames": []}
    if not len(indices):
        return report
    if not allow_ordered:
        np.testing.assert_allclose(actual, pytorch, rtol=RTOL, atol=ATOL)
    if class_differences:
        raise ConversionError("Ordered compatibility cannot admit a PyTorch classification disagreement")
    ordered = ordered_fp32_logits(spec, values, activation_contract=activation_contract)
    np.testing.assert_array_equal(actual.view(np.uint32), ordered.view(np.uint32))
    report.update(contract="pytorch_or_exact_independent_ordered_fp32_v1",
                  ordered_reference_frames=len(values),
                  ordered_reference_bitwise_equal_values=int(actual.size),
                  ordered_semantics=("converter_folded_cnn_channel_tap_then_bias_dense_bias_first"
                                     if spec.architecture == "cnn" else
                                     f"{spec.architecture}_bias_sum_input_columns_hidden_columns_deterministic_float32_v1"),
                  challenged_frames=[{"seq": int(index),
                                      "max_abs_error_to_pytorch": float(difference[index].max()),
                                      "ordered_fp32_bitwise_equal": True} for index in indices])
    return report
