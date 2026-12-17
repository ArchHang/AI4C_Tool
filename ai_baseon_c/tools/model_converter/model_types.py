"""Shared graph data types, tensor checks and checkpoint primitives without frontend imports."""

from dataclasses import dataclass

import numpy as np
import torch

from .quantization import fold_batch_norm


CNN_FEATURE_SCHEMAS = ("cnn_voice_features_v1", "cnn_voice_rep_features_v1")
CNN_REP_SCHEMAS = ("cnn_voice_rep_v1", "cnn_voice_rep_features_v1")
GRAPH_INT8_POINTWISE = frozenset(("abs", "silu"))
RECURRENT_GATES = {"rnn": 1, "gru": 3, "lstm": 4}
RECURRENT_CELLS = frozenset(RECURRENT_GATES)
GRAPH_QUANTIZABLE_OPS = (frozenset(("conv1d", "conv2d", "linear"))
                         | RECURRENT_CELLS | GRAPH_INT8_POINTWISE)


class ConversionError(ValueError):
    """An unsupported or inconsistent checkpoint, with an actionable diagnostic."""


@dataclass
class ModelSpec:
    architecture: str
    schema: str
    dimensions: dict
    arrays: dict
    metadata: dict


def depthwise_indices(spec):
    """Identify one input channel per group, including channel multipliers."""
    if spec.architecture != "graph":
        return frozenset()
    return frozenset(i for i, node in enumerate(spec.metadata["nodes"])
                     if node["op"] in ("conv1d", "conv2d") and node["attrs"]["groups"] > 1
                     and spec.arrays[node["params"]["weight"]].shape[1] == 1)


def depthwise_default(spec, precision: str, fp32_depthwise: bool, requested: bool | None) -> bool:
    """Use channel scales unless the caller explicitly chooses another mode."""
    if requested is not None:
        return requested
    return (spec is not None and precision != "fp32" and not fp32_depthwise
            and bool(depthwise_indices(spec)))


def supports_int16(spec):
    """Only offer wide codes when the graph contains a quantizable projection."""
    return (spec is not None and spec.architecture == "graph"
            and any(n["op"] in GRAPH_QUANTIZABLE_OPS - GRAPH_INT8_POINTWISE
                    for n in spec.metadata["nodes"]))


def can_keep_depthwise_fp32(spec, selected, precision="int8"):
    """Retain at least one quantized node outside the selected depthwise layers."""
    targets = GRAPH_QUANTIZABLE_OPS
    if precision == "int16":
        targets = targets - GRAPH_INT8_POINTWISE
    return bool(selected) and any(i not in selected and node["op"] in targets
                                  for i, node in enumerate(spec.metadata["nodes"]))


def validate_portable_storage(spec):
    """Reject graphs that cannot satisfy the runtime's 32-bit object-size guards.

    Every export has a float-input entry point, including int8 exports. Checking
    workspace members alone misses an oversized input whose hidden workspace is
    small. The recurrent runtime also bounds its matrices in float element units.
    """
    float_limit = 0x7fffffff // np.dtype(np.float32).itemsize
    dimensions = spec.dimensions
    counts = {"float input": dimensions["input_elements"],
              "logits": dimensions["num_classes"]}
    if spec.architecture == "cnn":
        for index, (outputs, inputs, kernel, width, pooled) in enumerate(dimensions["conv_shapes"]):
            counts[f"conv{index} output"] = outputs * width
            counts[f"conv{index} weights"] = outputs * inputs * kernel
    else:
        hidden, inputs = dimensions["hidden_size"], dimensions["input_size"]
        gates = 4 if spec.architecture == "lstm" else 1
        counts.update(hidden_sequence=hidden * dimensions["seq_length"],
                      input_weights=gates * hidden * inputs,
                      recurrent_weights=gates * hidden * hidden,
                      output_weights=hidden * dimensions["num_classes"])
        if spec.architecture == "lstm":
            counts["LSTM work"] = 6 * hidden
    counts.update((name, array.size) for name, array in spec.arrays.items())
    for name, count in counts.items():
        if count <= 0 or count > float_limit:
            raise ConversionError(f"{name} requires {count} elements; portable 32-bit runtime "
                                  f"supports at most {float_limit} float elements per object")


def tensor_array(state, key, shape=None):
    if key not in state:
        raise ConversionError(f"Missing tensor: {key}")
    value = state[key]
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise ConversionError(f"Tensor {key} must be floating point")
    if value.layout != torch.strided or value.device.type == "meta":
        raise ConversionError(f"Tensor {key} must contain dense, materialized strided values")
    try:
        array = value.detach().cpu().to(dtype=torch.float32).resolve_conj().resolve_neg().numpy().copy()
    except (RuntimeError, TypeError, ValueError) as error:
        raise ConversionError(f"Tensor {key} cannot be represented as a float32 array: {error}") from error
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ConversionError(f"Tensor {key} is empty or contains NaN/Inf")
    if shape is not None and array.shape != tuple(shape):
        raise ConversionError(f"Tensor {key}: expected shape {tuple(shape)}, got {array.shape}")
    return array


def positive_dimension(value, name, maximum=32896):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or not 0 < value <= maximum:
        raise ConversionError(f"{name} must be an integer in [1, {maximum}]")
    return int(value)


def require_keys(state, required, optional=()):
    missing = set(required) - set(state)
    extra = set(state) - set(required) - set(optional)
    if missing or extra:
        raise ConversionError(f"Unsupported state_dict keys: missing={sorted(missing)}, "
                              f"extra={sorted(extra)}; stacked/bidirectional/custom graphs "
                              "require a separate supported schema")


def fold_cnn_branch(state, conv, bn, weight, epsilon):
    """Read and fold one valid Conv1d/BatchNorm1d branch in FP32."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            stored_epsilon = np.float32(float(epsilon))
    except (TypeError, ValueError, OverflowError, FloatingPointError) as error:
        raise ConversionError("BatchNorm epsilon must be a finite positive float32 value") from error
    if isinstance(epsilon, (bool, np.bool_)) or not np.isfinite(stored_epsilon) or stored_epsilon <= 0:
        raise ConversionError("BatchNorm epsilon must be a finite positive float32 value")
    outputs = weight.shape[0]
    bias = (tensor_array(state, conv + ".bias", (outputs,)) if conv + ".bias" in state
            else np.zeros(outputs, np.float32))
    gamma, beta, mean, variance = (tensor_array(state, bn + "." + key, (outputs,))
                                   for key in ("weight", "bias", "running_mean", "running_var"))
    if np.any(variance < 0):
        raise ConversionError("BatchNorm running variance must be nonnegative")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            folded, offset = fold_batch_norm(weight, bias, gamma, beta, mean, variance, stored_epsilon)
    except FloatingPointError as error:
        raise ConversionError("BatchNorm folding overflowed or produced invalid float32 arithmetic") from error
    if not (np.isfinite(folded).all() and np.isfinite(offset).all()):
        raise ConversionError("BatchNorm folding overflowed float32")
    return folded, offset


def store_folded_branch(state, conv, bn, folded, bias):
    """Represent a folded convolution in a regular checkpoint; use BN epsilon=1."""
    state[conv + ".weight"] = torch.from_numpy(folded)
    state[conv + ".bias"] = torch.from_numpy(bias)
    # gamma=1, beta=mean=variance=0: the eval BN is exactly identity at epsilon=1.
    for name in ("weight", "bias", "running_mean", "running_var"):
        state[bn + "." + name] = torch.full((folded.shape[0],), float(name == "weight"), dtype=torch.float32)


def validate_precision(spec: ModelSpec, precision: str) -> None:
    """Reject unsupported precision/model pairs before allocating or writing files."""
    if precision not in ("fp32", "int8", "int16", "both"):
        raise ConversionError("precision must be int8, int16, fp32 or both")
    if precision == "int16" and (spec is None or spec.architecture != "graph"):
        raise ConversionError("INT16 requires a torch_graph_v1 checkpoint. Use prepare_graph.py first.")
