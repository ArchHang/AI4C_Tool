"""Translate a bounded, self-contained ONNX subset to the existing graph IR."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from .graph_ir import SCHEMA, parse_graph
from .graph_ir_ops import checked_shape, infer_shape
from .model_types import ConversionError

_MAX_BYTES = 64 * 1024**2
_UNARY = {"Identity": "identity", "Relu": "relu", "Tanh": "tanh", "Abs": "abs",
          "Neg": "neg", "Sigmoid": "sigmoid", "HardSwish": "hardswish",
          "Softsign": "softsign", "Mish": "mish"}
_BINARY = {"Add": "add", "Sub": "sub", "Mul": "mul"}


def _shape(port) -> list[int]:
    tensor = port.type.tensor_type
    if tensor.elem_type != 1:
        raise ConversionError("ONNX inputs and outputs must be FLOAT")
    return checked_shape([d.dim_value for d in tensor.shape.dim], f"ONNX {port.name}")


def _axis(axis: int, rank: int) -> int:
    if not -rank <= axis < rank:
        raise ConversionError("Axis out of bounds")
    return axis % rank


def _reshape(shape: list[int], requested: np.ndarray) -> list[int]:
    if requested.ndim != 1 or requested.dtype != np.int64:
        raise ConversionError("Reshape requires an INT64 shape vector")
    result = requested.tolist()
    for i, n in enumerate(result):
        if n == 0:
            if i >= len(shape):
                raise ConversionError("Copied axis is outside the input rank")
            result[i] = shape[i]
    if result.count(-1) == 1:
        result[result.index(-1)] = math.prod(shape) // -math.prod(result)
    return checked_shape(result, "ONNX Reshape")


def _windows(kind: str, shape: list[int], attrs: dict, params: list) -> tuple:
    rank = len(shape) - 2
    if rank not in (1, 2):
        raise ConversionError("Expected 1D or 2D spatial input")
    pad = attrs.get("pads", [0] * (2 * rank))
    if (attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", b"VALID")
            or (attrs.get("auto_pad") == b"VALID" and any(pad))
            or len(pad) != 2 * rank or pad[:rank] != pad[rank:]):
        raise ConversionError("Use explicit symmetric padding")
    geometry = dict(stride=attrs.get("strides", [1] * rank), padding=pad[:rank],
                    dilation=attrs.get("dilations", [1] * rank))
    if kind == "Conv":
        if "kernel_shape" in attrs and attrs["kernel_shape"] != list(params[0].shape[2:]):
            raise ConversionError("kernel_shape disagrees with Conv weights")
        geometry["groups"] = attrs.get("group", 1)
        return f"conv{rank}d", geometry, dict(zip(("weight", "bias"), params))
    if any(attrs.get(name, 0) not in (0, 1) for name in ("ceil_mode", "count_include_pad")):
        raise ConversionError("Invalid pooling flag")
    geometry.update(kernel_size=attrs["kernel_shape"], ceil_mode=bool(attrs.get("ceil_mode", 0)))
    if kind == "MaxPool":
        if attrs.get("storage_order", 0):
            raise ConversionError("Unsupported MaxPool storage order")
        return f"maxpool{rank}d", geometry, {}
    if any(d != 1 for d in geometry.pop("dilation")):
        raise ConversionError("Dilated AveragePool is unsupported")
    geometry.update(count_include_pad=bool(attrs.get("count_include_pad", 0)), divisor_override=None)
    return f"avgpool{rank}d", geometry, {}


def _projection(kind: str, rank: int, attrs: dict, params: list) -> tuple:
    weight = params[0]
    if weight.ndim != 2 or (kind == "Gemm" and (rank != 2 or attrs.get("transA", 0))):
        raise ConversionError("Projection needs a fixed rank-2 matrix and untransposed input")
    if not attrs.get("transB", 0):
        weight = weight.T
    values = {"weight": weight * np.float32(attrs.get("alpha", 1))}
    if len(params) > 1 and params[1] is not None:
        bias = params[1]
        if bias.ndim > 2 or (bias.ndim == 2 and bias.shape[0] != 1):
            raise ConversionError("Expected scalar or per-output bias")
        values["bias"] = np.broadcast_to(bias.reshape(-1), (weight.shape[0],)) * np.float32(
            attrs.get("beta", 1))
    return "linear", {}, values


def _change_axes(kind: str, shape: list[int], params: list) -> list[int]:
    """ONNX unsqueeze axes refer to the final rank, squeeze axes to the input."""
    if not params and kind == "Squeeze":
        return [n for n in shape if n != 1]
    if len(params) != 1 or params[0].ndim != 1:
        raise ConversionError("Expected a constant INT64 axes vector")
    rank = len(shape) + (params[0].size if kind == "Unsqueeze" else 0)
    axes = {_axis(d, rank) for d in params[0].tolist()}
    if len(axes) != params[0].size:
        raise ConversionError("Repeated axis in shape operation")
    if kind == "Squeeze":
        if any(shape[d] != 1 for d in axes):
            raise ConversionError("Squeeze requires singleton axes")
        return [n for i, n in enumerate(shape) if i not in axes]
    if rank > 4:
        raise ConversionError("Unsqueeze exceeds rank four")
    source = iter(shape)
    return [1 if i in axes else next(source) for i in range(rank)]


def _compound_steps(kind: str, shape: list[int], attrs: dict) -> list[tuple[str, dict]]:
    if kind == "HardSigmoid":
        # ONNX defaults to 0.2, whereas torch.nn.Hardsigmoid uses 1/6.
        return [("mul", {"scalar": attrs.get("alpha", 0.2)}),
                ("add", {"scalar": attrs.get("beta", 0.5)}),
                ("clamp", {"min": 0.0, "max": 1.0})]
    from .graph_partitions import spatial_steps

    mode = attrs.get("mode", b"DCR")
    if mode not in (b"DCR", b"CRD"):
        raise ConversionError("Unsupported DepthToSpace mode")
    return spatial_steps(shape, attrs["blocksize"], inverse=kind == "SpaceToDepth", dcr=mode == b"DCR")


def _translate(kind: str, shape: list[int], attrs: dict, params: list) -> tuple:
    """Return the IR operation, canonical attributes and constant operands."""
    rank = len(shape)
    if kind in _UNARY:
        return _UNARY[kind], {}, {}
    if kind in ("Squeeze", "Unsqueeze"):
        return "reshape", {"shape": _change_axes(kind, shape, params)}, {}
    if kind == "Softplus":
        return "softplus", {"beta": 1.0, "threshold": 20.0}, {}
    if kind == "Dropout" and (not params or (len(params) == 1 and params[0].ndim == 0
                                           and 0 <= float(params[0]) < 1)):
        return "identity", {}, {}
    if kind == "LeakyRelu":
        return "leaky_relu", {"negative_slope": attrs.get("alpha", 0.01)}, {}
    if kind == "Elu":
        return "elu", {"alpha": attrs.get("alpha", 1.0)}, {}
    if kind == "Gelu":
        return "gelu", {"approximate": attrs.get("approximate", b"none").decode("ascii")}, {}
    if kind in ("Softmax", "LogSoftmax"):
        op = "softmax" if kind == "Softmax" else "log_softmax"
        return op, {"dim": _axis(attrs.get("axis", -1), rank)}, {}
    if kind == "Clip":
        bounds = [float(p.item()) if p is not None else None for p in params]
        low, high = (bounds + [None, None])[:2]
        if low is not None and high is not None and low > high:
            raise ConversionError("Reversed Clip bounds")
        if low == 0 and high == 6:
            return "relu6", {}, {}
        return "clamp", {"min": low, "max": high}, {}
    if kind in ("Conv", "MaxPool", "AveragePool"):
        return _windows(kind, shape, attrs, params)
    if kind in ("GlobalAveragePool", "GlobalMaxPool") and rank in (3, 4):
        reduction = "avg" if kind == "GlobalAveragePool" else "max"
        return f"adaptive{reduction}pool{rank - 2}d", {"output_size": [1] * (rank - 2)}, {}
    if kind in ("Gemm", "MatMul"):
        return _projection(kind, rank, attrs, params)
    if kind == "BatchNormalization":
        if attrs.get("training_mode", 0) or attrs.get("epsilon", 1e-5) <= 0:
            raise ConversionError("BatchNormalization requires inference mode and positive epsilon")
        gamma, beta, mean, variance = params
        if any(v.shape != (shape[1],) for v in params) or np.any(variance < 0):
            raise ConversionError("Invalid BatchNormalization statistics")
        scale = gamma / np.sqrt(variance + np.float32(attrs.get("epsilon", 1e-5)))
        return "batchnorm", {}, dict(scale=scale, offset=beta - mean * scale)
    if kind == "Flatten":
        axis = attrs.get("axis", 1)
        axis = rank if axis == rank else _axis(axis, rank)
        return "reshape", {"shape": [math.prod(shape[:axis]), math.prod(shape[axis:])]}, {}
    if kind == "Reshape" and not attrs.get("allowzero", 0):
        return "reshape", {"shape": _reshape(shape, params[0])}, {}
    if kind == "Transpose":
        return "permute", {"dims": attrs.get("perm", list(reversed(range(rank))))}, {}
    if kind == "Concat":
        return "concat", {"dim": _axis(attrs["axis"], rank)}, {}
    if kind in _BINARY:
        if not params:
            return _BINARY[kind], {}, {}
        if params[0].ndim == 0:
            return _BINARY[kind], {"scalar": float(params[0])}, {}
        return _BINARY[kind], {}, {"other": params[0]}
    if kind in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"):
        axes = params[0].tolist() if params else attrs.get("axes")
        if not axes and attrs.get("noop_with_empty_axes", 0):
            return "identity", {}, {}
        dims = sorted(_axis(d, rank) for d in (axes or range(rank)))
        op = {"ReduceMean": "mean", "ReduceSum": "sum", "ReduceMax": "amax", "ReduceMin": "amin"}
        return op[kind], dict(dim=dims, keepdim=bool(attrs.get("keepdims", 1))), {}
    raise ConversionError("Unsupported ONNX operator or attributes")


def _array(onnx, tensor) -> np.ndarray:
    if tensor.external_data or tensor.data_location or tensor.HasField("segment"):
        raise ConversionError("External or segmented ONNX weights are disabled")
    if tensor.data_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.INT64):
        raise ConversionError("Only FP32 parameters and INT64 shape constants are supported")
    if math.prod(tensor.dims) > _MAX_BYTES // 4 or any(d <= 0 for d in tensor.dims):
        raise ConversionError("ONNX initializer dimensions exceed limits")
    values = onnx.numpy_helper.to_array(tensor)
    if not np.isfinite(values).all():
        raise ConversionError("Nonfinite ONNX constant")
    return values


def _lower(onnx, graph) -> tuple[dict, dict]:
    shape = _shape(graph.input[0])
    if shape[0] != 1:
        raise ConversionError("ONNX input requires fixed batch size one")
    constants = {v.name: _array(onnx, v) for v in graph.initializer}
    if graph.input[0].name in constants:
        raise ConversionError("Overridable initializers are unsupported")
    refs = {graph.input[0].name: -1}
    shapes = {-1: shape}
    state, nodes = {}, []
    weight_bytes = 0
    for i, node in enumerate(graph.node):
        kind = node.op_type
        try:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if kind == "Constant" and set(attrs) == {"value"}:
                constants[node.output[0]] = _array(onnx, attrs["value"])
                continue
            operands = list(node.input)
            if kind == "Identity" and operands[0] in constants:
                constants[node.output[0]] = constants[operands[0]]
                continue
            reverse = kind in _BINARY and operands[0] in constants
            if reverse:
                operands.reverse()
            if operands[0] not in refs:
                raise ConversionError("Expected a runtime tensor as the first operand")
            inputs = [refs[operands[0]]]
            params = []
            for key in operands[1:]:
                if key in refs and kind in (*_BINARY, "Concat"):
                    inputs.append(refs[key])
                elif key in constants and kind != "Concat":
                    params.append(constants[key])
                elif not key and kind in ("Clip", "Gemm"):
                    params.append(None)
                elif not key and kind == "Conv":
                    continue
                else:
                    raise ConversionError("Expected fixed weights or a supported graph edge")
            for value in params:
                if value is not None and (value.dtype == np.int64) != (
                        kind in ("Reshape", "Squeeze", "Unsqueeze") or kind.startswith("Reduce")):
                    raise ConversionError("Invalid ONNX constant type for operator")
            if kind in ("HardSigmoid", "DepthToSpace", "SpaceToDepth"):
                ref = inputs[0]
                for step, (op, config) in enumerate(_compound_steps(kind, shapes[ref], attrs)):
                    output = infer_shape(op, [shapes[ref]], config, {})
                    nodes.append(dict(name=f"onnx_{i}_{op}_{step}", op=op, inputs=[ref],
                                      shape=output, attrs=config, params={}))
                    ref = len(nodes) - 1
                    shapes[ref] = output
                refs[node.output[0]] = ref
                continue
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                op, config, weights = _translate(kind, shapes[inputs[0]], attrs, params)
            if reverse and kind == "Sub":
                op = "rsub"
            output = infer_shape(op, [shapes[j] for j in inputs], config, weights)
            keys = {}
            for role, tensor in weights.items():
                weight_bytes += tensor.nbytes
                if weight_bytes > _MAX_BYTES:
                    raise ConversionError("Expanded graph parameters exceed 64 MiB")
                keys[role] = f"n{i}_{role}"
                state[keys[role]] = torch.from_numpy(np.array(tensor, dtype=np.float32, copy=True, order="C"))
            refs[node.output[0]] = len(nodes)
            shapes[len(nodes)] = output
            nodes.append(dict(name=f"onnx_{i}_{op}", op=op, inputs=inputs, shape=output,
                              attrs=config, params=keys))
        except (ArithmeticError, AttributeError, TypeError, IndexError, KeyError, ValueError) as exc:
            raise ConversionError(f"ONNX node {i} ({kind}): {exc}") from exc
    result = refs.get(graph.output[0].name)
    if result is None or shapes[result] != _shape(graph.output[0]):
        raise ConversionError("Declared ONNX output shape does not match inferred result")
    metadata = dict(schema=SCHEMA, input_shape=shape, nodes=nodes, output=result)
    parse_graph(state, metadata)
    return state, metadata


def load(path: Path) -> tuple[dict, dict, str]:
    """Read protobuf bytes only. No custom operators, external data or shape execution."""
    try:
        import onnx
    except (ImportError, OSError) as exc:
        raise ConversionError("Install the optional ONNX dependencies in the active Python environment") from exc
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if not data or len(data) > _MAX_BYTES:
        raise ConversionError("Expected a single ONNX file up to 64 MiB")
    try:
        model = onnx.load_model_from_string(data)
        graph = model.graph
        if (model.functions or model.training_info or graph.sparse_initializer
                or len(graph.input) != 1 or len(graph.output) != 1
                or len(model.opset_import) != 1 or model.opset_import[0].domain
                or not 13 <= model.opset_import[0].version <= 21
                or not 1 <= len(graph.node) <= 4096):
            raise ConversionError("Expected ONNX opset 13..21, one input, one output and 1..4096 standard nodes")
        for i, node in enumerate(graph.node):
            if any(a.HasField("t") and (a.t.data_location or a.t.external_data)
                   for a in node.attribute):
                raise ConversionError("External ONNX tensors are disabled")
            if (node.domain or node.overload or len(node.output) != 1 or not node.output[0]
                    or any(a.type not in (1, 2, 3, 4, 7) for a in node.attribute)):
                raise ConversionError(f"ONNX node {i} ({node.op_type}): unsupported domain, outputs or attributes")
        for tensor in graph.initializer:
            if tensor.external_data or tensor.data_location:
                raise ConversionError("External ONNX weights are disabled")
        onnx.checker.check_model(model)
        state, metadata = _lower(onnx, graph)
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError(f"Invalid ONNX model: {str(exc)[:500]}") from exc
    return state, metadata, hashlib.sha256(data).hexdigest()
