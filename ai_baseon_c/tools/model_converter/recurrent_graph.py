"""Fixed-shape recurrent operations and tensor indexing for the deployment graph."""

from dataclasses import dataclass
from math import prod
import operator

import torch

from .graph_ops import RECURRENT
from .model_types import ConversionError, RECURRENT_CELLS, RECURRENT_GATES


_MODULES = {torch.nn.RNN: "rnn", torch.nn.LSTM: "lstm", torch.nn.GRU: "gru"}


@dataclass(frozen=True)
class _View:
    source: int
    start: int
    shape: list


def _require(condition, message):
    if not condition:
        raise ConversionError(message)


def _size(value):
    return type(value) is int and 0 < value <= 0x7fffffff // 4


def _infer_layer(op, shape, attrs, params):
    fields = {"input_size", "hidden_size", "steps", "num_layers", "bias", "bidirectional", "batch_first"}
    if op == "rnn":
        fields.add("nonlinearity")
    _require(set(attrs) == fields, f"{op}: unexpected recurrent attributes")
    _require(all(_size(attrs[k]) for k in ("input_size", "hidden_size", "steps", "num_layers")),
             f"{op}: sizes must be positive integers")
    _require(all(type(attrs[k]) is bool for k in ("bias", "bidirectional", "batch_first")),
             f"{op}: invalid recurrent flags")
    _require(op != "rnn" or attrs["nonlinearity"] in ("tanh", "relu"), "Unsupported RNN activation")
    width, hidden, steps, layers = (attrs[k] for k in ("input_size", "hidden_size", "steps", "num_layers"))
    expected = [1, steps, width] if attrs["batch_first"] else [steps, 1, width]
    _require(list(shape) == expected, f"{op} expects one sequence with shape {expected}, got {shape}")
    directions = 2 if attrs["bidirectional"] else 1
    gates = RECURRENT_GATES[op]
    _require(len(params) == layers * directions * (4 if attrs["bias"] else 2),
             f"{op}: wrong number of recurrent parameters")
    for layer in range(layers):
        for d in range(directions):
            suffix = f"_l{layer}" + ("_reverse" if d else "")
            for part, cols in (("ih", width if layer == 0 else directions * hidden), ("hh", hidden)):
                shapes = {"weight_" + part + suffix: (gates * hidden, cols)}
                if attrs["bias"]:
                    shapes["bias_" + part + suffix] = (gates * hidden,)
                for name, target in shapes.items():
                    _require(name in params and tuple(params[name].shape) == target,
                             f"{op}: expected {name} with shape {target}")
    return [1, directions * hidden * (steps + layers * (2 if op == "lstm" else 1))]


def infer_recurrent(op, shapes, attrs, params):
    if op not in RECURRENT:
        return None
    _require(len(shapes) == 1, f"{op}: expected one input")
    shape = shapes[0]
    if op in RECURRENT_CELLS:
        return _infer_layer(op, shape, attrs, params)
    _require(not params, f"{op}: unexpected parameters")
    if op == "recurrent_view":
        _require(set(attrs) == {"start", "shape"} and type(attrs["start"]) is int
                 and attrs["start"] >= 0 and isinstance(attrs["shape"], list)
                 and 1 <= len(attrs["shape"]) <= 4 and all(_size(s) for s in attrs["shape"])
                 and attrs["start"] + prod(attrs["shape"]) <= prod(shape),
                 "Invalid recurrent result view")
        return list(attrs["shape"])
    _require(set(attrs) == {"starts", "sizes", "steps", "drop", "input_shape"} and
             attrs["input_shape"] == list(shape) and all(type(v) is int for v in attrs["input_shape"]) and
             all(isinstance(v, list) and len(v) == len(shape) for v in attrs.values()),
             "Invalid tensor slice axes")
    result = []
    for n, start, size, step, drop in zip(shape, attrs["starts"], attrs["sizes"],
                                         attrs["steps"], attrs["drop"]):
        _require(type(start) is int and start >= 0 and _size(size) and _size(step)
                 and start + (size - 1) * step < n and type(drop) is bool and (not drop or size == 1),
                 "Tensor slice exceeds input bounds")
        if not drop:
            result.append(size)
    _require(result, "The deployed model requires a tensor result of rank at least one")
    return result


def _slice_attrs(shape, key):
    axes = list(key) if isinstance(key, tuple) else [key]
    ellipses = [i for i, axis in enumerate(axes) if axis is Ellipsis]
    _require(len(ellipses) <= 1, "Expected at most one ellipsis in tensor index")
    _require(len(axes) - len(ellipses) <= len(shape), "Too many indices for tensor")
    if ellipses:
        i = ellipses[0]
        axes[i:i + 1] = [slice(None)] * (len(shape) - len(axes) + 1)
    _require(len(axes) <= len(shape), "Too many indices for tensor")
    axes += [slice(None)] * (len(shape) - len(axes))
    attrs = {key: [] for key in ("starts", "sizes", "steps", "drop")}
    for n, axis in zip(shape, axes):
        if type(axis) is int:
            start, size, step, drop = axis % n, 1, 1, True
            _require(-n <= axis < n, "Tensor index is out of range")
        elif isinstance(axis, slice):
            _require(all(v is None or type(v) is int for v in (axis.start, axis.stop, axis.step))
                     and (axis.step is None or axis.step > 0), "Only static positive-stride slices are supported")
            start, stop, step = axis.indices(n)
            size, drop = len(range(start, stop, step)), False
        else:
            raise ConversionError("Only fixed integer, slice and ellipsis indexing is supported")
        for attr, value in zip(("starts", "sizes", "steps", "drop"), (start, size, step, drop)):
            attrs[attr].append(value)
    return dict(attrs, input_shape=list(shape))


def capture_recurrent(ctx, node, module):
    if type(module) in _MODULES:
        op = _MODULES[type(module)]
        args, kwargs = node.args, dict(node.kwargs)
        x = args[0] if args else kwargs.pop("input", None)
        hx = args[1] if len(args) == 2 else kwargs.pop("hx", None)
        _require(len(args) <= 2 and not kwargs and hx is None and x is not None,
                 f"{node.name}: use a tensor input and the default zero initial state")
        _require(not getattr(module, "proj_size", 0), f"{node.name}: projected LSTM is unsupported")
        source = ctx.tensor(x)
        shape = ctx.shape(source)
        _require(len(shape) == 3, f"{node.name}: expected a batched sequence of rank three")
        steps = shape[1 if module.batch_first else 0]
        h, l, d = module.hidden_size, module.num_layers, 2 if module.bidirectional else 1
        attrs = dict(input_size=module.input_size, hidden_size=h, num_layers=l, steps=steps,
                     bias=module.bias, batch_first=module.batch_first, bidirectional=module.bidirectional)
        if op == "rnn":
            attrs["nonlinearity"] = module.nonlinearity
        params = dict(module.named_parameters(recurse=False, remove_duplicate=False))
        ref = ctx.add(node, op, [source], attrs, params)
        seq = [1, steps, d * h] if module.batch_first else [steps, 1, d * h]
        hidden = _View(ref, steps * d * h, [l * d, 1, h])
        cell = _View(ref, (steps + l) * d * h, [l * d, 1, h])
        ctx.refs[node] = (_View(ref, 0, seq), (hidden, cell) if op == "lstm" else hidden)
        return True
    if node.op != "call_function" or node.target is not operator.getitem or len(node.args) != 2:
        return False
    x, key = node.args
    if x not in ctx.refs:
        return False
    ref = ctx.refs[x]
    if isinstance(ref, tuple):
        _require(type(key) is int and -len(ref) <= key < len(ref), "Bad recurrent tuple index")
        item = ref[key]
        if isinstance(item, _View):
            ctx.add(node, "recurrent_view", [item.source], {"start": item.start, "shape": item.shape}, {})
        else:
            ctx.refs[node] = item
        return True
    if type(ref) is not int:
        return False
    ctx.add(node, "tensor_slice", [ref], _slice_attrs(ctx.shape(ref), key), {})
    return True
