"""Translate supported torch.fx operations; reject other semantics at their source node."""

import builtins
from math import isfinite, prod
import operator

import torch
from torch import nn
from torch.fx import Node
import torch.nn.functional as F

from .recurrent_graph import capture_recurrent
from .model_types import ConversionError


def _bind(node, names, defaults=None, aliases=None):
    if len(node.args) > len(names):
        raise ConversionError("Too many positional arguments for this operator")
    supplied = dict(zip(names, node.args))
    for key, value in node.kwargs.items():
        if aliases:
            key = aliases.get(key, key)
        if key not in names or key in supplied:
            raise ConversionError(f"Unsupported or duplicated argument {key}")
        supplied[key] = value
    result = dict(defaults or {}, **supplied)
    if set(names) != set(result):
        raise ConversionError("Missing required operator argument")
    return result


def _axes(value, rank):
    return list(value) if isinstance(value, (tuple, list)) else [value] * rank


def _axis(value, rank):
    if type(value) is not int or not -rank <= value < rank:
        raise ConversionError(f"Invalid axis {value} for rank {rank}")
    return value % rank


def _constant(ctx, value):
    if isinstance(value, Node):
        if value not in ctx.constants:
            raise ConversionError("An operator argument depends on runtime tensor data")
        return ctx.constants[value]
    return value


def _inplace(ctx, source, node):
    ref = ctx.tensor(source)
    # A fresh tensor with no other users has no observable aliases.
    if (ref < 0 or set(source.users) != {node} or ctx.nodes[ref]["op"] in
            ("identity", "flatten", "reshape", "permute", "recurrent_view", "tensor_slice")):
        raise ConversionError("In-place mutation has visible or ambiguous aliases; "
                              "use an out-of-place operation before capture")


def _weighted(ctx, node, op, source, weight, bias, attrs):
    params = {"weight": weight}
    if bias is not None:
        params["bias"] = bias
    if any(not isinstance(v, torch.Tensor) for v in params.values()):
        raise ConversionError("Convolution and Linear require constant tensor weights")
    ctx.add(node, op, [ctx.tensor(source)], attrs, params)


def _conv_attrs(rank, stride, padding, dilation, groups, weight):
    dil = _axes(dilation, rank)
    if isinstance(padding, str):
        if padding == "valid":
            padding = 0
        elif padding == "same" and isinstance(weight, torch.Tensor) and weight.ndim == rank + 2:
            total = [(k - 1) * d for k, d in zip(weight.shape[2:], dil)]
            if any(p % 2 for p in total) or _axes(stride, rank) != [1] * rank:
                raise ConversionError("Asymmetric same padding is unsupported")
            padding = [p // 2 for p in total]
        else:
            raise ConversionError("Unsupported convolution padding")
    return dict(stride=_axes(stride, rank), padding=_axes(padding, rank), dilation=dil, groups=groups)


def _pool(ctx, node, op, source, options):
    rank = int(op[-2])
    ref = ctx.tensor(source)
    if op.startswith("adaptive"):
        output = _axes(options["output_size"], rank)
        spatial = ctx.shape(ref)[2:]
        if len(spatial) != rank or len(output) != rank:
            raise ConversionError("Adaptive pool has the wrong number of axes")
        attrs = {"output_size": [n if v is None else v for v, n in zip(output, spatial)]}
    else:
        kernel = _axes(options["kernel_size"], rank)
        stride = options["stride"]
        attrs = dict(kernel_size=kernel, stride=kernel if stride is None else _axes(stride, rank),
                     padding=_axes(options["padding"], rank), ceil_mode=options["ceil_mode"])
        if op.startswith("max"):
            if options["return_indices"] is not False:
                raise ConversionError("Pooling indices are unsupported")
            attrs["dilation"] = _axes(options["dilation"], rank)
        else:
            attrs.update(count_include_pad=options["count_include_pad"],
                         divisor_override=options.get("divisor_override"))
    ctx.add(node, op, [ref], attrs, {})


def _bn(ctx, node, module, source):
    ref = ctx.tensor(source)
    rank = len(ctx.shape(ref))
    if rank not in ((2, 3) if type(module) is nn.BatchNorm1d else (4,)):
        raise ConversionError("BatchNorm input has the wrong rank")
    if (not module.track_running_stats or module.running_mean is None or module.running_var is None
            or not isfinite(module.eps) or module.eps < 0):
        raise ConversionError("BatchNorm requires fixed inference statistics and finite non-negative epsilon")
    scale = torch.rsqrt(module.running_var + module.eps)
    if module.weight is not None:
        scale = scale * module.weight
    offset = -module.running_mean * scale
    if module.bias is not None:
        offset = offset + module.bias
    ctx.add(node, "batchnorm", [ref], {}, dict(scale=scale, offset=offset))


def _flatten(ctx, node, source, start, end):
    ref = ctx.tensor(source)
    rank = len(ctx.shape(ref))
    ctx.add(node, "flatten", [ref], dict(start_dim=_axis(start, rank), end_dim=_axis(end, rank)), {})


_POOL_TYPES = {nn.MaxPool1d: "maxpool1d", nn.MaxPool2d: "maxpool2d",
               nn.AvgPool1d: "avgpool1d", nn.AvgPool2d: "avgpool2d",
               nn.AdaptiveAvgPool1d: "adaptiveavgpool1d", nn.AdaptiveAvgPool2d: "adaptiveavgpool2d"}
_POOL_FUNCTIONS = {F.max_pool1d: "maxpool1d", F.max_pool2d: "maxpool2d",
                   F.avg_pool1d: "avgpool1d", F.avg_pool2d: "avgpool2d",
                   F.adaptive_avg_pool1d: "adaptiveavgpool1d", F.adaptive_avg_pool2d: "adaptiveavgpool2d"}
_UNARY_TYPES = {nn.ReLU: "relu", nn.ReLU6: "relu6", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh", nn.SiLU: "silu",
                nn.Hardsigmoid: "hardsigmoid", nn.Hardswish: "hardswish", nn.LeakyReLU: "leaky_relu",
                nn.GELU: "gelu", nn.Softplus: "softplus",
                nn.Dropout: "identity", nn.Dropout1d: "identity", nn.Dropout2d: "identity",
                nn.Identity: "identity"}
_UNARY_FUNCTIONS = {torch.relu: "relu", torch.sigmoid: "sigmoid", torch.tanh: "tanh",
                    F.hardsigmoid: "hardsigmoid", F.hardswish: "hardswish", F.leaky_relu: "leaky_relu",
                    F.gelu: "gelu", F.softplus: "softplus",
                    F.relu: "relu", F.relu6: "relu6", F.sigmoid: "sigmoid", F.tanh: "tanh", F.silu: "silu",
                    builtins.abs: "abs", operator.abs: "abs", torch.abs: "abs", torch.absolute: "abs",
                    torch.abs_: "abs"}
_ACTIVATION_DEFAULTS = {
    "leaky_relu": {"negative_slope": 0.01},
    "softplus": {"beta": 1.0, "threshold": 20.0},
    "gelu": {"approximate": "none"},
}
_INPLACE_ACTIVATIONS = {"relu", "relu6", "silu", "hardsigmoid", "hardswish", "leaky_relu"}


def _pool_signature(op):
    if op.startswith("adaptive"):
        return ("input", "output_size"), {}
    names = ["input", "kernel_size", "stride", "padding"]
    defaults = dict(stride=None, padding=0, ceil_mode=False)
    if op.startswith("max"):
        names.extend(("dilation", "ceil_mode", "return_indices"))
        defaults.update(dilation=1, return_indices=False)
    else:
        names.extend(("ceil_mode", "count_include_pad"))
        defaults["count_include_pad"] = True
        if op.endswith("2d"):
            names.append("divisor_override")
            defaults["divisor_override"] = None
    return names, defaults


def _module(ctx, node, module):
    source = _bind(node, ("input",))["input"]
    kind = type(module)
    if kind in (nn.Conv1d, nn.Conv2d):
        if module.padding_mode != "zeros":
            raise ConversionError("Only zero-padded convolution is supported")
        rank = 1 if kind is nn.Conv1d else 2
        attrs = _conv_attrs(rank, module.stride, module.padding, module.dilation, module.groups, module.weight)
        _weighted(ctx, node, f"conv{rank}d", source, module.weight, module.bias, attrs)
    elif kind in (nn.Upsample, nn.UpsamplingNearest2d, nn.UpsamplingBilinear2d):
        _resize(ctx, node, source, module.size, module.scale_factor, module.mode,
                module.align_corners, getattr(module, "recompute_scale_factor", None))
    elif kind is nn.Linear:
        _weighted(ctx, node, "linear", source, module.weight, module.bias, {})
    elif kind in (nn.BatchNorm1d, nn.BatchNorm2d):
        _bn(ctx, node, module, source)
    elif kind in (nn.GroupNorm, nn.LayerNorm):
        layer = kind is nn.LayerNorm
        attrs = (dict(normalized_shape=list(module.normalized_shape)) if layer
                 else dict(num_groups=module.num_groups))
        params = {k: getattr(module, k) for k in ("weight", "bias")
                  if getattr(module, k) is not None}
        ctx.add(node, "layernorm" if layer else "groupnorm", [ctx.tensor(source)],
                dict(attrs, eps=module.eps), params)
    elif kind in _UNARY_TYPES:
        op = _UNARY_TYPES[kind]
        if op in _INPLACE_ACTIVATIONS and module.inplace:
            _inplace(ctx, source, node)
        attrs = {key: getattr(module, key) for key in _ACTIVATION_DEFAULTS.get(op, ())}
        ctx.add(node, op, [ctx.tensor(source)], attrs, {})
    elif kind in _POOL_TYPES:
        op = _POOL_TYPES[kind]
        names, _ = _pool_signature(op)
        _pool(ctx, node, op, source, {k: getattr(module, k) for k in names if k != "input"})
    elif kind is nn.Flatten:
        _flatten(ctx, node, source, module.start_dim, module.end_dim)
    else:
        raise ConversionError(f"Unsupported PyTorch module {kind.__name__}")


def _shape_constant(ctx, node):
    target = node.target
    if node.op == "call_method" and target == "size":
        a = _bind(node, ("input", "dim"), dict(dim=None))
        shape = ctx.shape(ctx.tensor(a["input"]))
        ctx.constants[node] = tuple(shape) if a["dim"] is None else shape[_axis(a["dim"], len(shape))]
    elif (node.op == "call_function" and target is builtins.getattr and
          len(node.args) == 2 and node.args[1] == "shape" and not node.kwargs):
        ctx.constants[node] = tuple(ctx.shape(ctx.tensor(node.args[0])))
    elif (node.op == "call_function" and target is operator.getitem and len(node.args) == 2
          and node.args[0] in ctx.constants and isinstance(ctx.constants[node.args[0]], tuple)):
        shape, dim = ctx.constants[node.args[0]], node.args[1]
        if isinstance(dim, slice):
            if any(v is not None and type(v) is not int for v in (dim.start, dim.stop, dim.step)):
                raise ConversionError("Shape slice must be fixed")
            ctx.constants[node] = shape[dim]
        else:
            ctx.constants[node] = shape[_axis(dim, len(shape))]
    else:
        return False
    return True


def _reshape(ctx, node, source, sizes):
    ref = ctx.tensor(source)
    x = ctx.shape(ref)
    sizes = [_constant(ctx, s) for s in sizes]
    if len(sizes) == 1 and isinstance(sizes[0], (list, tuple)):
        sizes = [_constant(ctx, s) for s in sizes[0]]
    if (not sizes or any(type(s) is not int or s == 0 or s < -1 for s in sizes)
            or sizes.count(-1) > 1):
        raise ConversionError("Reshape requires positive fixed axes and at most one inferred axis")
    if -1 in sizes:
        known = prod(s for s in sizes if s != -1)
        if prod(x) % known:
            raise ConversionError("Invalid inferred reshape axis")
        sizes[sizes.index(-1)] = prod(x) // known
    ctx.add(node, "reshape", [ref], dict(shape=sizes), {})


def _squeeze(ctx, node):
    expand = node.target in (torch.unsqueeze, "unsqueeze")
    a = _bind(node, ("input", "dim"), {} if expand else dict(dim=None))
    ref = ctx.tensor(a["input"])
    shape = list(ctx.shape(ref))
    dim = a["dim"]
    if expand:
        shape.insert(_axis(dim, len(shape) + 1), 1)
    else:
        if dim is None:
            axes = list(range(len(shape)))
        else:
            axes = [_axis(d, len(shape)) for d in (dim if isinstance(dim, (tuple, list)) else (dim,))]
        if len(set(axes)) != len(axes):
            raise ConversionError("Squeeze dimensions must be distinct")
        shape = [n for i, n in enumerate(shape) if i not in axes or n != 1]
    ctx.add(node, "reshape", [ref], dict(shape=shape), {})


def _permute(ctx, node):
    if node.target in (torch.transpose, "transpose"):
        a = _bind(node, ("input", "dim0", "dim1"))
        ref = ctx.tensor(a["input"])
        rank = len(ctx.shape(ref))
        first, second = _axis(a["dim0"], rank), _axis(a["dim1"], rank)
        dims = list(range(rank))
        dims[first], dims[second] = dims[second], dims[first]
    else:
        if node.target is torch.permute or node.kwargs:
            a = _bind(node, ("input", "dims"))
            source, dims = a["input"], a["dims"]
        elif node.args:
            source, *dims = node.args
            if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
                dims = dims[0]
        else:
            raise ConversionError("Missing input to permute")
        ref = ctx.tensor(source)
        dims = [_axis(d, len(ctx.shape(ref))) for d in dims]
    ctx.add(node, "permute", [ref], dict(dims=dims), {})


def _binary(ctx, node, op):
    defaults = {"alpha": 1} if op == "add" else {}
    if node.target in (torch.mul, torch.multiply, torch.add):
        defaults["out"] = None
    args = _bind(node, ("input", "other", *defaults), defaults)
    if args.get("out") is not None:
        raise ConversionError("A caller-supplied output tensor is unsupported")
    alpha = args.get("alpha", 1)
    if type(alpha) not in (int, float) or alpha != 1:
        raise ConversionError("Add requires alpha=1")
    left, right = args["input"], args["other"]
    inplace = node.target in (operator.iadd, operator.imul, "add_", "mul_", "multiply_")
    if inplace:
        _inplace(ctx, left, node)
    # Both operators are commutative. Keep the dynamic operand first in the stored graph.
    if not isinstance(left, Node) or left in ctx.constants:
        left, right = right, left
    inputs = [ctx.tensor(left)]
    params, attrs = {}, {}
    if isinstance(right, Node) and right in ctx.refs:
        inputs.append(ctx.tensor(right))
    else:
        value = _constant(ctx, right)
        if isinstance(value, torch.Tensor):
            params["other"] = value.reshape(1) if value.ndim == 0 else value
        else:
            attrs["scalar"] = value
    index = ctx.add(node, op, inputs, attrs, params)
    if inplace and ctx.shape(index) != ctx.shape(inputs[0]):
        raise ConversionError("In-place operations cannot expand their destination")


def _unary(ctx, node):
    target = node.target
    op = target.rstrip("_") if isinstance(target, str) else _UNARY_FUNCTIONS[target]
    if op == "absolute":
        op = "abs"
    defaults = _ACTIVATION_DEFAULTS.get(op, {}).copy()
    if target in (torch.abs, torch.absolute):
        defaults["out"] = None
    if op in _INPLACE_ACTIVATIONS and target in (F.relu, F.relu6, F.silu, F.hardsigmoid,
                                                 F.hardswish, F.leaky_relu):
        defaults["inplace"] = False
    args = _bind(node, ("input", *defaults), defaults)
    source = args.pop("input")
    if args.pop("out", None) is not None:
        raise ConversionError("abs with an explicit output tensor is unsupported")
    inplace = args.pop("inplace", False)
    if type(inplace) is not bool:
        raise ConversionError("Activation inplace must be boolean")
    if target in ("relu_", "abs_", "absolute_", torch.abs_) or inplace:
        _inplace(ctx, source, node)
    ctx.add(node, op, [ctx.tensor(source)], args, {})


def _resize(ctx, node, source, size, scale_factor, mode, align_corners,
            recompute_scale_factor=None, antialias=False):
    """Normalize module and functional calls without losing fractional scales."""
    ref = ctx.tensor(source)
    rank = len(ctx.shape(ref)) - 2

    def axes(value):
        value = _constant(ctx, value)
        if value is None:
            return None
        return [_constant(ctx, axis) for axis in _axes(value, rank)]

    attrs = dict(size=axes(size), scale_factor=axes(scale_factor), mode=mode,
                 align_corners=align_corners, recompute_scale_factor=recompute_scale_factor,
                 antialias=antialias)
    ctx.add(node, "resize", [ref], attrs, {})


_COMPARISONS = {fn: op for op in ("lt", "le", "gt", "ge", "eq", "ne")
                for fn in (getattr(operator, op), getattr(torch, op), op)}


def _function(ctx, node):
    target = node.target
    if target in _COMPARISONS:
        args = _bind(node, ("input", "other"))
        if (type(args["other"]) not in (int, float) or not node.users
                or any(u.target is not torch.where for u in node.users)):
            raise ConversionError("Only tensor/scalar comparisons consumed by torch.where are supported")
        ctx.conditions[node] = (ctx.tensor(args["input"]), _COMPARISONS[target], args["other"])
    elif target is torch.where:
        args = _bind(node, ("condition", "input", "other"))
        condition = args["condition"]
        if not isinstance(condition, Node) or condition not in ctx.conditions:
            raise ConversionError("Use a direct tensor/scalar comparison for torch.where")
        ref, comparison, threshold = ctx.conditions[condition]
        ctx.add(node, "where", [ref, ctx.tensor(args["input"]), ctx.tensor(args["other"])],
                dict(compare=comparison, threshold=threshold), {})
    elif target in (F.layer_norm, F.group_norm):
        layer = target is F.layer_norm
        field = "normalized_shape" if layer else "num_groups"
        args = _bind(node, ("input", field, "weight", "bias", "eps"),
                     dict(weight=None, bias=None, eps=1e-5))
        params = {k: _constant(ctx, args[k]) for k in ("weight", "bias") if args[k] is not None}
        attrs = {field: _constant(ctx, args[field]), "eps": args["eps"]}
        ctx.add(node, "layernorm" if layer else "groupnorm",
                [ctx.tensor(args["input"])], attrs, params)
    elif target is F.interpolate:
        defaults = dict(size=None, scale_factor=None, mode="nearest", align_corners=None,
                        recompute_scale_factor=None, antialias=False)
        args = _bind(node, ("input", *defaults), defaults)
        _resize(ctx, node, args.pop("input"), **args)
    elif target in (operator.add, operator.iadd, torch.add, "add", "add_"):
        _binary(ctx, node, "add")
    elif target in (operator.mul, operator.imul, torch.mul, torch.multiply, "mul", "mul_",
                    "multiply", "multiply_"):
        _binary(ctx, node, "mul")
    elif target in (torch.cat, torch.concat, torch.concatenate):
        a = _bind(node, ("tensors", "dim", "out"), dict(dim=0, out=None), {"axis": "dim"})
        if a["out"] is not None:
            raise ConversionError("Concatenation into a caller-supplied out tensor is unsupported")
        if not isinstance(a["tensors"], (list, tuple)) or not a["tensors"]:
            raise ConversionError("Concatenation needs a nonempty list of tensors")
        refs = [ctx.tensor(tensor) for tensor in a["tensors"]]
        ctx.add(node, "concat", refs, dict(dim=_axis(a["dim"], len(ctx.shape(refs[0])))), {})
    elif target in (torch.flatten, "flatten"):
        a = _bind(node, ("input", "start_dim", "end_dim"), dict(start_dim=0, end_dim=-1))
        _flatten(ctx, node, a["input"], a["start_dim"], a["end_dim"])
    elif target in ("reshape", "view", torch.reshape):
        if target is torch.reshape or "shape" in node.kwargs:
            a = _bind(node, ("input", "shape"))
            _reshape(ctx, node, a["input"], [a["shape"]])
        elif node.args and not node.kwargs:
            _reshape(ctx, node, node.args[0], node.args[1:])
        else:
            raise ConversionError("Unsupported view arguments")
    elif target in (torch.squeeze, torch.unsqueeze, "squeeze", "unsqueeze"):
        _squeeze(ctx, node)
    elif target in (torch.transpose, torch.permute, "transpose", "permute"):
        _permute(ctx, node)
    elif target == "contiguous":
        a = _bind(node, ("input", "memory_format"), dict(memory_format=torch.contiguous_format))
        if a["memory_format"] != torch.contiguous_format:
            raise ConversionError("Only standard contiguous tensor layout is supported")
        ctx.add(node, "identity", [ctx.tensor(a["input"])], {}, {})
    elif target in _UNARY_FUNCTIONS or target in ("relu", "relu_", "sigmoid", "tanh",
                                                   "abs", "abs_", "absolute", "absolute_"):
        _unary(ctx, node)
    elif target in (F.dropout, F.dropout1d, F.dropout2d):
        a = _bind(node, ("input", "p", "training", "inplace"), dict(p=0.5, training=True, inplace=False))
        if a["training"] is not False:
            raise ConversionError("Dropout requires training=False")
        ctx.add(node, "identity", [ctx.tensor(a["input"])], {}, {})
    elif target in _POOL_FUNCTIONS:
        op = _POOL_FUNCTIONS[target]
        a = _bind(node, *_pool_signature(op))
        _pool(ctx, node, op, a["input"], a)
    elif target is F.linear:
        a = _bind(node, ("input", "weight", "bias"), dict(bias=None))
        _weighted(ctx, node, "linear", a["input"], _constant(ctx, a["weight"]), _constant(ctx, a["bias"]), {})
    elif target in (F.conv1d, F.conv2d):
        a = _bind(node, ("input", "weight", "bias", "stride", "padding", "dilation", "groups"),
                  dict(bias=None, stride=1, padding=0, dilation=1, groups=1))
        rank = 1 if target is F.conv1d else 2
        w = _constant(ctx, a["weight"])
        attrs = _conv_attrs(rank, a["stride"], a["padding"], a["dilation"], a["groups"], w)
        _weighted(ctx, node, f"conv{rank}d", a["input"], w, _constant(ctx, a["bias"]), attrs)
    else:
        raise ConversionError(f"Unsupported PyTorch operation {target}")


def capture_call(ctx, node, graph):
    if node.op == "get_attr":
        value = graph
        for part in node.target.split("."):
            value = getattr(value, part)
        if not isinstance(value, torch.Tensor):
            raise ConversionError("Only fixed tensor parameters may be captured as attributes")
        ctx.constants[node] = value
        return
    if _shape_constant(ctx, node):
        return
    module = graph.get_submodule(node.target) if node.op == "call_module" else None
    if capture_recurrent(ctx, node, module):
        return
    if module is not None:
        _module(ctx, node, module)
    elif node.op in ("call_function", "call_method"):
        _function(ctx, node)
    else:
        raise ConversionError(f"Unsupported FX node kind {node.op}")
