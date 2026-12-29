"""Translate supported torch.fx operations; reject other semantics at their source node."""

import builtins
from math import prod
import operator
import sys

import torch
from torch import nn
from torch.fx import Node
import torch.nn.functional as F

from . import graph_ir_lower as lower
from . import graph_partitions
from .graph_results import bind_pair, project_pair
from .model_types import ConversionError
from .recurrent_graph import capture_recurrent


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
    views = ("identity", "flatten", "reshape", "permute", "recurrent_view",
             "tensor_slice")
    if (ref < 0 or ref in ctx.shared_values or set(source.users) != {node}
            or ctx.nodes[ref]["op"] in views):
        raise ConversionError("In-place mutation has visible or ambiguous aliases; "
                              "use an out-of-place operation before capture")


_PADDING_TYPES = {
    nn.ZeroPad1d: "constant", nn.ZeroPad2d: "constant",
    nn.ConstantPad1d: "constant", nn.ConstantPad2d: "constant",
    nn.ReflectionPad1d: "reflect", nn.ReflectionPad2d: "reflect",
    nn.ReplicationPad1d: "replicate", nn.ReplicationPad2d: "replicate",
    nn.CircularPad1d: "circular", nn.CircularPad2d: "circular",
}


def _norm_module(ctx, node, module, source) -> None:
    ref = ctx.tensor(source)
    rank = len(ctx.shape(ref))
    ranks = {nn.BatchNorm1d: (2, 3), nn.BatchNorm2d: (4,),
             nn.InstanceNorm1d: (3,), nn.InstanceNorm2d: (4,)}
    if rank not in ranks[type(module)]:
        raise ConversionError("Expected a batched normalization input")
    if not module.track_running_stats:
        if type(module) in (nn.BatchNorm1d, nn.BatchNorm2d):
            raise ConversionError("BatchNorm requires fixed inference statistics")
        lower.instance_norm(ctx, node, ref, module.weight, module.bias, module.eps)
        return
    lower.fixed_norm(ctx, node, ref, module.running_mean, module.running_var,
                     module.weight, module.bias, module.eps)


def _norm_function(ctx, node) -> None:
    instance = node.target is F.instance_norm
    flag = "use_input_stats" if instance else "training"
    defaults = {"weight": None, "bias": None, flag: instance,
                "momentum": 0.1, "eps": 1e-5}
    args = _bind(node, ("input", "running_mean", "running_var", *defaults),
                 dict(running_mean=None, running_var=None, **defaults))
    ref = ctx.tensor(args["input"])
    if len(ctx.shape(ref)) < (3 if instance else 2):
        raise ConversionError("Normalization input has the wrong rank")
    mean, var, weight, bias = (
        _constant(ctx, args[key])
        for key in ("running_mean", "running_var", "weight", "bias")
    )
    if instance and args[flag] is True and mean is None and var is None:
        lower.instance_norm(ctx, node, ref, weight, bias, args["eps"])
        return
    if args[flag] is not False:
        raise ConversionError("Updating normalization statistics is unsupported")
    lower.fixed_norm(ctx, node, ref, mean, var, weight, bias, args["eps"])


def _flatten(ctx, node, source, start, end):
    ref = ctx.tensor(source)
    rank = len(ctx.shape(ref))
    ctx.add(node, "flatten", [ref], dict(start_dim=_axis(start, rank), end_dim=_axis(end, rank)), {})


_POOL_TYPES = {nn.MaxPool1d: "maxpool1d", nn.MaxPool2d: "maxpool2d",
               nn.AdaptiveMaxPool1d: "adaptivemaxpool1d",
               nn.AdaptiveMaxPool2d: "adaptivemaxpool2d",
               nn.AvgPool1d: "avgpool1d", nn.AvgPool2d: "avgpool2d",
               nn.AdaptiveAvgPool1d: "adaptiveavgpool1d", nn.AdaptiveAvgPool2d: "adaptiveavgpool2d"}
_POOL_FUNCTIONS = {F.max_pool1d: "maxpool1d", F.max_pool2d: "maxpool2d",
                   torch.max_pool1d: "maxpool1d", torch.max_pool2d: "maxpool2d",
                   F.adaptive_max_pool1d: "adaptivemaxpool1d",
                   F.adaptive_max_pool2d: "adaptivemaxpool2d",
                   F.avg_pool1d: "avgpool1d", F.avg_pool2d: "avgpool2d",
                   F.adaptive_avg_pool1d: "adaptiveavgpool1d", F.adaptive_avg_pool2d: "adaptiveavgpool2d"}
_INDEXED_POOLS = {
    F.max_pool1d_with_indices: "maxpool1d",
    F.max_pool2d_with_indices: "maxpool2d",
    F.adaptive_max_pool1d_with_indices: "adaptivemaxpool1d",
    F.adaptive_max_pool2d_with_indices: "adaptivemaxpool2d",
}
_UNARY_TYPES = {nn.ReLU: "relu", nn.ReLU6: "relu6", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh", nn.SiLU: "silu",
                nn.Hardsigmoid: "hardsigmoid", nn.Hardswish: "hardswish", nn.LeakyReLU: "leaky_relu",
                nn.GELU: "gelu", nn.Softplus: "softplus",
                nn.Mish: "mish", nn.Softsign: "softsign", nn.LogSigmoid: "logsigmoid",
                nn.ELU: "elu", nn.SELU: "selu",
                nn.Dropout: "identity", nn.Dropout1d: "identity", nn.Dropout2d: "identity",
                nn.Identity: "identity"}
_UNARY_FUNCTIONS = {torch.relu: "relu", torch.sigmoid: "sigmoid", torch.tanh: "tanh",
                    operator.neg: "neg", torch.neg: "neg", torch.negative: "neg",
                    F.hardsigmoid: "hardsigmoid", F.hardswish: "hardswish", F.leaky_relu: "leaky_relu",
                    F.gelu: "gelu", F.softplus: "softplus",
                    F.mish: "mish", F.softsign: "softsign", F.logsigmoid: "logsigmoid",
                    F.elu: "elu", F.selu: "selu",
                    F.relu: "relu", F.relu6: "relu6", F.sigmoid: "sigmoid", F.tanh: "tanh", F.silu: "silu",
                    builtins.abs: "abs", operator.abs: "abs", torch.abs: "abs", torch.absolute: "abs",
                    torch.abs_: "abs"}
_ACTIVATION_DEFAULTS = {
    "elu": {"alpha": 1.0},
    "leaky_relu": {"negative_slope": 0.01},
    "softplus": {"beta": 1.0, "threshold": 20.0},
    "gelu": {"approximate": "none"},
}
_INPLACE_ACTIVATIONS = {
    "relu", "relu6", "silu", "hardsigmoid", "hardswish", "leaky_relu", "mish", "elu", "selu"
}


def _pool_signature(op):
    if op.startswith("adaptivemax"):
        return ("input", "output_size", "return_indices"), {"return_indices": False}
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


_PROBABILITY_CALLS = {
    torch.softmax: "softmax", F.softmax: "softmax", "softmax": "softmax",
    torch.log_softmax: "log_softmax", F.log_softmax: "log_softmax",
    "log_softmax": "log_softmax",
}
_REDUCTION_CALLS = {
    torch.mean: "mean", torch.sum: "sum", torch.amax: "amax", torch.amin: "amin",
    "mean": "mean", "sum": "sum", "amax": "amax", "amin": "amin",
}
_INDEXED_REDUCTIONS = {
    torch.max: "amax", "max": "amax",
    torch.min: "amin", "min": "amin",
}


def _probability(ctx, node, op, source, dim) -> None:
    if dim is None:
        raise ConversionError("Set an explicit dim for Softmax or LogSoftmax")
    ref = ctx.tensor(source)
    axis = _axis(dim, len(ctx.shape(ref)))
    ctx.add(node, op, [ref], {"dim": axis}, {})


def _axis_function(ctx, node) -> None:
    """Keep the reduction axes independent of Python's argument spelling."""
    target = node.target
    probability = target in _PROBABILITY_CALLS
    defaults = {"dim": None}
    if not probability:
        defaults["keepdim"] = False
    if target in (F.softmax, F.log_softmax):
        defaults["_stacklevel"] = 3
    if probability or _REDUCTION_CALLS.get(target) in ("mean", "sum"):
        defaults["dtype"] = None
    aliases = {"axis": "dim", "keepdims": "keepdim"}
    args = _bind(node, ("input", *defaults), defaults, aliases)
    if args.get("dtype") not in (None, torch.float32):
        raise ConversionError("Only float32 reductions and Softmax are supported")
    dim = args["dim"]
    if probability:
        _probability(ctx, node, _PROBABILITY_CALLS[target], args["input"], dim)
        return

    indexed = target in _INDEXED_REDUCTIONS
    if indexed and type(dim) is not int:
        raise ConversionError(
            "max/min require a fixed integer dim and a values-only result. "
            "Scalar and two-tensor overloads are unsupported."
        )
    op = _INDEXED_REDUCTIONS[target] if indexed else _REDUCTION_CALLS[target]
    ref = ctx.tensor(args["input"])
    _reduce(ctx, node, op, ref, dim, args["keepdim"])
    if indexed:
        bind_pair(ctx, node, named=True)


def _reduce(ctx, node, op, ref, dim, keep) -> None:
    """Use identical lowering for amax/amin and values-only max/min."""
    shape = ctx.shape(ref)
    rank = len(shape)
    axes = dim if isinstance(dim, (tuple, list)) else [dim]
    if dim is None or not axes:
        axes = range(rank)
    dims = sorted(_axis(axis, rank) for axis in axes)
    # Reuse the existing global pool, including its integer mean path.
    if (op in ("mean", "amax") and rank in (3, 4) and shape[0] == 1
            and dims == list(range(2, rank)) and type(keep) is bool):
        kind = "avg" if op == "mean" else "max"
        pooled = ctx.add(node, f"adaptive{kind}pool{rank - 2}d", [ref],
                         {"output_size": [1] * (rank - 2)}, {})
        if not keep:
            ctx.add(node, "reshape", [pooled], {"shape": shape[:2]}, {})
        return
    ctx.add(node, op, [ref], {"dim": dims, "keepdim": keep}, {})


def _pool(ctx, node, op, source, options) -> None:
    """Only request a value buffer once the index consumers are accounted for."""
    indexed = (node.target in _INDEXED_POOLS
               or options.get("return_indices") is True)
    if indexed:
        options = dict(options, return_indices=False)
    lower.pool(ctx, node, op, source, options)
    if indexed:
        bind_pair(ctx, node, named=False)


def _clamp(ctx, node, source, low, high, inplace=False) -> None:
    if type(inplace) is not bool:
        raise ConversionError("Hardtanh inplace must be boolean")
    if inplace:
        _inplace(ctx, source, node)
    ref = ctx.tensor(source)
    # Preserve the existing Q28 paths when clipping is exactly ReLU or ReLU6.
    if type(low) in (int, float) and low == 0 and (
            high is None or (type(high) in (int, float) and high == 6)):
        ctx.add(node, "relu" if high is None else "relu6", [ref], {}, {})
        return
    ctx.add(node, "clamp", [ref], {"min": low, "max": high}, {})


def _module(ctx, node, module):
    kind = type(module)
    if kind is nn.MultiheadAttention:
        raise ConversionError("Unsupported PyTorch module MultiheadAttention")
    try:
        source = _bind(node, ("input",))["input"]
    except ConversionError as exc:
        raise ConversionError(f"{kind.__name__}: {exc}") from exc
    if kind in (nn.PixelShuffle, nn.PixelUnshuffle):
        inverse = kind is nn.PixelUnshuffle
        factor = module.downscale_factor if inverse else module.upscale_factor
        graph_partitions.pixel_shuffle(ctx, node, source, factor, inverse=inverse)
    elif kind is nn.ChannelShuffle:
        graph_partitions.channel_shuffle(ctx, node, ctx.tensor(source), module.groups)
    elif kind in (nn.Conv1d, nn.Conv2d):
        rank = 1 if kind is nn.Conv1d else 2
        lower.convolution(ctx, node, rank, source, module.weight, module.bias,
                          module.stride, module.padding, module.dilation,
                          module.groups, module.padding_mode)
    elif kind in _PADDING_TYPES:
        lower.pad_tensor(ctx, node, ctx.tensor(source), module.padding,
                         _PADDING_TYPES[kind], getattr(module, "value", None))
    elif kind in (nn.Upsample, nn.UpsamplingNearest2d, nn.UpsamplingBilinear2d):
        _resize(ctx, node, source, module.size, module.scale_factor, module.mode,
                module.align_corners, getattr(module, "recompute_scale_factor", None))
    elif kind is nn.Linear:
        lower.weighted(ctx, node, "linear", ctx.tensor(source), module.weight,
                       module.bias, {})
    elif kind in (nn.Softmax, nn.LogSoftmax, nn.Softmax2d):
        op = "log_softmax" if kind is nn.LogSoftmax else "softmax"
        _probability(ctx, node, op, source,
                     -3 if kind is nn.Softmax2d else module.dim)
    elif kind is nn.Hardtanh:
        _clamp(ctx, node, source, module.min_val, module.max_val, module.inplace)
    elif kind in (nn.BatchNorm1d, nn.BatchNorm2d,
                  nn.InstanceNorm1d, nn.InstanceNorm2d):
        _norm_module(ctx, node, module, source)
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
        options = {k: getattr(module, k) for k in names if k != "input"}
        _pool(ctx, node, op, source, options)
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
    if not graph_partitions.defer_groups(ctx, node, ref, sizes):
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
    if node.target in (torch.transpose, "transpose", torch.swapdims, "swapdims",
                       torch.swapaxes, "swapaxes"):
        aliases = {"axis0": "dim0", "axis1": "dim1"}
        a = _bind(node, ("input", "dim0", "dim1"), aliases=aliases)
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
    defaults = {"alpha": 1} if op in ("add", "sub") else {}
    if node.target in (torch.mul, torch.multiply, torch.add, torch.sub, torch.subtract):
        defaults["out"] = None
    args = _bind(node, ("input", "other", *defaults), defaults)
    if args.get("out") is not None:
        raise ConversionError("A caller-supplied output tensor is unsupported")
    alpha = args.get("alpha", 1)
    if type(alpha) not in (int, float) or alpha != 1:
        raise ConversionError("Add and subtract require alpha=1")
    left, right = args["input"], args["other"]
    inplace = node.target in (operator.iadd, operator.imul, operator.isub,
                              "add_", "mul_", "multiply_", "sub_", "subtract_")
    if inplace:
        _inplace(ctx, left, node)
    # Store the live tensor first, preserving the order of subtraction.
    if not isinstance(left, Node) or left in ctx.constants:
        left, right = right, left
        if op == "sub":
            op = "rsub"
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
    if op == "negative":
        op = "neg"
    defaults = _ACTIVATION_DEFAULTS.get(op, {}).copy()
    if target in (torch.abs, torch.absolute):
        defaults["out"] = None
    if op in _INPLACE_ACTIVATIONS and target in (F.relu, F.relu6, F.silu, F.hardsigmoid,
                                               F.hardswish, F.leaky_relu, F.elu, F.selu, F.mish):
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
        return [_constant(ctx, axis) for axis in lower.axes(value, rank)]

    attrs = dict(size=axes(size), scale_factor=axes(scale_factor), mode=mode,
                 align_corners=align_corners, recompute_scale_factor=recompute_scale_factor,
                 antialias=antialias)
    ctx.add(node, "resize", [ref], attrs, {})


_COMPARISONS = {fn: op for op in ("lt", "le", "gt", "ge", "eq", "ne")
                for fn in (getattr(operator, op), getattr(torch, op), op)}


def _function(ctx, node):
    target = node.target
    depth = sys.modules.get("torchvision.ops.stochastic_depth")
    if depth is not None and target is getattr(depth, "stochastic_depth", None):
        args = _bind(node, ("input", "p", "mode", "training"), dict(training=True))
        if (args["training"] is not False or args["mode"] not in ("row", "batch")
                or type(args["p"]) not in (float, int) or not 0 <= args["p"] <= 1):
            raise ConversionError("Only evaluation-mode stochastic depth is supported")
        # In eval the operator returns its input tensor, including aliasing.
        source = args["input"]
        ref = ctx.tensor(source)
        if set(source.users) != {node}:
            ctx.shared_values.add(ref)
        ctx.refs[node] = ref
    elif target in (torch.chunk, "chunk", torch.split, "split"):
        chunk = target in (torch.chunk, "chunk")
        aliases = {"tensor": "input", "split_size_or_sections": "size",
                   "split_size": "size", "chunks": "size"}
        args = _bind(node, ("input", "size", "dim"), dict(dim=0), aliases)
        graph_partitions.partition(ctx, node, args["input"], args["size"], args["dim"], chunk=chunk)
    elif target in (F.pixel_shuffle, F.pixel_unshuffle):
        inverse = target is F.pixel_unshuffle
        factor = "downscale_factor" if inverse else "upscale_factor"
        args = _bind(node, ("input", factor))
        graph_partitions.pixel_shuffle(ctx, node, args["input"], args[factor], inverse=inverse)
    elif target is torch.channel_shuffle:
        args = _bind(node, ("input", "groups"))
        graph_partitions.channel_shuffle(ctx, node, ctx.tensor(args["input"]), args["groups"])
    elif target in _COMPARISONS:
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
    elif (target in _PROBABILITY_CALLS or target in _REDUCTION_CALLS
          or target in _INDEXED_REDUCTIONS):
        _axis_function(ctx, node)
    elif target in (F.batch_norm, F.instance_norm):
        _norm_function(ctx, node)
    elif target in (F.layer_norm, F.group_norm):
        layer = target is F.layer_norm
        field = "normalized_shape" if layer else "num_groups"
        args = _bind(node, ("input", field, "weight", "bias", "eps"),
                     dict(weight=None, bias=None, eps=1e-5))
        params = {k: _constant(ctx, args[k]) for k in ("weight", "bias") if args[k] is not None}
        attrs = {field: _constant(ctx, args[field]), "eps": args["eps"]}
        ctx.add(node, "layernorm" if layer else "groupnorm",
                [ctx.tensor(args["input"])], attrs, params)
    elif target is F.pad:
        args = _bind(node, ("input", "pad", "mode", "value"),
                     dict(mode="constant", value=None))
        padding = _constant(ctx, args["pad"])
        if isinstance(padding, (list, tuple)):
            padding = [_constant(ctx, n) for n in padding]
        lower.pad_tensor(ctx, node, ctx.tensor(args["input"]), padding,
                         args["mode"], args["value"])
    elif target is F.interpolate:
        defaults = dict(size=None, scale_factor=None, mode="nearest", align_corners=None,
                        recompute_scale_factor=None, antialias=False)
        args = _bind(node, ("input", *defaults), defaults)
        _resize(ctx, node, args.pop("input"), **args)
    elif target in (torch.clamp, torch.clip, "clamp", "clip"):
        args = _bind(node, ("input", "min", "max"), dict(min=None, max=None))
        _clamp(ctx, node, args["input"], args["min"], args["max"])
    elif target is F.hardtanh:
        args = _bind(node, ("input", "min_val", "max_val", "inplace"),
                     dict(min_val=-1.0, max_val=1.0, inplace=False))
        _clamp(ctx, node, args["input"], args["min_val"], args["max_val"],
               args["inplace"])
    elif target in (operator.add, operator.iadd, torch.add, "add", "add_"):
        _binary(ctx, node, "add")
    elif target in (operator.sub, operator.isub, torch.sub, torch.subtract,
                    "sub", "subtract", "sub_", "subtract_"):
        _binary(ctx, node, "sub")
    elif target in (operator.mul, operator.imul, torch.mul, torch.multiply, "mul", "mul_",
                    "multiply", "multiply_"):
        _binary(ctx, node, "mul")
    elif target in (torch.cat, torch.concat, torch.concatenate, torch.stack):
        a = _bind(node, ("tensors", "dim", "out"), dict(dim=0, out=None), {"axis": "dim"})
        if a["out"] is not None:
            raise ConversionError("Concatenation into a caller-supplied out tensor is unsupported")
        if not isinstance(a["tensors"], (list, tuple)) or not a["tensors"]:
            raise ConversionError("Concatenation needs a nonempty list of tensors")
        refs = [ctx.tensor(tensor) for tensor in a["tensors"]]
        shape = ctx.shape(refs[0])
        stack = target is torch.stack
        axis = _axis(a["dim"], len(shape) + int(stack))
        if stack:
            if any(ctx.shape(ref) != shape for ref in refs):
                raise ConversionError("Stack requires identical input shapes")
            expanded = [*shape[:axis], 1, *shape[axis:]]
            refs = [ctx.add(node, "reshape", [ref], {"shape": expanded}, {})
                    for ref in refs]
        ctx.add(node, "concat", refs, {"dim": axis}, {})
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
    elif target in (torch.transpose, torch.permute, "transpose", "permute",
                    torch.swapaxes, torch.swapdims, "swapaxes", "swapdims"):
        _permute(ctx, node)
    elif target == "contiguous":
        a = _bind(node, ("input", "memory_format"), dict(memory_format=torch.contiguous_format))
        if a["memory_format"] != torch.contiguous_format:
            raise ConversionError("Only standard contiguous tensor layout is supported")
        ctx.add(node, "identity", [ctx.tensor(a["input"])], {}, {})
    elif target in _UNARY_FUNCTIONS or target in ("relu", "relu_", "sigmoid", "tanh", "neg", "negative",
                                                   "abs", "abs_", "absolute", "absolute_"):
        _unary(ctx, node)
    elif target in (F.dropout, F.dropout1d, F.dropout2d):
        a = _bind(node, ("input", "p", "training", "inplace"), dict(p=0.5, training=True, inplace=False))
        if a["training"] is not False:
            raise ConversionError("Dropout requires training=False")
        ctx.add(node, "identity", [ctx.tensor(a["input"])], {}, {})
    elif target in _POOL_FUNCTIONS or target in _INDEXED_POOLS:
        op = _INDEXED_POOLS.get(target) or _POOL_FUNCTIONS[target]
        a = _bind(node, *_pool_signature(op))
        _pool(ctx, node, op, a["input"], a)
    elif target is F.linear:
        a = _bind(node, ("input", "weight", "bias"), dict(bias=None))
        lower.weighted(ctx, node, "linear", ctx.tensor(a["input"]),
                       _constant(ctx, a["weight"]), _constant(ctx, a["bias"]), {})
    elif target in (F.conv1d, F.conv2d):
        a = _bind(node, ("input", "weight", "bias", "stride", "padding", "dilation", "groups"),
                  dict(bias=None, stride=1, padding=0, dilation=1, groups=1))
        rank = 1 if target is F.conv1d else 2
        w = _constant(ctx, a["weight"])
        lower.convolution(ctx, node, rank, a["input"], w, _constant(ctx, a["bias"]),
                          a["stride"], a["padding"], a["dilation"], a["groups"])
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
    if project_pair(ctx, node) or graph_partitions.project_partition(ctx, node) or _shape_constant(ctx, node):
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
