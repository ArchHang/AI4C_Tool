"""Lower PyTorch projections, borders, windows and normalization into graph IR."""

from math import isfinite, prod

import torch

from .model_types import ConversionError


def axes(value, rank: int) -> list:
    """Expand a spatial scalar to one entry per spatial axis."""
    return list(value) if isinstance(value, (tuple, list)) else [value] * rank


def weighted(ctx, node, op: str, ref: int, weight, bias, attrs: dict) -> None:
    """Record a constant convolution or linear projection."""
    params = {"weight": weight}
    if bias is not None:
        params["bias"] = bias
    if any(not isinstance(v, torch.Tensor) for v in params.values()):
        raise ConversionError("Convolution and Linear require constant tensor weights")
    ctx.add(node, op, [ref], attrs, params)


def pad_tensor(ctx, node, ref: int, pad, mode: str, value=None) -> int:
    """Preserve the PyTorch last-axis-first padding order."""
    if not isinstance(pad, (list, tuple)):
        raise ConversionError("Expected fixed left/right padding pairs")
    if mode == "constant" and value is None:
        value = 0.0
    if mode != "constant" and value == 0:
        value = None
    attrs = dict(pad=list(pad), mode=mode, value=value)
    return ctx.add(node, "pad", [ref], attrs, {})


def convolution(ctx, node, rank: int, source, weight, bias, stride, padding,
                dilation, groups, mode="zeros") -> None:
    """Keep symmetric zeros inside the kernel. Materialize other borders."""
    ref = ctx.tensor(source)
    dil = axes(dilation, rank)
    steps = axes(stride, rank)
    borders = []
    if isinstance(padding, str):
        if padding == "valid":
            padding = 0
        elif (padding == "same" and isinstance(weight, torch.Tensor)
              and weight.ndim == rank + 2):
            total = [(k - 1) * d for k, d in zip(weight.shape[2:], dil)]
            if steps != [1] * rank:
                raise ConversionError("Same padding requires unit stride")
            padding = [p // 2 for p in total]
            if any(p % 2 for p in total):
                for p in reversed(total):
                    borders.extend((p // 2, p - p // 2))
        else:
            raise ConversionError("Unsupported convolution padding")
    padding = axes(padding, rank)
    if not borders and mode != "zeros" and any(padding):
        for p in reversed(padding):
            borders.extend((p, p))
    if borders:
        kind = "constant" if mode == "zeros" else mode
        ref = pad_tensor(ctx, node, ref, borders, kind)
        padding = [0] * rank
    attrs = dict(stride=steps, padding=padding, dilation=dil, groups=groups)
    weighted(ctx, node, f"conv{rank}d", ref, weight, bias, attrs)


def pool(ctx, node, op: str, source, options: dict) -> None:
    """Turn equivalent half-size adaptive maxima into Q28-ready windows."""
    rank = int(op[-2])
    ref = ctx.tensor(source)
    if op.startswith("adaptive"):
        if options.get("return_indices", False) is not False:
            raise ConversionError("Adaptive pooling indices are unsupported")
        output = axes(options["output_size"], rank)
        spatial = ctx.shape(ref)[2:]
        if len(spatial) != rank or len(output) != rank:
            raise ConversionError("Adaptive pool has the wrong number of axes")
        size = [n if v is None else v for v, n in zip(output, spatial)]
        # floor(i*n/m) and ceil((i+1)*n/m) give exact, disjoint
        # pairs only if every spatial axis has n == 2*m.
        if (op.startswith("adaptivemax")
                and all(type(m) is int and n == 2 * m
                        for n, m in zip(spatial, size))):
            op = f"maxpool{rank}d"
            attrs = dict(kernel_size=[2] * rank, stride=[2] * rank,
                         padding=[0] * rank, dilation=[1] * rank,
                         ceil_mode=False)
        else:
            attrs = {"output_size": size}
    else:
        kernel = axes(options["kernel_size"], rank)
        stride = options["stride"]
        attrs = dict(kernel_size=kernel, padding=axes(options["padding"], rank),
                     stride=kernel if stride is None else axes(stride, rank),
                     ceil_mode=options["ceil_mode"])
        if op.startswith("max"):
            if options["return_indices"] is not False:
                raise ConversionError("Pooling indices are unsupported")
            attrs["dilation"] = axes(options["dilation"], rank)
        else:
            attrs.update(count_include_pad=options["count_include_pad"],
                         divisor_override=options.get("divisor_override"))
    ctx.add(node, op, [ref], attrs, {})


def fixed_norm(ctx, node, ref, mean, variance, weight, bias, eps) -> None:
    """Fold frozen inference statistics once, before quantization planning."""
    values = (mean, variance, weight, bias)
    channels = ctx.shape(ref)[1]
    if (mean is None or variance is None or type(eps) not in (int, float)
            or not isfinite(eps) or eps < 0):
        raise ConversionError("Normalization requires fixed inference statistics "
                              "and a finite non-negative epsilon")
    for value in values:
        if value is not None and (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32 or value.shape != (channels,)):
            raise ConversionError("Expected one fixed FP32 value per channel")
    scale = torch.rsqrt(variance + eps)
    if weight is not None:
        scale = scale * weight
    offset = -mean * scale
    if bias is not None:
        offset = offset + bias
    ctx.add(node, "batchnorm", [ref], {}, dict(scale=scale, offset=offset))


def instance_norm(ctx, node, ref, weight, bias, eps) -> None:
    """Per-example instance statistics equal one GroupNorm group per channel."""
    shape = ctx.shape(ref)
    if len(shape) not in (3, 4) or prod(shape[2:]) < 2:
        raise ConversionError("InstanceNorm needs at least two spatial elements")
    params = {k: v for k, v in (("weight", weight), ("bias", bias))
              if v is not None}
    ctx.add(node, "groupnorm", [ref], {"num_groups": shape[1], "eps": eps},
            params)
