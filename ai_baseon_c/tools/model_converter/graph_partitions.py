"""Lower static tensor partitions and channel permutations into the rank-4 IR."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from math import prod
from typing import Any

import torch
from torch.fx import Node

from .errors import ConversionError
from .recurrent_graph import _slice_attrs


@dataclass(frozen=True)
class _Partition:
    ref: int
    dim: int
    width: int
    sections: tuple[int, ...]


@dataclass(frozen=True)
class _GroupedView:
    ref: int
    groups: int
    transposed: bool = False
    contiguous: bool = False


def partition(ctx: Any, node: Node, source: Node, size: Any, dim: int, *, chunk: bool) -> None:
    """Keep a tuple descriptor. Only materialize the parts actually selected by FX."""
    ref = ctx.tensor(source)
    shape = ctx.shape(ref)
    if type(dim) is not int or not -len(shape) <= dim < len(shape):
        raise ConversionError("Invalid split dimension")
    dim %= len(shape)
    extent = shape[dim]
    if type(size) is int and size > 0:
        width = (extent + size - 1) // size if chunk else size
        ctx.refs[node] = _Partition(ref, dim, width, ())
    elif (not chunk and isinstance(size, (tuple, list))
          and all(type(v) is int and v > 0 for v in size) and sum(size) == extent):
        ctx.refs[node] = _Partition(ref, dim, 0, tuple(size))
    else:
        raise ConversionError("Expected a positive chunk count or fixed non-empty split sizes")


def _select(ctx: Any, node: Node, parts: _Partition) -> None:
    if (node.target is not operator.getitem or len(node.args) != 2
            or node.kwargs or type(node.args[1]) is not int):
        raise ConversionError("Select a split or chunk result with a fixed integer index")
    shape = ctx.shape(parts.ref)
    extent = shape[parts.dim]
    # torch.chunk can return fewer chunks than requested, with a short last chunk.
    count = len(parts.sections) or (extent + parts.width - 1) // parts.width
    index = node.args[1]
    if not -count <= index < count:
        raise ConversionError("Split or chunk index out of range")
    index %= count
    if parts.sections:
        start = sum(parts.sections[:index])
        stop = start + parts.sections[index]
    else:
        start = index * parts.width
        stop = min(start + parts.width, extent)
    axes = [slice(None)] * len(shape)
    axes[parts.dim] = slice(start, stop)
    ctx.add(node, "tensor_slice", [parts.ref], _slice_attrs(shape, tuple(axes)), {})


def channel_shuffle(ctx: Any, node: Node, ref: int, groups: int) -> None:
    """Collapse spatial axes, transpose the two channel axes and restore NCHW."""
    shape = ctx.shape(ref)
    if len(shape) < 3 or type(groups) is not int or groups < 1 or shape[1] % groups:
        raise ConversionError("Channel shuffle requires groups dividing the input channels")
    packed = [shape[0], groups, shape[1] // groups, prod(shape[2:])]
    grouped = ctx.add(node, "reshape", [ref], {"shape": packed}, {})
    swapped = ctx.add(node, "permute", [grouped], {"dims": [0, 2, 1, 3]}, {})
    ctx.add(node, "reshape", [swapped], {"shape": list(shape)}, {})


def defer_groups(ctx: Any, node: Node, ref: int, sizes: list[int]) -> bool:
    """A rank-5 intermediate may only escape through a proven channel shuffle."""
    shape = ctx.shape(ref)
    if (len(shape) != 4 or len(sizes) != 5 or sizes[0] != shape[0]
            or sizes[1] * sizes[2] != shape[1] or sizes[3:] != list(shape[2:])):
        return False
    ctx.refs[node] = _GroupedView(ref, sizes[1])
    return True


def project_partition(ctx: Any, node: Node) -> bool:
    """Handle uses before ordinary tensor lowering, rejecting ambiguous rank-5 views."""
    if not node.args or not isinstance(node.args[0], Node):
        return False
    descriptor = ctx.refs.get(node.args[0])
    if isinstance(descriptor, _Partition):
        _select(ctx, node, descriptor)
        return True
    if not isinstance(descriptor, _GroupedView):
        return False

    target, args = node.target, node.args[1:]
    if node.kwargs:
        raise ConversionError("Expected a positional channel-shuffle operation")
    if (not descriptor.transposed and target in (torch.transpose, "transpose")
            and len(args) == 2 and all(type(d) is int and -5 <= d < 5 for d in args)
            and {d % 5 for d in args} == {1, 2}):
        ctx.refs[node] = _GroupedView(descriptor.ref, descriptor.groups, True)
    elif descriptor.transposed and target == "contiguous" and not args:
        ctx.refs[node] = _GroupedView(descriptor.ref, descriptor.groups, True, True)
    elif (descriptor.transposed and (target in ("reshape", torch.reshape)
                                     or (target == "view" and descriptor.contiguous))):
        sizes = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
        shape = ctx.shape(descriptor.ref)
        if (len(sizes) != len(shape) or sizes.count(-1) > 1
                or any(type(v) is not int or v not in (-1, n) for v, n in zip(sizes, shape))):
            raise ConversionError("Channel shuffle must restore its original input shape")
        channel_shuffle(ctx, node, descriptor.ref, descriptor.groups)
    else:
        raise ConversionError("Only a channel shuffle can consume a grouped rank-5 view")
    return True


def spatial_steps(shape: list[int], block: int, *, inverse: bool = False,
                  dcr: bool = False) -> list[tuple[str, dict]]:
    """Express subpixel rearrangement as block transposes without a rank-6 buffer."""
    if len(shape) != 4 or type(block) is not int or block <= 0:
        raise ConversionError("Subpixel rearrangement requires NCHW and a positive block size")
    n, channels, h, w = shape
    square = block * block
    if inverse:
        if h % block or w % block:
            raise ConversionError("Spatial axes must be divisible by the block size")
        h, w = h // block, w // block
    else:
        if channels % square:
            raise ConversionError("Input channels must be divisible by the squared block size")
        channels //= square
    if block == 1:
        return [("identity", {})]

    # Forward order is [N,C,dy,dx,H,W] -> [N,C,H,W,dy,dx] -> [N,C,H,dy,W,dx].
    # Inverse steps use the opposite reshape and the inverse permutation.
    planes = n * channels
    steps = []
    if dcr and channels > 1:
        steps.append(([n, square, channels, h * w], [0, 2, 1, 3]))
    steps.extend([([planes, block, block, h * w], [0, 3, 1, 2]),
                  ([planes * h, w, block, block], [0, 2, 1, 3])])
    result = []
    for sizes, order in reversed(steps) if inverse else steps:
        if inverse:
            sizes = [sizes[i] for i in order]
            order = [order.index(i) for i in range(4)]
        result.extend([("reshape", {"shape": sizes}), ("permute", {"dims": order})])
    final = ([n, channels * square, h, w] if inverse
             else [n, channels, h * block, w * block])
    return [*result, ("reshape", {"shape": final})]


def pixel_shuffle(ctx: Any, node: Node, source: Node, factor: int, *, inverse: bool) -> None:
    ref = ctx.tensor(source)
    for op, attrs in spatial_steps(ctx.shape(ref), factor, inverse=inverse):
        ref = ctx.add(node, op, [ref], attrs, {})
