"""Eliminate proven real-zero depthwise outputs with private pointwise connections."""

from __future__ import annotations

import collections
from dataclasses import replace

import numpy as np

from .lite_graph import Conv, Node, Tensor


def _select(conv: Conv, keep: np.ndarray) -> Conv:
    """Keep one output filter, bias and requantization tuple together."""
    return replace(
        conv,
        weights=conv.weights[keep],
        bias=conv.bias[keep],
        multiplier=tuple(conv.multiplier[i] for i in keep),
    )


def _consume(node: Node, source: Tensor, keep: np.ndarray, drop: np.ndarray) -> Node:
    """Remove input columns while preserving folded zero-point compensation.

    Each removed value, including spatial padding, was exactly the input
    zero code. Reinsert its constant dot term into the already folded bias.
    The new absolute bound cannot increase since |zero| <= 128.
    """
    conv = node.conv
    assert conv is not None
    correction = conv.weights[:, :, :, drop].sum(axis=(1, 2, 3), dtype=np.int64)
    bias = conv.bias + source.zero * correction
    bias[[multiplier == 0 for multiplier, _ in conv.multiplier]] = 0
    updated = replace(conv, weights=conv.weights[:, :, :, keep], bias=bias)
    return replace(node, inputs=(source,), conv=updated)


def _limits(node: Node, lower: int | np.ndarray, upper: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Propagate inclusive byte bounds through a monotone, right-shift-only filter.

    Ordinary convolution uses the whole input code domain. Depthwise rows
    each receive a separate interval including the padding code. Keep the
    same two rounding steps as lite_quantize, including negative half ties.
    """
    conv = node.conv
    assert conv is not None and conv.right_only
    rows = conv.weights.reshape(node.output.c, -1)
    positive = np.maximum(rows, 0).sum(axis=1, dtype=np.int64)
    negative = np.minimum(rows, 0).sum(axis=1, dtype=np.int64)
    factors = np.asarray(conv.multiplier, dtype=np.int64)
    gain = factors[:, 0]
    shift = np.where(gain == 0, 1, -factors[:, 1])
    half = np.left_shift(np.int64(1), shift - 1)

    def encode(value: np.ndarray) -> np.ndarray:
        # The importer proves |value| < 2^30 and 1 <= shift <= 31.
        high = (value * gain + (1 << 30)) >> 31
        result = (high + (high >> 31) + half) >> shift
        return np.clip(result + node.output.zero, node.low, node.high)

    low = encode(conv.bias + lower * positive + upper * negative)
    high = encode(conv.bias + upper * positive + lower * negative)
    return low, high


def compact(nodes: list[Node]) -> tuple[list[Node], list[dict]]:
    """Remove only channels with a proof of zero, in complete four-byte groups.

    Requires a validated graph. A convolution, a multiplier-one depthwise
    operation and a second convolution must form an isolated chain. The last
    convolution can in turn produce the input for a subsequent chain.
    """
    uses = collections.Counter(t.key for node in nodes for t in node.inputs)
    result = nodes.copy()
    records = []
    for i in range(len(result) - 2):
        first, depth, last = result[i : i + 3]
        if (
            (first.op, depth.op, last.op) != ("conv", "depth", "conv")
            or depth.inputs != (first.output,)
            or last.inputs != (depth.output,)
            or uses[first.output.key] != 1
            or uses[depth.output.key] != 1
            or first.output.c != depth.output.c
            or not depth.low <= depth.output.zero <= depth.high
        ):
            continue

        a, b = first.conv, depth.conv
        assert a is not None and b is not None
        zero = np.array([m == 0 for m, _ in b.multiplier])
        zero |= (b.bias == 0) & ~np.any(b.weights, axis=(1, 2, 3))
        if a.right_only and b.right_only:
            low, high = _limits(first, -128, 127)
            pad = first.output.zero
            low, high = _limits(depth, np.minimum(low, pad), np.maximum(high, pad))
            zero |= (low == depth.output.zero) & (high == depth.output.zero)
        eligible = np.flatnonzero(zero)
        count = min(eligible.size, depth.output.c - 1) // 4 * 4
        if not count:
            continue

        drop = eligible[:count]
        keep = np.delete(np.arange(depth.output.c), drop)
        mid = replace(first.output, c=int(keep.size))
        out = replace(depth.output, c=int(keep.size))
        result[i] = replace(first, output=mid, conv=_select(a, keep))
        result[i + 1] = replace(depth, inputs=(mid,), output=out, conv=_select(b, keep))
        result[i + 2] = _consume(last, out, keep, drop)
        records.append(
            {
                "producer": mid.key,
                "depth": out.key,
                "consumer": last.output.key,
                "removed": drop.tolist(),
            }
        )
    return result, records
