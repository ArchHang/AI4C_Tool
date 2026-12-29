"""Plan lossless bitmap coding for independent, row-major INT8 linear weights."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from .graph_ops import AFFINE
from .model_types import ConversionError, ModelSpec
from .planning import DeploymentOptions
from .quantization import quantize_rows

if TYPE_CHECKING:
    from .graph_resources import GraphLayout

# A matrix is only worth decoding if it is a small fraction of the network's dots.
_MIN_ELEMENTS = 32768
_MAX_SHARE_DENOMINATOR = 20


def block_columns(width: int) -> int:
    """Keep each mask and its signed payload inside one row."""
    return 32 if width % 32 == 0 else 16


def encode(codes: np.ndarray) -> np.ndarray:
    """Interleave little-bit-order masks and nonzero bytes without padding."""
    if codes.dtype != np.int8 or codes.ndim != 2 or not codes.size or codes.shape[1] % 16:
        raise ConversionError("Bitmap storage requires nonempty INT8 rows in groups of 16")

    width = block_columns(codes.shape[1])
    blocks = codes.reshape(-1, width)
    stream = np.empty(codes.size // 8 + np.count_nonzero(codes), dtype=np.int8)
    offset = 0
    # Bound temporary allocations even when a model has a very wide classifier.
    for start in range(0, len(blocks), 4096):
        values = blocks[start:start + 4096]
        occupied = values != 0
        masks = np.packbits(occupied, axis=1, bitorder="little").view(np.int8)
        keep = np.concatenate((np.ones(masks.shape, dtype=bool), occupied), axis=1)
        packed = np.concatenate((masks, values), axis=1)[keep]
        stream[offset:offset + packed.size] = packed
        offset += packed.size

    if offset != stream.size:
        raise ConversionError("Sparse weight stream length mismatch")
    return stream


def decode_tables() -> str:
    """Generate the NEON table indices and byte advances once per translation unit."""
    ranks = []
    counts = []
    for mask in range(256):
        count = 0
        row = []
        for column in range(8):
            present = mask & (1 << column)
            row.append(str(count) if present else "-1")
            count += int(bool(present))
        ranks.append("    {" + ", ".join(row) + "},")
        counts.append(str(count))

    lines = ["static const int8_t graph_sparse_rank[256][8] = {", *ranks, "};", "",
             "static const uint8_t graph_sparse_count[256] = {"]
    lines.extend("    " + ", ".join(counts[i:i + 16]) + "," for i in range(0, 256, 16))
    return "\n".join([*lines, "};"])


def select(spec: ModelSpec, layout: GraphLayout, options: DeploymentOptions) -> GraphLayout:
    """Revise only the weight contract after graph and lifetime planning."""
    plan = layout.plan
    if (options.optimize != "flash" or options.precision != "int8"
            or options.activation_policy != "dynamic" or plan.recurrent
            or plan.unsigned_head is not None or plan.dense_rows
            or options.weight_scaling != "maxabs" or options.calibration_method != "minmax"):
        return layout

    nodes = spec.metadata["nodes"]
    uses = Counter(key for node in nodes for key in node.get("params", {}).values())
    floating, quantized, _ = layout.kinds
    payload = layout.payload.copy()
    streams = {}
    report = {}
    matrix_macs = 0
    for index, node in enumerate(nodes):
        if node["op"] != "linear" or index in plan.recompute:
            continue
        key = node["params"]["weight"]
        if uses[key] != 1 or key not in quantized or key in floating:
            continue
        matrix = spec.arrays[key]
        if (matrix.ndim != 2 or matrix.shape[1] % 16 or matrix.size < _MIN_ELEMENTS
                or prod(node["shape"]) != matrix.shape[0]):
            continue
        try:
            codes = quantize_rows(matrix, "maxabs", options.mse_min_ratio, options.mse_steps,
                                  numeric=plan.numeric)[0]
        except ValueError as error:
            raise ConversionError(str(error)) from error
        count = int(np.count_nonzero(codes))
        size = int(codes.size // 8 + count)
        # Only sufficiently sparse matrices amortize the decoder and its branches.
        if count * 4 > 3 * codes.size or size > np.iinfo(np.int32).max:
            continue
        payload[key] -= int(codes.size - size)
        matrix_macs += int(codes.size)
        streams[key] = size
        report[node["name"]] = {
            "elements": int(codes.size),
            "nonzeros": count,
            "block_columns": block_columns(matrix.shape[1]),
            "stored_bytes": size,
        }

    if not streams:
        return layout
    # These are conservative selection limits, not a target-independent latency bound.
    total_macs = sum(prod(node["shape"]) * prod(spec.arrays[node["params"]["weight"]].shape[1:])
                     for node in nodes if node["op"] in AFFINE)
    before, after = sum(layout.payload.values()), sum(payload.values())
    if matrix_macs * _MAX_SHARE_DENOMINATOR > total_macs or (before - after) * 20 < before:
        return layout

    memory = dict(layout.memory, parameter_array_bytes=after)
    summary = {"format": "block_bitmap_s8_v2", "layers": report, "saved_bytes": before - after,
               "matrix_macs": matrix_macs, "affine_macs": total_macs}
    locations = dict(layout.locations, sparse_linear=summary)
    return replace(layout, plan=replace(plan, sparse_fc=streams), payload=payload,
                   memory=memory, locations=locations)
