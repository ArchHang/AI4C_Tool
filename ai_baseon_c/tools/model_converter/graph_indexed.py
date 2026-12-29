"""Lossless shared-column coding for full-plane dynamic INT8 pointwise kernels."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .model_types import ConversionError, ModelSpec
from .planning import DeploymentOptions
from .quantization import quantize_rows

if TYPE_CHECKING:
    from .graph_resources import GraphLayout


def encode(codes: np.ndarray, kept: int) -> tuple[np.ndarray, np.ndarray]:
    """Pack four adjacent output rows together. Include all nonzero columns, in order."""
    if codes.ndim != 4 or not codes.size or type(kept) is not int:
        raise ConversionError("Invalid shared-column tensor or row pitch")
    rows, columns = codes.shape[:2]
    if (codes.dtype != np.int8 or codes.shape != (rows, columns, 1, 1) or rows % 4
            or columns > 128 or not 0 < kept < columns or kept % 2 or np.any(codes == -128)):
        raise ConversionError("Invalid shared-column shape or weight bounds")
    groups = codes.reshape(-1, 4, columns)
    live = np.any(groups != 0, axis=1)
    if np.any(live.sum(axis=1) > kept):
        raise ConversionError("Indexed projection would discard nonzero weights")

    # Additional zeros after rounding are harmless. Pad to the same row pitch.
    selected = live | ((~live).cumsum(axis=1) <= (kept - live.sum(axis=1))[:, None])
    indices = np.nonzero(selected)[1].reshape(-1, kept)
    packed = np.take_along_axis(groups, indices[:, None, :], axis=2)
    return packed.reshape(rows, kept), indices.astype(np.int8)


def select(spec: ModelSpec, layout: GraphLayout, options: DeploymentOptions) -> GraphLayout:
    """Consider only complete INT32 planes with one input and one output scale."""
    plan = layout.plan
    if (options.optimize != "flash" or options.precision != "int8"
            or options.activation_policy != "dynamic" or not plan.q28 or plan.scales
            or options.weight_scaling != "maxabs" or options.calibration_method != "minmax"
            or plan.recurrent or plan.unsigned_head is not None or plan.dense_rows):
        return layout

    nodes = spec.metadata["nodes"]
    uses = Counter(k for node in nodes for k in node["params"].values())
    floating, quantized, _ = layout.kinds
    payload = layout.payload.copy()
    projections: dict[str, int] = {}
    report = {}
    for index, edge in plan.q28.items():
        node = nodes[index]
        if (node["op"] != "conv2d" or edge.pool is not None or index in plan.recompute
                or index in plan.compact_sums or index in plan.channel_links
                or index in plan.per_channel or index in plan.channel_offsets
                or index in plan.retention or index in plan.post_gates or index in plan.packed
                or index in plan.resize_convs or index in plan.channel_tiles or index in plan.pack_offsets
                or edge.activation not in ("identity", "relu", "hardswish")):
            continue
        attrs = node["attrs"]
        key = node["params"]["weight"]
        batch, rows, height, width = node["shape"]
        matrix = spec.arrays[key]
        columns = matrix.shape[1]
        plane = height * width
        if plane != 49 and (plane < 64 or plane % 16):
            continue
        if (batch != 1 or attrs["groups"] != 1 or any(attrs["padding"])
                or tuple(attrs["stride"]) != (1, 1) or matrix.shape != (rows, columns, 1, 1)
                or uses[key] != 1 or key in floating or key not in quantized
                or rows % 4 or columns % 4 or not 32 <= columns <= 128
                or matrix.size < 2048):
            continue
        # Reject dense layers before running a second quantization pass.
        if np.count_nonzero(matrix) > matrix.size // 2:
            continue
        codes = quantize_rows(matrix, "maxabs", options.mse_min_ratio, options.mse_steps,
                              numeric=plan.numeric)[0]
        live = np.any(codes.reshape(-1, 4, columns) != 0, axis=1)
        kept = int(live.sum(axis=1).max())
        kept += kept % 2
        if not 0 < kept <= columns // 2 or np.any(codes == -128):
            continue
        size = kept * (rows + rows // 4)
        payload[key] -= matrix.size - size
        projections[key] = kept
        report[node["name"]] = dict(columns=columns, kept=kept, outputs=rows, stored_bytes=size,
                                    executed_macs=kept * rows * height * width)

    before, after = sum(layout.payload.values()), sum(payload.values())
    # Small wins in the weight section can be outweighed by the second kernel.
    if not projections or before - after < 6144:
        return layout

    summary = dict(format="shared_columns_s8_v1", layers=report, saved_bytes=before - after)
    return replace(layout, plan=replace(plan, indexed_cols=projections), payload=payload,
                   memory=dict(layout.memory, parameter_array_bytes=after),
                   locations=dict(layout.locations, indexed_pointwise=summary))
