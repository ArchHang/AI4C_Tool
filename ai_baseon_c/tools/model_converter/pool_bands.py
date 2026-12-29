"""Tile unencoded convolution outputs and distribute spatial pools over channels."""

from __future__ import annotations

from math import prod

from .graph_ops import CONVOLUTIONS
from .graph_plan import Band, GraphPlan
from .model_types import ModelSpec


def candidates(
    spec: ModelSpec, plan: GraphPlan, readers: dict[int, list[int]]
) -> dict[int, Band]:
    """Prove each pool can be moved into its sole input's final write.

    A zero width means there is no convolution block. Each concatenand can
    be pooled straight into its disjoint slice of the smaller float tensor.
    """
    nodes = spec.metadata["nodes"]
    result = {}
    for i, node in enumerate(nodes):
        concat = node["op"] == "concat"
        if not concat and node["op"] not in CONVOLUTIONS:
            continue
        if node["shape"][0] != 1 or i in plan.dynamic_units or i in plan.floating:
            continue
        chain = plan.fused.get(i, ())
        if chain and (len(chain) != 1 or nodes[chain[0]]["op"] not in ("relu", "relu6")):
            continue
        last = chain[-1] if chain else i
        j = last + 1
        if j >= len(nodes) or readers.get(last) != [j]:
            continue
        pool = nodes[j]
        if (pool["op"] not in ("maxpool1d", "maxpool2d") or pool["inputs"] != [last]
                or j in plan.dynamic_units or any(pool["attrs"]["padding"])):
            continue

        plane = prod(node["shape"][2:])
        small = prod(pool["shape"][2:])
        channels = node["shape"][1]
        if small >= plane:
            continue
        if concat:
            sources = node["inputs"]
            if node["attrs"]["dim"] == 1 and 2 <= len(sources) <= 8 and min(sources) >= 0:
                result[i] = Band(j, channels, plane, small, 0, 0)
            continue

        # Keep complete groups of four output rows. Neither a grouped
        # convolution nor a deferred post-op has a slice-independent filter.
        width = 8
        if (i in plan.per_channel or i in plan.deferred or node["attrs"].get("groups", 1) != 1
                or channels % width or channels <= width):
            continue
        weights = prod(spec.arrays[node["params"]["weight"]].shape[1:])
        result[i] = Band(j, channels, plane, small, weights, width)
    return result


def slices(nodes: list, index: int, sources: list[str], dst: str, pool: int) -> str:
    """A spatial pool is independent of the order in which its channels are visited."""
    lines = ["{", f"    graph_pool_t pool = graph_cfg_{pool};", ""]
    offset = 0
    for source, value in zip(sources, nodes[index]["inputs"]):
        channels = nodes[value]["shape"][1]
        lines.extend([
            f"    pool.planes = {channels};",
            f"    graph_pool(&pool, {source}, {dst} + {offset}u);",
        ])
        offset += channels * prod(nodes[pool]["shape"][2:])
    return "\n".join([*lines, "}"])


def stage(band: Band, index: int, codes: str, step: str, dst: str, prefix: str) -> str:
    """Check all pre-pool values, including those a maximum could conceal."""
    return f"""{{
    graph_conv_t convolution = graph_cfg_{index};
    graph_pool_t pool = graph_cfg_{band.pool};

    /* 先检查完整卷积块，再以池化结果覆盖该块的前缀。 */
    convolution.outputs = {band.width};
    pool.planes = {band.width};
    for (size_t c = 0u; c < {band.channels}u; c += {band.width}u) {{
        graph_filter_int8_t slice = filter_{index};
        float *block = {dst} + c * {band.output_plane}u;

        slice.weights += c * {band.weights}u;
        slice.scales += c;
        if (slice.bias != NULL) {{
            slice.bias += c;
        }}

        graph_conv_int8(&convolution, {codes}, &slice, {step}, block);
        if ({prefix}_finite(block, {band.width * band.input_plane}u) != CNN_NORMAL) {{
            return CNN_DATA_EXCEPTION;
        }}

        graph_pool(&pool, block, block);
    }}
}}"""
