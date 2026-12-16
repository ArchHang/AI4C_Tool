"""Budget-driven static Q28 expansion followed by a private depthwise reader."""

from dataclasses import dataclass
from math import prod

from .model_types import ModelSpec


@dataclass(frozen=True)
class ChannelTile:
    """A block contains full spatial planes, including the last partial block."""

    reader: int
    block: int
    plane: int
    filter_stride: int
    kernel: int
    output_plane: int


def candidates(spec: ModelSpec, plan, block: int) -> dict[int, ChannelTile]:
    """Keep the scale axes, convolution windows, fused tails and dot order fixed."""
    nodes = spec.metadata["nodes"]
    eligible = {}
    for i, edge in plan.q28.items():
        j = edge.consumer
        direct = i == plan.input_consumer and plan.direct_input
        if j not in plan.q28 or (not direct and i not in plan.encoded_inputs):
            continue
        up, down = nodes[i], nodes[j]
        if up["op"] not in ("conv1d", "conv2d") or up["op"] != down["op"]:
            continue
        producer, reader = plan.integer_units[i], plan.integer_units[j]
        if (producer.readers != (j,) or producer.end + 1 != j
                or down["inputs"] != [producer.end] or plan.encoded_inputs.get(j) != i
                or any(unit.skip is not None or unit.lookup is not None
                       for unit in (producer, reader))
                or edge.pool is not None or plan.q28[j].pool is not None):
            continue
        _, channels, *spatial = up["shape"]
        expand = spec.arrays[up["params"]["weight"]].shape
        depthwise = spec.arrays[down["params"]["weight"]].shape
        if (up["shape"][0] != 1 or up["attrs"]["groups"] != 1
                or expand[1] >= channels
                or channels <= block or channels != down["attrs"]["groups"]
                or down["shape"][1] != channels):
            continue
        eligible[i] = ChannelTile(j, block, prod(spatial), prod(expand[1:]),
                                  prod(depthwise[2:]), prod(down["shape"][2:]))
    return eligible


def stage(nodes, i, plan, names, src, scratch, dst) -> str:
    """Reuse regular Q28 kernels, shifting their row and filter pointers together."""
    tile = plan.channel_tiles[i]
    j = tile.reader
    total = nodes[i]["shape"][1]
    up = names[nodes[i]["params"]["weight"]] + "_q"
    down = names[nodes[j]["params"]["weight"]] + "_q"
    return f"""/* 每次只保存一组扩张通道。逐通道卷积立即读取，输出按原通道顺序写回。 */
for (int32_t c = 0; c < {total}; c += {tile.block}) {{
    const int32_t remaining = {total} - c;
    const int32_t width = remaining < {tile.block} ? remaining : {tile.block};
    graph_conv_t up = graph_cfg_{i};
    graph_conv_t down = graph_cfg_{j};
    const graph_q28_filter_t first = {{
        .weights = {up} + c * {tile.filter_stride}, .rows = q28_rows_{i} + 2 * c,
        .relu = {int(plan.q28[i].relu)}
    }};
    const graph_q28_filter_t second = {{
        .weights = {down} + c * {tile.kernel}, .rows = q28_rows_{j} + 2 * c,
        .relu = {int(plan.q28[j].relu)}
    }};
    const graph_q28_target_t temporary = {{.data = {scratch}}};
    const graph_q28_target_t result = {{.data = {dst} + c * {tile.output_plane}}};

    up.outputs = width;
    down.inputs = width;
    down.outputs = width;
    down.groups = width;

    graph_q28_conv(&up, {src}, &first, temporary);
    graph_q28_conv(&down, temporary.data, &second, result);
}}"""
