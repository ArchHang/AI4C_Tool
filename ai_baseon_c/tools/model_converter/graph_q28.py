"""Select INT8 connections and lower convolutions and projections to Q28."""

from collections import Counter
from dataclasses import dataclass, replace
from math import prod

import numpy as np

from . import graph_integer
from .graph_plan import AFFINE, CONVOLUTIONS, VIEWS, GraphPlan, make_plan
from .schema import ConversionError, ModelSpec


@dataclass(frozen=True)
class Edge:
    """Fixed-point projection and its first downstream reader."""

    consumer: int
    batchnorm: int | None
    relu: bool
    pool: int | None
    activation: str = "identity"


def _supported_pool(node, source):
    attrs = node["attrs"]
    dims = len(attrs["kernel_size"])
    if not (tuple(attrs["kernel_size"]) == tuple(attrs["stride"]) == (2,) * dims
            and not any(attrs["padding"]) and not attrs.get("ceil_mode")
            and all(d == 1 for d in attrs.get("dilation", (1,)))):
        return False
    # Only completed windows feed the dynamic range. Odd tails are ignored.
    return len(source["shape"]) == dims + 2


def _dynamic_edge(nodes, index, uses, plan):
    if index in plan.floating or index in plan.per_channel:
        return None, "requires a single INT8 input scale"
    if uses[index] == 1 and index + 1 == len(nodes):
        return None, "model output"
    cursor = index
    bn = pool = None
    activation = "identity"
    while True:
        if uses[cursor] != 1:
            return None, "multiple readers"
        if cursor + 1 == len(nodes):
            return None, "model output"
        cursor += 1
        node = nodes[cursor]
        if node["inputs"] != [cursor - 1]:
            return None, "branch or non-adjacent use"
        op = node["op"]
        if op in AFFINE:
            if cursor in plan.floating or cursor in plan.per_channel:
                return None, "next layer requires float or per-channel inputs"
            positive = activation in ("relu", "relu6", "hardsigmoid")
            return Edge(cursor, bn, positive, pool, activation), ""
        if op == "batchnorm" and cursor == index + 1 and nodes[index]["op"] != "linear":
            bn = cursor
        elif (op in ("relu", "relu6", "abs", "silu", "hardsigmoid", "hardswish")
              and activation == "identity" and pool is None):
            activation = op
        elif op in ("maxpool1d", "maxpool2d") and pool is None:
            if nodes[index]["op"] == "linear":
                return None, "pool axes differ from the projection"
            if (activation not in ("identity", "relu", "relu6", "hardsigmoid")
                    or not _supported_pool(node, nodes[cursor - 1])):
                return None, "pool geometry or non-monotonic activation"
            if nodes[cursor - 1]["shape"] != nodes[index]["shape"]:
                return None, "pool axes differ from the convolution"
            pool = cursor
        elif op not in VIEWS:
            return None, f"{op} requires a floating boundary"


def available(spec: ModelSpec, static: bool, depthwise: str) -> bool:
    """Check Studio eligibility without loading data or quantizing weights."""
    nodes = spec.metadata["nodes"]
    uses = Counter(s for node in nodes for s in node["inputs"])
    uses[spec.metadata["output"]] += 1
    plan = make_plan(spec, "int8", depthwise == "fp32", depthwise == "channel")
    if static:
        return bool(graph_integer.select_units(spec, plan))
    return any(_dynamic_edge(nodes, i, uses, plan)[0] is not None
               for i, node in enumerate(nodes) if node["op"] in AFFINE)


def _static_pool(nodes, index, units):
    """Find a private, monotone projection followed by a compatible maximum.

    Keep both units in the calibration graph. MaxPool must preserve the
    upstream scale, even when the generated kernel skips the full tensor.
    """
    unit = units[index]
    if (nodes[index]["op"] not in CONVOLUTIONS or len(unit.readers) != 1
            or unit.lookup is not None or unit.skip is not None):
        return None
    pool = unit.readers[0]
    if pool != unit.end + 1 or pool not in units or not units[pool].maximum:
        return None
    if nodes[unit.end]["shape"] != nodes[index]["shape"]:
        return None
    return pool


def select(spec: ModelSpec, plan: GraphPlan, enabled: bool, precision: str) -> GraphPlan:
    """Preserve the original FP32 schedule and change only safe INT8 edges."""
    if type(enabled) is not bool or (enabled and precision not in ("int8", "both")):
        raise ConversionError("q28 requires a boolean switch and an INT8 graph")
    if not enabled:
        return plan
    nodes = spec.metadata["nodes"]
    uses = Counter(s for node in nodes for s in node["inputs"])
    uses[spec.metadata["output"]] += 1
    edges, skipped = {}, {}
    units = graph_integer.select_units(spec, plan) if plan.scales else {}
    for i, node in enumerate(nodes):
        if node["op"] not in AFFINE:
            continue
        if plan.scales:
            if i in units:
                unit = units[i]
                relu = units[unit.readers[0]].relu if unit.skip is not None else unit.relu
                pool = _static_pool(nodes, i, units)
                edges[i] = Edge(unit.readers[0], unit.bn, relu, pool)
            else:
                skipped[i] = ("model output" if i == spec.metadata["output"] else
                              "float output or incompatible reader/scale")
            continue
        edge, reason = _dynamic_edge(nodes, i, uses, plan)
        if edge is None:
            skipped[i] = reason
        else:
            edges[i] = edge
    if not edges:
        raise ConversionError("没有可用的 Q28 层间连接。请检查分支、激活与池化条件，或选择浮点重定标。")
    consumers = {edge.consumer for edge in edges.values()}
    peaks = {i: j for i, j in plan.peaks.items() if j not in consumers}
    # A byte input has its own arena lifetime. It cannot share the transient
    # encoder buffer with a later floating-input layer.
    byte_sources = {u.end for u in units.values()}
    reused = {j: i for j, i in plan.reused.items()
              if nodes[i]["inputs"][0] not in byte_sources
              and nodes[j]["inputs"][0] not in byte_sources}
    return replace(plan, q28=edges, q28_skips=skipped, peaks=peaks,
                   integer_units=units, reused=reused)


def describe(spec: ModelSpec, plan: GraphPlan) -> dict:
    """Explain integer segments and the float boundaries in the manifest."""
    if not plan.q28:
        return {}
    nodes = spec.metadata["nodes"]
    paths = (graph_integer.paths(nodes, plan) if plan.integer_units else
             [[nodes[j]["name"] for j in range(i, edge.consumer + 1)]
              for i, edge in plan.q28.items()])
    return {"q28": {
        "mode": "static" if plan.scales else "dynamic",
        "fraction_bits": 28,
        **({"dynamic_buffers": dynamic_buffers(spec, plan)} if not plan.scales else {}),
        "range": [-127, 127],
        "fused_residuals": [nodes[i]["name"] for i in plan.merged_sums],
        **({"fused_max_pools": {nodes[i]["name"]: nodes[j]["name"]
                                for i, j in plan.fused_max_pools.items()}}
           if plan.scales else {}),
        "paths": paths,
        "lookup_entries": {nodes[u.lookup]["name"]: 2 * graph_integer.LUT_RADIUS + 1
                           for u in plan.integer_units.values() if u.lookup is not None},
        "integer_operators": [nodes[i]["name"] for i in sorted(
            set(plan.q28) | set(plan.integer_units) | plan.encoded_tail | plan.encoded_pools)],
        "float_boundaries": {nodes[i]["name"]: why for i, why in plan.q28_skips.items()},
    }}


def static_rows(spec: ModelSpec, plan: GraphPlan, index: int, weights: np.ndarray,
                sy: float | np.ndarray, residual: float) -> tuple[np.ndarray, float | np.ndarray]:
    """Fold per-channel BN and bias. Reject unsafe sums before emitting C."""
    nodes = spec.metadata["nodes"]
    params = nodes[index]["params"]
    edge = plan.q28[index]
    sx = plan.scales[index].astype(np.float64)
    if sx.size > 1:
        sx = np.repeat(sx, weights.size // sx.size)
    gain = weights.astype(np.float64) * sx
    bias = np.zeros_like(gain)
    if "bias" in params:
        bias[:] = spec.arrays[params["bias"]]
    terms = prod(spec.arrays[params["weight"]].shape[1:])
    bound = terms * 127**2
    limit = np.finfo(np.float32).max
    safe = np.abs(gain) * bound + np.abs(bias) < limit
    if edge.batchnorm is not None:
        bn = nodes[edge.batchnorm]["params"]
        factor = spec.arrays[bn["scale"]].astype(np.float64)
        gain *= factor
        bias = bias * factor + spec.arrays[bn["offset"]]
    worst = np.abs(gain) * bound + np.abs(bias)
    safe &= worst < limit
    if not np.all(safe):
        raise ConversionError(f"Q28 overflow risk at {nodes[index]['name']}. "
                              "Reduce input magnitude or check FP32 parameters.")
    if plan.integer_units[index].hard_gate:
        # The nonnegative output code clamps x / 6 + 1/2 at both ends.
        gain /= 6.0
        bias = bias / 6.0 + 0.5
        worst = np.abs(gain) * bound + np.abs(bias)
    # A silent ReLU can give the next node a step of only 1e-12. Increase
    # that private step just enough to represent the entire int32 envelope.
    # Reserve room for both coefficient roundings and round the step upward.
    minimum = (worst + 127 * residual) * (1 << 28) / (8.0e18 - bound - 128)
    floor = np.nextafter(minimum.astype(np.float32), np.float32(np.inf))
    if np.ndim(sy):
        sy = np.maximum(sy, floor)
        divisor = sy[:, None]
    else:
        sy = max(float(sy), float(floor.max()))
        divisor = sy
    rows = np.rint(np.column_stack((gain, bias)) / divisor * (1 << 28))
    # Leave headroom for rounding the bound itself, even on binary64 hosts.
    maximum = np.abs(rows[:, 0]) * bound + np.abs(rows[:, 1])
    if residual:
        maximum += round(residual * (1 << 28) / sy) * 127
    if not np.all(maximum < 9.0e18):
        raise ConversionError(f"Q28 overflow risk at {nodes[index]['name']}. "
                              "Check calibration data or use floating requantization.")
    return rows.astype(np.int64), sy


def compact_counts(plan: GraphPlan, counts: dict, precision: str) -> None:
    """Size the live byte prefix. The planner reserves wider INT32 writes separately."""
    if precision != "int8":
        return
    if plan.integer_units:
        for start, unit in plan.integer_units.items():
            edge = plan.q28.get(start)
            output = edge.pool if edge and edge.pool is not None else start
            words = (counts[output] + 3) // 4
            for i in range(start, unit.end + 1):
                counts[i] = words
        return
    for index, edge in plan.q28.items():
        # Each dynamic producer owns one byte tensor, including its fused tail.
        words = (counts[edge.consumer - 1] + 3) // 4
        for i in range(index, edge.consumer):
            counts[i] = words


def projection_macs(spec, index, edge):
    """Count dense MACs for one pass, excluding any discarded pooling tail."""
    nodes = spec.metadata["nodes"]
    node = nodes[index]
    weights = spec.arrays[node["params"]["weight"]]
    points = prod(node["shape"])
    if edge.pool is not None:
        pool = nodes[edge.pool]
        points = prod(pool["shape"]) * prod(pool["attrs"]["kernel_size"])
    return prod(weights.shape[1:]) * points


def dynamic_buffers(spec, plan):
    """Expose transient INT32 occupancy separately from live downstream bytes."""
    nodes = spec.metadata["nodes"]
    buffers = {}
    for i, edge in plan.q28.items():
        length = prod(nodes[edge.consumer - 1]["shape"])
        keep = i not in plan.recompute
        buffers[nodes[i]["name"]] = {
            "mode": "retain" if keep else "recompute",
            "dot_passes": 1 if keep else 2,
            "extra_macs": 0 if keep else projection_macs(spec, i, edge),
            "accumulator_bytes": length * 4 if keep else 0,
            "output_bytes": length,
            "activation": edge.activation,
        }
    return buffers


def codes(offset: int) -> str:
    """Address a byte view of the arena, whose offsets are expressed in floats."""
    return f"((int8_t *)(void *)workspace->arena + {offset * 4}u)"


def stage(nodes, index, plan, names, weights, src, offsets, step) -> str:
    """Emit a fused dot product with either dynamic or offline coefficients."""
    edge = plan.q28[index]
    params = nodes[index]["params"]
    relu = int(edge.relu)
    if plan.scales:
        lookup = ""
        if any(u.lookup is not None for u in plan.integer_units.values()):
            name = f"q28_lut_{index}" if plan.integer_units[index].lookup is not None else "NULL"
            lookup = f", {name}"
        fields = f"{weights}, q28_rows_{index}{lookup}, {relu}"
    else:
        bias = names[params["bias"]] if "bias" in params else "NULL"
        scale = offset = "NULL"
        if edge.batchnorm is not None:
            bn = nodes[edge.batchnorm]["params"]
            scale, offset = names[bn["scale"]], names[bn["offset"]]
        height = 0
        if edge.pool is not None:
            height = 2 if nodes[edge.pool]["op"] == "maxpool2d" else 1
        fields = (f"{weights}, {names[params['weight']]}_scale, {bias}, "
                  f"{scale}, {offset}, {height}, GRAPH_DYN_{edge.activation.upper()}, "
                  f"{int(index in plan.recompute)}, {relu}")
    config = f"static const graph_q28_filter_t fixed_{index} = {{\n    {fields}\n}};\n\n"
    dst = codes(offsets[index])
    if plan.scales and edge.pool is not None:
        rows = 2 if nodes[edge.pool]["op"] == "maxpool2d" else 1
        args = f"&graph_cfg_{index}, {src}, &fixed_{index}, {rows}, {dst}"
        return config + f"graph_q28_conv_max({args});"
    if plan.scales:
        fields = dst
        if plan.merged_sums:
            skip = plan.integer_units[index].skip
            if skip is None:
                fields += ", NULL, 0"
            else:
                fields += f", {codes(offsets[skip])}, q28_mix_{edge.consumer}[0]"
        dst = f"target_{index}"
        config += f"graph_q28_target_t {dst} = {{\n    {fields}\n}};\n\n"
    args = f"&graph_cfg_{index}, {src}, &fixed_{index}, {dst}"
    kernel = "linear" if nodes[index]["op"] == "linear" else "conv"
    if plan.scales:
        return config + f"graph_q28_{kernel}({args});"
    if step != "workspace->q28_step[0]":
        config += f"workspace->q28_step[0] = {step};\n"
    return (config + f"if (graph_q28_{kernel}({args}, workspace->q28_step) != CNN_NORMAL) {{\n"
            "    return CNN_DATA_EXCEPTION;\n}")
