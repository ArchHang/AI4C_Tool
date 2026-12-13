"""Select private INT8 edges by operator semantics and lower their requantization."""

from collections import Counter
from dataclasses import dataclass, replace
from math import prod

import numpy as np

from .graph_plan import AFFINE, VIEWS, GraphPlan, make_plan
from .schema import ConversionError, ModelSpec


@dataclass(frozen=True)
class Edge:
    """A consecutive single-reader path. Views preserve byte order."""

    consumer: int
    batchnorm: int | None
    relu: bool
    pool: int | None


def _supported_pool(node, source, static):
    attrs = node["attrs"]
    dims = len(attrs["kernel_size"])
    if not (tuple(attrs["kernel_size"]) == tuple(attrs["stride"]) == (2,) * dims
            and not any(attrs["padding"]) and not attrs.get("ceil_mode")
            and all(d == 1 for d in attrs.get("dilation", (1,)))):
        return False
    # Dynamic peak detection precedes pooling. An ignored odd tail must
    # never determine the scale of the next layer.
    return static or all(n % 2 == 0 for n in source["shape"][-dims:])


def _candidate(nodes, index, uses, plan, static):
    if index in plan.floating or index in plan.per_channel:
        return None, "requires a single INT8 input scale"
    if uses[index] == 1 and index + 1 == len(nodes):
        return None, "model output"
    if nodes[index]["op"] == "linear" and not static:
        return None, "dynamic Linear uses row-specific weight scales"
    cursor = index
    bn = pool = None
    relu = False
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
            return Edge(cursor, bn, relu, pool), ""
        if op == "batchnorm" and cursor == index + 1 and nodes[index]["op"] != "linear":
            bn = cursor
        elif op == "relu" and not relu and pool is None:
            relu = True
        elif op in ("maxpool1d", "maxpool2d") and pool is None:
            if not _supported_pool(node, nodes[cursor - 1], static) or not (static or relu):
                return None, "pool geometry or signed dynamic peak"
            if not static and nodes[cursor - 1]["shape"] != nodes[index]["shape"]:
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
    return any(_candidate(nodes, i, uses, plan, static)[0] is not None
               for i, node in enumerate(nodes) if node["op"] in AFFINE)


def select(spec: ModelSpec, plan: GraphPlan, enabled: bool, precision: str) -> GraphPlan:
    """Preserve the original FP32 schedule and change only safe INT8 edges."""
    if type(enabled) is not bool or (enabled and precision == "fp32"):
        raise ConversionError("q28 requires a boolean switch and an INT8 graph")
    if not enabled:
        return plan
    nodes = spec.metadata["nodes"]
    uses = Counter(s for node in nodes for s in node["inputs"])
    uses[spec.metadata["output"]] += 1
    edges, skipped = {}, {}
    for i, node in enumerate(nodes):
        if node["op"] not in AFFINE:
            continue
        edge, reason = _candidate(nodes, i, uses, plan, bool(plan.scales))
        if edge is None:
            skipped[i] = reason
        else:
            edges[i] = edge
    if not edges:
        raise ConversionError("没有可用的 Q28 层间连接。请检查分支、激活与池化条件，或选择浮点重定标。")
    consumers = {edge.consumer for edge in edges.values()}
    peaks = {i: j for i, j in plan.peaks.items() if j not in consumers}
    return replace(plan, q28=edges, q28_skips=skipped, peaks=peaks)


def describe(spec: ModelSpec, plan: GraphPlan) -> dict:
    """Explain integer segments and the float boundaries in the manifest."""
    if not plan.q28:
        return {}
    nodes = spec.metadata["nodes"]
    return {"q28": {
        "mode": "static" if plan.scales else "dynamic",
        "fraction_bits": 28,
        "range": [-127, 127],
        "paths": [[nodes[j]["name"] for j in range(i, edge.consumer + 1)]
                  for i, edge in plan.q28.items()],
        "float_boundaries": {nodes[i]["name"]: why for i, why in plan.q28_skips.items()},
    }}


def static_rows(spec: ModelSpec, plan: GraphPlan, index: int,
                weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Fold per-channel BN and bias. Reject unsafe sums before emitting C."""
    nodes = spec.metadata["nodes"]
    params = nodes[index]["params"]
    edge = plan.q28[index]
    sx = float(plan.scales[index][0])
    sy = float(plan.scales[edge.consumer][0])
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
    # A silent ReLU can give the next node a step of only 1e-12. Increase
    # that private step just enough to represent the entire int32 envelope.
    # Reserve room for both coefficient roundings and round the step upward.
    minimum = float(worst.max()) * (1 << 28) / (8.0e18 - bound - 1)
    if sy < minimum:
        sy = float(np.nextafter(np.float32(minimum), np.float32(np.inf)))
    rows = np.rint(np.column_stack((gain, bias)) / sy * (1 << 28))
    # Leave headroom for rounding the bound itself, even on binary64 hosts.
    maximum = np.abs(rows[:, 0]) * bound + np.abs(rows[:, 1])
    if not np.all(maximum < 9.0e18):
        raise ConversionError(f"Q28 overflow risk at {nodes[index]['name']}. "
                              "Check calibration data or use floating requantization.")
    return rows.astype(np.int64), sy


def fixed_tables(spec: ModelSpec, plan: GraphPlan, weights: dict, calibration: dict):
    """Propagate protected steps in graph order, including shared weights."""
    nodes = spec.metadata["nodes"]
    for i, edge in plan.q28.items():
        key = nodes[i]["params"]["weight"]
        rows, step = static_rows(spec, plan, i, weights[key])
        observed = float(plan.scales[edge.consumer][0])
        if step != observed:
            name = nodes[edge.consumer]["name"]
            plan.scales[edge.consumer][0] = step
            calibration["input_scales"][name] = [step]
            calibration.setdefault("q28_step_adjustments", {})[name] = {
                "observed": observed, "deployed": step,
                "reason": "INT64 multiply-add bound",
            }
        yield i, rows


def compact_counts(plan: GraphPlan, counts: dict, precision: str) -> None:
    """Store a byte per code, retaining int32 space for dynamic accumulators."""
    if precision != "int8":
        return
    for index, edge in plan.q28.items():
        if not plan.scales and edge.pool is not None:
            # The rolling maximum needs one int32 per pooled cell. It is
            # compacted in place before the pool's byte output is copied.
            for i in range(index, edge.pool):
                counts[i] = counts[edge.pool]
        start = index if plan.scales else edge.pool
        if start is not None:
            for i in range(start, edge.consumer):
                counts[i] = (counts[i] + 3) // 4


def codes(offset: int) -> str:
    """Address a byte view of the arena, whose offsets are expressed in floats."""
    return f"((int8_t *)(void *)workspace->arena + {offset * 4}u)"


def stage(nodes, index, plan, names, weights, src, dst, step) -> str:
    """Emit a fused dot product with either dynamic or offline coefficients."""
    edge = plan.q28[index]
    params = nodes[index]["params"]
    relu = int(edge.relu)
    if plan.scales:
        fields = f"{weights}, q28_rows_{index}, {relu}"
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
                  f"{scale}, {offset}, {height}, {relu}")
    config = f"static const graph_q28_filter_t fixed_{index} = {{\n    {fields}\n}};\n\n"
    args = f"&graph_cfg_{index}, {src}, &fixed_{index}, {dst}"
    if nodes[index]["op"] == "linear":
        return config + f"graph_q28_linear({args});"
    if plan.scales:
        return config + f"graph_q28_conv({args});"
    return (config + f"if (graph_q28_conv({args}, {step}, workspace->q28_step) != CNN_NORMAL) {{\n"
            "    return CNN_DATA_EXCEPTION;\n}")
