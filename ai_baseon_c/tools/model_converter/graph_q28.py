"""Select INT8 connections and lower convolutions and projections to Q28."""

from dataclasses import dataclass, replace
from math import prod

import numpy as np

from . import graph_admission, graph_integer, integer_segments
from .errors import NoIntegerPath
from .graph_memory import Scratch, last_reads
from .graph_ops import (
    ADAPTIVE_MAX,
    AFFINE,
    CONVOLUTIONS,
    VIEWS,
    group_private_chains,
    tensor_shape,
)
from .graph_plan import GraphPlan, make_plan
from .graph_replay import Projection
from .graph_specialization import dispatch
from .quantization import INT8, quantize_rows
from .schema import ConversionError, ModelSpec

SMOOTH_GATES = frozenset({"sigmoid", "tanh"})
GATE_ENTRIES = 193


def gate_nodes(plan: GraphPlan) -> list[int]:
    """Find projections sharing the same negative sigmoid table."""
    return [i for i, edge in plan.q28.items() if edge.activation in SMOOTH_GATES]


def gate_table() -> np.ndarray:
    """Q16 samples at 0, -1/16, ..., -12, generated once on the host."""
    x = np.arange(GATE_ENTRIES, dtype=np.float64) / 16
    return np.rint(65536 / (1 + np.exp(x))).astype(np.uint16)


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


def _dynamic_tail(nodes, index, uses):
    """Fuse a private chain. The final tensor may have arbitrary readers."""
    cursor = index
    bn = pool = None
    activation = "identity"
    affine = nodes[index]["op"] in AFFINE
    while uses[cursor] == [cursor + 1] and cursor + 1 < len(nodes):
        node = nodes[cursor + 1]
        if node["inputs"] != [cursor]:
            break
        op = node["op"]
        if (op == "batchnorm" and cursor == index
                and nodes[index]["op"] in CONVOLUTIONS):
            bn = cursor + 1
        elif (activation == "identity" and pool is None
              and (op == "relu" or (affine and op in (
                  "relu6", "abs", "silu", "hardsigmoid", "hardswish",
                  "sigmoid", "tanh")))):
            activation = op
        elif (op in graph_integer.MAXIMUM and pool is None
              and nodes[index]["op"] in CONVOLUTIONS
              and activation in ("identity", "relu", "relu6", "hardsigmoid", "sigmoid", "tanh")
              and _supported_pool(node, nodes[cursor])
              and nodes[cursor]["shape"] == nodes[index]["shape"]):
            pool = cursor + 1
        elif op not in VIEWS:
            break
        cursor += 1

    readers = tuple(uses[cursor])
    positive = activation in ("relu", "relu6", "hardsigmoid", "sigmoid")
    unit = graph_integer.Unit(cursor, readers, bn=bn, relu=positive)
    edge = Edge(readers[0] if readers else -1, bn, positive, pool, activation)
    return unit, edge


def _dynamic_units(spec, plan, float_outputs=frozenset()):
    """Separate byte tensors from float-only readers, including model outputs."""
    nodes = spec.metadata["nodes"]
    uses = [[] for _ in nodes]
    for i, node in enumerate(nodes):
        for source in node["inputs"]:
            if source >= 0:
                uses[source].append(i)
    uses[spec.metadata["output"]].append(len(nodes))

    live, edges, skipped = {}, {}, {}
    nonnegative = set()
    for i, node in enumerate(nodes):
        if node["op"] in AFFINE:
            if i in plan.floating or (i in plan.per_channel and node["shape"][0] != 1):
                skipped[i] = "floating depthwise or multiple batches"
                continue
        elif node["op"] in graph_integer.TRANSPORT:
            if graph_integer.eligible(nodes, i, plan):
                live[i] = graph_integer.transport_unit(nodes, i, uses)
            continue
        elif node["op"] in {"add", "mul", "resize"} | graph_integer.MEAN:
            if not graph_integer.eligible(nodes, i, plan):
                continue
        elif node["op"] in ADAPTIVE_MAX:
            # All source pixels are covered. With a nonnegative producer
            # the maximum and therefore the dynamic step cannot change.
            source = node["inputs"][0]
            if source not in nonnegative:
                continue
            unit, _ = _dynamic_tail(nodes, i, uses)
            if any(t >= len(nodes) or nodes[t]["op"] not in AFFINE for t in unit.readers):
                continue
            live[i] = unit
            continue
        else:
            continue
        if node["op"] == "resize":
            live[i] = graph_integer.Unit(i, tuple(uses[i]))
            continue
        unit, edge = _dynamic_tail(nodes, i, uses)
        # Replace an existing input quantizer. Rounding two separate branches
        # before a gate or residual would introduce a new error source. The
        # pruning pass accepts transport chains only if they end in projections.
        if edge.activation in SMOOTH_GATES and any(
                t < len(nodes) and nodes[t]["op"] not in AFFINE | ADAPTIVE_MAX | graph_integer.TRANSPORT
                for t in unit.readers):
            skipped[i] = "preserve gate precision before a non-affine reader"
            continue
        live[i] = unit
        if node["op"] in AFFINE:
            edges[i] = edge
            if edge.relu:
                nonnegative.add(unit.end)

    # Keep a step vector live only across one private edge. Consecutive
    # depthwise layers receive non-overlapping slices of the same vector.
    for source, unit in list(live.items()):
        if (unit.readers != (unit.end + 1,)
                and any(t in plan.per_channel for t in unit.readers)):
            del live[source]

    # A floating projection output can still consume an encoded input.
    # Keep its reader role, then propagate invalidations across joins.
    for i in float_outputs:
        live.pop(i, None)
    graph_integer.prune_units(nodes, live, set(edges), plan.per_channel)
    for i in list(edges):
        if i in live:
            continue
        target = edges.pop(i).consumer
        if target == len(nodes):
            skipped[i] = "model output"
        elif target in plan.per_channel or target in plan.floating:
            skipped[i] = "next layer requires float or per-channel inputs"
        else:
            skipped[i] = "float output or incompatible reader/scale"
    return live, edges, skipped


def available(spec: ModelSpec, static: bool, depthwise: str) -> bool:
    """Check Studio eligibility without loading data or quantizing weights."""
    plan = make_plan(spec, "int8", depthwise == "fp32", depthwise == "channel")
    if static:
        return bool(graph_integer.select_units(spec, plan))
    edges = _dynamic_units(spec, plan)[1]
    if any(edge.activation not in SMOOTH_GATES for edge in edges.values()):
        return True

    # Independent branches can hide a private activation in the capture order.
    grouped = group_private_chains(spec)
    if grouped is spec:
        return False
    plan = make_plan(grouped, "int8", depthwise == "fp32", depthwise == "channel")
    return any(edge.activation not in SMOOTH_GATES for edge in _dynamic_units(grouped, plan)[1].values())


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


def _place_channel_steps(nodes: list, plan: GraphPlan) -> GraphPlan:
    """Alternate ends of one scale vector along a depthwise chain.

    At most two vectors overlap. A reader may need its input throughout replay,
    so never let an output peak overwrite any of that input, even for a 1:1 map.
    """
    if not plan.channel_readers:
        return plan
    widths = {i: nodes[i]["attrs"]["groups"] for i in sorted(plan.channel_readers)}
    capacity = max(n + widths.get(plan.channel_links.get(i), 0) for i, n in widths.items())
    high = set()
    for i in widths:
        if i in plan.channel_links and i not in high:
            high.add(plan.channel_links[i])
    offsets = {i: capacity - n if i in high else 0 for i, n in widths.items()}
    return replace(plan, channel_offsets=offsets, channel_capacity=capacity)


def _static_boundaries(spec, plan, skipped, units, precision):
    """Keep the arithmetic unchanged when only the output encoding can fuse."""
    nodes = spec.metadata["nodes"]
    bridges = {}
    readers = {}
    for j, node in enumerate(nodes):
        for source in node["inputs"]:
            readers.setdefault(source, []).append(j)
    for i in skipped:
        chain = plan.fused.get(i, ())
        end = chain[-1] if chain else i
        users = readers.get(end, [])
        if end == spec.metadata["output"]:
            skipped[i] = "model output"
        elif i in plan.floating:
            skipped[i] = "explicit FP32 projection"
        elif len(users) != 1:
            skipped[i] = "shared output with incompatible readers"
        elif users[0] in plan.per_channel and nodes[end]["op"] in graph_integer.LOOKUPS:
            skipped[i] = "activation lookup cannot share the reader's channel steps"
            node = nodes[i]
            # Keep dual-precision offsets and pointwise vector kernels intact.
            if (precision == "int8" and i == plan.input_consumer and plan.direct_input
                    and node["op"] in CONVOLUTIONS and node["shape"][0] == 1
                    and node["attrs"]["groups"] == 1 and node["attrs"]["stride"][-1] > 1
                    and i not in plan.deferred and nodes[end]["op"] == "hardswish"
                    and users[0] in units and nodes[users[0]]["inputs"] == [end]):
                bridges[i] = users[0]
                skipped[i] = "FP32 postprocess writes channel-scaled INT8 directly"
        elif users[0] not in units and nodes[users[0]]["op"] not in AFFINE:
            skipped[i] = "reader requires FP32: " + nodes[users[0]]["op"]
    return bridges


def select(spec: ModelSpec, plan: GraphPlan, enabled: bool, precision: str,
           *, float_outputs: frozenset[int] = frozenset()) -> GraphPlan:
    """Preserve the original FP32 schedule and change only safe INT8 edges."""
    if type(enabled) is not bool or (enabled and precision not in ("int8", "both")):
        raise ConversionError("q28 requires a boolean switch and an INT8 graph")
    if not enabled:
        return plan
    nodes = spec.metadata["nodes"]
    edges, skipped, dynamic = {}, {}, {}
    units = graph_integer.select_units(
        spec, plan, float_outputs=float_outputs) if plan.scales else {}
    if not plan.scales:
        dynamic, edges, skipped = _dynamic_units(spec, plan, float_outputs)
    else:
        for i, node in enumerate(nodes):
            if node["op"] not in AFFINE:
                continue
            if i in units:
                unit = units[i]
                relu = units[unit.readers[0]].relu if unit.skip is not None else unit.relu
                pool = _static_pool(nodes, i, units)
                edges[i] = Edge(unit.readers[0], unit.bn, relu, pool)
            else:
                skipped[i] = ("model output" if i == spec.metadata["output"] else
                              "float output or incompatible reader/scale")
    if not edges:
        raise NoIntegerPath("没有可用的 INT8 整数重定标连接。请检查分支、激活与池化条件。")
    for i in float_outputs:
        skipped[i] = "floating rescale selected by the deployment planner"
    consumers = {j for u in (units or dynamic).values() for j in u.readers}
    peaks = {i: j for i, j in plan.peaks.items() if j not in consumers}
    # A byte input has its own arena lifetime. It cannot share the transient
    # encoder buffer with a later floating-input layer.
    byte_sources = {u.end for u in (units or dynamic).values()}
    reused = {j: i for j, i in plan.reused.items()
              if nodes[i]["inputs"][0] not in byte_sources
              and nodes[j]["inputs"][0] not in byte_sources}
    bridges = _static_boundaries(spec, plan, skipped, units, precision) if units else {}
    selected = replace(plan, q28=edges, q28_skips=skipped, peaks=peaks, plane_outputs=bridges,
                       integer_units=units, dynamic_units=dynamic, reused=reused)
    selected = _place_channel_steps(nodes, selected)
    # The ingress may encode a private input only after dynamic lowering
    # has committed to the depthwise reader and allocated its step vector.
    first = selected.input_consumer
    if precision == "int8" and first in selected.channel_readers:
        node = nodes[first]
        shape = tensor_shape(spec, node["inputs"][0])
        if (shape[0] == 1 and shape[1] == node["attrs"]["groups"] == node["shape"][1]
                and selected.channel_offsets[first] == 0):
            return replace(selected, direct_planes=shape[1])
    return selected


def spatial_tiles(spec: ModelSpec, plan: GraphPlan) -> dict[str, list[str]]:
    """List convolutions with at least one full four-output horizontal tile."""
    nodes = spec.metadata["nodes"]
    eligible = {"depthwise_tile_candidates": [], "stride2_tile_candidates": []}
    for index in plan.q28:
        node = nodes[index]
        if node["op"] not in CONVOLUTIONS or index in plan.resize_convs:
            continue
        shape = spec.arrays[node["params"]["weight"]].shape
        attrs = node["attrs"]
        width, step = shape[-1], attrs["stride"][-1]
        depthwise = shape[1] == 1 and attrs["groups"] > 1
        if (not (depthwise or step == 2) or width not in (3, 5) or step not in (1, 2)
                or attrs.get("dilation", (1,))[-1] != 1):
            continue
        source = node["inputs"][0]
        inp = spec.dimensions["input_shape"] if source < 0 else nodes[source]["shape"]
        first = (attrs["padding"][-1] + step - 1) // step
        last = (first + 3) * step - attrs["padding"][-1] + width
        end = node["shape"][-1]
        if plan.q28[index].pool is not None:
            end -= end % 2
        if last <= inp[-1] and first + 4 <= end:
            key = "depthwise_tile_candidates" if depthwise else "stride2_tile_candidates"
            eligible[key].append(node["name"])
    return eligible


def _direct_pool(spec: ModelSpec, index: int, plan: GraphPlan) -> bool:
    """Prove that the fused kernel can read four windows without padding checks."""
    node = spec.metadata["nodes"][index]
    if (not plan.scales or node["op"] != "conv1d" or plan.q28[index].pool is None
            or index in plan.resize_convs or index in plan.channel_tiles):
        return False
    attrs = node["attrs"]
    width = spec.arrays[node["params"]["weight"]].shape[-1]
    return (node["shape"][0] == 1 and node["shape"][-1] >= 16
            and width in (3, 5) and not any(attrs["padding"])
            and attrs["stride"][0] == 1 and attrs.get("dilation", (1,))[0] == 1)


def pool3_eligible(spec: ModelSpec, plan: GraphPlan, index: int) -> bool:
    """Prove storage, geometry and quantization equivalence before emitting the fast path."""
    node = spec.metadata["nodes"][index]
    pool = plan.q28[index].pool
    if (plan.scales or pool is None or node["op"] != "conv2d" or node["shape"][0] != 1
            or index in plan.recompute or index in plan.resize_convs or index in plan.compact_sums
            or index in plan.channel_links or index in plan.channel_offsets
            or index in plan.per_channel or index in plan.packed):
        return False
    attrs = node["attrs"]
    shape = spec.arrays[node["params"]["weight"]].shape
    source = tensor_shape(spec, node["inputs"][0])
    return (shape[2:] == (3, 3) and all(s == 1 for s in attrs["stride"])
            and not (shape[1] == 1 and attrs["groups"] > 1)
            and source[-1] >= 6 and node["shape"][-1] >= 4
            and all(d == 1 for d in attrs.get("dilation", (1,)))
            and all(p in (0, 1) for p in attrs["padding"])
            and spec.metadata["nodes"][pool]["op"] == "maxpool2d")


def _layer_windows(spec: ModelSpec, plan: GraphPlan) -> list[dict]:
    """Describe switchable windows, never allocate storage or enable a new packed path."""
    layers = []
    nodes = spec.metadata["nodes"]
    tiled = set(plan.channel_tiles)
    tiled.update(tile.reader for tile in plan.channel_tiles.values())
    for i, edge in plan.q28.items():
        node = nodes[i]
        if (node["op"] not in CONVOLUTIONS or i in tiled or i in plan.resize_convs
                or i in plan.recompute or i in plan.channel_links):
            continue
        attrs = node["attrs"]
        shape = spec.arrays[node["params"]["weight"]].shape
        width = shape[-1]
        if (width not in (3, 5, 7) or attrs["stride"][-1] != 1
                or attrs.get("dilation", (1,))[-1] != 1
                or (shape[1] == 1 and attrs["groups"] > 1)):
            continue
        output = node["shape"][-1]
        columns = output - output % 2 if edge.pool is not None else output
        padding = attrs["padding"][-1]
        source = tensor_shape(spec, node["inputs"][0])
        if columns < padding + 4 or source[-1] < width + 3:
            continue
        layers.append({
            "index": i, "name": node["name"], "width": width,
            "pool3": pool3_eligible(spec, plan, i),
            "macs": int(prod(node["shape"]) * prod(shape[1:])),
            "packed": i in plan.static_strips if plan.scales else i in plan.packed,
        })
    return layers


def dense_layers(spec: ModelSpec, plan: GraphPlan) -> list[dict]:
    """Describe each projection, including the last INT8-to-float classifier."""
    if not plan.q28 or plan.scales:
        return []
    nodes = spec.metadata["nodes"]
    # Consider the weight streams of the retained projections together. These
    # thresholds bound speculation; the compiler study can test either side.
    streams = [spec.arrays[nodes[i]["params"]["weight"]].size for i in plan.q28
               if nodes[i]["op"] == "linear" and not plan.recompute.get(i)]
    total = sum(streams)
    # If one large projection competes with other long streams, prefer
    # sequential reads until measurements for this layout are available.
    competing = total > 32768 and max(streams, default=0) > 16384
    layers = []
    for i, node in enumerate(nodes):
        if node["op"] != "linear" or i in plan.floating:
            continue
        width = tensor_shape(spec, node["inputs"][0])[-1]
        outputs = node["shape"][-1]
        retained = i in plan.q28 and not plan.recompute.get(i)
        limit = 32768 if retained and width <= 512 and total <= 32768 else 16384
        layers.append({
            "index": i, "name": node["name"], "width": width, "outputs": outputs,
            "rescaled": i in plan.q28, "replay": bool(plan.recompute.get(i)),
            "m7_pair": (not competing and 64 <= width <= 1024 and width % 4 == 0
                        and outputs >= 4 and width * outputs <= limit),
            "neon_four": retained and width >= 32 and width % 16 == 0 and outputs >= 4,
        })
    return layers


def kernel_candidates(spec: ModelSpec, plan: GraphPlan) -> dict:
    """Report shape eligibility separately from compiler and ISA availability."""
    nodes = spec.metadata["nodes"]
    spatial = spatial_tiles(spec, plan)
    depthwise = set(spatial["depthwise_tile_candidates"])
    families = {"pointwise": [], "depthwise_3x3": [], "linear": []}
    panels = []
    for i, edge in plan.q28.items():
        node = nodes[i]
        name = node["name"]
        if node["op"] == "linear":
            families["linear"].append(name)
            continue
        resize = plan.resize_convs.get(i)
        if ((resize and resize.strategy == "fused_window")
                or (plan.scales and edge.pool is not None)):
            continue
        kernel = spec.arrays[node["params"]["weight"]].shape[2:]
        attrs = node["attrs"]
        if (prod(kernel) == 1 and prod(attrs["stride"]) == 1 and not any(attrs["padding"])):
            families["pointwise"].append(name)
            batch, outputs, *spatial_dims = node["shape"]
            channels = spec.arrays[node["params"]["weight"]].shape[1]
            if (plan.scales and batch == 1 and attrs["groups"] == 1 and channels >= 8
                    and channels % 4 == 0 and outputs >= 8 and prod(spatial_dims) >= 4):
                panels.append(name)
        elif name in depthwise and tuple(kernel) == (3, 3):
            families["depthwise_3x3"].append(name)
    contract = {
        "layer_windows": _layer_windows(spec, plan),
        "scope": "Shape candidates only. Compiler ISA, flags and tails select actual instructions.",
        "families": families, "activation": "signed int8 [-127,127]",
        "accumulator": "int32", "weight_scale_axis": 0, "rounding": "nearest_even",
        "layout": "contiguous NCW/NCHW or last-axis linear",
        "fallback": "scalar C",
    }
    if families["linear"] and not plan.scales:
        contract["dense_layers"] = dense_layers(spec, plan)
    if panels:
        contract["dsp_panel"] = {
            "nodes": panels, "temporary_stack_arrays_bytes": 512,
            "automatic_target": "Cortex-M4 or Cortex-M7 with DSP", "control": "NN_GRAPH_DSP_PANEL",
        }
    direct = [nodes[i]["name"] for i in plan.q28 if _direct_pool(spec, i, plan)]
    if direct:
        contract["direct_conv1d_max"] = {
            "automatic_target": "Cortex-M4/M7 with DSP, when strip packing is inactive",
            "control": "NN_GRAPH_USE_WINDOW", "nodes": direct,
        }
    if plan.static_strips:
        contract["static_conv1d"] = {
            "automatic_target": "Cortex-M4 with DSP",
            "control": "NN_GRAPH_STATIC_PACK",
            "temporary_stack_arrays_bytes": _stack_bytes(plan),
            "short_strip_stack_bytes": _stack_bytes(plan, short=True),
            "nodes": {
                nodes[i]["name"]: {
                    "output_block": block.channels, "scratch_bytes": block.size,
                    "arena_offset_bytes": 4 * plan.packed[i] if i in plan.packed else None,
                } for i, block in plan.static_strips.items()
            },
        }
    return {**spatial, "kernel_candidates": contract}


def signed_gate_index(plan: GraphPlan) -> bool:
    """Only omit the clamp when every dynamic projection feeds a signed post-gate."""
    return (bool(plan.post_gates) and not plan.scales and plan.unsigned_head is None
            and plan.post_gates.keys() == plan.q28.keys()
            and all(not edge.relu and edge.activation in ("silu", "hardswish")
                    for edge in plan.q28.values()))


def describe(spec: ModelSpec, plan: GraphPlan) -> dict:
    """Explain integer segments and the float boundaries in the manifest."""
    if not plan.q28:
        return {}
    nodes = spec.metadata["nodes"]
    paths = graph_integer.paths(nodes, plan)
    return {"q28": {
        "mode": "static" if plan.scales else "dynamic",
        "fraction_bits": 28,
        **({"signed_gate_index": {"fraction_bits": 28, "rounding": "ties_to_even",
                                  "default_backends": ["aarch64_neon", "cortex_m7_dsp"],
                                  "compile_switch": "AI4C_GATE_INDEX"}}
           if signed_gate_index(plan) else {}),
        **({"channel_step_offsets_bytes": {nodes[i]["name"]: 4 * offset
                                           for i, offset in plan.channel_offsets.items()},
            "channel_step_bytes": plan.channel_capacity * 4} if plan.channel_offsets else {}),
        **kernel_candidates(spec, plan),
        **({"global_mean_sums": {
            nodes[i]["name"]: {"offset_bytes": 4 * offset, "bytes": 4 * prod(nodes[i]["shape"][:2])}
            for i, offset in plan.mean_slots.items()}} if plan.mean_slots else {}),
        **({"dynamic_buffers": dynamic_buffers(spec, plan)} if not plan.scales else {}),
        **({"channel_links": {nodes[i]["name"]: nodes[j]["name"]
                              for i, j in plan.channel_links.items()}}
           if plan.channel_links else {}),
        "range": [-127, 127],
        **({"dynamic_gates": {
            "table_bytes": GATE_ENTRIES * 2,
            "nodes": {nodes[i]["name"]: e.activation for i, e in plan.q28.items()
                      if e.activation in SMOOTH_GATES},
        }} if gate_nodes(plan) else {}),
        "fused_residuals": [nodes[i]["name"] for i in plan.merged_sums],
        **({"fused_max_pools": {nodes[i]["name"]: nodes[j]["name"]
                                for i, j in plan.fused_max_pools.items()}}
           if plan.scales else {}),
        "paths": paths,
        **({"segments": integer_segments.describe(nodes, plan)} if plan.dynamic_units else {}),
        "lookup_entries": {nodes[u.lookup]["name"]: 2 * graph_integer.LUT_RADIUS + 1
                           for u in plan.integer_units.values() if u.lookup is not None},
        "lookup_storage_bytes": {
            nodes[u.lookup]["name"]: graph_integer.lookup_bytes(nodes[u.lookup]["op"])
            for u in plan.integer_units.values() if u.lookup is not None},
        "scale_preserving_nodes": [nodes[i]["name"] for i in
                                   (plan.integer_units or plan.dynamic_units)
                                   if nodes[i]["op"] in graph_integer.TRANSPORT],
        "integer_operators": [nodes[i]["name"] for i in sorted(
            set(plan.dynamic_units) | set(plan.integer_units) | plan.encoded_tail | plan.encoded_pools)
            if nodes[i]["op"] != "concat"],
        "float_boundaries": {nodes[i]["name"]: why for i, why in plan.q28_skips.items()},
        "channel_tiles": {
            nodes[i]["name"]: {"reader": nodes[t.reader]["name"], "channels": t.block,
                               "temporary_bytes": 4 * ((t.plane * t.block + 3) // 4),
                               "extra_macs": 0}
            for i, t in plan.channel_tiles.items()
        },
        "direct_plane_outputs": {
            nodes[i]["name"]: {"reader": nodes[j]["name"], "axis": 1,
                               "elements": prod(nodes[i]["shape"]),
                               "postprocess": "fp32", "storage": "int8"}
            for i, j in plan.plane_outputs.items()
        },
    }}


def static_rows(spec: ModelSpec, plan: GraphPlan, index: int, weights: np.ndarray,
                sy: float | np.ndarray, residual: float, *,
                fraction_bits: int = 28) -> tuple[np.ndarray, float | np.ndarray]:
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
    minimum = (worst + 127 * residual) * (1 << fraction_bits) / (8.0e18 - bound - 128)
    floor = np.nextafter(minimum.astype(np.float32), np.float32(np.inf))
    if np.ndim(sy):
        sy = np.maximum(sy, floor)
        divisor = sy[:, None]
    else:
        sy = max(float(sy), float(floor.max()))
        divisor = sy
    # Always quantize from the real coefficients, never shift rounded rows.
    factor = 1 << fraction_bits
    rows = np.rint(np.column_stack((gain, bias)) / divisor * factor)
    # Leave headroom for rounding the bound itself, even on binary64 hosts.
    maximum = np.abs(rows[:, 0]) * bound + np.abs(rows[:, 1])
    if residual:
        maximum += round(residual * factor / sy) * 127
    if not np.all(maximum < 9.0e18):
        raise ConversionError(f"Integer rescaling overflow at {nodes[index]['name']}. "
                              "Check calibration data or reduce fraction_bits.")
    return rows.astype(np.int64), sy


def compact_counts(plan: GraphPlan, counts: dict, precision: str) -> None:
    """Size the live byte prefix. The planner reserves wider INT32 writes separately."""
    if precision != "int8":
        return
    if plan.integer_units:
        for start in plan.plane_outputs:
            words = (counts[start] + 3) // 4
            for i in (start, *plan.fused[start]):
                counts[i] = words
        for start, unit in plan.integer_units.items():
            edge = plan.q28.get(start)
            output = edge.pool if edge and edge.pool is not None else start
            words = (counts[output] + 3) // 4
            if start in plan.channel_tiles:
                tile = plan.channel_tiles[start]
                words = (tile.plane * tile.block + 3) // 4
            for i in range(start, unit.end + 1):
                counts[i] = words
        return
    for index, unit in plan.dynamic_units.items():
        # Each dynamic producer owns one byte tensor, including its fused tail.
        words = (counts[unit.end] + 3) // 4
        for i in range(index, unit.end + 1):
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


def retained_bound(codes: np.ndarray) -> int:
    """Bound raw pooled sums for both signed inputs and affine byte differences."""
    if codes.dtype != np.int8 or codes.ndim not in (3, 4) or not codes.size:
        raise ConversionError("Expected nonempty INT8 convolution rows")
    rows = codes.reshape(len(codes), -1)
    return 255 * int(np.abs(rows.astype(np.int16)).sum(axis=1, dtype=np.int64).max())


def sum_width(bound: int) -> int:
    """Choose a lossless signed scratch width. The dot product remains INT32."""
    if not 0 <= bound < 1 << 23:
        raise ConversionError("Unproven compact accumulator range")
    return 2 if bound < 1 << 15 else 3


def compact_sum_bound(spec: ModelSpec, plan: GraphPlan, index: int, *,
                      use_weights: bool = False) -> int | None:
    """Bound raw pooled dots before bias, batch normalization and requantization.

    Use the full byte range even at the input boundary. Pooling selects one
    dot, so its window size never multiplies the bound. Reject independent
    steps and any writer that needs aligned, four-byte intermediate rows.
    """
    nodes = spec.metadata["nodes"]
    node = nodes[index]
    edge = plan.q28[index]
    if (plan.scales or plan.direct_pool is not None or plan.channel_tiles
            or node["op"] not in CONVOLUTIONS or node["shape"][0] != 1
            or edge.pool is None or edge.activation != "relu"
            or index in plan.channel_links or index in plan.channel_offsets
            or index in plan.per_channel or index in plan.packed
            or index in plan.resize_convs or index == plan.unsigned_head):
        return None
    weights = spec.arrays[node["params"]["weight"]]
    if index in plan.compact_sums:
        return plan.compact_sums[index]
    if use_weights:
        # Bound the selected deterministic encoder. The writer checks the final
        # emitted bytes again before publishing a narrow scratch allocation.
        encoder = plan.sum_encoder or ("maxabs", 0.5, 101)
        try:
            codes = quantize_rows(weights, *encoder, numeric=plan.numeric)[0]
        except ValueError as error:
            raise ConversionError(str(error)) from error
        bound = retained_bound(codes)
    else:
        bound = int(prod(weights.shape[1:])) * 255 * 128
    return bound if 0 <= bound < 1 << 23 else None


def projection(spec: ModelSpec, plan: GraphPlan, index: int) -> Projection:
    """Resolve storage from the projection, even when a view reshapes its output."""
    nodes = spec.metadata["nodes"]
    node = nodes[index]
    channels = spec.arrays[node["params"]["weight"]].shape[0]
    length = prod(nodes[plan.dynamic_units[index].end]["shape"])
    macs = projection_macs(spec, index, plan.q28[index])
    resize = plan.resize_convs.get(index)
    if resize and resize.strategy == "pointwise_first":
        length //= resize.ratio
        macs //= resize.ratio
    split = node["op"] in CONVOLUTIONS and node["shape"][0] == 1
    return Projection(channels, length // channels, macs // channels,
                      index in plan.channel_links, split,
                      sum_width(plan.compact_sums[index]) if index in plan.compact_sums else 4)


def _packed_bytes(spec: ModelSpec, index: int) -> int:
    """Return one reusable block in bytes, without expanding stored weights."""
    node = spec.metadata["nodes"][index]
    shape = spec.arrays[node["params"]["weight"]].shape
    outputs, channels = shape[:2]

    attrs = node["attrs"]
    groups = attrs["groups"]
    width = shape[-1]
    rows = prod(shape[2:-1])
    if (width not in (3, 5, 7) or channels < 2 or outputs // groups < 4
            or node["shape"][-1] < 16 or any(attrs["padding"])
            or any(s != 1 for s in attrs["stride"])
            or any(d != 1 for d in attrs.get("dilation", (1,)))):
        return 0
    # Two signed halfwords per pair. Reserve 8 adjacent output positions
    # plus a shared halo and up to 16 contiguous filters per group.
    pairs = (channels + 1) // 2 * rows
    return 4 * pairs * (min(outputs // groups, 16) * width + 8 + width - 1)


def _strip_candidates(spec: ModelSpec, plan: GraphPlan):
    """Only single-pass, contiguous input windows can share an eight-column strip."""
    nodes = spec.metadata["nodes"]
    for index, edge in plan.q28.items():
        if (index in plan.recompute or index in plan.channel_links or index in plan.resize_convs
                or index in plan.compact_sums or nodes[index]["op"] not in CONVOLUTIONS):
            continue
        if nodes[index]["shape"][0] != 1:
            continue
        if plan.scales:
            if nodes[index]["op"] != "conv1d" or index in plan.channel_tiles:
                continue
            # With very few channels the input expansion costs more than it
            # saves. Fused max pooling amortizes it with fewer output writes.
            channels = spec.arrays[nodes[index]["params"]["weight"]].shape[1]
            if channels < (3 if edge.pool is not None else 4):
                continue
        if edge.pool is not None and nodes[edge.pool]["op"] != "maxpool1d":
            continue
        size = _packed_bytes(spec, index)
        if size:
            yield index, size


def packing_requests(spec: ModelSpec, plan: GraphPlan):
    """Prefer dead arena bytes. A bounded pool move may retain an existing strip."""
    for index, size in _strip_candidates(spec, plan):
        yield Scratch("packed", index, index, size, optional=True)


@dataclass(frozen=True)
class StaticStrip:
    """Packed weights and the input strip at either supported column count."""

    channels: int
    size: int
    short_size: int


def static_strips(spec: ModelSpec, plan: GraphPlan) -> dict[int, StaticStrip]:
    """Fit a full block into a proven arena gap or a smaller block into 512 stack bytes."""
    strips = {}
    for index, size in _strip_candidates(spec, plan):
        node = spec.metadata["nodes"][index]
        outputs, channels, width = spec.arrays[node["params"]["weight"]].shape
        block = min(outputs // node["attrs"]["groups"], 16)
        pair_bytes = 4 * ((channels + 1) // 2)
        if index not in plan.packed:
            span = 8 + width - 1
            block = min(block, (512 // pair_bytes - span) // width)
            if block < 4:
                continue
            size = pair_bytes * (block * width + span)
        # Changing from eight columns to four removes exactly four
        # interleaved input pairs per channel pair, never any weights.
        strips[index] = StaticStrip(block, size, size - 4 * pair_bytes)
    return strips


def _stack_bytes(plan: GraphPlan, *, short: bool = False) -> int:
    buffers = (block for i, block in plan.static_strips.items() if i not in plan.packed)
    return max((block.short_size if short else block.size for block in buffers), default=0)


def post_gate_tables(spec, plan, offsets, trace):
    """Reuse 256 bytes only after the projection finishes reading and replaying.

    Offsets in ArenaTrace are in words. The final codes and the table are byte
    arrays. The verified write interval belongs exclusively to this node. The
    other legal donor is a private input that dies at this exact instruction.
    """
    if (not plan.allow_post_gates or not plan.recompute or plan.scales
            or plan.direct_pool is not None or plan.unsigned_head is not None
            or plan.channel_readers or plan.channel_tiles):
        return {}

    nodes = spec.metadata["nodes"]
    tables = {}
    last = last_reads(trace.aliases, trace.ends)
    for i, edge in plan.q28.items():
        if edge.activation not in ("silu", "hardswish"):
            continue
        node = nodes[i]
        size = prod(node["shape"])
        # Specialize away the shared per-code branches only if the whole set fits.
        if (node["op"] not in CONVOLUTIONS or node["shape"][0] != 1
                or size < 256 or not plan.recompute.get(i) or edge.pool is not None
                or edge.relu or i in plan.per_channel or i in plan.packed
                or trace.aliases.get(i) != i or i in plan.channel_links
                or i in plan.resize_convs or prod(nodes[plan.dynamic_units[i].end]["shape"]) != size):
            return {}

        start = 4 * offsets[i]
        if 4 * trace.writes.get(i, 0) >= size + 256:
            tables[i] = (start + size, "released_sums")
            continue

        source = node["inputs"][0]
        owner = trace.aliases.get(source)
        if owner not in plan.q28 or trace.counts[owner] * 4 < 256:
            return {}
        unit = plan.dynamic_units[owner]
        if unit.end != source or unit.readers != (i,) or last[owner] != i:
            return {}
        donor = offsets[owner] * 4
        if donor < start + size and start < donor + 256:
            return {}
        tables[i] = (donor, "last_input")
    return tables


def mean_requests(spec: ModelSpec, plan: GraphPlan) -> list[Scratch]:
    """Borrow dead arena bytes for a contiguous global sum, never for a partial window."""
    if not plan.allow_mean_sums or not plan.q28 or plan.scales or plan.numeric != INT8:
        return []
    nodes = spec.metadata["nodes"]
    requests = []
    reads_saved = 0
    for index in plan.dynamic_units:
        node = nodes[index]
        if node["op"] not in graph_integer.MEAN or prod(node["shape"][2:]) != 1:
            continue
        source = node["inputs"][0]
        if source < 0:
            continue
        dims = nodes[source]["shape"][2:]
        if tuple(node["attrs"].get("kernel_size", dims)) != tuple(dims):
            continue
        # A 128-byte plane repays the extra four-byte store and load at least
        # sixteen times in traffic. Keep tiny classifier heads on the compact path.
        if 128 <= prod(dims) <= (2**31 - 1) // 128:
            reads_saved += prod(nodes[source]["shape"])
            requests.append(Scratch("global_mean", index, index, 4 * prod(node["shape"][:2]),
                                    optional=True))
    if not requests:
        return []

    # Screen for reduction-heavy graphs. Bytes saved relative to affine MACs
    # are a deployment heuristic, not a claim about target cycles.
    macs = sum(prod(n["shape"]) * prod(spec.arrays[n["params"]["weight"]].shape[1:])
               for n in nodes if n["op"] in AFFINE)
    return requests if reads_saved * 8 >= macs else []


def transpose_requests(spec: ModelSpec, plan: GraphPlan) -> list[Scratch]:
    """Propose complete pointwise panels after normal tensor placement."""
    if (not plan.q28 or plan.scales or plan.numeric != INT8 or plan.has_resize_window
            or plan.channel_tiles or plan.unsigned_head is not None or plan.direct_pool is not None):
        return []
    requests = []
    for index, edge in plan.q28.items():
        node = spec.metadata["nodes"][index]
        if (node["op"] != "conv2d" or edge.pool is not None or index in plan.packed
                or index in plan.per_channel or index in plan.compact_sums
                or index in plan.recompute or index in plan.channel_offsets
                or index in plan.post_gates or index in plan.resize_convs
                or edge.activation not in ("identity", "relu", "relu6", "hardswish")):
            continue
        attrs = node["attrs"]
        outputs, inputs, kh, kw = spec.arrays[node["params"]["weight"]].shape
        batch, _, height, width = node["shape"]
        plane = height * width
        if (batch == attrs["groups"] == kh == kw == 1 and tuple(attrs["stride"]) == (1, 1)
                and not any(attrs["padding"]) and inputs % 4 == 0 and min(inputs, outputs) >= 16
                and 2 <= plane <= 1024):
            # Reserve the short projections first. Cap the larger, optional
            # position-major layout by traffic, not the model or board name.
            if plane <= 256:
                requests.append(Scratch("transpose", index, index, inputs * plane, optional=True))
            elif inputs <= 128 and inputs * plane <= 80 * 1024:
                requests.append(Scratch("extended", index, index, inputs * plane, optional=True))
    return requests


def adaptive_rows(spec: ModelSpec, plan: GraphPlan, index: int) -> dict:
    """Prove lossless plane retention within the existing partial buffer."""
    if not plan.recompute.get(index) or index in plan.peak_replay:
        return {}
    node = spec.metadata["nodes"][index]
    edge = plan.q28[index]
    if (node["op"] not in CONVOLUTIONS or edge.activation != "relu" or plan.scales
            or index in plan.channel_links or index in plan.packed or index in plan.resize_convs
            or index == plan.unsigned_head or index in plan.post_gates or plan.channel_tiles):
        return {}
    layer = projection(spec, plan, index)
    if not layer.splittable or layer.plane <= 4 or layer.sum_bytes < 3:
        return {}
    pool = spec.metadata["nodes"][edge.pool] if edge.pool is not None else None
    groups = node["attrs"]["groups"]
    if node["op"] == "conv1d":
        # A four-byte reservation can use the same variable-width writer as
        # a proven 24-bit layout. Prove even the widest record independently:
        # max pooling selects one dot, and neither bias nor BN is stored.
        terms = prod(spec.arrays[node["params"]["weight"]].shape[1:])
        if layer.sum_bytes == 4 and terms * 255 * 128 >= 1 << 23:
            return {}
        if (groups != 1 or layer.channels > 32
                or index in plan.per_channel or index in plan.channel_offsets
                or not pool or pool["op"] != "maxpool1d"
                or tuple(pool["attrs"]["kernel_size"]) != (2,)
                or layer.plane != node["shape"][-1] // 2):
            return {}
    else:
        # Keep both 2-D paths inside the measured 3x3 domain. Only pooled
        # planes require 24-bit safety, but wider unpooled dots did not
        # consistently amortize the conversion in the target trials.
        weights = spec.arrays[node["params"]["weight"]]
        depthwise = groups == layer.channels and weights.shape[1] == 1
        if (layer.channels > 128 or (groups != 1 and not depthwise)
                or (index in plan.channel_offsets and not depthwise)
                or (index in plan.per_channel and not depthwise)
                or tuple(weights.shape[2:]) != (3, 3)
                or prod(weights.shape[1:]) * 255 * 128 >= 1 << 23):
            return {}
        if pool and (groups != 1 or pool["op"] != "maxpool2d"
                     or tuple(pool["attrs"]["kernel_size"]) != (2, 2)):
            return {}
        factor = 2 if pool else 1
        if layer.plane != prod(size // factor for size in node["shape"][-2:]):
            return {}

    replay = plan.recompute[index]
    narrow = 2 * layer.plane + 4
    capacity = layer.accumulator_bytes(replay)
    maximum = min(layer.channels, capacity // narrow)
    if maximum <= layer.channels - replay:
        return {}
    if pool is None:
        # A replayed channel normally borrows 4P bytes at offset cP. When
        # only the output fits, the final windows must write codes directly.
        # Limit the extra kernel to sufficiently large 3x3 depthwise layers.
        if layer.sum_bytes != 4 or capacity < layer.channels * layer.plane:
            return {}
        direct_tail = capacity < (layer.channels + 3) * layer.plane
        if direct_tail and (not depthwise or layer.channels < 32 or layer.plane < 64):
            return {}
        full = 4 * layer.plane
        # Plane zero stays wide to open a decode gap. Admission of the
        # final plane also needs a complete 32-bit scan before shrinking.
        maximum = min(layer.channels, 2 + (capacity - 2 * full) // narrow)
        if maximum <= layer.channels - replay:
            return {}
        return {"narrow_bytes": narrow, "wide_bytes": full, "plane_scan": True,
                **({"direct_tail": True} if direct_tail else {}),
                "max_retained": maximum, "max_replay": replay}
    # A one-byte anchor per channel is useful when the 16-bit payload
    # fits but the exact lower endpoints would displace complete rows.
    if (plan.allow_row_bands and node["op"] == "conv1d"
            and 2 * layer.plane * layer.channels <= capacity < narrow * layer.channels):
        return {"narrow_bytes": 2 * layer.plane, "wide_bytes": 3 * layer.plane,
                "exact_base_bytes": narrow, "band_bytes": layer.channels,
                "max_retained": layer.channels, "max_replay": replay}
    return {"narrow_bytes": narrow, "wide_bytes": 3 * layer.plane,
            "max_retained": maximum, "max_replay": replay}


def adaptive_matrix(spec: ModelSpec, plan: GraphPlan, index: int) -> dict:
    """Use the final code region for a self-delimiting prefix of signed dots."""
    if not plan.recompute.get(index) or plan.scales:
        return {}
    node = spec.metadata["nodes"][index]
    if node["op"] != "linear" or plan.q28[index].activation != "relu":
        return {}
    terms = spec.arrays[node["params"]["weight"]].shape[1]
    count = prod(node["shape"])
    # Both dot operands are signed bytes. Leave one tag bit in the
    # 32-bit record, and keep the generic path for cheap projections.
    if (count < 32 or terms < 64 or terms * 128 * 128 >= 1 << 30
            or count != prod(spec.metadata["nodes"][plan.dynamic_units[index].end]["shape"])):
        return {}
    schedule = plan.retention.get(index, {})
    capacity = schedule.get("capacity_bytes", count)
    mode = schedule.get("codec", "tagged")
    shortest, longest = {"tagged": (2, 4), "s24": (3, 3), "s32": (4, 4)}[mode]
    return {"capacity_bytes": capacity, "min_retained": min(count, capacity // longest),
            "max_retained": min(count, capacity // shortest), "terms": int(terms), **schedule}


def _admission(spec: ModelSpec, plan: GraphPlan, index: int, layer: Projection, rows: dict) -> dict:
    """Estimate only for the same deterministic encoder used by the renderer."""
    if not rows or not plan.sum_encoder or plan.sum_encoder[0] != "maxabs":
        return {}
    node = spec.metadata["nodes"][index]
    weights = spec.arrays[node["params"]["weight"]]
    try:
        codes = quantize_rows(weights, *plan.sum_encoder, numeric=plan.numeric)[0]
    except ValueError as error:
        raise ConversionError(str(error)) from error
    positive = any(
        reader == index and source != plan.unsigned_head
        and plan.q28[source].activation in ("relu", "relu6")
        for source, reader in plan.channel_links.items()
    )
    estimate = graph_admission.estimate(
        layer, plan.recompute[index], codes, scan=bool(rows.get("plane_scan")),
        nonnegative=positive,
    )
    if "band_bytes" in rows:
        # The existing prior estimates full headers. A band cannot consume
        # more. Its best case keeps every row, with no distribution guarantee.
        estimate["min_replay"] = 0
    return estimate


def dynamic_buffers(spec, plan):
    """Expose transient sum occupancy separately from live downstream bytes."""
    nodes = spec.metadata["nodes"]
    buffers = {}
    for i, edge in plan.q28.items():
        layer = projection(spec, plan, i)
        replay = plan.recompute.get(i, 0)
        rows = adaptive_rows(spec, plan, i)
        estimate = _admission(spec, plan, i, layer, rows)
        matrix = adaptive_matrix(spec, plan, i)
        repeated = replay - 1 if i in plan.peak_replay else replay
        prediction = plan.suffix_replay.get(i) == "predict"
        # On a miss every channel is regenerated, even those held initially.
        worst = layer.channels if prediction else repeated
        output = prod(nodes[plan.dynamic_units[i].end]["shape"])
        write_bytes = max(output, matrix.get("capacity_bytes", 0))
        buffers[nodes[i]["name"]] = {
            "mode": "retain" if not replay else (
                "partial" if replay < layer.channels else "recompute"),
            "dot_passes": 2 if replay else 1,
            "retained_channels": layer.channels - repeated,
            "recomputed_channels": worst,
            "extra_macs": worst * layer.macs_per_channel,
            "accumulator_bytes": layer.accumulator_bytes(replay),
            **({"adaptive_rows": rows} if rows else {}),
            **({"admission": estimate} if estimate else {}),
            **({"adaptive_matrix": matrix} if matrix else {}),
            **({"sum_storage_bits": 8 * sum_width(plan.compact_sums[i]),
                "sum_magnitude_bound": compact_sum_bound(spec, plan, i)}
               if i in plan.compact_sums else {}),
            "output_bytes": output,
            "peak_write_bytes": max(layer.write_words(replay), (write_bytes + 3) // 4) * 4,
            **({"packed_offset_bytes": plan.packed[i] * 4,
                "packed_capacity_bytes": _packed_bytes(spec, i)}
               if i in plan.packed else {}),
            "activation": edge.activation,
            **({"suffix_schedule": {
                    "method": plan.suffix_replay[i], "max_repeated_channels": worst,
                    "additional_workspace_bytes": 0,
                    "max_reused_bytes": 0 if rows else 4 * layer.plane * (
                        min(4, layer.channels - replay)
                        if prediction else 1),
                    **({"min_repeated_channels": 0, "max_retry_passes": 1,
                        "retained_before_check": layer.channels - replay} if prediction else {})}}
               if i in plan.suffix_replay else {}),
            **({"peak_search": {"max_probe_channels": layer.channels,
                                "max_repeated_channels": layer.channels - 1,
                                "borrowed_output_bytes": 4 * layer.plane,
                                "additional_workspace_bytes": 0,
                                "schedule": "largest_bound_first"}}
               if i in plan.peak_replay else {}),
            **({"post_gate_table": {"offset_bytes": plan.post_gates[i][0], "size_bytes": 256,
                                    "source": plan.post_gates[i][1]}}
               if i in plan.post_gates else {}),
        }
    return buffers


def codes(offset: int) -> str:
    """Address a byte view of the arena, whose offsets are expressed in floats."""
    if not 0 <= offset <= 0x7fffffff // 4:
        raise ConversionError("INT8 arena offset outside the portable object range")
    return f"((int8_t *)(void *)workspace->arena + {offset * 4}u)"


def _pair_route(nodes: list, index: int, plan: GraphPlan, offsets: dict) -> str:
    """Emit the same address displacement at both ends of a private gate edge."""
    sites = plan.dynamic_neon
    if "paired_input" not in sites:
        return ""
    read = index in sites["paired_input"]
    write = index in sites.get("paired_conv", ()) or index in sites.get("paired_gate", ())
    gate = nodes[index]["inputs"][0] if read else index
    delta = 0
    if (read or write) and gate in sites.get("paired_gate", ()) and gate in plan.pair_slots:
        delta = 4 * (plan.pair_slots[gate] - offsets[gate])
        if not delta or abs(delta) > 0x7fffffff:
            raise ConversionError(f"Invalid gate panel offset for node {gate}")
    if index in sites.get("grouped_input", ()) and sites.get("paired_gate"):
        # A mixed graph needs to distinguish the gate's split pair from
        # a contiguous four-channel block. A uniform graph needs no selector.
        read = 2
    return f" GRAPH_PAIR_ROUTE({int(read)}, {int(write)}, {delta})"


def join_stage(nodes: list, index: int, plan: GraphPlan, offsets: dict) -> str:
    """Load both input scales before a dead slot can become the output."""
    node = nodes[index]
    inputs = node["inputs"]
    unit = plan.dynamic_units[index]
    owners = {u.end: i for i, u in plan.dynamic_units.items()}
    left, right = inputs[0], inputs[-1]
    a = plan.scale_slots[owners[left]]
    b = plan.scale_slots[owners[right]]
    slot = plan.scale_slots[index]
    if node["op"] in ADAPTIVE_MAX:
        planes = prod(node["shape"][:2])
        call = (f"graph_adaptive_max_s8(&graph_cfg_{index}, {planes}, "
                f"{codes(offsets[left])}, {codes(offsets[index])});")
        if slot != a:
            call += f"\nworkspace->q28_step[{slot}] = workspace->q28_step[{a}];"
        return call
    mean = node["op"] in graph_integer.MEAN
    if mean:
        source = nodes[left]["shape"]
        if index in plan.mean_slots:
            copy_scale = ""
            if slot != a:
                copy_scale = f"workspace->q28_step[{slot}] = workspace->q28_step[{a}];\n"
            return (
                f"const graph_global_pool_t pool_{index} = {{\n"
                f"    {prod(source[:2])}, {prod(source[2:])}, {int(unit.relu)}, "
                f"{codes(plan.mean_slots[index])}\n}};\n\n"
                f"{copy_scale}"
                f"if (graph_global_mean(&pool_{index}, {codes(offsets[left])},\n"
                f"                      {codes(offsets[index])}, &workspace->q28_step[{slot}]) "
                "!= CNN_NORMAL) {\n    return CNN_DATA_EXCEPTION;\n}"
            )
        height, width = ([1] + source[2:])[-2:]
        kh, kw = ([1] + node["attrs"].get("kernel_size", source[2:]))[-2:]
        planes = prod(source[:2])
        kind = "MEAN"
    else:
        shape = node["shape"]
        planes, height, width = prod(shape[:2]), 1, prod(shape[2:])
        kh = kw = 1
        kind = node["op"].upper()
    broadcast = [int(not mean and nodes[i]["shape"] != node["shape"])
                 for i in (left, right)]
    config = (
        f"const graph_q28_join_t join_{index} = {{\n"
        f"    {codes(offsets[left])}, {codes(offsets[right])},\n"
        f"    workspace->q28_step[{a}], workspace->q28_step[{b}],\n"
        f"    {planes}, {height}, {width}, {kh}, {kw}, "
        f"{broadcast[0]}, {broadcast[1]}, GRAPH_JOIN_{kind}, {int(unit.relu)}"
        f"{_pair_route(nodes, index, plan, offsets)}\n"
        "};\n\n"
    )
    args = f"&join_{index}, {codes(offsets[index])}, &workspace->q28_step[{slot}]"
    ordinary = f"if (graph_q28_join({args}) != CNN_NORMAL) {{\n"
    for pool, (reader, offset) in plan.gate_slots.items():
        if index in (pool, reader):
            action = "mean" if index == pool else "merge"
            scratch = f"(uint8_t *)(void *)workspace->arena + {4 * offset}u"
            ordinary = (f"#if defined(GRAPH_PIPELINE)\n"
                        f"if (graph_gate_{action}({args}, {scratch}) != CNN_NORMAL) {{\n"
                        f"#else\n{ordinary}#endif\n")
            if index in plan.m7_feeds:
                panel = codes(plan.m7_feeds[index])
                ordinary = (
                    f"#if defined(GRAPH_M7_FEED) && GRAPH_LAYER_AUTO({index + 1})\n"
                    f"if (graph_gate_panel(&join_{index}, {panel}, "
                    f"&workspace->q28_step[{slot}], {scratch}) != CNN_NORMAL) {{\n"
                    f"#else\n{ordinary}#endif\n"
                )
            break
    return config + ordinary + "    return CNN_DATA_EXCEPTION;\n}"


def _static_call(plan, index, src, dst, fallback):
    """Generate the same output target for the DSP and scalar implementations."""
    site = plan.arm_sites.get(index)
    if site in ("patch", "patch_m7", "rows", "rows_m7", "panel"):
        args = f"&graph_cfg_{index}, {src}, &fixed_{index}, {dst}"
        return dispatch(site, index, args, fallback)

    block = plan.static_strips.get(index)
    if block is None:
        return fallback
    pool = 2 if plan.q28[index].pool is not None else 1
    output = f"{{.data = {dst}}}" if pool == 2 else dst
    scratch = codes(plan.packed[index]) if index in plan.packed else "NULL"
    return (
        f"#if GRAPH_STATIC_PACK_ACTIVE && GRAPH_LAYER_AUTO({index})\n"
        f"const graph_static_block_t strip_{index} = {{\n"
        f"    {output}, {scratch}, {block.channels}, {pool}\n}};\n\n"
        f"graph_static_conv1d(&graph_cfg_{index}, {src}, &fixed_{index}, &strip_{index});\n"
        f"#else\n{fallback}\n#endif"
    )


def full_range_edges(spec: ModelSpec, plan: GraphPlan) -> dict[int, int]:
    """Select closed, single-reader ReLU edges with a single constant dot offset.

    Padding would make the offset position-dependent. An independent step
    per input channel would make a single folded correction insufficient.
    Retain ordinary encoding for these cases and for custom replay kernels.
    """
    if (plan.scales or plan.unsigned_head is not None or plan.channel_tiles
            or plan.recurrent or plan.resizes or plan.retention or plan.post_gates
            or plan.direct_pool is not None or plan.suffix_replay or plan.indexed_cols):
        return {}
    nodes = spec.metadata["nodes"]
    uses: dict[int, int] = {}
    for node in nodes:
        for index in node["inputs"]:
            uses[index] = uses.get(index, 0) + 1

    result = {}
    for source, unit in plan.dynamic_units.items():
        if source not in plan.q28 or len(unit.readers) != 1 or source in plan.channel_links:
            continue
        reader = unit.readers[0]
        if reader not in plan.q28 or reader != unit.end + 1 or uses.get(unit.end) != 1:
            continue
        left, right = plan.q28[source], plan.q28[reader]
        node = nodes[reader]
        if (left.activation not in ("relu", "relu6") or right.activation != "identity"
                or left.pool is not None or right.pool is not None or reader in plan.per_channel
                or node["op"] != "conv2d" or node["inputs"] != [unit.end]
                or any(node["attrs"]["padding"]) or node["attrs"]["groups"] != 1
                or any(i in plan.recompute or i in plan.q28_skips or i in plan.packed
                       or i in plan.compact_sums for i in (source, reader))):
            continue
        shape = spec.arrays[node["params"]["weight"]].shape
        # Keep every partial dot and its magnitude below INT32_MAX, even
        # before the final coefficient-specific proof in the C emitter.
        if shape[2:] == (1, 1) and shape[1] * 255 * 128 <= 2147483647:
            result[reader] = source
    return result


def _filter_decl(spec, index, plan, names, weights, offsets) -> str:
    """Share the exact coefficients and activation flags across both schedules."""
    if index in plan.compact_sums and compact_sum_bound(spec, plan, index) is None:
        raise ConversionError(f"Unproven compact accumulator storage at node {index}")
    nodes = spec.metadata["nodes"]
    edge = plan.q28[index]
    params = nodes[index]["params"]
    relu = int(edge.relu)
    if plan.scales:
        lookup = ""
        activation = plan.integer_units[index].lookup
        if any(u.lookup is not None for u in plan.integer_units.values()):
            name = f"q28_lut_{index}" if activation is not None else "NULL"
            lookup = f", {name}"
        layout = ""
        if plan.coefficient_bits:
            gain_bits, bias_bits = plan.coefficient_bits[index]
            layout = f", GRAPH_ROW_I{gain_bits}_I{bias_bits}"
        fields = f"{weights}, q28_rows_{index}{layout}{lookup}, {relu}"
        if lookup and graph_integer.common_parity(nodes, plan) is None:
            op = nodes[activation]["op"] if activation is not None else ""
            fields += f", {graph_integer.LOOKUP_PARITY.get(op, 0)}"
    else:
        bias = names[params["bias"]] if "bias" in params else "NULL"
        scale = offset = "NULL"
        if edge.batchnorm is not None:
            bn = nodes[edge.batchnorm]["params"]
            scale, offset = names[bn["scale"]], names[bn["offset"]]
        height = 0
        if edge.pool is not None:
            height = 2 if nodes[edge.pool]["op"] == "maxpool2d" else 1
        activation = "RELU_U8" if plan.unsigned_head == index else edge.activation.upper()
        if index in plan.relu_grids.values():
            activation += "_U8"
        if index in plan.post_gates:
            activation = "IDENTITY"
        fields = (f"{weights}, {names[params['weight']]}_scale, {bias}, "
                  f"{scale}, {offset}, {plan.recompute.get(index, 0)}, "
                  f"{height}, GRAPH_DYN_{activation}, {relu}")
        if plan.compact_sums:
            width = sum_width(plan.compact_sums[index]) if index in plan.compact_sums else 0
            fields += f", {width}"
        if plan.channel_readers:
            reader = plan.channel_links.get(index)
            fields += (f", {plan.channel_offsets.get(index, -1)}, "
                       f"{plan.channel_offsets.get(reader, -1)}")
        if plan.direct_pool is not None or plan.pack_offsets:
            backward = 4 * plan.pack_offsets.get(index, 0)
            if backward and (index in plan.recompute or index in plan.channel_links
                             or index in plan.packed or edge.pool is not None
                             or backward < prod(nodes[index]["shape"])
                             or offsets[index] != offsets[nodes[index]["inputs"][0]]):
                raise ConversionError("Unsafe final projection destination")
            if plan.direct_pool is not None and edge.pool == plan.direct_pool:
                backward = 4 * (offsets[index] - offsets[edge.pool])
                if (backward < prod(nodes[edge.pool]["shape"]) or plan.recompute
                        or index in plan.channel_links or index in plan.per_channel):
                    raise ConversionError("Invalid direct Q28 pool placement")
            fields += f", {backward}"
    if plan.suffix_replay:
        active = int(index in plan.suffix_replay)
        fields += (f" GRAPH_AUTO_SUFFIX({active})" if "auto_repack" in plan.suffix_replay.values()
                   else f", {active}")
    if plan.relu_grids:
        fields += f", graph_relu_offset_{index}" if index in plan.relu_grids else ", NULL"
    fields += _pair_route(nodes, index, plan, offsets)
    return f"static const graph_q28_filter_t fixed_{index} = {{\n    {fields}\n}};\n\n"


def _pipeline_stage(spec, index, plan, names, src, offsets, step) -> str:
    """Emit both original filters. Only uncontracted tiles support sequential fallback."""
    pair = plan.channel_pairs[index]
    reader = pair.reader
    key = spec.metadata["nodes"][reader]["params"]["weight"]
    second = _filter_decl(spec, reader, plan, names, names[key] + "_q", offsets)
    tmp, dst = codes(offsets[index]), codes(offsets[reader])
    out = f"workspace->q28_step[{plan.scale_slots[reader]}]"
    scales = f"workspace->channel_steps + {plan.channel_offsets[reader]}u"
    extra = ""
    if any(p.split_after for p in plan.channel_pairs.values()):
        suffix = codes(pair.tile_word + pair.tile_bytes // 4) if pair.split_after else "NULL"
        extra = f",\n    {suffix}, {pair.split_after}"
    kernel = "graph_front_run" if pair.stride_two else "graph_pipe_run"
    if pair.downsample:
        kernel = "graph_downsample_run"
    paired = f"""const graph_pipe_t pipe_{index} = {{
    &graph_cfg_{index}, &graph_cfg_{reader}, &fixed_{index}, &fixed_{reader},
    {src}, {codes(pair.tile_word)}, {dst}, {scales}{extra}
}};

{out} = {step};
if ({kernel}(&pipe_{index}, &{out}) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}"""
    if pair.compact:
        return second + paired
    return second + f"""#if defined(GRAPH_CHANNEL_PIPE) && !defined(NN_GRAPH_SPLIT_{index})
{paired}
#else
{out} = {step};
if (graph_q28_conv(&graph_cfg_{index}, {src}, &fixed_{index}, {tmp},
                   &{out}, workspace->channel_steps) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}

{out} = 1.0f;
if (graph_q28_conv(&graph_cfg_{reader}, {tmp}, &fixed_{reader}, {dst},
                   &{out}, workspace->channel_steps) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}
#endif"""


def stage(spec, index, plan, names, weights, src, offsets, step) -> str:
    """Emit a fused dot product with either dynamic or offline coefficients."""
    nodes = spec.metadata["nodes"]
    params = nodes[index]["params"]
    edge = plan.q28[index]
    config = _filter_decl(spec, index, plan, names, weights, offsets)
    if index in plan.channel_pairs:
        return config + _pipeline_stage(spec, index, plan, names, src, offsets, step)

    # The dot pass must not touch its input. The packer subtracts this
    # displacement only after it has consumed the final input value.
    dst = codes(offsets[index] + plan.pack_offsets.get(index, 0))
    if index == 0 and plan.head_shift:
        dst = codes(offsets[index] - plan.head_shift)
    if plan.scales and edge.pool is not None:
        pool_rows = 2 if nodes[edge.pool]["op"] == "maxpool2d" else 1
        args = f"&graph_cfg_{index}, {src}, &fixed_{index}, {pool_rows}, {dst}"
        fallback = f"graph_q28_conv_max({args});"
        if _direct_pool(spec, index, plan):
            fallback = (
                f"#if GRAPH_DIRECT_MAX_ACTIVE && GRAPH_LAYER_DSP_ALLOWED({index})\n"
                f"graph_direct_max(&graph_cfg_{index}, {src}, &fixed_{index}, {dst});\n"
                f"#else\n{fallback}\n#endif"
            )
        return config + _static_call(plan, index, src, dst, fallback)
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
        return config + _static_call(plan, index, src, dst, f"graph_q28_{kernel}({args});")
    slot = plan.scale_slots[index]
    if index in plan.per_channel:
        # The scalar slot of a plane producer has no meaning to this reader.
        step = "1.0f"
    if step != f"workspace->q28_step[{slot}]":
        config += f"workspace->q28_step[{slot}] = {step};\n"
    target = f"&workspace->q28_step[{slot}]"
    args += f", {target}"
    rows = adaptive_rows(spec, plan, index)
    if rows.get("plane_scan"):
        kernel = "plane_retained"
        args += ", workspace->channel_steps" if plan.channel_readers else ", NULL"
    elif rows:
        kernel = "retained"
    elif matrix := adaptive_matrix(spec, plan, index):
        kernel = "matrix"
        if plan.retention:
            codec = matrix.get("codec", "tagged").upper()
            args += f", {matrix['capacity_bytes']}u, GRAPH_MATRIX_{codec}"
    if params["weight"] in plan.indexed_cols:
        key = params["weight"]
        kernel = "indexed"
        args += f", {names[key]}_indices, {plan.indexed_cols[key]}"
    if plan.channel_readers and kernel == "conv":
        args += ", workspace->channel_steps"
    if index in plan.peak_replay:
        kernel = "depth_peak"
        args += f", {names[params['weight']]}_limits"
    elif index in plan.private_replay:
        kernel = "depth_replay"
    call = f"graph_q28_{kernel}({args})"
    pool3 = pool3_eligible(spec, plan, index)
    transpose = plan.m7_transpose and index in plan.transpose_slots and kernel == "conv"
    feed = index - 1 in plan.m7_feeds
    if feed:
        if not transpose:
            raise ConversionError(f"Expected an M7 pointwise reader at node {index}")
        panel = codes(plan.m7_feeds[index - 1])
        prepared = args.replace(src, panel, 1)
        config += (
            f"#if defined(GRAPH_M7_FEED) && GRAPH_LAYER_AUTO({index})\n"
            f"if (graph_m7_project({prepared}, {panel}) != CNN_NORMAL) {{\n"
            "    return CNN_DATA_EXCEPTION;\n}\n#else\n"
        )
    if transpose:
        packed = codes(plan.transpose_slots[index])
        config += (f"#if defined(GRAPH_PROJECT_ENABLED) && GRAPH_LAYER_AUTO({index})"
                   f" && !defined(NN_GRAPH_PLANAR_{index})\n"
                   f"if (graph_m7_project({args}, {packed}) != CNN_NORMAL) {{\n"
                   "    return CNN_DATA_EXCEPTION;\n}\n#else\n")
    elif pool3:
        config += (f"#if GRAPH_POOL3_SELECTED({index})\n"
                   f"const graph_pool3_io_t io_{index} = {{{src}, {dst}, {target}}};\n\n"
                   f"if (graph_pool3_run(&graph_cfg_{index}, &fixed_{index}, &io_{index})"
                   " != CNN_NORMAL) {\n    return CNN_DATA_EXCEPTION;\n}\n#else\n")
    elif index in plan.packed:
        config += f"#if GRAPH_PACK_WINDOW && GRAPH_LAYER_AUTO({index})\n"
        memory = codes(plan.packed[index])
        config += (f"const graph_block_t block_{index} = {{{src}, {dst}, {memory}, "
                   f"{target}}};\n\n")
        config += (f"if (graph_packed_conv(&graph_cfg_{index}, &fixed_{index}, "
                   f"&block_{index}) != CNN_NORMAL) {{\n    return CNN_DATA_EXCEPTION;\n}}\n#else\n")
    config += f"if ({call} != CNN_NORMAL) {{\n    return CNN_DATA_EXCEPTION;\n}}"
    if transpose or pool3 or index in plan.packed:
        config += "\n#endif"
    if feed:
        config += "\n#endif"
    if index == 0 and plan.head_shift:
        size = prod(nodes[index]["shape"])
        config += ("\n\n/* 前向覆盖距离固定，归还借用前缀后再交给深度窗口。 */\n"
                   f"memmove({codes(offsets[index])}, {dst}, {size}u);")
    if index in plan.post_gates:
        count = prod(nodes[index]["shape"])
        table, _ = plan.post_gates[index]
        config += ("\n\n/* 重算和最后一次输入读取均已结束，此时才可写入门控表。 */\n"
                   f"graph_post_{edge.activation}({dst}, {count}u, workspace->q28_step[{slot}],\n"
                   f"    (int8_t *)(void *)workspace->arena + {table}u);")
    return config
