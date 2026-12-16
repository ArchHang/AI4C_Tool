"""Select INT8 connections and lower convolutions and projections to Q28."""

from dataclasses import dataclass, replace
from math import prod

import numpy as np

from . import graph_integer
from .graph_memory import Scratch
from .graph_ops import AFFINE, CONVOLUTIONS, VIEWS
from .graph_plan import GraphPlan, make_plan
from .graph_replay import Projection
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
                  "relu6", "abs", "silu", "hardsigmoid", "hardswish")))):
            activation = op
        elif (op in graph_integer.MAXIMUM and pool is None
              and nodes[index]["op"] in CONVOLUTIONS
              and activation in ("identity", "relu", "relu6", "hardsigmoid")
              and _supported_pool(node, nodes[cursor])
              and nodes[cursor]["shape"] == nodes[index]["shape"]):
            pool = cursor + 1
        elif op not in VIEWS:
            break
        cursor += 1

    readers = tuple(uses[cursor])
    positive = activation in ("relu", "relu6", "hardsigmoid")
    unit = graph_integer.Unit(cursor, readers, bn=bn, relu=positive)
    edge = Edge(readers[0] if readers else -1, bn, positive, pool, activation)
    return unit, edge


def _dynamic_units(spec, plan):
    """Separate byte tensors from float-only readers, including model outputs."""
    nodes = spec.metadata["nodes"]
    uses = [[] for _ in nodes]
    for i, node in enumerate(nodes):
        for source in node["inputs"]:
            if source >= 0:
                uses[source].append(i)
    uses[spec.metadata["output"]].append(len(nodes))

    live, edges, skipped = {}, {}, {}
    for i, node in enumerate(nodes):
        if node["op"] in AFFINE:
            if i in plan.floating or (i in plan.per_channel and node["shape"][0] != 1):
                skipped[i] = "floating depthwise or multiple batches"
                continue
        elif node["op"] in {"add", "mul", "resize"} | graph_integer.MEAN:
            if not graph_integer.eligible(nodes, i, plan):
                continue
        else:
            continue
        if node["op"] == "resize":
            live[i] = graph_integer.Unit(i, tuple(uses[i]))
            continue
        unit, edge = _dynamic_tail(nodes, i, uses)
        live[i] = unit
        if node["op"] in AFFINE:
            edges[i] = edge

    # Keep a step vector live only across one private edge. Consecutive
    # depthwise layers receive non-overlapping slices of the same vector.
    for source, unit in list(live.items()):
        if any(t in plan.per_channel for t in unit.readers):
            if unit.readers != (unit.end + 1,):
                del live[source]

    # An affine may still consume bytes when its own output is floating.
    # A join must have byte inputs on both sides and a compatible consumer.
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
    return bool(_dynamic_units(spec, plan)[1])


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


def select(spec: ModelSpec, plan: GraphPlan, enabled: bool, precision: str) -> GraphPlan:
    """Preserve the original FP32 schedule and change only safe INT8 edges."""
    if type(enabled) is not bool or (enabled and precision not in ("int8", "both")):
        raise ConversionError("q28 requires a boolean switch and an INT8 graph")
    if not enabled:
        return plan
    nodes = spec.metadata["nodes"]
    edges, skipped, dynamic = {}, {}, {}
    units = graph_integer.select_units(spec, plan) if plan.scales else {}
    if not plan.scales:
        dynamic, edges, skipped = _dynamic_units(spec, plan)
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
        raise ConversionError("没有可用的 Q28 层间连接。请检查分支、激活与池化条件，或选择浮点重定标。")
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
    return _place_channel_steps(nodes, selected)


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
        "scope": "Shape candidates only. Compiler ISA, flags and tails select actual instructions.",
        "families": families, "activation": "signed int8 [-127,127]",
        "accumulator": "int32", "weight_scale_axis": 0, "rounding": "nearest_even",
        "layout": "contiguous NCW/NCHW or last-axis linear",
        "fallback": "scalar C",
    }
    if panels:
        contract["dsp_panel"] = {
            "nodes": panels, "temporary_stack_arrays_bytes": 512,
            "automatic_target": "Cortex-M7 with DSP", "control": "NN_GRAPH_DSP_PANEL",
        }
    return {**spatial, "kernel_candidates": contract}


def describe(spec: ModelSpec, plan: GraphPlan) -> dict:
    """Explain integer segments and the float boundaries in the manifest."""
    if not plan.q28:
        return {}
    nodes = spec.metadata["nodes"]
    paths = graph_integer.paths(nodes, plan)
    return {"q28": {
        "mode": "static" if plan.scales else "dynamic",
        "fraction_bits": 28,
        **({"channel_step_offsets_bytes": {nodes[i]["name"]: 4 * offset
                                           for i, offset in plan.channel_offsets.items()},
            "channel_step_bytes": plan.channel_capacity * 4} if plan.channel_offsets else {}),
        **kernel_candidates(spec, plan),
        **({"dynamic_buffers": dynamic_buffers(spec, plan)} if not plan.scales else {}),
        **({"channel_links": {nodes[i]["name"]: nodes[j]["name"]
                              for i, j in plan.channel_links.items()}}
           if plan.channel_links else {}),
        "range": [-127, 127],
        "fused_residuals": [nodes[i]["name"] for i in plan.merged_sums],
        **({"fused_max_pools": {nodes[i]["name"]: nodes[j]["name"]
                                for i, j in plan.fused_max_pools.items()}}
           if plan.scales else {}),
        "paths": paths,
        "lookup_entries": {nodes[u.lookup]["name"]: 2 * graph_integer.LUT_RADIUS + 1
                           for u in plan.integer_units.values() if u.lookup is not None},
        "integer_operators": [nodes[i]["name"] for i in sorted(
            set(plan.dynamic_units) | set(plan.integer_units) | plan.encoded_tail | plan.encoded_pools)],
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
    minimum = (worst + 127 * residual) * (1 << 28) / (8.0e18 - bound - 128)
    floor = np.nextafter(minimum.astype(np.float32), np.float32(np.inf))
    if np.ndim(sy):
        sy = np.maximum(sy, floor)
        divisor = sy[:, None]
    else:
        sy = max(float(sy), float(floor.max()))
        divisor = sy
    # The output step is independent of the chosen coefficient precision.
    # Always quantize from the real coefficients, never shift rounded Q28 rows.
    factor = 1 << fraction_bits
    rows = np.rint(np.column_stack((gain, bias)) / divisor * factor)
    # Leave headroom for rounding the bound itself, even on binary64 hosts.
    maximum = np.abs(rows[:, 0]) * bound + np.abs(rows[:, 1])
    if residual:
        maximum += round(residual * factor / sy) * 127
    if not np.all(maximum < 9.0e18):
        raise ConversionError(f"Q28 overflow risk at {nodes[index]['name']}. "
                              "Check calibration data or use floating requantization.")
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
                      index in plan.channel_links, split)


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


def packing_requests(spec: ModelSpec, plan: GraphPlan):
    """Only a single-pass producer can use the buffered kernels."""
    nodes = spec.metadata["nodes"]
    for index, edge in plan.q28.items():
        if (index in plan.recompute or index in plan.channel_links or index in plan.resize_convs
                or nodes[index]["op"] not in CONVOLUTIONS):
            continue
        if nodes[index]["shape"][0] != 1:
            continue
        if edge.pool is not None and nodes[edge.pool]["op"] != "maxpool1d":
            continue
        size = _packed_bytes(spec, index)
        if size:
            yield Scratch("packed", index, index, size, optional=True)


def dynamic_buffers(spec, plan):
    """Expose transient INT32 occupancy separately from live downstream bytes."""
    nodes = spec.metadata["nodes"]
    buffers = {}
    for i, edge in plan.q28.items():
        layer = projection(spec, plan, i)
        replay = plan.recompute.get(i, 0)
        output = prod(nodes[plan.dynamic_units[i].end]["shape"])
        buffers[nodes[i]["name"]] = {
            "mode": "retain" if not replay else (
                "partial" if replay < layer.channels else "recompute"),
            "dot_passes": 2 if replay else 1,
            "retained_channels": layer.channels - replay,
            "recomputed_channels": replay,
            "extra_macs": replay * layer.macs_per_channel,
            "accumulator_bytes": layer.accumulator_bytes(replay),
            "output_bytes": output,
            "peak_write_bytes": max(layer.write_words(replay), (output + 3) // 4) * 4,
            **({"packed_offset_bytes": plan.packed[i] * 4,
                "packed_capacity_bytes": _packed_bytes(spec, i)}
               if i in plan.packed else {}),
            "activation": edge.activation,
        }
    return buffers


def codes(offset: int) -> str:
    """Address a byte view of the arena, whose offsets are expressed in floats."""
    return f"((int8_t *)(void *)workspace->arena + {offset * 4}u)"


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
    mean = node["op"] in graph_integer.MEAN
    if mean:
        source = nodes[left]["shape"]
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
    return (
        f"const graph_q28_join_t join_{index} = {{\n"
        f"    {codes(offsets[left])}, {codes(offsets[right])},\n"
        f"    workspace->q28_step[{a}], workspace->q28_step[{b}],\n"
        f"    {planes}, {height}, {width}, {kh}, {kw}, "
        f"{broadcast[0]}, {broadcast[1]}, GRAPH_JOIN_{kind}, {int(unit.relu)}\n"
        "};\n\n"
        f"if (graph_q28_join(&join_{index}, {codes(offsets[index])}, "
        f"&workspace->q28_step[{slot}]) != CNN_NORMAL) {{\n"
        "    return CNN_DATA_EXCEPTION;\n}"
    )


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
                  f"{scale}, {offset}, {plan.recompute.get(index, 0)}, "
                  f"{height}, GRAPH_DYN_{edge.activation.upper()}, {relu}")
        if plan.channel_readers:
            reader = plan.channel_links.get(index)
            fields += (f", {plan.channel_offsets.get(index, -1)}, "
                       f"{plan.channel_offsets.get(reader, -1)}")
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
    slot = plan.scale_slots[index]
    if index in plan.per_channel:
        # The scalar slot of a plane producer has no meaning to this reader.
        step = "1.0f"
    if step != f"workspace->q28_step[{slot}]":
        config += f"workspace->q28_step[{slot}] = {step};\n"
    target = f"&workspace->q28_step[{slot}]"
    args += f", {target}"
    if plan.channel_readers and kernel == "conv":
        args += ", workspace->channel_steps"
    call = f"graph_q28_{kernel}({args})"
    if index in plan.packed:
        config += "#if GRAPH_PACK_WINDOW\n"
        memory = codes(plan.packed[index])
        config += (f"const graph_block_t block_{index} = {{{src}, {dst}, {memory}, "
                   f"{target}}};\n\n")
        config += (f"if (graph_packed_conv(&graph_cfg_{index}, &fixed_{index}, "
                   f"&block_{index}) != CNN_NORMAL) {{\n    return CNN_DATA_EXCEPTION;\n}}\n#else\n")
    config += f"if ({call} != CNN_NORMAL) {{\n    return CNN_DATA_EXCEPTION;\n}}"
    return config + ("\n#endif" if index in plan.packed else "")
