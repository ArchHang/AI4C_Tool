"""Prove tensor geometry once, before rendering C or the deployment manifest.

A candidate must preserve the input encoding, tensor lifetime and output type.
The C preprocessor verifies the actual ISA. A disabled or unavailable kernel
always executes the same portable expression with the same buffer addresses.
"""

import math
from dataclasses import replace

from library_sources import ARM_TARGETS, supports_arm_dsp

from .graph_ops import ADAPTIVE, AFFINE, OBJECT_LIMIT, tensor_shape
from .graph_plan import GraphPlan
from .model_types import ConversionError, ModelSpec
from .quantization import INT8


def patch_terms(spec: ModelSpec, plan: GraphPlan, index: int) -> int:
    """Admit ordinary signed INT8 to FP32 windows with a bounded local copy."""
    node = spec.metadata["nodes"][index]
    if (node["op"] != "conv2d" or plan.numeric != INT8 or plan.scales or not plan.q28
            or index in plan.q28 or index in plan.floating or index in plan.per_channel
            or index in plan.resize_convs or index in plan.plane_outputs
            or index in plan.pool_bands or index in plan.channel_readers
            or index in plan.arm_sites or index in plan.projection_panels):
        return 0
    _, shape, (batch, inputs, outputs, groups) = spatial_config(spec, node)
    if (batch != 1 or groups != 1 or not 4 <= inputs <= 64 or outputs < 16
            or shape[4:] != [3, 3, 1, 1, 1, 1, 1, 1] or shape[:2] != shape[2:4]):
        return 0
    return 9 * inputs


def _as_hw(values, default):
    if len(values) == 1:
        return default, values[0]
    if len(values) != 2:
        raise ConversionError(f"Expected one or two spatial dimensions, got {values}")
    return tuple(values)


def spatial_config(spec, node):
    """Lower 1-D tensors to height 1 and keep all offsets within signed 32-bit indices."""
    op, attrs = node["op"], node["attrs"]
    src = tensor_shape(spec, node["inputs"][0])
    dst = node["shape"]
    ih, iw = _as_hw(src[2:], 1)
    oh, ow = _as_hw(dst[2:], 1)
    if op in ADAPTIVE:
        return "adaptive", [ih, iw, oh, ow] + [0] * 8, [src[0] * src[1]]
    if op in AFFINE:
        kernel = spec.arrays[node["params"]["weight"]].shape[2:]
        kind, other = "conv", [src[0], src[1], dst[1], attrs["groups"]]
    else:
        kernel = attrs["kernel_size"]
        kind = "pool"
        other = [src[0] * src[1], int(op.startswith("avg")),
                 int(attrs.get("count_include_pad", False)), attrs.get("divisor_override") or 0]
    kh, kw = _as_hw(kernel, 1)
    sy, sx = _as_hw(attrs["stride"], 1)
    py, px = _as_hw(attrs["padding"], 0)
    dy, dx = _as_hw(attrs.get("dilation", [1] * len(kernel)), 1)
    spatial = [ih, iw, oh, ow, kh, kw, sy, sx, py, px, dy, dx]
    if (max(*spatial, ih + py, iw + px, kh * kw,
            (oh - 1) * sy + (kh - 1) * dy, (ow - 1) * sx + (kw - 1) * dx) > OBJECT_LIMIT
            or min(spatial) < 0):
        raise ConversionError(f"Spatial indexing at {node['name']} exceeds signed 32-bit bounds")
    return kind, spatial, other


def _channel_gate(nodes, node, unit):
    """Return the broadcast operand only when its peer spans complete contiguous planes."""
    shape = node["shape"]
    if unit.relu or len(shape) < 3 or math.prod(shape[2:]) < 8:
        return None
    left, right = node["inputs"]
    if min(left, right) < 0:
        return None
    for gate, data in ((left, right), (right, left)):
        small = nodes[gate]["shape"]
        if (len(small) == len(shape) and small[:2] == shape[:2]
                and math.prod(small[2:]) == 1 and nodes[data]["shape"] == shape):
            return gate
    return None


def _m7_gate_sites(nodes: list, plan: GraphPlan) -> tuple[int, ...]:
    """Reserve the M7 helper only for substantial work on complete planes."""
    sites = tuple(
        i for i, unit in plan.dynamic_units.items()
        if nodes[i]["op"] == "mul" and len(nodes[i]["inputs"]) == 2
        and math.prod(nodes[i]["shape"][2:]) >= 16
        and _channel_gate(nodes, nodes[i], unit) is not None
    )
    # Policy threshold for sharing the extra code across all eligible gates.
    return sites if sum(math.prod(nodes[i]["shape"]) for i in sites) >= 16384 else ()


def arm_paths(target: str) -> tuple[bool, bool]:
    """Return the optional M7 and AArch64 paths for this bundle."""
    arm = ARM_TARGETS.get(target)
    dsp = supports_arm_dsp(target) and (target == "auto" or bool(arm and arm.schedule == 7))
    neon = target == "auto" or bool(arm and arm.cpu in ("cortex-a35", "cortex-a53"))
    return dsp, neon


def _dynamic_neon_sites(spec: ModelSpec, plan: GraphPlan) -> dict[str, list[int]]:
    """Identify work worth specializing before C target and weight checks.

    Keep private per-channel steps and the retained prefix intact. Pooling,
    partial input windows and shifted destinations have different write rules.
    """
    if (plan.scales or plan.has_resize_window or plan.channel_tiles
            or plan.direct_pool is not None or plan.unsigned_head is not None):
        return {}

    nodes = spec.metadata["nodes"]
    sites = {}
    for index, unit in plan.dynamic_units.items():
        node = nodes[index]
        if (node["op"] == "mul" and len(node["inputs"]) == 2
                and _channel_gate(nodes, node, unit) is not None
                and math.prod(node["shape"][2:]) >= 16):
            sites.setdefault("gate", []).append(index)

    for index, edge in plan.q28.items():
        node = nodes[index]
        if node["op"] not in ("conv1d", "conv2d"):
            continue
        _, shape, channels = spatial_config(spec, node)
        ih, iw, oh, ow, kh, kw, sy, sx, py, px, dy, dx = shape
        batch, inputs, outputs, groups = channels
        if batch != 1:
            continue
        if (ih == oh == kh == 1 and kw == 5 and groups == 1 and inputs >= 8
                and sx == dx == 1 and px == py == 0 and ow >= 8):
            sites.setdefault("five_row", []).append(index)
        if node["op"] != "conv2d" or edge.pool is not None:
            continue
        # Only a private scale can close at the end of this one register tile.
        # Shared projections still need the sums until the last channel.
        if (kh == kw == sy == sx == 1 and px == py == 0 and oh * ow in (8, 9)
                and inputs // groups >= 16 and index not in plan.compact_sums
                and (index not in plan.channel_links or edge.activation in ("relu", "relu6"))):
            sites.setdefault("micro", []).append(index)
        if (kh == kw == 1 and sy == sx == 1 and px == py == 0
                and oh * ow >= 16 and inputs // groups >= 8 and outputs * oh * ow >= 4096):
            sites.setdefault("pointwise", []).append(index)
            # Keep full accumulator panels within the selected lifetime. Channel-wise
            # compression reserves three temporary byte planes beyond the output.
            if groups == 1 and inputs >= 16 and inputs % 2 == 0 and outputs >= 16:
                sites.setdefault("quad", []).append(index)
        # A shared scale already gets a single table for large Hardswish
        # layers. Short independent planes would pay setup once per channel.
        if (edge.activation == "hardswish" and index in plan.channel_links
                and 8 <= oh * ow < 256):
            sites.setdefault("hswish", []).append(index)
        if (min(oh, ow) < 3 or sy != sx or sx not in (1, 2) or dx != 1 or dy != 1
                or kh != kw or kw not in (3, 5, 7) or px != py or px != kw // 2):
            continue
        depth = inputs == outputs == groups and groups > 1
        stem = (groups == 1 and inputs <= 4 and outputs >= 8 and kw == 3
                and sx == 2 and min(oh, ow) >= 7)
        if depth and (kw == 7 or min(oh, ow) < 7):
            sites.setdefault("fringe", []).append(index)
            sites.setdefault("spatial", []).append(index)
            continue
        if stem and iw % 32 == 0 and outputs * oh * ow >= 4096:
            sites.setdefault("wide", []).append(index)
        # Admission threshold for emitting the kernel, not a per-layer speed guarantee.
        if (depth or stem) and outputs * oh * ow >= 4096:
            sites.setdefault("spatial", []).append(index)

    # Both operands are live until the sum. Their scales are copied before the
    # output slot can alias one of them. Broadcast and fused ReLU use generic code.
    if "quad" in sites:
        for index, unit in plan.dynamic_units.items():
            node = nodes[index]
            if (node["op"] == "add" and not unit.relu and len(node["inputs"]) == 2
                    and all(nodes[src]["shape"] == node["shape"] for src in node["inputs"])
                    and math.prod(node["shape"]) % 8 == 0):
                sites.setdefault("residual", []).append(index)
    return sites


def schedule_feeds(spec: ModelSpec, plan: GraphPlan) -> GraphPlan:
    """Trade transpose traffic against repeated strided writes and extra DSP code."""
    nodes = spec.metadata["nodes"]
    accepted = {}
    if (plan.m7_transpose and plan.m7_feeds and not plan.trace_inputs
            and plan.stage_observer is None and not plan.indexed_cols
            and not plan.post_gates and not plan.recurrent and not plan.resizes
            and not plan.relu_grids and not plan.channel_tiles):
        for i, _ in plan.gate_slots.values():
            j = i + 1
            if (i not in plan.m7_feeds or j not in plan.transpose_slots
                    or j not in plan.dynamic_dsp or not _full_projection(plan, j)
                    or j in plan.channel_pairs or j in plan.per_channel or j in plan.pack_offsets
                    or j in plan.plane_outputs or j in plan.channel_offsets
                    or nodes[j]["inputs"] != [i]):
                continue
            accepted[i] = plan.m7_feeds[i]
    # Require several short planes to amortize the second writer. A single
    # large plane favors contiguous channel reads on the consumer side.
    traffic = sum(math.prod(nodes[i]["shape"]) for i in accepted)
    if len(accepted) < 2 or traffic < 96 * 1024:
        accepted = {}
    return replace(plan, m7_feeds=accepted)


def _grouped_chain(conv: dict[int, tuple[int, int]]) -> bool:
    """Share one encoder across a continuous chain of three or more private edges."""
    if len(conv) < 3:
        return False
    # A projection can read and write two different edges. Every consumer
    # has exactly one data input and producers precede consumers in the DAG.
    return sum(reader in conv for reader, _ in conv.values()) == len(conv) - 1


def schedule_pairs(spec: ModelSpec, plan: GraphPlan) -> GraphPlan:
    """Select private, fully retained 1×1 inputs from the final execution graph.

    The four-row consumer must run to completion without falling back to
    single-row reads. Complete sixteen-column tiles may change representation.
    All other positions and every shared tensor keep their original CHW order.
    """
    sites = dict(plan.dynamic_neon)
    nodes = spec.metadata["nodes"]
    if (not sites.get("quad") or plan.trace_inputs or plan.stage_observer is not None
            or plan.recurrent or plan.resizes or plan.indexed_cols or plan.relu_grids
            or plan.post_gates or not plan.allow_mean_sums):
        return plan

    producers = {unit.end: i for i, unit in plan.dynamic_units.items()}
    # Complete channel pipelines own their temporary rows. A compact pipeline
    # can also spill part of the nominal output beyond its first stored prefix.
    split = {p.reader for p in plan.channel_pairs.values() if p.compact}
    gates = set(sites.get("gate", ()))
    conv = {}
    for reader in sites["quad"]:
        node = nodes[reader]
        writer = producers.get(node["inputs"][0])
        if writer is None or writer >= reader or not _full_projection(plan, reader):
            continue
        unit = plan.dynamic_units[writer]
        shape = nodes[writer]["shape"]
        if (unit.readers != (reader,) or unit.end + 1 != reader
                or len(shape) != 4 or shape != nodes[unit.end]["shape"]
                or reader in plan.per_channel or reader in plan.channel_pairs
                or node["shape"][1] % 4 or shape[1] % 4):
            continue

        # Each avoided interleave handles sixteen bytes. A convolutional writer
        # also needs two independent affine rows live and a protected first pair.
        plane = math.prod(shape[2:])
        full = plane // 16 * 16
        groups = node["shape"][1] // 4
        reuse = (groups - 1) * full * shape[1]
        if reuse < 48 * 1024 or full * 4 < plane * 3:
            continue
        if writer in gates and unit.end == writer:
            sites.setdefault("paired_gate", []).append(writer)
            sites.setdefault("paired_input", []).append(reader)
        elif (nodes[writer]["op"] == "conv2d" and _full_projection(plan, writer)
              and plan.q28[writer].activation in ("identity", "relu", "relu6")
              and writer not in plan.plane_outputs and writer not in plan.pack_offsets
              and writer not in split and full == plane):
            conv[writer] = (reader, reuse)

    # Emitting two affine rows and protecting the first pair costs code.
    # Amortize that path across complete tiles at multiple independent sites.
    if len(conv) >= 2 and sum(n for _, n in conv.values()) >= 128 * 1024:
        sites["paired_conv"] = list(conv)
        if _grouped_chain(conv):
            sites["grouped_input"] = [j for j, _ in conv.values()]
        sites.setdefault("paired_input", []).extend(j for j, _ in conv.values())
    return replace(plan, dynamic_neon=sites)


def _full_projection(plan: GraphPlan, index: int) -> bool:
    """Exclude paths that can skip, replay or reorder part of the panel."""
    return (index in plan.q28 and plan.q28[index].pool is None
            and index not in plan.channel_links and index not in plan.recompute
            and index not in plan.compact_sums and index not in plan.packed
            and index not in plan.q28_skips
            and index not in plan.private_replay and index not in plan.peak_replay
            and index not in plan.retention)


def _dynamic_dsp_sites(spec: ModelSpec, plan: GraphPlan, *, speed: bool = False) -> tuple[int, ...]:
    """Select dense M7 pointwise layers with retained, full-width sums."""
    if (plan.has_resize_window or plan.channel_tiles or plan.direct_pool is not None
            or plan.unsigned_head is not None):
        return ()

    sites = []
    largest_macs = 0
    long_replay = False
    nodes = spec.metadata["nodes"]
    for index, edge in plan.q28.items():
        node = nodes[index]
        if node["op"] != "conv2d" or edge.pool is not None or index in plan.compact_sums:
            continue
        _, geometry, channels = spatial_config(spec, node)
        _, _, height, width, kh, kw, sy, sx, py, px, _, _ = geometry
        batch, inputs, outputs, groups = channels
        if (batch != 1 or groups != 1 or inputs < 16 or inputs % 2
                or (kh, kw, sy, sx, py, px) != (1, 1, 1, 1, 0, 0)):
            continue

        retained = outputs - plan.recompute.get(index, 0)
        minimum = 5 if index in plan.channel_links else 2
        if retained >= minimum and height * width >= 16 and outputs * height * width >= 1024:
            sites.append(index)
            largest_macs = max(largest_macs, retained * height * width * inputs)
            # Large spatial planes amortize the DSP pair setup even if RAM
            # holds only part of the projection. Leave short planes alone.
            if (speed and 512 <= height * width <= 1024 and inputs <= 48
                    and retained >= 4 and outputs - retained >= 3
                    and index not in plan.channel_links and index not in plan.per_channel):
                long_replay = True

    # On Cortex-M7, register pressure can outweigh fewer loads on small graphs.
    # Emit a second kernel only if a retained projection can amortize it.
    return tuple(sites) if long_replay or largest_macs >= 512 * 1024 else ()


def _direct_layouts(nodes: list, plan: GraphPlan) -> list[dict]:
    """Expose the storage decision and logical bytes, without assuming cache misses."""
    layouts = []
    for writer in (plan.dynamic_neon.get("paired_gate", []) +
                   plan.dynamic_neon.get("paired_conv", [])):
        reader, = plan.dynamic_units[writer].readers
        channels = nodes[writer]["shape"][1]
        plane = math.prod(nodes[writer]["shape"][2:])
        full = plane // 16 * 16
        slot = plan.pair_slots.get(writer)
        layouts.append({
            "producer": writer,
            "consumer": reader,
            "layout": "contiguous" if slot is not None else "in_place",
            "channel_block": 4 if reader in plan.dynamic_neon.get("grouped_input", ()) else 2,
            "producer_op": nodes[writer]["op"],
            "paired_bytes": full * channels,
            "tail_bytes": (plane - full) * channels,
            "borrowed_bytes": full * channels if slot is not None else 0,
            "arena_offset_bytes": 4 * slot if slot is not None else None,
            "four_row_groups": nodes[reader]["shape"][1] // 4,
        })
    return layouts


def a64_input_reuse(spec: ModelSpec, plan: GraphPlan) -> dict:
    """Bound a borrowed input panel relative to its owner's output, without allocating it.

    A group of four rows writes sixteen byte planes before compression. A
    pipeline instead consumes four full INT32 planes in the depthwise output.
    Never count compressed records, the spill area or a recomputed suffix.
    """
    panels = {}
    short_tail_bytes = 0
    direct = _direct_layouts(spec.metadata["nodes"], plan)
    prepared = set(plan.dynamic_neon.get("paired_input", ()))
    for index in plan.dynamic_neon.get("quad", ()):
        if index in prepared:
            continue
        if index in plan.compact_sums or index in plan.per_channel or plan.recompute.get(index):
            continue
        node = spec.metadata["nodes"][index]
        terms = int(spec.arrays[node["params"]["weight"]].shape[1])
        if terms % 4:
            continue
        plane = math.prod(node["shape"][2:])
        pair = plan.channel_pairs.get(index)
        if pair is not None and (pair.stride_two or pair.downsample):
            continue
        rows = int(node["shape"][1])
        if pair is not None and pair.split_after:
            rows = pair.split_after - pair.middle_records

        units = 1 if pair is None and index in plan.channel_links else 4
        spare = rows - terms // units
        if spare < 16:
            continue
        # The last group may end exactly where the interleaved input starts.
        groups = 1 + (spare * units - 16) // (4 * units)
        packed_bytes = terms * (plane // 16 * 16)
        # A partial fourth vector needs a second, planar reader on every
        # visit. Count the complete vectors separately from this setup cost.
        if plane < 4 * 16 and plane % 16:
            short_tail_bytes += (groups - 1) * packed_bytes
        panels[node["name"]] = {
            "owner": "depthwise" if pair is not None else "projection",
            "offset_in_output_bytes": spare * units * plane,
            "packed_bytes": packed_bytes,
            "four_row_groups": groups,
        }
    # Count bytes that would be interleaved repeatedly, not bytes on the DDR bus.
    # Small graphs can pay the copy and code-size cost without saving time.
    repeated = sum((p["four_row_groups"] - 1) * p["packed_bytes"] for p in panels.values())
    threshold = 1 << 20
    # An isolated short projection may dominate the byte count while the
    # other projections still pay for a larger shared loop. Do not penalize
    # a single-layer graph or a fused path that already needs that reader.
    shared = len(plan.dynamic_neon.get("quad", ())) > len(panels)
    defer = (shared and not plan.channel_pairs and not direct
             and repeated >= threshold and repeated - short_tail_bytes < threshold)
    return {
        "candidates": panels,
        **({"direct_layouts": direct, "direct_control": "NN_GRAPH_USE_DIRECT_LAYOUT"}
           if direct else {}),
        "repeated_interleave_bytes": repeated,
        "threshold_bytes": threshold,
        "short_tail_reuse_bytes": short_tail_bytes,
        "prefer_planar": defer,
        "enabled_by_default": repeated >= threshold and not defer,
        "control": "NN_GRAPH_USE_INPUT_PANEL",
    }


def m7_output_panels(spec: ModelSpec, plan: GraphPlan) -> dict[str, dict[str, int]]:
    """Account for temporary transposes inside unwritten byte planes.

    A pair of INT32 planes must precede the packed input. Cap the loop at
    the last even start fulfilling this inequality. Independently scaled
    channels retire immediately, so i earlier channels occupy i byte planes.
    """
    panels = {}
    for index in plan.dynamic_dsp:
        if (index not in plan.channel_links or index in plan.channel_pairs
                or index in plan.per_channel or plan.recompute.get(index)):
            continue
        node = spec.metadata["nodes"][index]
        outputs, terms = spec.arrays[node["params"]["weight"]].shape[:2]
        area = math.prod(node["shape"][2:])
        # Only the large dense M7 candidates are considered here. For small
        # planes a separate optional transpose slot may already be available.
        spare = outputs - terms
        if terms % 4 == 0 and area > 256 and spare >= 16:
            panels[node["name"]] = {
                "offset_in_output_bytes": spare * area,
                "transpose_bytes": terms * area,
                "paired_channels": 2 * (1 + (spare - 8) // 2),
            }
    return panels


def specialize(spec: ModelSpec, plan: GraphPlan, options) -> GraphPlan:
    """Identify whole signed INT8 planes with geometry known at conversion time.

    The port's UINT8 zero point has already been applied by the input encoder.
    Dynamic projections may share only the retained prefix during the first
    pass. Cropped windows, incompatible aliases and replayed rows stay separate.
    """
    if not plan.scales:
        if plan.numeric != INT8 or not plan.q28 or options.optimize in ("ram", "flash"):
            return plan

        # Parameter caps exclude instructions. A physical Flash cap cannot
        # admit more code without a linked size. The stack floor is a measured
        # eligibility policy, not a guarantee for an arbitrary toolchain.
        device = options.device
        stack = device.stack_bytes if device else None
        bounded = options.flash_budget_bytes is not None or stack is not None
        if device and device.device_flash_bytes is not None:
            return plan
        if bounded and (options.optimize != "speed" or (stack is not None and stack < 8192)):
            return plan

        dsp, neon = arm_paths(options.runtime_target)
        candidates = _dynamic_neon_sites(spec, plan) if neon or dsp else {}
        sites = candidates if neon else {}
        # M7 has higher setup cost for byte-to-halfword expansion. Small
        # channel counts keep the existing generic window even in mixed graphs.
        five = ()
        if dsp and not bounded:
            five = tuple(i for i in candidates.get("five_row", ())
                         if spatial_config(spec, spec.metadata["nodes"][i])[2][1] >= 24)
        if bounded:
            # The 1×1 kernels reuse retained sums. Exclude the spatial kernels
            # with an extra 400-byte patch and unrelated specializations.
            sites = {key: sites[key] for key in ("pointwise", "quad") if key in sites}
        speed = (options.optimize == "speed" and not bounded
                 and options.peak_policy != "certified" and not options.replay_profile)
        panels = _dynamic_dsp_sites(spec, plan, speed=speed) if dsp else ()
        stems = []
        transpose = False
        extended = 0
        if (dsp and not bounded and not plan.has_resize_window and not plan.channel_tiles
                and plan.unsigned_head is None and not plan.compact_sums):
            work = 0
            for index, edge in plan.q28.items():
                node = spec.metadata["nodes"][index]
                if node["op"] != "conv2d" or edge.pool is not None:
                    continue
                _, shape, (_, inputs, outputs, groups) = spatial_config(spec, node)
                _, width, oh, ow, kh, kw, sy, sx, py, px, dy, dx = shape
                if index in plan.transpose_slots:
                    macs = inputs * outputs * oh * ow
                    if oh * ow <= 256:
                        work += macs
                    else:
                        extended += macs
                if (groups == 1 and inputs <= 4 and outputs >= 8 and width % 8 == 0
                        and kh == kw == 3 and sy == sx == 2 and px == py == dy == dx == 1
                        and oh * ow * outputs >= 16384):
                    stems.append(index)
            transpose = work >= 512 * 1024
            extended = work + extended
        gates = ()
        if dsp and not bounded and options.optimize in ("balanced", "speed"):
            gates = _m7_gate_sites(spec.metadata["nodes"], plan)
        return replace(plan, dynamic_neon=sites, dynamic_dsp=panels, m7_gates=gates, m7_five=five,
                       m7_transpose=transpose, m7_extend=extended >= 512 * 1024, m7_stems=tuple(stems))

    if (not plan.q28 or plan.numeric != INT8
            or options.optimize == "flash" or plan.has_resize_window or plan.channel_tiles
            or plan.recompute or plan.direct_pool is not None):
        return plan

    # A channel gate only needs a contiguous plane. No ISA-specific scratch.
    nodes = spec.metadata["nodes"]
    gates = {}
    for index, unit in plan.integer_units.items():
        if nodes[index]["op"] == "mul":
            gate = _channel_gate(nodes, nodes[index], unit)
            if gate is not None:
                gates[index] = gate
    plan = replace(plan, channel_gates=gates)
    dsp, neon = arm_paths(options.runtime_target)
    if not (dsp or neon):
        return plan

    # A reservation is not proof of a compiled stack bound. Avoid extra local
    # arrays in projects with a small explicit stack allowance.
    stack = options.device.stack_bytes if options.device else None
    if stack is not None and stack < 1536:
        return plan

    sites = {}
    for index, node in enumerate(nodes):
        if node["op"] != "conv2d" or index in plan.floating or index in plan.resize_convs:
            continue
        _, shape, (batch, inputs, outputs, groups) = spatial_config(spec, node)
        _, width, oh, ow, kh, kw, sy, sx, py, px, dy, dx = shape
        if batch != 1 or dy != 1 or dx != 1 or kh != kw:
            continue
        edge = plan.q28.get(index)
        if edge is not None and edge.pool is not None:
            continue
        if (kw == 1 and groups == 1 and sx == sy == 1 and px == py == 0
                and inputs >= 8 and inputs % 4 == 0 and outputs >= 8 and oh * ow >= 4):
            if dsp and edge is not None:
                sites[index] = "panel"
            elif dsp and index not in plan.per_channel and index not in plan.plane_outputs:
                sites[index] = "panel_post"
            continue
        if sy != sx or sx not in (1, 2) or py != px or px != kw // 2:
            continue
        if (kw == 3 and groups == 1 and inputs <= 16 and outputs >= 8
                and ow % 4 == 0 and ow >= 4):
            if edge is not None:
                # One grey plane with the minimum output reuse benefits from
                # the M7 DSP gather, but the A35 already has a faster row path.
                if inputs == 1 and outputs == 8 and sx == 2:
                    if dsp:
                        sites[index] = "patch_m7"
                else:
                    sites[index] = "patch"
            elif index in plan.plane_outputs:
                sites[index] = "planes"
        elif (edge is not None and inputs == outputs == groups and groups > 1
              and kw in (3, 5) and 4 <= width <= (112 if kw == 3 else 56)):
            if neon and width <= 16 and ow % 4 == 0:
                sites[index] = "rows"
            elif dsp:
                sites[index] = "rows_m7"
    # Both output types reuse the same four-column DSP panel.
    if "panel" not in sites.values():
        sites = {i: kind for i, kind in sites.items() if kind != "panel_post"}
    return replace(plan, arm_sites=sites)


def specialization_flags(spec, plan, flags):
    """Size local arrays from all eligible layers, never from a runtime tensor."""
    if plan.channel_gates:
        flags["CHANNEL_GATES"] = True
    if not plan.arm_sites:
        return

    flags["ARM_SITES"] = True
    shapes = [spec.arrays[spec.metadata["nodes"][i]["params"]["weight"]].shape
              for i, kind in plan.arm_sites.items() if kind in ("patch", "patch_m7", "planes")]
    if shapes:
        flags["PATCH_TAPS"] = max(math.prod(shape[1:]) for shape in shapes)

    # The last block can start at the last real input column. A four-lane
    # stride-two DSP read reaches 3*2+4 bytes past it, NEON at most 7*2+4.
    pitches = {3: 0, 5: 0}
    for i, kind in plan.arm_sites.items():
        if kind in ("rows", "rows_m7"):
            _, spatial, _ = spatial_config(spec, spec.metadata["nodes"][i])
            width, kernel = spatial[1], spatial[5]
            guard = 18 if kind == "rows" else 10
            pitches[kernel] = max(pitches[kernel], (width + guard + 7) // 8 * 8)
            # Avoid including a second five-tap loop for stride two or tiny planes.
            if (kernel == 5 and spatial[7] == 1
                    and math.prod(spec.metadata["nodes"][i]["shape"]) >= 4096):
                flags["RING_FIVE"] = True
    if any(pitches.values()):
        flags["RING_PITCH3"] = pitches[3]
        flags["RING_PITCH5"] = pitches[5]
        flags["RING_BYTES"] = max(k * pitch for k, pitch in pitches.items())

    for kind in sorted(set(plan.arm_sites.values())):
        flags[f"SITE_{kind.upper()}"] = True


# The candidate name in the manifest also selects its C guard and signature.
_CALLS = {
    "patch": ("defined(GRAPH_PATCH4_ACTIVE)", "graph_patch4_conv"),
    "patch_m7": ("defined(GRAPH_PATCH4_ACTIVE) && GRAPH_SPECIAL_M7", "graph_patch4_conv"),
    "rows": ("defined(GRAPH_RING_ACTIVE)", "graph_ring_conv"),
    "rows_m7": ("defined(GRAPH_RING_ACTIVE) && GRAPH_SPECIAL_M7", "graph_ring_conv"),
    "panel": ("GRAPH_PANEL_ENABLED && NN_GRAPH_USE_POINTWISE && GRAPH_SPECIAL_M7",
              "graph_panel_conv"),
    "panel_post": ("defined(GRAPH_PANEL_POST_ACTIVE)", "graph_panel_post"),
}


def dispatch(site: str, index: int, args: str, fallback: str) -> str:
    """Retain per-layer overrides even when two kernels share a global ISA guard."""
    condition, kernel = _CALLS[site]
    return (
        f"#if {condition}\n"
        f"if (GRAPH_LAYER_AUTO({index})) {{\n"
        f"    {kernel}({args});\n"
        "} else\n#endif\n{\n"
        f"    {fallback}\n}}"
    )
