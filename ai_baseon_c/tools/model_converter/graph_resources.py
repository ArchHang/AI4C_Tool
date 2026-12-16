"""Plan typed buffers and cost a validated graph without rendering C source."""

import math
from dataclasses import dataclass, replace

from . import graph_integer, graph_q28, graph_resize, graph_stream
from .budget import WIDTHS, aligned_workspace
from .graph_memory import ArenaTrace, Scratch, place_scratch
from .graph_ops import (
    ADAPTIVE, AFFINE, EXTRA_ACTIVATIONS, IN_PLACE, OBJECT_LIMIT, POOL, RECURRENT,
    SILU_TABLE_MIN_ELEMENTS, VIEWS, needs_step, tensor_elements, tensor_shape, weight_fields,
)
from .graph_plan import GraphPlan, compact_intervals, make_plan
from .quantization import INT8, INT16
from .schema import ConversionError, GRAPH_INT8_POINTWISE, GRAPH_QUANTIZABLE_OPS, validate_precision


def _parameter_kinds(spec, precision, plan):
    floating, quantized, scales = set(), set(), set()
    for index, node in enumerate(spec.metadata["nodes"]):
        weights = set() if index in plan.floating else weight_fields(node)
        folded = plan.scales and (index in plan.q28 or index in plan.encoded_tail)
        for role, key in node["params"].items():
            if precision in ("both", "fp32") or (role not in weights and not folded):
                floating.add(key)
            if precision != "fp32" and role in weights:
                quantized.add(key)
                if not folded:
                    scales.add(key)
    if plan.numeric == INT16 and not quantized:
        raise ConversionError("INT16 requires a quantized Conv, Linear, RNN or LSTM projection")
    if precision != "fp32" and not any(
            node["op"] in GRAPH_QUANTIZABLE_OPS for node in spec.metadata["nodes"]):
        raise ConversionError("This graph has no INT8 operators; select fp32")
    for name in floating | quantized:
        array = spec.arrays[name]
        tensor_elements(array.shape)
        if name in quantized and math.prod(array.shape[1:]) > plan.numeric.max_terms:
            raise ConversionError(f"{plan.numeric.name.upper()} dot product for {name} may overflow "
                                  f"int{plan.numeric.accumulator_bits}; select fp32")
    return floating, quantized, scales


def _workspace(spec, precision, plan, *, projections=None):
    """Map aliases and last reads, then first-fit tensor intervals in one float arena."""
    nodes = graph_stream.state_nodes(spec) if plan.state_only else spec.metadata["nodes"]
    source_count = tensor_elements(tensor_shape(spec, -1))
    roots, ends, counts = {-1: -1}, {-1: -1}, {-1: source_count}
    quant_scratch = recurrent_scratch_size = 0
    quant_scratch_node = None
    requests = []
    last_reader = {producer: i for i, producer in plan.reused.items()}
    # In a dual package FP32 still needs the full tensors and pool outputs.
    tails, writes = {}, {}
    if precision == "int8" and plan.scales:
        for i in plan.plane_outputs:
            tails.update((j, i) for j in plan.fused[i])
        for pool, i in plan.fused_max_pools.items():
            tails.update((j, i) for j in range(i + 1, pool + 1))
    elif precision == "int8":
        for i in plan.q28:
            end = plan.dynamic_units[i].end
            tails.update((j, i) for j in range(i + 1, end + 1))
            layer = projections[i] if projections else graph_q28.projection(spec, plan, i)
            live = (tensor_elements(nodes[end]["shape"]) + 3) // 4
            writes[i] = max(live, layer.write_words(plan.recompute.get(i, 0)))
    silu_table = False
    for index, node in enumerate(nodes):
        op, sources = node["op"], node["inputs"]
        counts[index] = tensor_elements(node["shape"])
        if op in VIEWS and counts[index] != counts[sources[0]]:
            raise ConversionError(f"View at node {index} changes the number of elements")
        roots[index] = roots[sources[0]] if op in VIEWS else tails.get(index, index)
        if index in plan.resizes and plan.resizes[index].virtual:
            # The convolution reads the low-resolution source itself. Its last
            # use must extend through that convolution, including replay.
            roots[index] = roots[sources[0]]
            counts[index] = counts[sources[0]]
        ends[index] = index
        for source in sources:
            ends[roots[source]] = index
        if (precision != "fp32" and op in AFFINE and index not in plan.floating
                and index not in plan.encoded_inputs):
            needed = counts[sources[0]]
            if index in plan.per_channel and index not in plan.q28:
                needed = (math.prod(plan.resize_convs[index].source) if index in plan.resize_convs
                          else math.prod(tensor_shape(spec, sources[0])[2:]))
            # Only signed char may alias float storage. Keep halfwords in their own array.
            if plan.numeric == INT8 and index not in plan.reused:
                last = last_reader.get(index, index)
                final = plan.fused.get(last, (last,))[-1]
                if index in plan.channel_tiles:
                    final = max(final, plan.channel_tiles[index].reader)
                requests.append(Scratch("codes", index, final, needed))
            if needed > quant_scratch:
                quant_scratch = needed
                quant_scratch_node = node["name"]
        if (precision in ("int8", "both") and op == "silu" and index not in plan.encoded_tail
                and counts[index] >= SILU_TABLE_MIN_ELEMENTS):
            silu_table = True
            requests.append(Scratch("silu_table", index, index, 256))
        if op in RECURRENT:
            from .recurrent_graph_c import recurrent_code_count, recurrent_scratch
            input_shape = tensor_shape(spec, sources[0])
            if plan.numeric == INT16:
                needed = recurrent_code_count(node, input_shape)
                if needed > quant_scratch:
                    quant_scratch = needed
                    quant_scratch_node = node["name"]
            required = recurrent_scratch(node, input_shape, quantized=precision in ("int8", "both"))
            recurrent_scratch_size = max(recurrent_scratch_size, required)
            if required:
                requests.append(Scratch("recurrent", index, index, required * 4))
    output = spec.metadata["output"]
    # A tiled expansion rereads its input until the depthwise result is complete.
    # Mark all three buffers live at the reader, even if the source is a view.
    for i, tile in plan.channel_tiles.items():
        source = roots[nodes[i]["inputs"][0]]
        ends[source] = max(ends[source], tile.reader)
    if output not in roots or counts[output] != spec.dimensions["num_classes"]:
        raise ConversionError("Graph output is missing or disagrees with the declared output size")
    ends[roots[output]] = len(nodes)
    graph_q28.compact_counts(plan, counts, precision)
    offsets, aliases, active, capacity = {}, {}, {}, 0
    for index in range(-1, len(nodes)):
        if roots[index] == -1 and (plan.direct_input or plan.sequence_input):
            # Private input views share the caller's storage. Recurrent inputs
            # need only the current step's codes, regardless of sequence length.
            offsets[index] = 0
            continue
        if roots[index] != index:
            offsets[index] = offsets[roots[index]]
            aliases[index] = aliases[roots[index]]
            continue
        size = writes.get(index, counts[index])
        active = {root: offset for root, offset in active.items() if ends[root] >= index}
        reuse = None
        if index >= 0 and nodes[index]["op"] in IN_PLACE:
            candidates = nodes[index]["inputs"]
            if index in plan.merged_sums:
                # Write the result into the private projection, preserving
                # the skip input until its final read even for x + f(x).
                candidates = [index - 1]
            for source in candidates:
                root = roots[source]
                if ((index in plan.integer_units or index in plan.dynamic_units)
                        and nodes[source]["shape"] != nodes[index]["shape"]):
                    # Byte counts can round to the same word for a gate and
                    # its expanded plane. Never overwrite a broadcast operand.
                    continue
                if ends[root] == index and counts[root] == size:
                    reuse = root
                    break
        if reuse is None:
            offset = 0
            for root, start in sorted(active.items(), key=lambda pair: pair[1]):
                if offset + size <= start:
                    break
                offset = start + counts[root]
        else:
            offset = active.pop(reuse)
        offsets[index] = active[index] = offset
        aliases[index] = index if reuse is None else aliases[reuse]
        capacity = max(capacity, offset + size)
    # A stored dot product is four times wider while the kernel is running.
    # The usual size-ordered compaction is also safe with full write widths.
    allocation = {**counts, **writes}
    offsets, capacity = compact_intervals(offsets, aliases, ends, allocation, capacity)
    members = [("float", "arena", capacity)]
    if plan.q28 and not plan.scales:
        members.append(("float", "q28_step", max(plan.scale_slots.values()) + 1))
        if plan.channel_capacity:
            members.append(("float", "channel_steps", plan.channel_capacity))
    if plan.peaks or (plan.reused and not plan.scales):
        members.append(("float", "code_scale", 1))
    if recurrent_scratch_size:
        members.append(("float", "recurrent", recurrent_scratch_size))
    if quant_scratch:
        members.append((plan.numeric.name + "_t", "codes", quant_scratch))
    if silu_table:
        members.append(("int8_t", "silu_table", 256))
    if precision == "int8" and plan.q28 and not plan.scales:
        requests.extend(graph_q28.packing_requests(spec, plan))

    def place(base, words):
        candidate = [("float", "arena", words), *members[1:]]
        fields, mapping = place_scratch(candidate, requests, aliases, ends, base, counts,
                                        **({"writes": writes} if writes else {}))
        return fields, mapping, _workspace_bytes(candidate)

    fields, scratch, original_bytes = place(offsets, capacity)
    if any(size > counts[i] for i, size in writes.items()):
        # Retain the conservative layout when the new placement leaves too
        # little room for temporary codes or an aligned scratch array.
        compact, peak = compact_intervals(offsets, aliases, ends, allocation, capacity,
                                          live=counts)
        if peak < capacity:
            trial, mapping, before = place(compact, peak)
            if _workspace_bytes(trial) < _workspace_bytes(fields):
                offsets, capacity = compact, peak
                fields, scratch, original_bytes = trial, mapping, before
    members = fields
    trace = ArenaTrace(aliases, ends, counts, writes, requests, scratch)
    packed = {key[0]: offset for key, offset in scratch.items() if isinstance(key, tuple)}
    scratch = {i: offset for i, offset in scratch.items() if isinstance(i, int)}
    plan = replace(plan, scratch=scratch, packed=packed)
    if _workspace_bytes(members) > 0x7fffff00:
        raise ConversionError("Combined graph workspace exceeds the portable 32-bit object limit")
    # The high-water mark is a property of the final placement. The largest
    # single output need not reach it when residual inputs are still live.
    peak = next(i for i in aliases if offsets[i] + allocation[i] == capacity)
    locations = {
        "workspace_peak_node": nodes[peak]["name"] if peak >= 0 else "input",
        "quant_scratch_node": quant_scratch_node,
        "scratch_reuse_bytes": original_bytes - _workspace_bytes(members),
        "scratch_offsets_bytes": {nodes[i]["name"]: offset * 4 for i, offset in scratch.items()},
    }
    return offsets, members, locations, plan, trace


def _finish_layout(spec, kinds, counts, placement):
    """Build weight accounting and the manifest only once for the winning layout."""
    offsets, members, locations, plan, trace = placement
    locations["arena"] = trace.verify(offsets, members[0][2])
    locations.update(graph_q28.describe(spec, plan))
    if plan.resizes:
        locations["resize"] = graph_resize.describe(spec, plan)
    continuation = graph_stream.select(spec, offsets)
    if continuation is not None:
        stream = continuation.describe()
        size = ((_workspace_bytes(members) + 3) & ~3) + stream["additional_bytes"]
        if size <= OBJECT_LIMIT:
            locations["streaming"] = {**stream, "total_bytes": size}
        else:
            continuation = None
    payload, memory = _resources(spec, kinds, members, counts, plan)
    return GraphLayout(plan, kinds, offsets, members, locations, payload, memory, continuation)


def _workspace_bytes(members):
    return sum(WIDTHS[ctype] * count for ctype, _, count in members)


def _resources(spec, kinds, members, counts, plan):
    floating, quantized, scales = kinds
    sizes = {}
    for key, array in spec.arrays.items():
        sizes[key] = int(array.nbytes if key in floating else 0)
        if key in quantized:
            sizes[key] += int(array.size) * (plan.numeric.bits // 8)
        if key in scales:
            sizes[key] += 4 * int(array.shape[0])
    # Keep generated tables outside the namespace of checkpoint identifiers.
    sizes.update({f"activation_step:{i}": 4 * n for i, n in counts.items()
                  if needs_step(plan, i)})
    if plan.scales:
        for i in plan.q28:
            key = spec.metadata["nodes"][i]["params"]["weight"]
            sizes[f"q28_rows:{i}"] = 16 * int(spec.arrays[key].shape[0])
        extra = graph_integer.extra_bytes(spec.metadata["nodes"], plan)
        sizes.update({f"q28_extra:{i}": n for i, n in extra.items()})
    sizes.update({f"resize:{i}": item.table_bytes for i, item in plan.resizes.items()
                  if item.table_bytes})
    total = sum(sizes.values())
    if total > OBJECT_LIMIT:
        raise ConversionError("Parameter arrays exceed the portable signed 32-bit byte limit")
    memory = {"parameter_array_bytes": total, "fp32_bn_helper_bytes": 0,
              "workspace_bytes_lower_bound": _workspace_bytes(members),
              "cache_policy": "none", "weight_cache": {"policy": "none", "allocated_bytes": 0},
              "workspace_members": [{"type": t, "name": n, "elements": k} for t, n, k in members]}
    return sizes, memory


@dataclass(frozen=True)
class GraphLayout:
    """Storage contract consumed by both the C renderer and Studio estimates."""

    plan: GraphPlan
    kinds: tuple
    offsets: dict
    members: list
    locations: dict
    payload: dict
    memory: dict
    continuation: graph_stream.Stream | None


def plan_layout(spec, precision, fp32_depthwise=False, depthwise_per_channel=None,
                activation_policy="dynamic", q28=False, ram_budget_bytes=None,
                resize_policy="auto", *, minimize_workspace=False) -> GraphLayout:
    """Resolve lifetimes and types before allocating calibration or weight buffers."""
    validate_precision(spec, precision)
    plan = make_plan(spec, precision, fp32_depthwise, depthwise_per_channel)
    counts = {}
    if activation_policy == "static":
        from .graph_calibration import scale_counts
        counts = scale_counts(spec, plan, precision)
        plan = replace(plan, scales=counts, peaks={})
    elif activation_policy != "dynamic":
        raise ConversionError("Unknown activation policy")
    plan = graph_q28.select(spec, plan, q28, precision)
    plan = graph_resize.select(spec, precision, plan, resize_policy)
    kinds = _parameter_kinds(spec, precision, plan)
    budgeted = type(ram_budget_bytes) is int and 0 <= ram_budget_bytes < 2**63

    def layout(candidate):
        if candidate.q28 and not candidate.scales and precision == "int8":
            if minimize_workspace:
                # A zero trial ceiling ranks all schedules by allocation size.
                # Spend any slack in that size on retaining expensive channels.
                smallest = _fit_dynamic(spec, candidate, kinds, 0)
                ceiling = aligned_workspace(smallest.memory["workspace_members"])
                trial = _fit_dynamic(spec, candidate, kinds, ceiling)

                def rank(item):
                    stats = item.locations["q28"]["planning"]
                    return stats["workspace_bytes"], stats["extra_macs"]

                best = min((trial, smallest), key=rank)
                other = smallest if best is trial else trial
                report = best.locations["q28"]["planning"]
                report["budget_bytes"] = ram_budget_bytes
                report["target_workspace_bytes"] = ceiling
                report["layouts_evaluated"] += other.locations["q28"]["planning"]["layouts_evaluated"]
                return best
            if budgeted:
                return _fit_dynamic(spec, candidate, kinds, ram_budget_bytes)
        ordinary = _finish_layout(spec, kinds, counts, _workspace(spec, precision, candidate))
        size = aligned_workspace(ordinary.memory["workspace_members"])
        if (not budgeted or precision != "int8" or not candidate.integer_units
                or candidate.resizes or size <= ram_budget_bytes):
            return ordinary
        from . import graph_channel_tiles

        # Prefer the widest block which meets the budget. Keep the original
        # plan on ties and never trade a smaller local tensor for a larger arena.
        best = ordinary
        for width in (16, 8, 4, 2, 1):
            tiles = graph_channel_tiles.candidates(spec, candidate, width)
            if not tiles:
                continue
            tiled = replace(candidate, channel_tiles=tiles)
            trial = _finish_layout(spec, kinds, counts, _workspace(spec, precision, tiled))
            size = aligned_workspace(trial.memory["workspace_members"])
            if size < aligned_workspace(best.memory["workspace_members"]):
                best = trial
                if size <= ram_budget_bytes:
                    break
        if best is ordinary:
            return best
        # Try dropping small pairs which cannot by themselves cause the
        # measured peak. Accept a simplification only after replanning.
        goal = aligned_workspace(best.memory["workspace_members"])
        nodes = spec.metadata["nodes"]
        large = {i: t for i, t in best.plan.channel_tiles.items()
                 if (t.plane + t.output_plane) * nodes[i]["shape"][1] > goal}
        if large and len(large) < len(best.plan.channel_tiles):
            reduced = replace(candidate, channel_tiles=large)
            trial = _finish_layout(spec, kinds, counts, _workspace(spec, precision, reduced))
            if aligned_workspace(trial.memory["workspace_members"]) <= goal:
                return trial
        return best

    result = layout(plan)
    if minimize_workspace or not (budgeted and plan.resizes and resize_policy == "auto"):
        return result

    # Keep contiguous windows when they already fit. Compare actual aligned
    # layouts, since an alias can also extend the lifetime of an earlier tensor.
    def cost(choice):
        size = aligned_workspace(choice.memory["workspace_members"])
        replay = choice.locations.get("q28", {}).get("planning", {}).get("extra_macs", 0)
        return max(0, size - ram_budget_bytes), replay

    if cost(result) != (0, 0):
        compact = graph_resize.select(spec, precision, plan, "compact")
        if compact.has_resize_window:
            return min(result, layout(compact), key=cost)
    return result


def _fit_dynamic(spec, plan, kinds, budget):
    """Plan on the host. The target receives only the selected schedule."""
    from .graph_replay import choose_channels

    layers = {i: graph_q28.projection(spec, plan, i) for i in plan.q28}
    current = None

    def measure(replay):
        nonlocal current
        trial = replace(plan, recompute=replay)
        current = _workspace(spec, "int8", trial, projections=layers)
        return aligned_workspace([{"type": kind, "elements": n} for kind, _, n in current[1]])

    replay, choice = choose_channels(layers, budget, measure)
    if current[3].recompute != replay:
        measure(replay)
    layout = _finish_layout(spec, kinds, {}, current)
    layout.locations["q28"]["planning"] = {
        "layouts_evaluated": choice.layouts,
        "extra_macs": choice.extra_macs,
        "workspace_bytes": choice.workspace_bytes,
        "budget_bytes": budget,
        "optimal_for_fixed_allocator": choice.optimal,
    }
    return layout


def graph_resources(spec, precision, fp32_depthwise=False, depthwise_per_channel=None,
                    activation_policy="dynamic", q28=False, ram_budget_bytes=None,
                    resize_policy="auto"):
    """Return Studio's per-array payload and workspace accounting without reading samples."""
    layout = plan_layout(spec, precision, fp32_depthwise, depthwise_per_channel,
                         activation_policy, q28, ram_budget_bytes, resize_policy)
    return layout.payload, {**layout.memory, **layout.locations}
