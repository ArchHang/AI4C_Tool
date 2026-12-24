"""Plan typed buffers and cost a validated graph without rendering C source."""

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

from . import graph_integer, graph_q28, graph_resize, graph_stream, recurrent_schedule
from .budget import WIDTHS, aligned_workspace
from .graph_memory import ArenaTrace, Scratch, place_scratch
from .graph_ops import (
    ADAPTIVE, AFFINE, EXTRA_ACTIVATIONS, IN_PLACE, OBJECT_LIMIT, POOL, RECURRENT,
    SILU_TABLE_MIN_ELEMENTS, VIEWS, needs_step, tensor_elements, tensor_shape, weight_fields,
)
from .graph_plan import GraphPlan, compact_intervals, make_plan
from .model_types import ModelSpec
from .quantization import INT8, INT16
from .schema import ConversionError, GRAPH_INT8_POINTWISE, GRAPH_QUANTIZABLE_OPS, validate_precision

# Bound data movement when a budget misses the ordinary arena by only a few
# bytes. This is a traffic heuristic, not a target-independent timing model.
_MAX_COPY_PER_SAVED_BYTE = 8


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
        raise ConversionError("INT16 requires a quantized Conv, Linear, RNN, GRU or LSTM projection")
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


def _workspace(spec, precision, plan, *, projections=None, split_pool=None,
               keep_packed=frozenset()):
    """Map aliases and last reads, then first-fit tensor intervals in one float arena."""
    nodes = graph_stream.state_nodes(spec) if plan.state_only else spec.metadata["nodes"]
    source_count = tensor_elements(tensor_shape(spec, -1))
    roots, ends, counts = {-1: -1}, {-1: -1}, {-1: source_count}
    quant_scratch = recurrent_scratch_size = 0
    quant_scratch_node = None
    promoted = frozenset(plan.recurrent.get("int16_activations", ()))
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
            # A fused pool is already reduced to bytes. Splitting its alias
            # keeps both ranges live during the generated memcpy, then frees
            # the producer's prefix before the next INT32 accumulation.
            split = plan.q28[i].pool if i == split_pool else end + 1
            tails.update((j, i if j < split else split) for j in range(i + 1, end + 1))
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
            if op == "linear" and node["params"]["weight"] in promoted:
                needed *= 2
            if index in plan.dense_rows:
                needed = plan.dense_rows[index][1]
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
            required = recurrent_scratch(node, input_shape, quantized=precision in ("int8", "both"),
                                         block=plan.recurrent.get("block", 1), promoted=promoted)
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
        if roots[index] == -1 and plan.reads_external_input:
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
    if precision == "int8" and plan.q28:
        requests.extend(graph_q28.packing_requests(spec, plan))

    def place(base, words):
        candidate = [("float", "arena", words), *members[1:]]
        options = {"writes": writes, "keep_packed": keep_packed} if writes else {}
        fields, mapping = place_scratch(candidate, requests, aliases, ends, base, counts, **options)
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
    if plan.scales and plan.q28:
        plan = replace(plan, static_strips=graph_q28.static_strips(spec, plan))
    if _workspace_bytes(members) > 0x7fffff00:
        raise ConversionError("Combined graph workspace exceeds the portable 32-bit object limit")
    # The high-water mark is a property of the final placement. The largest
    # single output need not reach it when residual inputs are still live.
    peak = next(i for i in aliases if offsets[i] + allocation[i] == capacity)
    locations = {
        "workspace_peak_node": nodes[peak]["name"] if peak >= 0 else "input",
        "quant_scratch_node": quant_scratch_node,
        "scratch_reuse_bytes": max(0, original_bytes - _workspace_bytes(members)),
        "scratch_offsets_bytes": {nodes[i]["name"]: offset * 4 for i, offset in scratch.items()},
    }
    return offsets, members, locations, plan, trace


def _finish_layout(spec, kinds, counts, placement):
    """Build weight accounting and the manifest only once for the winning layout."""
    offsets, members, locations, plan, trace = placement
    locations["arena"] = trace.verify(offsets, members[0][2])
    locations.update(graph_q28.describe(spec, plan))
    if plan.recurrent:
        locations["recurrent"] = plan.recurrent
    if plan.gate_owner is not None:
        locations["fixed_gates"] = {"fraction_bits": 20, "method": "quadratic_q20_v1",
                                    "intervals": 128, "table_bytes": recurrent_schedule.GATE_TABLE_BYTES,
                                    "first_layer": spec.metadata["nodes"][plan.gate_owner]["name"]}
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
    if plan.head_offset_bytes:
        head = plan.q28[plan.unsigned_head].consumer
        sizes[f"head_offset:{head}"] = plan.head_offset_bytes
    if plan.gate_owner is not None:
        sizes[f"fixed_gates:{plan.gate_owner}"] = recurrent_schedule.GATE_TABLE_BYTES
    sizes.update({f"activation_step:{i}": 4 * n for i, n in counts.items()
                  if needs_step(plan, i)})
    gates = graph_q28.gate_nodes(plan)
    if gates:
        sizes[f"q28_extra:{gates[0]}"] = 2 * graph_q28.GATE_ENTRIES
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
                resize_policy="auto", *, minimize_workspace=False,
                float_outputs=frozenset(), recurrent_block=1,
                recurrent_policy="dynamic", fixed_gates=False) -> GraphLayout:
    """Resolve lifetimes and types before allocating calibration or weight buffers."""
    validate_precision(spec, precision)
    plan = make_plan(spec, precision, fp32_depthwise, depthwise_per_channel)
    if fixed_gates:
        plan = replace(plan, gate_owner=recurrent_schedule.gate_owner(spec))
    if precision in ("int8", "both"):
        recurrent = recurrent_schedule.describe(spec, recurrent_block, recurrent_policy)
        if recurrent:
            plan = replace(plan, recurrent=recurrent)
    counts = {}
    if activation_policy == "static":
        from .graph_calibration import scale_counts
        counts = scale_counts(spec, plan, precision)
        plan = replace(plan, scales=counts, peaks={})
    elif activation_policy != "dynamic":
        raise ConversionError("Unknown activation policy")
    plan = graph_q28.select(spec, plan, q28, precision, float_outputs=float_outputs)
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
                return _fit_dynamic(spec, candidate, kinds, ram_budget_bytes, allow_move=True)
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


def with_mixed_activations(spec, precision, layout: GraphLayout, keys) -> GraphLayout:
    """Reallocate a dynamic graph with the same operators and a wider byte scratch."""
    recurrent = dict(layout.plan.recurrent, int16_activations=sorted(keys), matrix_weight_bits=8)
    plan = replace(layout.plan, recurrent=recurrent, scratch={}, packed={})
    return _finish_layout(spec, layout.kinds, {}, _workspace(spec, precision, plan))


def _aligned_bytes(placement):
    return aligned_workspace([{"type": t, "elements": n} for t, _, n in placement[1]])


def _pool_moves(spec, plan, layers, original, budget, stats):
    """Yield verified split placements without choosing a latency policy."""
    nodes = spec.metadata["nodes"]
    if len(nodes) > 512:
        return
    candidates = [
        (tensor_elements(nodes[edge.pool]["shape"]), i, edge.pool)
        for i, edge in plan.q28.items()
        if edge.pool in plan.encoded_pools and i not in plan.resize_convs
        and any(j in layers and layers[j].splittable for j in plan.dynamic_units[i].readers)
    ]
    packed = frozenset(original[3].packed)
    before = _aligned_bytes(original)
    # The private chain between convolution and pool has no other consumer.
    # Prefer a placement below the entire accumulator span. A higher address
    # can intersect unread INT32 values, so it still requires a bounded copy.
    for count, i, pool in sorted(candidates)[:6]:
        trial = _workspace(spec, "int8", plan, projections=layers, split_pool=i,
                           keep_packed=packed)
        stats["layouts_evaluated"] += 1
        offsets = trial[0]
        size = _aligned_bytes(trial)
        if (size > budget or size >= before or offsets[i] == offsets[pool]
                or not packed.issubset(trial[3].packed)):
            continue
        source, destination = 4 * offsets[i], 4 * offsets[pool]
        move = {
            "node": nodes[pool]["name"], "bytes": count,
            "from_offset_bytes": source, "to_offset_bytes": destination,
            "original_workspace_bytes": before,
        }
        if (destination + count <= source and not plan.recompute
                and i not in plan.channel_links and i not in plan.per_channel):
            # At this point the kernel has consumed the input, scratch and all
            # channels. Its consecutive fused tail contains no intervening work.
            offsets, members, locations, placed, trace = trial
            direct = offsets, members, dict(locations), replace(placed, direct_pool=pool), trace
            yield direct, dict(move, strategy="direct", copy_bytes=0)
        if count <= _MAX_COPY_PER_SAVED_BYTE * (before - size):
            yield trial, dict(move, strategy="copy", copy_bytes=count)


def _relocate_pool(spec, plan, layers, original, budget, stats):
    """The ordinary exporter still prefers the first safe direct placement."""
    fallback = None
    for trial, move in _pool_moves(spec, plan, layers, original, budget, stats):
        if move["strategy"] == "direct":
            stats["pool_relocation"] = move
            return trial
        if fallback is None:
            fallback = trial, move
    if fallback is not None:
        trial, stats["pool_relocation"] = fallback
        return trial
    return original


def _fit_dynamic(spec, plan, kinds, budget, *, allow_move=False):
    """Plan on the host. The target receives only the selected schedule."""
    from .graph_replay import choose_channels

    layers = {i: graph_q28.projection(spec, plan, i) for i in plan.q28}
    current = None
    stats = {"layouts_evaluated": 0}

    def measure(replay):
        nonlocal current
        trial = replace(plan, recompute=replay)
        current = _workspace(spec, "int8", trial, projections=layers)
        if allow_move and not replay and 0 < budget < _aligned_bytes(current):
            current = _relocate_pool(spec, plan, layers, current, budget, stats)
        return _aligned_bytes(current)

    replay, choice = choose_channels(layers, budget, measure)
    if current[3].recompute != replay:
        measure(replay)
    layout = _finish_layout(spec, kinds, {}, current)
    layout.locations["q28"]["planning"] = {
        **stats,
        "layouts_evaluated": choice.layouts + stats["layouts_evaluated"],
        "extra_macs": choice.extra_macs,
        "workspace_bytes": choice.workspace_bytes,
        "budget_bytes": budget,
        "optimal_for_fixed_allocator": choice.optimal,
    }
    return layout


def joint_layouts(spec: ModelSpec, ordinary: GraphLayout,
                  ceiling: int) -> Iterator[GraphLayout]:
    """Explore one contiguous arena at several accumulator retention levels.

    Start with the original unbudgeted dynamic Q28 graph. Each alternative
    goes through the same lifetime verifier as an ordinary deployment.
    The compiler subsequently checks stack and writable storage per object.
    """
    plan = replace(ordinary.plan, scratch={}, packed={})
    if plan.scales or not plan.q28 or plan.recompute or plan.direct_pool is not None:
        raise ConversionError("Expected an unbudgeted dynamic INT8 layout")
    kinds = ordinary.kinds
    layers = {i: graph_q28.projection(spec, plan, i) for i in plan.q28}
    original = _workspace(spec, "int8", plan, projections=layers)
    peak = _aligned_bytes(original)
    if peak <= ceiling:
        yield ordinary

    # Include both a direct store and a bounded copy. The different offsets
    # can change generated code even when both layouts have the same peak.
    stats = {"layouts_evaluated": 0}
    seen = set()
    for trial, move in _pool_moves(spec, plan, layers, original, ceiling, stats):
        if move["strategy"] in seen:
            continue
        seen.add(move["strategy"])
        split = _finish_layout(spec, kinds, {}, trial)
        split.locations["q28"]["planning"] = {
            **stats, "pool_relocation": move, "budget_bytes": ceiling,
            "workspace_bytes": _aligned_bytes(trial), "extra_macs": 0,
            "optimal_for_fixed_allocator": False,
        }
        yield split
        if len(seen) == 2:
            break

    # A layout one word below the ordinary peak can trigger a different
    # specialization. Also test more aggressive partial and minimal storage.
    smallest = _fit_dynamic(spec, plan, kinds, 0)
    floor = aligned_workspace(smallest.memory["workspace_members"])
    upper = min(peak - 4, ceiling)
    if floor > upper:
        return
    replayed = set()
    for limit in dict.fromkeys((upper, (floor + upper) // 2 & ~3, floor)):
        layout = _fit_dynamic(spec, plan, kinds, limit)
        key = tuple(sorted(layout.plan.recompute.items()))
        if key and key not in replayed and aligned_workspace(
                layout.memory["workspace_members"]) <= limit:
            replayed.add(key)
            yield layout
    # The allocator is heuristic on large graphs. Keep its known feasible
    # minimum even if channel refinement did not rediscover that placement.
    if (smallest.plan.recompute and
            tuple(sorted(smallest.plan.recompute.items())) not in replayed):
        smallest.locations["q28"]["planning"]["budget_bytes"] = floor
        yield smallest


def graph_resources(spec, precision, fp32_depthwise=False, depthwise_per_channel=None,
                    activation_policy="dynamic", q28=False, ram_budget_bytes=None,
                    resize_policy="auto"):
    """Return Studio's per-array payload and workspace accounting without reading samples."""
    layout = plan_layout(spec, precision, fp32_depthwise, depthwise_per_channel,
                         activation_policy, q28, ram_budget_bytes, resize_policy)
    return layout.payload, {**layout.memory, **layout.locations}
