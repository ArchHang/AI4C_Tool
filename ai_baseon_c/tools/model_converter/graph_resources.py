"""Plan typed buffers and cost a validated graph without rendering C source."""

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

from . import (
    graph_handoff,
    graph_integer,
    graph_pipeline,
    graph_q28,
    graph_resize,
    graph_stream,
    recurrent_schedule,
)
from .budget import WIDTHS, aligned_workspace
from .graph_memory import ArenaTrace, Scratch, place_at_live_peak, place_scratch
from .graph_ops import (
    AFFINE,
    IN_PLACE,
    OBJECT_LIMIT,
    RECURRENT,
    SILU_TABLE_MIN_ELEMENTS,
    VIEWS,
    needs_step,
    tensor_elements,
    tensor_shape,
    weight_fields,
)
from .graph_plan import GraphPlan, compact_intervals, make_plan
from .model_types import ModelSpec
from .quantization import INT8, INT16
from .schema import (
    GRAPH_QUANTIZABLE_OPS,
    ConversionError,
    validate_precision,
)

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
               keep_packed=frozenset(), schedule=None):
    """Map aliases and last reads, then first-fit tensor intervals in one float arena."""
    # A loan belongs to one placement. A later device replay or precision
    # pass may move the first producer back to offset zero.
    if plan.head_shift:
        plan = replace(plan, head_shift=0)
    nodes = graph_stream.state_nodes(spec) if plan.state_only else spec.metadata["nodes"]
    if schedule is not None and plan.silu_planes:
        # Spatial contraction normally copies the entire input plane first.
        # With direct codes, output plane c must end before input plane c.
        # Input stride >= output stride, so checking c = 0 suffices. Offsets
        # and the output plane size are both measured in float words.
        overwritten = {
            edge.reader for edge in schedule.edges
            if edge.kind != "float_depth" or (
                schedule.offsets[edge.reader] + math.prod(nodes[edge.reader]["shape"][-2:])
                > schedule.offsets[edge.source]
            )
        }
        plan = replace(plan, silu_planes={
            src: dst for src, dst in plan.silu_planes.items() if dst not in overwritten
        })
    source_count = tensor_elements(tensor_shape(spec, -1))
    roots, ends, counts = {-1: -1}, {-1: -1}, {-1: source_count}
    quant_scratch = recurrent_scratch_size = 0
    quant_scratch_node = None
    promoted = frozenset(plan.recurrent.get("int16_activations", ()))
    requests = []
    last_reader = {producer: i for i, producer in plan.reused.items()}
    # In a dual package FP32 still needs the full tensors and pool outputs.
    tails, writes = {}, {}
    # A pool folded into a float producer publishes just the pooled prefix.
    # Views of that prefix must keep the same owner live through the last read.
    for origin, block in plan.pool_bands.items():
        tails.update((j, origin) for j in range(origin + 1, block.pool + 1))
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
            retained = plan.retention.get(i, {}).get("capacity_bytes", 0)
            writes[i] = max(live, layer.write_words(plan.recompute.get(i, 0)), (retained + 3) // 4)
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
                and index not in plan.encoded_inputs and index not in plan.silu_planes.values()):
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
                and index not in (plan.wide_activations or {})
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
    # The raw sums live only within the producer. The following nodes see
    # contiguous INT8 planes with one aligned scale word per channel.
    for start, end in plan.packed_silu.items():
        writes[start] = (2 if plan.silu_replay_max_macs else 3) * counts[start] // 4
        words = counts[start] // 4 + nodes[start]["shape"][1]
        for j in range(start, end + 1):
            counts[j] = words
    # The fused activation is transient. Neither its logical FP32 extent nor
    # an INT8 projection size describes what the generator actually writes.
    for origin, block in plan.pool_bands.items():
        for j in range(origin, block.pool):
            counts[j] = block.words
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
    if schedule is None:
        allocation = {**counts, **writes}
        offsets, capacity = compact_intervals(offsets, aliases, ends, allocation, capacity)
    else:
        if not graph_handoff.certified(spec, plan, schedule, projections or {}, aliases):
            return None
        records = graph_handoff.bind(schedule, aliases, ends, counts, writes)
        if records is None:
            return None
        # External input views have no arena owner. Preserve their addresses.
        offsets.update(schedule.offsets)
        pack_offsets = {
            edge.reader: counts[aliases[edge.source]]
            for edge in schedule.edges if edge.kind == "redirect"
        }
        plan = replace(plan, pack_offsets=pack_offsets)
        allocation = {**counts, **writes}
        capacity = max(offsets[i] + allocation[i] for i in aliases)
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
    if schedule is None and any(size > counts[i] for i, size in writes.items()):
        # Retain the conservative layout when the new placement leaves too
        # little room for temporary codes or an aligned scratch array.
        compact, peak = compact_intervals(offsets, aliases, ends, allocation, capacity,
                                          live=counts)
        if peak < capacity:
            trial, mapping, before = place(compact, peak)
            if _workspace_bytes(trial) < _workspace_bytes(fields):
                offsets, capacity = compact, peak
                fields, scratch, original_bytes = trial, mapping, before
        # Mandatory scratch can move to a separate workspace member. Optional
        # kernels, keyed by (node, name), must keep a valid window in the arena.
        bounded = place_at_live_peak(aliases, ends, counts, writes, capacity)
        if bounded is not None:
            trial, mapping, before = place(*bounded)
            if (_workspace_bytes(trial) < _workspace_bytes(fields)
                    and all(key in mapping for key in scratch if isinstance(key, tuple))):
                offsets, capacity = bounded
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
    if schedule is not None:
        locations["forward_overwrites"] = records
        if projections and not plan.recompute:
            plan, trace, members = graph_pipeline.compact_front(
                spec, plan, offsets, trace, members, locations
            )
            plan, trace, members = graph_pipeline.borrow_head(
                spec, plan, offsets, trace, members, locations
            )
    return offsets, members, locations, plan, trace


def _finish_layout(spec, kinds, counts, placement):
    """Build weight accounting and the manifest only once for the winning layout."""
    offsets, members, locations, plan, trace = placement
    if plan.head_shift:
        start = offsets[0] - plan.head_shift
        loan = Scratch("head_gap", 0, 0, 4 * plan.head_shift, optional=True)
        if (start < 0 or plan.head_shift < 0 or loan not in trace.requests
                or trace.scratch.get((0, "head_gap")) != start or plan.recompute):
            raise ConversionError("First convolution has no valid scratch reservation")
    locations["arena"] = trace.verify(offsets, members[0][2])
    if plan.allow_post_gates:
        plan = replace(plan, post_gates=graph_q28.post_gate_tables(spec, plan, offsets, trace))
    tiles = graph_q28.transpose_requests(spec, plan)
    panels = [p for p in tiles if p.name == "transpose"]
    gates = graph_pipeline.gate_requests(spec, plan)
    means = [r for r in graph_q28.mean_requests(spec, plan) if r.first not in gates]
    # Existing scratch has priority. Optional panels may only consume a gap
    # verified across both stages and all intermediate aliases.
    reserved = panels + means + list(gates.values())
    taken = {p.first for p in reserved}
    pairs = [p for p in graph_pipeline.panel_requests(spec, plan) if p.first not in taken]
    # The two ISAs are exclusive. Neither may move a shared summary or
    # reclaim its interval. Prove the additional DSP loans independently.
    extended = [p for p in tiles if p.name != "transpose" and p.first not in taken]
    feeds = graph_pipeline.feed_requests(spec, plan, gates, taken)
    requests = reserved + pairs
    additional = []
    if plan.silu_planes and plan.sum_encoder:
        from .graph_precision import panel_requests

        occupied = {p.first for p in reserved + extended + feeds}
        additional = [r for r in panel_requests(spec, plan) if r.first not in occupied]
    if requests or extended or additional or plan.projection_panels:
        slots = trace.borrow(offsets, members[0][2], requests)
        extra = {}
        if extended or feeds or additional:
            extra = trace.borrow(offsets, members[0][2], reserved + extended + feeds + additional)
        transpose = {p.first: slots[p.first] for p in panels if p.first in slots}
        transpose.update({p.first: extra[p.first] for p in extended if p.first in extra})
        plan = replace(
            plan,
            transpose_slots=transpose,
            # The pointwise projection only borrows from the M7 schedule.
            projection_panels={
                r.first: extra[r.first] for r in additional if r.first in extra
            },
            m7_feeds={p.first: extra[p.first] for p in feeds if p.first in extra},
            mean_slots={p.first: slots[p.first] for p in means if p.first in slots},
            gate_slots={i: (p.last, slots[i]) for i, p in gates.items() if i in slots},
            pair_slots={p.first: slots[p.first] for p in pairs if p.first in slots},
        )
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
    if plan.wide_activations:
        from .graph_precision import SILU_ENTRIES

        sizes["mixed_silu:table"] = 2 * SILU_ENTRIES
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
                recurrent_policy="dynamic", fixed_gates=False, allow_compact=True,
                sum_encoder=("maxabs", 0.5, 101), m7_sum_schedule=False,
                allow_post_gates=False, retention_profile=None, fusion=None,
                allow_row_bands=False, allow_mean_sums=False,
                mixed_activations=False) -> GraphLayout:
    """Resolve lifetimes and types before allocating calibration or weight buffers."""
    validate_precision(spec, precision)
    plan = make_plan(spec, precision, fp32_depthwise, depthwise_per_channel)
    if allow_compact and precision == "int8" and activation_policy == "dynamic":
        plan = replace(plan, sum_encoder=sum_encoder, m7_sum_schedule=m7_sum_schedule,
                       allow_post_gates=allow_post_gates, allow_row_bands=allow_row_bands,
                       allow_mean_sums=allow_mean_sums)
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
    original = plan
    plan = graph_q28.select(spec, plan, q28, precision, float_outputs=float_outputs)
    if mixed_activations:
        from . import graph_precision

        if precision != "int8" or activation_policy != "dynamic" or fp32_depthwise:
            raise ConversionError("Mixed activations require dynamic INT8")
        plan = graph_precision.schedule(spec, original, plan, float_outputs)
    plan = graph_resize.select(spec, precision, plan, resize_policy)
    if fusion is not None:
        plan = fusion.apply(plan)
    kinds = _parameter_kinds(spec, precision, plan)
    budgeted = type(ram_budget_bytes) is int and 0 <= ram_budget_bytes < 2**63

    def front_candidate(candidate, ordinary):
        """Bound the search by the *uncontracted* graph, never the final RAM limit."""
        size = aligned_workspace(ordinary.memory["workspace_members"])
        report = ordinary.locations["q28"]
        report["planning"] = {
            "workspace_bytes": size, "extra_macs": 0, "budget_bytes": ram_budget_bytes,
            "layouts_evaluated": 1, "optimal_for_fixed_allocator": False,
        }
        smaller = _peak_layout(spec, candidate, ordinary, size)
        if smaller.plan.channel_pairs:
            return smaller
        del report["planning"]
        return ordinary

    def reconsider_front(candidate, current):
        """A tight cap can hide a legal handoff before its spatial contraction."""
        if current.plan.channel_pairs or not graph_pipeline.front_tile(spec, candidate):
            return current
        report = current.locations["q28"]["planning"]
        size = report["workspace_bytes"]
        fits = budgeted and size <= ram_budget_bytes
        if not minimize_workspace and fits and not report["extra_macs"]:
            return current
        ordinary = _finish_layout(spec, kinds, counts, _workspace(spec, precision, candidate))
        compact = front_candidate(candidate, ordinary)
        if compact is ordinary:
            return current
        proposed = compact.locations["q28"]["planning"]
        needed = proposed["workspace_bytes"]
        # Never replace a feasible layout by an oversized one. When no solution
        # fits, report the smaller verified requirement, not the search ceiling.
        saves_memory = (minimize_workspace or not fits) and needed < size
        avoids_replay = report["extra_macs"] > 0 and needed <= size
        if saves_memory or avoids_replay:
            proposed["layouts_evaluated"] += report["layouts_evaluated"]
            return compact
        return current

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
                # A RAM-minimizing export must see the same legal handoffs as
                # a budgeted one. Use the best verified arena as an internal
                # ceiling, even if the caller did not specify a byte limit.
                if not candidate.resizes:
                    bound = rank(best)[0]
                    moved = _peak_layout(spec, candidate, best, bound)
                    best = _refine_peak(spec, candidate, moved, bound)
                    best = reconsider_front(candidate, best)
                report = best.locations["q28"]["planning"]
                report["budget_bytes"] = ram_budget_bytes
                report["target_workspace_bytes"] = report["workspace_bytes"]
                report["layouts_evaluated"] += other.locations["q28"]["planning"]["layouts_evaluated"]
                return best
            if budgeted:
                return _fit_dynamic(spec, candidate, kinds, ram_budget_bytes, allow_move=True)
        placement = _workspace(spec, precision, candidate)
        _, fields, _, _, trace = placement
        schedule = graph_handoff.contract_spatial(spec, trace, candidate, fields[0][2])
        if schedule is not None:
            trial = _workspace(spec, precision, candidate, schedule=schedule)
            if (trial and _workspace_bytes(trial[1]) < _workspace_bytes(fields)
                    and all(k in trial[4].scratch for k in trace.scratch if isinstance(k, tuple))):
                trial[4].verify(trial[0], trial[1][0][2])
                placement = trial
        ordinary = _finish_layout(spec, kinds, counts, placement)
        size = aligned_workspace(ordinary.memory["workspace_members"])
        # With no budget, use the ordinary footprint as a ceiling. A data-free
        # contraction must not introduce a second dot pass to meet that ceiling.
        if not budgeted and precision == "int8" and graph_pipeline.front_tile(spec, candidate):
            return front_candidate(candidate, ordinary)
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
    if (precision == "int8" and not minimize_workspace and plan.q28 and plan.sum_encoder
            and allow_row_bands and retention_profile == "a35"):
        result = _resident_pool(spec, plan, result, ram_budget_bytes, retention_profile)
    if (allow_compact and budgeted and not minimize_workspace
            and precision == "int8" and result.plan.recompute):
        result = _fit_sum_storage(spec, plan, result, ram_budget_bytes)
        if retention_profile:
            result = _fit_prefixes(spec, result, ram_budget_bytes, retention_profile)
    if (budgeted and not minimize_workspace and precision == "int8" and plan.q28
            and not plan.scales and not plan.resizes):
        baseline = _peak_layout(spec, plan, result, ram_budget_bytes)
        result = _refine_peak(spec, plan, baseline, ram_budget_bytes)
        result = reconsider_front(plan, result)
    if (allow_compact and plan.silu_planes and not plan.resizes and not plan.channel_tiles
            and not plan.pool_bands and not plan.recurrent):
        result = _compact_silu_peak(spec, kinds, plan, result)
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


def _compact_silu_peak(spec, kinds, plan: GraphPlan, current: GraphLayout) -> GraphLayout:
    """Keep the preactivation private until every channel has been encoded."""
    from .graph_precision import packed_candidate

    # The release of the producer may coincide with the allocation of the
    # depthwise output. A constrained layout can peak at either endpoint.
    event = current.locations["arena"]["peak_live_index"]
    for peak in range(event, max(-1, event - 4), -1):
        packed = packed_candidate(spec, plan, peak)
        if packed and event <= plan.silu_planes[packed[peak]]:
            break
    else:
        return current
    proposal = replace(plan, packed_silu=packed)
    placement = _workspace(spec, "int8", proposal)
    nodes = spec.metadata["nodes"]
    parent = nodes[peak]["inputs"][0]
    channels = int(spec.arrays[nodes[peak]["params"]["weight"]].shape[1])
    attempts = 1
    if parent >= 0 and channels <= 16:
        # Input must survive both passes, including recovery of INT16_MIN.
        area = math.prod(nodes[peak]["shape"][2:])
        count = area * nodes[peak]["shape"][1]
        bound = channels * count
        narrow = _workspace(spec, "int8", replace(proposal, silu_replay_max_macs=bound))
        attempts += 1
        start = narrow[0][peak] * 4
        source = narrow[0][parent] * 4
        separate = source + channels * area <= start or start + 2 * count <= source
        if separate and _aligned_bytes(narrow) < _aligned_bytes(placement):
            placement = narrow
    offsets = placement[0]
    size = _aligned_bytes(placement)
    if (size >= aligned_workspace(current.memory["workspace_members"])
            or any(offsets[i] != offsets[peak] for i in range(peak + 1, packed[peak] + 1))):
        return current
    trial = _finish_layout(spec, kinds, {}, placement)
    stats = current.locations.get("q28", {}).get("planning")
    if stats:
        # extra_macs counts mandatory replay. Outlier work is data-dependent.
        trial.locations["q28"]["planning"] = {
            "layouts_evaluated": stats["layouts_evaluated"] + attempts,
            "budget_bytes": stats["budget_bytes"], "workspace_bytes": size,
            "extra_macs": 0, "optimal_for_fixed_allocator": False,
        }
    return trial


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


def _peak_layout(spec: ModelSpec, plan: GraphPlan, original: GraphLayout, budget: int) -> GraphLayout:
    """Reprice whole layouts. Never trade a proven placement for a local byte estimate."""
    if (budget <= 0 or len(spec.metadata["nodes"]) > 512 or original.plan.direct_pool is not None
            or original.plan.compact_sums or original.plan.retention or original.plan.post_gates):
        return original
    if "pool_relocation" in original.locations["q28"]["planning"]:
        return original
    edges = graph_handoff.candidates(spec, plan)
    if not edges:
        return original

    before = original.locations["q28"]["planning"]
    layers = {i: graph_q28.projection(spec, plan, i) for i in plan.q28}
    trace = _workspace(spec, "int8", plan, projections=layers)[-1]
    fixed = 4 * (max(plan.scale_slots.values()) + 1 + plan.channel_capacity)
    limit = (min(budget, before["workspace_bytes"]) - fixed) // 4
    if limit <= 0:
        return original
    best = before["extra_macs"], before["workspace_bytes"]
    result = original
    seen = set()
    trials = 0
    # Smaller arenas change the color of later tensors. Try them only to reduce
    # an already feasible zero-replay plan, never to infer that a graph cannot fit.
    for ratio in (100, 95, 90, 85, 80, 70):
        if ratio < 100 and best[0]:
            break
        schedule = graph_handoff.propose(trace, layers, edges, limit * ratio // 100)
        trials += 1
        if not schedule or not schedule.edges:
            continue
        signature = tuple(schedule.offsets.values()), tuple(schedule.replay.items())
        if signature in seen:
            continue
        seen.add(signature)
        macs = sum(layers[i].macs_per_channel * r for i, r in schedule.replay.items())
        if macs > best[0]:
            continue
        trial = replace(plan, recompute=schedule.replay)
        data = _workspace(spec, "int8", trial, projections=layers, schedule=schedule)
        if data is None or not original.plan.packed.keys() <= data[3].packed.keys():
            continue
        size = _aligned_bytes(data)
        if size > min(budget, before["workspace_bytes"]) or (macs, size) >= best:
            continue
        # A variable-width record can already prevent a predicted replay.
        # Demand a material RAM saving or a large deterministic replay reduction.
        saves_space = 100 * size <= 95 * before["workspace_bytes"]
        cuts_replay = (0 < before["extra_macs"] and 2 * macs <= before["extra_macs"]
                       and not any(graph_q28.adaptive_rows(spec, original.plan, i)
                                   or graph_q28.adaptive_matrix(spec, original.plan, i)
                                   for i in original.plan.recompute))
        # Removing the last adaptive suffix also removes its decoder and
        # second-pass dispatch. Count only a real reduction in arena bytes.
        delta = before["workspace_bytes"] - size
        retires_codec = (
            not schedule.replay and len(original.plan.recompute) == 1
            and delta >= 8192 and 50 * delta >= before["workspace_bytes"]
            and any(graph_q28.adaptive_rows(spec, original.plan, i)
                    for i in original.plan.recompute)
        )
        if before["workspace_bytes"] <= budget and not (saves_space or cuts_replay or retires_codec):
            continue
        result = _finish_layout(spec, original.kinds, {}, data)
        best = macs, size

    if result is not original:
        result.locations["q28"]["planning"] = {
            **before, "workspace_bytes": best[1], "extra_macs": best[0],
            "optimal_for_fixed_allocator": False, "frontier_trials": trials,
            "previous_workspace_bytes": before["workspace_bytes"],
            "previous_extra_macs": before["extra_macs"],
        }
    return result


def reclaim_replay(spec: ModelSpec, layout: GraphLayout) -> GraphLayout:
    """Reallocate complete depthwise replays after the device has chosen its layers.

    Discard the original forward handoffs. A fresh allocation must protect
    the entire input during both passes, including the last encoded write.
    """
    plan = layout.plan
    nodes = spec.metadata["nodes"]
    if (not plan.recompute or len(nodes) > 512 or "replay_cost" not in layout.locations
            or any(i not in plan.channel_offsets or n != nodes[i]["shape"][1]
                   for i, n in plan.recompute.items())
            or plan.scales or plan.retention or plan.post_gates or plan.recurrent
            or plan.channel_tiles or plan.resizes or plan.direct_pool is not None
            or plan.compact_sums or plan.pack_offsets or plan.channel_pairs or layout.continuation):
        return layout

    fresh = replace(plan, packed={}, scratch={}, pair_slots={}, transpose_slots={},
                    m7_feeds={}, mean_slots={}, gate_slots={})
    placement = _workspace(spec, "int8", fresh)
    previous = layout.memory["workspace_bytes_lower_bound"]
    size = _aligned_bytes(placement)
    if size * 100 > previous * 95 or not plan.packed.keys() <= placement[3].packed.keys():
        return layout

    candidate = _finish_layout(spec, layout.kinds, {}, placement)
    if candidate.payload != layout.payload or candidate.plan.post_gates:
        return layout
    candidate.locations["replay_cost"] = dict(
        layout.locations["replay_cost"], prior_workspace_bytes=previous,
        reclaimed_bytes=previous - size,
    )
    candidate.locations["q28"]["planning"] = dict(
        layout.locations["q28"]["planning"], workspace_bytes=size,
    )
    return candidate


def _replay_trade(spec, baseline, trial, layers) -> bool:
    """Compare suffixes without treating a nominal MAC as a measured cycle.

    For any nonnegative per-layer replay price, component-wise dominance
    avoids moving work onto a potentially costlier kernel. If storage modes
    differ, use the old codec's *minimum* replay count for the savings test.
    Unchanged tails enter both sides at their worst case. A zero-ReLU early
    exit only avoids work, so the test is conditional on nonzero outputs.
    """
    old = baseline.plan
    tails = trial.recompute
    buffers = baseline.locations["q28"]["dynamic_buffers"]
    original = retained = 0
    for i, count in old.recompute.items():
        tail = tails.get(i, 0)
        info = buffers[spec.metadata["nodes"][i]["name"]]
        if info.get("adaptive_matrix") or graph_q28.adaptive_matrix(spec, trial, i):
            return False
        codec = info.get("adaptive_rows")
        if tail and codec != (graph_q28.adaptive_rows(spec, trial, i) or None):
            return False
        if codec and not tail:
            count = info.get("admission", {}).get("min_replay", 0)
        original += count * layers[i].macs_per_channel
        retained += tail * layers[i].macs_per_channel
    return tails == old.recompute or (original > 0 and 2 * retained <= original)


def _resident_pool(spec: ModelSpec, plan: GraphPlan, baseline: GraphLayout,
                   budget: int | None, profile: str) -> GraphLayout:
    """Price a lossless pooled record even when the INT32 array already fits.

    Keep fully resident projections and the original activation scales. A35
    benefits from paired NEON windows. Unknown targets retain the uncompressed
    layout when it fits, since a scalar build may spend more time decoding.
    """
    base = baseline.plan
    if (base.scales or base.recompute or base.compact_sums or base.channel_readers
            or base.pack_offsets or base.packed or base.channel_tiles or base.resizes
            or base.channel_pairs or base.direct_pool is not None or base.recurrent
            or base.post_gates or base.retention or base.unsigned_head is not None
            or len(base.q28) > 64):
        return baseline

    # Only the measured contiguous five-tap family can amortize the codec.
    # Test the largest pool first. Always compare the final aligned *graph*.
    nodes = spec.metadata["nodes"]
    eligible = []
    for i, edge in base.q28.items():
        node = nodes[i]
        if node["op"] != "conv1d" or edge.pool is None or edge.activation != "relu":
            continue
        attrs = node["attrs"]
        weight = spec.arrays[node["params"]["weight"]]
        if (weight.shape[-1] == 5 and weight.shape[1] >= 24 and node["shape"][-1] >= 16
                and attrs["groups"] == 1 and not any(attrs["padding"])
                and attrs["stride"][0] == attrs.get("dilation", (1,))[0] == 1
                and nodes[edge.pool]["op"] == "maxpool1d"):
            eligible.append((math.prod(nodes[edge.pool]["shape"]), i))
    if not eligible:
        return baseline

    values, index = max(eligible)
    before = aligned_workspace(baseline.memory["workspace_members"])
    if values < 256 or 8 * values < before:
        return baseline
    bound = graph_q28.compact_sum_bound(spec, plan, index, use_weights=True)
    if bound is None or graph_q28.sum_width(bound) != 3:
        return baseline

    candidate = replace(plan, compact_sums={index: bound})
    data = _workspace(spec, "int8", candidate)
    size = _aligned_bytes(data)
    if (8 * size > 7 * before or (budget is not None and size > budget)
            or data[3].packed):
        return baseline
    result = _finish_layout(spec, baseline.kinds, {}, data)
    initial = baseline.locations["q28"].get("planning", {})
    result.locations["q28"]["planning"] = {
        **initial, "workspace_bytes": size, "budget_bytes": budget, "extra_macs": 0,
        "layouts_evaluated": initial.get("layouts_evaluated", 1) + 1,
        "optimal_for_fixed_allocator": False, "resident_pool": index,
        "int32_workspace_bytes": before, "codec_profile": profile,
    }
    return result


def _refine_peak(spec: ModelSpec, plan: GraphPlan, baseline: GraphLayout, budget: int) -> GraphLayout:
    """Search smaller arenas without increasing any layer's exposure to replay.

    An adaptive codec can already be retaining an entire suffix. Keep its
    exact reservation and codec unless it can be made fully resident. This
    makes the decision independent of the accuracy of the data-free prior.
    """
    old = baseline.plan
    if (budget <= 0 or len(spec.metadata["nodes"]) > 512
            or old.direct_pool is not None or old.compact_sums or old.retention or old.post_gates):
        return baseline
    before = baseline.locations["q28"]["planning"]
    previous = before["workspace_bytes"]
    if previous > budget or "pool_relocation" in before:
        return baseline
    edges = graph_handoff.candidates(spec, plan, stripes=True)
    # A fully resident graph can still have holes between a producer's last
    # transient INT32 row and its consumer. Only explore stripe handoffs that
    # can use them. The per-layer replay check below then requires zero tails.
    if not any(e.channels for e in edges):
        return baseline

    layers = {i: graph_q28.projection(spec, plan, i) for i in plan.q28}
    trace = _workspace(spec, "int8", plan, projections=layers)[-1]
    fixed = 4 * (max(plan.scale_slots.values()) + 1 + plan.channel_capacity)
    winner = baseline
    # A five-percent step can skip the only capacity at which a replay
    # disappears. Prefer fewer repeated dots, then the smaller total arena.
    best = before["extra_macs"], previous
    trials = 0
    steps = (100, 99, 98, 97, 96) if old.recompute else ()
    for percent in (*steps, 95, 90, 85, 80):
        capacity = (previous * percent // 100 - fixed) // 4
        if capacity <= 0:
            break
        trials += 1
        schedule = graph_handoff.propose(trace, layers, edges, capacity, beam=24)
        if not schedule or not any(edge.channels for edge in schedule.edges):
            continue
        tails = schedule.replay
        if any(tail > old.recompute.get(i, 0) for i, tail in tails.items()):
            continue
        macs = sum(layers[i].macs_per_channel * tail for i, tail in tails.items())
        if tails != old.recompute and 2 * macs > before["extra_macs"]:
            continue

        trial = replace(plan, recompute=tails)
        data = _workspace(spec, "int8", trial, projections=layers, schedule=schedule)
        if data is None or not old.packed.keys() <= data[3].packed.keys():
            continue
        selected = data[3]
        if selected.pack_offsets.keys() & selected.packed.keys():
            continue
        if not _replay_trade(spec, baseline, selected, layers):
            continue
        size = _aligned_bytes(data)
        if size > previous or (macs, size) >= best:
            continue
        if macs == before["extra_macs"] and 100 * size > 95 * previous:
            continue
        winner = _finish_layout(spec, baseline.kinds, {}, data)
        best = macs, size

    if winner is not baseline:
        winner.locations["q28"]["planning"] = {
            **before, "workspace_bytes": best[1], "extra_macs": best[0],
            "optimal_for_fixed_allocator": False, "band_trials": trials,
            "prior_to_bands_bytes": previous, "prior_to_bands_macs": before["extra_macs"],
        }
    return winner


def _fit_prefixes(spec, baseline, budget, profile):
    """Re-run placement for every trial. No unverified padding becomes workspace."""
    from .graph_retention import matrix_costs

    base = baseline.plan
    before = baseline.locations["q28"]["planning"]
    if (base.scales or base.resizes or base.direct_pool is not None or base.channel_tiles
            or before["workspace_bytes"] > budget or len(base.q28) > 64):
        return baseline

    matrices = {i: graph_q28.adaptive_matrix(spec, base, i) for i in base.recompute}
    indices = [i for i, matrix in matrices.items() if matrix]
    if not indices:
        return baseline

    decisions = {}
    trials = 0
    projections = {i: graph_q28.projection(spec, base, i) for i in base.q28}
    seed = replace(base, packed={}, scratch={}, post_gates={})

    def place(choices):
        nonlocal trials
        trials += 1
        plan = replace(seed, retention=choices)
        return _workspace(spec, "int8", plan, projections=projections,
                          keep_packed=frozenset(base.packed))

    def feasible(candidate):
        return (_aligned_bytes(candidate) <= budget
                and base.packed.keys() <= candidate[3].packed.keys())

    def fit(index, low, high):
        # Placement can be non-monotone. Each accepted point is verified.
        # A missed island can cost speed but never exceed the memory limit.
        left, right = (low + 3) // 4, min(high, budget, OBJECT_LIMIT) // 4
        while left < right:
            mid = (left + right + 1) // 2
            trial = place({**decisions, index: {"capacity_bytes": mid * 4}})
            if feasible(trial):
                left = mid
            else:
                right = mid - 1
        return min(high, max(low, left * 4))

    # Larger dots first. The resident output is the lower bound even when
    # every code needs a second dot. The solver only trades *temporary* bytes.
    for i in sorted(indices, key=lambda j: (-projections[j].macs_per_channel, j)):
        count = matrices[i]["capacity_bytes"]
        terms = matrices[i]["terms"]
        # With short, repeatedly reused rows the M7 hot-dot model
        # overestimates the value of saving the second pass. Single-row
        # projections do not reuse their weight matrix in the first pass.
        repeated = count > projections[i].channels
        if terms > 1024 or (terms <= 128 and repeated and profile != "a35"):
            continue
        capacity = fit(i, count, 4 * count)
        mode, report = matrix_costs(profile, count, terms, capacity)
        width = 3 if mode == "s24" else 4
        decisions[i] = {"capacity_bytes": min(capacity, count * width),
                            "codec": mode, "prediction": report}

    if not decisions:
        return baseline
    candidate = place(decisions)
    if not feasible(candidate):
        return baseline
    result = _finish_layout(spec, baseline.kinds, {}, candidate)
    if not base.post_gates.keys() <= result.plan.post_gates.keys():
        return baseline
    result.locations["q28"]["planning"] = {
        **before,
        "layouts_evaluated": before["layouts_evaluated"] + trials,
        "workspace_bytes": _aligned_bytes(candidate),
        "optimal_for_fixed_allocator": False,
        "prefix_trials": trials,
    }
    return result


def _fit_sum_storage(spec, plan, baseline, budget):
    """Try denser storage only where avoiding another dot can pay for byte packing.

    Re-run allocation for each width choice. Preserve the baseline on ties,
    increased scratch traffic, lost packing or a larger tail elsewhere.
    """
    from .graph_replay import codec_cost, sum_traffic

    base = baseline.plan
    before = baseline.locations["q28"]["planning"]
    if (base.scales or base.resizes or base.direct_pool is not None or base.channel_tiles
            or before["workspace_bytes"] > budget or len(base.q28) > 64):
        return baseline

    layers = {i: graph_q28.projection(spec, base, i) for i in base.q28}
    # Visit the largest replay costs first. Only materialize one set of
    # quantized rows at a time. Stronger proofs must survive final encoding.
    bounds = {}
    for i in sorted(base.recompute, key=lambda k: (-base.recompute[k] * layers[k].macs_per_channel, k)):
        layer = layers[i]
        if layer.channels * layer.plane < 128 or layer.macs_per_channel < 128 * layer.plane:
            continue
        bound = graph_q28.compact_sum_bound(spec, base, i, use_weights=base.sum_encoder is not None)
        if bound is not None:
            bounds[i] = bound
        if len(bounds) == 3:
            break
    if not bounds:
        return baseline

    # Bound host search to three individual trials and one combined trial.
    selected = list(bounds)
    variants = [frozenset((i,)) for i in selected]
    if len(selected) > 1:
        variants.append(frozenset(selected))

    traffic = sum_traffic(layers, base.recompute)
    best = baseline
    rank = (before["extra_macs"], traffic, before["workspace_bytes"])
    evaluations = before["layouts_evaluated"]
    rejected_on_cost = 0
    for indices in variants:
        candidate = replace(plan, compact_sums={i: bounds[i] for i in indices})
        trial = _fit_dynamic(spec, candidate, baseline.kinds, budget)
        stats = trial.locations["q28"]["planning"]
        evaluations += stats["layouts_evaluated"]
        tails = trial.plan.recompute
        if (stats["workspace_bytes"] > before["workspace_bytes"]
                or stats["extra_macs"] >= before["extra_macs"]
                or not base.packed.keys() <= trial.plan.packed.keys()
                or any(r > base.recompute.get(i, 0) for i, r in tails.items())
                or any(tails.get(i, 0) >= base.recompute[i] for i in indices)):
            continue

        widths = {i: graph_q28.projection(spec, trial.plan, i) for i in layers}
        moved = sum_traffic(widths, tails)
        finish = not tails and stats["workspace_bytes"] < before["workspace_bytes"]
        cost = sum(codec_cost(widths[i], tails.get(i, 0), finish=finish, m7=plan.m7_sum_schedule)
                   for i in indices)
        score = (stats["extra_macs"] + cost, moved, stats["workspace_bytes"])
        if score[0] >= before["extra_macs"]:
            rejected_on_cost += 1
            continue
        if moved <= traffic and score < rank:
            best, rank = trial, score

    report = best.locations["q28"]["planning"]
    report.update(layouts_evaluated=evaluations, optimal_for_fixed_allocator=False,
                  storage_trials=len(variants), retained_sum_io_bytes=rank[1],
                  rejected_on_codec_cost=rejected_on_cost,
                  codec_profile="m7_dsp" if plan.m7_sum_schedule else "generic",
                  codec_mac_equivalent=rank[0] - report["extra_macs"],
                  estimated_net_saved_macs=before["extra_macs"] - rank[0],
                  int32_sum_io_bytes=traffic, int32_extra_macs=before["extra_macs"])
    return best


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
        if not layout.plan.recompute:
            continue
        dense = _fit_sum_storage(spec, plan, layout, limit)
        for option in (layout, dense):
            key = (tuple(sorted(option.plan.recompute.items())),
                   tuple(sorted(option.plan.compact_sums.items())))
            if key not in replayed and aligned_workspace(option.memory["workspace_members"]) <= limit:
                replayed.add(key)
                yield option
    # The allocator is heuristic on large graphs. Keep its known feasible
    # minimum even if channel refinement did not rediscover that placement.
    if (smallest.plan.recompute and
            (tuple(sorted(smallest.plan.recompute.items())), frozenset()) not in replayed):
        smallest.locations["q28"]["planning"]["budget_bytes"] = floor
        yield smallest


def graph_resources(spec, precision, fp32_depthwise=False, depthwise_per_channel=None,
                    activation_policy="dynamic", q28=False, ram_budget_bytes=None,
                    resize_policy="auto"):
    """Return Studio's per-array payload and workspace accounting without reading samples."""
    layout = plan_layout(spec, precision, fp32_depthwise, depthwise_per_channel,
                         activation_policy, q28, ram_budget_bytes, resize_policy)
    return layout.payload, {**layout.memory, **layout.locations}
