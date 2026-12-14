"""Plan typed buffers and cost a validated graph without rendering C source."""

import math
from dataclasses import dataclass, replace

from . import graph_integer, graph_q28
from .budget import aligned_workspace
from .graph_memory import Scratch, place_scratch
from .graph_plan import (AFFINE as _SPATIAL_AFFINE, VIEWS as _VIEWS,
                         GraphPlan, compact_intervals, make_plan)
from .quantization import INT8, INT16
from .schema import ConversionError, GRAPH_INT8_POINTWISE, GRAPH_QUANTIZABLE_OPS, validate_precision


_EXTRA_ACTIVATIONS = {"hardswish", "hardsigmoid", "leaky_relu", "softplus", "gelu"}
# Small tensors use the scalar kernel and save the 256-byte lookup table.
_SILU_TABLE_MIN_ELEMENTS = 64
_RECURRENT = {"rnn", "lstm", "recurrent_view", "tensor_slice"}
_IN_PLACE = ({"relu", "relu6", "sigmoid", "tanh", "add", "mul", "batchnorm"}
             | GRAPH_INT8_POINTWISE | _EXTRA_ACTIVATIONS)
_POOL = {"avgpool1d", "avgpool2d", "maxpool1d", "maxpool2d"}
_ADAPTIVE = {"adaptiveavgpool1d", "adaptiveavgpool2d"}
_CHECK_FINITE = (_SPATIAL_AFFINE | _POOL | _ADAPTIVE
                 | {"rnn", "lstm", "add", "mul", "batchnorm", "leaky_relu", "softplus"})
_LIMIT = 0x7fffffff


def _elements(shape):
    if not shape or any(type(n) is not int or n <= 0 for n in shape):
        raise ConversionError(f"Expected positive fixed dimensions, got {shape}")
    count = math.prod(shape)
    if count > _LIMIT // 4:
        raise ConversionError(f"Tensor {shape} exceeds the portable 32-bit float object limit")
    return count


def _shape(spec, index):
    return spec.dimensions["input_shape"] if index == -1 else spec.metadata["nodes"][index]["shape"]


def _weights(node):
    if node["op"] in _SPATIAL_AFFINE:
        return {"weight"}
    if node["op"] in ("rnn", "lstm"):
        return {name for name in node["params"] if name.startswith("weight_")}
    return set()


def _parameter_kinds(spec, precision, plan):
    floating, quantized, scales = set(), set(), set()
    for index, node in enumerate(spec.metadata["nodes"]):
        weights = set() if index in plan.floating else _weights(node)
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
        _elements(array.shape)
        if name in quantized and math.prod(array.shape[1:]) > plan.numeric.max_terms:
            raise ConversionError(f"{plan.numeric.name.upper()} dot product for {name} may overflow "
                                  f"int{plan.numeric.accumulator_bits}; select fp32")
    return floating, quantized, scales


def _workspace(spec, precision, plan):
    """Map aliases and last reads, then first-fit tensor intervals in one float arena."""
    nodes = spec.metadata["nodes"]
    source_count = _elements(_shape(spec, -1))
    roots, ends, counts = {-1: -1}, {-1: -1}, {-1: source_count}
    quant_scratch = recurrent_scratch_size = 0
    quant_scratch_node = None
    requests = []
    last_reader = {producer: i for i, producer in plan.reused.items()}
    # In a dual package FP32 still needs the full tensors and pool outputs.
    tails, writes = {}, {}
    if precision == "int8" and plan.scales:
        for pool, i in plan.fused_max_pools.items():
            tails.update((j, i) for j in range(i + 1, pool + 1))
    elif precision == "int8":
        for i, edge in plan.q28.items():
            tails.update((j, i) for j in range(i + 1, edge.consumer))
            if i not in plan.recompute:
                writes[i] = _elements(nodes[edge.consumer - 1]["shape"])
    silu_table = False
    for index, node in enumerate(nodes):
        op, sources = node["op"], node["inputs"]
        counts[index] = _elements(node["shape"])
        if op in _VIEWS and counts[index] != counts[sources[0]]:
            raise ConversionError(f"View at node {index} changes the number of elements")
        roots[index] = roots[sources[0]] if op in _VIEWS else tails.get(index, index)
        ends[index] = index
        for source in sources:
            ends[roots[source]] = index
        if (precision != "fp32" and op in _SPATIAL_AFFINE and index not in plan.floating
                and index not in plan.encoded_inputs):
            needed = counts[sources[0]]
            if index in plan.per_channel and index not in plan.q28:
                needed = math.prod(_shape(spec, sources[0])[2:])
            # Only signed char may alias float storage. Keep halfwords in their own array.
            if plan.numeric == INT8 and index not in plan.reused:
                last = last_reader.get(index, index)
                final = plan.fused.get(last, (last,))[-1]
                requests.append(Scratch("codes", index, final, needed))
            if needed > quant_scratch:
                quant_scratch = needed
                quant_scratch_node = node["name"]
        if (precision in ("int8", "both") and op == "silu" and index not in plan.encoded_tail
                and counts[index] >= _SILU_TABLE_MIN_ELEMENTS):
            silu_table = True
            requests.append(Scratch("silu_table", index, index, 256))
        if op in _RECURRENT:
            from .recurrent_graph_c import recurrent_code_count, recurrent_scratch
            input_shape = _shape(spec, sources[0])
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
    if output not in roots or counts[output] != spec.dimensions["num_classes"]:
        raise ConversionError("Graph output is missing or disagrees with the declared output size")
    ends[roots[output]] = len(nodes)
    graph_q28.compact_counts(plan, counts, precision)
    offsets, aliases, active, capacity = {}, {}, {}, 0
    for index in range(-1, len(nodes)):
        if index == -1 and plan.direct_input:
            # Float input is read in place, byte input is converted directly to codes.
            offsets[index] = 0
            continue
        if roots[index] != index:
            offsets[index] = offsets[roots[index]]
            aliases[index] = aliases[roots[index]]
            continue
        size = writes.get(index, counts[index])
        active = {root: offset for root, offset in active.items() if ends[root] >= index}
        reuse = None
        if index >= 0 and nodes[index]["op"] in _IN_PLACE:
            candidates = nodes[index]["inputs"]
            if index in plan.merged_sums:
                # Write the result into the private projection, preserving
                # the skip input until its final read even for x + f(x).
                candidates = [index - 1]
            for source in candidates:
                root = roots[source]
                if index in plan.integer_units and nodes[source]["shape"] != nodes[index]["shape"]:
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
        members.append(("float", "q28_step", 1))
    if plan.peaks or (plan.reused and not plan.scales):
        members.append(("float", "code_scale", 1))
    if recurrent_scratch_size:
        members.append(("float", "recurrent", recurrent_scratch_size))
    if quant_scratch:
        members.append((plan.numeric.name + "_t", "codes", quant_scratch))
    if silu_table:
        members.append(("int8_t", "silu_table", 256))
    original_bytes = _workspace_bytes(members)
    members, scratch = place_scratch(members, requests, aliases, ends, offsets, counts,
                                     **({"writes": writes} if writes else {}))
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
    locations.update(graph_q28.describe(spec, plan))
    return offsets, members, locations, replace(plan, scratch=scratch)


def _workspace_bytes(members):
    sizes = {"float": 4, "int16_t": 2, "int8_t": 1}
    return sum(sizes[ctype] * count for ctype, _, count in members)


def _needs_step(plan, i):
    return i not in plan.encoded_tail and (i not in plan.q28 or i not in plan.encoded_inputs)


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
                  if _needs_step(plan, i)})
    if plan.scales:
        for i in plan.q28:
            key = spec.metadata["nodes"][i]["params"]["weight"]
            sizes[f"q28_rows:{i}"] = 16 * int(spec.arrays[key].shape[0])
        extra = graph_integer.extra_bytes(spec.metadata["nodes"], plan)
        sizes.update({f"q28_extra:{i}": n for i, n in extra.items()})
    total = sum(sizes.values())
    if total > _LIMIT:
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


def plan_layout(spec, precision, fp32_depthwise=False, depthwise_per_channel=False,
                activation_policy="dynamic", q28=False, ram_budget_bytes=None) -> GraphLayout:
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
    kinds = _parameter_kinds(spec, precision, plan)
    if (plan.q28 and not plan.scales and precision == "int8"
            and type(ram_budget_bytes) is int and 0 <= ram_budget_bytes < 2**63):
        return _fit_dynamic(spec, plan, kinds, ram_budget_bytes)
    offsets, members, locations, plan = _workspace(spec, precision, plan)
    payload, memory = _resources(spec, kinds, members, counts, plan)
    return GraphLayout(plan, kinds, offsets, members, locations, payload, memory)


def _fit_dynamic(spec, plan, kinds, budget):
    """Spend RAM on expensive projections first. Never change graph arithmetic."""
    def candidate(replay):
        trial = replace(plan, recompute=frozenset(replay))
        offsets, fields, locations, trial = _workspace(spec, "int8", trial)
        payload, memory = _resources(spec, kinds, fields, {}, trial)
        return GraphLayout(trial, kinds, offsets, fields, locations, payload, memory)

    def size(layout):
        return aligned_workspace(layout.memory["workspace_members"])

    full = candidate(())
    if size(full) <= budget:
        return full

    # Keep the policy bounded for very deep graphs. A prefix search trades
    # only complete layers. No runtime allocation or partial retry is needed.
    def priority(i):
        return -graph_q28.projection_macs(spec, i, plan.q28[i]), i

    order = sorted(plan.q28, key=priority)
    best = candidate(order)
    if len(order) <= 32:
        replay = set(order)
        for i in order:
            trial = candidate(replay - {i})
            if size(trial) <= budget or size(trial) <= size(best):
                best = trial
                replay.remove(i)
    else:
        lo, hi = 0, len(order)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            trial = candidate(order[mid:])
            if size(trial) <= budget:
                best, lo = trial, mid
            else:
                hi = mid
    return best if size(best) < size(full) else full


def graph_resources(spec, precision, fp32_depthwise=False, depthwise_per_channel=False,
                    activation_policy="dynamic", q28=False, ram_budget_bytes=None):
    """Return Studio's per-array payload and workspace accounting without reading samples."""
    layout = plan_layout(spec, precision, fp32_depthwise, depthwise_per_channel,
                         activation_policy, q28, ram_budget_bytes)
    return layout.payload, {**layout.memory, **layout.locations}
