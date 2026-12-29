"""Schedule nonlinear INT8 subgraphs from shapes, data dependencies and frozen offsets."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from . import (
    graph_bounds,
    graph_integer,
    graph_memory,
    graph_plan,
    model_types,
    quantization,
)

_MIN_DEPTH_MACS = 1 << 20
_MIN_GATE_CODES = 1 << 14
_MAX_PLANE = (2**31 - 1) // 128


def gate_requests(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan
) -> dict[int, graph_memory.Scratch]:
    """Propose a shared scan of a global pool and a later broadcast multiply.

    The reduction and multiply must read exactly the same signed tensor. The
    descriptor reserves five bytes per plane until the multiply, including
    intervening branches. The arena verifier may decline any such request.
    """
    if not _eligible(plan):
        return {}
    nodes = spec.metadata["nodes"]
    means: dict[int, int] = {}
    requests: dict[int, graph_memory.Scratch] = {}
    traffic = 0
    for i in sorted(plan.dynamic_units):
        node = nodes[i]
        if node["op"] in graph_integer.MEAN:
            source = node["inputs"][0]
            if source < 0:
                continue
            spatial = nodes[source]["shape"][2:]
            kernel = node["attrs"].get("kernel_size", spatial)
            if (prod(node["shape"][2:]) == 1 and tuple(kernel) == tuple(spatial)
                    and not any(node["attrs"].get("padding", ()))
                    and 32 <= prod(spatial) <= _MAX_PLANE):
                means[source] = i
        elif node["op"] == "mul" and not plan.dynamic_units[i].relu:
            a, b = node["inputs"]
            shape = node["shape"]
            for data, gate in ((a, b), (b, a)):
                if data not in means or gate < 0 or nodes[data]["shape"] != shape:
                    continue
                small = nodes[gate]["shape"]
                if (len(shape) != len(small) or shape[:2] != small[:2]
                        or prod(small[2:]) != 1):
                    continue
                pool = means.pop(data)
                requests[pool] = graph_memory.Scratch(
                    "gate_stats", pool, i, 5 * prod(shape[:2]), optional=True
                )
                traffic += prod(shape)
                break
    return requests if traffic >= _MIN_GATE_CODES else {}


def feed_requests(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan,
    gates: dict[int, graph_memory.Scratch], taken: set[int],
) -> list[graph_memory.Scratch]:
    """Prove disjoint gate-to-projection storage, including the producer step."""
    nodes = spec.metadata["nodes"]
    requests = []
    for gate in gates.values():
        i = gate.last
        unit = plan.dynamic_units[i]
        shape = nodes[i]["shape"]
        if (unit.end == i and unit.readers == (i + 1,) and i not in taken
                and len(shape) == 4 and shape[0] == 1 and shape[1] % 4 == 0
                and prod(shape[2:]) <= 256 and prod(shape) >= 8192):
            requests.append(graph_memory.Scratch("gate_hwc", i, i + 1, prod(shape), optional=True))
    return requests


def panel_requests(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan
) -> list[graph_memory.Scratch]:
    """Try a contiguous panel only when a full tile set spans at least 32 KiB.

    Full vectors live from the broadcast to its next pointwise reader. Remainders
    keep their planar address. The arena can decline any or all of these loans.
    """
    if not _eligible(plan):
        return []
    nodes = spec.metadata["nodes"]
    requests = []
    for i, unit in plan.dynamic_units.items():
        node = nodes[i]
        if (node["op"] != "mul" or unit.end != i or unit.readers != (i + 1,)
                or unit.relu or len(node["shape"]) != 4 or i + 1 >= len(nodes)):
            continue
        reader = nodes[i + 1]
        if (reader["op"] != "conv2d" or reader["attrs"]["groups"] != 1
                or tuple(spec.arrays[reader["params"]["weight"]].shape[2:]) != (1, 1)
                or reader["shape"][1] < 32 or reader["shape"][1] % 4):
            continue
        batch, channels, h, w = node["shape"]
        size = channels * (h * w // 16 * 16)
        if batch == 1 and channels % 4 == 0 and size >= 32 * 1024:
            requests.append(graph_memory.Scratch("gate_panel", i, i + 1, size, optional=True))
    return requests


def channel_pairs(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan, offsets: dict[int, int]
) -> dict[int, graph_plan.ChannelPair]:
    """Prove pointwise-to-depthwise tile lifetimes on the actual exported layout.

    The original producer owns its whole INT8 tensor up to the depthwise read.
    A tile fits in the prefix or a free suffix. Early writes additionally require
    disjointness from the still-live producer input. Skip small workloads where
    the extra specialized code has not been justified by measured savings.
    """
    if not _eligible(plan):
        return {}
    nodes = spec.metadata["nodes"]
    selected: dict[int, graph_plan.ChannelPair] = {}
    depth_macs = 0
    for i, j in plan.channel_links.items():
        if (i not in plan.encoded_inputs or i in plan.per_channel or j in plan.channel_links
                or plan.dynamic_units[i].end + 1 != j or nodes[j]["inputs"] != [j - 1]
                or plan.encoded_inputs.get(j) != i or j not in plan.channel_offsets
                or not _plain_projection(plan, i) or not _plain_projection(plan, j)):
            continue
        up, down = nodes[i], nodes[j]
        if (up["op"] != "conv2d" or down["op"] != "conv2d" or up["shape"] != down["shape"]
                or not _unit_stride(up) or not _unit_stride(down)):
            continue
        batch, channels, height, width = up["shape"]
        terms, kh, kw = spec.arrays[up["params"]["weight"]].shape[1:]
        kernel = spec.arrays[down["params"]["weight"]].shape[2]
        if (batch != 1 or up["attrs"]["groups"] != 1 or down["attrs"]["groups"] != channels
                or (kh, kw) != (1, 1) or any(up["attrs"]["padding"])
                or kernel not in (3, 5) or terms < 16 or terms % 4 or min(width, height) < 7
                or tuple(down["attrs"]["padding"]) != (kernel // 2,) * 2
                or spec.arrays[down["params"]["weight"]].shape != (channels, 1, kernel, kernel)):
            continue

        plane = height * width
        pitch = (width + 7) // 8 * 8 + kernel - 1
        # Four INT32 planes and a reusable halo. The M7 transpose exists only
        # when its helper is emitted, even for a portable multi-target export.
        tile = (16 + (terms if plan.m7_transpose else 0)) * plane + pitch * (height + kernel - 1)
        source = offsets[up["inputs"][0]]
        capacity = channels * plane
        if (tile > min(capacity, 2**31 - 1)
                or _overlaps(source, terms * plane, offsets[j], 4 * capacity)):
            continue

        # The unfused INT8 tensor remains reserved for the C fallback. Use only
        # whole-word starts inside that range, never its alignment padding.
        start = offsets[i]
        if _overlaps(start, tile, offsets[j], 4 * capacity):
            start += (capacity - tile) // 4
        if (_overlaps(start, tile, offsets[j], 4 * capacity)
                or _overlaps(start, tile, source, terms * plane)):
            continue
        selected[i] = graph_plan.ChannelPair(j, start, tile)
        depth_macs += channels * plane * kernel * kernel
    return selected if depth_macs >= _MIN_DEPTH_MACS else {}


def describe(plan: graph_plan.GraphPlan) -> dict:
    """Describe compile-time candidates, with numbers referring to the exported graph."""
    return {
        "channel_pairs": [
            {"producer": i, "consumer": pair.reader, "tile_offset_bytes": 4 * pair.tile_word,
             "tile_bytes": pair.tile_bytes,
             **({"downsample": True, "sum_bits": [16, 20]} if pair.downsample else {}),
             **({"stride_two": True, "sum_bits": [16, 20],
                 "depth_slot_bytes": pair.depth_slot,
                 "depth_bits": [16, pair.depth_bits if pair.depth_slot else 20],
                 "band_rows": pair.band_rows, "tail_bytes": pair.tail_bytes,
                 "retire_planes": pair.retire_planes, "stream_rows": pair.stream_rows} if pair.stride_two else {}),
             **({"split_after": pair.split_after,
                 "spill_offset_bytes": 4 * pair.tile_word + pair.tile_bytes,
                 "record_bytes": pair.record_bytes,
                 "middle_records": pair.middle_records}
                if pair.split_after else {})}
            for i, pair in plan.channel_pairs.items()
        ],
        "gate_statistics": [
            {"pool": i, "multiply": j, "offset_bytes": 4 * slot}
            for i, (j, slot) in plan.gate_slots.items()
        ],
        "disable": ("NN_GRAPH_USE_PIPELINE=0 (optional pairs only)"
                    if any(p.compact for p in plan.channel_pairs.values())
                    else "NN_GRAPH_USE_PIPELINE=0"),
    }


def _eligible(plan: graph_plan.GraphPlan) -> bool:
    """Reuse the dynamic workspace policy, excluding device and size-constrained exports."""
    return bool(
        plan.allow_mean_sums and plan.numeric == quantization.INT8 and plan.q28
        and not plan.scales and not plan.post_gates and not plan.recurrent
        and not plan.resizes and not plan.channel_tiles and not plan.relu_grids
        and not plan.trace_inputs and plan.stage_observer is None
        and plan.unsigned_head is None and plan.direct_pool is None
    )


def _plain_projection(plan: graph_plan.GraphPlan, i: int) -> bool:
    return (
        i in plan.q28 and plan.q28[i].pool is None and i not in plan.recompute
        and i not in plan.private_replay and i not in plan.peak_replay
        and i not in plan.retention and i not in plan.compact_sums and i not in plan.packed
        and i not in plan.pack_offsets and not plan.indexed_cols and i not in plan.q28_skips
        and plan.q28[i].activation in ("identity", "relu", "relu6", "hardswish")
    )


def _unit_stride(node: dict) -> bool:
    attrs = node["attrs"]
    return tuple(attrs["stride"]) == (1, 1) and tuple(attrs.get("dilation", (1, 1))) == (1, 1)


def _overlaps(a: int, size_a: int, b: int, size_b: int) -> bool:
    """Offsets count float words. Sizes count bytes, including transient writes."""
    return 4 * a < 4 * b + size_b and 4 * b < 4 * a + size_a


def _front_band(h: int, w: int, limit: int = 4) -> tuple[int, int]:
    """Return row count and the worst-case tail, independent of the input."""
    rows = min(limit, max(1, h // 4))
    tags = (h + rows - 1) // rows
    return rows, h * w * 5 // 2 + 4 * tags + 4 * rows * w


def front_tile(spec: model_types.ModelSpec, plan: graph_plan.GraphPlan) -> int:
    """Bound the records already written plus the last channel's private tail."""
    if not _eligible(plan):
        return 0
    reader = plan.channel_links.get(0)
    if (reader is None or reader not in plan.channel_offsets or plan.input_consumer != 0
            or not plan.direct_input or plan.dynamic_units[0].end + 1 != reader
            or plan.encoded_inputs.get(reader) != 0 or reader in plan.channel_links
            or not _plain_projection(plan, 0) or not _plain_projection(plan, reader)
            or plan.q28[reader].activation not in ("identity", "relu", "relu6")):
        return 0
    nodes = spec.metadata["nodes"]
    up, down = nodes[0], nodes[reader]
    for node in (up, down):
        attrs = node["attrs"]
        if (node["op"] != "conv2d" or tuple(attrs["stride"]) != (2, 2)
                or tuple(attrs["padding"]) != (1, 1)
                or tuple(attrs.get("dilation", (1, 1))) != (1, 1)):
            return 0
    batch, channels, h, w = up["shape"]
    shape = spec.arrays[up["params"]["weight"]].shape
    if (batch != 1 or channels < 8 or up["inputs"] != [-1] or down["inputs"] != [reader - 1]
            or up["attrs"]["groups"] != 1 or down["attrs"]["groups"] != channels
            or shape[1] not in (1, 2, 3) or shape[2:] != (3, 3)
            or spec.arrays[down["params"]["weight"]].shape != (channels, 1, 3, 3)
            or tuple(down["shape"]) != (1, channels, h // 2, w // 2)
            or tuple(spec.dimensions["input_shape"]) != (1, shape[1], 2 * h, 2 * w)
            or h % 2 or w % 16 or w < 32 or h * w * channels < 65536):
        return 0
    # The tail also holds the n-byte encoded plane plus n bytes of depthwise
    # sums. After the last record there are at least n bytes left for decode.
    plane = h * w
    _, tail = _front_band(h, w)
    size = tail + (channels - 1) * (4 + 5 * (plane // 4) // 2)
    # The emitted loop uses signed 32-bit byte counts, including its last stripe.
    return size if size <= 2**31 - 1 else 0


def _place_join(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan, trace: graph_memory.ArenaTrace,
    offsets: dict[int, int], edge: dict,
) -> dict:
    """Detach a final binary join to let the next projection start at the arena base.

    The join writes its own output already. Moving it past the projection's
    transient INT32 suffix saves a live plane without inserting a copy. The
    downstream depthwise read must still have its proved overwrite distance.
    """
    nodes = spec.metadata["nodes"]
    a, b = edge["source"], edge["reader"]
    if (edge["kind"] != "depthwise" or trace.aliases[a] != a or trace.aliases[b] != b
            or nodes[a]["op"] != "conv2d" or a not in plan.q28):
        return edge
    source = nodes[a]["inputs"][0]
    if source < 0:
        return edge
    middle = trace.aliases[source]
    if middle not in plan.q28 or nodes[middle]["op"] != "conv2d":
        return edge
    join = nodes[middle]["inputs"][0]
    if (join not in plan.dynamic_units or nodes[join]["op"] not in ("mul", "add")
            or plan.dynamic_units[join].end != join or trace.aliases[join] == join
            or trace.ends[join] != middle or trace.ends[middle] != a
            or trace.ends[a] >= b or trace.aliases[join] != plan.channel_links[0]):
        return edge
    start = offsets[b]
    new_input = start + trace.counts[middle]
    # The handoff writes a full set of depthwise sums and must protect the
    # last byte of its input. Do not shrink unrecognised extra reservations.
    if (4 * trace.counts[middle] < edge["prefix_bytes"] or new_input >= offsets[a]
            or trace.writes[b] != offsets[a] + trace.counts[a] - start
            or trace.writes.get(middle, 0) < trace.counts[middle]):
        return edge
    union = max(prod(nodes[b]["shape"]), new_input + trace.counts[a] - start)
    if union >= trace.writes[b]:
        return edge

    trace.aliases[join] = join
    offsets[join] = start + trace.writes[middle]
    for i, owner in trace.aliases.items():
        if owner in (middle, a):
            offsets[i] = start if owner == middle else new_input
    trace.writes[b] = union
    return dict(edge, input_bytes=4 * new_input, union_bytes=4 * union)


def _stream_rows(height: int) -> int:
    """Reserve whole output-row pairs, one live halo and the lookup table."""
    return min(32, height - 2)


def _row_capacity(height: int, width: int, channels: int, planes: int, tail: int) -> int:
    """Reserve the greater of the scan and final decode peaks."""
    rows, _ = _front_band(height, width)
    area = height * width
    slot = 4 + 5 * (area // 4) // 2
    if (rows + 1) * width * 4 > slot:
        return 0
    # The last area bytes of the retired input are the only decode plane.
    # Keep the INT8 results strictly below it, including on scalar targets.
    if channels + 4 > 16 * planes or 4 * area * planes > 2**31 - 1:
        return 0
    ring = (_stream_rows(height) + 2) * width + 256
    return max((channels - planes - 1) * slot + tail, channels * slot + ring)


def _middle_count(limit: int, gap: int, saved: int) -> int:
    """Keep all final INT8 planes within the uncompressed prefix."""
    return min(limit, (gap + saved - 1) // saved) if gap > 0 and saved > 0 else 0


def _contract_downsample(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan, trace: graph_memory.ArenaTrace,
    offsets: dict[int, int], pairs: dict[int, graph_plan.ChannelPair], edge: dict,
) -> bool:
    """Reuse an expiring projection input for the downsampled codes after global reduction."""
    nodes = spec.metadata["nodes"]
    i, j = edge["source"], edge["reader"]
    if (edge["kind"] != "depthwise" or i == 0 or plan.channel_links.get(i) != j
            or i not in plan.encoded_inputs or plan.encoded_inputs.get(j) != i
            or i in plan.per_channel or j in plan.channel_links or j not in plan.channel_offsets
            or not _plain_projection(plan, i) or not _plain_projection(plan, j)
            or plan.dynamic_units[i].end + 1 != j or nodes[j]["inputs"] != [j - 1]
            or trace.aliases[i] != i or trace.aliases[j] != j
            or plan.q28[j].activation not in ("identity", "relu", "relu6")):
        return False
    up, down = nodes[i], nodes[j]
    if up["op"] != "conv2d" or down["op"] != "conv2d" or not _unit_stride(up):
        return False
    batch, channels, height, width = up["shape"]
    terms, kh, kw = spec.arrays[up["params"]["weight"]].shape[1:]
    attrs = down["attrs"]
    if (batch != 1 or up["attrs"]["groups"] != 1 or (kh, kw) != (1, 1)
            or any(up["attrs"]["padding"]) or attrs["groups"] != channels
            or tuple(attrs["stride"]) != (2, 2) or tuple(attrs["padding"]) != (1, 1)
            or tuple(attrs.get("dilation", (1, 1))) != (1, 1)
            or spec.arrays[down["params"]["weight"]].shape != (channels, 1, 3, 3)
            or tuple(down["shape"]) != (1, channels, height // 2, width // 2)
            or terms < 8 or terms % 4 or channels % 4 or height % 2 or width < 32
            or width % 8 or height * width % 32):
        return False

    # Both addresses are live at the projection. The depthwise writes its final
    # codes only after the last input read. Keep a separate decode plane.
    source = trace.aliases[up["inputs"][0]]
    last = graph_memory.last_reads(trace.aliases, trace.ends)
    n = height * width
    record = 4 + 5 * (n // 4) // 2
    stage = (terms + 8) * n
    tile = stage + record * channels
    if (last[source] != i or last[i] >= j or offsets[source] != offsets[j]
            or trace.counts[source] * 4 != terms * n
            or 4 * (offsets[i] - offsets[j]) != terms * n
            or trace.counts[j] * 4 != channels * (n // 4)
            or 4 * trace.counts[j] > terms * n + stage - n
            or tile >= trace.counts[i] * 4 or tile > 2**31 - 1):
        return False

    for k, owner in trace.aliases.items():
        if owner == i:
            trace.counts[k] = tile // 4
    trace.writes[i] = tile // 4
    trace.writes[j] = trace.counts[j]
    pairs[i] = graph_plan.ChannelPair(j, offsets[i], tile, downsample=True)
    return True


def _split_peak(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan, trace: graph_memory.ArenaTrace,
    offsets: dict[int, int], pairs: dict[int, graph_plan.ChannelPair],
) -> tuple[int, int]:
    """Keep a contiguous prefix and place the suffix in a disjoint, retired tile."""
    spans = {i: offsets[i] + trace.writes.get(i, trace.counts[i])
             for i, owner in trace.aliases.items() if i == owner}
    peak = max(spans, key=spans.__getitem__)
    # At this stage CPU specialization is not selected. Include even the
    # largest optional transpose so all backends can use the same layout.
    candidates = channel_pairs(spec, replace(plan, m7_transpose=True), offsets)
    last = graph_memory.last_reads(trace.aliases, trace.ends)
    for i, pair in candidates.items():
        if (pair.reader != peak or trace.aliases[i] != i or last[i] != peak
                or pair.tile_word != offsets[i] or pair.tile_bytes % 4
                or plan.q28[peak].activation not in ("relu", "identity", "relu6")):
            continue
        _, channels, h, w = spec.metadata["nodes"][i]["shape"]
        words = h * w
        if trace.writes[peak] != channels * words:
            continue
        other = max(end for k, end in spans.items() if k != peak)
        # The M7 transpose and four AArch64 sums are mutually exclusive.
        # terms >= 16. The larger of the two layouts needs the transpose
        # plus one plane, so three of the four initial planes can be released.
        tile = pair.tile_bytes - 12 * words
        kernel = spec.arrays[spec.metadata["nodes"][peak]["params"]["weight"]].shape[2]
        record = 4 + 5 * words // 2 if kernel == 3 and words % 8 == 0 else 0
        spare = (4 * trace.counts[i] - tile) // (record or 4 * words)
        need = (spans[peak] - other + words - 1) // words
        # All C encoded planes must still fit after compressing the prefix.
        move = min(need, spare, channels - (channels + 3) // 4)
        if move > 0:
            raw = channels - move
            gap = 4 * (spans[peak] - move * words - other)
            limit = raw - (channels + 3) // 4
            middle = _middle_count(limit, gap, 4 * words - record) if record else 0
            pairs[i] = replace(pair, tile_bytes=tile, split_after=raw,
                               record_bytes=record, middle_records=middle)
            shrink = move * words + middle * (words - record // 4)
            trace.writes[peak] -= shrink
            spans[peak] -= shrink
        break
    return max(spans.items(), key=lambda item: item[1])


def borrow_head(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan, offsets: dict[int, int],
    trace: graph_memory.ArenaTrace, members: list[tuple[str, str, int]], locations: dict,
) -> tuple[graph_plan.GraphPlan, graph_memory.ArenaTrace, list[tuple[str, str, int]]]:
    """Move a transient suffix into an earlier hole while preserving the reader's offset.

    Only the first convolution borrows the hole. After its last input read
    and final requantization the complete byte tensor can slide back. The
    depthwise consumer retains the original forward-overwrite proof.
    """
    original = plan, trace, members
    nodes = spec.metadata["nodes"]
    if (not _eligible(plan) or plan.channel_pairs or plan.recompute or not plan.direct_input
            or plan.input_consumer != 0 or not _plain_projection(plan, 0)
            or trace.scratch != {0: 0} or trace.aliases.get(0) != 0
            or nodes[0]["op"] != "conv2d" or nodes[0]["shape"][0] != 1
            or not any(e["source"] == 0 and e["reader"] == plan.channel_links.get(0)
                       and e["kind"] == "depthwise" for e in locations["forward_overwrites"])):
        return original

    capacity = members[0][2]
    write = trace.writes.get(0, 0)
    shift = write - trace.counts[0]
    input_words = (prod(spec.dimensions["input_shape"]) + 3) // 4
    if (shift <= 0 or offsets[0] < shift + input_words or offsets[0] + write != capacity
            or 4 * trace.counts[0] < prod(nodes[0]["shape"])):
        return original

    # Reserve only the borrowed prefix. The rest of the wide write stays
    # inside tensor zero. Require an actual graph-wide saving of at least 1%.
    loan = graph_memory.Scratch("head_gap", 0, 0, shift * 4, optional=True)
    trial = replace(trace, writes={**trace.writes, 0: trace.counts[0]},
                    requests=[*trace.requests, loan],
                    scratch={**trace.scratch, (0, loan.name): offsets[0] - shift})
    spans = {i: offsets[i] + trial.writes.get(i, trial.counts[i])
             for i, owner in trial.aliases.items() if i == owner}
    peak = max(spans, key=spans.__getitem__)
    words = spans[peak]
    if 100 * words > 99 * capacity:
        return original
    try:
        trial.verify(offsets, words)
    except model_types.ConversionError:
        return original

    locations["workspace_peak_node"] = nodes[peak]["name"] if peak >= 0 else "input"
    locations["head_gap_bytes"] = shift * 4
    return replace(plan, head_shift=shift), trial, [("float", "arena", words), *members[1:]]


def _depth_bits(spec: model_types.ModelSpec, plan: graph_plan.GraphPlan, reader: int) -> int:
    """Prove a signed width before allocating the depthwise record.

    Only a frozen row encoder is predictable. Unknown encoders keep the
    9-tap worst case. The writer checks the actual encoded weights again.
    """
    if not plan.sum_encoder:
        return 19

    key = spec.metadata["nodes"][reader]["params"]["weight"]
    try:
        codes = quantization.quantize_rows(
            spec.arrays[key], *plan.sum_encoder, numeric=plan.numeric
        )[0]
    except ValueError as error:
        raise model_types.ConversionError(str(error)) from error
    return graph_bounds.depth_record_bits(codes)


def compact_front(
    spec: model_types.ModelSpec, plan: graph_plan.GraphPlan, offsets: dict[int, int],
    trace: graph_memory.ArenaTrace, members: list[tuple[str, str, int]], locations: dict,
) -> tuple[graph_plan.GraphPlan, graph_memory.ArenaTrace, list[tuple[str, str, int]]]:
    """Contract a verified first handoff. Check proposed relocations before publishing any offsets."""
    original = plan, trace, members
    if (plan.pack_offsets or plan.peaks or plan.reused
            or plan.compact_sums or plan.retention or plan.recompute
            or any(r.first or r.name != "codes" for r in trace.requests)
            or set(trace.scratch) != {0}):
        return original
    edges = locations["forward_overwrites"]
    reader = plan.channel_links.get(0)
    if reader is None or not any(e["reader"] == reader and e["kind"] == "depthwise"
                                 for e in edges):
        return original
    tile = front_tile(spec, plan)
    if (not tile or offsets[reader] != trace.scratch[0] or trace.aliases[reader] != reader
            or trace.aliases[0] != 0 or tile > 4 * trace.writes[0]
            or offsets[reader] + trace.counts[reader] > offsets[0]
            or graph_memory.last_reads(trace.aliases, trace.ends)[0] >= reader):
        return original

    # Extend the private storage through the last read. The final byte tensor
    # can overwrite the dead input, independently of the record decoding order.
    _, channels, h, w = spec.metadata["nodes"][0]["shape"]
    planes = spec.dimensions["input_shape"][1]
    rows, tail = _front_band(h, w)
    smaller = _row_capacity(h, w, channels, planes, tail)
    # The generated pair writes only into the private input code area.
    retire = 0
    if (0 < smaller < tile and offsets[reader] == 0
            and offsets[0] * 4 >= 4 * h * w * planes):
        retire = planes
        tile = smaller
    depth_slot = 0
    bits = 19
    stream = _stream_rows(h) if retire else 0
    area = h * w
    if retire and area % 128 == 0:
        # Nine INT8 products fit in signed 19 bits. The earlier 27-tap bands
        # keep their original capacity. An aligned slot covers all head rows.
        bits = _depth_bits(spec, plan, reader)
        slot = 4 + (area // 4) * bits // 8
        band_peak = (channels - planes - 1) * slot + tail
        last_peak = channels * slot + (stream + 2) * w + 256
        if 4 * (rows + 1) * w <= slot and max(band_peak, last_peak) < tile:
            tile = max(band_peak, last_peak)
            depth_slot = slot

            # The last expansion and the final decode never coexist. Reprice
            # both peaks, including all record tags, halo rows and the LUT.
            # Keep the wide schedule for small savings and short inputs.
            short_rows, short_tail = _front_band(h, w, 2)
            narrow = max((channels - planes - 1) * slot + short_tail,
                         channels * slot + (8 + 2) * w + 256)
            if stream > 8 and tile - narrow >= 1024:
                rows, tail, stream, tile = short_rows, short_tail, 8, narrow
    words = tile // 4
    layout = replace(trace, counts=dict(trace.counts), ends=dict(trace.ends),
                     writes=dict(trace.writes))
    for k, owner in trace.aliases.items():
        if owner == 0:
            layout.counts[k] = words
    layout.ends[0] = reader
    layout.writes[0] = words
    layout.writes[reader] = layout.counts[reader]
    pairs = {0: graph_plan.ChannelPair(reader, offsets[0], tile, stride_two=True,
                                      band_rows=rows, tail_bytes=tail, retire_planes=retire,
                                      depth_slot=depth_slot, depth_bits=bits, stream_rows=stream)}
    edges = [edge for edge in edges if edge["reader"] != reader]
    proposed = offsets.copy()
    if len(edges) == 1:
        layout = replace(layout, aliases=dict(layout.aliases))
        edges = [_place_join(spec, plan, layout, proposed, edges[0])]
        if _contract_downsample(spec, plan, layout, proposed, pairs, edges[0]):
            edges = []
    peak, capacity = _split_peak(spec, plan, layout, proposed, pairs)
    old = members[0][2]
    if capacity * 100 > old * 95:
        return original
    # Recheck all inclusive lifetimes, transient writes and independent scratch.
    # Reject only the proposal. The caller separately verifies the original.
    try:
        layout.verify(proposed, capacity)
    except model_types.ConversionError:
        return original
    locations["workspace_peak_node"] = spec.metadata["nodes"][peak]["name"]
    offsets.update(proposed)
    locations["forward_overwrites"] = edges
    locations["pipeline_saved_bytes"] = (old - capacity) * 4
    return (replace(plan, channel_pairs=pairs), layout,
            [("float", "arena", capacity), *members[1:]])
