"""Prove forward-only overwrites at private producer/consumer boundaries."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import prod

from .graph_memory import ArenaTrace, last_reads
from .graph_plan import GraphPlan
from .graph_replay import Projection
from .model_types import ModelSpec

# One source for the generated kernel, search bound and independent verifier.
DEPTH_ROWS = 8


@dataclass(frozen=True)
class Transfer:
    """One aligned allocation. The producer starts after a protected prefix."""

    source: int
    reader: int
    prefix: int
    kind: str
    # A depthwise suffix reads the original bytes again. Fields remain
    # zero on the original whole-plane and maximum-pool schedules.
    channels: int = 0
    drift_bytes: int = 0
    rows: int = 0

    def distance(self, suffix: int) -> int:
        """Minimum separation in words after removing untouched input planes."""
        return (4 * self.prefix - suffix * self.drift_bytes + 3) // 4


def _stripe_guard(src: list, dst: list, stride: int, pad: int, rows: int) -> int:
    """Protect the entire first unread row of each group of output rows.

    Overlapping AArch64 planes use aligned bands or a single row at a time.
    Disjoint planes may use the full tile height. The distance is piecewise
    linear, so only the end bands and the padding transition can dominate.
    """
    height, width = src[-2:]
    out_height, out_width = dst[-2:]
    last = (out_height - 1) // rows
    transition = pad // (stride * rows)
    guard = 0
    for band in (0, transition, transition + 1, last - 1, last):
        if 0 <= band <= last:
            y = band * rows
            end = min(y + rows, out_height) * out_width * 4
            first = min(height, max(0, y * stride - pad)) * width
            guard = max(guard, end - first)
    return guard


def _redirects(spec: ModelSpec, plan: GraphPlan, edges: list[Transfer]) -> Iterator[Transfer]:
    """Reuse a dead depthwise tensor only after the pointwise dot pass finishes."""
    nodes = spec.metadata["nodes"]
    # The existing backward packer is incompatible with deferred lookup gates.
    if any(edge.activation not in ("identity", "relu", "relu6") for edge in plan.q28.values()):
        return
    for edge in edges:
        source = edge.reader
        if source not in plan.dynamic_units:
            continue
        reader = plan.dynamic_units[source].end + 1
        if (reader not in plan.q28 or reader in plan.channel_links or reader in plan.q28_skips
                or reader == plan.unsigned_head or reader in plan.packed
                or reader in plan.per_channel or reader in plan.channel_offsets
                or plan.q28[reader].pool is not None):
            continue
        op = nodes[reader]
        if (op["op"] != "conv2d" or op["inputs"] != [reader - 1]
                or op["shape"][0] != 1 or op["attrs"]["groups"] != 1
                or op["params"]["weight"] in plan.indexed_cols
                or spec.arrays[op["params"]["weight"]].shape[2:] != (1, 1)
                or prod(nodes[source]["shape"]) < prod(op["shape"])):
            continue
        yield Transfer(source, reader, 0, "redirect")


def candidates(spec: ModelSpec, plan: GraphPlan, *, stripes: bool = False) -> tuple[Transfer, ...]:
    """Identify single-reader NCHW edges with a provable read-before-write order."""
    if (plan.scales or plan.resizes or plan.channel_tiles or plan.direct_pool is not None
            or plan.retention or plan.compact_sums or not plan.q28 or plan.recurrent):
        return ()
    nodes = spec.metadata["nodes"]
    edges = []
    for a, b in plan.channel_links.items():
        unit = plan.dynamic_units[a]
        node = nodes[b]
        if (a not in plan.q28 or b not in plan.q28 or b in plan.channel_links
                or b != unit.end + 1 or node["inputs"] != [b - 1] or node["op"] != "conv2d"
                or plan.q28[b].pool is not None or plan.q28[a].pool is not None
                or b in plan.q28_skips or node["params"]["weight"] in plan.indexed_cols):
            continue
        kernel = spec.arrays[node["params"]["weight"]].shape
        if (kernel[1:] not in ((1, 3, 3), (1, 5, 5))
                or tuple(node["attrs"]["stride"]) not in ((1, 1), (2, 2))):
            continue
        src, dst = nodes[b - 1]["shape"], node["shape"]
        if (len(src) != 4 or src[:2] != dst[:2] or src[0] != 1 or src[1] < 2
                or node["attrs"]["groups"] != src[1]):
            continue
        plane, write = prod(src[2:]), 4 * prod(dst[2:])
        if stripes:
            attrs = node["attrs"]
            if tuple(attrs.get("dilation", (1, 1))) != (1, 1):
                continue
            # The row bands protect the unread windows of this channel.
            # The drift protects channels whose output grows faster than input.
            rows = DEPTH_ROWS
            drift = max(0, write - plane)
            band = _stripe_guard(src, dst, attrs["stride"][0], attrs["padding"][0], rows)
            bound = max(drift, band) + (src[1] - 1) * drift
            if bound < write * src[1]:
                edges.append(Transfer(a, b, (bound + 3) // 4, "depthwise", src[1], drift, rows))
            continue
        # Channel j finishes writing no later than the first byte it reads.
        # Its stores can hit only input channels strictly before j.
        guard = write + (src[1] - 1) * max(0, write - plane)
        if guard < write * src[1]:
            edges.append(Transfer(a, b, (guard + 3) // 4, "depthwise"))
    if stripes:
        edges.extend(list(_redirects(spec, plan, edges)))
    tails = plan.encoded_tail
    for i, node in enumerate(nodes):
        if (node["op"] != "maxpool2d" or i < 1 or node["inputs"] != [i - 1]
                or any(node["attrs"]["padding"]) or i in plan.encoded_pools
                or i in plan.dynamic_units or i - 1 in tails
                or i - 1 in plan.dynamic_units or i in plan.deferred
                or i in plan.fused_max_pools or i - 1 in plan.plane_outputs):
            continue
        # With no padding, each window starts at or after its output index.
        src, dst = nodes[i - 1]["shape"], node["shape"]
        if src[:2] == dst[:2] and all(x >= y for x, y in zip(src[2:], dst[2:])):
            edges.append(Transfer(i - 1, i, 0, "maxpool"))
    return tuple(sorted(edges, key=lambda e: -prod(nodes[e.reader]["shape"])))


@dataclass(frozen=True)
class Schedule:
    """Concrete offsets and all changes to the disjoint reference placement."""

    offsets: dict[int, int]
    replay: dict[int, int]
    edges: tuple[Transfer, ...]


def _bands_safe(src: list, dst: list, stride: int, pad: int, gap: int, suffix: int) -> bool:
    """Replay the stores of a depthwise reader independently of the search bound.

    Addresses are bytes relative to the first output. Within a band the
    kernel can store any column first. The lead over the input is affine in
    the channel number, so its worst value occurs at the first or last saved
    channel. Check every band in both the scalar and vector implementations.
    """
    channels, height, width = src[-3:]
    rows, columns = dst[-2:]
    saved = channels - suffix
    if gap < 0 or saved < 1 or suffix < 0 or rows > 65536:
        return False

    plane = height * width
    out = rows * columns
    if suffix and max(channels * out, 4 * saved * out) > gap + saved * plane:
        return False

    lead = gap - (saved - 1) * max(0, 4 * out - plane)
    for step in (1, DEPTH_ROWS):
        for start in range(0, rows, step):
            unread = min(height, max(0, start * stride - pad)) * width
            end = 4 * min(start + step, rows) * columns
            if end > lead + unread:
                return False
    return True


def spatial_candidates(spec: ModelSpec, plan: GraphPlan) -> tuple[Transfer, ...]:
    """Contract private float planes, including the float boundaries of INT8 graphs.

    For output (c, y, x) the earliest possible read is at least that
    output's linear index when each axis shrinks and pad < stride.
    A window reads all its lanes before storing any of them. The quantized
    depthwise kernel also finishes encoding each input plane before writing.
    """
    if (plan.scales or plan.resizes or plan.channel_tiles or plan.recurrent or plan.recompute
            or plan.pool_bands or plan.retention or plan.compact_sums):
        return ()
    nodes = spec.metadata["nodes"]
    encoded = (set(plan.encoded_tail) | set(plan.dynamic_units) | set(plan.encoded_pools)
               | set(plan.fused_max_pools) | set(plan.plane_outputs) | set(plan.integer_units))
    result = []
    for i, node in enumerate(nodes):
        op = node["op"]
        if (i == 0 or op not in ("maxpool2d", "conv2d") or node["inputs"] != [i - 1]
                or i in encoded or i - 1 in encoded or i in plan.encoded_inputs
                or i in plan.q28 or i in plan.reused or i == plan.direct_pool):
            continue
        src, dst = nodes[i - 1]["shape"], node["shape"]
        attrs = node["attrs"]
        if (len(src) != 4 or src[:2] != dst[:2] or src[2] < dst[2] or src[3] < dst[3]
                or prod(src) <= prod(dst)
                or any(p >= step for p, step in zip(attrs["padding"], attrs["stride"]))):
            continue
        if op == "conv2d" and (attrs["groups"] != src[1] or src[1] < 2):
            continue
        result.append(Transfer(i - 1, i, 0, "float_pool" if op == "maxpool2d" else "float_depth"))
    return tuple(result)


def contract_spatial(spec: ModelSpec, trace: ArenaTrace, plan: GraphPlan,
                     capacity: int) -> Schedule | None:
    """Search without replay. Only full, unencoded planes may use this proof."""
    if len(trace.aliases) > 512:
        return None
    nodes = spec.metadata["nodes"]
    edges = tuple(e for e in spatial_candidates(spec, plan)
                  if all(trace.counts[j] == prod(nodes[j]["shape"]) and j not in trace.writes
                         for j in (e.source, e.reader)))
    if not edges or max(trace.counts[i] for i in trace.aliases) >= capacity:
        return None
    trial = propose(trace, {}, edges, capacity - 1, beam=4)
    if not trial or not trial.edges:
        return None
    return trial


def certified(spec: ModelSpec, plan: GraphPlan, schedule: Schedule,
              layers: dict[int, Projection], aliases: dict[int, int]) -> bool:
    """Reconstruct eligible operators before releasing any source lifetime."""
    offsets = schedule.offsets
    if schedule.replay != plan.recompute or any(
        type(offsets.get(i)) is not int or offsets[i] < 0 or offsets[i] != offsets.get(owner)
        for i, owner in aliases.items()
    ):
        return False
    if any(i not in layers or type(n) is not int or not 0 < n <= layers[i].minimum_replay
           for i, n in schedule.replay.items()):
        return False

    # The optimizer may propose either a whole-plane or a banded handoff.
    # Never infer legality from the optimizer's reported prefix alone.
    stripes = any(edge.rows or edge.kind == "redirect" for edge in schedule.edges)
    allowed = (set(candidates(spec, plan, stripes=stripes)) if layers
               else set(spatial_candidates(spec, plan)))
    readers = set()
    nodes = spec.metadata["nodes"]
    for edge in schedule.edges:
        a, b = edge.source, edge.reader
        if (edge not in allowed or a not in aliases or b not in aliases
                or b in readers or aliases[b] != b):
            return False
        readers.add(b)
        if edge.rows:
            attrs = nodes[b]["attrs"]
            if not _bands_safe(nodes[b - 1]["shape"], nodes[b]["shape"],
                               attrs["stride"][0], attrs["padding"][0],
                               4 * (offsets[a] - offsets[b]), schedule.replay.get(b, 0)):
                return False
    return True


def _fit(layer: Projection, words: int) -> int | None:
    """Find the shortest recomputed suffix that makes this write fit."""
    if layer.write_words(0) <= words:
        return 0
    low, high = 0, layer.minimum_replay
    if layer.write_words(high) > words:
        return None
    while high - low > 1:
        mid = (low + high) // 2
        if layer.write_words(mid) <= words:
            high = mid
        else:
            low = mid
    return high


def _gaps(active: dict[int, int], counts: dict[int, int], capacity: int) -> Iterator[tuple[int, int]]:
    left = 0
    for i, start in sorted(active.items(), key=lambda pair: pair[1]):
        if left < start:
            yield left, start
        left = start + counts[i]
    if left < capacity:
        yield left, capacity


def _positions(start: int, end: int, width: int, layer: Projection | None,
               next_width: int) -> Iterator[tuple[int, int, int]]:
    """Place against either boundary or leave room for the following writer."""
    for left in (start, max(start, next_width)):
        if left >= end:
            continue
        tail = 0
        size = width
        if width > end - left:
            if layer is None:
                continue
            fit = _fit(layer, end - left)
            if fit is None:
                continue
            tail = fit
            size = layer.write_words(tail)
        yield left, tail, size
        yield end - size, tail, size
        if left == next_width or next_width == 0:
            break


@dataclass(frozen=True)
class _State:
    """The live owners determine future holes. The history reconstructs the C offsets."""

    cost: int
    peak: int
    live: dict[int, int]
    sites: dict[int, int]
    replay: dict[int, int]
    edges: tuple[Transfer, ...]

    @property
    def rank(self) -> tuple[int, int, int]:
        return self.cost, self.peak, len(self.edges)


def _extend(state: _State, node: int, trace: ArenaTrace, last: dict[int, int],
            layer: Projection | None, edge: Transfer | None, guard: int,
            next_width: int, capacity: int) -> Iterator[_State]:
    """Test ordinary placement first, then exclusive use of a consumed input."""
    active = {i: pos for i, pos in state.live.items() if last[i] >= node}
    counts = trace.counts
    width = trace.writes.get(node, counts[node])
    taken = state.edges
    source = -1
    if edge is not None:
        source = trace.aliases[edge.source]
        if source not in active or active[source] < edge.distance(edge.channels * 3 // 4):
            return
        if edge.kind == "redirect":
            # The full projection is accumulated above its input. Only its
            # final INT8 codes move down, as part of the existing pack pass.
            pos = active[source]
            limit = pos + counts[source] + width
            if limit <= capacity and all(
                i == source or x >= limit or x + counts[i] <= pos for i, x in active.items()
            ):
                live = {i: x for i, x in active.items() if last[i] > node}
                if last[node] > node:
                    live[node] = pos
                yield _State(state.cost, max(state.peak, limit), live,
                             {**state.sites, node: pos}, state.replay, taken + (edge,))
            return
        del active[source]
        taken += (edge,)

    future = {i: x for i, x in active.items() if last[i] > node}
    for start, end in _gaps(active, counts, capacity):
        # Leave a gap at the low end when a later reader can reuse it.
        cuts = (start, guard) if start < guard < end else (start,)
        for left in cuts:
            for pos, tail, size in _positions(left, end, width, layer, next_width):
                if edge is not None:
                    origin = state.sites[source]
                    if tail and not edge.channels:
                        continue
                    if edge.channels and layer:
                        if pos + edge.prefix > origin and edge.drift_bytes:
                            shortfall = (pos + edge.prefix - origin) * 4
                            tail = max(tail, (shortfall + edge.drift_bytes - 1) // edge.drift_bytes)
                        # All final codes must fit below the first replayed
                        # input, including the transient INT32 decode window.
                        if tail * 4 > edge.channels * 3 or tail > layer.minimum_replay:
                            continue
                        size = layer.write_words(tail)
                    if pos + edge.distance(tail) > origin or origin + counts[source] > end:
                        continue
                cost = state.cost + (tail * layer.macs_per_channel if layer else 0)
                replay = {**state.replay, node: tail} if tail else state.replay
                live = {**future, node: pos} if last[node] > node else future
                yield _State(cost, max(state.peak, pos + size), live,
                             {**state.sites, node: pos}, replay, taken)


def propose(trace: ArenaTrace, layers: dict[int, Projection], edges: tuple[Transfer, ...],
            capacity: int, beam: int = 12) -> Schedule | None:
    """Bounded search in words. Only identical live maps can dominate one another."""
    owners, counts = trace.aliases, trace.counts
    last = last_reads(owners, trace.ends)
    readers = {e.reader: e for e in edges if e.source in owners and e.reader in owners
               and last[owners[e.source]] == e.reader and owners[e.reader] == e.reader
               and trace.ends[e.source] == e.reader}
    sources = {owners[e.source]: e.prefix for e in readers.values()}
    # The input codes can occupy a prefix until the depthwise read. Final scratch
    # placement must independently verify this slot against the producer write.
    for req in trace.requests:
        if (req.first in sources and req.last < last[req.first] and not req.optional
                and req.name == "codes"):
            sources[req.first] = max(sources[req.first], (req.size_bytes + 3) // 4)

    order = sorted(last)
    frontier = [_State(0, 0, {}, {}, {}, ())]
    for j, i in enumerate(order):
        next_width = 0
        if j + 1 < len(order):
            following = order[j + 1]
            next_width = trace.writes.get(following, counts[following])
        states: dict[tuple[tuple[int, int], ...], _State] = {}
        modes = (None, readers[i]) if i in readers else (None,)
        for state in frontier:
            for edge in modes:
                for trial in _extend(state, i, trace, last, layers.get(i), edge,
                                     sources.get(i, 0), next_width, capacity):
                    key = tuple(trial.live.items())
                    if key not in states or trial.rank < states[key].rank:
                        states[key] = trial
        frontier = sorted(states.values(), key=lambda s: s.rank)[:beam]
        if not frontier:
            return None
    best = frontier[0]
    offsets = {i: best.sites[owner] for i, owner in owners.items()}
    offsets.setdefault(-1, 0)
    return Schedule(offsets, best.replay, best.edges)


def bind(schedule: Schedule, aliases: dict[int, int], ends: dict[int, int],
         counts: dict[int, int], writes: dict[int, int]) -> list[dict] | None:
    """Reserve the full union before re-placing scratch and checking all live ranges."""
    records = []
    offsets = schedule.offsets
    for edge in schedule.edges:
        a, b = edge.source, edge.reader
        tail = schedule.replay.get(b, 0)
        if (ends[a] != b or offsets[b] + edge.distance(tail) > offsets[a]
                or tail < 0 or 4 * tail > edge.channels * 3 or aliases[b] != b):
            return None
        if edge.kind == "redirect":
            if offsets[b] != offsets[a] or counts[b] > counts[aliases[a]]:
                return None
            writes[b] += counts[aliases[a]]
        ends[a] = b - 1
        if last_reads(aliases, ends)[aliases[a]] >= b:
            return None
        # The old bytes are still read at b. Reserve through the input end,
        # even if there is a gap. No third tensor or scratch may claim it.
        union = max(writes.get(b, counts[b]), offsets[a] + counts[aliases[a]] - offsets[b])
        writes[b] = union
        records.append({
            "source": a, "reader": b, "kind": edge.kind, "prefix_bytes": 4 * edge.distance(tail),
            **({"band_rows": edge.rows, "suffix": tail} if edge.rows else {}),
            **({"dot_offset_bytes": 4 * counts[aliases[a]]} if edge.kind == "redirect" else {}),
            "base_bytes": 4 * offsets[b], "input_bytes": 4 * offsets[a], "union_bytes": 4 * union,
        })
    return records
