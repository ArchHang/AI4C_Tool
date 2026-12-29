"""Offline placement of per-operator scratch in gaps between live FP32 tensors."""

from bisect import bisect_left
from dataclasses import dataclass, replace

from .model_types import ConversionError


@dataclass(frozen=True)
class Scratch:
    """Inclusive interval, in graph order. All placements start on a float boundary."""

    name: str
    first: int
    last: int
    size_bytes: int
    optional: bool = False


def last_reads(aliases: dict[int, int], ends: dict[int, int]) -> dict[int, int]:
    """Last inclusive use of each allocation, including every view of it."""
    result = {}
    for index, owner in aliases.items():
        result[owner] = max(ends[index], result.get(owner, owner))
    return result


@dataclass(frozen=True)
class ArenaTrace:
    """Independent lifetime check for a concrete layout. Offsets are in 32-bit words."""

    aliases: dict
    ends: dict
    counts: dict
    writes: dict
    requests: list
    scratch: dict

    def borrow(self, offsets: dict, capacity: int, requests: list[Scratch]) -> dict[int, int]:
        """Place optional inclusive intervals in holes of a frozen layout.

        Offsets and capacity are in words. Keep all aliases, transient writes
        and mandatory scratch live through their final reader. No arena growth
        or relocation is allowed. Recheck the resulting layout independently.
        """
        if not requests or len(self.counts) > 1024:
            return {}
        spans = _tensor_spans(self.aliases, self.ends, offsets, self.counts, self.writes)
        for item in self.requests:
            key = (item.first, item.name) if item.optional else item.first
            if key in self.scratch:
                start = 4 * self.scratch[key]
                spans.append((item.first, item.last, start, start + ((item.size_bytes + 3) & ~3)))

        chosen: dict[int, int] = {}
        scratch = self.scratch.copy()
        for item in requests:
            key = (item.first, item.name)
            if (not item.optional or item.first > item.last or item.first in chosen
                    or key in scratch or item.size_bytes <= 0):
                raise ConversionError(f"Invalid optional scratch request at node {item.first}")
            start = _first_gap(spans, item)
            if start + item.size_bytes <= 4 * capacity:
                chosen[item.first] = scratch[key] = start // 4
                # A branch summary survives intervening operators. Reserve its
                # full aligned span before placing the next optional request.
                spans.append((item.first, item.last, start, start + ((item.size_bytes + 3) & ~3)))
        if chosen:
            trial = replace(self, requests=[*self.requests, *requests], scratch=scratch)
            trial.verify(offsets, capacity)
        return chosen

    def verify(self, offsets: dict, capacity: int) -> dict:
        """Sweep inclusive lifetimes, counting a shared allocation only once."""
        events = []

        def reserve(first, last, start, words, label):
            if first > last or start < 0 or words <= 0 or start + words > capacity:
                raise ConversionError(f"Invalid arena range for {label} at node {first}")
            span = (start, start + words, label)
            events.append((first, 1, span))
            events.append((last + 1, -1, span))

        for i, owner in self.aliases.items():
            if (self.aliases.get(owner) != owner or owner > i or offsets[i] != offsets[owner]
                    or self.counts[i] > self.counts[owner]):
                raise ConversionError(f"Inconsistent arena alias at node {i}")
        for owner, last in last_reads(self.aliases, self.ends).items():
            reserve(owner, last, offsets[owner], self.counts[owner], f"tensor {owner}")
        for i, words in self.writes.items():
            # INT32 producers can release their suffix after in-place requantization.
            size = self.counts[i]
            if words > size:
                reserve(i, i, offsets[i] + size, words - size, f"write {i}")
        for r in self.requests:
            key = (r.first, r.name) if r.optional else r.first
            if key in self.scratch:
                reserve(r.first, r.last, self.scratch[key], (r.size_bytes + 3) // 4,
                        f"{r.name} {r.first}")

        active = []
        live = peak = 0
        at = -1
        for step, change, span in sorted(events):
            pos = bisect_left(active, span)
            if change < 0:
                active.pop(pos)
            else:
                if ((pos and active[pos - 1][1] > span[0])
                        or (pos < len(active) and active[pos][0] < span[1])):
                    raise ConversionError(f"Arena overlap for {span[2]} at node {step}")
                active.insert(pos, span)
            live += change * (span[1] - span[0])
            if live > peak:
                peak, at = live, step
        # Reconstruct only the peak, avoiding repeated copies of a wide live set.
        residents = {v for step, change, v in events if step <= at and change > 0}
        residents.difference_update(v for step, change, v in events if step <= at and change < 0)
        largest = sorted(residents, key=lambda v: (v[0] - v[1], v[0]))[:8]
        return {"capacity_bytes": capacity * 4, "peak_live_bytes": peak * 4,
                "peak_live_index": at, "peak_buffer_count": len(residents),
                "largest_peak_buffers": [
                    {"owner": name, "offset_bytes": left * 4, "bytes": (right - left) * 4}
                    for left, right, name in largest
                ]}


def place_at_live_peak(aliases: dict[int, int], ends: dict[int, int], counts: dict[int, int],
                       writes: dict[int, int], capacity: int) -> tuple[dict[int, int], int] | None:
    """Try to attain the live-volume bound by alternating ends of the arena.

    All sizes are words. Each producer owns its full write span at birth, then
    retains only the encoded prefix until the final read of any alias. Failure
    to place a tensor in this order says nothing about other feasible orders.
    """
    if not writes or any(aliases.get(i) != i for i in writes):
        return None

    last = last_reads(aliases, ends)
    if not 3 <= len(last) <= 512:
        return None

    # Compute the bound for tensor storage only. Scratch is placed separately.
    # Release at last + 1 so reads and writes in one operator cannot overlap.
    releases = {}
    retained = 0
    bound = 0
    for i in range(min(last), max(last) + 1):
        retained -= releases.pop(i, 0)
        if i not in last:
            continue
        bound = max(bound, retained + writes.get(i, counts[i]))
        if bound >= capacity:
            return None
        retained += counts[i]
        end = last[i] + 1
        releases[end] = releases.get(end, 0) + counts[i]

    # An interval placed at the low end can leave a hole too small for the
    # next wide write. Try both orientations, never splitting a tensor.
    for start_high in (True, False):
        high = start_high
        placed = {}
        active = {}
        for i in sorted(last):
            active = {j: x for j, x in active.items() if last[j] >= i}
            width = writes.get(i, counts[i])
            left = 0
            candidate = None
            for j, start in sorted(active.items(), key=lambda pair: pair[1]):
                if left + width <= start:
                    candidate = start - width if high else left
                    if not high:
                        break
                left = start + counts[j]
            else:
                if left + width <= bound:
                    candidate = bound - width if high else left

            if candidate is None:
                break
            placed[i] = active[i] = candidate
            high = not high
        else:
            offsets = {i: placed[owner] for i, owner in aliases.items()}
            offsets.setdefault(-1, 0)
            return offsets, bound

    return None


def _first_gap(spans, request):
    conflicts = sorted(
        (begin, end) for first, last, begin, end in spans
        if first <= request.last and request.first <= last
    )
    offset = 0
    for begin, end in conflicts:
        if offset + request.size_bytes <= begin:
            break
        offset = max(offset, end)
    return offset


def _tensor_spans(aliases, ends, offsets, counts, writes):
    """Byte intervals of live tensors and the wide producer writes."""
    spans = [
        (i, last, offsets[i] * 4, (offsets[i] + counts[i]) * 4)
        for i, last in last_reads(aliases, ends).items()
    ]
    for i, words in (writes or {}).items():
        spans.append((i, i, offsets[i] * 4, (offsets[i] + words) * 4))
    return spans


def place_scratch(members, requests, aliases, ends, offsets, counts, *, writes=None,
                  keep_packed=frozenset()):
    """Place scratch buffers in dead tensor storage, with optional strip reservations.

    Keep each original array as a fallback. A scratch buffer can outlive the
    first kernel when multiple branches share a quantized input. The float
    placements never move. Reserved regions include the final fused output.
    """
    if not requests or len(counts) > 1024:
        return members, {}

    spans = _tensor_spans(aliases, ends, offsets, counts, writes)
    fields = list(members)
    capacity = fields[0][2] * 4
    placements = {}
    for ctype, name, count in members[1:]:
        group = [r for r in requests if r.name == name]
        if not group:
            continue
        candidate = capacity
        pending = {}
        for r in group:
            start = _first_gap(spans, r)
            end = (start + r.size_bytes + 3) & ~3
            candidate = max(candidate, end)
            pending[r.first] = (start, end)
        # Each group is a single existing array with disjoint uses.
        original = count * (4 if ctype == "float" else 1)
        if candidate - capacity >= original:
            continue
        capacity = candidate
        fields.remove((ctype, name, count))
        for r in group:
            start, end = pending[r.first]
            spans.append((r.first, r.last, start, end))
            placements[r.first] = start // 4
    # Optional kernels may borrow a gap but must never displace a mandatory
    # input, an INT32 write, a live alias or an earlier scratch placement.
    for request in requests:
        if not request.optional:
            continue
        key = (request.first, request.name)
        if key in placements:
            continue
        start = _first_gap(spans, request)
        end = (start + request.size_bytes + 3) & ~3
        # A relocation trial may reserve the same packed kernels as the
        # unfragmented plan. The caller checks its total aligned footprint.
        if end <= capacity or (request.name == "packed" and request.first in keep_packed):
            capacity = max(capacity, end)
            spans.append((request.first, request.last, start, end))
            placements[key] = start // 4
    fields[0] = ("float", "arena", capacity // 4)
    return fields, placements
