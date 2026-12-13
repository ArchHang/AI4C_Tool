"""Offline placement of per-operator scratch in gaps between live FP32 tensors."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scratch:
    """Inclusive interval, in graph order. All placements start on a float boundary."""

    name: str
    first: int
    last: int
    size_bytes: int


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


def place_scratch(members, requests, aliases, ends, offsets, counts, *, writes=None):
    """Reuse dead tensor storage only when the whole workspace gets smaller.

    Keep each original array as a fallback. A scratch buffer can outlive the
    first kernel when multiple branches share a quantized input. The float
    placements never move. Reserved regions include the final fused output.
    """
    if not requests or len(counts) > 1024:
        return members, {}

    last_read = {}
    for index, owner in aliases.items():
        last_read[owner] = max(ends[index], last_read.get(owner, owner))
    spans = [
        (i, last, offsets[i] * 4, (offsets[i] + counts[i]) * 4)
        for i, last in last_read.items()
    ]
    # An in-place INT32 -> INT8 conversion needs the full span only at
    # its producer. A later kernel may borrow the released suffix.
    for i, words in (writes or {}).items():
        spans.append((i, i, offsets[i] * 4, (offsets[i] + words) * 4))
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
    fields[0] = ("float", "arena", capacity // 4)
    return fields, placements
