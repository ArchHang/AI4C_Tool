"""Schedule channel-separable work without retaining the full expansion."""

from __future__ import annotations

import collections
from dataclasses import dataclass

from . import lite_graph
from .errors import ConversionError


@dataclass(frozen=True, slots=True)
class Step:
    """A producer with an optional single-consumer channel operation."""

    node: lite_graph.Node
    depth: lite_graph.Node | None = None

    @property
    def output(self) -> lite_graph.Tensor:
        """Return the only output that outlives the step."""
        return (self.depth or self.node).output


@dataclass(frozen=True, slots=True)
class Schedule:
    """Offsets in one caller-owned byte arena, independent of physical addresses."""

    steps: list[Step]
    offsets: dict[int, int]
    scratch: list[int]
    groups: list[int]
    peak: int


def stride(count: int) -> int:
    """Round a byte extent to an integral number of DSP words."""
    return (count + 3) & ~3


def plane_shape(node: lite_graph.Node) -> tuple[int, int]:
    """Allow a final four-byte read from each padded kernel row."""
    src, dst = node.inputs[0], node.output
    conv = node.conv
    assert conv is not None
    rows = max(src.h + conv.top, (dst.h - 1) * conv.stride + conv.kernel)
    width = max(src.w + conv.left, (dst.w - 1) * conv.stride + stride(conv.kernel))
    return rows, stride(width)


def schedule(
    nodes: list[lite_graph.Node], stream: bool = True, budget: int | None = None
) -> Schedule:
    """Retire an input only after its last consumer, including residual branches.

    The full-plane control uses the same address allocator, padding and kernels.
    Only the number of intermediate channels resident together changes.
    """
    steps = _pairs(nodes)
    initial, target = _place(steps, stream, budget)
    if stream and target < initial.peak and (budget is None or initial.peak <= budget):
        # Limit extra input gathers to one split of a full group. Reuse any
        # room below the new peak for the other groups. Never increase RAM.
        compact, _ = _place(steps, stream, target)
        if compact.peak < initial.peak:
            return compact
    return initial


def _place(steps: list[Step], stream: bool, budget: int | None) -> tuple[Schedule, int]:
    """Place long-lived tensors first and price a smaller plane group at each step."""
    external = steps[0].node.inputs[0].key
    end = {step.output.key: i for i, step in enumerate(steps)}
    for index, step in enumerate(steps):
        for src in step.node.inputs:
            end[src.key] = index

    offsets: dict[int, int] = {}
    scratch: list[int] = []
    groups: list[int] = []
    peak = target = 0
    live: dict[int, tuple[int, int]] = {}
    for index, step in enumerate(steps):
        live = {k: slot for k, slot in live.items() if end[k] >= index}
        if any(t.key != external and t.key not in live for t in step.node.inputs):
            raise ConversionError("Inconsistent streaming lifetime")

        dst = step.output
        location = _gap(live, stride(dst.size))
        offsets[dst.key] = location
        live[dst.key] = (location, location + stride(dst.size))
        room = _largest_gap(live, budget) if budget is not None else None
        count, needed = _storage(step, stream, room)
        start = _gap(live, needed)
        peak = max(peak, start + needed, live[dst.key][1])
        # Scratch dies before the next step. Its size cannot affect the
        # locations of live tensors, even when there are residual branches.
        reduced = needed
        if stream and step.depth is not None and count > 1:
            rows, width = plane_shape(step.depth)
            reduced -= (count // 2) * rows * width
        target = max(target, _gap(live, reduced) + reduced, live[dst.key][1])
        scratch.append(start)
        groups.append(count)

    if peak > lite_graph.MAX_FILE_BYTES:
        raise ConversionError("Streaming workspace exceeds 32 MiB")
    return Schedule(steps, offsets, scratch, groups, peak), target


def _pairs(nodes: list[lite_graph.Node]) -> list[Step]:
    users = collections.Counter(src.key for node in nodes for src in node.inputs)
    steps = []
    i = 0
    while i < len(nodes):
        node = nodes[i]
        follow = nodes[i + 1] if i + 1 < len(nodes) else None
        if (
            node.op == "conv"
            and follow is not None
            and follow.op == "depth"
            and follow.inputs[0] == node.output
            and users[node.output.key] == 1
        ):
            steps.append(Step(node, follow))
            i += 2
        else:
            steps.append(Step(node))
            i += 1
    return steps


def _gap(live: dict[int, tuple[int, int]], size: int) -> int:
    start = 0
    for low, high in sorted(live.values()):
        if start + size <= low:
            break
        start = high
    return start


def _largest_gap(live: dict[int, tuple[int, int]], budget: int) -> int:
    largest = start = 0
    for low, high in sorted(live.values()):
        largest = max(largest, min(low, budget) - start)
        start = high
    return max(largest, budget - start)


def _storage(step: Step, stream: bool, room: int | None) -> tuple[int, int]:
    node = step.node
    if node.op == "depth":
        rows, width = plane_shape(node)
        return 1, rows * width
    if node.conv is None or node.op == "dense":
        return 0, 0

    # Four columns, each expanded into halfwords. The byte tail stages a
    # single im2col window when the input is not already a contiguous vector.
    terms = stride(node.conv.kernel * node.conv.height * node.inputs[0].c)
    panel = 9 * terms
    channels = node.output.c
    if step.depth is None:
        if stream and node.conv.kernel == 1:
            channels = min(channels, max(1, 8192 // (terms + 12)))
        return channels, panel

    rows, width = plane_shape(step.depth)
    plane = rows * width
    # Keep small filters together; a spatial input gather should be paid once.
    if stream and node.conv.kernel == 1:
        channels = min(channels, max(1, 8192 // max(plane, terms + 12)))
    if stream and room is not None:
        channels = min(channels, max(1, (room - panel) // plane))
    return channels, panel + channels * plane
