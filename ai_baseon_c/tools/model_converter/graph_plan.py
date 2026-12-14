"""Static graph optimizations shared by resource estimation and C code generation."""

from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from math import prod

from .quantization import INT8, INT16, QuantizationFormat
from .schema import ConversionError, can_keep_depthwise_fp32, depthwise_indices


CONVOLUTIONS = {"conv1d", "conv2d"}
AFFINE = CONVOLUTIONS | {"linear"}
VIEWS = {"identity", "flatten", "reshape"}
FUSED_ACTIVATIONS = {"relu", "relu6", "hardswish", "hardsigmoid"}


@dataclass(frozen=True)
class GraphPlan:
    floating: frozenset
    per_channel: frozenset
    direct_input: bool
    fused: dict
    deferred: frozenset
    reused: dict
    peaks: dict
    numeric: QuantizationFormat = INT8
    scratch: dict = field(default_factory=dict)
    scales: dict = field(default_factory=dict)
    q28: dict = field(default_factory=dict)
    recompute: frozenset = frozenset()
    q28_skips: dict = field(default_factory=dict)
    integer_units: dict = field(default_factory=dict)

    @cached_property
    def merged_sums(self):
        return {unit.readers[0]: i for i, unit in self.integer_units.items()
                if unit.skip is not None}

    @cached_property
    def encoded_inputs(self):
        if self.integer_units:
            return {j: i for i, unit in self.integer_units.items() for j in unit.readers}
        return {edge.consumer: i for i, edge in self.q28.items()}

    @cached_property
    def encoded_pools(self):
        if self.integer_units:
            return frozenset(i for i, unit in self.integer_units.items() if unit.maximum)
        return frozenset(edge.pool for edge in self.q28.values() if edge.pool is not None)

    @cached_property
    def fused_max_pools(self):
        """Static MaxPool nodes whose producer writes the reduced codes."""
        if not self.scales:
            return {}
        return {edge.pool: i for i, edge in self.q28.items() if edge.pool is not None}

    @cached_property
    def encoded_tail(self):
        if self.integer_units:
            return frozenset(j for i, unit in self.integer_units.items()
                             for j in range(i + 1, unit.end + 1))
        return frozenset(j for i, edge in self.q28.items()
                         for j in range(i + 1, edge.consumer) if j != edge.pool)

    def buffer(self, index, name="codes"):
        """Return a typed pointer, keeping shared codes alive through their last consumer."""
        offset = self.scratch.get(self.reused.get(index, index))
        if offset is None:
            return f"workspace->{name}"
        address = f"(workspace->arena + {offset}u)"
        if name == "recurrent":
            return address
        return f"((int8_t *)(void *){address})"

    @cached_property
    def consumers_with_scale(self):
        return frozenset(self.peaks.values())

    @cached_property
    def shared_producers(self):
        return frozenset(self.reused.values())

    def describe(self, nodes):
        def names(indices):
            return [nodes[i]["name"] for i in indices]

        return {
            "direct_input": self.direct_input,
            "conv_epilogues": [names([i, *tail]) for i, tail in self.fused.items()
                               if i not in self.deferred],
            "contiguous_post_passes": [names([i, *tail]) for i, tail in self.fused.items()
                                       if i in self.deferred],
            "shared_input_codes": [names([first, i]) for i, first in self.reused.items()],
            "producer_scales": [names([i, consumer]) for i, consumer in self.peaks.items()],
        }


def _fusions(spec, nodes, uses):
    """Fuse only a private contiguous chain. A branch may still read its final result."""
    chains, deferred = {}, set()
    for i, node in enumerate(nodes):
        if node["op"] not in CONVOLUTIONS:
            continue
        end = i
        for allowed in ({"batchnorm"}, FUSED_ACTIVATIONS):
            if end + 1 >= len(nodes) or uses[end] != 1:
                break
            nxt = nodes[end + 1]
            if (nxt["op"] in allowed and nxt["inputs"] == [end]
                    and nxt["shape"] == node["shape"]):
                end += 1
        if end != i:
            # Narrow pointwise filters have little arithmetic per output.
            # Keep the inner dot-product loop branch-free on long planes.
            shape = spec.arrays[node["params"]["weight"]].shape
            if shape[1] <= 8 and prod(shape[2:]) == 1 and prod(node["shape"][2:]) >= 16:
                if end == i + 1:
                    continue
                deferred.add(i)
            chains[i] = tuple(range(i + 1, end + 1))
    return chains, frozenset(deferred)


def make_plan(spec, precision, fp32_depthwise=False, depthwise_per_channel=False):
    """Separate numeric choices from always-safe scheduling decisions."""
    numeric = INT16 if precision == "int16" else INT8
    nodes = spec.metadata["nodes"]
    uses = Counter()
    for index, node in enumerate(nodes):
        sources = node["inputs"]
        if not sources or any(type(i) is not int or i < -1 or i >= index for i in sources):
            raise ConversionError(f"Graph node {index} needs previously computed inputs")
        uses.update(sources)
    uses[spec.metadata["output"]] += 1
    if type(fp32_depthwise) is not bool or type(depthwise_per_channel) is not bool:
        raise ConversionError("fp32_depthwise and depthwise_per_channel must be boolean")
    if fp32_depthwise and depthwise_per_channel:
        raise ConversionError("fp32_depthwise and depthwise_per_channel are mutually exclusive")
    selected = depthwise_indices(spec) if fp32_depthwise or depthwise_per_channel else frozenset()
    if (fp32_depthwise or depthwise_per_channel) and (precision == "fp32" or not selected):
        option = "fp32_depthwise" if fp32_depthwise else "depthwise_per_channel"
        raise ConversionError(f"{option} requires a quantized graph with depthwise convolutions")
    if fp32_depthwise and not can_keep_depthwise_fp32(spec, selected, precision):
        raise ConversionError("保留深度卷积后没有可量化算子，请选择 FP32 或关闭深度卷积保护。")
    floating = selected if fp32_depthwise else frozenset()
    per_channel = selected if depthwise_per_channel else frozenset()

    fused, deferred = _fusions(spec, nodes, uses)
    direct = bool(nodes and nodes[0]["op"] in AFFINE and uses[-1] == 1
                  and 0 not in floating and 0 not in per_channel)
    # Only views preserve the exact physical values. A fresh write to codes
    # invalidates the previous owner, even if its source remains live in the arena.
    roots = {-1: -1}
    cached = None
    reused, peaks = {}, {}
    last_written = -1
    if precision != "fp32":
        for index, node in enumerate(nodes):
            source = node["inputs"][0]
            if node["op"] in VIEWS:
                roots[index] = roots[source]
                continue
            roots[index] = index
            previous, last_written = last_written, index
            if numeric == INT16 and node["op"] in ("rnn", "lstm"):
                # Recurrent projections borrow the same int16_t array as convolutions.
                cached = None
            if node["op"] not in AFFINE or index in floating:
                continue
            if index in per_channel:
                cached = None
                continue
            root = roots[source]
            if cached and cached[0] == root:
                reused[index] = cached[1]
                continue
            cached = root, index
            # Reuse the finite check as the maximum scan when the next
            # operation consumes this result. A view only changes its shape.
            if root >= 0 and root == previous:
                peaks[root] = index
    return GraphPlan(floating, per_channel, direct, fused, deferred, reused, peaks, numeric=numeric)


def compact_intervals(offsets, aliases, ends, counts, capacity):
    """Try placing larger live ranges first. Keep the original plan on ties.

    An in-place chain occupies one span up to its last read. Inclusive end
    points prevent an output from overwriting an operand during a kernel.
    """
    spans = {}
    for index, owner in aliases.items():
        spans[owner] = max(ends[index], spans.get(owner, owner))
    # Bound conversion overhead for exceptionally deep graphs.
    if len(spans) > 512 or len(spans) < 3:
        return offsets, capacity
    placed = {}
    peak = 0
    for start in sorted(spans, key=lambda i: (-counts[i], i)):
        conflicts = sorted((offset, counts[j]) for j, offset in placed.items()
                           if j <= spans[start] and start <= spans[j])
        at = 0
        for offset, size in conflicts:
            if at + counts[start] <= offset:
                break
            at = max(at, offset + size)
        peak = max(peak, at + counts[start])
        if peak >= capacity:
            return offsets, capacity
        placed[start] = at
    compact = {i: placed[owner] for i, owner in aliases.items()}
    if -1 not in compact:
        compact[-1] = 0
    return compact, peak
