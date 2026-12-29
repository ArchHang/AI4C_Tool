"""Static graph optimizations shared by resource estimation and C code generation."""

from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from math import prod
from typing import Protocol

from . import graph_stream
from .graph_ops import AFFINE, CONVOLUTIONS, FUSED_ACTIVATIONS, VIEWS, tensor_shape
from .model_types import RECURRENT_CELLS, depthwise_default
from .quantization import INT8, INT16, QuantizationFormat
from .schema import ConversionError, can_keep_depthwise_fp32, depthwise_indices


@dataclass(frozen=True)
class Band:
    """The live prefix holds previous pools, followed by one convolution block."""

    pool: int
    channels: int
    input_plane: int
    output_plane: int
    weights: int
    width: int

    @property
    def words(self) -> int:
        live = self.channels * self.output_plane
        return live + self.width * (self.input_plane - self.output_plane)


@dataclass(frozen=True)
class ChannelPair:
    """Consumer node and the verified subrange of the producer's workspace."""

    reader: int
    tile_word: int
    tile_bytes: int
    # Compacted pairs have no space for two independent full-size operators.
    stride_two: bool = False
    split_after: int = 0
    # Row limit for the packed suffix, and private storage on the last channel.
    band_rows: int = 0
    tail_bytes: int = 0
    # Zero keeps spilled depthwise sums in INT32. Other records include a tag.
    record_bytes: int = 0
    # Final producer channels written into rows of the consumed input.
    retire_planes: int = 0
    stream_rows: int = 0
    depth_slot: int = 0
    depth_bits: int = 19
    # Records between the raw prefix and the separately allocated suffix.
    middle_records: int = 0
    # A pointwise plane feeds a stride-two depthwise window before reuse.
    downsample: bool = False

    @property
    def compact(self) -> bool:
        """The physical layout requires this pair even with SIMD disabled."""
        return self.stride_two or self.downsample or self.split_after > 0


class StageObserver(Protocol):
    """Optional host-only hooks for materialized layers and final calibrated scales."""

    def __call__(self, nodes, plan, offsets, index, final, quantized, encoded) -> tuple[str, str]: ...

    def record_scale(self, index, step) -> None: ...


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
    # -1 means a branched input or no private consumer, never node zero.
    input_consumer: int = -1
    direct_planes: int = 0
    sequence_input: bool = False
    state_only: bool = False
    recurrent: dict = field(default_factory=dict)
    gate_owner: int | None = None
    # Private dense inputs use one aligned halfword row and a tensor-wide scale.
    dense_rows: dict[int, tuple[int, int]] = field(default_factory=dict)
    scratch: dict = field(default_factory=dict)
    packed: dict = field(default_factory=dict)
    static_strips: dict = field(default_factory=dict)
    scales: dict = field(default_factory=dict)
    q28: dict = field(default_factory=dict)
    # Projection index -> number of trailing output channels to recompute.
    recompute: dict[int, int] = field(default_factory=dict)
    # Data-free cost pass can isolate replay from a shared single-pass kernel.
    private_replay: frozenset[int] = frozenset()
    # Full-plane output scratch and a proven stop for the range pass.
    peak_replay: frozenset[int] = frozenset()
    # Per-layer policy for the discarded suffix of a partially retained convolution.
    suffix_replay: dict[int, str] = field(default_factory=dict)
    # Input columns retained per four output rows of a pointwise projection.
    indexed_cols: dict[str, int] = field(default_factory=dict)
    # Per-matrix byte count for the verified bitmap stream.
    sparse_fc: dict[str, int] = field(default_factory=dict)
    # Projection index -> inclusive magnitude bound before bias and rescaling.
    compact_sums: dict[int, int] = field(default_factory=dict)
    # The converter verifies each transient allocation against all live reads.
    retention: dict[int, dict] = field(default_factory=dict)
    sum_encoder: tuple[str, float, int] | None = None
    m7_sum_schedule: bool = False
    # Final byte offset and donor for each post-replay gate, rebuilt after placement.
    allow_post_gates: bool = False
    allow_row_bands: bool = False
    post_gates: dict[int, tuple[int, str]] = field(default_factory=dict)
    # One private pool can receive bytes directly after the final input read.
    direct_pool: int | None = None
    # Final codes replace the last input only after all projection sums exist.
    # Each value is the distance to the independent sum region, in arena words.
    pack_offsets: dict[int, int] = field(default_factory=dict)
    q28_skips: dict = field(default_factory=dict)
    integer_units: dict = field(default_factory=dict)
    # Floating post-processing with a directly encoded, channel-scaled output.
    plane_outputs: dict[int, int] = field(default_factory=dict)
    channel_tiles: dict = field(default_factory=dict)
    dynamic_units: dict = field(default_factory=dict)
    channel_offsets: dict[int, int] = field(default_factory=dict)
    channel_capacity: int = 0
    resizes: dict = field(default_factory=dict)
    # Set only on a private host copy. Exported graphs never request probes.
    trace_inputs: frozenset[int] = frozenset()
    # Optional observer on a private host build. Deployment plans leave it unset.
    stage_observer: StageObserver | None = field(default=None, repr=False, compare=False)
    # Private ReLU producer using all 256 byte codes for the final Linear.
    unsigned_head: int | None = None
    # Private affine activation edges, keyed by the consuming pointwise convolution.
    relu_grids: dict[int, int] = field(default_factory=dict)
    # Optional, budgeted table for the single full-range ReLU reader.
    head_offset_bytes: int = 0
    # Filled only on an export copy after the final fixed-point coefficients exist.
    coefficient_bits: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Fixed, materialized convolutions eligible for a direct Arm kernel at export.
    arm_sites: dict[int, str] = field(default_factory=dict)
    # Optional workspace for private NEON gate edges, keyed by producer in arena words.
    pair_slots: dict[int, int] = field(default_factory=dict)
    # The producer and reader select the same physical representation.
    dynamic_neon: dict[str, list[int]] = field(default_factory=dict)
    # Cortex-M7 can share two adjacent input planes across two output rows.
    dynamic_dsp: tuple[int, ...] = ()
    # Backward displacement in arena words for the temporary first write.
    head_shift: int = 0
    # Optional input transposes, in arena words. Only the M7 emitter opts in.
    transpose_slots: dict[int, int] = field(default_factory=dict)
    # Producer -> arena word. A position-major panel survives through the next projection.
    m7_feeds: dict[int, int] = field(default_factory=dict)
    # Each pooled channel saves one INT32 sum until this node has measured its peak.
    allow_mean_sums: bool = False
    mean_slots: dict[int, int] = field(default_factory=dict)
    # Pool -> (broadcast reader, arena offset in words). No persistent model state.
    gate_slots: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Private channel producers whose encoding can be consumed one block at a time.
    channel_pairs: dict[int, ChannelPair] = field(default_factory=dict)
    m7_five: tuple[int, ...] = ()
    m7_transpose: bool = False
    # A larger projection may justify this kernel only after fixing all row pipelines.
    m7_extend: bool = False
    m7_stems: tuple[int, ...] = ()
    # Broadcast multiplies keyed by output node, with the small input as value.
    channel_gates: dict[int, int] = field(default_factory=dict)
    # Full-plane integer gates. Dispatch still checks the target and the live gain.
    m7_gates: tuple[int, ...] = ()
    pool_bands: dict[int, Band] = field(default_factory=dict)
    # None means disabled. An empty decision set means all nodes stayed on INT8.
    wide_activations: dict[int, str] | None = None
    # Single-consumer planes can hold their own temporary codes and step.
    silu_planes: dict[int, int] = field(default_factory=dict)
    packed_silu: dict[int, int] = field(default_factory=dict)
    silu_replay_max_macs: int = 0
    projection_panels: dict[int, int] = field(default_factory=dict)
    activation_gains: dict[int, float] = field(default_factory=dict)

    @cached_property
    def resize_convs(self):
        """Consumers that read the original low-resolution storage."""
        return {i + 1: item for i, item in self.resizes.items() if item.virtual}

    @cached_property
    def has_resize_window(self):
        return any(item.strategy == "fused_window" for item in self.resizes.values())

    @cached_property
    def channel_readers(self) -> frozenset[int]:
        """Depthwise nodes using runtime input steps, including graph inputs."""
        return self.per_channel.intersection(self.dynamic_units)

    @cached_property
    def channel_links(self) -> dict[int, int]:
        """Private dynamic producers that pass one scale per input plane."""
        return {i: unit.readers[0] for i, unit in self.dynamic_units.items()
                if len(unit.readers) == 1 and unit.readers[0] in self.per_channel}

    @cached_property
    def scale_slots(self) -> dict[int, int]:
        """Reuse a dynamic scale only once its final reader has loaded it."""
        last: list[int] = []
        slots = {}
        for index, unit in self.dynamic_units.items():
            slot = next((j for j, end in enumerate(last) if end <= index), len(last))
            if slot == len(last):
                last.append(0)
            last[slot] = max(unit.readers)
            slots[index] = slot
        return slots

    def forward_step(self, index: int) -> str:
        """Forward the dynamic scale if a fork keeps its old slot live."""
        if index not in self.dynamic_units:
            return ""
        slot = self.scale_slots[index]
        previous = self.scale_slots[self.encoded_inputs[index]]
        if slot == previous:
            return ""
        return f"workspace->q28_step[{slot}] = workspace->q28_step[{previous}];"

    @cached_property
    def merged_sums(self):
        return {unit.readers[0]: i for i, unit in self.integer_units.items()
                if unit.skip is not None}

    @cached_property
    def encoded_inputs(self):
        units = self.integer_units or self.dynamic_units
        links = {j: i for i, unit in units.items() for j in unit.readers}
        links.update((reader, i) for i, reader in self.plane_outputs.items())
        return links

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
        return frozenset(j for i, unit in self.dynamic_units.items()
                         for j in range(i + 1, unit.end + 1) if j not in self.encoded_pools)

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

    @property
    def reads_external_input(self) -> bool:
        """Only private readers can omit the floating input allocation."""
        return self.direct_input or self.sequence_input or self.direct_planes > 0

    def describe(self, nodes):
        def names(indices):
            return [nodes[i]["name"] for i in indices]

        return {
            **({"packed_silu": {nodes[i]["name"]: nodes[j]["name"]
                                for i, j in self.packed_silu.items()}}
               if self.packed_silu else {}),
            **({"silu_sum_bytes": 2, "silu_replay_max_macs": self.silu_replay_max_macs}
               if self.silu_replay_max_macs else {}),
            **({"m7_projection_offsets_bytes": {nodes[i]["name"]: 4 * slot
                                                    for i, slot in self.projection_panels.items()}}
               if self.projection_panels else {}),
            **({"silu_plane_readers": {nodes[i]["name"]: nodes[j]["name"]
                                       for i, j in self.silu_planes.items()}}
               if self.silu_planes else {}),
            **({"int16_activation_nodes": {nodes[i]["name"]: reason
                                           for i, reason in self.wide_activations.items()}}
               if self.wide_activations is not None else {}),
            **({"activation_gain_inf": {nodes[i]["name"]: value
                                        for i, value in self.activation_gains.items()}}
               if self.activation_gains else {}),
            "direct_input": self.reads_external_input,
            "direct_input_planes": self.direct_planes,
            "input_consumer": (nodes[self.input_consumer]["name"]
                               if self.reads_external_input else None),
            "sequence_input": self.sequence_input,
            "state_only": self.state_only,
            "conv_epilogues": [names([i, *tail]) for i, tail in self.fused.items()
                               if i not in self.deferred],
            "contiguous_post_passes": [names([i, *tail]) for i, tail in self.fused.items()
                                       if i in self.deferred],
            "shared_input_codes": [names([first, i]) for i, first in self.reused.items()],
            "producer_scales": [names([i, consumer]) for i, consumer in self.peaks.items()],
            **({"dense_row_buffers": {
                nodes[i]["name"]: {"rows": rows, "row_bytes": width * 2}
                for i, (rows, width) in self.dense_rows.items()
            }} if self.dense_rows else {}),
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


def _input_consumer(nodes: list, uses: Counter) -> int | None:
    """Follow private contiguous views, stopping at a branch or a value change."""
    for i, node in enumerate(nodes):
        if uses[i - 1] != 1 or node["inputs"] != [i - 1]:
            return None
        if node["op"] not in VIEWS:
            return i
    return None


def make_plan(spec, precision, fp32_depthwise=False, depthwise_per_channel=None):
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
    depthwise_per_channel = depthwise_default(spec, precision, fp32_depthwise, depthwise_per_channel)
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
    consumer = _input_consumer(nodes, uses)
    direct = (consumer is not None and nodes[consumer]["op"] in AFFINE
              and consumer not in floating and consumer not in per_channel)
    sequence = consumer is not None and nodes[consumer]["op"] in RECURRENT_CELLS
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
            if numeric == INT16 and node["op"] in RECURRENT_CELLS:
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
    # The producer of shared codes and all its readers require the complete
    # buffer. A private dense layer can consume each row before encoding the next.
    dense_rows = {}
    if numeric == INT16:
        shared = set(reused) | set(reused.values())
        for index, node in enumerate(nodes):
            if node["op"] != "linear" or index in shared:
                continue
            shape = tensor_shape(spec, node["inputs"][0])
            rows = prod(shape[:-1])
            if rows > 1:
                dense_rows[index] = (rows, shape[-1])
    return GraphPlan(floating, per_channel, direct, fused, deferred, reused, peaks,
                     numeric=numeric, input_consumer=consumer if consumer is not None else -1,
                     sequence_input=sequence,
                     state_only=sequence and graph_stream.state_only(spec), dense_rows=dense_rows)


def compact_intervals(offsets, aliases, ends, counts, capacity, *, live=None):
    """Try placing larger live ranges first. Keep the original plan on ties.

    An in-place chain occupies one span up to its last read. Inclusive end
    points prevent an output from overwriting an operand during a kernel.
    With live widths, only the later producer needs its full write span.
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
        # A write can be much wider than the live prefix. Consider forbidden
        # starting offsets, not just other buffers' addresses: a later span
        # may constrain this write more tightly than a lower-address span.
        conflicts = []
        for j, offset in placed.items():
            if j > spans[start] or start > spans[j]:
                continue
            width = live[start] if live is not None and start < j else counts[start]
            other = live[j] if live is not None and j < start else counts[j]
            conflicts.append((offset - width + 1, offset + other))
        at = 0
        for begin, end in sorted(conflicts):
            if at < begin:
                break
            at = max(at, end)
        peak = max(peak, at + counts[start])
        if peak >= capacity:
            return offsets, capacity
        placed[start] = at
    compact = {i: placed[owner] for i, owner in aliases.items()}
    if -1 not in compact:
        compact[-1] = 0
    return compact, peak
