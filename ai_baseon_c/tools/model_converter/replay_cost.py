"""Choose additional replay only after the full-graph allocation has succeeded."""

from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING

from . import graph_q28
from .replay_profile import Profile

if TYPE_CHECKING:
    from .graph_resources import GraphLayout
    from .model_types import ModelSpec


def _inspect(spec: ModelSpec, layout: GraphLayout, index: int, profile: Profile, *,
             occupied: bool = False) -> dict:
    """A second input read must survive every write, even under a forward handoff."""
    plan = layout.plan
    edge = plan.q28[index]
    nodes = spec.metadata["nodes"]
    node = nodes[index]
    if (node["op"] != "conv2d" or index not in plan.channel_offsets
            or edge.activation != "relu" or edge.pool is not None
            or index in plan.channel_links or index in plan.resize_convs
            or index in plan.compact_sums or index in plan.packed or index in plan.pack_offsets
            or index in plan.post_gates or index in plan.plane_outputs
            or index in (plan.unsigned_head, plan.direct_pool)
            or (plan.recompute.get(index, 0) and not occupied) or plan.channel_tiles):
        return {"decision": "preserve", "reason": "different_kernel"}

    batch, channels, height, width = node["shape"]
    source = node["inputs"][0]
    attrs = node["attrs"]
    stride = attrs["stride"][0]
    if (batch != 1 or channels < 2 or attrs["groups"] != channels
            or tuple(spec.arrays[node["params"]["weight"]].shape) != (channels, 1, 3, 3)
            or stride not in (1, 2) or tuple(attrs["stride"]) != (stride, stride)
            or tuple(attrs["padding"]) != (1, 1) or tuple(attrs.get("dilation", (1, 1))) != (1, 1)
            or source not in layout.offsets or source < 0 or index not in layout.offsets
            or nodes[source]["shape"][1] != channels):
        return {"decision": "preserve", "reason": "different_geometry"}

    # Within a node, the allocator can deliberately overlap a consumed input
    # with saved sums. For full replay no sums are stored. Only the final
    # one-byte output may be written, and its entire range must be disjoint.
    inputs, outputs = prod(nodes[source]["shape"]), prod(node["shape"])
    start, end = 4 * layout.offsets[source], 4 * layout.offsets[index]
    if start < end + outputs and end < start + inputs:
        return {"decision": "preserve", "reason": "live_input_overlap"}
    footprint = inputs + 4 * outputs
    if min(height, width) < 12 or max(height, width) > 56 or footprint > 376320:
        return {"decision": "preserve", "reason": "outside_probe_range"}
    return profile.predict(stride, footprint, outputs)


def _suffix_policy(spec: ModelSpec, layout: GraphLayout, i: int, backend: str,
                   positive: set[int]) -> str | None:
    """Only consider the part that would otherwise be calculated twice.

    The allocator has finished. Prove disjoint reads and writes again using
    its final offsets, including the full width of the stored prefix.
    """
    plan = layout.plan
    nodes = spec.metadata["nodes"]
    node = nodes[i]
    if (node["op"] != "conv2d" or i not in plan.q28 or i in plan.channel_links
            or i in plan.channel_offsets or i in plan.per_channel or i in plan.private_replay
            or i in plan.plane_outputs or i in plan.resize_convs or i in plan.post_gates
            or i in plan.packed or i in plan.pack_offsets or i == plan.direct_pool
            or node["params"]["weight"] in plan.indexed_cols):
        return None

    src = node["inputs"][0]
    attrs = node["attrs"]
    if (src < 0 or src not in layout.offsets or i not in layout.offsets
            or node["shape"][0] != 1 or attrs["groups"] != 1
            or tuple(attrs["stride"]) != (1, 1)
            or tuple(attrs.get("dilation", (1, 1))) != (1, 1)):
        return None

    edge = plan.q28[i]
    layer = graph_q28.projection(spec, plan, i)
    replay = plan.recompute[i]
    start, dest = 4 * layout.offsets[src], 4 * layout.offsets[i]
    end = dest + 4 * layer.write_words(replay)
    if start < end and dest < start + prod(nodes[src]["shape"]):
        return None

    weights = spec.arrays[node["params"]["weight"]]
    inputs = weights.shape[1]
    kernel = tuple(weights.shape[2:])
    padding = tuple(attrs["padding"])
    relu = edge.activation == "relu" and src in positive
    if kernel == (3, 3) and padding == (1, 1) and relu and edge.pool is not None:
        rows = graph_q28.adaptive_rows(spec, plan, i)
        # Only charge the minimum discarded rows, even if every plane shrinks.
        if (rows and 8 <= inputs <= 24 and 32 <= layer.plane <= 256
                and layer.channels - rows["max_retained"] >= 4):
            return "positive_window"
        return None

    if (kernel != (1, 1) or padding != (0, 0) or edge.pool is not None
            or edge.activation not in ("relu", "identity") or i in plan.compact_sums
            or not 16 <= inputs <= 96 or not 64 <= layer.plane <= 1024
            or not 3 <= replay < layer.channels or layer.channels > 64
            or layer.plane != prod(nodes[src]["shape"][2:])
            or 4 * (layer.channels - replay) < layer.channels + 3):
        return None

    # On A35 the second pass misses the vector dot path. Recover it regardless
    # of the peak. On M7 charge a scan only for large, shared-scale ReLU planes.
    if backend == "predict":
        return "predict"
    if backend in ("aarch64_neon", "auto_repack"):
        return "repack"
    # Reusing an arbitrary byte offset on M7 may split word stores. Keep
    # unaligned planes on the former direct encoding path.
    if relu and layer.plane >= 256 and layer.plane % 4 == 0 and inputs <= 48:
        return "plane_bound"
    return None


def _schedule_suffix(spec: ModelSpec, layout: GraphLayout, profile: Profile) -> GraphLayout:
    """Select certificates using the graph and the profile, without examples."""
    # Unstable captures cannot identify the memory behavior of the device.
    if any(a.uncertainty > 0.10 * a.retain for a in profile.anchors):
        return layout
    return _choose_suffix(spec, layout, profile.backend)


def range_schedule(spec: ModelSpec, layout: GraphLayout, policy: str, target: str) -> GraphLayout:
    """Apply explicit range policies without inventing a measured device profile."""
    from .graph_specialization import arm_paths

    plan = layout.plan
    if (not plan.recompute or layout.continuation or plan.retention or plan.recurrent
            or plan.scales or plan.unsigned_head is not None or plan.direct_pool is not None):
        return layout
    if policy == "full":
        if not arm_paths(target)[1]:
            return layout
        return _choose_suffix(spec, layout, "auto_repack")
    return _choose_suffix(spec, layout, policy)


def _choose_suffix(spec: ModelSpec, layout: GraphLayout, strategy: str) -> GraphLayout:
    plan = layout.plan
    if plan.channel_tiles:
        return layout
    positive = {plan.dynamic_units[i].end for i, edge in plan.q28.items()
                if edge.activation == "relu" and i not in plan.post_gates
                and i not in plan.plane_outputs and i in plan.dynamic_units}
    choices = {}
    for i in sorted(plan.recompute):
        mode = _suffix_policy(spec, layout, i, strategy, positive)
        if mode and (strategy not in ("auto_repack", "predict") or mode in ("predict", "repack")):
            choices[i] = "auto_repack" if strategy == "auto_repack" else mode
    if not choices:
        return layout

    updated = replace(plan, suffix_replay=choices)
    locations = dict(layout.locations)
    buffers = graph_q28.dynamic_buffers(spec, updated)
    if "replay_cost" in locations:
        metadata = dict(locations["replay_cost"], suffix_layers=sorted(choices))
        metadata["layers"] = dict(metadata["layers"])
        for i, mode in choices.items():
            name = spec.metadata["nodes"][i]["name"]
            metadata["layers"][name] = dict(decision=mode, max_replay=buffers[name]["recomputed_channels"])
        locations["replay_cost"] = metadata
    extra = sum(row["extra_macs"] for row in buffers.values())
    planning = dict(locations["q28"].get("planning", {}), replay_accounting="upper_bound",
                    extra_macs=extra)
    locations["q28"] = dict(locations["q28"], dynamic_buffers=buffers, planning=planning)
    return replace(layout, plan=updated, locations=locations)


def specialize(spec: ModelSpec, layout: GraphLayout, profile: Profile) -> GraphLayout:
    """Specialize only a layer that the existing budget or device already made replay.

    Recheck disjointness after relocation. No profiling record can waive the
    geometry, sign or lifetime checks. An unconstrained A35 keeps its full sums.
    """
    plan = layout.plan
    if (not plan.recompute or profile.version != 2 or layout.continuation
            or profile.backend not in ("m7_dsp", "aarch64_neon")
            or plan.retention or plan.recurrent or plan.scales or plan.unsigned_head is not None):
        return layout
    nodes = spec.metadata["nodes"]
    selected = {}
    for source, reader in plan.channel_links.items():
        if (reader not in plan.recompute or source not in plan.q28 or reader not in plan.q28
                or plan.q28[source].activation != "relu"
                or source in plan.post_gates or source in plan.plane_outputs
                or plan.dynamic_units[source].end != nodes[reader]["inputs"][0]):
            continue
        node = nodes[reader]
        if _inspect(spec, layout, reader, profile, occupied=True)["decision"] == "preserve":
            continue
        _, channels, height, width = node["shape"]
        if (max(height, width) > 32 or not 16 <= channels <= 64
                or tuple(node["attrs"]["stride"]) != (1, 1)
                or nodes[node["inputs"][0]]["shape"] != node["shape"]):
            continue
        # M7 only replaces the isolated two-pass implementation. A35 needs
        # substantial replay pressure for the extra bound scan to pay off.
        if profile.backend == "m7_dsp" and reader not in plan.private_replay:
            continue
        if 2 * plan.recompute[reader] >= channels:
            selected[reader] = channels
    if not selected:
        return _schedule_suffix(spec, layout, profile)

    peak = frozenset(selected)
    updated = replace(plan, recompute={**plan.recompute, **selected},
                      private_replay=plan.private_replay | peak, peak_replay=peak)
    locations = dict(layout.locations)
    tables = {nodes[i]["params"]["weight"] for i in peak}
    metadata = dict(locations["replay_cost"], private_layers=sorted(updated.private_replay),
                    peak_layers=sorted(peak),
                    peak_pack_rows=2 if profile.backend == "aarch64_neon" else 1,
                    bound_table_bytes=sum(4 * spec.arrays[key].shape[0] for key in tables))
    metadata["layers"] = {key: dict(value) for key, value in metadata["layers"].items()}
    for i in peak:
        metadata["layers"][nodes[i]["name"]] = dict(
            decision="peak_replay", prior_replay_channels=plan.recompute[i],
            reason="disjoint_relu_depthwise", probe=metadata["layers"][nodes[i]["name"]])
    locations["replay_cost"] = metadata
    buffers = graph_q28.dynamic_buffers(spec, updated)
    extra = sum(entry["extra_macs"] for entry in buffers.values())
    previous = locations["q28"].get("planning", {})
    planning = dict(previous, extra_macs=extra, optimal_for_fixed_allocator=False,
                    replay_accounting="upper_bound")
    locations["q28"] = dict(locations["q28"], dynamic_buffers=buffers, planning=planning)
    return _schedule_suffix(spec, replace(layout, plan=updated, locations=locations), profile)


def select(spec: ModelSpec, layout: GraphLayout, profile: Profile) -> GraphLayout:
    """Preserve all arena offsets, previous partial schedules and RAM upper bounds."""
    plan = layout.plan
    nodes = spec.metadata["nodes"]
    decisions = {i: _inspect(spec, layout, i, profile)
                 for i in sorted(plan.channel_links.values()) if i in plan.q28}
    # A locally fast layer may be immaterial at network scale. This index
    # weights the conservative fraction by output volume, not by wall time.
    volume = sum(prod(nodes[i]["shape"]) for i in plan.q28)
    benefit = sum(prod(nodes[i]["shape"]) * row["conservative_fraction"]
                  for i, row in decisions.items() if row["decision"] == "replay")
    relevance = benefit / max(1, volume)
    if relevance < 0.01:
        for row in decisions.values():
            if row["decision"] == "replay":
                row.update(decision="retain", reason="low_graph_share")
    chosen = {i: int(nodes[i]["shape"][1]) for i, row in decisions.items()
              if row["decision"] == "replay"}
    metadata: dict = {"profile_sha256": profile.digest, "backend": profile.backend, "version": 2,
                      "record_version": profile.version,
                      "volume_weighted_gain": round(relevance, 6),
                      "layers": {nodes[i]["name"]: row for i, row in decisions.items()}}
    locations: dict = dict(layout.locations, replay_cost=metadata)
    if not chosen:
        return replace(layout, locations=locations)

    # A newly enabled generic second pass can enlarge every unrelated loop.
    # Isolate it if other projections share the former single-pass kernel.
    private = frozenset(chosen) if not plan.recompute and len(plan.q28) > 2 else frozenset()
    metadata["private_layers"] = sorted(private)
    updated = replace(plan, recompute={**plan.recompute, **chosen}, private_replay=private)
    locations.update(graph_q28.describe(spec, updated))
    report = locations["q28"]
    previous = layout.locations["q28"].get("planning", {})
    extra = sum(item["extra_macs"] for item in report["dynamic_buffers"].values())
    report["planning"] = dict(previous, extra_macs=extra, optimal_for_fixed_allocator=False,
                              previous_layout_macs=previous.get("extra_macs", 0))
    if "forward_overwrites" in locations:
        locations["forward_overwrites"] = [
            dict(item, kind="disjoint_replay", suffix=chosen[item["reader"]])
            if item["reader"] in chosen else item for item in locations["forward_overwrites"]
        ]
    return replace(layout, plan=updated, locations=locations)
