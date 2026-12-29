"""Bounded activation replay of an instrumented, host-only dynamic C graph."""

from __future__ import annotations

import sys
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
from library_sources import ARM_TARGETS

from . import host_check
from .deployment import with_layout
from .feedback_fit import ProjectionFit
from .graph_emit import emit_graph
from .graph_ops import tensor_shape
from .model_types import ConversionError
from .planning import DeploymentPlan

_MAX_TRACE_BYTES = 32 * 1024 * 1024


def full_range_head(plan: DeploymentPlan) -> DeploymentPlan | None:
    """Prove that every reader of the re-encoded ReLU is the one dense head."""
    graph = plan.layout.plan
    if graph.scales or graph.channel_tiles or graph.recurrent or not graph.q28:
        return None
    nodes = plan.spec.metadata["nodes"]
    ordinary = [i for i, node in enumerate(nodes)
                if node["op"] == "linear" and i not in graph.q28]
    if len(ordinary) != 1:
        return None
    head = ordinary[0]
    producer = graph.encoded_inputs.get(head)
    edge = graph.q28.get(producer)
    if (edge is None or edge.activation != "relu"
            or graph.dynamic_units[producer].readers != (head,)
            or head in graph.dense_rows
            or head in graph.floating):
        return None
    width = plan.spec.arrays[nodes[head]["params"]["weight"]].shape[1]
    if width * 255 * 127 > np.iinfo(np.int32).max:
        return None
    updated = replace(graph, unsigned_head=producer)
    baseline = replace(plan, layout=replace(plan.layout, plan=updated))
    return _with_head_offsets(baseline, head)


def _with_head_offsets(plan: DeploymentPlan, head: int) -> DeploymentPlan:
    """Reserve one correction per output, keeping the original decoder on a tight budget."""
    options = plan.options
    arm = ARM_TARGETS.get(options.runtime_target)
    if (options.optimize == "flash" or plan.layout.plan.head_offset_bytes
            or (options.runtime_target != "auto"
                and not (arm and arm.architecture == "__aarch64__" and arm.backend == "neon"))):
        return plan

    key = plan.spec.metadata["nodes"][head]["params"]["weight"]
    rows, width = plan.spec.arrays[key].shape
    # Small heads seldom amortize the added constants and instruction footprint.
    if width < 64 or rows * width < 1536:
        return plan

    extra = int(rows) * 4
    total = plan.budget["parameter_bytes"] + extra
    if total >= 2**31 or (options.flash_budget_bytes is not None
                          and total > options.flash_budget_bytes):
        return plan

    graph = replace(plan.layout.plan, head_offset_bytes=extra)
    payload = {**plan.payload, f"head_offset:{head}": extra}
    memory = dict(plan.layout.memory, parameter_array_bytes=total)
    layout = replace(plan.layout, plan=graph, payload=payload, memory=memory)
    candidate = with_layout(plan, layout, options)
    return candidate if candidate.fits_budget else plan


def _targets(plan, matrices, bank):
    """Only instrument materialized, signed input arrays with known steps."""
    graph = plan.layout.plan
    # A compact consumer reads one ephemeral plane, never an entire array.
    virtual = {pair.reader for pair in graph.channel_pairs.values()}
    remaining = _MAX_TRACE_BYTES
    targets = {}
    for index, data in sorted(bank.samples.items()):
        if (data.node["params"]["weight"] not in matrices
                or index in graph.dense_rows or index in graph.resize_convs
                or index in graph.channel_tiles or index in graph.deferred or index in virtual
                or (index in graph.per_channel and index not in graph.channel_readers)):
            continue
        shape = tuple(tensor_shape(plan.spec, data.node["inputs"][0]))
        domains = data.node["attrs"]["groups"] if index in graph.channel_readers else 1
        # Exclude virtual inputs and layouts that would need batch-specific steps.
        if not shape or shape[0] != 1 or prod(shape) % domains:
            continue
        cost = bank.total * (4 + domains * 4 + prod(shape))
        if cost <= remaining:
            remaining -= cost
            targets[index] = (shape, domains)
    return targets, _MAX_TRACE_BYTES - remaining


def _read(path, targets, bank, size, unsigned):
    if not path.is_file() or path.stat().st_size != size:
        raise ConversionError("Dynamic C trace size does not match the graph")
    samples = {i: replace(bank.samples[i], rows=np.empty_like(bank.samples[i].rows))
               for i in targets}
    with path.open("rb") as stream:
        for frame in range(bank.total):
            pending = set(targets)
            while pending:
                index = int.from_bytes(stream.read(4), byteorder=sys.byteorder)
                if index not in pending:
                    raise ConversionError("Unexpected or duplicate dynamic C trace input")
                pending.remove(index)
                shape, domains = targets[index]
                steps = np.frombuffer(stream.read(4 * domains), dtype=np.float32)
                codes = np.frombuffer(stream.read(prod(shape)), dtype=np.int8)
                if index == unsigned:
                    codes = codes.astype(np.int16) + 128
                elif np.any(codes == -128):
                    raise ConversionError("Unexpected -128 in a symmetric C trace")
                if not np.all(np.isfinite(steps) & (steps > 0)):
                    raise ConversionError("Invalid dynamic C trace range")
                # Decode the full scale domain before collecting its padded windows.
                with np.errstate(under="ignore", over="ignore"):
                    values = codes.reshape(domains, -1) * steps[:, None]
                if not np.isfinite(values).all():
                    raise ConversionError("Non-finite dynamic C trace")
                samples[index].collect(frame, bank.total, values.reshape(shape))
    return samples


def spatial(
    plan: DeploymentPlan,
    frames: np.ndarray,
    matrices: dict,
    bank,
    compiler: str,
    work: Path,
    report: dict,
) -> dict:
    """Capture only fitting examples. Never mutate the release graph or scales."""
    if plan.layout.plan.channel_tiles:
        report["trace_skip"] = "tiled_inputs"
        return {}
    targets, size = _targets(plan, matrices, bank)
    if not targets:
        report["trace_skip"] = "no_bounded_materialized_inputs"
        return {}
    report.update(trace_bytes=size, trace_nodes=list(targets))
    graph = replace(plan.layout.plan, trace_inputs=frozenset(targets))
    private = replace(plan, layout=replace(plan.layout, plan=graph))
    directory = work / "instrumented"
    emit_graph(private, directory, projection=ProjectionFit(127, matrices))
    entry = "run_int8" if frames.dtype == np.uint8 else "run_quantized"
    host_check._run(compiler, directory, private, work, frames, entry, capture=True)
    unsigned = graph.q28[graph.unsigned_head].consumer if graph.unsigned_head is not None else None
    return _read(work / "activations.bin", targets, bank, size, unsigned)
