"""Sample-free INT16 decisions for nonlinear boundaries of dynamic INT8 graphs."""

import math
from collections import defaultdict
from dataclasses import replace

import numpy as np

from . import graph_q28
from .errors import NoIntegerPath

# Q15 samples of sigmoid(-x), from 0 to 12 in steps of 1/32.
SILU_ENTRIES = 385


def silu_table() -> str:
    """Share a single decreasing sigmoid tail across all protected activations."""
    values = [str(round(32768 / (1 + math.exp(i / 32)))) for i in range(SILU_ENTRIES)]
    return "\n".join("    " + ", ".join(values[i:i + 12]) + ","
                     for i in range(0, len(values), 12))


def _conv_gain(spec, index, readers) -> float:
    """Induced infinity norm of the reference convolution, including a private BN."""
    nodes = spec.metadata["nodes"]
    weight = spec.arrays[nodes[index]["params"]["weight"]]
    row_sum = np.abs(weight).sum(axis=(1, 2, 3), dtype=np.float64)
    if len(readers[index]) == 1 and index != spec.metadata["output"]:
        child = nodes[readers[index][0]]
        if child["op"] == "batchnorm":
            row_sum *= np.abs(spec.arrays[child["params"]["scale"]]).reshape(-1)
    return float(row_sum.max())


def _standalone(spec, plan):
    """Rate local error amplification. Never split a convolution-to-convolution link.

    A contraction on every direct linear reader is a reason to save the wide
    encoding cost. For gates and pools there is no such linear certificate.
    The norm is a local diagnostic on reference weights, not an accuracy bound.
    """
    nodes = spec.metadata["nodes"]
    readers = defaultdict(list)
    for i, node in enumerate(nodes):
        for src in node["inputs"]:
            readers[src].append(i)

    selected, gains = {}, {}
    for i, node in enumerate(nodes):
        if node["op"] != "silu" or i in plan.encoded_tail:
            continue
        shape = node["shape"]
        if len(shape) != 4 or shape[0] != 1 or min(shape[2:]) <= 1:
            continue
        src = node["inputs"][0]
        if src < 0 or nodes[src]["op"] not in ("batchnorm", "conv2d"):
            continue
        if (i != spec.metadata["output"] and readers[i]
                and all(nodes[j]["op"] == "conv2d" for j in readers[i])):
            gains[i] = max(_conv_gain(spec, j, readers) for j in readers[i])
            if gains[i] < 1.0:
                continue
        before_depthwise = any(j in plan.per_channel for j in readers[i])
        selected[i] = "silu_depthwise" if before_depthwise else "silu_spatial"
    planes = {}
    for i, reason in selected.items():
        if (reason != "silu_depthwise" or readers[i] != [i + 1]
                or i == spec.metadata["output"] or i in plan.peaks
                or i in plan.floating or i in plan.dynamic_units):
            continue
        reader = i + 1
        if (reader in plan.q28 or reader in plan.floating or reader in plan.encoded_inputs
                or reader in plan.reused or reader in plan.shared_producers
                or reader in plan.consumers_with_scale or reader in plan.plane_outputs):
            continue
        # A full plane is private until this depthwise reader consumes it.
        # The final float stores its scale, separate from the packed bytes.
        if nodes[reader]["op"] == "conv2d" and nodes[reader]["attrs"]["groups"] == nodes[i]["shape"][1]:
            planes[i] = reader
    return replace(plan, wide_activations=selected, activation_gains=gains,
                   silu_planes=planes)


def schedule(spec, original, linked, float_outputs):
    """Apply precision changes after ordinary edge selection.

    A standalone SiLU uses no extra activation buffer. A SiLU immediately
    before global mean pooling may also be exposed if the graph still has
    a valid integer path. Keep adjacent convolution readers linked. The
    final layout and both budgets are checked by the regular planner.
    """
    nodes = spec.metadata["nodes"]
    boundaries = set()
    for i, edge in linked.q28.items():
        if edge.activation != "silu" or i not in linked.dynamic_units:
            continue
        unit = linked.dynamic_units[i]
        if len(unit.readers) != 1 or nodes[unit.end]["op"] != "silu":
            continue
        j = unit.readers[0]
        if j >= len(nodes) or nodes[j]["op"] != "adaptiveavgpool2d":
            continue
        shape = nodes[unit.end]["shape"]
        if (len(shape) == 4 and shape[0] == 1 and min(shape[2:]) > 1
                and tuple(nodes[j]["shape"][-2:]) == (1, 1)):
            boundaries.add(i)

    if boundaries:
        try:
            linked = graph_q28.select(spec, original, True, "int8",
                                      float_outputs=float_outputs | boundaries)
        except NoIntegerPath:
            # An explicit integer path takes priority over this optional cut.
            pass
    return _standalone(spec, linked)


def packed_candidate(spec, plan, peak):
    """Prove a private 1x1 -> optional BN -> SiLU -> depthwise handoff."""
    nodes = spec.metadata["nodes"]
    if (peak not in plan.encoded_inputs or peak in plan.q28 or peak in plan.deferred
            or peak in plan.channel_readers or peak in plan.resize_convs
            or peak in plan.reused or peak in plan.per_channel or peak in plan.shared_producers
            or peak in plan.floating or peak in plan.peaks or peak in plan.plane_outputs):
        return {}
    node = nodes[peak]
    if node["op"] != "conv2d" or node["attrs"]["groups"] != 1:
        return {}
    weights = spec.arrays[node["params"]["weight"]]
    outputs, inputs, kh, kw = weights.shape
    shape = node["shape"]
    if (shape[0] != 1 or kh * kw != 1 or any(node["attrs"]["padding"])
            or tuple(node["attrs"]["stride"]) != (1, 1) or inputs % 8 or outputs % 4
            or inputs * 128 * 127 > 8388607 or math.prod(shape[2:]) % 8):
        return {}
    # Endpoint reduction requires monotone intermediate arithmetic. Exclude
    # scales large enough to switch the multiplication order in graph_rescale.
    if float(np.abs(weights).max()) * (256 * inputs) > float(np.finfo(np.float32).max):
        return {}
    chain = plan.fused.get(peak, ())
    end = peak + len(chain)
    if chain and (tuple(chain) != (end,) or nodes[end]["op"] != "batchnorm"):
        return {}
    act = end + 1
    if act not in plan.silu_planes or end in plan.peaks:
        return {}
    for j in range(peak, act + 1):
        if (j == spec.metadata["output"] or nodes[j + 1]["inputs"] != [j]
                or sum(n["inputs"].count(j) for n in nodes) != 1):
            return {}
    return {peak: act}


def panel_requests(spec, plan):
    """Lease unused bytes to a pointwise producer of a protected activation."""
    from .graph_memory import Scratch

    nodes = spec.metadata["nodes"]
    for i in sorted(plan.encoded_inputs):
        if (nodes[i]["op"] != "conv2d" or i in plan.q28 or i in plan.packed_silu
                or i in plan.floating or i in plan.deferred or i in plan.channel_readers
                or i in plan.per_channel or i in plan.resize_convs or i in plan.plane_outputs
                or i in plan.pool_bands or i in plan.arm_sites or i in plan.channel_tiles):
            continue
        end = (plan.fused.get(i) or (i,))[-1]
        if end + 1 not in plan.wide_activations or nodes[end + 1]["inputs"] != [end]:
            continue
        node = nodes[i]
        outputs, inputs, kh, kw = spec.arrays[node["params"]["weight"]].shape
        attrs = node["attrs"]
        batch, _, h, w = node["shape"]
        if (batch == attrs["groups"] == kh == kw == 1 and not any(attrs["padding"])
                and tuple(attrs["stride"]) == (1, 1) and inputs % 8 == 0 and outputs % 4 == 0
                and inputs >= 16 and outputs >= 32 and h * w >= 8):
            # Reserve complete eight-position blocks as in the measured layout.
            # The kernel only reads and writes h * w real positions.
            yield Scratch("silu_panel", i, i, inputs * ((h * w + 7) & ~7), optional=True)
