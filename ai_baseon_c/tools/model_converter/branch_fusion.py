"""Select branch schedules by graph dependencies, traffic and verified peak RAM."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

from library_sources import ARM_TARGETS

from . import graph_integer, pool_bands
from .graph_ops import AFFINE, tensor_shape

if TYPE_CHECKING:
    from .graph_plan import GraphPlan
    from .planning import DeploymentPlan


@dataclass(frozen=True)
class Proposal:
    """Private edges only. No new scales may be inserted on individual branches."""

    encoders: dict[int, int]
    pools: dict[int, pool_bands.Band]

    def apply(self, plan: GraphPlan) -> GraphPlan:
        """Move the existing quantizer without changing the reader's scale domain."""
        units = dict(plan.dynamic_units)
        peaks = dict(plan.peaks)
        for source, reader in self.encoders.items():
            if peaks.pop(source, None) != reader:
                raise ValueError("Concat reader changed while planning")
            units[source] = graph_integer.Unit(source, (reader,))
        return replace(plan, pool_bands=self.pools, peaks=peaks,
                       dynamic_units=dict(sorted(units.items())))


def _encoders(nodes: list, plan: GraphPlan, users: dict[int, list[int]]) -> dict[int, int]:
    """Find a contiguous Concat with a private tensor-scale projection."""
    result = {}
    encoded = {unit.end for unit in plan.dynamic_units.values()}
    for i, node in enumerate(nodes):
        if node["op"] != "concat" or i not in plan.peaks:
            continue
        target = plan.peaks[i]
        if users.get(i) != [target] or nodes[target]["op"] not in AFFINE:
            continue
        if nodes[target]["inputs"] != [i]:
            continue
        if target in plan.per_channel or target in plan.floating or target in plan.dense_rows:
            continue
        if target in plan.reused or target in plan.reused.values():
            continue
        axis = node["attrs"]["dim"]
        if prod(node["shape"][:axis]) != 1 or not 2 <= len(node["inputs"]) <= 8:
            continue
        if any(j < 0 or j in encoded for j in node["inputs"]):
            continue
        if prod(node["shape"]) >= 256:
            result[i] = target
    return result


def encode_concat(nodes: list, index: int, sources: list[str], target: str, slot: int) -> str:
    """Read the same global maximum and encode directly at the final offsets."""
    writes = []
    lines = ["{", "    float step = 0.0f;", "    float local;", ""]
    offset = 0
    for value, source in zip(nodes[index]["inputs"], sources):
        count = prod(nodes[value]["shape"])
        lines.extend([
            f"    if (graph_check_scale({source}, {count}u, &local) != CNN_NORMAL) {{",
            "        return CNN_DATA_EXCEPTION;",
            "    }",
            "",
            "    step = local > step ? local : step;",
        ])
        writes.append(f"    graph_encode({source}, {count}u, {target} + {offset}u, step);")
        offset += count
    lines.extend(["", *writes, f"    workspace->q28_step[{slot}] = step;", "}"])
    return "\n".join(lines)


def _profile(target: str) -> tuple[str, int] | None:
    """Charge setup in units of one vector or scalar word per issue slot."""
    arm = ARM_TARGETS.get(target)
    if target == "auto":
        return "portable_conservative", 16
    if arm and arm.cpu == "cortex-a35" and arm.backend == "neon":
        return "a35_neon", 16
    if arm and arm.schedule == 7 and arm.backend == "arm_dsp":
        return "m7_dsp", 4
    return None


def _traffic(spec, proposal: Proposal, width: int) -> dict:
    """Estimate avoidable float copies and pessimistically charge every reread.

    This is a byte-equivalent screening policy, not a latency measurement.
    A call is charged 32 issue slots and a split vector up to two extra
    vector widths. An 8-channel convolution may reload its full INT8 input
    at every band transition even when it would normally hit in cache.
    """
    nodes = spec.metadata["nodes"]
    avoided = repeated = calls = tails = 0
    for i in (*proposal.encoders, *proposal.pools):
        node = nodes[i]
        if node["op"] == "concat":
            avoided += 8 * prod(node["shape"])
            sources = node["inputs"]
            calls += (len(sources) - 1) * (2 if i in proposal.encoders else 1)
            tails += sum(prod(nodes[s]["shape"]) % width != 0 for s in sources)
        else:
            block = proposal.pools[i]
            extra = block.channels // block.width - 1
            repeated += extra * prod(tensor_shape(spec, node["inputs"][0]))
            calls += 2 * extra

    setup = width * (32 * calls + 2 * tails)
    return dict(copy_bytes_avoided=avoided, reread_bytes_charged=repeated,
                extra_calls=calls, setup_equivalent_bytes=setup,
                margin_bytes=avoided - repeated - setup)


def _accept(before: DeploymentPlan, after: DeploymentPlan) -> str:
    if not after.fits_budget:
        return "budget_exceeded"
    if after.budget["parameter_bytes"] > before.budget["parameter_bytes"]:
        return "parameters_increased"
    old = before.memory["q28"]["dynamic_buffers"]
    new = after.memory["q28"]["dynamic_buffers"]
    if set(old) != set(new) or any(new[k]["extra_macs"] > old[k]["extra_macs"] for k in old):
        return "projection_or_replay_changed"
    if 100 * after.budget["workspace_bytes_aligned"] > 95 * before.budget["workspace_bytes_aligned"]:
        return "peak_saving_below_5_percent"
    return "eligible"


def _routes(nodes: list, plan: GraphPlan) -> list[dict]:
    """Report the existing integer path separately from the new memory schedule."""
    routes = []
    for i, node in enumerate(nodes):
        op = node["op"]
        if op not in ("add", "mul", "concat"):
            continue
        if i in plan.dynamic_units:
            route = "integer_join"
        elif op == "concat":
            route = "materialized_concat"
        else:
            route = "float_boundary"
        routes.append(dict(index=i, op=op, inputs=list(node["inputs"]),
                           elements=prod(node["shape"]), route=route))
    return routes


def consider(base: DeploymentPlan, evaluate, reports: list[dict]) -> DeploymentPlan | None:
    """Evaluate at most one joint alternative per full dynamic INT8 plan."""
    o, layout = base.options, base.layout
    if (not layout or not o.q28 or o.precision != "int8" or o.activation_policy != "dynamic"
            or o.optimize not in ("balanced", "ram", "speed") or o.usage != "once"
            or o.peak_policy != "full" or o.calibration_method != "minmax"
            or o.projection_fusion or o.replay_profile is not None):
        return None

    plan, spec = layout.plan, base.spec
    nodes = spec.metadata["nodes"]
    routes = _routes(nodes, plan)
    if not routes:
        return None
    report = dict(routes=routes, original_bytes=base.budget["workspace_bytes_aligned"])
    reports.append(report)
    profile = _profile(o.runtime_target)
    if not profile or o.flash_budget_bytes is not None or (
            o.device and (o.device.device_flash_bytes is not None or o.device.stack_bytes is not None)):
        report["reason"] = "unsupported_profile_or_link_limits"
        return None
    report["profile"], width = profile
    if o.optimize == "speed" and report["profile"] != "a35_neon":
        report["reason"] = "speed_profile_not_validated"
        return None
    if plan.recurrent or plan.resizes or plan.channel_tiles or not plan.dynamic_units:
        report["reason"] = "incompatible_layout"
        return None

    readers = defaultdict(list)
    for i, node in enumerate(nodes):
        for source in node["inputs"]:
            readers[source].append(i)
    readers[spec.metadata["output"]].append(len(nodes))
    pools = pool_bands.candidates(spec, plan, readers)
    if o.optimize == "speed":
        # Avoid splitting the pool into several calls on the A35 speed path.
        # Balanced and RAM goals can instead minimize the joint peak.
        pools = {i: band for i, band in pools.items() if band.width}
    proposal = Proposal(_encoders(nodes, plan, readers), pools)
    report["encode_edges"] = [list(pair) for pair in proposal.encoders.items()]
    report["pools"] = [
        dict(start=i, end=b.pool, block=b.width, reserved_bytes=4 * b.words)
        for i, b in proposal.pools.items()
    ]
    if not proposal.pools and not proposal.encoders:
        report["reason"] = "no_private_pool_or_encoder"
        return None
    report["traffic"] = _traffic(spec, proposal, width)
    if report["traffic"]["margin_bytes"] <= 0:
        report["reason"] = "insufficient_traffic_margin"
        return None

    trial = evaluate(spec, o, fusion=proposal)
    report["candidate_bytes"] = trial.budget["workspace_bytes_aligned"]
    report["reason"] = _accept(base, trial)
    return trial if report["reason"] == "eligible" else None
