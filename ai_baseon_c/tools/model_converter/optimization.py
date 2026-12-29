"""Compare verified placements for one model, precision and calibration policy."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from . import branch_fusion, graph_integer, graph_q28, recurrent_schedule
from .graph_ops import AFFINE
from .model_types import ModelSpec
from .planning import DEFAULT_GOAL, DeploymentOptions, DeploymentPlan


GOALS = (DEFAULT_GOAL, "speed", "ram", "flash", "manual")


def _variants(spec: ModelSpec, options: DeploymentOptions, auto_projection: bool):
    """Keep the precision, calibration source and per-channel policy fixed."""
    if spec.architecture in ("rnn", "lstm"):
        yield options
        if (auto_projection and options.precision in ("int8", "both")
                and spec.dimensions["seq_length"] >= 2):
            yield replace(options, recurrent_block=2)
        return
    if spec.architecture != "graph":
        yield options
        return

    nodes = spec.metadata["nodes"]
    policies = [options]
    if not options.q28 and options.precision in ("int8", "both"):
        policies.append(replace(options, q28=True))
    if options.resize_policy == "auto" and any(n["op"] == "resize" for n in nodes):
        policies += [replace(p, resize_policy="compact") for p in policies]
    yield from policies
    if (auto_projection and options.precision in ("int8", "both")
            and recurrent_schedule.can_pair(spec)):
        for policy in policies:
            yield replace(policy, recurrent_block=2)


def _cost(plan: DeploymentPlan, minimize: bool, policy: str) -> dict:
    """Expose measurable work separately from memory and code-generation choices."""
    options = plan.options
    memory = plan.memory
    q28 = memory.get("q28", {})
    buffers = q28.get("dynamic_buffers", {})
    replay = sum(item["extra_macs"] for item in buffers.values())
    resize = memory.get("resize", {})
    saved = sum(item["saved_macs"] for item in resize.values())
    elements = 0
    if q28:
        nodes = plan.spec.metadata["nodes"]
        elements = sum(prod(nodes[i]["shape"]) for i in plan.layout.plan.q28)
    result = {
        "policy": policy, "integer_projection_elements": elements,
        "q28": options.q28, "resize_policy": options.resize_policy,
        "recurrent_block": options.recurrent_block,
        "minimize_workspace": minimize,
        "fits_budget": plan.fits_budget,
        "workspace_bytes": plan.budget["workspace_bytes_aligned"],
        "ram_required_bytes": plan.budget["ram_required_bytes"],
        "parameter_bytes": plan.budget["parameter_bytes"],
        "ram_shortfall_bytes": plan.budget["ram_shortfall_bytes"],
        "flash_shortfall_bytes": plan.budget["flash_shortfall_bytes"],
        "replay_macs": replay, "saved_resize_macs": saved,
        "integer_operators": len(q28.get("integer_operators", ())),
        "input_projection_groups": 0,
        "compact_windows": sum(v["strategy"] == "fused_window" for v in resize.values()),
    }
    if (plan.spec.architecture in ("rnn", "lstm")
            and options.precision in ("int8", "both")):
        steps = plan.spec.dimensions["seq_length"]
        block = options.recurrent_block
        result["input_projection_groups"] = (steps + block - 1) // block
    elif "recurrent" in memory and options.precision in ("int8", "both"):
        schedule = memory["recurrent"]
        result["input_projection_groups"] = schedule["input_projection_groups"]
        result["projection_net_bytes"] = (
            schedule["projection_io_bytes"] - schedule["weight_reads_saved_bytes"])
    return result


def _rank(goal: str, cost: dict) -> tuple:
    """Rank structural work, never adding byte counts to operation counts."""
    ram = cost["ram_required_bytes"]
    flash = cost["parameter_bytes"]
    misses = cost["ram_shortfall_bytes"] + cost["flash_shortfall_bytes"]
    # Prefer a single step on a traffic tie. Template kernels have a
    # separate grouping cost and do not stage the same pair of dot products.
    traffic = cost.get("projection_net_bytes")
    projection = ((traffic, cost["recurrent_block"]) if traffic is not None
                  else (0, cost["input_projection_groups"]))
    work = (cost["replay_macs"] - cost["saved_resize_macs"], *projection)
    coverage = (-cost["integer_projection_elements"], -cost["integer_operators"])
    windows = cost["compact_windows"]
    if goal == "speed":
        return (misses, *work, *coverage, windows, ram, flash)
    if goal == "ram":
        return (misses, ram, *work, *coverage, windows, flash)
    if goal == "flash":
        return (misses, flash, *work, *coverage, windows, ram)
    # Prefer one-pass integer execution. Break a tie between two integer
    # schedules by peak RAM before considering their element coverage.
    return (misses, *work, not cost["q28"], windows, ram, *coverage, flash)


def _cuts(plan: DeploymentPlan):
    """Try grouped cuts instead of an exponential search over individual edges.

    Dynamic gates share one table so disabling just one may save nothing.
    For static tables try dropping the smaller outputs first as well.
    Replan from scratch so a cut propagates through forks and residuals.
    """
    graph = plan.layout.plan
    nodes = plan.spec.metadata["nodes"]
    # A byte copy itself needs no coefficients. Its producer may need extra
    # INT64 rows or a shared gate table. Keep the old boundary available when
    # ROM is tight, without turning off unrelated integer segments.
    if plan.options.optimize == "flash" or not plan.fits_budget:
        transports = frozenset(i for i in (graph.integer_units or graph.dynamic_units)
                               if nodes[i]["op"] in graph_integer.TRANSPORT)
        if transports:
            yield "without_transport", transports
    tables = set(graph_q28.gate_nodes(graph))
    tables.update(i for i, unit in graph.integer_units.items()
                  if unit.lookup is not None)
    if tables and len(tables) < len(graph.q28):
        yield "without_tables", frozenset(tables)
    if len(tables) > 1 and graph.scales and not plan.fits_budget:
        ordered = sorted(tables, key=lambda i: (prod(nodes[i]["shape"]), i))
        yield "fewer_tables", frozenset(ordered[:len(ordered) // 2])
    replay = frozenset(i for i, count in graph.recompute.items() if count)
    if replay and replay != tables and len(replay) < len(graph.q28):
        yield "without_replay_layers", replay


def _candidates(spec, options, evaluate, auto_projection, reports):
    """Only the absence of a legal optional path permits skipping a variant."""
    for variant in _variants(spec, options, auto_projection):
        try:
            plan = evaluate(spec, variant)
        except graph_q28.NoIntegerPath:
            if options.q28 or not variant.q28:
                raise
            continue
        yield plan, False, "integer" if variant.q28 else "baseline"
        if not variant.q28:
            continue
        alternative = branch_fusion.consider(plan, evaluate, reports)
        if alternative is not None:
            yield alternative, False, "branch_fusion"
        minimize = (options.optimize == "ram" and variant.precision == "int8"
                    and variant.activation_policy == "dynamic")
        if minimize:
            yield evaluate(spec, variant, minimize_workspace=True), True, "integer"
        if options.q28:
            continue
        for policy, outputs in _cuts(plan):
            try:
                trial = evaluate(spec, variant, float_outputs=outputs)
            except graph_q28.NoIntegerPath:
                continue
            yield trial, False, policy
            if minimize:
                trial = evaluate(spec, variant, minimize_workspace=True,
                                 float_outputs=outputs)
                yield trial, True, policy


def _decision(plan: DeploymentPlan, rows: list[dict], winner: int) -> str:
    """A stable machine-readable explanation, independent of GUI language."""
    if not plan.fits_budget:
        return "budget_exceeded"
    if (not plan.options.q28 and ("recurrent" in plan.memory
            or (plan.spec.architecture in ("rnn", "lstm") and len(rows) > 1))):
        return "projection_grouping"
    if plan.layout is None or plan.options.precision not in ("int8", "both"):
        return "native"
    if plan.options.q28:
        return rows[winner]["policy"]
    integer = [row for row in rows if row["q28"]]
    if not integer:
        return "no_integer_path"
    if not any(row["fits_budget"] for row in integer):
        return "integer_over_budget"
    return "floating_ranked_first"


def choose_plan(spec: ModelSpec, options: DeploymentOptions, evaluate, *,
                auto_projection: bool) -> DeploymentPlan:
    """Retain just the winning layout and small, JSON-safe candidate summaries."""
    goal = options.optimize
    rows = []
    best = None
    winner = 0
    reports = []
    for plan, compact, policy in _candidates(spec, options, evaluate, auto_projection, reports):
        cost = _cost(plan, compact, policy)
        if cost in rows:
            continue
        rows.append(cost)
        if best is None or _rank(goal, cost) < _rank(goal, rows[winner]):
            best, winner = plan, len(rows) - 1

    search = {
        "goal": goal, "selected": winner, "candidates": rows,
        "decision": _decision(best, rows, winner),
        "require_q28": options.q28,
        "scope": "Analytical schedule comparison. No device timing or accuracy estimate.",
    }
    if reports:
        search["branch_fusion"] = {
            "selected": rows[winner]["policy"] == "branch_fusion",
            "baseline_routes_and_trials": reports,
        }
    if best.layout and options.precision in ("int8", "both"):
        graph = best.layout.plan
        nodes = spec.metadata["nodes"]
        search["projection_outputs"] = {
            node["name"]: ("q28" if i in graph.q28 else
                           "channel_encoded" if i in graph.plane_outputs else
                           "fp32")
            for i, node in enumerate(nodes) if node["op"] in AFFINE
        }
    return replace(best, memory={**best.memory, "optimization": search})
