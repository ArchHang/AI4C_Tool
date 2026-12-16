"""Bounded host search over legal schedules. No target timing is inferred."""

from dataclasses import replace

from .model_types import ModelSpec


GOALS = ("manual", "balanced", "ram", "flash")


def _variants(spec: ModelSpec, options):
    """Keep the precision, calibration source and per-channel policy fixed."""
    yield options
    if spec.architecture in ("rnn", "lstm"):
        if (options.recurrent_block == 1 and options.precision in ("int8", "both")
                and spec.dimensions["seq_length"] >= 2):
            yield replace(options, recurrent_block=2)
        return
    if spec.architecture != "graph":
        return

    from . import graph_q28

    policies = [options]
    if not options.q28 and options.precision in ("int8", "both"):
        mode = ("fp32" if options.fp32_depthwise else
                "channel" if options.depthwise_per_channel else "tensor")
        if graph_q28.available(spec, options.activation_policy == "static", mode):
            policies.append(replace(options, q28=True))
            yield policies[-1]
    if options.resize_policy == "auto" and any(
            node["op"] == "resize" for node in spec.metadata["nodes"]):
        for policy in policies:
            yield replace(policy, resize_policy="compact")


def _cost(plan, minimize: bool) -> dict:
    """Expose measurable work separately from memory and code-generation choices."""
    options = plan.options
    memory = plan.memory
    q28 = memory.get("q28", {})
    buffers = q28.get("dynamic_buffers", {})
    replay = sum(item["extra_macs"] for item in buffers.values())
    resize = memory.get("resize", {})
    saved = sum(item["saved_macs"] for item in resize.values())
    result = {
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
    return result


def _rank(goal: str, cost: dict) -> tuple:
    """Use lexicographic ranking. Never trade a budget violation for a speed proxy."""
    ram, flash = cost["ram_required_bytes"], cost["parameter_bytes"]
    misses = cost["ram_shortfall_bytes"] + cost["flash_shortfall_bytes"]
    priority = {"ram": (ram,), "flash": (flash,), "balanced": ()}[goal]
    return (
        misses, *priority,
        cost["replay_macs"] - cost["saved_resize_macs"],
        cost["input_projection_groups"], -cost["integer_operators"],
        cost["compact_windows"], ram, flash,
    )


def choose_plan(spec: ModelSpec, options, evaluate):
    """Retain just the winning layout and small, JSON-safe candidate summaries."""
    goal = options.optimize
    rows = []
    best = None
    winner = 0
    for variant in _variants(spec, options):
        minimize = (goal == "ram" and variant.q28 and variant.precision == "int8"
                    and variant.activation_policy == "dynamic")
        # The supplied configuration is always checked first. In particular,
        # a malformed model cannot be accepted via a different execution path.
        for compact in ((False, True) if minimize else (False,)):
            plan = evaluate(spec, variant, minimize_workspace=compact)
            cost = _cost(plan, compact)
            if cost in rows:
                continue
            rows.append(cost)
            if best is None or _rank(goal, cost) < _rank(goal, rows[winner]):
                best, winner = plan, len(rows) - 1

    search = {
        "goal": goal, "selected": winner, "candidates": rows,
        "scope": "Analytical schedule comparison. No device timing or accuracy estimate.",
    }
    return replace(best, memory={**best.memory, "optimization": search})
