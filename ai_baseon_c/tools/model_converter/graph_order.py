"""Schedule private operator chains without changing a graph's data dependencies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from .errors import NoIntegerPath
from .graph_ops import group_private_chains
from .model_types import ModelSpec
from .planning import DeploymentOptions, DeploymentPlan

_Planner = Callable[[ModelSpec, DeploymentOptions], DeploymentPlan]


def _cost(plan: DeploymentPlan) -> dict[str, int]:
    """Read actual instance bytes, not only the rounded RAM reservation."""
    integer = plan.memory.get("q28", {})
    buffers = integer.get("dynamic_buffers", {})
    return {
        "integer_nodes": len(integer.get("integer_operators", ())),
        "workspace_bytes": plan.memory["workspace_bytes_lower_bound"],
        "ram_bytes": plan.budget["ram_required_bytes"],
        "parameter_bytes": plan.budget["parameter_bytes"],
        "replay_macs": sum(row["extra_macs"] for row in buffers.values()),
    }


def _selection(base: DeploymentPlan, trial: DeploymentPlan) -> str:
    """Keep the current plan on ties or conflicting resource requirements."""
    if not trial.fits_budget:
        return "budget_exceeded"
    before, after = _cost(base), _cost(trial)
    for metric in ("workspace_bytes", "ram_bytes", "parameter_bytes", "replay_macs"):
        if after[metric] > before[metric]:
            return "increased_" + metric

    # Compare identities across the two index spaces, never just cardinality.
    old = set(base.memory.get("q28", {}).get("integer_operators", ()))
    new = set(trial.memory.get("q28", {}).get("integer_operators", ()))
    if old < new:
        return "extended_integer_path"
    return "no_coverage_gain"


def plan_dynamic(
    spec: ModelSpec, options: DeploymentOptions, evaluate: _Planner
) -> DeploymentPlan:
    """Compare one additional topological order under the same deployment limits.

    Args:
        spec: Validated input graph or compatibility model.
        options: Unchanged user policy and resource ceilings.
        evaluate: Full planner for a single order, including lifetime checks.

    Returns:
        A deployment plan. When the new order wins, verification retains
        access to the original graph and manifests expose the index mapping.
    """
    if (
        spec.architecture != "graph"
        or options.precision != "int8"
        or options.optimize not in ("balanced", "speed", "ram")
        or options.usage != "once"
        or options.activation_policy != "dynamic"
        or options.calibration_method != "minmax"
        or options.peak_policy != "full"
        or options.projection_fusion
        or options.replay_profile is not None
    ):
        return evaluate(spec, options)

    grouped = group_private_chains(spec)
    if grouped is spec:
        return evaluate(spec, options)

    try:
        base = evaluate(spec, options)
    except NoIntegerPath:
        # An explicitly required integer connection may exist only in the
        # grouped order. A relaxed plan is for reference verification only.
        trial = evaluate(grouped, options)
        reference = replace(options, q28=False, adaptive_q28=False, fraction_bits=None)
        base = evaluate(spec, reference)
        reason = "required_integer_path"
    else:
        try:
            trial = evaluate(grouped, options)
        except NoIntegerPath:
            return base
        reason = _selection(base, trial)

    use_trial = reason in ("required_integer_path", "extended_integer_path")
    selected = replace(trial, original=base) if use_trial else base
    original_ids = {n["name"]: i for i, n in enumerate(spec.metadata["nodes"])}
    report = {
        "selected": use_trial,
        "reason": reason,
        "original": _cost(base),
        "candidate": _cost(trial),
        "source_indices": [
            original_ids[n["name"]] for n in selected.spec.metadata["nodes"]
        ],
        "may_change_rounding": use_trial,
    }
    search = dict(selected.memory["optimization"], operator_order=report)
    return replace(selected, memory=dict(selected.memory, optimization=search))
