"""Describe resolved dynamic INT8 transfers without changing the execution plan."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

from .schema import ConversionError

if TYPE_CHECKING:
    from .graph_plan import GraphPlan


def _components(nodes: list[dict], plan: GraphPlan) -> dict[int, int]:
    """Map connected transfers to the earliest producer, even across joins."""
    neighbors: dict[int, list[int]] = {}
    for owner, unit in plan.dynamic_units.items():
        if not (0 <= owner <= unit.end < len(nodes)) or not unit.readers:
            raise ConversionError("Invalid dynamic INT8 producer or empty reader set")

        for reader in dict.fromkeys(unit.readers):
            if not (unit.end < reader < len(nodes)) or unit.end not in nodes[reader]["inputs"]:
                raise ConversionError("Dynamic INT8 reader does not consume this output")
            neighbors.setdefault(owner, []).append(reader)
            neighbors.setdefault(reader, []).append(owner)

    # Traverse in both directions. Two independent chains can feed one Add.
    # An explicit stack also handles graphs deeper than Python's recursion limit.
    roots: dict[int, int] = {}
    for start in sorted(plan.dynamic_units):
        if start in roots:
            continue

        roots[start] = start
        pending = [start]
        while pending:
            for target in neighbors[pending.pop()]:
                if target not in roots:
                    roots[target] = start
                    pending.append(target)

    return roots


def describe(nodes: list[dict], plan: GraphPlan) -> list[dict]:
    """Group materialized INT8 tensors in a resolved dynamic plan.

    Count a tensor once across all its readers. Logical bytes describe encoded
    values, not allocation or traffic. A final reader may produce a float.
    Direct-plane outputs with floating postprocessing are not INT8 producers.
    """
    roots = _components(nodes, plan)
    groups: dict[int, dict] = {}
    channels = plan.channel_links

    for owner in sorted(plan.dynamic_units):
        unit = plan.dynamic_units[owner]
        root = roots[owner]
        if root not in groups:
            groups[root] = {"start": nodes[root]["name"], "logical_bytes": 0, "transfers": []}

        group = groups[root]
        size = prod(nodes[unit.end]["shape"])
        group["logical_bytes"] += size
        group["transfers"].append({
            "producer": nodes[owner]["name"],
            "output": nodes[unit.end]["name"],
            "readers": [nodes[i]["name"] for i in dict.fromkeys(unit.readers)],
            "logical_bytes": size,
            "per_channel": owner in channels,
        })

    return list(groups.values())
