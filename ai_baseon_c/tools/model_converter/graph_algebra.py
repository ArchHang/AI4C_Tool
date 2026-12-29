"""Compose constant affine maps in validated graphs without mutating source weights."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from . import graph_ops, graph_regions, model_types, planning

# Bound the *converter's* float64 scratch and arithmetic, independently of target RAM.
_MAX_ELEMENTS = 4_000_000
_MAX_PRODUCTS = 128_000_000
PROJECTIONS = frozenset({"linear", "pointwise"})


@dataclass(frozen=True)
class Rewrite:
    """A validated replacement and the original node names it consumed."""

    spec: model_types.ModelSpec
    changes: tuple[dict, ...]
    skipped: tuple[dict, ...]


def compose(spec: model_types.ModelSpec, families: frozenset[str]) -> Rewrite:
    """Collapse single-consumer chains, preserving the last node's external identity.

    Args:
        spec: An already validated torch_graph_v1 model.
        families: Operator families enabled for this candidate.

    Returns:
        Original spec on a no-op. Otherwise the rebuilt DAG is shape-checked again.
    """
    nodes = spec.metadata["nodes"]
    arrays = spec.arrays.copy()
    uses = Counter(ref for node in nodes for ref in node["inputs"])
    uses[spec.metadata["output"]] += 1
    owners = Counter(key for node in nodes for key in node["params"].values())
    rewritten = list(nodes)
    removed, changes, skipped = set(), [], []
    remaining = _MAX_PRODUCTS

    for index, last in enumerate(nodes):
        if last["op"] not in graph_ops.AFFINE | {"batchnorm"}:
            continue
        cursor = last["inputs"][0]
        path = []
        norm = None
        while cursor >= 0:
            middle = rewritten[cursor]
            if (middle["op"] == "batchnorm" and norm is None
                    and last["op"] in graph_ops.AFFINE):
                norm = middle
            elif middle["op"] != "identity":
                break
            path.append(cursor)
            cursor = middle["inputs"][0]
        if cursor < 0:
            continue
        first = rewritten[cursor]
        family = _family(first, last)
        if family not in families:
            continue
        path.append(cursor)
        event = {"family": family, "source": first["name"], "output": last["name"]}
        reason, products = _reject(first, last, family, arrays, remaining)
        if norm is not None and family == "linear" and len(first["shape"]) != 2:
            reason = "channel_axis"
        if any(uses[ref] != 1 for ref in path):
            reason = "fanout"
        consumed = (first, last) if norm is None else (first, norm, last)
        if any(owners[key] > 1 for node in consumed for key in node["params"].values()):
            reason = "shared_parameter"
        if reason:
            skipped.append(dict(event, reason=reason))
            continue

        remaining -= products
        pair = _combine(first, last, arrays, norm)
        if pair is None:
            skipped.append(dict(event, reason="not_representable"))
            continue
        # Only single-owner parameters can be rebound. Create no new runtime operators.
        keys = first["params"].copy()
        if "bias" not in keys:
            keys["bias"] = last["params"].get("bias", last["params"].get("offset"))
            if keys["bias"] is None and norm is not None:
                keys["bias"] = norm["params"]["offset"]
            if keys["bias"] is None:
                del keys["bias"]  # Two bias-free projections remain bias-free.
        arrays[keys["weight"]] = pair[0]
        if "bias" in keys:
            arrays[keys["bias"]] = pair[1]
        rewritten[index] = dict(first, name=last["name"], shape=last["shape"], params=keys)
        removed.update(path)
        changes.append(dict(event, removed=[nodes[i]["name"] for i in reversed(path)]))

    if not changes:
        return Rewrite(spec, (), tuple(skipped))
    candidate = graph_regions.rebuild(spec, rewritten, removed, arrays)
    return Rewrite(candidate, tuple(changes), tuple(skipped))


def _family(first: dict, last: dict) -> str | None:
    if first["op"] not in graph_ops.AFFINE:
        return None
    if last["op"] == "batchnorm":
        return "batchnorm"
    if first["op"] == last["op"]:
        return "linear" if first["op"] == "linear" else "pointwise"
    return None


def _reject(first: dict, last: dict, family: str, arrays: dict, limit: int) -> tuple[str, int]:
    """Check axes and bounds before allocating any potentially larger matrix."""
    left = arrays[first["params"]["weight"]]
    if family == "batchnorm":
        if first["op"] == "linear" and len(first["shape"]) != 2:
            return "channel_axis", 0
        elements = products = left.size
    else:
        right = arrays[last["params"]["weight"]]
        if family == "pointwise":
            attrs = last["attrs"]
            if (first["attrs"]["groups"] != 1 or attrs["groups"] != 1
                    or any(k != 1 for k in right.shape[2:]) or any(attrs["padding"])
                    or any(s != 1 for s in attrs["stride"])):
                return "geometry", 0
        elements = len(right) * math.prod(left.shape[1:])
        if elements * 100 > 95 * (left.size + right.size):
            return "insufficient_mac_savings", 0
        products = elements * len(left)
        if right.size > _MAX_ELEMENTS:
            return "offline_budget", 0
    if max(left.size, elements) > _MAX_ELEMENTS or products > limit:
        return "offline_budget", 0
    return "", products


def _combine(first: dict, last: dict, arrays: dict,
             norm: dict | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute (B A, B a + b) in float64, then narrow once to the graph's dtype."""
    left, right = first["params"], last["params"]
    weight = arrays[left["weight"]].astype(np.float64)
    bias = arrays[left["bias"]].astype(np.float64) if "bias" in left else np.zeros(len(weight))
    matrix = weight.reshape(len(weight), -1)
    if norm is not None:
        # B (S (A x + a) + t) + b. S acts on intermediate channels only.
        scale = arrays[norm["params"]["scale"]].astype(np.float64)
        matrix *= scale[:, None]
        bias = bias * scale + arrays[norm["params"]["offset"]]
    if last["op"] == "batchnorm":
        scale = arrays[right["scale"]].astype(np.float64)
        matrix *= scale[:, None]
        bias = bias * scale + arrays[right["offset"]]
    else:
        transform = arrays[right["weight"]].astype(np.float64).reshape(-1, len(weight))
        matrix = transform @ matrix
        bias = transform @ bias
        if "bias" in right:
            bias += arrays[right["bias"]]

    if not all(np.isfinite(v).all() and np.abs(v).max() <= np.finfo(np.float32).max
               for v in (matrix, bias)):
        return None
    return matrix.reshape(-1, *weight.shape[1:]).astype(np.float32), bias.astype(np.float32)


def plan_projections(
    original: planning.DeploymentPlan,
    options: planning.DeploymentOptions,
    plan_one: Callable[[model_types.ModelSpec, planning.DeploymentOptions], planning.DeploymentPlan],
) -> planning.DeploymentPlan:
    """Screen an explicitly requested, data-free candidate using structural costs."""
    def cost(plan: planning.DeploymentPlan) -> dict:
        return {
            "fits": plan.fits_budget, "macs_with_replay": projection_macs(plan),
            "parameters": plan.budget["parameter_bytes"],
            "workspace": plan.budget["workspace_bytes_aligned"],
        }

    if original.layout.plan.recurrent:
        raise model_types.ConversionError("Projection fusion requires a feed-forward graph")

    before = cost(original)
    rejected = None
    for extended in (True, False):
        report = {
            "original": before, "selected": False, "accuracy": "unverified",
            "reason": "no_projection_chain", "minimum_mac_reduction_percent": 5,
            "memory_alternative_percent": 10,
        }
        regions: list[dict] = []
        try:
            spec = original.spec
            if extended:
                spec, regions = graph_regions.prepare(spec)
            rewrite = compose(spec, PROJECTIONS)
            changes = [*regions, *rewrite.changes]
            report["skipped"] = list(rewrite.skipped)
            if changes:
                trial = plan_one(rewrite.spec, options)
                after = cost(trial)
                # Charge a moved reduction separately. It also eliminates
                # a spatial activation write not counted by the MAC metric.
                threshold = 2 if any(c["family"] == "global_mean" for c in regions) else 5
                report.update(candidate=after, changes=changes,
                              minimum_mac_reduction_percent=threshold,
                              reason=_decision(before, after, threshold))
                if report["reason"] == "structural_savings":
                    if rejected:
                        report["extended_rejection"] = rejected["reason"]
                    report["selected"] = True
                    return replace(trial, original=original,
                                   memory=dict(trial.memory, projection_fusion=report))
            if not regions:
                break
        except model_types.ConversionError as error:
            report.update(reason="candidate_rejected", detail=str(error))

        # A wider new region should never displace a feasible serial chain.
        # Rebuild from the source and keep the first diagnostic if both fail.
        if extended:
            rejected = report

    return replace(original, memory=dict(original.memory, projection_fusion=rejected or report))


def _decision(before: dict, after: dict, threshold: int) -> str:
    """Admit a small classification head on storage savings without growing the graph."""
    if not after["fits"]:
        return "budget"
    if after["parameters"] > before["parameters"] or after["workspace"] > before["workspace"]:
        return "resource_growth"
    if after["macs_with_replay"] > before["macs_with_replay"]:
        return "more_computation"
    smaller = any(before[k] > 0 and after[k] * 10 <= before[k] * 9
                  for k in ("parameters", "workspace"))
    limit = before["macs_with_replay"] * (100 - threshold)
    if not smaller and after["macs_with_replay"] * 100 > limit:
        return "small_saving"
    return "structural_savings"


def projection_macs(plan: planning.DeploymentPlan) -> int:
    """Count mathematical dot products, excluding activations and runtime effects."""
    spec = plan.spec
    layers = plan.memory.get("q28", {}).get("dynamic_buffers", {})
    replay = sum(layer["extra_macs"] for layer in layers.values())
    saved = sum(layer["saved_macs"] for layer in plan.memory.get("resize", {}).values())
    dense = sum(math.prod(node["shape"]) *
                math.prod(spec.arrays[node["params"]["weight"]].shape[1:])
                for node in spec.metadata["nodes"] if node["op"] in graph_ops.AFFINE)
    return dense + replay - saved
