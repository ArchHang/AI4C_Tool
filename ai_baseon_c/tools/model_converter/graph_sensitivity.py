"""Measure activation precision one projection at a time on a fixed schedule."""

from collections import Counter
from dataclasses import replace
from itertools import combinations

from .deployment import with_layout
from .graph_resources import with_mixed_activations
from .model_types import RECURRENT_CELLS
from .recurrent_schedule import MIXED_MAX_WIDTH


def _matrices(deployment):
    """Keep shared tensors and fused or externally encoded inputs on their proven paths."""
    spec, layout = deployment.spec, deployment.layout
    graph = layout.plan
    nodes = spec.metadata["nodes"]
    uses = Counter(key for n in nodes for key in n["params"].values())
    shared = set(graph.reused) | set(graph.reused.values())
    matrices = {}
    for index, node in enumerate(nodes):
        if node["op"] not in RECURRENT_CELLS and node["op"] != "linear":
            continue
        for role, key in node["params"].items():
            if not role.startswith("weight") or key not in layout.kinds[1]:
                continue
            kind = ("linear" if role == "weight" else
                    "feedback" if role.startswith("weight_hh") else "input")
            width = spec.arrays[key].shape[1]
            item = dict(node=node["name"], role=role, kind=kind, width=width)
            matrices[key] = item
            if uses[key] != 1:
                item["skip"] = "shared_parameter"
            elif width > MIXED_MAX_WIDTH:
                item["skip"] = "int32_accumulator_limit"
            elif kind == "linear" and (
                    index in shared or index in graph.fused or index in graph.dense_rows
                    or index in graph.q28 or index in graph.encoded_inputs
                    or (graph.direct_input and index == graph.input_consumer)):
                item["skip"] = "shared_or_fused_codes"
    return matrices


def _subsets(matrices):
    """Exhaust three sites. Bound deeper graphs to twelve extra compilations."""
    keys = [k for k, item in matrices.items() if "skip" not in item]
    if len(keys) <= 3:
        for count in range(1, len(keys) + 1):
            yield from combinations(keys, count)
        return
    if len(keys) <= 8:
        for key in keys:
            yield (key,)
    for kind in ("input", "feedback", "linear"):
        group = tuple(k for k in keys if matrices[k]["kind"] == kind)
        if group:
            yield group
    yield tuple(keys)


def promote(base, keys):
    """Bind a measured set of INT16 activation sites to the original operator plan."""
    layout = with_mixed_activations(base.spec, base.options.precision, base.layout, keys)
    candidate = with_layout(base, layout, base.options)
    if "optimization" in base.memory:
        schedule = dict(base.memory["optimization"], scope="Schedule before calibration. "
                        "See weight_matching.sensitivity for the final precision and workspace.")
        candidate = replace(candidate, memory=dict(candidate.memory, optimization=schedule))
    return candidate


def candidates(base, report):
    """Recompute the complete workspace, including live states, before compiling."""
    matrices = _matrices(base)
    eligible = sum("skip" not in item for item in matrices.values())
    report.update(matrices=matrices, weight_bits=8, activation_bits=[8, 16],
                  baseline_workspace_bytes=base.budget["workspace_bytes_aligned"],
                  excluded=[], search="exhaustive" if eligible <= 3 else "bounded_groups")
    for keys in dict.fromkeys(_subsets(matrices)):
        candidate = promote(base, keys)
        if not candidate.fits_budget:
            report["excluded"].append(dict(matrices=list(keys), reason="budget",
                                           workspace_bytes=candidate.budget["workspace_bytes_aligned"]))
            continue
        yield candidate


def summarize(report, trials, chosen):
    """Report single-site deltas separately from effects of combined promotions."""
    base = trials[report["weight_trial"]]
    for i in range(report["first_mixed_trial"], report["first_refit_trial"]):
        trial = trials[i]
        keys = trial["int16_activations"]
        if len(keys) != 1:
            continue
        item = report["matrices"][keys[0]]
        item.update(trial=i, fit_rmse_reduction=base["fit_rmse"] - trial["fit_rmse"],
                    holdout_rmse_reduction=base["holdout_rmse"] - trial["holdout_rmse"],
                    extra_workspace_bytes=trial["workspace_bytes"] - base["workspace_bytes"])
    report.update(selected_matrices=trials[chosen]["int16_activations"],
                  selected_workspace_bytes=trials[chosen]["workspace_bytes"])
