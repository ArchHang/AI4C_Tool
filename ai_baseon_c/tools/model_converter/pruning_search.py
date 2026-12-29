"""Bounded INT8 pruning search. Uses only internally generated C programs."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path

import numpy as np
from torch import Tensor

from . import deployment, host_check, pruning_regions
from .model_types import ConversionError, ModelSpec
from .pruning_regions import Edit


@dataclass(frozen=True)
class Replay:
    scores: np.ndarray
    parameters: int
    workspace: int
    indexed: tuple[str, ...]


def replay(spec: ModelSpec, frames: np.ndarray, work: Path, *, floating: bool = False) -> Replay:
    """Run the same dynamic INT8 configuration required for the final export."""
    from . import graph_emit
    from .diagnostics import _compiler

    options = deployment.DeploymentOptions(precision="fp32" if floating else "int8",
                                           q28=not floating, optimize="flash")
    plan = deployment.plan_deployment(spec, options)
    folder = work / "program"
    manifest = graph_emit.emit_graph(plan, folder)
    entry = "run_fp32" if floating else "run_quantized"
    scores, size = host_check._run(_compiler(), folder, plan, work, frames, entry)
    if size != plan.budget["workspace_bytes_aligned"]:
        raise ConversionError("C workspace differs from pruning plan")
    layers = manifest.get("indexed_pointwise", {}).get("layers", {})
    return Replay(scores, plan.budget["parameter_bytes"], plan.budget["ram_required_bytes"],
                  tuple(sorted(layers)))


def encoded(spec: ModelSpec, edits: tuple[Edit, ...], run: Replay) -> bool:
    """A mask is only a sparse execution option when all intended layers are indexed."""
    nodes = spec.metadata["nodes"]
    return all(nodes[i]["name"] in run.indexed
               for edit in edits if edit.method != "channels" for i in edit.sites)


def profile(spec: ModelSpec, source: dict[str, Tensor], gram: dict[int, Tensor],
            groups: list[list[Edit]], frames: np.ndarray, work: Path) -> dict[str, Replay]:
    """Measure single-edit effects. Only original versions see both sample partitions."""
    search = frames[:len(frames) // 2]
    runs = {"dense": replay(spec, frames, work), "fp32": replay(spec, frames, work, floating=True)}
    for group in groups:
        for edit in group:
            candidate, _ = pruning_regions.apply(spec, source, gram, (edit,))
            trial = replay(candidate, search, work)
            if encoded(candidate, (edit,), trial):
                runs[edit.key] = trial
    return runs


@dataclass(frozen=True)
class PruningPolicy:
    """Explicit deployment constraints. Parameter budget excludes the firmware."""

    processor: str
    parameter_bytes: int
    workspace_bytes: int
    max_top1_drop: float
    max_relative_l2: float

    def __post_init__(self) -> None:
        if not isinstance(self.processor, str) or self.processor not in ("cortex-a35", "cortex-m7"):
            raise ConversionError("Choose a profiled core: cortex-a35 or cortex-m7")
        if any(type(n) is not int or n <= 0 for n in (self.parameter_bytes, self.workspace_bytes)):
            raise ConversionError("Specify positive byte limits for parameters and workspace")
        for value in (self.max_top1_drop, self.max_relative_l2):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ConversionError("Pruning error limits must be finite fractions in [0, 1]")


def metrics(scores: np.ndarray, base: np.ndarray, reference: np.ndarray, y: np.ndarray) -> dict:
    """Normalized score change and net loss of correct decisions, in fractions."""
    value = scores.astype(np.float64)
    norm = np.linalg.norm(base.astype(np.float64))
    scale = max(float(norm), float(np.finfo(np.float32).tiny))
    return dict(relative_l2=float(np.linalg.norm(value - base) / scale),
                top1_drop=float(((base.argmax(1) == y).sum() - (scores.argmax(1) == y).sum()) / len(y)),
                correct=int((scores.argmax(1) == y).sum()),
                fp32_rmse=float(np.sqrt(np.square(value - reference).mean())))


def fits(score: dict, policy: PruningPolicy) -> bool:
    return (score["relative_l2"] <= policy.max_relative_l2
            and score["top1_drop"] <= policy.max_top1_drop)


Rank = tuple[tuple, tuple[Edit, ...], dict]


def ranking(groups: list[list[Edit]], runs: dict[str, Replay], labels: np.ndarray,
            policy: PruningPolicy, *, mac_only: bool = False, ignore_error: bool = False) -> list[Rank]:
    """Rank predicted combinations. No predicted decision can authorize publication."""
    base = runs["dense"]
    count = len(labels) // 2
    reference = runs["fp32"].scores[:count]
    origin = base.scores[:count].astype(np.float64)
    delta = {k: v.scores[:count] - origin for k, v in runs.items() if k not in ("dense", "fp32")}
    choices = [[None] + [edit for edit in group if edit.key in runs] for group in groups]
    result = []
    # Errors from different layers are signed vectors, not independent variances.
    # Keep cross terms for the shortlist; full replay resolves nonlinear interactions.
    if origin.size * int(np.prod([len(g) for g in choices])) > 512_000_000:
        raise ConversionError("Reduce validation rows to fit the bounded pruning search")
    for row in itertools.product(*choices):
        edits = tuple(item for item in row if item is not None)
        size = base.parameters + sum(runs[e.key].parameters - base.parameters for e in edits)
        if size > policy.parameter_bytes:
            continue
        estimate = origin.copy()
        for edit in edits:
            estimate += delta[edit.key]
        score = metrics(estimate, origin, reference, labels[:count])
        if not ignore_error and not fits(score, policy):
            continue
        macs = sum(e.macs_saved for e in edits)
        cycles = sum(e.a35 if policy.processor == "cortex-a35" else e.m7 for e in edits)
        cost = macs if mac_only else cycles
        order = (-cost, score["relative_l2"] if not ignore_error else 0, size, tuple(e.key for e in edits))
        info = dict(edits=[e.key for e in edits], predicted_cycles_saved=cycles, macs_saved=macs,
                    estimated_parameters=size, estimated=score)
        result.append((order, edits, info))
    return sorted(result, key=lambda item: item[0])
