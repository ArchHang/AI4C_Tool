"""Opt-in, host-verified joint pruning for single-input classification graphs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import prod
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import torch

from . import deployment, host_check, pruning_regions, pruning_search
from .api import convert_checkpoint
from .graph_ir import _save_graph, parse_graph
from .input_data import _numpy_data
from .loaders import load_checkpoint
from .model_types import ConversionError, ModelSpec
from .pruning_regions import Edit
from .pruning_search import PruningPolicy, Rank, Replay


def _data(path: Path, spec: ModelSpec, limit: int) -> tuple[np.ndarray, np.ndarray | None]:
    if not path.is_file() or path.suffix.lower() not in (".npz", ".npy"):
        raise ConversionError("Expected a local NumPy pruning dataset")
    try:
        x, y = _numpy_data(path, spec, limit)
    except ConversionError:
        raise
    except (OSError, EOFError, KeyError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        raise ConversionError(f"Invalid pruning dataset: {path}") from exc
    if x.dtype != np.float32 or not len(x):
        raise ConversionError("Supply preprocessed floating-point tensors")
    return x, y


def _datasets(fit: str | Path | list[Path], validation: str | Path,
              spec: ModelSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sources = [Path(p) for p in fit] if isinstance(fit, list) else [Path(fit)]
    if not 1 <= len(sources) <= 16:
        raise ConversionError("Provide 1 to 16 fitting shards")
    if len({p.resolve() for p in [*sources, Path(validation)]}) != len(sources) + 1:
        raise ConversionError("Separate the fitting and validation files")
    inputs = spec.dimensions["input_elements"]
    max_frames = min(512, 80_000_000 // inputs)
    limit = min(512, 48_000_000 // inputs, 512_000 // spec.dimensions["num_classes"])
    if not max_frames or limit < 32:
        raise ConversionError("Pruning search exceeds the host memory limits")
    chunks = []
    for path in sources:
        batch, _ = _data(path, spec, max_frames)
        chunks.append(batch)
        max_frames -= len(batch)
        if not max_frames:
            break
    train = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    del chunks
    x, labels = _data(Path(validation), spec, limit + 1)
    if len(x) > limit:
        raise ConversionError(f"Supply at most {limit} validation rows for this graph")
    if labels is None or len(x) < 32 or len(x) % 2:
        raise ConversionError("Supply an even number of at least 32 labeled validation samples")
    # Match after normalization to float32 so copies in different containers cannot leak.
    fit_keys = {host_check._digest(row) for row in train}
    keys = [host_check._digest(row) for row in x]
    half = len(keys) // 2
    if fit_keys.intersection(keys) or set(keys[:half]).intersection(keys[half:]):
        raise ConversionError("Fitting, ranking and veto samples must be disjoint")
    return train, x, labels


def _resources(trial: Replay, policy: PruningPolicy) -> bool:
    return trial.parameters <= policy.parameter_bytes and trial.workspace <= policy.workspace_bytes


@dataclass(frozen=True)
class _Problem:
    spec: ModelSpec
    state: dict[str, torch.Tensor]
    gram: dict[int, torch.Tensor]
    frames: np.ndarray
    labels: np.ndarray
    policy: PruningPolicy
    work: Path


def _checked_choice(problem: _Problem, runs: dict[str, Replay], ranked: list[Rank],
                    report: dict) -> tuple[ModelSpec, dict[str, torch.Tensor], Replay]:
    """Protect the veto partition. A failed veto can only restore the original graph."""
    frames, labels, policy = problem.frames, problem.labels, problem.policy
    count = len(labels) // 2
    base = runs["dense"]
    floats = runs["fp32"].scores
    attempts = report["checks"]
    for _, edits, info in ranked[:8]:
        if not edits:
            break
        candidate, weights = pruning_regions.apply(problem.spec, problem.state, problem.gram, edits)
        trial = pruning_search.replay(candidate, frames, problem.work)
        score = pruning_search.metrics(trial.scores[:count], base.scores[:count],
                                       floats[:count], labels[:count])
        check = dict(info, observed=score, parameters=trial.parameters, workspace=trial.workspace)
        attempts.append(check)
        if not pruning_search.encoded(candidate, edits, trial) or not _resources(trial, policy):
            check["rejected"] = "resources_or_encoding"
            continue
        if not pruning_search.fits(score, policy):
            check["rejected"] = "combined_error"
            continue

        veto = pruning_search.metrics(trial.scores[count:], base.scores[count:],
                                      floats[count:], labels[count:])
        check["veto"] = veto
        if pruning_search.fits(veto, policy):
            report["selected"] = info["edits"]
            return candidate, weights, trial
        check["rejected"] = "veto"
        break

    if not _resources(base, policy):
        raise ConversionError("No verified pruning plan meets the parameter, RAM and error limits")
    report["selected"] = []
    return problem.spec, problem.state, base


def _probe_report(groups: list[list[Edit]], runs: dict[str, Replay], labels: np.ndarray) -> list[dict]:
    output = []
    n = len(labels) // 2
    for group in groups:
        for edit in group:
            record = dict(key=edit.key, **asdict(edit))
            if edit.key not in runs:
                record["excluded"] = "sparse_kernel_inactive"
            else:
                trial = runs[edit.key]
                record["score"] = pruning_search.metrics(
                    trial.scores, runs["dense"].scores[:n], runs["fp32"].scores[:n], labels[:n])
                record.update(parameters=trial.parameters, workspace=trial.workspace)
            output.append(record)
    return output


@torch.no_grad()
def convert_pruned_checkpoint(checkpoint: str | Path, output_dir: str | Path, *,
                              fit: str | Path | list[Path], validation: str | Path,
                              policy: PruningPolicy, device: str = "cpu") -> dict:
    """Export a new dynamic INT8 C package after budgeted classification search.

    Args:
        checkpoint: Data-only single-input AI4C graph with a single class vector.
        output_dir: New directory. Includes selected.pth and pruning.json.
        fit: Preprocessed floating-point .npy or .npz shards, up to 512 training samples.
        validation: Independent .npz with inputs and integer labels. Ranking sees the first
            half. The second half can only veto the first passing reconstructed graph.
        policy: Explicit core, byte ceilings and tolerated fractional errors.
        device: CPU or CUDA for fitting only. Replay requires native GCC.

    Returns:
        The decision report. The original model and normal export defaults are unchanged.

    Raises:
        ConversionError: Invalid graph, missing data, infeasible limits or failed C replay.
    """
    if not isinstance(policy, PruningPolicy):
        raise ConversionError("Specify a PruningPolicy")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ConversionError("Select cpu or an available cuda device")
    state, metadata, digest = load_checkpoint(checkpoint)
    spec = parse_graph(state, metadata)
    dims = spec.dimensions
    if ("ports" in metadata or len(dims["input_shape"]) != 4 or dims["input_shape"][0] != 1
            or len(dims["output_shape"]) != 2 or dims["output_shape"][0] != 1
            or dims["num_classes"] < 2):
        raise ConversionError("Pruning requires one NCHW input and one class vector")
    if (sum(prod(node["shape"]) for node in metadata["nodes"]) > 8_000_000
            or sum(t.numel() for t in state.values()) > 32_000_000):
        raise ConversionError("Graph exceeds the bounded pruning replay size")
    groups = pruning_regions.regions(spec)
    from .diagnostics import _compiler
    from .publication import staged_export

    with staged_export(output_dir, allow_existing=False) as destination, TemporaryDirectory() as tmp:
        work = Path(tmp)
        train, x, y = _datasets(fit, validation, spec)
        report = dict(format="ai4c_pruning_v1", checkpoint_sha256=digest, policy=asdict(policy),
                      fit_samples=len(train), validation_samples=len(x), device=device, checks=[],
                      fit_sha256=host_check._digest(train), validation_sha256=host_check._digest(x),
                      labels_sha256=host_check._digest(y))
        gram = pruning_regions.moments(spec, state, groups, train, device)
        del train
        runs = pruning_search.profile(spec, state, gram, groups, x, work)
        ranked = pruning_search.ranking(groups, runs, y, policy)
        report.update(probes=_probe_report(groups, runs, y), estimated_feasible=len(ranked))
        report.update(baseline_parameters=runs["dense"].parameters,
                      baseline_workspace=runs["dense"].workspace,
                      combination_count=prod(len(g) + 1 for g in groups))
        problem = _Problem(spec, state, gram, x, y, policy, work)
        selected, weights, run = _checked_choice(problem, runs, ranked, report)

        saved = destination / "selected.pth"
        _save_graph(weights, selected.metadata, saved)
        result = convert_checkpoint(saved, destination, precision="int8", optimize="flash",
                                    bundle_runtime=True, q28=True, runtime_target="auto",
                                    flash_budget_bytes=policy.parameter_bytes,
                                    ram_budget_bytes=policy.workspace_bytes)
        if (run.parameters != result["parameter_bytes"]
                or run.workspace != result["model_budget"]["ram_required_bytes"]
                or run.indexed != tuple(sorted(result.get("indexed_pointwise", {}).get("layers", {})))):
            raise ConversionError("Published execution plan differs from verified candidate")
        # The actual package also carries a target-side workspace-size assertion.
        # Replay it after serializing and reloading the selected graph.
        final_plan = deployment.plan_deployment(selected, deployment.DeploymentOptions(
            precision="int8", q28=True, optimize="flash", bundle_runtime=True,
            flash_budget_bytes=policy.parameter_bytes, ram_budget_bytes=policy.workspace_bytes))
        actual, size = host_check._run(_compiler(), destination, final_plan, work, x, "run_quantized")
        if size != run.workspace or actual.tobytes() != run.scores.tobytes():
            raise ConversionError("Exported C differs from verified pruning replay")
        report.update(selected_sha256=result["checkpoint_sha256"], parameters=run.parameters,
                      workspace=run.workspace, indexed=run.indexed,
                      scores_sha256=host_check._digest(run.scores))
        (destination / "pruning.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
