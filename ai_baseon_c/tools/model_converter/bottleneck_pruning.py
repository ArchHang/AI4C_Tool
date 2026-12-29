"""Prune isolated expansion channels in validated SE inverted residual blocks."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from math import prod
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch import Tensor

from .graph_calibration import _evaluate
from .graph_ir import _save_graph, parse_graph
from .input_data import _numpy_data
from .loaders import load_checkpoint
from .model_types import ConversionError, ModelSpec

_BLOCK = (
    "conv2d", "batchnorm", "hardswish", "conv2d", "batchnorm", "hardswish",
    "adaptiveavgpool2d", "conv2d", "relu", "conv2d", "hardsigmoid", "mul",
    "conv2d", "batchnorm",
)
_PREFIX = frozenset(_BLOCK) | {"add", "relu6", "maxpool2d", "avgpool2d"}
# Logical nodes of the hidden tensor, excluding the reduced SE dimension.
_HIDDEN = (0, 1, 2, 3, 4, 5, 6, 9, 10, 11)


def _candidates(spec: ModelSpec) -> list[int]:
    """Reject additional consumers, shared parameters and unexpected branch topology."""
    nodes = spec.metadata["nodes"]
    readers = Counter(i for node in nodes for i in node["inputs"])
    uses = Counter(p for node in nodes for p in node["params"].values())
    starts = []
    for start in range(len(nodes) - len(_BLOCK) + 1):
        block = nodes[start:start + len(_BLOCK)]
        if tuple(n["op"] for n in block) != _BLOCK:
            continue
        if any(n["inputs"] != [start + j - 1] for j, n in enumerate(block) if j not in (0, 11)):
            continue
        if sorted(block[11]["inputs"]) != [start + 5, start + 10]:
            continue
        if any(readers[start + j] != (2 if j == 5 else 1) for j in range(12)):
            continue
        if any(uses[key] > 1 for node in block for key in node["params"].values()):
            continue

        channels = block[0]["shape"][1]
        if (channels < 192 or channels > 1024 or channels % 8
                or any(block[j]["shape"][1] != channels for j in _HIDDEN)
                or block[3]["attrs"]["groups"] != channels or block[6]["shape"][2:] != [1, 1]):
            continue
        if any(block[j]["attrs"]["groups"] != 1
               or spec.arrays[block[j]["params"]["weight"]].shape[2:] != (1, 1)
               for j in (0, 7, 9, 12)):
            continue
        starts.append(start)
    return starts


def _statistics(spec: ModelSpec, state: dict[str, Tensor], starts: list[int],
                samples: np.ndarray, device: str, *, extra: tuple[int, ...] = ()) -> dict[int, Tensor]:
    """Share one prefix traversal for SE gates, projections and optional pointwise inputs."""
    targets = {i + j for i in starts for j in (6, 11)}.union(extra)
    prefix = spec.metadata["nodes"][:max(targets) + 1]
    if any(node["op"] not in _PREFIX for node in prefix):
        raise ConversionError("Pruning requires a batch-independent convolutional prefix")
    elements = sum(prod(n["shape"]) for n in prefix)
    moments = sum(prefix[i]["shape"][1] ** 2 for i in targets)
    work = sum(prod(n["shape"]) * prod(state[n["params"]["weight"]].shape[1:])
               for n in prefix if n["op"] == "conv2d")
    work += sum(prod(prefix[i]["shape"]) * prefix[i]["shape"][1] for i in targets)
    if (elements > 8_000_000 or moments > 8_000_000 or work * len(samples) > 128_000_000_000
            or sum(t.numel() for t in state.values()) > 32_000_000):
        raise ConversionError("Bottleneck fitting exceeds the analysis budget")

    arrays = {k: t.to(device) for k, t in state.items()}
    gram: dict[int, Tensor] = {}
    for batch in torch.from_numpy(samples).split(10):
        values = {-1: batch.to(device)}
        for i, node in enumerate(prefix):
            x = _evaluate(node, [values[j] for j in node["inputs"]], arrays)
            values[i] = x
            if i in targets:
                rows = x.movedim(1, -1).reshape(-1, x.size(1)).double()
                current = rows.T @ rows
                gram[i] = current if i not in gram else gram[i] + current
    result = {i: g.cpu() for i, g in gram.items()}
    if any(not torch.isfinite(g).all() for g in result.values()):
        raise ConversionError("Non-finite activations in calibration data")
    return result


def _importance(gram: Tensor, weight: Tensor) -> Tensor:
    """Scale each column norm by the observed RMS of its input."""
    score = gram.diagonal().sqrt() * weight.flatten(1).double().norm(dim=0)
    if not torch.isfinite(score).all() or score.sum() <= 0:
        raise ConversionError("Insufficient signal to rank hidden channels")
    return score / score.mean()


def _reconstruct(gram: Tensor, weight: Tensor, keep: Tensor, drop: Tensor) -> Tensor:
    """Ridge regression of omitted inputs on retained ones, folded into the weights."""
    retained = gram[keep][:, keep]
    cross = gram[keep][:, drop]
    penalty = retained.diagonal().mean().clamp_min(1.0e-10) * 0.01
    mapping = torch.linalg.solve(retained + penalty * torch.eye(len(keep), dtype=gram.dtype), cross)
    correction = weight[:, drop, 0, 0].double() @ mapping.T
    updated = weight.index_select(1, keep)
    updated[:, :, 0, 0] += correction.float()
    if not torch.isfinite(updated).all():
        raise ConversionError("Reconstructed projection is out of range")
    return updated


def _reduce(block: list[dict], state: dict[str, Tensor], gate: Tensor,
            projection: Tensor, amount: float) -> dict:
    """Keep residual and SE reduction widths unchanged while shrinking the expansion."""
    def key(j: int, role: str = "weight") -> str:
        return block[j]["params"][role]

    channels = block[0]["shape"][1]
    effective = state[key(12)] * state[key(13, "scale")][:, None, None, None]
    score = _importance(projection, effective) + 0.25 * _importance(gate, state[key(7)])
    count = int(channels * amount / 8) * 8
    drop = torch.argsort(score, stable=True)[:count]
    keep = torch.arange(channels)[~torch.isin(torch.arange(channels), drop)]

    for j, gram in ((7, gate), (12, projection)):
        state[key(j)] = _reconstruct(gram, state[key(j)], keep, drop)
    for j in (0, 1, 3, 4, 9):
        for param in block[j]["params"].values():
            state[param] = state[param].index_select(0, keep)
    for j in _HIDDEN:
        shape = block[j]["shape"]
        block[j]["shape"] = [shape[0], len(keep), *shape[2:]]
    block[3]["attrs"] = dict(block[3]["attrs"], groups=len(keep))
    return dict(name=block[0]["name"], before=channels, after=len(keep), removed=drop.tolist())


@torch.no_grad()
def prune_bottlenecks(checkpoint: str | Path, destination: str | Path, samples: str | Path | list[Path], *,
                      amount: float = 0.125, max_samples: int = 128, device: str = "cpu") -> dict:
    """Create a separate pruned graph. Supply preprocessed FP32 training inputs, never test data."""
    target = Path(destination)
    sources = [Path(path) for path in samples] if isinstance(samples, list) else [Path(samples)]
    if target.exists() or target.is_symlink() or target.suffix.lower() != ".pth":
        raise ConversionError("Choose a new .pth output file")
    if (not 1 <= len(sources) <= 16
            or any(source.suffix.lower() not in (".npy", ".npz") or not source.is_file()
                   for source in sources)):
        raise ConversionError("Provide .npy or .npz training inputs")
    if type(amount) not in (int, float) or not 0.0625 <= amount <= 0.25:
        raise ConversionError("Expansion channel removal must be in [0.0625, 0.25]")
    if type(max_samples) is not int or not 1 <= max_samples <= 512:
        raise ConversionError("max_samples must be in [1, 512]")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ConversionError("Select cpu or an available cuda device")

    state, metadata, digest = load_checkpoint(checkpoint)
    metadata = deepcopy(metadata)
    spec = parse_graph(state, metadata)
    if len(spec.dimensions["input_shape"]) != 4 or spec.dimensions["input_shape"][0] != 1:
        raise ConversionError("Expected a single NCHW image input")
    starts = _candidates(spec)
    if not starts:
        raise ConversionError("No isolated SE expansion blocks eligible for channel pruning")
    if spec.dimensions["input_elements"] * max_samples > 80_000_000:
        raise ConversionError("Reduce max_samples to fit the calibration budget")
    shards = []
    remaining = max_samples
    for path in sources:
        try:
            batch, _ = _numpy_data(path, spec, remaining)
        except ConversionError:
            raise
        except (OSError, ValueError, TypeError, EOFError, KeyError, zipfile.BadZipFile) as exc:
            raise ConversionError(f"Invalid pruning input file: {path}") from exc
        if batch.dtype != np.float32 or not len(batch):
            raise ConversionError("Provide floating-point samples in the original model input domain")
        shards.append(batch)
        remaining -= len(batch)
        if not remaining:
            break
    frames = np.concatenate(shards) if len(shards) > 1 else shards[0]
    del shards
    if not np.isfinite(frames).all():
        raise ConversionError("Non-finite pruning samples")
    gram = _statistics(spec, state, starts, frames, device)
    nodes = metadata["nodes"]
    changes = [_reduce(nodes[i:i + len(_BLOCK)], state, gram[i + 6], gram[i + 11], amount)
               for i in starts]

    parse_graph(state, metadata)
    _save_graph(state, metadata, target)
    return dict(checkpoint_sha256=digest, samples=len(frames), blocks=changes)
