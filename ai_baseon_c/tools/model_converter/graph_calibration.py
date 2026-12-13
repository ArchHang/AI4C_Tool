"""Representative-data PTQ for validated, fixed-shape, feed-forward graphs."""

from collections import Counter
import hashlib
from math import prod
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from .graph_plan import AFFINE, VIEWS, GraphPlan
from .quantization import INT8, QuantizationFormat
from .schema import ConversionError, GRAPH_INT8_POINTWISE, ModelSpec


def scale_counts(spec: ModelSpec, plan: GraphPlan, precision: str) -> dict[int, int]:
    """Determine the exact constant payload without reading calibration data."""
    if precision == "fp32":
        raise ConversionError("Static calibration requires a quantized entry")
    targets = AFFINE if precision == "int16" else AFFINE | GRAPH_INT8_POINTWISE
    counts = {}
    for i, node in enumerate(spec.metadata["nodes"]):
        op = node["op"]
        if op in ("rnn", "lstm", "recurrent_view"):
            raise ConversionError("Recurrent graphs require dynamic activation quantization")
        if op in targets and i not in plan.floating:
            counts[i] = node["attrs"]["groups"] if i in plan.per_channel else 1
    return counts


def _samples(spec, path, limit):
    from .input_data import MAX_SAMPLES, _numpy_data

    if type(limit) is not int or not 1 <= limit <= MAX_SAMPLES:
        raise ConversionError(f"calibration_samples must be in [1, {MAX_SAMPLES}]")
    if not path:
        raise ConversionError("Static calibration requires representative training data")
    path = Path(path).expanduser()
    if path.suffix.lower() not in (".npy", ".npz") or not path.is_file():
        raise ConversionError("Graph calibration requires an existing .npy or .npz file")
    try:
        frames, _ = _numpy_data(path, spec, limit)
    except ConversionError:
        raise
    except (OSError, ValueError, TypeError, EOFError, KeyError,
            RuntimeError, zipfile.BadZipFile) as error:
        raise ConversionError(f"Cannot read calibration data: {error}") from error

    # Replay one example at a time. Bound both intermediate tensors and dense work.
    size = spec.dimensions["input_elements"]
    work = 0
    for node in spec.metadata["nodes"]:
        count = prod(node["shape"])
        size += count
        if node["op"] in AFFINE:
            shape = spec.arrays[node["params"]["weight"]].shape
            count *= prod(shape[1:])
        elif "kernel_size" in node["attrs"]:
            count *= prod(node["attrs"]["kernel_size"])
        work += count
    if size > 64 * 1024**2 or work * len(frames) > 24_000_000_000:
        raise ConversionError("Calibration exceeds the CPU budget. Reduce calibration_samples.")
    return frames


def _evaluate(node, values, arrays):
    """Replay only the allowlisted IR. Never deserialize or invoke model code."""
    op, attrs = node["op"], node["attrs"]
    x = values[0]
    params = {role: arrays[key] for role, key in node["params"].items()}
    if op in VIEWS:
        return x.reshape(node["shape"])
    if op == "permute":
        return x.permute(attrs["dims"])
    if op == "tensor_slice":
        indices = tuple(
            start if drop else slice(start, start + step * size, step)
            for start, size, step, drop in zip(
                attrs["starts"], attrs["sizes"], attrs["steps"], attrs["drop"]
            )
        )
        return x[indices]
    if op == "concat":
        return torch.cat(values, dim=attrs["dim"])
    if op in ("add", "mul"):
        other = values[1] if len(values) > 1 else params.get("other", attrs.get("scalar"))
        return x + other if op == "add" else x * other
    if op == "batchnorm":
        shape = (1, -1) + (1,) * (x.ndim - 2)
        return x * params["scale"].view(shape) + params["offset"].view(shape)
    if op == "avgpool1d":
        attrs = {k: v for k, v in attrs.items() if k != "divisor_override"}
    return _FUNCTIONS[op](x, **params, **attrs)


_FUNCTIONS = {
    "conv1d": F.conv1d, "conv2d": F.conv2d, "linear": F.linear,
    "maxpool1d": F.max_pool1d, "maxpool2d": F.max_pool2d,
    "avgpool1d": F.avg_pool1d, "avgpool2d": F.avg_pool2d,
    "adaptiveavgpool1d": F.adaptive_avg_pool1d,
    "adaptiveavgpool2d": F.adaptive_avg_pool2d,
    "abs": torch.abs, "relu": F.relu, "relu6": F.relu6,
    "sigmoid": torch.sigmoid, "tanh": torch.tanh, "silu": F.silu,
    "hardswish": F.hardswish, "hardsigmoid": F.hardsigmoid,
    "leaky_relu": F.leaky_relu, "gelu": F.gelu, "softplus": F.softplus,
}


@torch.inference_mode()
def calibrate_graph(spec: ModelSpec, counts: dict[int, int], path: Path | str,
                    limit: int, scale: float, zero_point: int,
                    output_peaks: dict[int, float] | None = None,
                    lookup_inputs: dict[int, list] | None = None, *,
                    numeric: QuantizationFormat = INT8) -> tuple[dict, dict]:
    """Track node inputs and optional integer-region peaks in the same pass."""
    frames = _samples(spec, path, limit)
    nodes = spec.metadata["nodes"]
    arrays = {key: torch.from_numpy(value) for key, value in spec.arrays.items()}
    peaks = {i: torch.zeros(n, dtype=torch.float32) for i, n in counts.items()}
    input_shape = spec.dimensions["input_shape"]
    uses = Counter(source for node in nodes for source in node["inputs"])
    # Bound lookup-grid training memory independently of activation shapes.
    budget = min(4096, 2_000_000 // max(1, len(lookup_inputs or {})))
    per_frame = max(1, budget // len(frames))
    for sample, frame in enumerate(frames):
        x = torch.from_numpy(frame.reshape(input_shape))
        if x.dtype == torch.uint8:
            x = (x.float() - zero_point) * float(scale)
        if not torch.isfinite(x).all():
            raise ConversionError("Decoded calibration input exceeds FP32 range")
        live, remaining = {-1: x}, uses.copy()
        for i, node in enumerate(nodes):
            values = [live[j] for j in node["inputs"]]
            if i in peaks:
                magnitude = values[0].abs().reshape(counts[i], -1).amax(dim=1)
                torch.maximum(peaks[i], magnitude, out=peaks[i])
            try:
                y = _evaluate(node, values, arrays)
            except (RuntimeError, KeyError, ValueError, TypeError, OverflowError) as error:
                raise ConversionError(f"Cannot calibrate {node['name']}: {error}") from error
            if list(y.shape) != node["shape"] or not torch.isfinite(y).all():
                raise ConversionError(f"Invalid calibration output at {node['name']}, sample {sample}")
            if output_peaks is not None and i in output_peaks:
                output_peaks[i] = max(output_peaks[i], float(y.abs().max()))
            if lookup_inputs and i in lookup_inputs and sample * per_frame < budget:
                src = values[0].reshape(-1)
                stride = max(1, (src.numel() + per_frame - 1) // per_frame)
                lookup_inputs[i].append(src[sample % stride::stride].numpy().copy())
            live[i] = y
            for j in node["inputs"]:
                remaining[j] -= 1
                if not remaining[j]:
                    del live[j]
    if not np.any(frames != (zero_point if frames.dtype == np.uint8 else 0)):
        raise ConversionError("All calibration inputs decode to zero")
    steps = {i: (peak / numeric.limit).clamp_min(1e-12).numpy() for i, peak in peaks.items()}
    return steps, {
        "method": "minmax", "samples": len(frames),
        "input_dtype": str(frames.dtype),
        "selected_input_sha256": hashlib.sha256(memoryview(frames).cast("B")).hexdigest(),
        "input_scales": {nodes[i]["name"]: v.tolist() for i, v in steps.items()},
        "zero_range_channels": sum(int((p == 0).sum()) for p in peaks.values()),
        "reference": f"FP32 graph, symmetric signed {numeric.name.upper()}, nearest even, saturation",
    }
