"""Representative-data PTQ for validated, fixed-shape, feed-forward graphs."""

from collections import Counter
import hashlib
from math import prod
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from .graph_ops import AFFINE, BINARY, VIEWS
from .graph_plan import GraphPlan
from .model_types import RECURRENT_CELLS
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
        if op in RECURRENT_CELLS or op == "recurrent_view":
            raise ConversionError("Recurrent graphs require dynamic activation quantization")
        if op in targets and i not in plan.floating:
            counts[i] = node["attrs"]["groups"] if i in plan.per_channel else 1
    return counts


def _samples(spec, path, limit, *, with_labels=False):
    from .input_data import MAX_SAMPLES, _numpy_data

    if type(limit) is not int or not 1 <= limit <= MAX_SAMPLES:
        raise ConversionError(f"calibration_samples must be in [1, {MAX_SAMPLES}]")
    if not path:
        raise ConversionError("Calibration requires representative training data")
    path = Path(path).expanduser()
    if path.suffix.lower() not in (".npy", ".npz") or not path.is_file():
        raise ConversionError("Graph calibration requires an existing .npy or .npz file")
    try:
        frames, labels = _numpy_data(path, spec, limit)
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
        elif node["op"] in RECURRENT_CELLS:
            count += node["attrs"]["steps"] * sum(
                spec.arrays[key].size for role, key in node["params"].items()
                if role.startswith("weight_")
            )
        elif "kernel_size" in node["attrs"]:
            count *= prod(node["attrs"]["kernel_size"])
        work += count
    if size > 64 * 1024**2 or work * len(frames) > 24_000_000_000:
        raise ConversionError("Calibration exceeds the CPU budget. Reduce calibration_samples.")
    return (frames, labels) if with_labels else frames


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
    if op in BINARY:
        other = values[1] if len(values) > 1 else params.get("other", attrs.get("scalar"))
        if op in ("sub", "rsub"):
            return x - other if op == "sub" else other - x
        return x + other if op == "add" else x * other
    if op == "where":
        compare = getattr(torch, attrs["compare"])
        return torch.where(compare(x, attrs["threshold"]), values[1], values[2])
    if op == "batchnorm":
        shape = (1, -1) + (1,) * (x.ndim - 2)
        return x * params["scale"].view(shape) + params["offset"].view(shape)
    if op == "avgpool1d":
        attrs = {k: v for k, v in attrs.items() if k != "divisor_override"}
    return _FUNCTIONS[op](x, **params, **attrs)


_FUNCTIONS = {
    "clamp": torch.clamp, "neg": torch.neg,
    "groupnorm": F.group_norm, "layernorm": F.layer_norm,
    "resize": F.interpolate, "pad": F.pad,
    "conv1d": F.conv1d, "conv2d": F.conv2d, "linear": F.linear,
    "maxpool1d": F.max_pool1d, "maxpool2d": F.max_pool2d,
    "avgpool1d": F.avg_pool1d, "avgpool2d": F.avg_pool2d,
    "adaptiveavgpool1d": F.adaptive_avg_pool1d,
    "adaptiveavgpool2d": F.adaptive_avg_pool2d,
    "adaptivemaxpool1d": F.adaptive_max_pool1d,
    "adaptivemaxpool2d": F.adaptive_max_pool2d,
    "softmax": F.softmax, "log_softmax": F.log_softmax,
    "mean": torch.mean, "sum": torch.sum, "amax": torch.amax, "amin": torch.amin,
    "abs": torch.abs, "relu": F.relu, "relu6": F.relu6,
    "sigmoid": torch.sigmoid, "tanh": torch.tanh, "silu": F.silu,
    "hardswish": F.hardswish, "hardsigmoid": F.hardsigmoid,
    "leaky_relu": F.leaky_relu, "gelu": F.gelu, "softplus": F.softplus,
    "mish": F.mish, "softsign": F.softsign, "logsigmoid": F.logsigmoid,
    "elu": F.elu, "selu": F.selu,
}


class RangeObserver:
    """Choose signed INT8 activation ranges from bounded FP32 observations."""

    def __init__(self, nodes, counts, frames, peaks, lookups):
        indices = {nodes[i]["inputs"][0] for i, count in counts.items() if count == 1}
        # Preserve lookup input domains and the natural clipping of bounded gates.
        indices.update(i for i in peaks if i + 1 not in lookups)
        bounded = {"relu6", "hardsigmoid", "sigmoid", "tanh"}
        self.samples = {i: [] for i in sorted(indices) if i >= 0 and nodes[i]["op"] not in bounded}
        # At most 8 million FP32 magnitudes, independent of graph width.
        self.limit = min(4095, 8_000_000 // max(1, frames * len(self.samples)))
        if self.limit < 1 or len(self.samples) > 1024:
            raise ConversionError("LP3 calibration exceeds its analysis budget. Reduce the sample count.")
        self.histograms = {}

    def observe(self, index, value):
        if index not in self.samples:
            return
        flat = value.reshape(-1)
        stride = max(1, flat.numel() // 2048, (flat.numel() + self.limit - 1) // self.limit)
        self.samples[index].append(flat[::stride].abs().numpy().copy())

    def _threshold(self, index, peak):
        if index not in self.samples or peak < 1e-7:
            return peak
        if index not in self.histograms:
            values = np.concatenate(self.samples[index]).astype(np.float64)
            counts, edges = np.histogram(values, bins=2048, range=(0, max(values.max(), 1e-9)))
            self.histograms[index] = (edges[1:] - .5 * edges[1], counts)
            self.samples[index].clear()

        # MinMax is the first candidate, so ties retain the full range.
        x, counts = self.histograms[index]
        ratios = np.arange(100, 49, -1) / 100.0
        steps = peak * ratios[:, None] / 127
        reconstructed = np.rint(x / steps).clip(0, 127) * steps
        if not counts[1:].any():
            return peak
        loss = (np.abs(reconstructed - x) ** 3) @ counts
        return float(peak * ratios[loss.argmin()])

    def apply(self, nodes, steps, peaks, lookups):
        """Keep separate channel maxima and reuse the same threshold at shared edges."""
        chosen = {}
        for index in self.samples:
            full = peaks.get(index)
            if full is not None and index + 1 not in lookups:
                peaks[index] = self._threshold(index, full)
                if peaks[index] != full:
                    chosen[nodes[index]["name"]] = [full, peaks[index]]
        for index, step in steps.items():
            source = nodes[index]["inputs"][0]
            if step.size == 1 and source in self.samples:
                full = float(step[0]) * 127
                selected = self._threshold(source, full)
                if selected != full:
                    step[0] = selected / 127
                    chosen.setdefault(nodes[source]["name"], [full, selected])
        return {"exponent": 3, "bins": 2048, "observed_tensors": len(self.samples),
                "max_samples_per_tensor_per_frame": self.limit,
                "range_before_after": chosen}


@torch.inference_mode()
def calibrate_graph(spec: ModelSpec, counts: dict[int, int], path: Path | str,
                    limit: int, scale: float, zero_point: int,
                    output_peaks: dict[int, float] | None = None,
                    lookup_inputs: dict[int, list] | None = None, *,
                    numeric: QuantizationFormat = INT8, reconstruct: bool = False,
                    lp3: bool = False, observe_input=None) -> tuple:
    """Track node inputs and optional integer-region peaks in the same pass."""
    if lp3 and (reconstruct or numeric != INT8):
        raise ConversionError("LP3 requires INT8 activation ranges without weight reconstruction")
    frames = _samples(spec, path, limit)
    rounding = None
    if reconstruct:
        from .graph_reconstruction import Reconstruction
        rounding = Reconstruction(spec, counts, len(frames))
    nodes = spec.metadata["nodes"]
    observer = RangeObserver(nodes, counts, len(frames), output_peaks or {},
                             lookup_inputs or {}) if lp3 else None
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
            if rounding is not None and i in rounding.samples:
                rounding.observe(i, sample, values[0].numpy())
            if observe_input is not None and i in counts:
                observe_input(i, sample, values[0].numpy())
            if i in peaks:
                magnitude = values[0].abs().reshape(counts[i], -1).amax(dim=1)
                torch.maximum(peaks[i], magnitude, out=peaks[i])
            try:
                y = _evaluate(node, values, arrays)
            except (RuntimeError, KeyError, ValueError, TypeError, OverflowError) as error:
                raise ConversionError(f"Cannot calibrate {node['name']}: {error}") from error
            if list(y.shape) != node["shape"] or not torch.isfinite(y).all():
                raise ConversionError(f"Invalid calibration output at {node['name']}, sample {sample}")
            if observer is not None:
                observer.observe(i, y)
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
    report = {
        "method": "minmax", "samples": len(frames),
        "input_dtype": str(frames.dtype),
        "selected_input_sha256": hashlib.sha256(memoryview(frames).cast("B")).hexdigest(),
        "input_scales": {nodes[i]["name"]: v.tolist() for i, v in steps.items()},
        "zero_range_channels": sum(int((p == 0).sum()) for p in peaks.values()),
        "reference": f"FP32 graph, symmetric signed {numeric.name.upper()}, nearest even, saturation",
    }
    if observer is not None:
        details = observer.apply(nodes, steps, output_peaks or {}, lookup_inputs or {})
        report.update(method="lp3", lp3=details,
                      input_scales={nodes[i]["name"]: v.tolist() for i, v in steps.items()})
    if rounding is not None:
        report.update(method="reconstruct", reconstruction=rounding.report)
    return steps, report, rounding
