"""Private C execution probes. Never add observers to the deployment package."""

from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from ai4c_version import VERSION

from . import host_check, stream_samples
from .deployment import DeploymentOptions, DeploymentPlan, plan_deployment
from .emitter import emit_resolved
from .graph_ops import VIEWS
from .model_types import ConversionError, ModelSpec
from .planning import MATCHING_METHODS

_MAX_TRACE = 32 * 1024**2
_MAX_FRAMES = 64
_BEGIN = ("extern void ai4c_probe_start(void);\n"
          "extern void ai4c_probe_end(uint32_t);\n"
          "extern void ai4c_probe_f32(const float *, size_t);\n"
          "extern void ai4c_probe_i8(const int8_t *, size_t, const float *, size_t);\n\n"
          "ai4c_probe_start();\n")


def _compiler() -> str:
    compiler = shutil.which("gcc")
    if not compiler:
        raise ConversionError("Host profiling requires a native GCC on PATH")
    return compiler


def _entry(plan: DeploymentPlan, frames: np.ndarray) -> str:
    if plan.options.precision == "fp32":
        return "run_fp32"
    return "run_int8" if frames.dtype == np.uint8 else "run_quantized"


def _samples(path: Path, plan: DeploymentPlan) -> np.ndarray:
    path = path.expanduser()
    spec = plan.spec
    frames, _, _ = host_check._dataset(path, spec)
    stream_samples.load(path, len(frames), plan)
    per_frame = max(spec.dimensions["num_classes"], spec.dimensions["input_elements"]) * 4
    limit = min(_MAX_FRAMES, _MAX_TRACE // per_frame)
    if not limit:
        raise ConversionError("A frame exceeds the host profiling limit")
    return frames[:limit]


def _times(root: Path, plan: DeploymentPlan, samples: int) -> np.ndarray:
    count = len(plan.spec.metadata.get("nodes", ())) + 1
    numbers = np.fromfile(root / "timing.bin", dtype=np.float64)
    if numbers.size != 7 * count or not np.isfinite(numbers).all() or (numbers < 0).any():
        raise ConversionError("Incomplete host timing trace")
    return numbers.reshape(7, count) / (1000 * samples)


def _latency(times: np.ndarray, samples: int) -> dict:
    return {"unit": "us", "samples": samples, "rounds": len(times),
                "median_us": float(np.median(times)), "min_us": float(times.min()),
                "max_us": float(times.max()), "scope": "host_batch_mean", "warmup": "capture_then_adaptive"}


def benchmark(plan: DeploymentPlan, package: Path, work: Path, data: Path) -> dict:
    """Measure the regular C entry without layer hooks, file I/O or compiler time."""
    frames = _samples(data, plan)
    if plan.options.precision == "fp32":
        frames = host_check.float_inputs(frames, plan.options)
    host_check._run(_compiler(), package, plan, work, frames, _entry(plan, frames), profiling=True)
    return _latency(_times(work, plan, len(frames))[:, -1], len(frames))


class _Observer:
    """Observe materialized outputs while their arena offsets are still live."""

    def __init__(self, quantized: bool, frames: int):
        self.quantized = quantized
        self.frames = frames
        self.segments: list[dict] = []
        self.stride = 0
        self.scales = {}

    def record_scale(self, index, step):
        """Calibration can adjust scales after the execution section was generated."""
        self.scales[index] = np.asarray(step, dtype=np.float32).reshape(-1)

    def __call__(self, nodes, plan, offsets, index, final, quantized, encoded):
        if quantized != self.quantized:
            return "", ""
        after = f"\nai4c_probe_end({index}u);"
        static = bool(plan.integer_units)
        units = plan.integer_units if static else plan.dynamic_units
        unit = units.get(index) if quantized else None
        scale_index = index
        if unit:
            final = unit.end
            if unit.skip is not None:
                final = units[unit.readers[0]].end
            elif index in plan.q28 and plan.q28[index].pool is not None:
                pool = plan.q28[index].pool
                final = pool if static else pool - 1
        elif quantized and index in plan.encoded_pools and not static:
            scale_index = next(i for i, edge in plan.q28.items() if edge.pool == index)
            unit = units[scale_index]
        while final > index and nodes[final]["op"] in VIEWS:
            final -= 1
        count = math.prod(nodes[final]["shape"])
        op = nodes[index]["op"]
        segment = {"index": index, "end": final, "name": nodes[final]["name"], "op": op,
                       "elements": count, "storage": "timing_only"}
        self.segments.append(segment)
        # Pools can write compacted or redirected codes, and channel tiling can
        # leave only a partial tensor in memory. Never decode these as floats.
        if quantized and (index in plan.channel_tiles or index in plan.plane_outputs
                          or index in plan.fused_max_pools):
            return _BEGIN, after
        if encoded:
            edge = plan.q28.get(index)
            if not unit or (not static and edge and edge.pool is not None):
                return _BEGIN, after
            domains = 1
            if static:
                step = "NULL"
                domains = 0
                segment["scale_from"] = index
            elif scale_index in plan.channel_links:
                reader = plan.channel_links[scale_index]
                domains = nodes[reader]["attrs"]["groups"]
                step = f"workspace->channel_steps + {plan.channel_offsets[reader]}u"
            else:
                step = f"&workspace->q28_step[{plan.scale_slots[scale_index]}]"
            segment["step_count"] = domains
            # The unsigned ReLU head stores [0,255] shifted into signed bytes.
            unsigned = (scale_index == plan.unsigned_head
                        or scale_index in plan.relu_grids.values())
            segment["zero_point"] = -128 if unsigned else 0
            pointer = f"(const int8_t *)(const void *)(workspace->arena + {offsets[index]}u)"
            after += f"\nai4c_probe_i8({pointer}, {count}u, {step}, {domains}u);"
            size = count + 4 * domains
            segment["storage"] = "int8"
        else:
            after += f"\nai4c_probe_f32(workspace->arena + {offsets[final]}u, {count}u);"
            size = count * 4
            segment["storage"] = "fp32"
        segment["offset"] = self.stride
        self.stride += size
        if self.stride * self.frames > _MAX_TRACE:
            raise ConversionError("Layer trace exceeds 32 MiB. Supply fewer validation frames.")
        return _BEGIN, after

    def collect(self, root: Path, times: np.ndarray) -> dict:
        raw = (root / "trace.bin").read_bytes()
        if len(raw) != self.stride * self.frames:
            raise ConversionError("C probe order or tensor size differs from the selected plan")
        tensors = {}
        for part in self.segments:
            part["median_us"] = float(np.median(times[:, part["index"]]))
            if "offset" not in part:
                continue
            start = part.pop("offset")
            shape = self.frames, part["elements"]
            if part["storage"] == "fp32":
                values = np.ndarray(shape, np.float32, raw, start, strides=(self.stride, 4))
            else:
                domains = part.pop("step_count")
                codes = np.ndarray(shape, np.int8, raw, start + 4 * domains, strides=(self.stride, 1))
                if domains:
                    scales = np.ndarray((self.frames, domains), np.float32, raw, start,
                                        strides=(self.stride, 4))
                else:
                    scales = self.scales[part.pop("scale_from")][None, :]
                domains = scales.shape[1]
                if (domains < 1 or shape[1] % domains or not np.isfinite(scales).all()
                        or np.any(scales < 0)):
                    raise ConversionError("Invalid observed activation scale")
                part["scale_count"] = domains
                values = codes.astype(np.float32)
                values -= part["zero_point"]
                planes = values.reshape(self.frames, domains, -1)
                planes *= scales[:, :, None]
            if not np.isfinite(values).all():
                raise ConversionError("Non-finite intermediate output")
            tensors[part["end"]] = values
        return tensors


def _profile(root: Path, plan: DeploymentPlan, frames: np.ndarray, inputs: dict) -> tuple:
    """Require the observed graph and unmodified export to return identical scores."""
    compiler = _compiler()
    root.mkdir()
    regular = root / "regular"
    regular.mkdir()
    _, resolved = emit_resolved(plan, regular, **inputs)
    entry = _entry(resolved, frames)
    original, _ = host_check._run(compiler, regular, resolved, root, frames, entry)
    measured, _ = host_check._run(compiler, regular, resolved, root, frames, entry, profiling=True)
    if not np.array_equal(measured, original):
        raise ConversionError("Host benchmark changed the final scores")
    latency = _latency(_times(root, resolved, len(frames))[:, -1], len(frames))
    if not plan.layout:
        return original, latency, [], {}
    observer = _Observer(entry != "run_fp32", len(frames))
    layout = replace(plan.layout, plan=replace(plan.layout.plan, stage_observer=observer))
    private = replace(plan, layout=layout)
    target = root / "observed"
    target.mkdir()
    emit_resolved(private, target, **inputs)
    scores, _ = host_check._run(compiler, target, private, root, frames, entry, profiling=True)
    if not np.array_equal(scores, original):
        raise ConversionError("Probes changed the final scores. Discarding trace.")
    tensors = observer.collect(root, _times(root, plan, len(frames)))
    return original, latency, observer.segments, tensors


def _errors(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Keep temporary storage bounded even on high-resolution feature maps."""
    maximum, total, frame, offset = -1.0, 0.0, 0, 0
    block = 65536
    for i in range(len(actual)):
        for start in range(0, actual.shape[1], block):
            span = slice(start, start + block)
            diff = np.subtract(actual[i, span], expected[i, span], dtype=np.float64)
            np.abs(diff, out=diff)
            j = int(diff.argmax())
            if diff[j] > maximum:
                maximum, frame, offset = float(diff[j]), i, start + j
            total += float(np.square(diff, out=diff).sum())
    return {"max_abs": maximum, "rmse": math.sqrt(total / actual.size),
                "worst_sample": int(frame), "element": int(offset),
                "reference": float(expected[frame, offset]), "actual": float(actual[frame, offset])}


@host_check.reuse_graph_objects()
def diagnose(spec: ModelSpec, options: DeploymentOptions, **inputs) -> dict:
    """Compare matching execution boundaries against FP32 C with the same inputs."""
    if not inputs.get("verify_data"):
        raise ConversionError("Layer diagnostics require --verify-data with representative input")
    if options.usage != "once" or options.calibration_method in MATCHING_METHODS:
        raise ConversionError("Use independent frames and standard quantization for layer diagnostics")
    if options.precision == "fp32":
        raise ConversionError("Select INT8, INT16 or both to compare with FP32 C")
    if inputs.get("profile_candidates") or inputs.get("device_profile"):
        raise ConversionError("Device profiling is separate from host layer diagnostics")
    candidate = plan_deployment(spec, options)
    frames = _samples(Path(inputs["verify_data"]), candidate)
    if spec.dimensions["input_elements"] * len(frames) > 8_000_000:
        raise ConversionError("Input batch exceeds host diagnostics limit")
    reference = plan_deployment(spec, DeploymentOptions(
        precision="fp32", prefix=options.prefix, input_scale=options.input_scale,
        input_zero_point=options.input_zero_point))
    calibration = {k: inputs[k] for k in ("calibration_data", "calibration_samples",
                                           "calibration_protected_classes") if inputs.get(k) is not None}
    with tempfile.TemporaryDirectory(prefix="ai4c-diagnose-") as temp:
        base, base_time, base_layers, expected = _profile(
            Path(temp) / "base", reference, host_check.float_inputs(frames, options), {})
        scores, elapsed, layers, actual = _profile(Path(temp) / "candidate", candidate, frames, calibration)
    # Node numbers change after a projection merge. Names are unique and
    # the rewrite preserves the final node's identity. Skip unobserved ends.
    reference_ends = {part["name"]: part["end"] for part in base_layers}
    first = None
    for row in layers:
        end = row["end"]
        ref = reference_ends.get(row["name"])
        if end in actual and ref in expected and actual[end].shape == expected[ref].shape:
            error = _errors(actual[end], expected[ref])
            row["error"] = error
            if first is None and error["max_abs"] > 0:
                first = end
    return {"format": "ai4c_layer_report_v1", "tool_version": VERSION, "samples": len(frames),
                "inputs_sha256": host_check._digest(frames), "precision": options.precision,
                "reference": "fp32_c", "target_performance": "not_measured", "compiler": _compiler_version(),
                "fp32_latency": base_time, "latency": elapsed, "flags": list(host_check._FLAGS),
                "first_observed_difference": first, "output_error": _errors(scores, base),
                "layers": layers, "fp32_layers": base_layers, "scope": "graph" if layers else "output_only"}


def _compiler_version() -> str:
    return host_check._command([_compiler(), "--version"], Path.cwd()).splitlines()[0]
