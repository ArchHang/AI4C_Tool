"""Plan fixed PyTorch interpolation without changing checkpoint node identities."""

from collections import Counter
from dataclasses import dataclass, replace
from math import prod
from textwrap import indent

import numpy as np

from .model_types import ConversionError


def _hw(shape):
    return tuple(([1] + list(shape))[-2:])


def factors(node, source):
    """Prove an exact integer enlargement. A rounded output size alone is insufficient."""
    attrs = node["attrs"]
    scales = attrs["scale_factor"]
    ratios = []
    for axis, (n, out) in enumerate(zip(source[2:], node["shape"][2:])):
        ratio, remainder = divmod(out, n)
        if not ratio or remainder or ratio & (ratio - 1):
            return None
        if scales and not attrs["recompute_scale_factor"] and scales[axis] != ratio:
            return None
        ratios.append(ratio)
    return _hw(ratios)


def integer_eligible(node, source):
    """A copy preserves codes. Dyadic half-pixel coordinates fit Q10 exactly."""
    if node["attrs"]["mode"].startswith("nearest"):
        return True
    ratios = factors(node, source)
    return (not node["attrs"]["align_corners"] and ratios is not None
            and all(r in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) for r in ratios))


@dataclass(frozen=True)
class Resize:
    """One spatial resampling and the associated optional convolution schedule."""

    source: tuple[int, int]
    output: tuple[int, int]
    repeat: tuple[int, int] | None
    strategy: str
    linear: bool
    integer: bool
    fp32: bool
    saved_macs: int = 0

    @property
    def virtual(self) -> bool:
        return self.strategy != "materialize"

    @property
    def ratio(self) -> int:
        return prod(self.repeat) if self.repeat else 1

    @property
    def table_bytes(self) -> int:
        if self.virtual or (self.repeat and not self.linear):
            return 0
        if not self.linear:
            return 4 * sum(self.output)
        return 8 * sum(self.output) if self.fp32 else 0


def select(spec, precision, plan, policy):
    """Only absorb a nearest repeat on a private, adjacent convolution edge."""
    if policy not in ("auto", "compact", "off"):
        raise ConversionError("resize_policy must be auto, compact or off")
    nodes = spec.metadata["nodes"]
    if not any(node["op"] == "resize" for node in nodes):
        return plan
    uses = Counter(j for node in nodes for j in node["inputs"])
    uses[spec.metadata["output"]] += 1
    resizes = {}
    for i, node in enumerate(nodes):
        if node["op"] != "resize":
            continue
        ref = node["inputs"][0]
        shape = spec.dimensions["input_shape"] if ref < 0 else nodes[ref]["shape"]
        repeat = factors(node, shape)
        linear = not node["attrs"]["mode"].startswith("nearest")
        integer = i in plan.dynamic_units or i in plan.integer_units
        strategy, saved = "materialize", 0
        j = i + 1
        if (policy != "off" and not linear and repeat and prod(repeat) > 1 and uses[i] == 1
                and j < len(nodes) and nodes[j]["op"] in ("conv1d", "conv2d")
                and nodes[j]["inputs"] == [i]):
            conv = nodes[j]
            attrs = conv["attrs"]
            kernel = spec.arrays[conv["params"]["weight"]].shape
            if prod(kernel[2:]) == 1:
                # Repeat the completed low-resolution output. A fused maximum
                # needs its original window geometry and cannot cross this move.
                if (not any(attrs["padding"]) and all(s == 1 for s in attrs["stride"])
                        and (j not in plan.q28 or plan.q28[j].pool is None)
                        and (j not in plan.integer_units or plan.integer_units[j].skip is None)):
                    strategy = "pointwise_first"
                    points = prod(conv["shape"])
                    saved = (points - points // prod(repeat)) * kernel[1]
            elif policy == "compact":
                strategy = "fused_window"
        resizes[i] = Resize(_hw(shape[2:]), _hw(node["shape"][2:]), repeat, strategy,
                            linear, integer, not integer or precision == "both", saved)
    # A virtual resize emits no float tensor whose peak we could scan.
    peaks = {i: j for i, j in plan.peaks.items() if i not in resizes or not resizes[i].virtual}
    return replace(plan, resizes=resizes, peaks=peaks)


def describe(spec, plan):
    """Keep the original logical shapes visible alongside the executed schedule."""
    nodes = spec.metadata["nodes"]
    result = {}
    for i, item in plan.resizes.items():
        result[nodes[i]["name"]] = {
            "mode": nodes[i]["attrs"]["mode"], "strategy": item.strategy,
            "input_hw": list(item.source), "output_hw": list(item.output),
            "integer_edge": item.integer, "table_bytes": item.table_bytes,
            "saved_macs": item.saved_macs,
            **({"consumer": nodes[i + 1]["name"]} if item.virtual else {}),
        }
    return result


def _axis(attrs, axis, n, output):
    """Probe the installed PyTorch CPU kernel once per axis, never on the MCU.

    A ramp identifies the nearest integer. Three interleaved indicator signals
    separate its left and right neighbours even for fractional scale factors.
    """
    import torch
    import torch.nn.functional as functional

    out = output[axis]
    if axis == 0 and len(attrs["size"] or attrs["scale_factor"]) == 1:
        return np.zeros(1, np.int32), np.zeros(1, np.float32)
    mode = attrs["mode"]
    scale = attrs["scale_factor"]
    args = {"mode": mode, "align_corners": attrs["align_corners"]}
    if scale is None or attrs["recompute_scale_factor"]:
        args["size"] = out
    else:
        args["scale_factor"] = float(scale[axis - 2])
    ramp = torch.arange(n, dtype=torch.float32, device="cpu")
    nearest = mode.startswith("nearest")
    data = ramp[None, None]
    if not nearest:
        markers = [(ramp.remainder(3) == k).float() for k in range(3)]
        data = torch.stack([ramp, *markers])[None]
    if len(attrs["size"] or scale) == 2:
        # ATen CPU UpSampleKernel.cpp dispatches 2-D nearest differently at
        # H_out + W_out <= 128. Preserve that condition while probing one
        # axis, without allocating an entire image for a large output.
        data = data.unsqueeze(3 - axis)
        partner = min(output[1 - axis], 128) if nearest and out < 128 else 1
        for key, unit in (("size", partner), ("scale_factor", float(partner))):
            if key in args:
                v = args[key]
                args[key] = (v, unit) if axis == 0 else (unit, v)
    values = functional.interpolate(data, **args).numpy()
    if nearest:
        if values.ndim == 4:
            values = values.take(0, axis=3 - axis)
        return values.reshape(out).astype(np.int32), None
    result = values.reshape(4, out)
    center = np.clip(np.rint(result[0]).astype(np.int32), 0, n - 1)
    positions = np.arange(out)
    left = center - (result[1 + (center - 1) % 3, positions] > 0)
    fraction = result[1 + (left + 1) % 3, positions]
    if (np.any(left < 0) or np.any(left >= n) or not np.all(np.isfinite(fraction))
            or np.any(fraction < 0) or np.any(fraction > 1)):
        raise ConversionError("Invalid resize coordinate table")
    return left.astype(np.int32), fraction


def write_tables(stream, nodes, plan, write_array):
    """Emit only arrays used by this precision and this deployment strategy."""
    for i, item in plan.resizes.items():
        if not item.table_bytes:
            continue
        for axis, (n, out) in enumerate(zip(item.source, item.output)):
            indices, fractions = _axis(nodes[i]["attrs"], axis, n, item.output)
            if indices.size != out or indices.min() < 0 or indices.max() >= n:
                raise ConversionError("Resize source index outside its input plane")
            write_array(stream, f"resize_{i}_index_{axis}", indices)
            if item.linear:
                write_array(stream, f"resize_{i}_fraction_{axis}", fractions)


def conv_geometry(index, plan, spatial, other):
    """Keep the physical row pitch separate from the convolution's logical bounds."""
    item = plan.resize_convs.get(index)
    if item and item.strategy == "pointwise_first":
        spatial[:4] = [*item.source, *item.source]
    if plan.has_resize_window:
        if item and item.strategy == "fused_window":
            other.extend([item.source[1], prod(item.source),
                          *(s.bit_length() - 1 for s in item.repeat)])
        else:
            other.extend([0] * 4)


def _config(item, shape):
    dims = (prod(shape[:2]), *item.source, *item.output)
    return "static const graph_resize_t size = {" + ", ".join(map(str, dims)) + "};\n"


def expand_stage(item, shape, pointer, encoded):
    """Expand only after all channels have finished reading the compact input."""
    width = "1u" if encoded else "sizeof(float)"
    code = _config(item, shape) + f"\ngraph_repeat(&size, {pointer}, {pointer}, {width});"
    return "{\n" + indent(code, "    ") + "\n}"


def stage(index, shape, src, dst, encoded, plan):
    """A resize preserves its parent's byte scale, including across a fork."""
    item = plan.resizes[index]
    steps = ""
    if encoded and index in plan.dynamic_units:
        slot = plan.scale_slots[index]
        previous = plan.scale_slots[plan.encoded_inputs[index]]
        if slot != previous:
            steps = f"workspace->q28_step[{slot}] = workspace->q28_step[{previous}];"
    if item.virtual:
        return steps
    code = _config(item, shape)
    width = "1u" if encoded else "sizeof(float)"
    if not item.linear and item.repeat:
        call = f"graph_repeat(&size, {src}, {dst}, {width});"
    elif item.linear and encoded:
        call = f"graph_resize_linear_s8(&size, {src}, {dst});"
    else:
        stem = f"resize_{index}"
        weights = f"{stem}_fraction_0, {stem}_fraction_1" if item.linear else "NULL, NULL"
        code += ("static const graph_coords_t coords = {\n"
                 f"    {stem}_index_0, {stem}_index_1, {weights}\n}};\n")
        call = (f"graph_resize_linear(&size, &coords, {src}, {dst});" if item.linear else
                f"graph_gather(&size, &coords, {src}, {dst}, {width});")
    block = code + "\n" + call + ("\n" + steps if steps else "")
    return "{\n" + indent(block, "    ") + "\n}"
