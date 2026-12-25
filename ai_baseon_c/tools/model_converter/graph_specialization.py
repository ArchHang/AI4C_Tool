"""Prove tensor geometry once, before rendering C or the deployment manifest.

A candidate must preserve the input encoding, tensor lifetime and output type.
The C preprocessor verifies the actual ISA. A disabled or unavailable kernel
always executes the same portable expression with the same buffer addresses.
"""

from dataclasses import replace
import math

from library_sources import ARM_TARGETS, supports_arm_dsp
from .graph_ops import ADAPTIVE, AFFINE, OBJECT_LIMIT, tensor_shape
from .graph_plan import GraphPlan
from .model_types import ConversionError, ModelSpec
from .quantization import INT8


def _as_hw(values, default):
    if len(values) == 1:
        return default, values[0]
    if len(values) != 2:
        raise ConversionError(f"Expected one or two spatial dimensions, got {values}")
    return tuple(values)


def spatial_config(spec, node):
    """Lower 1-D tensors to height 1 and keep all offsets within signed 32-bit indices."""
    op, attrs = node["op"], node["attrs"]
    src = tensor_shape(spec, node["inputs"][0])
    dst = node["shape"]
    ih, iw = _as_hw(src[2:], 1)
    oh, ow = _as_hw(dst[2:], 1)
    if op in ADAPTIVE:
        return "adaptive", [ih, iw, oh, ow] + [0] * 8, [src[0] * src[1]]
    if op in AFFINE:
        kernel = spec.arrays[node["params"]["weight"]].shape[2:]
        kind, other = "conv", [src[0], src[1], dst[1], attrs["groups"]]
    else:
        kernel = attrs["kernel_size"]
        kind = "pool"
        other = [src[0] * src[1], int(op.startswith("avg")),
                 int(attrs.get("count_include_pad", False)), attrs.get("divisor_override") or 0]
    kh, kw = _as_hw(kernel, 1)
    sy, sx = _as_hw(attrs["stride"], 1)
    py, px = _as_hw(attrs["padding"], 0)
    dy, dx = _as_hw(attrs.get("dilation", [1] * len(kernel)), 1)
    spatial = [ih, iw, oh, ow, kh, kw, sy, sx, py, px, dy, dx]
    if (max(*spatial, ih + py, iw + px, kh * kw,
            (oh - 1) * sy + (kh - 1) * dy, (ow - 1) * sx + (kw - 1) * dx) > OBJECT_LIMIT
            or min(spatial) < 0):
        raise ConversionError(f"Spatial indexing at {node['name']} exceeds signed 32-bit bounds")
    return kind, spatial, other


def _channel_gate(nodes, node, unit):
    """Return the broadcast operand only when its peer spans complete contiguous planes."""
    shape = node["shape"]
    if unit.relu or len(shape) < 3 or math.prod(shape[2:]) < 8:
        return None
    left, right = node["inputs"]
    if min(left, right) < 0:
        return None
    for gate, data in ((left, right), (right, left)):
        small = nodes[gate]["shape"]
        if (len(small) == len(shape) and small[:2] == shape[:2]
                and math.prod(small[2:]) == 1 and nodes[data]["shape"] == shape):
            return gate
    return None


def arm_paths(target: str) -> tuple[bool, bool]:
    """Return the optional M7 and AArch64 paths for this bundle."""
    arm = ARM_TARGETS.get(target)
    dsp = supports_arm_dsp(target) and (target == "auto" or bool(arm and arm.schedule == 7))
    neon = target == "auto" or bool(arm and arm.cpu in ("cortex-a35", "cortex-a53"))
    return dsp, neon


def specialize(spec: ModelSpec, plan: GraphPlan, options) -> GraphPlan:
    """Identify whole signed INT8 planes with geometry known at conversion time.

    The port's UINT8 zero point has already been applied by the input encoder.
    These kernels consume signed, zero-centred planes. Cropped windows, aliased
    operators and partial projections keep the original traversal.
    """
    if (not plan.scales or not plan.q28 or plan.numeric != INT8
            or options.optimize == "flash" or plan.has_resize_window or plan.channel_tiles
            or plan.recompute or plan.direct_pool is not None):
        return plan

    # A channel gate only needs a contiguous plane. No ISA-specific scratch.
    nodes = spec.metadata["nodes"]
    gates = {}
    for index, unit in plan.integer_units.items():
        if nodes[index]["op"] == "mul":
            gate = _channel_gate(nodes, nodes[index], unit)
            if gate is not None:
                gates[index] = gate
    plan = replace(plan, channel_gates=gates)
    dsp, neon = arm_paths(options.runtime_target)
    if not (dsp or neon):
        return plan

    # A reservation is not proof of a compiled stack bound. Avoid extra local
    # arrays in projects with a small explicit stack allowance.
    stack = options.device.stack_bytes if options.device else None
    if stack is not None and stack < 1536:
        return plan

    sites = {}
    for index, node in enumerate(nodes):
        if node["op"] != "conv2d" or index in plan.floating or index in plan.resize_convs:
            continue
        _, shape, (batch, inputs, outputs, groups) = spatial_config(spec, node)
        _, width, oh, ow, kh, kw, sy, sx, py, px, dy, dx = shape
        if batch != 1 or dy != 1 or dx != 1 or kh != kw:
            continue
        edge = plan.q28.get(index)
        if edge is not None and edge.pool is not None:
            continue
        if (kw == 1 and groups == 1 and sx == sy == 1 and px == py == 0
                and inputs >= 8 and inputs % 4 == 0 and outputs >= 8 and oh * ow >= 4):
            if dsp and edge is not None:
                sites[index] = "panel"
            elif dsp and index not in plan.per_channel and index not in plan.plane_outputs:
                sites[index] = "panel_post"
            continue
        if sy != sx or sx not in (1, 2) or py != px or px != kw // 2:
            continue
        if (kw == 3 and groups == 1 and inputs <= 16 and outputs >= 8
                and ow % 4 == 0 and ow >= 4):
            if edge is not None:
                # One grey plane with the minimum output reuse benefits from
                # the M7 DSP gather, but the A35 already has a faster row path.
                if inputs == 1 and outputs == 8 and sx == 2:
                    if dsp:
                        sites[index] = "patch_m7"
                else:
                    sites[index] = "patch"
            elif index in plan.plane_outputs:
                sites[index] = "planes"
        elif (edge is not None and inputs == outputs == groups and groups > 1
              and kw in (3, 5) and 4 <= width <= (112 if kw == 3 else 56)):
            if neon and width <= 16 and ow % 4 == 0:
                sites[index] = "rows"
            elif dsp:
                sites[index] = "rows_m7"
    # Both output types reuse the same four-column DSP panel.
    if "panel" not in sites.values():
        sites = {i: kind for i, kind in sites.items() if kind != "panel_post"}
    return replace(plan, arm_sites=sites)


def specialization_flags(spec, plan, flags):
    """Size local arrays from all eligible layers, never from a runtime tensor."""
    if plan.channel_gates:
        flags["CHANNEL_GATES"] = True
    if not plan.arm_sites:
        return

    flags["ARM_SITES"] = True
    shapes = [spec.arrays[spec.metadata["nodes"][i]["params"]["weight"]].shape
              for i, kind in plan.arm_sites.items() if kind in ("patch", "patch_m7", "planes")]
    if shapes:
        flags["PATCH_TAPS"] = max(math.prod(shape[1:]) for shape in shapes)

    # The last block can start at the last real input column. A four-lane
    # stride-two DSP read reaches 3*2+4 bytes past it, NEON at most 7*2+4.
    pitches = {3: 0, 5: 0}
    for i, kind in plan.arm_sites.items():
        if kind in ("rows", "rows_m7"):
            _, spatial, _ = spatial_config(spec, spec.metadata["nodes"][i])
            width, kernel = spatial[1], spatial[5]
            guard = 18 if kind == "rows" else 10
            pitches[kernel] = max(pitches[kernel], (width + guard + 7) // 8 * 8)
            # Avoid including a second five-tap loop for stride two or tiny planes.
            if (kernel == 5 and spatial[7] == 1
                    and math.prod(spec.metadata["nodes"][i]["shape"]) >= 4096):
                flags["RING_FIVE"] = True
    if any(pitches.values()):
        flags["RING_PITCH3"] = pitches[3]
        flags["RING_PITCH5"] = pitches[5]
        flags["RING_BYTES"] = max(k * pitch for k, pitch in pitches.items())

    for kind in sorted(set(plan.arm_sites.values())):
        flags[f"SITE_{kind.upper()}"] = True


# The candidate name in the manifest also selects its C guard and signature.
_CALLS = {
    "patch": ("defined(GRAPH_PATCH4_ACTIVE)", "graph_patch4_conv"),
    "patch_m7": ("defined(GRAPH_PATCH4_ACTIVE) && GRAPH_SPECIAL_M7", "graph_patch4_conv"),
    "rows": ("defined(GRAPH_RING_ACTIVE)", "graph_ring_conv"),
    "rows_m7": ("defined(GRAPH_RING_ACTIVE) && GRAPH_SPECIAL_M7", "graph_ring_conv"),
    "panel": ("GRAPH_PANEL_ENABLED && NN_GRAPH_USE_POINTWISE && GRAPH_SPECIAL_M7",
              "graph_panel_conv"),
    "panel_post": ("defined(GRAPH_PANEL_POST_ACTIVE)", "graph_panel_post"),
}


def dispatch(site: str, index: int, args: str, fallback: str) -> str:
    """Retain per-layer overrides even when two kernels share a global ISA guard."""
    condition, kernel = _CALLS[site]
    return (
        f"#if {condition}\n"
        f"if (GRAPH_LAYER_AUTO({index})) {{\n"
        f"    {kernel}({args});\n"
        "} else\n#endif\n{\n"
        f"    {fallback}\n}}"
    )
