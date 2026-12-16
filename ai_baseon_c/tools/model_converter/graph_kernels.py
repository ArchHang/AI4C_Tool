"""Render operator configurations and select scalar, Arm or RISC-V kernels."""

import math
from pathlib import Path

import numpy as np

from library_sources import LIBRARY, RISCV_TARGETS
from . import graph_integer, graph_q28, graph_resize
from .c_graph import float_literal
from .graph_ops import ADAPTIVE, AFFINE, EXTRA_ACTIVATIONS, OBJECT_LIMIT, POOL, RECURRENT, tensor_shape
from .model_types import ConversionError, GRAPH_QUANTIZABLE_OPS
from .quantization import INT16


_TEMPLATES = Path(__file__).parent


def _as_hw(values, default):
    if len(values) == 1:
        return default, values[0]
    if len(values) != 2:
        raise ConversionError(f"Expected one or two spatial dimensions, got {values}")
    return tuple(values)


def _spatial_config(spec, node):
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


def config_decl(spec, index, node, plan):
    if node["op"] == "linear":
        shape = tensor_shape(spec, node["inputs"][0])
        dims = f"{math.prod(shape[:-1])}, {shape[-1]}, {node['shape'][-1]}"
        return f"static const graph_dense_t graph_cfg_{index} = {{{dims}}};"
    kind, spatial, other = _spatial_config(spec, node)
    if kind == "conv" and plan.resizes:
        graph_resize.conv_geometry(index, plan, spatial, other)
    dimensions = ", ".join(map(str, spatial))
    if kind == "pool":
        # PyTorch casts the fixed int64 divisor to the accumulation dtype.
        other = [*other[:-1], float_literal(np.int64(other[-1]).astype(np.float32))]
    fields = ", ".join(map(str, other))
    if kind == "adaptive":
        return f"static const graph_spatial_t graph_cfg_{index} = {{{dimensions}}};"
    return f"static const graph_{kind}_t graph_cfg_{index} = {{{{{dimensions}}}, {fields}}};"


def _conv_source(numeric, operators, graph_ops, static_planes=False, regular=None):
    quantized = numeric is not None
    kind = numeric.name if quantized else "fp32"
    source = (_TEMPLATES / "graph_conv.c.in").read_text(encoding="utf-8")
    values = {"KIND": kind, "TYPE": kind + "_t" if quantized else "float",
              "ACC": f"int{numeric.accumulator_bits}_t" if quantized else "float",
              "QUANT": "1" if quantized else "0",
              "SCALE_MEMBER": "\n    const float *scales;" if quantized else "",
              "SCALE_ARG": "float input_scale, " if quantized else "",
              "VALUE": "graph_rescale(sum, params->scales[oc], input_scale)" if quantized else "sum"}
    ordinary = operators if regular is None else regular
    values["NORMAL_CONV"] = str(int(bool(ordinary & {"conv1d", "conv2d"})))
    values["NORMAL_LINEAR"] = str(int("linear" in ordinary))
    if static_planes:
        values["SCALE_MEMBER"] += "\n    const float *input_steps;"
    for field, value in values.items():
        source = source.replace("@" + field + "@", value)
    # A mixed graph can have an FP32 convolution and only an INT8 linear layer.
    # Suppress the unused companion kernel for each precision in that case.
    if graph_ops & {"conv1d", "conv2d"} and not operators & {"conv1d", "conv2d"}:
        source = source.replace("#if GRAPH_CONV", "#if 0")
    if "linear" in graph_ops and "linear" not in operators:
        source = source.replace("#if GRAPH_LINEAR", "#if 0")
    return source


def _arm_conv_source(spec, float_nodes):
    """Test each distinct eligible geometry at compile time using the kernel's own rule."""
    shapes = set()
    pointwise = False
    for index, node in enumerate(spec.metadata["nodes"]):
        if index in float_nodes or node["op"] not in {"conv1d", "conv2d"}:
            continue
        _, spatial, _ = _spatial_config(spec, node)
        _, iw, _, ow, kh, kw, sy, sx, py, px, _, dx = spatial
        pointwise |= kh == kw == sy == sx == 1 and py == px == 0
        if sx == dx == 1 and ow >= 4 and iw >= kw + 3:
            shapes.add((kh, kw, ow))
    # Independent directives avoid long preprocessing lines on deep graphs.
    guards = [f"#define GRAPH_HAS_POINTWISE {int(pointwise)}"]
    for kh, kw, ow in sorted(shapes):
        guards.extend((f"#if GRAPH_PREFER_TAPS({kh}, {kw}, {ow})",
                       "#define GRAPH_HAS_DSP_TAPS 1", "#else",
                       "#define GRAPH_HAS_SCALAR_TAPS 1", "#endif"))
    source = (_TEMPLATES / "graph_arm_conv.h").read_text(encoding="utf-8")
    return source.replace("/* GRAPH_MODEL_WINDOWS */", "\n".join(guards))


def kernel_source(spec, precision, wide_rescale, plan, target):
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    float_nodes = plan.floating
    rv = RISCV_TARGETS.get(target)
    flags = {"INT16": plan.numeric == INT16,
             "CONV": bool(ops & {"conv1d", "conv2d"}), "LINEAR": "linear" in ops,
             "QUANTIZE": bool(ops & GRAPH_QUANTIZABLE_OPS) and precision != "fp32",
             "WIDE_RESCALE": wide_rescale, "POOL": bool(ops & POOL), "ADAPTIVE": bool(ops & ADAPTIVE),
             "ALLOW_SIMD": target == "auto", "POST": bool(plan.fused.keys() - plan.deferred),
             "HARDSWISH": "hardswish" in ops, "HARDSIGMOID": "hardsigmoid" in ops}
    flags["STATIC_PLANES"] = bool(plan.per_channel and plan.scales)
    flags["RESIZE_WINDOW"] = plan.has_resize_window
    if plan.q28:
        candidates = graph_q28.kernel_candidates(spec, plan)
        families = candidates["kernel_candidates"]["families"]
        flags["Q28_TILES"] = bool(candidates["depthwise_tile_candidates"]
                                   or candidates["stride2_tile_candidates"])
        joins = plan.dynamic_units.keys() - plan.q28.keys() - plan.resizes.keys()
        flags["Q28_JOIN"] = bool(joins)
        if (precision == "int8"
                and all(n["op"] not in POOL or i in plan.encoded_pools
                        or i in plan.integer_units or i in joins
                        for i, n in enumerate(nodes))):
            flags["Q28_ONLY_POOL"] = True
        if precision == "int8":
            flags["ADAPTIVE"] = any(n["op"] in ADAPTIVE and i not in plan.integer_units
                                    and i not in joins
                                    for i, n in enumerate(nodes))
        flags["Q28_MEAN"] = any(nodes[i]["op"] in graph_integer.MEAN for i in plan.integer_units)
        regular_convs = [i for i, edge in plan.q28.items()
                         if nodes[i]["op"] != "linear" and not (plan.scales and edge.pool is not None)]
        flags["Q28_POINTWISE"] = bool(families["pointwise"])
        for i in plan.q28:
            node = nodes[i]
            if node["op"] == "linear" or node["shape"][-1] < 4:
                continue
            attrs = node["attrs"]
            if (attrs["padding"][-1] and attrs["stride"][-1] == 1
                    and attrs.get("dilation", (1,))[-1] == 1):
                flags["Q28_PAD4"] = True
                break
        flags["Q28_LUT"] = any(u.lookup is not None for u in plan.integer_units.values())
        flags["Q28_RESIDUAL"] = bool(plan.merged_sums)
        if flags["Q28_LUT"]:
            flags["Q28_RADIUS"] = graph_integer.LUT_RADIUS
        if not plan.scales:
            flags["Q28_CHANNELS"] = bool(plan.channel_readers)
            flags["Q28_REPLAY"] = bool(plan.recompute)
            flags["PACK_CONV"] = bool(plan.packed)
            for op in ("silu", "hardswish", "hardsigmoid", "abs", "relu6"):
                flags["Q28_" + op.upper()] = any(e.activation == op for e in plan.q28.values())
        flags.update(Q28_STATIC=bool(plan.scales),
                     Q28_POOL=bool(plan.encoded_pools - plan.fused_max_pools.keys()),
                     Q28_FUSED_MAX=bool(plan.fused_max_pools),
                     Q28_RELU=not joins and all(edge.relu for edge in plan.q28.values())
                     and not any(i not in plan.q28 and not u.relu and not u.maximum
                                 for i, u in plan.integer_units.items()),
                     Q28_CONV=bool(regular_convs),
                     Q28_LINEAR=bool(families["linear"]))
    code = ["\n".join(f"#define GRAPH_{name} {int(value)}" for name, value in flags.items())]
    if plan.scratch or plan.q28:
        code.append('/* 临时编码只覆盖已失效的浮点对象，按字符类型访问其存储。 */\n'
                    '_Static_assert(_Generic((int8_t)0, signed char: 1, default: 0),\n'
                    '               "Workspace reuse requires signed char for int8_t");')
    if flags["QUANTIZE"]:
        code.append((LIBRARY / "src/kernels/nn_round.h").read_text(encoding="utf-8"))
    if (ops & ({"rnn", "lstm", "sigmoid", "tanh", "silu"} | EXTRA_ACTIVATIONS)
            or ("abs" in ops and precision != "fp32")):
        code.append((LIBRARY / "src/nn_math.h").read_text(encoding="utf-8"))
    code.append((_TEMPLATES / "graph_quantization.h").read_text(encoding="utf-8"))
    if precision != "fp32" and ops & (AFFINE | RECURRENT):
        if target == "auto" or (rv and rv.backend != "portable"):
            code.append((LIBRARY / "include/ai_baseon_c/nn_riscv_caps.h").read_text(encoding="utf-8"))
            code.append(f"#define GRAPH_ALLOW_RVV {int(not rv or rv.backend == 'rvv')}")
            code.append(f"#define GRAPH_ALLOW_NUCLEI {int(not rv or rv.backend == 'nuclei_dsp')}")
            code.append((_TEMPLATES / "graph_riscv.h").read_text(encoding="utf-8"))
        code.append((_TEMPLATES / "graph_dot.h").read_text(encoding="utf-8"))
    code.append((_TEMPLATES / "graph_spatial.h").read_text(encoding="utf-8"))
    if ops & {"layernorm", "groupnorm"}:
        code.append((_TEMPLATES / "graph_normalize.c.in").read_text(encoding="utf-8"))
    if plan.resizes:
        code.append((_TEMPLATES / "graph_resize.h").read_text(encoding="utf-8"))
    if "silu" in ops and precision in ("int8", "both"):
        code.append((LIBRARY / "src/kernels/nn_silu_s8.h").read_text(encoding="utf-8"))
    floating = ops if precision in ("fp32", "both") else {nodes[i]["op"] for i in float_nodes}
    integer = {node["op"] for i, node in enumerate(nodes) if i not in float_nodes}
    if precision != "fp32" and integer & {"conv1d", "conv2d"} and target == "auto":
        code.append(_arm_conv_source(spec, float_nodes))
    if floating & AFFINE:
        code.append(_conv_source(None, floating, ops))
    if precision != "fp32" and integer & AFFINE:
        regular = {node["op"] for i, node in enumerate(nodes)
                   if i not in float_nodes and i not in plan.q28 and i not in plan.plane_outputs}
        code.append(_conv_source(plan.numeric, integer, ops, flags["STATIC_PLANES"], regular))
    if plan.plane_outputs:
        code.append((_TEMPLATES / "graph_planes.c.in").read_text(encoding="utf-8"))
    if plan.per_channel - plan.q28.keys():
        depthwise = (_TEMPLATES / "graph_depthwise.h").read_text(encoding="utf-8")
        code.append(depthwise.replace("@KIND@", plan.numeric.name))
    if plan.q28:
        if flags["Q28_TILES"]:
            code.append((_TEMPLATES / "graph_int8_tile.h").read_text(encoding="utf-8"))
        fixed = (_TEMPLATES / "graph_q28.h").read_text(encoding="utf-8")
        panel = "#define GRAPH_PANEL_ENABLED 0"
        if "dsp_panel" in candidates["kernel_candidates"] and target == "auto":
            panel = (_TEMPLATES / "graph_pointwise.h").read_text(encoding="utf-8").rstrip()
        code.append(fixed.replace("/* GRAPH_POINTWISE_PANEL */", panel))
        if not plan.scales:
            code.append((_TEMPLATES / "graph_dynamic.h").read_text(encoding="utf-8"))
            if plan.packed:
                code.append((_TEMPLATES / "graph_packed.h").read_text(encoding="utf-8"))
    if ops & RECURRENT:
        from .recurrent_graph_c import recurrent_source
        code.append(recurrent_source(ops))
    return "\n\n".join(code)
