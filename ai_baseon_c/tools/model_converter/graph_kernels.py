"""Render operator configurations and select scalar, Arm or RISC-V kernels."""

import math
from pathlib import Path

import numpy as np

from library_sources import LIBRARY, RISCV_TARGETS
from . import graph_integer, graph_q28, graph_resize
from .c_graph import float_literal
from .graph_ops import (
    ADAPTIVE, ADAPTIVE_AVG, ADAPTIVE_MAX, AFFINE, EXTRA_ACTIVATIONS,
    OBJECT_LIMIT, POOL, PROBABILITIES,
    RECURRENT, tensor_shape,
)
from .model_types import ConversionError, GRAPH_QUANTIZABLE_OPS, RECURRENT_CELLS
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
        rows = 1 if index in plan.dense_rows else math.prod(shape[:-1])
        dims = f"{rows}, {shape[-1]}, {node['shape'][-1]}"
        return f"static const graph_dense_t graph_cfg_{index} = {{{dims}}};"
    kind, spatial, other = _spatial_config(spec, node)
    if kind == "conv" and plan.resizes:
        graph_resize.conv_geometry(index, plan, spatial, other)
    dimensions = ", ".join(map(str, spatial))
    if kind == "pool":
        # PyTorch casts the fixed int64 divisor to the accumulation dtype.
        other = [*other[:-1], float_literal(np.int64(other[-1]).astype(np.float32))]
    fields = ", ".join(map(str, other))
    if kind == "conv" and plan.q28:
        ow, kh, kw = spatial[3:6]
        return (f"static const graph_conv_t graph_cfg_{index} = {{\n"
                f"    {{{dimensions}}}, {fields},\n"
                f"    GRAPH_LAYER_INIT({index}, {kh}, {kw}, {ow})\n}};")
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


def _arm_conv_source(spec, plan):
    """Test each distinct eligible geometry at compile time using the kernel's own rule."""
    shapes = set()
    pointwise = False
    padded_three = False
    pooled_three = False
    for index, node in enumerate(spec.metadata["nodes"]):
        if index in plan.floating or node["op"] not in {"conv1d", "conv2d"}:
            continue
        _, spatial, _ = _spatial_config(spec, node)
        _, iw, _, ow, kh, kw, sy, sx, py, px, _, dx = spatial
        pointwise |= kh == kw == sy == sx == 1 and py == px == 0
        if kh == kw == 3 and sx == dx == px == 1 and 4 <= iw <= 9:
            padded_three = True
            edge = plan.q28.get(index)
            pooled_three |= edge is not None and edge.pool is not None
        if sx == dx == 1 and ow >= 4 and iw >= kw + 3:
            shapes.add((kh, kw, ow))
    # All eligible layers share one window routine. Preserve the existing
    # paired-row reduction when one of those layers feeds a fused pool.
    padded_three = padded_three and not (pooled_three or plan.has_resize_window)
    # Independent directives avoid long preprocessing lines on deep graphs.
    guards = [f"#define GRAPH_HAS_POINTWISE {int(pointwise)}"]
    for kh, kw, ow in sorted(shapes):
        guards.extend((f"#if GRAPH_PREFER_TAPS({kh}, {kw}, {ow})",
                       "#define GRAPH_HAS_DSP_TAPS 1", "#else",
                       "#define GRAPH_HAS_SCALAR_TAPS 1", "#endif"))
    source = (_TEMPLATES / "graph_arm_conv.h").read_text(encoding="utf-8")
    source = source.replace("/* GRAPH_MODEL_WINDOWS */", "\n".join(guards))
    return source.replace("/* GRAPH_PADDED_THREE */",
                          f"#define GRAPH_PADDED_THREE {int(padded_three)}")


def kernel_source(spec, precision, wide_rescale, plan, target):
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    float_nodes = plan.floating
    rv = RISCV_TARGETS.get(target)
    flags = {"INT16": plan.numeric == INT16,
             "CONV": bool(ops & {"conv1d", "conv2d"}), "LINEAR": "linear" in ops,
             "QUANTIZE": bool(ops & GRAPH_QUANTIZABLE_OPS) and precision != "fp32",
             "WIDE_RESCALE": wide_rescale, "POOL": bool(ops & POOL),
             "ADAPTIVE": bool(ops & ADAPTIVE_AVG),
             "ALLOW_SIMD": target == "auto", "POST": bool(plan.fused.keys() - plan.deferred),
             "HARDSWISH": "hardswish" in ops, "HARDSIGMOID": "hardsigmoid" in ops}
    flags["STATIC_PLANES"] = bool(plan.per_channel and plan.scales)
    if "gru" in ops:
        flags["HAS_GRU"] = True
    if plan.recurrent:
        flags["RECURRENT_S8"] = True
        flags["RECURRENT_INT8_ONLY"] = precision == "int8"
        flags["RECURRENT_PAIR"] = plan.recurrent["block"] == 2
        flags["RECURRENT_BOUNDED"] = plan.recurrent["policy"].startswith("bounded")
        flags["RECURRENT_Q28"] = plan.recurrent["policy"].endswith("q28")
        for field, value in plan.recurrent.get("uniform_cell", {}).items():
            flags["CELL_" + field.upper()] = value
        if precision == "int8" and plan.recurrent.get("two_distinct_cells"):
            flags["DISTINCT_CELLS"] = True
    else:
        # Shared dot products also compile for pure CNN, FP32 and INT16
        # graphs. Their preprocessor conditions must be valid with -Wundef.
        flags.update(RECURRENT_S8=False, RECURRENT_INT8_ONLY=False, RECURRENT_PAIR=False,
                     RECURRENT_BOUNDED=False, RECURRENT_Q28=False)
    if plan.numeric == INT16:
        # Omit the second accumulator when no projection can use paired outputs.
        widths = (tensor_shape(spec, n["inputs"][0])[-1] for n in nodes
                  if n["op"] == "linear" and n["shape"][-1] >= 4)
        flags["S16_PAIR_WIDTH"] = max((w for w in widths if w % 4 == 0), default=0)
    if ops & PROBABILITIES:
        flags["LOG_SOFTMAX"] = "log_softmax" in ops
    flags["RESIZE_WINDOW"] = plan.has_resize_window
    if plan.q28:
        flags["Q28_DIRECT_POOL"] = plan.direct_pool is not None
        candidates = graph_q28.kernel_candidates(spec, plan)
        families = candidates["kernel_candidates"]["families"]
        flags["LAYER_SCHEDULE"] = precision == "int8" and target == "auto"
        flags["Q28_TILES"] = bool(candidates["depthwise_tile_candidates"]
                                   or candidates["stride2_tile_candidates"])
        joins = plan.dynamic_units.keys() - plan.q28.keys() - plan.resizes.keys()
        joins = {i for i in joins if nodes[i]["op"] not in ADAPTIVE_MAX}
        flags["Q28_JOIN"] = bool(joins)
        if (precision == "int8"
                and all(n["op"] not in POOL or i in plan.encoded_pools
                        or i in plan.integer_units or i in joins
                        for i, n in enumerate(nodes))):
            flags["Q28_ONLY_POOL"] = True
        if precision == "int8":
            flags["ADAPTIVE"] = any(n["op"] in ADAPTIVE_AVG and i not in plan.integer_units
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
        flags["Q28_CHANNELS"] = bool(plan.channel_readers)
        flags["PACK_CONV"] = bool(plan.packed or plan.static_strips)
        flags["DIRECT_MAX"] = "direct_conv1d_max" in candidates["kernel_candidates"]
        if plan.static_strips:
            strips = candidates["kernel_candidates"]["static_conv1d"]
            widths = {spec.arrays[nodes[i]["params"]["weight"]].shape[-1]
                      for i in plan.static_strips}
            flags["STATIC_STACK_BYTES"] = strips["temporary_stack_arrays_bytes"]
            flags["STATIC_SHORT_BYTES"] = strips["short_strip_stack_bytes"]
            flags["STATIC_TAPS"] = next(iter(widths)) if len(widths) == 1 else 0
            flags["STATIC_POOLED"] = all(plan.q28[i].pool is not None for i in plan.static_strips)
        if flags["Q28_LUT"]:
            flags["Q28_RADIUS"] = graph_integer.LUT_RADIUS
        if not plan.scales:
            flags["Q28_REPLAY"] = bool(plan.recompute)
            flags["Q28_GATES"] = bool(graph_q28.gate_nodes(plan))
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
    if flags["ADAPTIVE"]:
        # The last exclusive endpoint has the largest numerator on each axis.
        flags["ADAPTIVE_32"] = all(
            src * dst <= 0xffffffff
            for node in nodes if node["op"] in ADAPTIVE_AVG
            for src, dst in zip(tensor_shape(spec, node["inputs"][0])[2:], node["shape"][2:])
        )
    code = ["\n".join(f"#define GRAPH_{name} {int(value)}" for name, value in flags.items())]
    if plan.scratch or plan.q28:
        code.append('/* 临时编码只覆盖已失效的浮点对象，按字符类型访问其存储。 */\n'
                    '_Static_assert(_Generic((int8_t)0, signed char: 1, default: 0),\n'
                    '               "Workspace reuse requires signed char for int8_t");')
    if flags["QUANTIZE"]:
        code.append((LIBRARY / "src/kernels/nn_round.h").read_text(encoding="utf-8"))
    if (ops & (RECURRENT_CELLS | {"sigmoid", "tanh", "silu"} | EXTRA_ACTIVATIONS | PROBABILITIES)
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
    if ops & ADAPTIVE_MAX:
        template = (_TEMPLATES / "graph_adaptive_max.c.in").read_text(encoding="utf-8")
        axes, kernel = template.split("/* GRAPH_MAX_KERNEL */")
        code.append(axes)
        maxima = {i for i, n in enumerate(nodes) if n["op"] in ADAPTIVE_MAX}
        byte_maxima = maxima.intersection(plan.dynamic_units)
        if precision != "int8" or maxima - byte_maxima:
            code.append(kernel.replace("graph_max_reduce", "graph_adaptive_max")
                        .replace("graph_max_value_t", "float"))
        if byte_maxima:
            code.append(kernel.replace("graph_max_reduce", "graph_adaptive_max_s8")
                        .replace("graph_max_value_t", "int8_t"))
    if ops & {"layernorm", "groupnorm"}:
        code.append((_TEMPLATES / "graph_normalize.c.in").read_text(encoding="utf-8"))
    if ops & PROBABILITIES:
        code.append((_TEMPLATES / "graph_softmax.c.in").read_text(encoding="utf-8"))
    if "pad" in ops:
        code.append((_TEMPLATES / "graph_pad.c.in").read_text(encoding="utf-8"))
    if plan.resizes:
        code.append((_TEMPLATES / "graph_resize.h").read_text(encoding="utf-8"))
    if "silu" in ops and precision in ("int8", "both"):
        code.append((LIBRARY / "src/kernels/nn_silu_s8.h").read_text(encoding="utf-8"))
    floating = ops if precision in ("fp32", "both") else {nodes[i]["op"] for i in float_nodes}
    integer = {node["op"] for i, node in enumerate(nodes) if i not in float_nodes}
    if precision != "fp32" and integer & {"conv1d", "conv2d"} and target == "auto":
        code.append(_arm_conv_source(spec, plan))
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
            if any(graph_q28.pool3_eligible(spec, plan, i) for i in plan.q28):
                code.append((_TEMPLATES / "graph_pool3.h").read_text(encoding="utf-8"))
        if plan.static_strips and target != "auto":
            code.append("#define GRAPH_STATIC_PACK_ACTIVE 0")
        elif plan.packed or plan.static_strips:
            code.append((_TEMPLATES / "graph_packed.h").read_text(encoding="utf-8"))
    if ops & RECURRENT:
        from .recurrent_graph_c import recurrent_source
        code.append(recurrent_source(ops, int8=flags.get("RECURRENT_S8", False)))
    return "\n\n".join(code)
