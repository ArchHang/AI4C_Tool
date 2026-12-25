"""Render operator configurations and select scalar, Arm or RISC-V kernels."""

import math
from pathlib import Path

import numpy as np

from library_sources import ARM_TARGETS, LIBRARY, RISCV_TARGETS, supports_arm_dsp
from . import graph_integer, graph_q28, graph_resize
from .c_graph import float_literal
from .c_layout import embedded_source
from .graph_ops import (
    ADAPTIVE, ADAPTIVE_AVG, ADAPTIVE_MAX, AFFINE, EXTRA_ACTIVATIONS,
    POOL, PROBABILITIES,
    RECURRENT, tensor_shape,
)
from .graph_plan import GraphPlan
from .graph_specialization import spatial_config, specialization_flags
from .model_types import GRAPH_QUANTIZABLE_OPS, ModelSpec, RECURRENT_CELLS
from .quantization import INT8, INT16


_TEMPLATES = Path(__file__).parent


def config_decl(spec, index, node, plan, pair=False, panels=None):
    if node["op"] == "linear":
        shape = tensor_shape(spec, node["inputs"][0])
        rows = 1 if index in plan.dense_rows else math.prod(shape[:-1])
        dims = f"{rows}, {shape[-1]}, {node['shape'][-1]}"
        if plan.q28 and not plan.scales:
            dims += f" GRAPH_DENSE_HINT({index}, {int(pair)})"
        if panels:
            matrix = panels.get(node["params"]["weight"])
            end = 0 if matrix is None else matrix.shape[0] // 8 * 8
            dims += f" GRAPH_PANEL_END({end})"
        return f"static const graph_dense_t graph_cfg_{index} = {{{dims}}};"
    kind, spatial, other = spatial_config(spec, node)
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


def _neon_pointwise_tiles(spec: ModelSpec, plan: GraphPlan):
    """Mirror graph_neon_prefix and identify the exact postprocessing chain."""
    nodes = spec.metadata["nodes"]
    for index, node in enumerate(nodes):
        if node["op"] not in ("conv1d", "conv2d") or index in plan.floating:
            continue

        _, spatial, (_, inputs, outputs, groups) = spatial_config(spec, node)
        height, width, _, _, kh, kw, sy, sx, py, px, _, _ = spatial
        plane = height * width
        channels = inputs // groups
        if (kh != 1 or kw != 1 or sy != 1 or sx != 1 or py or px
                or plane < 8 or channels % 8 or (outputs // groups) % 4):
            continue

        chain = plan.fused.get(index, ())
        post = (index not in plan.q28 and index not in plan.deferred and len(chain) == 2
                and nodes[chain[0]]["op"] == "batchnorm" and nodes[chain[1]]["op"] == "hardswish")
        yield node["params"]["weight"], channels, plane, post


def has_neon_pair_work(spec: ModelSpec, plan: GraphPlan) -> bool:
    """Avoid a larger shared stack frame for one-tile graphs without vector writeback."""
    return any(channels >= 16 and (plane >= 16 or post)
               for _, channels, plane, post in _neon_pointwise_tiles(spec, plan))


def pointwise_work(spec: ModelSpec, plan: GraphPlan) -> dict[str, int]:
    """Count full spatial blocks, including repeated consumers of a shared matrix."""
    work = {}
    for key, _, plane, _ in _neon_pointwise_tiles(spec, plan):
        work[key] = work.get(key, 0) + plane // 8
    return work


def _conv_source(numeric, operators, graph_ops, static_planes=False, regular=None, *,
                 quad=False, neon_post=False):
    quantized = numeric is not None
    kind = numeric.name if quantized else "fp32"
    source = embedded_source(_TEMPLATES / "graph_conv.c.in")
    if quad and "conv2d" in operators:
        source = embedded_source(_TEMPLATES / "graph_quad.c.in") + "\n" + source
    values = {"NEON_POST": embedded_source(_TEMPLATES / "graph_neon_post.h") if neon_post else "",
              "KIND": kind, "TYPE": kind + "_t" if quantized else "float",
              "ACC": f"int{numeric.accumulator_bits}_t" if quantized else "float",
              "QUANT": "1" if quantized else "0", "KIND_UPPER": kind.upper(),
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


def _arm_conv_source(spec, plan, partitions):
    """Test each distinct eligible geometry at compile time using the kernel's own rule."""
    shapes = set()
    pointwise = False
    padded_three = False
    pooled_three = False
    for index, node in enumerate(spec.metadata["nodes"]):
        if index in plan.floating or node["op"] not in {"conv1d", "conv2d"}:
            continue
        _, spatial, _ = spatial_config(spec, node)
        _, iw, _, ow, kh, kw, sy, sx, py, px, _, dx = spatial
        pointwise |= kh == kw == sy == sx == 1 and py == px == 0
        if kh == kw == 3 and sx == dx == px == 1 and 4 <= iw <= 9:
            padded_three = True
            edge = plan.q28.get(index)
            pooled_three |= edge is not None and edge.pool is not None
        if sx == dx == 1 and ow >= 4 and iw >= kw + 3:
            shapes.add((kh, kw, ow))
    # Fused pooling needs a separate compiler and shape check before it can
    # share the four-output kernel. Keep the independent window default here.
    padded_three = padded_three and not (pooled_three or plan.has_resize_window)
    # Independent directives avoid long preprocessing lines on deep graphs.
    guards = [f"#define GRAPH_HAS_POINTWISE {int(pointwise)}"]
    for kh, kw, ow in sorted(shapes):
        guards.extend((f"#if GRAPH_PREFER_TAPS({kh}, {kw}, {ow})",
                       "#define GRAPH_HAS_DSP_TAPS 1", "#else",
                       "#define GRAPH_HAS_SCALAR_TAPS 1", "#endif"))
    source = embedded_source(_TEMPLATES / "graph_arm_conv.h")
    if partitions:
        partitions += "\n\n" + embedded_source(_TEMPLATES / "graph_neon_groups.h")
    source = source.replace("/* GRAPH_INT16_PARTITIONS */", partitions)
    source = source.replace("/* GRAPH_MODEL_WINDOWS */", "\n".join(guards))
    return source.replace("/* GRAPH_PADDED_THREE */",
                          f"#define GRAPH_PADDED_THREE {int(padded_three)}")


def _wide_scalar_projection(spec, plan, pointwise):
    """Require long dot products and at least a twofold drop in input row visits."""
    visits4 = visits16 = 0
    long_rows = False
    for index in plan.q28:
        node = spec.metadata["nodes"][index]
        if node["name"] not in pointwise:
            continue
        outputs, inputs = spec.arrays[node["params"]["weight"]].shape[:2]
        plane = math.prod(node["shape"][2:])
        rows = node["shape"][0] * inputs * outputs
        # Each tail element still needs an independent dot product.
        visits4 += rows * (plane // 4 + plane % 4)
        visits16 += rows * (plane // 16 + plane % 16)
        long_rows |= inputs >= 64 and plane >= 16
    return long_rows and 2 * visits16 <= visits4


def _prefer_scalar_edges(spec, indices):
    """Estimate border work in O(layers), independent of the image dimensions.

    Four outputs share a weight. The second and third must be inside the
    input. Only the first and last blocks can touch a padded column. Favor
    guarded loads when they cover at least half the grouped spatial MACs.
    """
    guarded = total = 0
    for index in indices:
        node = spec.metadata["nodes"][index]
        if node["op"] == "linear":
            continue
        _, shape, (batch, inputs, outputs, groups) = spatial_config(spec, node)
        _, width, height, columns, kh, kw, _, step, _, pad, _, dx = shape
        if kw == 1 or dx != 1 or step > 2 or columns < 4:
            continue
        # Bounds are in output coordinates. An unaligned prefix runs one column at a time.
        left = (pad + step - 1) // step
        right = (width + pad - kw) // step
        first = max(0, left - 1)
        last = min(columns - 4, right - 2)
        count = max(0, (last - first) // 4 + 1)
        if count:
            end = first + 4 * (count - 1)
            touched = int(first < left) + int(end + 3 > right)
            cost = batch * height * outputs * (inputs // groups) * kh * kw
            guarded += cost * min(count, touched)
            total += cost * count
    return total > 0 and 2 * guarded >= total


def _compact_q28_windows(spec, indices):
    """Bound inlining to short, fixed-size 2-D convolution chains."""
    if not 1 <= len(indices) <= 3:
        return False
    has_spatial = False
    for index in indices:
        node = spec.metadata["nodes"][index]
        if node["op"] != "conv2d":
            return False
        _, spatial, channels = spatial_config(spec, node)
        ih, iw, _, _, kh, kw, sy, sx, py, px, dy, dx = spatial
        # Do not duplicate the fallback loops for irregular windows or large planes.
        if not (4 <= iw <= 9 and 4 <= ih <= 9 and sy == sx == dy == dx == 1):
            return False
        if max(channels[1:3]) > 32 or channels[0] != 1:
            return False
        if (kh, kw, py, px) == (3, 3, 1, 1):
            has_spatial = True
        elif (kh, kw, py, px) != (1, 1, 0, 0):
            return False
    return has_spatial


def _row_width(spec, indices, *, separable=False):
    """Prove full horizontal tiles for every call to the shared scanner.

    Return the narrowest plane, or zero if any layer needs the generic
    boundary checks. A depthwise block includes a separate 1x1 projection.
    """
    nodes = spec.metadata["nodes"]
    width = 8
    if not 1 <= len(indices) <= 3:
        return 0
    if separable and len(indices) != 3:
        return 0
    for pos, i in enumerate(indices):
        if nodes[i]["op"] != "conv2d":
            return 0
        _, spatial, channels = spatial_config(spec, nodes[i])
        h, w, oh, ow, kh, kw, sy, sx, py, px, dy, dx = spatial
        batch, inputs, outputs, groups = channels
        if (batch != 1 or max(inputs, outputs) > 32 or w not in (4, 8)
                or not 4 <= h <= 9 or (oh, ow) != (h, w)
                or (sy, sx, dy, dx) != (1, 1, 1, 1)):
            return 0
        kernel = (1, 1, 0, 0) if separable and pos == 2 else (3, 3, 1, 1)
        if (kh, kw, py, px) != kernel:
            return 0
        if separable and pos == 1:
            if not (groups == inputs == outputs and groups > 1):
                return 0
        elif groups != 1:
            return 0
        width = min(width, w)
    return width


def _centered_windows(spec, plan, goal):
    """Collect (kernel, stride, input width) for safe four- and eight-column scans."""
    if goal == "flash" or plan.scales or plan.has_resize_window:
        return {}
    windows = {}
    for i, node in enumerate(spec.metadata["nodes"]):
        if node["op"] != "conv2d":
            continue
        _, shape, _ = spatial_config(spec, node)
        width, k, stride = shape[1], shape[4], shape[7]
        if (k, stride) not in ((3, 1), (5, 1), (5, 2)) or width < 4 * stride:
            continue
        if shape[5:] == [k, stride, stride, k // 2, k // 2, 1, 1]:
            windows[i] = k, stride, width
    return windows


def _schedule_five(spec, plan, flags, indices, windows):
    """A stride-two Neon load requires sixteen real input bytes on its first block."""
    five = {i: stride for i, (k, stride, width) in windows.items()
            if k == 5 and (stride == 1 or width >= 16)}
    strides = {five[i] for i in indices if i in five}
    if not strides:
        return
    flags["FIVE_WINDOWS"] = True
    flags["FIVE_ONLY"] = all(i in five for i in indices)
    flags["FIVE_STEP"] = next(iter(strides)) if len(strides) == 1 else 0
    nodes = spec.metadata["nodes"]
    if any(nodes[i]["attrs"]["groups"] > 1 for i in indices if i in five):
        flags["FIVE_GROUPS"] = True
    if any(i not in plan.q28 for i in indices if i in five):
        flags["FIVE_OUTPUT"] = True
    if (flags.get("NEON_CANDIDATE") and flags["FIVE_ONLY"] and strides == {1}
            and all(nodes[i]["shape"][0] == 1 and nodes[i]["shape"][-1] == 8 for i in indices)
            and any(i in plan.q28 and plan.q28[i].pool is not None
                    and nodes[i]["attrs"]["groups"] == 1
                    and nodes[i]["shape"][1] % 2 == 0 for i in indices)):
        flags["FIVE_POOL"] = True


def _schedule_rows(spec, plan, flags, indices, target):
    """Keep graph proofs independent of the compiler's ISA selection."""
    if plan.has_resize_window or plan.packed or not flags["Q28_RELU"]:
        return
    dsp = supports_arm_dsp(target)
    if plan.recompute:
        # A second pass changes which channels are scanned, never their shape.
        # Reuse the row proof without enabling a pool that assumes all sums fit.
        if dsp and flags["ALLOW_M_CORE"] and len(indices) >= 2:
            if _row_width(spec, indices):
                flags["COMPACT_POOL_ROWS"] = True
            elif _row_width(spec, indices, separable=True):
                flags["SEPARABLE_ROWS"] = True
        return
    if plan.scales:
        # Static max pooling also calls the scanner. Prove *all* calls,
        # including rows omitted from regular_convs by pool fusion.
        if not (flags["ALLOW_M_CORE"] and plan.fused_max_pools):
            return
        nodes = spec.metadata["nodes"]
        scans = sorted(i for i in plan.q28 if nodes[i]["op"] != "linear")
        if len(scans) >= 2 and _row_width(spec, scans):
            flags["COMPACT_POOL_ROWS"] = True
        elif (dsp and _row_width(spec, scans, separable=True)
              and plan.q28[scans[-1]].pool is not None):
            # For static depthwise + pointwise the M7 general window is
            # faster. Leave the final core check to the target compiler.
            flags["SEPARABLE_ROWS"] = True
        return
    if dsp and _compact_q28_windows(spec, indices):
        flags["COMPACT_Q28"] = True
    width = _row_width(spec, indices)
    # Inline two complete tiles only when the scanner is shared by at
    # most two unpooled layers or used by just one fused pool on M4.
    if flags.get("M4_CANDIDATE") and width == 8 and len(indices) <= 2:
        if (all(plan.q28[i].pool is None for i in indices)
                or (len(indices) == 1 and graph_q28.pool3_eligible(spec, plan, indices[0]))):
            flags["M4_INLINE_ROWS"] = True
    # A full Neon vector covers one row even when no layer fuses a pool.
    # RVV retains its own dispatch for variable-length vectors.
    if flags.get("NEON_CANDIDATE") and width == 8:
        flags["NEON_ROWS"] = True
    if len(indices) < 2:
        return
    separate = 0 if width else _row_width(spec, indices, separable=True)
    if flags.get("NEON_CANDIDATE") and separate == 8:
        flags["NEON_SEPARABLE_ROWS"] = True
    if dsp and separate and plan.q28[indices[-1]].pool is not None:
        flags["SEPARABLE_ROWS"] = True
    if not width or not any(
            graph_q28.pool3_eligible(spec, plan, i) for i in indices):
        return
    if flags["ALLOW_M_CORE"]:
        flags["COMPACT_POOL_ROWS"] = True
    profile = ARM_TARGETS.get(target) or RISCV_TARGETS.get(target)
    if width == 8 and (target == "auto"
                       or (profile and profile.backend in ("neon", "rvv"))):
        flags["VECTOR_ROWS"] = True


def _schedule_neon_patches(spec, plan, flags, regular_convs):
    """Select small NCHW patches only for static, materialized input planes."""
    if not (plan.scales and flags.get("NEON_CANDIDATE")) or plan.has_resize_window:
        return

    nodes = spec.metadata["nodes"]
    for index in (*plan.plane_outputs, *regular_convs):
        if nodes[index]["op"] != "conv2d":
            continue
        _, spatial, channels = spatial_config(spec, nodes[index])
        _, _, oh, ow, kh, kw, sy, sx, py, px, dy, dx = spatial
        batch, inputs, outputs, groups = channels
        if (batch == groups == 1 and inputs <= 4 and outputs >= 8 and ow >= 7
                and kh == kw == 3 and sx == 2 and dy == dx == 1):
            flags["NEON_PLANE_PATCH"] = True
            if index not in plan.plane_outputs:
                flags["NEON_INPUT_PATCH"] = True
        if (batch == 1 and inputs == outputs == groups and groups > 1
                and kh == kw and kw in (3, 5) and sx == sy and sx in (1, 2)
                and px == py == kw // 2 and dx == dy == 1 and min(oh, ow) >= 7):
            flags["NEON_DEPTH_PATCH"] = True


def _schedule_gate_tables(flags, plan, nodes):
    """Emit tables only for a possible full-sized dynamic gate.

    The C guard also checks the actual retained prefix after recomputation.
    Pool relocation can consume the spare bytes and must stay on the scalar path.
    """
    minimum = 256
    if plan.direct_pool is not None:
        return
    for index, edge in plan.q28.items():
        if (edge.activation in ("silu", "hardswish")
                and math.prod(nodes[index]["shape"]) >= minimum):
            flags["GATE_TABLE_MIN"] = minimum
            return


def _schedule_dense(flags, candidates):
    """Omit the mixed dispatch and its constant field on uniform graphs."""
    layers = candidates["kernel_candidates"].get("dense_layers", ())
    choices = {layer["m7_pair"] for layer in layers
               if not layer["replay"] and layer["outputs"] >= 4
               and layer["width"] >= (32 if layer["rescaled"] else 64)}
    if True in choices:
        flags["M7_MIXED_PAIR" if False in choices else "M7_DENSE_PAIR"] = True


def kernel_source(spec, precision, wide_rescale, plan, target, *, goal, dense_panels=False,
                  partitions="", stack_limit=None):
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    float_nodes = plan.floating
    rv = RISCV_TARGETS.get(target)
    dsp = supports_arm_dsp(target)
    arm = ARM_TARGETS.get(target)
    arm_simd = dsp or (arm is not None and arm.backend == "neon")
    flags = {"INT16": plan.numeric == INT16,
             "CONV": bool(ops & {"conv1d", "conv2d"}), "LINEAR": "linear" in ops,
             "QUANTIZE": bool(ops & GRAPH_QUANTIZABLE_OPS) and precision != "fp32",
             "WIDE_RESCALE": wide_rescale, "POOL": bool(ops & POOL),
             "ADAPTIVE": bool(ops & ADAPTIVE_AVG),
             "ALLOW_SIMD": arm_simd,
             "ALLOW_M_CORE": target == "auto" or bool(arm and (arm.schedule or arm.cpu == "cortex-m33")),
             "POST": bool(plan.fused.keys() - plan.deferred),
             "HARDSWISH": "hardswish" in ops, "HARDSIGMOID": "hardsigmoid" in ops}
    flags["STATIC_PLANES"] = bool(plan.per_channel and plan.scales)
    windows = _centered_windows(spec, plan, goal)
    # A mixed tap count requires a branch per row. Depthwise integer windows
    # have only one input plane per group and cannot amortize a long prologue.
    unit_stride = [i for i, (_, stride, _) in windows.items() if stride == 1]
    depthwise = unit_stride and all(
        i in plan.q28 and nodes[i]["attrs"]["groups"] > 1
        and nodes[i]["attrs"]["groups"] == tensor_shape(spec, nodes[i]["inputs"][0])[1]
        for i in unit_stride
    )
    if depthwise or len({windows[i][0] for i in unit_stride}) > 1:
        flags["QUAD_LOOP"] = True
    if any(stride == 2 for _, stride, _ in windows.values()):
        flags["STRIDE_TWO_5"] = True
    if (precision in ("fp32", "int16", "both")
            and any((stride, width) == (1, 8) for _, stride, width in windows.values())):
        flags["FULL_ROW_8"] = True
    if (precision in ("fp32", "both")
            and any(stride == 1 and width > 8 for _, stride, width in windows.values())):
        flags["FP32_LONG_ROW"] = True
    if (goal != "flash" and precision in ("int8", "both")
            and (target == "auto" or (arm and arm.backend == "neon"))):
        flags["NEON_CANDIDATE"] = True
        if (not wide_rescale and flags["HARDSWISH"]
                and any(post for _, _, _, post in _neon_pointwise_tiles(spec, plan))):
            flags["NEON_AFFINE_HSWISH"] = True
        if goal == "speed":
            flags["NEON_SPEED"] = True
    if plan.unsigned_head is not None:
        flags["U8_HEAD"] = True
    if "gru" in ops:
        flags["HAS_GRU"] = True
    if (goal != "flash" and precision in ("fp32", "both") and flags["ALLOW_M_CORE"]
            and not plan.has_resize_window):
        convs = [i for i, node in enumerate(nodes)
                 if node["op"] in ("conv1d", "conv2d")]
        if _row_width(spec, convs):
            flags["FP32_ROWS"] = True
    if plan.recurrent:
        flags["RECURRENT_S8"] = True
        # One short row has no second 16-byte block to overlap. Include
        # classifier and stacked-cell matrices because they share the dot kernel.
        if flags.get("NEON_CANDIDATE"):
            widths = (a.shape[1] for a in spec.arrays.values() if a.ndim == 2)
            if 8 <= max(widths, default=0) <= 16:
                flags["NEON_SHORT_ROWS"] = True
        flags["RECURRENT_INT8_ONLY"] = precision == "int8"
        flags["RECURRENT_PAIR"] = plan.recurrent["block"] == 2
        flags["RECURRENT_BOUNDED"] = plan.recurrent["policy"] == "bounded"
        promoted = set(plan.recurrent.get("int16_activations", ()))
        if promoted:
            flags["MIXED"] = True
            for node in nodes:
                for role, key in node["params"].items():
                    if key in promoted:
                        if node["op"] == "linear":
                            flags["MIXED_LINEAR"] = True
                        elif role.startswith("weight_ih"):
                            flags["MIXED_INPUT"] = True
                        elif role.startswith("weight_hh"):
                            flags["MIXED_FEEDBACK"] = True
        flags["HIDDEN_LIMIT"] = plan.recurrent.get("hidden_code_limit", 127)
        for field, value in plan.recurrent.get("uniform_cell", {}).items():
            flags["CELL_" + field.upper()] = value
        if precision == "int8" and plan.recurrent.get("two_distinct_cells"):
            flags["DISTINCT_CELLS"] = True
        if (goal != "flash" and precision == "int8" and flags["ALLOW_M_CORE"]
                and plan.gate_owner is not None
                and plan.recurrent.get("compact_directions")):
            flags["COMPACT_DIRECTIONS"] = True
    else:
        # Shared dot products also compile for pure CNN, FP32 and INT16
        # graphs. Their preprocessor conditions must be valid with -Wundef.
        flags.update(RECURRENT_S8=False, RECURRENT_INT8_ONLY=False, RECURRENT_PAIR=False,
                     RECURRENT_BOUNDED=False)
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
        flags["LAYER_SCHEDULE"] = precision == "int8" and dsp
        flags["Q28_TILES"] = bool(candidates["depthwise_tile_candidates"]
                                   or candidates["stride2_tile_candidates"])
        joins = plan.dynamic_units.keys() - plan.q28.keys() - plan.resizes.keys()
        joins = {i for i in joins if nodes[i]["op"] not in ADAPTIVE_MAX | graph_integer.TRANSPORT}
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
        if (plan.scales and goal not in ("flash", "ram") and stack_limit is None
                and _wide_scalar_projection(spec, plan, set(families["pointwise"]))):
            flags["SCALAR_WIDE"] = True
        if _prefer_scalar_edges(spec, plan.q28):
            flags["SCALAR_EDGES"] = True
        # The compact reader can omit the horizontal dilation multiply only if
        # every call sharing this C function reads consecutive taps.
        scalar_convs = [node for i, node in enumerate(nodes)
                        if i not in float_nodes and node["op"] in ("conv1d", "conv2d")]
        if scalar_convs and all(node["attrs"].get("dilation", (1,))[-1] == 1
                                and spec.arrays[node["params"]["weight"]].shape[-1] > 1
                                for node in scalar_convs):
            flags["SCALAR_CLIP"] = True
        _schedule_neon_patches(spec, plan, flags, regular_convs)
        # An unused window epilogue can push a pointwise-only graph past GCC's
        # inlining threshold. Keep the scalar edge path for every geometry.
        if plan.scales and flags.get("NEON_CANDIDATE"):
            pointwise = set(families["pointwise"])
            if any(nodes[i]["name"] not in pointwise and nodes[i]["shape"][-1] >= 8
                   for i in regular_convs):
                flags["NEON_WINDOW_WRITE"] = True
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
            parity = graph_integer.common_parity(nodes, plan)
            flags["Q28_MIXED_LUT"] = parity is None
            flags["Q28_LUT_PARITY"] = parity or 0
        if not plan.scales:
            # Linear layers encode one value per channel. Only spatial
            # outputs with a complete eight-element block need this code.
            outputs = (i if plan.q28[i].pool is None else plan.q28[i].pool
                       for i in regular_convs)
            if (flags.get("NEON_CANDIDATE")
                    and any(math.prod(nodes[i]["shape"][2:]) >= 8 for i in outputs)):
                flags["NEON_SPATIAL_PACK"] = True
            flags["Q28_REPLAY"] = bool(plan.recompute)
            flags["Q28_GATES"] = bool(graph_q28.gate_nodes(plan))
            if goal != "flash" and (flags.get("NEON_CANDIDATE")
                                    or (dsp and (target == "auto" or (arm and arm.schedule == 7)))):
                _schedule_gate_tables(flags, plan, nodes)
            for op in ("silu", "hardswish", "hardsigmoid", "abs", "relu6", "tanh", "sigmoid"):
                flags["Q28_" + op.upper()] = any(e.activation == op for e in plan.q28.values())
        flags.update(Q28_STATIC=bool(plan.scales),
                     Q28_POOL=bool(plan.encoded_pools - plan.fused_max_pools.keys()),
                     Q28_FUSED_MAX=bool(plan.fused_max_pools),
                     Q28_RELU=not joins and all(edge.relu for edge in plan.q28.values())
                     and not any(i not in plan.q28 and not u.relu and not u.maximum
                                 for i, u in plan.integer_units.items()),
                     Q28_CONV=bool(regular_convs),
                     Q28_LINEAR=bool(families["linear"]))
        if goal != "flash" and precision == "int8" and not ops & RECURRENT:
            if (dsp and (target == "auto" or (arm and arm.schedule == 7))
                    and flags["Q28_LINEAR"] and not flags["CONV"] and not plan.scales):
                _schedule_dense(flags, candidates)
            if (regular_convs and dsp and (target == "auto" or (arm and arm.schedule == 4))
                    and not (plan.scales or plan.recompute or plan.has_resize_window)):
                flags["M4_CANDIDATE"] = True
            _schedule_rows(spec, plan, flags, regular_convs, target)
            # A mixed graph can still contain full eight-column 3x3 rows.
            # Keep the cheaper whole-graph dispatch when all rows already qualify.
            if (flags.get("NEON_CANDIDATE") and not flags.get("NEON_ROWS")
                    and not flags.get("NEON_SEPARABLE_ROWS") and not flags.get("VECTOR_ROWS")
                    and any(windows[i][0] == 3 and windows[i][2] >= 8
                            for i in regular_convs if i in windows)):
                flags["NEON_STRIPS"] = True
            if flags.get("M4_CANDIDATE") and not flags["Q28_CHANNELS"]:
                # Three inlined convolutions or a single four-column tile
                # incur higher code growth than the two-tile schedule.
                if (not flags["Q28_RELU"] or flags["Q28_POINTWISE"]
                        or flags.get("M4_INLINE_ROWS")
                        or (flags.get("COMPACT_POOL_ROWS") and len(regular_convs) == 2)
                        or (goal == "speed" and len(regular_convs) <= 2)):
                    flags["M4_ROW_MAC"] = True
    if arm_simd and windows and precision in ("int8", "both"):
        # The accumulation window is independent of the destination format.
        # Include every integer convolution before dropping geometry checks.
        convs = [i for i, node in enumerate(nodes)
                 if node["op"] in ("conv1d", "conv2d") and i not in float_nodes]
        _schedule_five(spec, plan, flags, convs, windows)
    if flags["ADAPTIVE"]:
        # The last exclusive endpoint has the largest numerator on each axis.
        flags["ADAPTIVE_32"] = all(
            src * dst <= 0xffffffff
            for node in nodes if node["op"] in ADAPTIVE_AVG
            for src, dst in zip(tensor_shape(spec, node["inputs"][0])[2:], node["shape"][2:])
        )
    specialization_flags(spec, plan, flags)
    code = ["\n".join(f"#define GRAPH_{name} {int(value)}" for name, value in flags.items())]
    if plan.scratch or plan.q28:
        code.append(
            '/* 复用浮点存储要求 int8_t 与 signed char 兼容。指针相减要求类型兼容，\n'
            ' * sizeof 只检查表达式类型，不执行减法。 */\n'
            'typedef char graph_requires_signed_char_t[sizeof((int8_t *)0 - (signed char *)0)];'
        )
    if flags["QUANTIZE"]:
        code.append(embedded_source(LIBRARY / "src/kernels/nn_round.h"))
    if (ops & (RECURRENT_CELLS | {"sigmoid", "tanh", "silu"} | EXTRA_ACTIVATIONS | PROBABILITIES)
            or ("abs" in ops and precision != "fp32")):
        code.append(embedded_source(LIBRARY / "src/nn_math.h"))
    if ops & (AFFINE | RECURRENT):
        code.append(embedded_source(_TEMPLATES / "graph_arm.h"))
    code.append(embedded_source(_TEMPLATES / "graph_quantization.h"))
    if precision != "fp32" and ops & (AFFINE | RECURRENT):
        if target == "auto" or (rv and rv.backend != "portable"):
            code.append(embedded_source(LIBRARY / "include/ai_baseon_c/nn_riscv_caps.h"))
            code.append(f"#define GRAPH_ALLOW_RVV {int(not rv or rv.backend == 'rvv')}")
            code.append(f"#define GRAPH_ALLOW_NUCLEI {int(not rv or rv.backend == 'nuclei_dsp')}")
            code.append(embedded_source(_TEMPLATES / "graph_riscv.h"))
        if target == "auto" and goal != "flash" and not flags["INT16"]:
            # A native test build may enable AVX2. MCU-only packages omit it.
            code.extend((
                "#if defined(__AVX2__) && __AVX2__ && !defined(__OPTIMIZE_SIZE__)",
                "#define GRAPH_AVX2_AVAILABLE 1",
                embedded_source(LIBRARY / "src/kernels/backends/avx2_ops.h"),
                "#endif",
            ))
        dot = embedded_source(_TEMPLATES / "graph_dot.h")
        code.append(dot.replace('#include "graph_arm.h"', ""))
        if dense_panels:
            code.append(embedded_source(_TEMPLATES / "graph_dense_panel.h"))
    if flags.get("MIXED"):
        code.append(embedded_source(_TEMPLATES / "graph_mixed.h"))
    code.append(embedded_source(_TEMPLATES / "graph_spatial.h"))
    if ops & ADAPTIVE_MAX:
        template = embedded_source(_TEMPLATES / "graph_adaptive_max.c.in")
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
        code.append(embedded_source(_TEMPLATES / "graph_normalize.c.in"))
    if ops & PROBABILITIES:
        code.append(embedded_source(_TEMPLATES / "graph_softmax.c.in"))
    if "pad" in ops:
        template = embedded_source(_TEMPLATES / "graph_pad.c.in")
        axes, kernel = template.split("/* GRAPH_PAD_KERNEL */")
        code.append(axes)
        pads = {i for i, node in enumerate(nodes) if node["op"] == "pad"}
        byte_pads = pads.intersection(plan.integer_units or plan.dynamic_units)
        if precision != "int8" or pads - byte_pads:
            code.append(kernel.replace("graph_pad_copy", "graph_pad")
                        .replace("graph_pad_value_t", "float").replace("GRAPH_FILL", "cfg->value"))
        if byte_pads:
            code.append(kernel.replace("graph_pad_copy", "graph_pad_s8")
                        .replace("graph_pad_value_t", "int8_t").replace("GRAPH_FILL", "0"))
    if plan.resizes:
        code.append(embedded_source(_TEMPLATES / "graph_resize.h"))
    if "silu" in ops and precision in ("int8", "both"):
        code.append(embedded_source(LIBRARY / "src/kernels/nn_silu_s8.h"))
    floating = ops if precision in ("fp32", "both") else {nodes[i]["op"] for i in float_nodes}
    integer = {node["op"] for i, node in enumerate(nodes) if i not in float_nodes}
    quad = bool(windows)
    if (precision != "fp32" and integer & {"conv1d", "conv2d"}
            and (arm_simd or flags.get("COMPACT_POOL_ROWS"))):
        code.append(_arm_conv_source(spec, plan, partitions))
    if flags.get("FIVE_WINDOWS"):
        code.append(embedded_source(_TEMPLATES / "graph_five.h"))
    if quad and "conv2d" in floating:
        code.append("#if defined(GRAPH_FP32_NEON)\n#define NN_F32_WINDOW_NEON 1\n#endif")
        code.append(embedded_source(LIBRARY / "src/kernels/nn_f32_window.h"))
    if "linear" in floating:
        code.append("#if defined(GRAPH_FP32_NEON)\n#define NN_F32_DOT_NEON 1\n#endif")
        code.append(embedded_source(LIBRARY / "src/kernels/nn_f32_dot.h"))
    if floating & AFFINE:
        code.append(_conv_source(None, floating, ops, quad=quad))
    if precision != "fp32" and integer & AFFINE:
        promoted = set(plan.recurrent.get("int16_activations", ()))
        regular = {node["op"] for i, node in enumerate(nodes)
                   if i not in float_nodes and i not in plan.q28 and i not in plan.plane_outputs
                   and node["params"].get("weight") not in promoted}
        code.append(_conv_source(plan.numeric, integer, ops, flags["STATIC_PLANES"], regular,
                                 quad=quad, neon_post=flags.get("NEON_AFFINE_HSWISH", False)))
    if flags.get("NEON_PLANE_PATCH"):
        code.append(embedded_source(_TEMPLATES / "graph_neon_patch.h"))
    if "PATCH_TAPS" in flags:
        code.append(embedded_source(_TEMPLATES / "graph_arm_patch.h"))
    if plan.plane_outputs:
        code.append(embedded_source(_TEMPLATES / "graph_planes.c.in"))
    if plan.per_channel - plan.q28.keys():
        depthwise = embedded_source(_TEMPLATES / "graph_depthwise.h")
        code.append(depthwise.replace("@KIND@", plan.numeric.name))
    if plan.q28:
        patches = flags.get("NEON_DEPTH_PATCH") or flags.get("NEON_INPUT_PATCH")
        if flags["Q28_TILES"]:
            code.append(embedded_source(_TEMPLATES / "graph_int8_tile.h"))
        elif patches:
            # A seven-column plane has no complete interior tile. Only the
            # padded AArch64 path can use the existing row dot product here.
            code.extend(("#if defined(GRAPH_NEON_A64)",
                         embedded_source(_TEMPLATES / "graph_int8_tile.h"), "#endif"))
        row_paths = ("VECTOR_ROWS", "NEON_ROWS", "NEON_SEPARABLE_ROWS", "NEON_STRIPS", "FIVE_POOL")
        if any(flags.get(key) for key in row_paths):
            code.append(embedded_source(_TEMPLATES / "graph_vector_rows.h"))
        fixed = embedded_source(_TEMPLATES / "graph_q28.h")
        spatial = embedded_source(_TEMPLATES / "graph_neon_spatial.h") if patches else ""
        fixed = fixed.replace("/* GRAPH_NEON_SPATIAL */", spatial)
        if flags.get("SITE_PATCH") or flags.get("SITE_PATCH_M7") or flags.get("RING_BYTES"):
            fixed = fixed.replace("/* GRAPH_ARM_SPATIAL */",
                                  embedded_source(_TEMPLATES / "graph_arm_spatial.h"))
        panel = "#define GRAPH_PANEL_ENABLED 0"
        if "dsp_panel" in candidates["kernel_candidates"] and dsp:
            panel = embedded_source(_TEMPLATES / "graph_pointwise.h").rstrip()
        code.append(fixed.replace("/* GRAPH_POINTWISE_PANEL */", panel))
        if plan.channel_gates:
            code.append(embedded_source(_TEMPLATES / "graph_channel_gate.h"))
        if not plan.scales:
            code.append(embedded_source(LIBRARY / "src/kernels/nn_requant.h"))
            dynamic = embedded_source(_TEMPLATES / "graph_dynamic.h")
            gates = (embedded_source(_TEMPLATES / "graph_gate_table.h").rstrip()
                     if "GATE_TABLE_MIN" in flags else "")
            code.append(dynamic.replace("/* GRAPH_GATE_TABLE */", gates))
            if any(graph_q28.pool3_eligible(spec, plan, i) for i in plan.q28):
                code.append(embedded_source(_TEMPLATES / "graph_pool3.h"))
        if plan.static_strips and not dsp:
            code.append("#define GRAPH_STATIC_PACK_ACTIVE 0")
        elif plan.packed or plan.static_strips:
            code.append(embedded_source(_TEMPLATES / "graph_packed.h"))
    if ops & RECURRENT:
        from .recurrent_graph_c import recurrent_source
        code.append(recurrent_source(ops, int8=flags.get("RECURRENT_S8", False)))
    # Inline headers become part of the main translation unit in a single-file
    # graph. Armclang otherwise diagnoses helpers for unselected kernel paths.
    # Restore all diagnostics before the generated model and its public API.
    return (
        "/* 仅内嵌头文件允许保留其他目标分支的内联函数。 */\n"
        "#if defined(__clang__)\n"
        "#pragma clang diagnostic push\n"
        '#pragma clang diagnostic ignored "-Wunused-function"\n'
        "#endif\n\n"
        + "\n\n".join(code)
        + "\n\n#if defined(__clang__)\n"
        "#pragma clang diagnostic pop\n"
        "#endif\n"
    )
