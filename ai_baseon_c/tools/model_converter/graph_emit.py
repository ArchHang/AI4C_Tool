"""Emit fixed-shape operator graphs as standalone, reentrant C11 inference packages."""

import json
import math
import re
from dataclasses import replace
from numbers import Real
from pathlib import Path
from textwrap import indent

import numpy as np

from library_sources import F407_FLAGS, LIBRARY, RUNTIME_TARGETS, bundled_build_notes
from . import graph_integer, graph_q28
from .c_graph import emit_common, emit_header, entry_signature, float_literal
from .c_layout import render_c
from .quantization import quantize_rows
from .graph_memory import Scratch, place_scratch
from .schema import ConversionError, GRAPH_INT8_POINTWISE, GRAPH_QUANTIZABLE_OPS
from .graph_plan import AFFINE as _SPATIAL_AFFINE, VIEWS as _VIEWS, compact_intervals, make_plan


_TEMPLATES = Path(__file__).parent
_EXTRA_ACTIVATIONS = {"hardswish", "hardsigmoid", "leaky_relu", "softplus", "gelu"}
# F446 measurements cross over at 31–42 elements. Small tensors also save 256 bytes of RAM.
_SILU_TABLE_MIN_ELEMENTS = 64
_RECURRENT = {"rnn", "lstm", "recurrent_view", "tensor_slice"}
_IN_PLACE = ({"relu", "relu6", "sigmoid", "tanh", "add", "mul", "batchnorm"}
             | GRAPH_INT8_POINTWISE | _EXTRA_ACTIVATIONS)
_POOL = {"avgpool1d", "avgpool2d", "maxpool1d", "maxpool2d"}
_ADAPTIVE = {"adaptiveavgpool1d", "adaptiveavgpool2d"}
_CHECK_FINITE = (_SPATIAL_AFFINE | _POOL | _ADAPTIVE
                 | {"rnn", "lstm", "add", "mul", "batchnorm", "leaky_relu", "softplus"})
_LIMIT = 0x7fffffff


def _elements(shape):
    if not shape or any(type(n) is not int or n <= 0 for n in shape):
        raise ConversionError(f"Expected positive fixed dimensions, got {shape}")
    count = math.prod(shape)
    if count > _LIMIT // 4:
        raise ConversionError(f"Tensor {shape} exceeds the portable 32-bit float object limit")
    return count


def _shape(spec, index):
    return spec.dimensions["input_shape"] if index == -1 else spec.metadata["nodes"][index]["shape"]


def _weights(node):
    if node["op"] in _SPATIAL_AFFINE:
        return {"weight"}
    if node["op"] in ("rnn", "lstm"):
        return {name for name in node["params"] if name.startswith("weight_")}
    return set()


def _parameter_kinds(spec, precision, plan):
    if precision not in ("int8", "both", "fp32"):
        raise ConversionError("precision must be fp32, int8 or both")
    floating, quantized, scales = set(), set(), set()
    for index, node in enumerate(spec.metadata["nodes"]):
        weights = set() if index in plan.floating else _weights(node)
        folded = plan.scales and (index in plan.q28 or index in plan.encoded_tail)
        for role, key in node["params"].items():
            if precision != "int8" or (role not in weights and not folded):
                floating.add(key)
            if precision != "fp32" and role in weights:
                quantized.add(key)
                if not folded:
                    scales.add(key)
    if precision != "fp32" and not any(
            node["op"] in GRAPH_QUANTIZABLE_OPS for node in spec.metadata["nodes"]):
        raise ConversionError("This graph has no INT8 operators; select fp32")
    for name in floating | quantized:
        array = spec.arrays[name]
        _elements(array.shape)
        if name in quantized and math.prod(array.shape[1:]) * 127**2 > _LIMIT:
            raise ConversionError(f"INT8 dot product for {name} may overflow int32; select fp32")
    return floating, quantized, scales


def _workspace(spec, precision, plan):
    """Map aliases and last reads, then first-fit tensor intervals in one float arena."""
    nodes = spec.metadata["nodes"]
    source_count = _elements(_shape(spec, -1))
    roots, ends, counts = {-1: -1}, {-1: -1}, {-1: source_count}
    quant_scratch = recurrent_scratch_size = 0
    quant_scratch_node = None
    requests = []
    last_reader = {producer: i for i, producer in plan.reused.items()}
    silu_table = False
    for index, node in enumerate(nodes):
        op, sources = node["op"], node["inputs"]
        counts[index] = _elements(node["shape"])
        if op in _VIEWS and counts[index] != counts[sources[0]]:
            raise ConversionError(f"View at node {index} changes the number of elements")
        roots[index] = roots[sources[0]] if op in _VIEWS else index
        ends[index] = index
        for source in sources:
            ends[roots[source]] = index
        if (precision != "fp32" and op in _SPATIAL_AFFINE and index not in plan.floating
                and index not in plan.encoded_inputs):
            needed = counts[sources[0]]
            if index in plan.per_channel and index not in plan.q28:
                needed = math.prod(_shape(spec, sources[0])[2:])
            if index not in plan.reused:
                last = last_reader.get(index, index)
                final = plan.fused.get(last, (last,))[-1]
                requests.append(Scratch("codes", index, final, needed))
            if needed > quant_scratch:
                quant_scratch = needed
                quant_scratch_node = node["name"]
        if (precision != "fp32" and op == "silu" and index not in plan.encoded_tail
                and counts[index] >= _SILU_TABLE_MIN_ELEMENTS):
            silu_table = True
            requests.append(Scratch("silu_table", index, index, 256))
        if op in _RECURRENT:
            from .recurrent_graph_c import recurrent_scratch
            required = recurrent_scratch(node, _shape(spec, sources[0]), quantized=precision != "fp32")
            recurrent_scratch_size = max(recurrent_scratch_size, required)
            if required:
                requests.append(Scratch("recurrent", index, index, required * 4))
    output = spec.metadata["output"]
    if output not in roots or counts[output] != spec.dimensions["num_classes"]:
        raise ConversionError("Graph output is missing or disagrees with the declared output size")
    ends[roots[output]] = len(nodes)
    graph_q28.compact_counts(plan, counts, precision)
    offsets, aliases, active, capacity = {}, {}, {}, 0
    for index in range(-1, len(nodes)):
        if index == -1 and plan.direct_input:
            # Float input is read in place, byte input is converted directly to codes.
            offsets[index] = 0
            continue
        if roots[index] != index:
            offsets[index] = offsets[roots[index]]
            aliases[index] = aliases[roots[index]]
            continue
        size = counts[index]
        active = {root: offset for root, offset in active.items() if ends[root] >= index}
        reuse = None
        if index >= 0 and nodes[index]["op"] in _IN_PLACE:
            candidates = nodes[index]["inputs"]
            if index in plan.merged_sums:
                # Write the result into the private projection, preserving
                # the skip input until its final read even for x + f(x).
                candidates = [index - 1]
            for source in candidates:
                root = roots[source]
                if index in plan.integer_units and nodes[source]["shape"] != nodes[index]["shape"]:
                    # Byte counts can round to the same word for a gate and
                    # its expanded plane. Never overwrite a broadcast operand.
                    continue
                if ends[root] == index and counts[root] == size:
                    reuse = root
                    break
        if reuse is None:
            offset = 0
            for root, start in sorted(active.items(), key=lambda pair: pair[1]):
                if offset + size <= start:
                    break
                offset = start + counts[root]
        else:
            offset = active.pop(reuse)
        offsets[index] = active[index] = offset
        aliases[index] = index if reuse is None else aliases[reuse]
        capacity = max(capacity, offset + size)
    offsets, capacity = compact_intervals(offsets, aliases, ends, counts, capacity)
    members = [("float", "arena", capacity)]
    if plan.q28 and not plan.scales:
        members.append(("float", "q28_step", 1))
    if plan.peaks or (plan.reused and not plan.scales):
        members.append(("float", "code_scale", 1))
    if recurrent_scratch_size:
        members.append(("float", "recurrent", recurrent_scratch_size))
    if quant_scratch:
        members.append(("int8_t", "codes", quant_scratch))
    if silu_table:
        members.append(("int8_t", "silu_table", 256))
    original_bytes = _workspace_bytes(members)
    members, scratch = place_scratch(members, requests, aliases, ends, offsets, counts)
    if _workspace_bytes(members) > 0x7fffff00:
        raise ConversionError("Combined graph workspace exceeds the portable 32-bit object limit")
    # The high-water mark is a property of the final placement. The largest
    # single output need not reach it when residual inputs are still live.
    peak = next(i for i in aliases if offsets[i] + counts[i] == capacity)
    locations = {
        "workspace_peak_node": nodes[peak]["name"] if peak >= 0 else "input",
        "quant_scratch_node": quant_scratch_node,
        "scratch_reuse_bytes": original_bytes - _workspace_bytes(members),
        "scratch_offsets_bytes": {nodes[i]["name"]: offset * 4 for i, offset in scratch.items()},
    }
    locations.update(graph_q28.describe(spec, plan))
    return offsets, members, locations, replace(plan, scratch=scratch)


def _workspace_bytes(members):
    return sum((4 if ctype == "float" else 1) * count for ctype, _, count in members)


def _needs_step(plan, i):
    return i not in plan.encoded_tail and (i not in plan.q28 or i not in plan.encoded_inputs)


def _resources(spec, kinds, members, counts, plan):
    floating, quantized, scales = kinds
    sizes = {}
    for key, array in spec.arrays.items():
        sizes[key] = int(array.nbytes if key in floating else 0)
        if key in quantized:
            sizes[key] += int(array.size)
        if key in scales:
            sizes[key] += 4 * int(array.shape[0])
    # Keep generated tables outside the namespace of checkpoint identifiers.
    sizes.update({f"activation_step:{i}": 4 * n for i, n in counts.items()
                  if _needs_step(plan, i)})
    if plan.scales:
        for i in plan.q28:
            key = spec.metadata["nodes"][i]["params"]["weight"]
            sizes[f"q28_rows:{i}"] = 16 * int(spec.arrays[key].shape[0])
        extra = graph_integer.extra_bytes(spec.metadata["nodes"], plan)
        sizes.update({f"q28_extra:{i}": n for i, n in extra.items()})
    total = sum(sizes.values())
    if total > _LIMIT:
        raise ConversionError("Parameter arrays exceed the portable signed 32-bit byte limit")
    memory = {"parameter_array_bytes": total, "fp32_bn_helper_bytes": 0,
              "workspace_bytes_lower_bound": _workspace_bytes(members),
              "cache_policy": "none", "weight_cache": {"policy": "none", "allocated_bytes": 0},
              "workspace_members": [{"type": t, "name": n, "elements": k} for t, n, k in members]}
    return sizes, memory


def graph_resources(spec, precision, fp32_depthwise=False, depthwise_per_channel=False,
                    activation_policy="dynamic", q28=False):
    """Return Studio's per-array payload and workspace accounting without quantizing weights."""
    plan = make_plan(spec, precision, fp32_depthwise, depthwise_per_channel)
    counts = {}
    if activation_policy == "static":
        from .graph_calibration import scale_counts
        counts = scale_counts(spec, plan, precision)
        plan = replace(plan, scales=counts, peaks={})
    elif activation_policy != "dynamic":
        raise ConversionError("Unknown activation policy")
    plan = graph_q28.select(spec, plan, q28, precision)
    kinds = _parameter_kinds(spec, precision, plan)
    _, members, locations, _ = _workspace(spec, precision, plan)
    payload, memory = _resources(spec, kinds, members, counts, plan)
    return payload, {**memory, **locations}


def _as_hw(values, default):
    if len(values) == 1:
        return default, values[0]
    if len(values) != 2:
        raise ConversionError(f"Expected one or two spatial dimensions, got {values}")
    return tuple(values)


def _spatial_config(spec, node):
    """Lower 1-D tensors to height 1 and keep all offsets within signed 32-bit indices."""
    op, attrs = node["op"], node["attrs"]
    src = _shape(spec, node["inputs"][0])
    dst = node["shape"]
    ih, iw = _as_hw(src[2:], 1)
    oh, ow = _as_hw(dst[2:], 1)
    if op in _ADAPTIVE:
        return "adaptive", [ih, iw, oh, ow] + [0] * 8, [src[0] * src[1]]
    if op in _SPATIAL_AFFINE:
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
            (oh - 1) * sy + (kh - 1) * dy, (ow - 1) * sx + (kw - 1) * dx) > _LIMIT
            or min(spatial) < 0):
        raise ConversionError(f"Spatial indexing at {node['name']} exceeds signed 32-bit bounds")
    return kind, spatial, other


def _config_decl(spec, index, node):
    if node["op"] == "linear":
        shape = _shape(spec, node["inputs"][0])
        dims = f"{math.prod(shape[:-1])}, {shape[-1]}, {node['shape'][-1]}"
        return f"static const graph_dense_t graph_cfg_{index} = {{{dims}}};"
    kind, spatial, other = _spatial_config(spec, node)
    dimensions = ", ".join(map(str, spatial))
    if kind == "pool":
        # PyTorch casts the fixed int64 divisor to the accumulation dtype.
        other = [*other[:-1], float_literal(np.int64(other[-1]).astype(np.float32))]
    fields = ", ".join(map(str, other))
    if kind == "adaptive":
        return f"static const graph_spatial_t graph_cfg_{index} = {{{dimensions}}};"
    return f"static const graph_{kind}_t graph_cfg_{index} = {{{{{dimensions}}}, {fields}}};"


def _conv_source(quantized, operators, graph_ops, static_planes=False, regular=None):
    source = (_TEMPLATES / "graph_conv.c.in").read_text(encoding="utf-8")
    values = {"KIND": "int8" if quantized else "fp32", "TYPE": "int8_t" if quantized else "float",
              "ACC": "int32_t" if quantized else "float",
              "INT8": "1" if quantized else "0",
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


def _kernel_source(spec, precision, wide_rescale, plan, target):
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    float_nodes = plan.floating
    flags = {"CONV": bool(ops & {"conv1d", "conv2d"}), "LINEAR": "linear" in ops,
             "QUANTIZE": bool(ops & GRAPH_QUANTIZABLE_OPS) and precision != "fp32",
             "WIDE_RESCALE": wide_rescale, "POOL": bool(ops & _POOL), "ADAPTIVE": bool(ops & _ADAPTIVE),
             "ALLOW_SIMD": target == "auto", "POST": bool(plan.fused.keys() - plan.deferred),
             "HARDSWISH": "hardswish" in ops, "HARDSIGMOID": "hardsigmoid" in ops}
    flags["STATIC_PLANES"] = bool(plan.per_channel and plan.scales)
    if plan.q28:
        if (precision == "int8"
                and all(n["op"] not in _POOL or i in plan.encoded_pools or i in plan.integer_units
                        for i, n in enumerate(nodes))):
            flags["Q28_ONLY_POOL"] = True
        if precision == "int8":
            flags["ADAPTIVE"] = any(n["op"] in _ADAPTIVE and i not in plan.integer_units
                                    for i, n in enumerate(nodes))
        flags["Q28_MEAN"] = any(nodes[i]["op"] in graph_integer.MEAN for i in plan.integer_units)
        flags["Q28_POINTWISE"] = bool(plan.scales) and any(
            nodes[i]["op"] != "linear"
            and math.prod(spec.arrays[nodes[i]["params"]["weight"]].shape[2:]) == 1
            for i in plan.q28)
        flags["Q28_LUT"] = any(u.lookup is not None for u in plan.integer_units.values())
        flags["Q28_RESIDUAL"] = bool(plan.merged_sums)
        if flags["Q28_LUT"]:
            flags["Q28_RADIUS"] = graph_integer.LUT_RADIUS
        flags.update(Q28_STATIC=bool(plan.scales), Q28_POOL=bool(plan.encoded_pools),
                     Q28_RELU=all(edge.relu for edge in plan.q28.values())
                     and not any(i not in plan.q28 and not u.relu and not u.maximum
                                 for i, u in plan.integer_units.items()),
                     Q28_CONV=any(nodes[i]["op"] != "linear" for i in plan.q28),
                     Q28_LINEAR=any(nodes[i]["op"] == "linear" for i in plan.q28))
    code = ["\n".join(f"#define GRAPH_{name} {int(value)}" for name, value in flags.items())]
    if plan.scratch or plan.q28:
        code.append('/* 临时编码只覆盖已失效的浮点对象，按字符类型访问其存储。 */\n'
                    '_Static_assert(_Generic((int8_t)0, signed char: 1, default: 0),\n'
                    '               "Workspace reuse requires signed char for int8_t");')
    if flags["QUANTIZE"]:
        code.append((LIBRARY / "src/kernels/nn_round.h").read_text(encoding="utf-8"))
    if (ops & ({"rnn", "lstm", "sigmoid", "tanh", "silu"} | _EXTRA_ACTIVATIONS)
            or ("abs" in ops and precision != "fp32")):
        code.append((LIBRARY / "src/nn_math.h").read_text(encoding="utf-8"))
    code.append((_TEMPLATES / "graph_spatial.h").read_text(encoding="utf-8"))
    if precision != "fp32" and ops & (_SPATIAL_AFFINE | _RECURRENT):
        code.append((_TEMPLATES / "graph_int8_backend.h").read_text(encoding="utf-8"))
    if "silu" in ops and precision != "fp32":
        code.append((LIBRARY / "src/kernels/nn_silu_s8.h").read_text(encoding="utf-8"))
    floating = ops if precision != "int8" else {nodes[i]["op"] for i in float_nodes}
    integer = {node["op"] for i, node in enumerate(nodes) if i not in float_nodes}
    if floating & _SPATIAL_AFFINE:
        code.append(_conv_source(False, floating, ops))
    if precision != "fp32" and integer & _SPATIAL_AFFINE:
        regular = {node["op"] for i, node in enumerate(nodes)
                   if i not in float_nodes and i not in plan.q28}
        code.append(_conv_source(True, integer, ops, flags["STATIC_PLANES"], regular))
    if plan.per_channel - plan.q28.keys():
        code.append((_TEMPLATES / "graph_depthwise.h").read_text(encoding="utf-8"))
    if plan.q28:
        code.append((_TEMPLATES / "graph_q28.h").read_text(encoding="utf-8"))
    if ops & _RECURRENT:
        from .recurrent_graph_c import recurrent_source
        code.append(recurrent_source(ops))
    return "\n\n".join(code)


def _pointer(offset):
    return f"(workspace->arena + {offset}u)"


def _permute(source, destination, shape, axes):
    """Copy maximal contiguous runs in output order; both buffers are disjoint."""
    output = [shape[axis] for axis in axes]
    block = 1
    first = len(axes)
    while first:
        axis = axes[first - 1]
        if shape[axis] != 1 and math.prod(shape[axis + 1:]) != block:
            break
        block *= shape[axis]
        first -= 1
    runs = math.prod(output[:first])
    if runs == 1:
        return f"memcpy({destination}, {source}, {block}u * sizeof(float));"
    offsets = []
    for index, axis in enumerate(axes[:first]):
        if shape[axis] != 1:
            stride = math.prod(output[index + 1:first])
            source_stride = math.prod(shape[axis + 1:])
            offsets.append(f"((i / {stride}u) % {shape[axis]}u) * {source_stride}u")
    address = " + ".join(offsets)
    if block == 1:
        copy = f"{destination}[i] = {source}[{address}];"
    else:
        copy = f"memcpy({destination} + i * {block}u, {source} + ({address}), {block}u * sizeof(float));"
    return f"for (size_t i = 0; i < {runs}u; i++) {{\n    {copy}\n}}"


def _concat(sources, destination, shapes, axis):
    # Each source contributes a contiguous run for every shared outer index.
    runs = math.prod(shapes[0][:axis])
    widths = [math.prod(shape[axis:]) for shape in shapes]
    stride = sum(widths)
    offset = 0
    copies = []
    for source, width in zip(sources, widths):
        write = f"{destination} + {offset}u"
        if runs > 1:
            write += f" + i * {stride}u"
            source += f" + i * {width}u"
        copies.append(f"memcpy({write}, {source}, {width}u * sizeof(float));")
        offset += width
    # The destination is disjoint from every input. A wide concat can therefore
    # be grouped by whole input tensors without changing their output offsets.
    stages = []
    copies_per_block = 24  # allow up to three lines per wrapped memcpy
    for start in range(0, len(copies), copies_per_block):
        block = "\n".join(copies[start:start + copies_per_block])
        if runs > 1:
            block = f"for (size_t i = 0; i < {runs}u; i++) {{\n{indent(block, '    ')}\n}}"
        stages.append(block)
    return stages


def _pointwise_int8(op, index, src, dst, count, plan):
    scale = f"scale_{index}"
    step = f"activation_step_{index}[0]" if plan.scales else f"graph_symmetric_scale({src}, {count}u)"
    setup = f"const float {scale} = {step};"
    if op == "abs":
        expression = "nn_abs_s8_code(input_code)"
    else:
        key = f"silu_scale_{index}"
        setup += f"\nconst uint64_t {key} = nn_silu_scale_q48({scale});"
        if count >= _SILU_TABLE_MIN_ELEMENTS:
            table = plan.buffer(index, "silu_table")
            setup += f"\n\nnn_build_silu_s8_table({key}, {table});"
            expression = f"{table}[(int32_t)input_code + 128]"
        else:
            expression = f"nn_silu_s8_code(input_code, {key})"
    # The largest finite FP32 input can round its scale upward. Saturate the reconstruction.
    return [f"{setup}\n\nfor (size_t i = 0; i < {count}u; i++) {{\n"
            f"    const int8_t input_code = graph_symmetric_code({src}[i], {scale});\n"
            f"    const int8_t code = {expression};\n    const float value = (float)code * {scale};\n\n"
            f"    {dst}[i] = value > FLT_MAX ? FLT_MAX : value;\n}}"]


def _broadcast_stage(left, right, destination, left_shape, right_shape, shape, symbol):
    """Compile singleton dimensions into fixed strides. Never materialize expanded operands."""
    def load(pointer, axes):
        padded = [1] * (len(shape) - len(axes)) + list(axes)
        terms = []
        for axis, size in enumerate(padded):
            if size == 1:
                continue
            stride = math.prod(padded[axis + 1:])
            name = f"axis_{axis}"
            terms.append(name if stride == 1 else f"{name} * {stride}u")
        return f"{pointer}[{' + '.join(terms) or '0u'}]"

    lhs = load(left, left_shape)
    rhs = load(right, right_shape)
    result = f"{load(destination, shape)} = {lhs} {symbol} {rhs};"
    for axis in reversed(range(len(shape))):
        if shape[axis] > 1:
            name = f"axis_{axis}"
            result = (f"for (size_t {name} = 0; {name} < {shape[axis]}u; {name}++) {{\n"
                      f"{indent(result, '    ')}\n}}")
    return result


def _post_filter(nodes, index, plan, names):
    """BN remains an affine operation after the biased dot product, even in INT8."""
    chain = plan.fused.get(index)
    if not chain or index in plan.deferred:
        return "", "NULL"
    first, last = nodes[chain[0]], nodes[chain[-1]]
    scale = offset = "NULL"
    if first["op"] == "batchnorm":
        scale, offset = (names[first["params"][key]] for key in ("scale", "offset"))
    op = last["op"] if last["op"] != "batchnorm" else "none"
    text = f"static const graph_post_t post_{index} = {{{scale}, {offset}, GRAPH_ACT_{op.upper()}}};\n"
    return text, f"&post_{index}"


def _contiguous_post(nodes, chain, dst, names):
    """A narrow 1x1 writes raw channels. Run BN and activation in one contiguous pass."""
    bn, act = (nodes[i] for i in chain)
    scale, bias = (names[bn["params"][key]] for key in ("scale", "offset"))
    plane = math.prod(bn["shape"][2:])
    if act["op"] == "relu":
        expr = "value > 0.0f ? value : 0.0f"
    elif act["op"] == "relu6":
        expr = "value <= 0.0f ? 0.0f : (value >= 6.0f ? 6.0f : value)"
    else:
        expr = f"nn_math_{act['op']}(value)"
    return ("/* 小通道逐点卷积沿平面连续执行归一化与激活，避免在乘加循环内分派。 */\n"
            f"for (size_t j = 0; j < {math.prod(bn['shape'][:2])}u; j++) {{\n"
            f"    const size_t c = j % {bn['shape'][1]}u;\n"
            f"    float *channel = {dst} + j * {plane}u;\n\n"
            f"    for (size_t i = 0; i < {plane}u; i++) {{\n"
            f"        const float value = channel[i] * {scale}[c] + {bias}[c];\n\n"
            "        if (!isfinite(value)) {\n            return CNN_DATA_EXCEPTION;\n        }\n\n"
            f"        channel[i] = {expr};\n    }}\n}}")


def _affine_stage(spec, index, node, params, src, dst, quantized, plan, names, offsets):
    weight, bias = params["weight"], params.get("bias", "NULL")
    config = f"&graph_cfg_{index}"
    kernel = "graph_linear" if node["op"] == "linear" else "graph_conv"
    nodes = spec.metadata["nodes"]
    fixed = quantized and index in plan.q28
    setup, post = ("", "NULL") if fixed else _post_filter(nodes, index, plan, names)
    direct = index == 0 and plan.direct_input
    if not quantized:
        src = "input" if direct else src
        return (setup + f"static const graph_filter_fp32_t filter_{index} = "
                f"{{{weight}, {bias}, {post}}};\n\n"
                f"{kernel}_fp32({config}, {src}, &filter_{index}, {dst});")
    planes = ""
    if plan.per_channel and plan.scales:
        planes = f"activation_step_{index}, " if index in plan.per_channel else "NULL, "
    if not fixed:
        setup += (f"static const graph_filter_int8_t filter_{index} = {{\n"
                  f"    {weight}, {bias}, {params['weight_scale']}, {planes}{post}\n}};\n\n")
    codes = plan.buffer(index)
    if index in plan.per_channel and not fixed:
        return (setup + f"graph_depthwise_int8({config}, {src}, &filter_{index}, "
                f"{codes}, {dst});")
    elements = _elements(_shape(spec, node["inputs"][0]))
    if index in plan.encoded_inputs:
        codes = graph_q28.codes(offsets[node["inputs"][0]])
        step = f"activation_step_{index}[0]" if plan.scales else "workspace->q28_step[0]"
    elif index in plan.per_channel:
        shape = _shape(spec, node["inputs"][0])
        plane = math.prod(shape[2:])
        step = ""
        setup += (f"for (size_t c = 0; c < {shape[0] * shape[1]}u; c++) {{\n"
                  f"    const size_t offset = c * {plane}u;\n\n"
                  f"    graph_encode({src} + offset, {plane}u,\n"
                  f"                 {codes} + offset, activation_step_{index}[c % {shape[1]}u]);\n"
                  "}\n\n")
    elif direct:
        step = "input_step"
        if fixed and plan.scales:
            setup += "(void)input_step;\n"
    elif plan.scales:
        step = f"activation_step_{index}[0]"
        if index not in plan.reused:
            setup += f"graph_encode({src}, {elements}u, {codes}, {step});\n"
    elif index in plan.reused:
        step = "workspace->code_scale[0]"
        setup += "/* 输入张量未改变，直接读取上个分支保留的编码和步长。 */\n"
    elif index in plan.consumers_with_scale:
        step = "workspace->code_scale[0]"
        setup += f"graph_encode({src}, {elements}u, {codes}, {step});\n"
    else:
        step = f"scale_{index}"
        setup += f"const float {step} = graph_quantize({src}, {elements}u, {codes});\n\n"
    if not plan.scales and index in plan.shared_producers and step != "workspace->code_scale[0]":
        setup += f"workspace->code_scale[0] = {step};\n"
    if fixed:
        return setup + graph_q28.stage(nodes, index, plan, names, weight, codes, offsets, step)
    return setup + f"{kernel}_int8({config}, {codes}, &filter_{index}, {step}, {dst});"


def _stages(spec, index, node, offsets, names, quantized, plan):
    """Each returned block may be moved to a helper with only workspace as input."""
    op, inputs = node["op"], node["inputs"]
    sources = [_pointer(offsets[item]) for item in inputs]
    src, dst = sources[0], _pointer(offsets[index])
    params, weights = {}, _weights(node)
    for role, key in node["params"].items():
        if quantized and role in weights:
            params[role], params[role + "_scale"] = names[key] + "_q", names[key] + "_scale"
        else:
            params[role] = names[key]
    count = _elements(node["shape"])
    if quantized and op in GRAPH_INT8_POINTWISE:
        return _pointwise_int8(op, index, src, dst, count, plan)
    if op in _SPATIAL_AFFINE:
        final = plan.fused.get(index, (index,))[-1]
        return [_affine_stage(spec, index, node, params, src, _pointer(offsets[final]),
                              quantized, plan, names, offsets)]
    if quantized and index in plan.encoded_pools:
        return [f"graph_q28_pool(&graph_cfg_{index}, {graph_q28.codes(offsets[inputs[0]])}, "
                f"{graph_q28.codes(offsets[index])});"]
    if quantized and index in plan.integer_units:
        addresses = {i: graph_q28.codes(offsets[i]) for i in (*inputs, index)}
        return [graph_integer.stage(spec.metadata["nodes"], index, plan.integer_units[index],
                                    addresses)]
    if op in _POOL:
        return [f"graph_pool(&graph_cfg_{index}, {src}, {dst});"]
    if op in _ADAPTIVE:
        planes = math.prod(node["shape"][:2])
        return [f"graph_adaptive(&graph_cfg_{index}, {planes}, {src}, {dst});"]
    if op == "permute":
        return [_permute(src, dst, _shape(spec, inputs[0]), node["attrs"]["dims"])]
    if op == "concat":
        return _concat(sources, dst, [_shape(spec, item) for item in inputs], node["attrs"]["dim"])
    if op in _RECURRENT:
        from .recurrent_graph_c import recurrent_scratch, recurrent_stages
        required = recurrent_scratch(node, _shape(spec, inputs[0]), quantized=quantized)
        scratch = plan.buffer(index, "recurrent") if required else "NULL"
        return recurrent_stages(node, sources, dst, params, scratch)
    if op == "batchnorm":
        channel = f"(i / {math.prod(node['shape'][2:])}u) % {node['shape'][1]}u"
        expr = f"{src}[i] * {params['scale']}[{channel}] + {params['offset']}[{channel}]"
    elif op in ("add", "mul"):
        symbol = "+" if op == "add" else "*"
        if "scalar" in node["attrs"]:
            expr = f"{src}[i] {symbol} {float_literal(node['attrs']['scalar'])}"
        else:
            left_shape = _shape(spec, inputs[0])
            if "other" in params:
                right = params["other"]
                right_shape = list(spec.arrays[node["params"]["other"]].shape)
            else:
                right, right_shape = sources[1], _shape(spec, inputs[1])
            if left_shape != right_shape:
                return [_broadcast_stage(src, right, dst, left_shape, right_shape, node["shape"], symbol)]
            expr = f"{src}[i] {symbol} {right}[i]"
    elif op == "relu":
        expr = f"{src}[i] > 0.0f ? {src}[i] : 0.0f"
    elif op == "relu6":
        expr = f"{src}[i] <= 0.0f ? 0.0f : ({src}[i] >= 6.0f ? 6.0f : {src}[i])"
    elif op == "abs":
        expr = f"fabsf({src}[i])"
    elif op == "silu":
        expr = f"nn_math_silu({src}[i])"
    elif op in ("hardsigmoid", "hardswish"):
        expr = f"nn_math_{op}({src}[i])"
    elif op == "leaky_relu":
        slope = float_literal(node["attrs"]["negative_slope"])
        expr = f"nn_math_leaky_relu({src}[i], {slope})"
    elif op == "gelu":
        kernel = "nn_math_gelu_tanh" if node["attrs"]["approximate"] == "tanh" else "nn_math_gelu"
        expr = f"{kernel}({src}[i])"
    elif op == "softplus":
        beta = float_literal(node["attrs"]["beta"])
        threshold = float_literal(node["attrs"]["threshold"])
        expr = f"nn_math_softplus({src}[i], {beta}, {threshold})"
    elif op == "tanh":
        expr = f"nn_math_tanh({src}[i])"
    elif op == "sigmoid":
        expr = f"nn_math_sigmoid({src}[i])"
    else:
        raise ConversionError(f"Unsupported graph operator at {node['name']}: {op}")
    return [f"for (size_t i = 0; i < {count}u; i++) {{\n    {dst}[i] = {expr};\n}}"]


def _group_stages(stages):
    """Aim for 80 lines of operations, independent of the caller's symbol lengths."""
    groups, current, used = [], [], 0
    for stage in stages:
        lines = sum(1 for line in stage.splitlines() if line and not line.lstrip().startswith("/*"))
        if current and used + lines > 80:
            groups.append("\n\n".join(current))
            current, used = [], 0
        current.append(stage)
        used += lines
    return [*groups, "\n\n".join(current)]


def _execution_functions(prefix, mode, stages, result):
    """Share the arena across helpers. Only the last successful step publishes logits."""
    functions = []
    groups = _group_stages(stages)
    # Very deep graphs can also need more than one group of helper calls.
    while len(groups) > 1:
        calls = []
        for group in groups:
            name = f"{prefix}_{mode}_part_{len(functions)}"
            functions.append(f"static inline int32_t {name}({prefix}_workspace_t *workspace)\n"
                             "{\n" + group + "\n\n    return CNN_NORMAL;\n}")
            calls.append(f"    if ({name}(workspace) != CNN_NORMAL) {{\n"
                         "        return CNN_DATA_EXCEPTION;\n    }")
        groups = _group_stages(calls)
    body = groups[0] + "\n\n" if groups[0] else ""
    functions.append(f"static int32_t {prefix}_execute_{mode}({prefix}_workspace_t *workspace, float *logits)\n"
                     f"{{\n{body}"
                     f"    memcpy(logits, {result}, {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float));\n\n"
                     "    return CNN_NORMAL;\n}")
    return "\n\n".join(functions)


def _execution(spec, prefix, offsets, names, quantized, plan):
    mode = "int8" if quantized else "fp32"
    body = []
    nodes = spec.metadata["nodes"]
    skipped = {index for chain in plan.fused.values() for index in chain}
    if quantized:
        skipped.update(plan.encoded_tail)
        for i, projection in plan.merged_sums.items():
            if offsets[i] != offsets[projection]:
                raise ConversionError("Fused residual must share its projection buffer")
            skipped.add(i)
    for index, node in enumerate(nodes):
        if node["op"] in _VIEWS or index in skipped:
            continue
        stages = _stages(spec, index, node, offsets, names, quantized and index not in plan.floating, plan)
        chain = plan.fused.get(index, ())
        final = chain[-1] if chain else index
        pointer = _pointer(offsets[final])
        count = _elements(node["shape"])
        encoded = quantized and (index in plan.q28 or index in plan.encoded_pools
                                 or index in plan.integer_units)
        if chain and index in plan.deferred and not encoded:
            stages[-1] += "\n\n" + _contiguous_post(nodes, chain, pointer, names)
        # Check overflowing arithmetic before it feeds a quantizer or activation.
        # Pointwise bounded activations and pure data movement preserve finiteness.
        gap = "\n\n" if stages[-1].endswith("}") else "\n"
        if quantized and final in plan.peaks:
            stages[-1] += (gap + f"if (graph_check_scale({pointer}, {count}u, workspace->code_scale)"
                           " != CNN_NORMAL) {\n    return CNN_DATA_EXCEPTION;\n}")
        elif node["op"] in _CHECK_FINITE and not encoded:
            stages[-1] += (gap + f"if ({prefix}_finite({pointer}, {count}u)"
                           " != CNN_NORMAL) {\n    return CNN_DATA_EXCEPTION;\n}")
        # Use the validated operator and graph index, never a user-supplied module name.
        if quantized and index in plan.integer_units:
            unit = plan.integer_units[index]
            last = plan.integer_units[unit.readers[0]].end if unit.skip is not None else unit.end
            chain = range(index + 1, last + 1)
        for part, stage in enumerate(stages, 1):
            suffix = f"，第 {part}/{len(stages)} 段" if len(stages) > 1 else ""
            ops = " + ".join(nodes[i]["op"] for i in (index, *chain))
            if len(ops) > 64:
                ops = f"{node['op']} 等 {len(chain) + 1} 个算子"
            label = f"/* 节点 {index}，{ops}{suffix}。 */"
            body.append(indent(label + "\n" + stage, "    "))
    result = _pointer(offsets[spec.metadata["output"]])
    first = ""
    if plan.direct_input:
        param = "float input_step" if quantized else "const float *input"
        first = (f"/* 首层从调用方输入或已编码的字节区读取，不占用浮点输入副本。 */\n"
                 f"static int32_t {prefix}_first_{mode}({prefix}_workspace_t *workspace, {param})\n"
                 "{\n" + body.pop(0) + "\n\n    return CNN_NORMAL;\n}\n\n")
    return first + _execution_functions(prefix, mode, body, result)


def _entry(prefix, suffix, mode, input_offset, input_scale, zero_point, plan):
    is_byte = suffix == "run_int8"
    input_type = "uint8_t" if is_byte else "float"
    dst = _pointer(input_offset)
    if plan.direct_input:
        codes = plan.buffer(0)
        if mode == "int8" and is_byte and plan.integer_units:
            prepare = f"""/* 入口字节直接查表。保留的 -128 表示解码超出浮点范围。 */
const float step = activation_step_0[0];

for (size_t i = 0; i < input_elements; i++) {{
    const int8_t code = q28_input_codes[input[i]];

    if (code == INT8_MIN) {{
        return CNN_DATA_EXCEPTION;
    }}

    {codes}[i] = code;
}}"""
        elif mode == "int8" and plan.scales:
            value = (f"((float)input[i] - {float_literal(zero_point)}) * {float_literal(input_scale)}"
                     if is_byte else "input[i]")
            prepare = ("" if is_byte else
                       "if ((uintptr_t)input % _Alignof(float) != 0u) {\n"
                       "    return CNN_DATA_EXCEPTION;\n}\n\n")
            prepare += f"""/* 使用离线步长，校验和编码合并为一次遍历。 */
const float step = activation_step_0[0];

for (size_t i = 0; i < input_elements; i++) {{
    const float value = {value};

    if (!isfinite(value)) {{
        return CNN_DATA_EXCEPTION;
    }}

    {codes}[i] = graph_symmetric_code(value, step);
}}"""
        elif is_byte:
            prepare = (f"const float step = graph_encode_bytes(input, input_elements, {codes}, "
                       f"{float_literal(input_scale)}, {zero_point});\n\n"
                       "if (step == 0.0f) {\n    return CNN_DATA_EXCEPTION;\n}")
        elif mode == "int8":
            prepare = ("float step;\n\n"
                       "if ((uintptr_t)input % _Alignof(float) != 0u\n"
                       "    || graph_check_scale(input, input_elements, &step) != CNN_NORMAL) {\n"
                       "    return CNN_DATA_EXCEPTION;\n}\n\n"
                       f"graph_encode(input, input_elements, {codes}, step);")
        else:
            prepare = (f"if ({prefix}_finite(input, input_elements) != CNN_NORMAL) {{\n"
                       "    return CNN_DATA_EXCEPTION;\n}")
        source = "step" if mode == "int8" else "input"
        prepare += (f"\n\nif ({prefix}_first_{mode}(workspace, {source}) != CNN_NORMAL) {{\n"
                    "    return CNN_DATA_EXCEPTION;\n}")
    elif is_byte:
        prepare = f"""for (size_t i = 0; i < input_elements; i++) {{
    {dst}[i] = ((float)input[i] - {float_literal(zero_point)}) * {float_literal(input_scale)};
}}

if ({prefix}_finite({dst}, input_elements) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}"""
    else:
        prepare = f"""if ({prefix}_finite(input, input_elements) != CNN_NORMAL) {{
    return CNN_DATA_EXCEPTION;
}}

memcpy({dst}, input, input_elements * sizeof(float));"""
    return f"""
{entry_signature(prefix, suffix, input_type)}
{{
    if (input_elements != {prefix.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    const int32_t status = {prefix}_check(input, input_elements * sizeof(*input), logits, logits_capacity, workspace);

    if (status != CNN_NORMAL) {{
        return status;
    }}

{indent(prepare, "    ")}

    return {prefix}_execute_{mode}(workspace, logits);
}}
"""


def _runtime_info(target):
    runtime = {"target": target, "sources": [], "hashes": {},
               "implementation": ("C kernels in model.c with optional Arm DSP/NEON for INT8"
                                  if target == "auto" else "scalar C kernels embedded in model.c"),
               "required_compile_flags": ["-ffp-contract=off", "-fno-fast-math"],
               "required_fp_environment": "binary32_nearest_even_gradual_underflow"}
    if target == "stm32f407-no-dsp":
        runtime["arm_gcc_target_flags"] = list(F407_FLAGS)
    return runtime


def _example(prefix):
    return f"""/* 推理示例。请按模型清单规定的顺序连续存放输入张量，替换这里的全零输入。 */

#include "model.h"

#include <stdio.h>

static {prefix}_workspace_t workspace;
static float input[{prefix.upper()}_INPUT_ELEMENTS];
static float output[{prefix.upper()}_OUTPUT_ELEMENTS];

int main(void)
{{
    int32_t status = {prefix}_init(&workspace, sizeof(workspace));

    if (status == 0) {{
        status = {prefix}_run(input, {prefix.upper()}_INPUT_ELEMENTS, output,
                              {prefix.upper()}_OUTPUT_ELEMENTS, &workspace);
    }}

    if (status != 0) {{
        fprintf(stderr, "inference failed (%ld)\\n", (long)status);
        return 1;
    }}

    for (size_t i = 0; i < {prefix.upper()}_OUTPUT_ELEMENTS; i++) {{
        printf("%.9g%c", (double)output[i],
               i + 1u == {prefix.upper()}_OUTPUT_ELEMENTS
                   ? '\\n' : ' ');
    }}

    return 0;
}}
"""


def emit_graph(spec, output_dir, *, prefix="ai_model", precision="int8", input_scale=1 / 255,
               input_zero_point=0, checkpoint_sha256=None, weight_scaling="maxabs",
               mse_min_ratio=0.5, mse_steps=101, runtime_target=None, fp32_depthwise=False,
               depthwise_per_channel=False, activation_policy="dynamic", calibration_data=None,
               calibration_samples=256, q28=False):
    """Write a standalone export into the caller's staging directory and return its manifest."""
    from .emitter import _write_c_array
    if not re.fullmatch(r"[a-z][a-z0-9_]*", prefix):
        raise ConversionError("prefix must be a lowercase C identifier beginning with a letter")
    target = runtime_target or "auto"
    if target not in RUNTIME_TARGETS:
        raise ConversionError(f"Unknown runtime target: {target}")
    if weight_scaling not in ("maxabs", "mse"):
        raise ConversionError("weight_scaling must be maxabs or mse")
    if (not isinstance(mse_min_ratio, Real) or isinstance(mse_min_ratio, bool)
            or not 0 < mse_min_ratio <= 1 or type(mse_steps) is not int or not 2 <= mse_steps <= 10001):
        raise ConversionError("mse_min_ratio must be in (0,1] and mse_steps an integer in [2,10001]")
    if (not isinstance(input_scale, Real) or isinstance(input_scale, bool)
            or not 0 < input_scale <= float(np.finfo(np.float32).max) or np.float32(input_scale) <= 0
            or type(input_zero_point) is not int or not 0 <= input_zero_point <= 255):
        raise ConversionError("uint8 input requires positive finite float32 scale and zero point in [0,255]")
    plan = make_plan(spec, precision, fp32_depthwise, depthwise_per_channel)
    counts, calibration, output_peaks = {}, None, None
    if activation_policy == "static":
        from .graph_calibration import calibrate_graph, scale_counts
        counts = scale_counts(spec, plan, precision)
        plan = graph_q28.select(spec, replace(plan, scales=counts, peaks={}), q28, precision)
        output_peaks = graph_integer.observed_outputs(plan)
        lookup_inputs = {u.lookup: [] for u in plan.integer_units.values()
                         if u.lookup is not None}
        steps, calibration = calibrate_graph(spec, counts, calibration_data, calibration_samples,
                                             np.float32(input_scale), input_zero_point,
                                             output_peaks, lookup_inputs)
        plan = replace(plan, scales=steps, peaks={})
    elif activation_policy != "dynamic" or calibration_data is not None:
        raise ConversionError("Invalid activation policy or calibration data")
    else:
        plan = graph_q28.select(spec, plan, q28, precision)
    float_nodes = plan.floating
    kinds = _parameter_kinds(spec, precision, plan)
    floating, quantized, needed_scales = kinds
    offsets, members, locations, plan = _workspace(spec, precision, plan)
    _, memory = _resources(spec, kinds, members, counts, plan)
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    names = {key: f"graph_param_{i}" for i, key in enumerate(spec.arrays)}
    configurations = [_config_decl(spec, i, node) for i, node in enumerate(nodes)
                      if node["op"] in _SPATIAL_AFFINE | _POOL | _ADAPTIVE
                      and not (precision == "int8" and i in plan.integer_units
                               and node["op"] in graph_integer.MEAN)]
    # A MaxAbs (or clipped) row scale is at most max(|w|)/127 with a 1e-12
    # floor. The extra factor of two keeps the float32 rounding boundary clear.
    # Ordinary models compile out the exceptional rescale path altogether.
    wide_rescale = any(
        max(float(a.max()), -float(a.min())) * (254 * math.prod(a.shape[1:])) > float(np.finfo(np.float32).max)
        for a in (spec.arrays[key] for key in quantized)
    )
    source = [_kernel_source(spec, precision, wide_rescale, plan, target),
              *configurations, emit_common(prefix)]
    for is_int8 in (False, True):
        if (is_int8 and precision == "fp32") or (not is_int8 and precision == "int8"):
            continue
        mode = "int8" if is_int8 else "fp32"
        source.append(_execution(spec, prefix, offsets, names, is_int8, plan))
        for suffix in (("run_int8", "run_quantized") if is_int8 else ("run_fp32",)):
            source.append(_entry(prefix, suffix, mode, offsets[-1], input_scale, input_zero_point,
                                 plan))
    delegate = "run_quantized" if precision == "int8" else "run_fp32"
    source.append(f"""
{entry_signature(prefix, "run")}
{{
    return {prefix}_{delegate}(input, input_elements, logits, logits_capacity, workspace);
}}
""")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.h").write_text(emit_header(spec, prefix, precision, members), encoding="utf-8")
    errors = {}
    with (output / "model.c").open("w", encoding="utf-8") as stream:
        stream.write('/** @file model.c\n'
                     ' *  @brief 使用只读模型参数执行导出的算子图。\n */\n'
                     '\n#include "model.h"\n\n#include <float.h>\n#include <math.h>\n#include <string.h>\n\n'
                     '_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24\n'
                     '               && FLT_MAX_EXP == 128, "This model requires binary32 float");\n\n'
                     'enum { CNN_NORMAL = 0, CNN_DATA_EXCEPTION = 3, CNN_POINTER_NULL = 8 };\n\n')
        if target == "stm32f407-no-dsp":
            stream.write("#if defined(__arm__) && (!defined(__ARM_ARCH_7M__) || defined(__ARM_FEATURE_DSP) \\\n"
                         "    || defined(__ARM_PCS_VFP) || (defined(__ARM_FP) && __ARM_FP != 0))\n"
                         '#error "Use the Armv7-M soft-float build flags in README.txt"\n#endif\n\n')
        fixed_weights = {nodes[i]["params"]["weight"] for i in plan.q28} if plan.scales else set()
        row_scales = {}
        for key, array in spec.arrays.items():
            if not np.all(np.isfinite(array)) or array.dtype != np.float32:
                raise ConversionError(f"Expected finite FP32 parameter tensor: {key}")
            if key in floating:
                _write_c_array(stream, names[key], array)
            if key in quantized:
                try:
                    codes, scales, _, errors[key] = quantize_rows(array, weight_scaling, mse_min_ratio, mse_steps)
                except ValueError as error:
                    raise ConversionError(str(error)) from error
                _write_c_array(stream, names[key] + "_q", codes)
                if key in needed_scales:
                    _write_c_array(stream, names[key] + "_scale", scales)
                if key in fixed_weights:
                    row_scales[key] = scales
        if fixed_weights:
            if plan.direct_input:
                table = graph_integer.encode_bytes(input_scale, input_zero_point, plan.scales[0][0])
                _write_c_array(stream, "q28_input_codes", table)
            for name, array in graph_integer.constants(spec, plan, row_scales, calibration,
                                                        output_peaks, lookup_inputs,
                                                        graph_q28.static_rows):
                _write_c_array(stream, name, array)
        for index, steps in plan.scales.items():
            if _needs_step(plan, index):
                _write_c_array(stream, f"activation_step_{index}", steps)
        stream.write(render_c(*source))
    runtime = _runtime_info(target)
    manifest = {"format_version": 1, "architecture": spec.architecture, "schema": spec.schema,
                "prefix": prefix, "precision": precision, "checkpoint_sha256": checkpoint_sha256,
                "dimensions": spec.dimensions, "nodes": nodes, "output_node": spec.metadata["output"],
                "graph_optimizations": plan.describe(nodes),
                "input_layout": "contiguous PyTorch tensor in declared input_shape order",
                "activation_policy": activation_policy, "input_quantization": {
                    "scale": float(np.float32(input_scale)), "zero_point": input_zero_point,
                    "entry_point": prefix + "_run_int8"},
                "weight_quantization": {"scale_selection": weight_scaling, "scheme": "symmetric_per_output_row",
                                        "range": [-127, 127], "rounding": "ties_to_even",
                                        "mse_min_ratio": mse_min_ratio if weight_scaling == "mse" else None,
                                        "mse_steps": mse_steps if weight_scaling == "mse" else None},
                "weight_quantization_error": errors,
                "activation_quantization": "INT8 Conv/Linear quantize the input tensor dynamically. "
                    "RNN/LSTM quantize inputs and hidden state per step. Products accumulate in int32. "
                    "Bias, nonlinearities, recurrent states and inter-operator tensors use FP32.",
                "runtime_allocation": "none", "workspace_members": memory["workspace_members"], **locations,
                "workspace_bytes_lower_bound": memory["workspace_bytes_lower_bound"],
                "workspace_size": "query <prefix>_workspace_size() on target ABI",
                "workspace_alignment": "query <prefix>_workspace_alignment() on target ABI",
                "weight_cache": memory["weight_cache"], "parameter_bytes": memory["parameter_array_bytes"],
                "bundled_runtime": runtime}
    if precision != "fp32" and ops & GRAPH_INT8_POINTWISE:
        manifest["activation_quantization"] = (
            "Conv/Linear inputs and recurrent products use dynamic INT8. Abs/SiLU quantize each input "
            "tensor symmetrically (zero point 0, scale=max(max(abs(x))/127,1e-12)), compute signed "
            "INT8 output codes at the same scale, then decode to the FP32 graph arena. "
            "Other nonlinearities and recurrent states use FP32.")
    if plan.per_channel:
        manifest["depthwise_per_channel_nodes"] = [nodes[i]["name"] for i in sorted(plan.per_channel)]
        manifest["activation_quantization"] += (
            " For depthwise_per_channel_nodes, each input plane has its own dynamic scale "
            "max(max(abs(x_channel))/127,1e-12), int8 [-127,127], nearest even rounding.")
    if calibration is not None:
        manifest["activation_calibration"] = calibration
        manifest["activation_quantization"] = (
            "Static signed INT8 input steps for quantized Conv, Linear, Abs and SiLU. "
            "Listed per-channel depthwise nodes use one input step per channel. "
            "Out-of-range activations saturate. Bias and inter-operator tensors remain FP32.")
    if float_nodes:
        manifest["fp32_depthwise_nodes"] = [nodes[i]["name"] for i in sorted(float_nodes)]
        manifest["activation_quantization"] += (
            " Depthwise convolutions listed in fp32_depthwise_nodes use FP32 inputs and weights.")
    if plan.q28:
        manifest["activation_quantization"] = (
            f"{activation_policy.capitalize()} signed INT8. See q28.paths for integer edges, "
            "q28.lookup_entries for calibrated activation tables, and q28.fused_residuals "
            "for projections with one rounding after addition. Final scores and unsupported "
            "boundaries use FP32. Dynamic channels outside the safe Q28 range use FP32.")
    if precision == "fp32":
        for field in ("weight_quantization", "activation_quantization", "input_quantization"):
            manifest[field] = None
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    (output / "example.c").write_text(render_c(_example(prefix)), encoding="utf-8")
    rnn_note = ""
    if any(node["op"] == "rnn" and node["attrs"]["nonlinearity"] == "tanh" for node in nodes):
        rnn_note = ("The tanh RNN uses the target libm by default. For cross-platform replay, compile model.c "
                    "on host and device with -DAI_MODEL_PORTABLE_RNN_TANH=1, IEEE binary32 round-to-nearest, "
                    "-fno-fast-math and -ffp-contract=off. This selects a fixed float approximation for the "
                    "RNN hidden update. Validate its scores on your own inputs.\n")
    (output / "README.txt").write_text(
        f"Input tensor {spec.dimensions['input_shape']}; output tensor {spec.dimensions['output_shape']}.\n"
        f"Compile model.c and include model.h. The fixed graph needs no heap or external inference library.\n"
        f"Provide one static {prefix}_workspace_t per concurrent caller and call {prefix}_init once.\n"
        f"{prefix}_run accepts contiguous finite floats. The 'both' package defaults to FP32.\n"
        "INT8 packages accept float tensors through _run_quantized, including negative values.\n"
        "Only _run_int8 interprets input as uint8 codes using manifest input_quantization.\n"
        f"{manifest['activation_quantization'] or 'All graph stages use FP32.'}\n"
        "Output is committed only after successful inference. States start from zero on every call.\n\n"
        + rnn_note + bundled_build_notes(runtime) + "\n", encoding="utf-8")
    return manifest
