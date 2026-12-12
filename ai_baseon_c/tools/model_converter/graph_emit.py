"""Emit fixed-shape operator graphs as standalone, reentrant C11 inference packages."""

import json
import math
import re
from numbers import Real
from pathlib import Path
from textwrap import indent

import numpy as np

from library_sources import F407_FLAGS, LIBRARY, RUNTIME_TARGETS, bundled_build_notes
from .c_graph import emit_common, emit_header, entry_signature, float_literal
from .c_layout import render_c
from .quantization import quantize_rows
from .schema import ConversionError, GRAPH_INT8_POINTWISE, GRAPH_QUANTIZABLE_OPS, depthwise_indices


_TEMPLATES = Path(__file__).parent
_SPATIAL_AFFINE = {"conv1d", "conv2d", "linear"}
_EXTRA_ACTIVATIONS = {"hardswish", "hardsigmoid", "leaky_relu", "softplus", "gelu"}
# F446 measurements cross over at 31–42 elements. Small tensors also save 256 bytes of RAM.
_SILU_TABLE_MIN_ELEMENTS = 64
_RECURRENT = {"rnn", "lstm", "recurrent_view", "tensor_slice"}
_VIEWS = {"identity", "flatten", "reshape"}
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


def _float_nodes(spec, precision, fp32_depthwise):
    if type(fp32_depthwise) is not bool:
        raise ConversionError("fp32_depthwise must be boolean")
    if not fp32_depthwise:
        return frozenset()
    selected = depthwise_indices(spec)
    if precision == "fp32" or not selected:
        raise ConversionError("fp32_depthwise requires an INT8 graph with depthwise convolutions")
    if not any(i not in selected and node["op"] in GRAPH_QUANTIZABLE_OPS
               for i, node in enumerate(spec.metadata["nodes"])):
        raise ConversionError("保留深度卷积后没有可量化算子，请选择 FP32 或关闭深度卷积保护。")
    return selected


def _parameter_kinds(spec, precision, float_nodes):
    if precision not in ("int8", "both", "fp32"):
        raise ConversionError("precision must be fp32, int8 or both")
    floating, quantized = set(), set()
    for index, node in enumerate(spec.metadata["nodes"]):
        weights = set() if index in float_nodes else _weights(node)
        for role, key in node["params"].items():
            if precision != "int8" or role not in weights:
                floating.add(key)
            if precision != "fp32" and role in weights:
                quantized.add(key)
    if precision != "fp32" and not any(
            node["op"] in GRAPH_QUANTIZABLE_OPS for node in spec.metadata["nodes"]):
        raise ConversionError("This graph has no INT8 operators; select fp32")
    for name in floating | quantized:
        array = spec.arrays[name]
        _elements(array.shape)
        if name in quantized and math.prod(array.shape[1:]) * 127**2 > _LIMIT:
            raise ConversionError(f"INT8 dot product for {name} may overflow int32; select fp32")
    return floating, quantized


def _workspace(spec, precision, float_nodes=frozenset()):
    """Map aliases and last reads, then first-fit tensor intervals in one float arena."""
    nodes = spec.metadata["nodes"]
    source_count = _elements(_shape(spec, -1))
    roots, ends, counts = {-1: -1}, {-1: -1}, {-1: source_count}
    quant_scratch = recurrent_scratch_size = 0
    silu_table = False
    for index, node in enumerate(nodes):
        op, sources = node["op"], node["inputs"]
        if not sources or any(source not in roots for source in sources):
            raise ConversionError(f"Graph node {index} needs previously computed inputs")
        counts[index] = _elements(node["shape"])
        if op in _VIEWS and counts[index] != counts[sources[0]]:
            raise ConversionError(f"View at node {index} changes the number of elements")
        roots[index] = roots[sources[0]] if op in _VIEWS else index
        ends[index] = index
        for source in sources:
            ends[roots[source]] = index
        if precision != "fp32" and op in _SPATIAL_AFFINE and index not in float_nodes:
            quant_scratch = max(quant_scratch, counts[sources[0]])
        if precision != "fp32" and op == "silu" and counts[index] >= _SILU_TABLE_MIN_ELEMENTS:
            silu_table = True
        if op in _RECURRENT:
            from .recurrent_graph_c import recurrent_scratch
            required = recurrent_scratch(node, _shape(spec, sources[0]), quantized=precision != "fp32")
            recurrent_scratch_size = max(recurrent_scratch_size, required)
    output = spec.metadata["output"]
    if output not in roots or counts[output] != spec.dimensions["num_classes"]:
        raise ConversionError("Graph output is missing or disagrees with the declared output size")
    ends[roots[output]] = len(nodes)
    offsets, active, capacity = {}, {}, 0
    for index in range(-1, len(nodes)):
        if roots[index] != index:
            offsets[index] = offsets[roots[index]]
            continue
        size = counts[index]
        active = {root: offset for root, offset in active.items() if ends[root] >= index}
        reuse = None
        if index >= 0 and nodes[index]["op"] in _IN_PLACE:
            for source in nodes[index]["inputs"]:
                root = roots[source]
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
        capacity = max(capacity, offset + size)
    members = [("float", "arena", capacity)]
    if recurrent_scratch_size:
        members.append(("float", "recurrent", recurrent_scratch_size))
    if quant_scratch:
        members.append(("int8_t", "codes", quant_scratch))
    if silu_table:
        members.append(("int8_t", "silu_table", 256))
    if _workspace_bytes(members) > 0x7fffff00:
        raise ConversionError("Combined graph workspace exceeds the portable 32-bit object limit")
    return offsets, members


def _workspace_bytes(members):
    return sum((4 if ctype == "float" else 1) * count for ctype, _, count in members)


def _resources(spec, floating, quantized, members):
    sizes = {}
    for key, array in spec.arrays.items():
        sizes[key] = int(array.nbytes if key in floating else 0)
        if key in quantized:
            sizes[key] += int(array.size + 4 * array.shape[0])
    total = sum(sizes.values())
    if total > _LIMIT:
        raise ConversionError("Parameter arrays exceed the portable signed 32-bit byte limit")
    memory = {"parameter_array_bytes": total, "fp32_bn_helper_bytes": 0,
              "workspace_bytes_lower_bound": _workspace_bytes(members),
              "cache_policy": "none", "weight_cache": {"policy": "none", "allocated_bytes": 0},
              "workspace_members": [{"type": t, "name": n, "elements": k} for t, n, k in members]}
    return sizes, memory


def graph_resources(spec, precision, fp32_depthwise=False):
    """Return Studio's per-array payload and workspace accounting without quantizing weights."""
    float_nodes = _float_nodes(spec, precision, fp32_depthwise)
    floating, quantized = _parameter_kinds(spec, precision, float_nodes)
    _, members = _workspace(spec, precision, float_nodes)
    return _resources(spec, floating, quantized, members)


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


def _conv_source(quantized, operators, graph_ops):
    source = (_TEMPLATES / "graph_conv.c.in").read_text(encoding="utf-8")
    values = {"KIND": "int8" if quantized else "fp32", "TYPE": "int8_t" if quantized else "float",
              "ACC": "int32_t" if quantized else "float",
              # A one-column INT8 filter gets no adjacent-tap reuse to offset lane setup.
              "MIN_TILE_KERNEL": "2" if quantized else "1",
              "SCALE_MEMBER": "\n    const float *scales;" if quantized else "",
              "SCALE_ARG": "float input_scale, " if quantized else "",
              "VALUE": "graph_rescale(sum, params->scales[oc], input_scale)" if quantized else "sum"}
    for field, value in values.items():
        source = source.replace("@" + field + "@", value)
    # A mixed graph can have an FP32 convolution and only an INT8 linear layer.
    # Suppress the unused companion kernel for each precision in that case.
    if graph_ops & {"conv1d", "conv2d"} and not operators & {"conv1d", "conv2d"}:
        source = source.replace("#if GRAPH_CONV", "#if 0")
    if "linear" in graph_ops and "linear" not in operators:
        source = source.replace("#if GRAPH_LINEAR", "#if 0")
    return source


def _kernel_source(nodes, precision, wide_rescale, float_nodes):
    ops = {node["op"] for node in nodes}
    flags = {"CONV": bool(ops & {"conv1d", "conv2d"}), "LINEAR": "linear" in ops,
             "QUANTIZE": bool(ops & GRAPH_QUANTIZABLE_OPS) and precision != "fp32",
             "WIDE_RESCALE": wide_rescale, "POOL": bool(ops & _POOL), "ADAPTIVE": bool(ops & _ADAPTIVE)}
    code = ["\n".join(f"#define GRAPH_{name} {int(value)}" for name, value in flags.items())]
    if flags["QUANTIZE"]:
        code.append((LIBRARY / "src/kernels/nn_round.h").read_text(encoding="utf-8"))
    code.append((_TEMPLATES / "graph_spatial.h").read_text(encoding="utf-8"))
    if (ops & ({"rnn", "lstm", "sigmoid", "tanh", "silu"} | _EXTRA_ACTIVATIONS)
            or ("abs" in ops and precision != "fp32")):
        code.append((LIBRARY / "src/nn_math.h").read_text(encoding="utf-8"))
    if "silu" in ops and precision != "fp32":
        code.append((LIBRARY / "src/kernels/nn_silu_s8.h").read_text(encoding="utf-8"))
    floating = ops if precision != "int8" else {nodes[i]["op"] for i in float_nodes}
    integer = {node["op"] for i, node in enumerate(nodes) if i not in float_nodes}
    if floating & _SPATIAL_AFFINE:
        code.append(_conv_source(False, floating, ops))
    if precision != "fp32" and integer & _SPATIAL_AFFINE:
        code.append(_conv_source(True, integer, ops))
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


def _pointwise_int8(op, index, src, dst, count):
    scale = f"scale_{index}"
    setup = f"const float {scale} = graph_symmetric_scale({src}, {count}u);"
    if op == "abs":
        expression = "nn_abs_s8_code(input_code)"
    else:
        key = f"silu_scale_{index}"
        setup += f"\nconst uint64_t {key} = nn_silu_scale_q48({scale});"
        if count >= _SILU_TABLE_MIN_ELEMENTS:
            setup += f"\n\nnn_build_silu_s8_table({key}, workspace->silu_table);"
            expression = "workspace->silu_table[(int32_t)input_code + 128]"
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


def _stages(spec, index, node, offsets, names, quantized):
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
        return _pointwise_int8(op, index, src, dst, count)
    if op in _SPATIAL_AFFINE:
        weight, bias = params["weight"], params.get("bias", "NULL")
        config = f"&graph_cfg_{index}"
        kernel = "graph_linear" if op == "linear" else "graph_conv"
        if quantized:
            elements = _elements(_shape(spec, inputs[0]))
            return [f"static const graph_filter_int8_t filter_{index} = {{\n"
                    f"    {weight}, {bias}, {params['weight_scale']}\n"
                    "};\n\n"
                    f"const float scale_{index} = graph_quantize({src}, {elements}u, workspace->codes);\n\n"
                    f"{kernel}_int8({config}, workspace->codes, &filter_{index}, scale_{index}, {dst});"]
        return [f"static const graph_filter_fp32_t filter_{index} = {{{weight}, {bias}}};\n\n"
                f"{kernel}_fp32({config}, {src}, &filter_{index}, {dst});"]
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
        scratch = "workspace->recurrent" if required else "NULL"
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


def _execution(spec, prefix, offsets, names, quantized, float_nodes):
    mode = "int8" if quantized else "fp32"
    body = []
    for index, node in enumerate(spec.metadata["nodes"]):
        if node["op"] in _VIEWS:
            continue
        stages = _stages(spec, index, node, offsets, names, quantized and index not in float_nodes)
        # Check overflowing arithmetic before it feeds a quantizer or activation.
        # Pointwise bounded activations and pure data movement preserve finiteness.
        if node["op"] in _CHECK_FINITE:
            gap = "\n\n" if stages[-1].endswith("}") else "\n"
            stages[-1] += (gap + f"if ({prefix}_finite({_pointer(offsets[index])}, {_elements(node['shape'])}u)"
                           " != CNN_NORMAL) {\n    return CNN_DATA_EXCEPTION;\n}")
        # Use the validated operator and graph index, never a user-supplied module name.
        for part, stage in enumerate(stages, 1):
            suffix = f"，第 {part}/{len(stages)} 段" if len(stages) > 1 else ""
            label = f"/* 节点 {index}，{node['op']}{suffix}。 */"
            body.append(indent(label + "\n" + stage, "    "))
    result = _pointer(offsets[spec.metadata["output"]])
    return _execution_functions(prefix, mode, body, result)


def _entry(prefix, suffix, mode, input_offset, input_scale, zero_point):
    is_byte = suffix == "run_int8"
    input_type = "uint8_t" if is_byte else "float"
    dst = _pointer(input_offset)
    if is_byte:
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
               "implementation": "scalar C kernels embedded in model.c",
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
               mse_min_ratio=0.5, mse_steps=101, runtime_target=None, fp32_depthwise=False):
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
    float_nodes = _float_nodes(spec, precision, fp32_depthwise)
    floating, quantized = _parameter_kinds(spec, precision, float_nodes)
    offsets, members = _workspace(spec, precision, float_nodes)
    _, memory = _resources(spec, floating, quantized, members)
    nodes = spec.metadata["nodes"]
    ops = {node["op"] for node in nodes}
    names = {key: f"graph_param_{i}" for i, key in enumerate(spec.arrays)}
    configurations = [_config_decl(spec, i, node) for i, node in enumerate(nodes)
                      if node["op"] in _SPATIAL_AFFINE | _POOL | _ADAPTIVE]
    # A MaxAbs (or clipped) row scale is at most max(|w|)/127 with a 1e-12
    # floor. The extra factor of two keeps the float32 rounding boundary clear.
    # Ordinary models compile out the exceptional rescale path altogether.
    wide_rescale = any(
        max(float(a.max()), -float(a.min())) * (254 * math.prod(a.shape[1:])) > float(np.finfo(np.float32).max)
        for a in (spec.arrays[key] for key in quantized)
    )
    source = [_kernel_source(nodes, precision, wide_rescale, float_nodes), *configurations, emit_common(prefix)]
    for is_int8 in (False, True):
        if (is_int8 and precision == "fp32") or (not is_int8 and precision == "int8"):
            continue
        mode = "int8" if is_int8 else "fp32"
        source.append(_execution(spec, prefix, offsets, names, is_int8, float_nodes))
        for suffix in (("run_int8", "run_quantized") if is_int8 else ("run_fp32",)):
            source.append(_entry(prefix, suffix, mode, offsets[-1], input_scale, input_zero_point))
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
                _write_c_array(stream, names[key] + "_scale", scales)
        stream.write(render_c(*source))
    runtime = _runtime_info(target)
    manifest = {"format_version": 1, "architecture": spec.architecture, "schema": spec.schema,
                "prefix": prefix, "precision": precision, "checkpoint_sha256": checkpoint_sha256,
                "dimensions": spec.dimensions, "nodes": nodes, "output_node": spec.metadata["output"],
                "input_layout": "contiguous PyTorch tensor in declared input_shape order",
                "activation_policy": "dynamic", "input_quantization": {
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
                "runtime_allocation": "none", "workspace_members": memory["workspace_members"],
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
    if float_nodes:
        manifest["fp32_depthwise_nodes"] = [nodes[i]["name"] for i in sorted(float_nodes)]
        manifest["activation_quantization"] += (
            " Depthwise convolutions listed in fp32_depthwise_nodes use FP32 inputs and weights.")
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
