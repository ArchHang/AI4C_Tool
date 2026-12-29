"""C declarations and checked inference graphs for the known deployment schemas."""

import math

import numpy as np

from ai4c_version import COPYRIGHT

from .c_layout import render_c
from .template_resources import eca_workspace_member


def format_float_literal(value):
    text = format(value, ".9g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def float_literal(value):
    return format_float_literal(float(np.float32(value)))


def entry_signature(prefix, suffix, input_type="float", *, private=False):
    storage = "static " if private else ""
    return (f"{storage}int32_t {prefix}_{suffix}(const {input_type} *input, size_t input_elements, "
            f"float *logits, size_t logits_capacity, {prefix}_workspace_t *workspace)")


def default_entry(precision):
    """The public run() delegate and its documentation must always agree."""
    return "run_quantized" if precision in ("int8", "int16") else "run_fp32"


def source_intro(prefix, precision, *, graph):
    """Point readers past the constants to the actual public entry and its callee."""
    route = ("按节点编号对照 manifest.json 的 nodes 与下方执行代码。"
             if graph else "模型在本文件中连接各层，算子实现见对应的运行库源码。")
    return f"""/**
 * @file model.c
 * @brief 模型推理。工作区由调用方分配，参数只读。
 * @note 生成工具 AI4C Tool，{COPYRIGHT}。
 *
 * 首次使用先调用 {prefix}_init。
 * 推理流程从文件末尾的 {prefix}_run 读起。
 * 默认入口调用 {prefix}_{default_entry(precision)}。
 * {route}
 */
"""


_FIELD_NOTES = {
    "arena": "共享中间张量。数组下标以 float 计，转为字节指针后偏移以字节计。",
    "q28_step": "动态量化步长。最后一个消费者读完后，该槽位可用于后续节点。",
    "channel_steps": "逐通道激活步长，通道顺序与对应特征图一致。",
    "code_scale": "暂存当前张量的量化步长，供后续编码使用。",
    "codes": "量化输入临时区，由不同算子分时复用。",
    "recurrent": "循环算子处理当前序列所需的临时数据。",
    "silu_table": "按当前量化尺度准备的 SiLU 查找表。",
    "input_q": "浮点入口转换得到的输入码。",
    "q_a": "量化卷积与池化结果，逐层在 q_a 和 q_b 之间交替写入。",
    "f_a": "浮点卷积与池化结果，逐层在 f_a 和 f_b 之间交替写入。",
    "accumulators": "缓存池化后的整数点积，确定输出步长后直接重定标。",
    "fc_hidden": "全连接隐藏层的浮点输出，用于确定下一层量化范围。",
    "fc_hidden_q": "送入分类层的隐藏层输出码。",
    "float_hidden": "浮点分类路径的隐藏层输出。",
    "hidden_q": "供下一时间步反馈使用的隐藏状态码。",
    "int8_work": "量化循环推理中的浮点状态临时区。",
    "input_projection": "缓存两个时间步的输入投影。反馈投影仍按时间顺序计算。",
    "hidden": "浮点隐藏状态，长序列只保留相邻两步。",
    "cell": "LSTM 的记忆状态，按时间步原地更新。",
    "eca_means": "通道注意力使用的各通道均值。",
    "weight_cache_ready": "初始化完成标记，后续数组存放复制或预打包的权重。",
}


def _workspace_fields(members):
    """Keep declarations and their units next to one another without changing layout."""
    lines = []
    for ctype, name, count in members:
        if name in _FIELD_NOTES:
            lines.append(f"    /* {_FIELD_NOTES[name]} */")
        lines.append(f"    {ctype} {name}[{count}];")
    return "\n".join(lines)


def _write_c_array(stream, name, array):
    """Write bounded chunks so a large weight matrix never becomes a list of Python strings."""
    array = np.asarray(array)
    if array.dtype == np.int64:
        ctype = "int64_t"
    elif array.dtype == np.uint16:
        ctype = "uint16_t"
    elif array.dtype == np.int16:
        ctype = "int16_t"
    elif array.dtype == np.float32:
        ctype = "float"
    else:
        ctype = "int8_t" if array.dtype == np.int8 else "int32_t"
    stream.write(f"static const {ctype} {name}[{array.size}] = {{\n")
    # Bound the line width even for the longest signed literal of each type.
    # Keep fixed groups so export never needs a second pass over the weights.
    columns = {"float": 5, "int8_t": 16, "int16_t": 12, "uint16_t": 12,
               "int32_t": 7, "int64_t": 4}[ctype]
    flat = array.reshape(-1)
    chunk_size = columns * (1024 // columns)
    for begin in range(0, flat.size, chunk_size):
        chunk = flat[begin:begin + chunk_size].tolist()
        if ctype == "float":
            values = list(map(format_float_literal, chunk))
        else:
            values = list(map(str, chunk)) if array.dtype.kind in "iu" else [str(int(v)) for v in chunk]
        lines = ["    " + ", ".join(values[i:i + columns]) + ",\n"
                 for i in range(0, len(values), columns)]
        stream.writelines(lines)
    stream.write("};\n\n")


def _port_defines(spec, upper):
    """Named ports use element offsets in the original flat float ABI."""
    if spec.architecture != "graph":
        return ""
    result = []
    for direction, rows in spec.metadata.get("ports", {}).items():
        for row in rows:
            key = f"{upper}_{direction[:-1].upper()}_{row['name'].upper()}"
            result.extend([f"#define {key}_OFFSET {row['offset']}u",
                           f"#define {key}_ELEMENTS {math.prod(row['shape'])}u"])
    return "\n" + "\n".join(result) if result else ""


def emit_header(spec, prefix, precision, members, *, stream_api=""):
    upper = prefix.upper()
    declarations = []
    def entry(suffix, description, input_type="float"):
        return (f"/**\n * @brief {description}\n"
                " * 每次调用都从零状态开始。输入、输出和工作区必须互不重叠。\n"
                " * @param[in] input 按模型清单规定的顺序连续存放的输入。\n"
                " * @param[in] input_elements 输入元素数，必须等于\n"
                f" *     {upper}_INPUT_ELEMENTS。\n"
                " * @param[out] logits 输出缓冲区，至少容纳\n"
                f" *     {upper}_OUTPUT_ELEMENTS 个 float。\n"
                " * @param[in] logits_capacity 输出缓冲区的实际容量，以 float 元素计。\n"
                " * @param[in,out] workspace 已对齐并初始化的工作区，并发调用时各自独立。\n"
                " * @return 成功返回 CNN_NORMAL，失败返回 CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。\n */\n"
                + entry_signature(prefix, suffix, input_type) + ";")

    declarations.append(entry("run", f"默认调用 {prefix}_{default_entry(precision)}。"))
    if precision in ("fp32", "both"):
        declarations.append(entry("run_fp32", "执行 FP32 推理，输入和输出均须为有限值。"))
    if precision in ("int8", "int16", "both"):
        declarations.append(entry("run_int8", "使用已按模型清单中的步长和零点量化的 uint8_t 输入执行推理。", "uint8_t"))
        declarations.append(entry("run_quantized", "使用有限的浮点输入执行量化推理。"))
    if stream_api:
        declarations.append(stream_api)
    fields = _workspace_fields(members)
    declarations_text = "\n\n".join(declarations)
    return render_c(f'''/**
 * @file model.h
 * @brief {spec.schema} 模型的推理接口。模型参数只读，工作区由调用方提供。
 * @note 生成工具 AI4C Tool，{COPYRIGHT}。
 */

#ifndef AI_GENERATED_{upper}_MODEL_H_
#define AI_GENERATED_{upper}_MODEL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define {upper}_INPUT_ELEMENTS {spec.dimensions["input_elements"]}u
#define {upper}_OUTPUT_ELEMENTS {spec.dimensions["num_classes"]}u{_port_defines(spec, upper)}

typedef struct {prefix}_workspace {{
{fields}
}} {prefix}_workspace_t;

/** @brief 查询工作区大小。
 *  @return 目标平台所需的字节数，包含对齐填充。
 */
size_t {prefix}_workspace_size(void);

/** @brief 查询工作区起始地址的对齐要求。
 *  @return 目标平台要求的对齐字节数。
 */
size_t {prefix}_workspace_alignment(void);

/**
 * @brief 首次推理前检查工作区、清零状态并初始化已启用的权重缓存。
 * @param[in,out] workspace 调用方按上述对齐要求分配的工作区。
 * @param[in] workspace_bytes 实际容量，单位为字节，不能小于查询到的工作区大小。
 * @return 成功返回 CNN_NORMAL，失败返回 CNN_POINTER_NULL 或 CNN_DATA_EXCEPTION。
 */
int32_t {prefix}_init({prefix}_workspace_t *workspace, size_t workspace_bytes);

{declarations_text}

#ifdef __cplusplus
}}
#endif
#endif
''')


def emit_common(prefix, cache=()):
    initialization = ""
    if cache:
        calls = []
        for layer in cache:
            index = layer["layer"]
            if layer["policy"] == "copy":
                calls.append(f"    memcpy(workspace->conv{index}_copy, {prefix}_conv{index}_weight_q, "
                             f"sizeof(workspace->conv{index}_copy));")
                continue
            calls.append(f'''    {{
        const conv2d_filter_i8_t filter = {{1u, 5u, {layer['kernel_elements'] // 5}u,
            {layer['output_channels']}u, {prefix}_conv{index}_weight_q, NULL, NULL}};
        const int32_t status = conv2d_int8_pack_weights(&filter,
            workspace->conv{index}_packed, sizeof(workspace->conv{index}_packed));

        if (status != CNN_NORMAL) {{
            return status;
        }}
    }}''')
        initialization = "\n\n".join(calls) + "\n\n    workspace->weight_cache_ready[0] = 1;"
    return f'''
/* 由目标编译器计算自然对齐，探测结构只用于 offsetof，不创建工作区副本。 */
struct model_float_probe {{
    unsigned char prefix;
    float value;
}};

struct model_workspace_probe {{
    unsigned char prefix;
    {prefix}_workspace_t value;
}};

#define MODEL_FLOAT_ALIGNMENT offsetof(struct model_float_probe, value)

size_t {prefix}_workspace_size(void)
{{
    return sizeof({prefix}_workspace_t);
}}

size_t {prefix}_workspace_alignment(void)
{{
    return offsetof(struct model_workspace_probe, value);
}}

int32_t {prefix}_init({prefix}_workspace_t *workspace, size_t workspace_bytes)
{{
    if (workspace == NULL) {{
        return CNN_POINTER_NULL;
    }}

    if (workspace_bytes < sizeof(*workspace)
        || (uintptr_t)workspace % {prefix}_workspace_alignment() != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}

    memset(workspace, 0, sizeof(*workspace));

{initialization}

    return CNN_NORMAL;
}}

static int32_t {prefix}_overlaps(const void *first, size_t first_bytes, const void *second, size_t second_bytes)
{{
    const uintptr_t first_address = (uintptr_t)first;
    const uintptr_t second_address = (uintptr_t)second;

    if (first_address > UINTPTR_MAX - first_bytes || second_address > UINTPTR_MAX - second_bytes) {{
        return 1;
    }}

    return first_address < second_address + second_bytes
        && second_address < first_address + first_bytes;
}}

static int32_t {prefix}_check(const void *input, size_t input_bytes, float *logits, size_t capacity, {prefix}_workspace_t *workspace)
{{
    if (input == NULL || logits == NULL || workspace == NULL) {{
        return CNN_POINTER_NULL;
    }}

    if (capacity < {prefix.upper()}_OUTPUT_ELEMENTS
        || (uintptr_t)logits % MODEL_FLOAT_ALIGNMENT != 0u
        || (uintptr_t)workspace % {prefix}_workspace_alignment() != 0u
        || {prefix}_overlaps(input, input_bytes, workspace, sizeof(*workspace))
        || {prefix}_overlaps(logits, {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float), workspace, sizeof(*workspace))
        || {prefix}_overlaps(input, input_bytes, logits, {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float))) {{
        return CNN_DATA_EXCEPTION;
    }}

    return CNN_NORMAL;
}}

static int32_t {prefix}_finite(const float *values, size_t elements)
{{
    if ((uintptr_t)values % MODEL_FLOAT_ALIGNMENT != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}

    for (size_t index = 0; index < elements; index++) {{
#if defined(__ARM_ARCH_7EM__)
        /* Arm 的 binary32 去掉符号位后，指数全为 1 表示无穷或 NaN。
         * 用定长复制读位型，避免类型别名冲突，也无需把数据搬到浮点寄存器。 */
        uint32_t bits;

        memcpy(&bits, values + index, sizeof(bits));
        if ((bits << 1) >= UINT32_C(0xff000000)) {{
#else
        if (!isfinite(values[index])) {{
#endif
            return CNN_DATA_EXCEPTION;
        }}
    }}

    return CNN_NORMAL;
}}
'''


def _emit_eca_call(prefix, scratch, quantized):
    buffer = "q_a" if quantized else "f_a"
    suffix = "u8" if quantized else "f32"
    activation = "activation, " if quantized else ""
    return f'''    const cnn_eca1d_workspace_t eca_workspace = {{workspace->{scratch},
        sizeof(workspace->{scratch}) / sizeof(float)}};

    status = cnn_eca1d_{suffix}(feature.data, sizeof(workspace->{buffer}) / sizeof(workspace->{buffer}[0]),
                            &{prefix}_eca, {activation}eca_workspace);
    if (status != CNN_NORMAL) {{
        return status;
    }}'''


def _conv_note(dimensions, index, target):
    channels, _, _, _, width = dimensions["conv_shapes"][index]
    return (f"    /* 卷积块 {index}。卷积、ReLU 和最大池化将 "
            f"[{channels} x {width}] 写入 {target}。 */")


def _projected_classifier(p, classes, head):
    source = "feature.data"
    gather = ""
    if head.groups:
        source = "packed_input"
        gather = f'''    /* 卷积累加区已失效。按共享位图收集一次，所有类别复用同一份特征。 */
    uint8_t *packed_input = (uint8_t *)workspace->accumulators;
    const size_t written = nn_gather_shared8(feature.data, {p}_fc1_groups,
                                              {head.width // 8}u, packed_input);

    if (written != {head.columns}u) {{
        return CNN_DATA_EXCEPTION;
    }}

'''
    return f'''{gather}    static const linear_param_i8_t classifier = {{
        {head.columns}u, {classes}u, {p}_fc1_weight_q, {p}_fc1_weight_scale, {p}_fc1_bias
    }};

    status = linear_int8_run({source}, &classifier, &activation, logits);

    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
'''


def _two_stage_classifier(p, d, calibration):
    code = []
    if calibration:
        head = calibration["layers"]["fc1"]
        code.append(f'''    status = linear_int8_q28(feature.data, {d['flatten_size']}u, {p}_fc1_weight_q,
                             {p}_fc1_q28, {d['hidden_size']}u, workspace->fc_hidden_q);
    if (status != CNN_NORMAL) {{
        return status;
    }}

    activation.scale = {float_literal(head['scale'])};
    activation.zp = {head['zero_point']};''')
    else:
        code.append(f'''    static const linear_param_i8_t hidden_head = {{
        {d['flatten_size']}u, {d['hidden_size']}u, {p}_fc1_weight_q,
        {p}_fc1_weight_scale, {p}_fc1_bias
    }};

    status = linear_int8_run(feature.data, &hidden_head, &activation, workspace->fc_hidden);
    if (status != CNN_NORMAL) {{
        return status;
    }}

    float minimum = workspace->fc_hidden[0];
    float maximum = minimum;

    for (size_t index = 0; index < {d['hidden_size']}u; index++) {{
        const float value = workspace->fc_hidden[index];

        if (!isfinite(value)) {{
            return CNN_DATA_EXCEPTION;
        }}

        if (value < minimum) {{
            minimum = value;
        }}

        if (value > maximum) {{
            maximum = value;
        }}
    }}

    activation.scale = fmaxf((maximum - minimum) / 255.0f, 1e-9f);
    if (!isfinite(activation.scale)) {{
        return CNN_DATA_EXCEPTION;
    }}

    if (maximum - minimum < 255.0f * 1e-9f) {{
        /* 整行接近常数时，按绝对峰值定标，保留非零常数的幅度。 */
        const float magnitude = fmaxf(fabsf(minimum), fabsf(maximum));

        activation.scale = magnitude > 1e-9f ? magnitude / 128.0f : 1e-9f;
        activation.zp = minimum < 0.0f ? 255 : 0;
    }} else {{
        /* 量化范围必须覆盖实数零。例如输入范围为 [1, 2] 时，如果只把零点限制为 0，
         * 而不调整步长，可表示的范围就只有 [0, 1]。 */
        minimum = fminf(minimum, 0.0f);
        maximum = fmaxf(maximum, 0.0f);
        activation.scale = fmaxf((maximum - minimum) / 255.0f, 1e-9f);

        const float zero_point = fminf(fmaxf(-minimum / activation.scale, 0.0f), 255.0f);

        activation.zp = (int)nn_round_bounded_i32(zero_point);
    }}

    quantize_u8(workspace->fc_hidden, {d['hidden_size']}u, activation.scale, activation.zp,
                workspace->fc_hidden_q);''')
    head_bias = "fc2_bias_static" if calibration and "classifier_bias_adjustment" in calibration else "fc2_bias"
    code.append(f'''    static const linear_param_i8_t output_head = {{
        {d['hidden_size']}u, {d['num_classes']}u, {p}_fc2_weight_q,
        {p}_fc2_weight_scale, {p}_{head_bias}
    }};

    status = linear_int8_run(workspace->fc_hidden_q, &output_head, &activation, logits);

    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    return "\n\n".join(code)


def emit_cnn(spec, prefix, precision, scale, zero_point, cache=(), calibration=None, head=None):
    d, code = spec.dimensions, []
    p = prefix
    kernel_size = d.get("eca_kernel_size", 0)
    if kernel_size:
        channels, _, _, _, width = d["conv_shapes"][-1]
        scratch = eca_workspace_member(precision, calibration is not None)
        code.append(f'''static const cnn_eca1d_params_t {p}_eca =
    {{{p}_eca_weight, {channels}u, {width}u, {kernel_size}u}};''')
    if precision in ("int8", "both"):
        for i, shape in enumerate(d["conv_shapes"]):
            out_ch, in_ch = shape[:2]
            params = "NULL, NULL" if calibration else f"{p}_conv{i}_weight_scale, {p}_conv{i}_bias"
            code.append(f"static const conv2d_filter_i8_t {p}_conv{i} = "
                        f"{{1u, 5u, {in_ch}u, {out_ch}u, {p}_conv{i}_weight_q, "
                        f"{params}}};")
        code.append(f'''
{entry_signature(p, "infer_int8", "uint8_t", private=True)}
{{
    int32_t status;
    quant_param_t activation = {{{float_literal(scale)}, {zero_point}}};
    conv2d_data_i8_t feature = {{1u, {d['input_length']}u, {d['input_channels']}u,
                                (uint8_t *)input}};
    conv2d_data_i8_t output = {{0u, 0u, 0u, workspace != NULL ? workspace->q_a : NULL}};
    conv2d_config_i8_t config = {{1u, 0u, &{p}_conv0, activation, {0 if calibration else 1}, &activation}};

    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    (void)logits_capacity;
''')
        if cache:
            code.append('''    if (workspace->weight_cache_ready[0] != 1) {
        return CNN_DATA_EXCEPTION;
    }''')
        packed_layers = {layer["layer"] for layer in cache if layer["policy"] == "packed"}
        copy_layers = {layer["layer"] for layer in cache if layer["policy"] == "copy"}
        for i in range(3):
            target = "q_a" if i % 2 == 0 else "q_b"
            input_setup = "    config.in_act = activation;"
            if calibration:
                info = calibration["layers"][f"conv{i}"]
                out_scale = float_literal(info["scale"])
                if "folded_input_zero_point" in info:
                    input_setup += ("\n    /* 输入码保持不变。零点修正已并入各输出通道的偏置。 */"
                                    "\n    config.in_act.zp = 0;")
                packed = (f"NN_HAS_ARM_DSP ? workspace->conv{i}_packed : NULL, "
                          f"NN_HAS_ARM_DSP ? sizeof(workspace->conv{i}_packed) : 0u"
                          if i in packed_layers else "NULL, 0u")
                invoke = f'''    status = conv2d_int8_maxpool2_run_static(&feature, &config, &output,
                                            sizeof(workspace->{target}), &params{i});'''
                if "weight_layout" in info:
                    invoke = f'''#if CNN_HAS_POOL5_INTERLEAVED
    status = conv2d_int8_maxpool2_run_interleaved(&feature, &config, &output,
                                                 sizeof(workspace->{target}), &params{i});
#else
{invoke}
#endif /* CNN_HAS_POOL5_INTERLEAVED */'''
                call = f'''    const cnn_static_conv_params_t params{i} =
        {{{p}_conv{i}_q28, {d['conv_shapes'][i][0]}u, {packed}}};

    activation.scale = {out_scale};
    activation.zp = 0;

{invoke}'''
            elif i in packed_layers:
                call = f'''    {{
        const conv2d_packed_context_t packed = {{workspace->conv{i}_packed,
            sizeof(workspace->conv{i}_packed), workspace->accumulators,
            sizeof(workspace->accumulators)}};

        status = conv2d_int8_maxpool2_run_packed(&feature, &config, &output, &packed);
    }}
'''
            else:
                call = '''    status = conv2d_int8_maxpool2_run_with_scratch(&feature, &config, &output,
                                                 workspace->accumulators,
                                                 sizeof(workspace->accumulators));'''
            if i in copy_layers:
                filter_setup = (f"    conv2d_filter_i8_t ram_conv{i} = {p}_conv{i};\n\n"
                                f"    ram_conv{i}.data = workspace->conv{i}_copy;\n"
                                f"    config.filter = &ram_conv{i};")
            else:
                filter_setup = f"    config.filter = &{p}_conv{i};"
            code.append(f'''{_conv_note(d, i, target)}
{filter_setup}
{input_setup}
    output.data = workspace->{target};

{call}
    if (status != CNN_NORMAL) {{
        return status;
    }}

    feature = output;''')
        if kernel_size:
            code.append(_emit_eca_call(p, scratch, quantized=True))
        if spec.schema == "cnn_voice_gap_v1":
            code.append('''    status = cnn_global_avgpool1d_u8(feature.data, feature.channel, feature.col,
                                     sizeof(workspace->q_a));
    if (status != CNN_NORMAL) {
        return status;
    }''')
        if head:
            code.append(_projected_classifier(p, d["num_classes"], head))
        else:
            code.append(_two_stage_classifier(p, d, calibration))
    if precision in ("fp32", "both"):
        for i, shape in enumerate(d["conv_shapes"]):
            out_ch, in_ch = shape[:2]
            code.append(f'''static const conv1d_folded_filter_t {p}_float_conv{i} =
    {{5u, {in_ch}u, {out_ch}u, {p}_conv{i}_weight, {p}_conv{i}_bias}};''')
        code.append(f'''
{entry_signature(p, "run_fp32")}
{{
    int32_t status;
    conv2d_data_t feature = {{1u, {d['input_length']}u, {d['input_channels']}u, (float *)input}};
    conv2d_data_t output = {{0u, 0u, 0u, NULL}};

    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL || {p}_finite(input, input_elements) != CNN_NORMAL) {{
        return status != CNN_NORMAL ? status : CNN_DATA_EXCEPTION;
    }}
''')
        for i in range(3):
            target = "f_a" if i % 2 == 0 else "f_b"
            code.append(f'''{_conv_note(d, i, target)}
    output.data = workspace->{target};

    status = conv1d_fp32_relu_maxpool2(&feature, &{p}_float_conv{i}, &output, sizeof(workspace->{target}) / sizeof(float));
    if (status != CNN_NORMAL) {{
        return status;
    }}

    feature = output;''')
        if kernel_size:
            code.append(_emit_eca_call(p, scratch, quantized=False))
        if spec.schema == "cnn_voice_gap_v1":
            code.append('''    status = cnn_global_avgpool1d_f32(feature.data, feature.channel, feature.col,
                                      sizeof(workspace->f_a) / sizeof(float));
    if (status != CNN_NORMAL) {
        return status;
    }''')
        code.append(f'''    linear_param_t head1 = {{
        {d['flatten_size']}u, {d['hidden_size']}u, (float *){p}_fc1_weight, (float *){p}_fc1_bias
    }};
    linear_param_t head2 = {{
        {d['hidden_size']}u, {d['num_classes']}u, (float *){p}_fc2_weight, (float *){p}_fc2_bias
    }};

    status = linear_layer(feature.data, &head1, workspace->float_hidden);
    if (status != CNN_NORMAL) {{
        return status;
    }}

    status = linear_layer(workspace->float_hidden, &head2, logits);

    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    return "\n\n".join(code)


def emit_recurrent(spec, prefix, precision, scale, zero_point, recurrent_block=1):
    d, p, kind = spec.dimensions, prefix, spec.architecture
    i, h, c, t = (d[key] for key in ("input_size", "hidden_size", "num_classes", "seq_length"))
    code = []
    if precision in ("fp32", "both"):
        biases = f"{p}_b_ih, {p}_w_hh, {p}_b_hh" if kind == "rnn" else f"{p}_w_hh, {p}_bias"
        cell = """
        .cell = workspace->cell,
        .cell_capacity = sizeof(workspace->cell) / sizeof(workspace->cell[0]),""" if kind == "lstm" else ""
        code.append(f'''static const {kind}_fp32_param_t {p}_float_parameters =
    {{{i}u, {h}u, {p}_w_ih, {biases}}};
static const {kind}_out_fp32_t {p}_float_head =
    {{{h}u, {c}u, {p}_out_weight, {p}_out_bias}};

{entry_signature(p, "run_fp32")}
{{
    int32_t status;

    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL || {p}_finite(input, input_elements) != CNN_NORMAL) {{
        return status != CNN_NORMAL ? status : CNN_DATA_EXCEPTION;
    }}

    /* 逐步更新状态，分类头只读取末步。相邻时间步交替使用隐藏状态缓冲区。 */
    const nn_recurrent_fp32_io_t io = {{
        .input = input,
        .input_count = input_elements,
        .seq_len = {t}u,
        .hidden = workspace->hidden,
        .hidden_capacity = sizeof(workspace->hidden) / sizeof(workspace->hidden[0]),{cell}
        .logits = logits,
        .logits_capacity = logits_capacity,
    }};

    status = {kind}_classify_fp32_run(&{p}_float_parameters, &{p}_float_head, &io);

    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    if precision in ("int8", "both"):
        biases = (f"{p}_b_ih, {p}_w_hh_q, {p}_w_hh_scale, {p}_w_hh_rowsum, {p}_b_hh"
                  if kind == "rnn" else
                  f"{p}_w_hh_q, {p}_w_hh_scale, {p}_w_hh_rowsum, {p}_bias")
        projection = """
        .projection = workspace->input_projection,
        .projection_capacity = sizeof(workspace->input_projection) / sizeof(int32_t),""" if recurrent_block == 2 and t >= 2 else ""
        code.append(f'''static const {kind}_int8_param_t {p}_int8_parameters =
    {{{i}u, {h}u, {p}_w_ih_q, {p}_w_ih_scale, {p}_w_ih_rowsum, {biases}}};
static const {kind}_out_int8_t {p}_int8_head =
    {{{h}u, {c}u, {p}_out_weight_q, {p}_out_weight_scale, {p}_out_bias}};

{entry_signature(p, "infer_int8", "uint8_t", private=True)}
{{
    int32_t status;

    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    /* 输入投影只依赖当前输入，反馈投影依赖前一步的隐藏状态和量化步长。 */
    const nn_recurrent_int8_io_t io = {{
        .input = input,
        .input_count = input_elements,
        .seq_len = {t}u,
        .input_scale = {float_literal(scale)},
        .input_zero_point = {zero_point},
        .hidden = workspace->hidden_q,
        .hidden_capacity = sizeof(workspace->hidden_q) / sizeof(workspace->hidden_q[0]),
        .work = workspace->int8_work,
        .work_capacity = sizeof(workspace->int8_work) / sizeof(workspace->int8_work[0]),{projection}
        .logits = logits,
        .logits_capacity = logits_capacity,
    }};

    status = {kind}_classify_int8_run(&{p}_int8_parameters, &{p}_int8_head, &io);

    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    return "\n\n".join(code)


def emit_int8_entry(prefix):
    return f'''
{entry_signature(prefix, "run_int8", "uint8_t")}
{{
    if (input_elements != {prefix.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    const int32_t status = {prefix}_check(input, input_elements, logits, logits_capacity, workspace);

    if (status != CNN_NORMAL) {{
        return status;
    }}

    return {prefix}_infer_int8(input, input_elements, logits, logits_capacity, workspace);
}}
'''


def emit_entry_points(prefix, precision, scale, zero_point):
    p = prefix
    code = []
    if precision in ("int8", "both"):
        code.append(f'''
#if defined(AI4C_NEON_INPUT)
/**
 * @brief 并行量化四个有限输入。除法与舍入均遵循当前浮点环境。
 * @param[in] values 一组输入，允许大于量化范围。
 * @return 加入零点后位于 [0, 255] 的四个整数码。
 */
static inline uint16x4_t {p}_encode_four(float32x4_t values)
{{
    const float32x4_t scaled = vdivq_f32(values, vdupq_n_f32({float_literal(scale)}));
    const float32x4_t low = vmaxq_f32(scaled, vdupq_n_f32({float_literal(-zero_point)}));
    const float32x4_t clipped = vminq_f32(low, vdupq_n_f32({float_literal(255 - zero_point)}));
    const int32x4_t rounded = vcvtq_s32_f32(vrndxq_f32(clipped));
    const int32x4_t codes = vaddq_s32(rounded, vdupq_n_s32({zero_point}));

    return vmovn_u32(vreinterpretq_u32_s32(codes));
}}
#endif

{entry_signature(p, "run_quantized")}
{{
    int32_t status;
    size_t index = 0u;

    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}

    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL) {{
        return status;
    }}

    if ((uintptr_t)input % MODEL_FLOAT_ALIGNMENT != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}

#if defined(AI4C_NEON_INPUT)
    /* 先检查两个向量的绝对值位模式，再做限幅。这样不会把 NaN 或无穷大当作饱和值。 */
    for (; input_elements - index >= 8u; index += 8u) {{
        const float32x4_t a = vld1q_f32(input + index);
        const float32x4_t b = vld1q_f32(input + index + 4u);
        const uint32x4_t x = vreinterpretq_u32_f32(vabsq_f32(a));
        const uint32x4_t y = vreinterpretq_u32_f32(vabsq_f32(b));

        if (vmaxvq_u32(vmaxq_u32(x, y)) >= UINT32_C(0x7f800000)) {{
            return CNN_DATA_EXCEPTION;
        }}

        const uint16x8_t codes = vcombine_u16({p}_encode_four(a), {p}_encode_four(b));

        vst1_u8(workspace->input_q + index, vmovn_u16(codes));
    }}

#endif
    /* 通用路径也负责不足八项的尾部。保留浮点除法，避免乘倒数改变中点舍入。 */
    for (; index < input_elements; index++) {{
        const float value = input[index];

        if (!isfinite(value)) {{
            return CNN_DATA_EXCEPTION;
        }}

        const float normalized = value / {float_literal(scale)};

        if (normalized <= {float_literal(-zero_point)}) {{
            workspace->input_q[index] = 0u;
        }} else if (normalized >= {float_literal(255 - zero_point)}) {{
            workspace->input_q[index] = 255u;
        }} else {{
            workspace->input_q[index] = (uint8_t)(nn_round_bounded_i32(normalized) + {zero_point});
        }}
    }}

    /* input_q 本来就在工作区内。直接调用内部实现，避免把这块缓冲区误判为外部输入重叠。 */
    uint8_t *quantized_input = workspace->input_q;

    return {p}_infer_int8(quantized_input, input_elements, logits, logits_capacity, workspace);
}}
''')
    delegate = default_entry(precision)
    code.append(f'''
{entry_signature(p, "run")}
{{
    return {p}_{delegate}(input, input_elements, logits, logits_capacity, workspace);
}}
''')
    return "\n".join(code)
