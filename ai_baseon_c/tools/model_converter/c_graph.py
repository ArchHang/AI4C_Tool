"""C declarations and checked inference graphs for the known deployment schemas."""

import numpy as np


def format_float_literal(value):
    text = format(value, ".9g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def float_literal(value):
    return format_float_literal(float(np.float32(value)))


def emit_header(spec, prefix, precision, members):
    upper = prefix.upper()
    declarations = []
    def entry_doc(description):
        return (f"/**\n * @brief {description}\n"
                " * @param[in] input Complete contiguous input, disjoint from workspace/logits.\n"
                f" * @param[in] input_elements Exactly {upper}_INPUT_ELEMENTS.\n"
                f" * @param[out] logits At least {upper}_OUTPUT_ELEMENTS floats.\n"
                " * @param[in] logits_capacity Actual logits capacity in float elements.\n"
                " * @param[in,out] workspace Complete aligned storage; separate for each caller.\n"
                " * @return CNN_NORMAL or a CNN pointer/data error. States reset for each call.\n */\n")
    if precision in ("fp32", "both"):
        declarations.append(entry_doc("Run the FP32 graph; finite input and output are required.") +
                            f"int32_t {prefix}_run_fp32(const float *input, size_t input_elements,\n"
                            f"                          float *logits, size_t logits_capacity,\n"
                            f"                          {prefix}_workspace_t *workspace);")
    if precision in ("int8", "both"):
        declarations.extend((entry_doc("Run prequantized uint8 input using the manifest scale/zero point.") +
                             f"int32_t {prefix}_run_int8(const uint8_t *input, size_t input_elements,\n"
                             f"                          float *logits, size_t logits_capacity,\n"
                             f"                          {prefix}_workspace_t *workspace);",
                             entry_doc("Run the quantized graph on a finite float tensor.") +
                             f"int32_t {prefix}_run_quantized(const float *input, size_t input_elements,\n"
                             f"                               float *logits, size_t logits_capacity,\n"
                             f"                               {prefix}_workspace_t *workspace);"))
    fields = "\n".join(f"    {ctype} {name}[{count}];" for ctype, name, count in members)
    declarations_text = "\n".join(declarations)
    return f'''/**
 * @file model.h
 * @brief Generated {spec.schema} model. Parameters are immutable; each caller owns its workspace.
 */
#ifndef AI_GENERATED_{upper}_MODEL_H_
#define AI_GENERATED_{upper}_MODEL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define {upper}_INPUT_ELEMENTS {spec.dimensions["input_elements"]}u
#define {upper}_OUTPUT_ELEMENTS {spec.dimensions["num_classes"]}u

typedef struct {prefix}_workspace {{
{fields}
}} {prefix}_workspace_t;

/** @brief Query workspace bytes including padding. @return Bytes on this target ABI. */
size_t {prefix}_workspace_size(void);
/** @brief Query workspace alignment. @return Required alignment in bytes on this target ABI. */
size_t {prefix}_workspace_alignment(void);
/**
 * @brief Validate storage, clear states and initialize optional weight caches once.
 * @param[in,out] workspace Caller storage aligned to the queried requirement.
 * @param[in] workspace_bytes Actual capacity in bytes, at least the queried size.
 * @return CNN_NORMAL or a CNN pointer/data error.
 */
int32_t {prefix}_init({prefix}_workspace_t *workspace, size_t workspace_bytes);
/**
 * @brief Infer one fixed-shape input. Recurrent states start at zero for each call.
 * @param[in] input Contiguous tensor in the input order declared in the manifest.
 * @param[in] input_elements Must equal {upper}_INPUT_ELEMENTS exactly.
 * @param[out] logits Contiguous output tensor, disjoint from input and workspace.
 * @param[in] logits_capacity At least {upper}_OUTPUT_ELEMENTS float elements.
 * @param[in,out] workspace Initialized, aligned caller-owned storage; no concurrent reuse.
 * @return CNN_NORMAL on success; CNN_POINTER_NULL/CNN_DATA_EXCEPTION on invalid input.
 * Float inputs and results must be finite. Separate workspaces support concurrent callers.
 */
int32_t {prefix}_run(const float *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {prefix}_workspace_t *workspace);
{declarations_text}

#ifdef __cplusplus
}}
#endif
#endif
'''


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
        initialization = "\n".join(calls) + "\n    workspace->weight_cache_ready[0] = 1;\n"
    return f'''
size_t {prefix}_workspace_size(void)
{{
    return sizeof({prefix}_workspace_t);
}}

size_t {prefix}_workspace_alignment(void)
{{
    return _Alignof({prefix}_workspace_t);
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
{initialization}\
    return CNN_NORMAL;
}}

static int32_t {prefix}_overlaps(const void *first, size_t first_bytes,
                               const void *second, size_t second_bytes)
{{
    const uintptr_t first_address = (uintptr_t)first;
    const uintptr_t second_address = (uintptr_t)second;
    if (first_address > UINTPTR_MAX - first_bytes || second_address > UINTPTR_MAX - second_bytes) {{
        return 1;
    }}
    return first_address < second_address + second_bytes
        && second_address < first_address + first_bytes;
}}

static int32_t {prefix}_check(const void *input, size_t input_bytes,
                            float *logits, size_t capacity, {prefix}_workspace_t *workspace)
{{
    if (input == NULL || logits == NULL || workspace == NULL) {{
        return CNN_POINTER_NULL;
    }}
    if (capacity < {prefix.upper()}_OUTPUT_ELEMENTS
        || (uintptr_t)logits % _Alignof(float) != 0u
        || (uintptr_t)workspace % {prefix}_workspace_alignment() != 0u
        || {prefix}_overlaps(input, input_bytes, workspace, sizeof(*workspace))
        || {prefix}_overlaps(logits, {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float),
                            workspace, sizeof(*workspace))
        || {prefix}_overlaps(input, input_bytes, logits,
                            {prefix.upper()}_OUTPUT_ELEMENTS * sizeof(float))) {{
        return CNN_DATA_EXCEPTION;
    }}
    return CNN_NORMAL;
}}

static int32_t {prefix}_finite(const float *values, size_t elements)
{{
    if ((uintptr_t)values % _Alignof(float) != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}
    for (size_t index = 0; index < elements; index++) {{
        if (!isfinite(values[index])) {{
            return CNN_DATA_EXCEPTION;
        }}
    }}
    return CNN_NORMAL;
}}
'''


def eca_workspace_member(precision, static):
    """Select a float buffer that is dead between the final pool and the head."""
    if precision in ("fp32", "both"):
        return "f_b"
    return "eca_means" if static else "fc_hidden"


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


def emit_cnn(spec, prefix, precision, scale, zero_point, cache=(), calibration=None):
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
static int32_t {p}_infer_int8(const uint8_t *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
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
            if calibration:
                out_scale = float_literal(calibration["layers"][f"conv{i}"]["scale"])
                packed = (f"NN_HAS_ARM_DSP ? workspace->conv{i}_packed : NULL, "
                          f"NN_HAS_ARM_DSP ? sizeof(workspace->conv{i}_packed) : 0u"
                          if i in packed_layers else "NULL, 0u")
                call = f'''    const cnn_static_conv_params_t params{i} =
        {{{p}_conv{i}_q28, {d['conv_shapes'][i][0]}u, {packed}}};
    activation.scale = {out_scale};
    activation.zp = 0;
    status = conv2d_int8_maxpool2_run_static(&feature, &config, &output,
                                            sizeof(workspace->{target}), &params{i});'''
            elif i in packed_layers:
                call = f'''    {{
        const conv2d_packed_context_t packed = {{workspace->conv{i}_packed,
            sizeof(workspace->conv{i}_packed), workspace->accumulators,
            sizeof(workspace->accumulators)}};
        status = conv2d_int8_maxpool2_run_packed(&feature, &config, &output, &packed);
    }}'''
            else:
                call = '''    status = conv2d_int8_maxpool2_run_with_scratch(&feature, &config, &output,
                                                 workspace->accumulators,
                                                 sizeof(workspace->accumulators));'''
            if i in copy_layers:
                filter_setup = (f"    conv2d_filter_i8_t ram_conv{i} = {p}_conv{i};\n"
                                f"    ram_conv{i}.data = workspace->conv{i}_copy;\n"
                                f"    config.filter = &ram_conv{i};")
            else:
                filter_setup = f"    config.filter = &{p}_conv{i};"
            code.append(f'''{filter_setup}
    config.in_act = activation;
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
        /* Preserve a nonzero constant rather than collapsing it into the epsilon floor. */
        const float magnitude = fmaxf(fabsf(minimum), fabsf(maximum));
        activation.scale = magnitude > 1e-9f ? magnitude / 128.0f : 1e-9f;
        activation.zp = minimum < 0.0f ? 255 : 0;
    }} else {{
        /* A uint8 affine range must include real zero. Clamping zp alone would
         * clip same-sign vectors, e.g. [1,2] into the representable range [0,1]. */
        minimum = fminf(minimum, 0.0f);
        maximum = fmaxf(maximum, 0.0f);
        activation.scale = fmaxf((maximum - minimum) / 255.0f, 1e-9f);
        const float zero_point = fminf(fmaxf(-minimum / activation.scale, 0.0f), 255.0f);
        activation.zp = (int)lrintf(zero_point);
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
    if precision in ("fp32", "both"):
        for i, shape in enumerate(d["conv_shapes"]):
            out_ch, in_ch = shape[:2]
            code.append(f'''static const conv1d_folded_filter_t {p}_float_conv{i} =
    {{5u, {in_ch}u, {out_ch}u, {p}_conv{i}_weight, {p}_conv{i}_bias}};''')
        code.append(f'''
int32_t {p}_run_fp32(const float *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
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
            code.append(f'''    output.data = workspace->{target};
    status = conv1d_fp32_relu_maxpool2(&feature, &{p}_float_conv{i}, &output,
                                       sizeof(workspace->{target}) / sizeof(float));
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
        code.append(f'''    linear_param_t head1 = {{{d['flatten_size']}u, {d['hidden_size']}u,
                             (float *){p}_fc1_weight, (float *){p}_fc1_bias}};
    linear_param_t head2 = {{{d['hidden_size']}u, {d['num_classes']}u,
                             (float *){p}_fc2_weight, (float *){p}_fc2_bias}};
    status = linear_layer(feature.data, &head1, workspace->float_hidden);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    status = linear_layer(workspace->float_hidden, &head2, logits);
    return status == CNN_NORMAL ? {p}_finite(logits, {p.upper()}_OUTPUT_ELEMENTS) : status;
}}
''')
    return "\n".join(code)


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

int32_t {p}_run_fp32(const float *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL || {p}_finite(input, input_elements) != CNN_NORMAL) {{
        return status != CNN_NORMAL ? status : CNN_DATA_EXCEPTION;
    }}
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

static int32_t {p}_infer_int8(const uint8_t *input, size_t input_elements,
                    float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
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
    return "\n".join(code)


def emit_int8_entry(prefix):
    return f'''
int32_t {prefix}_run_int8(const uint8_t *input, size_t input_elements,
                         float *logits, size_t logits_capacity, {prefix}_workspace_t *workspace)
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
int32_t {p}_run_quantized(const float *input, size_t input_elements,
                         float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    int32_t status;
    if (input_elements != {p.upper()}_INPUT_ELEMENTS) {{
        return CNN_DATA_EXCEPTION;
    }}
    status = {p}_check(input, input_elements * sizeof(float), logits, logits_capacity, workspace);
    if (status != CNN_NORMAL) {{
        return status;
    }}
    if ((uintptr_t)input % _Alignof(float) != 0u) {{
        return CNN_DATA_EXCEPTION;
    }}
    /* Validate and quantize in one pass. Divide in float before rounding,
     * exactly as quantize_u8; reciprocal multiplication can change ties. */
    for (size_t index = 0; index < input_elements; index++) {{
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
            workspace->input_q[index] = (uint8_t)((int32_t)lrintf(normalized) + {zero_point});
        }}
    }}
    /* input_q is owned by this wrapper, so copy-free internal dispatch bypasses its alias check. */
    uint8_t *quantized_input = workspace->input_q;
''')
        code.append(f'''    return {p}_infer_int8(quantized_input, input_elements,
                            logits, logits_capacity, workspace);
}}
''')
    delegate = "run_quantized" if precision == "int8" else "run_fp32"
    code.append(f'''
int32_t {p}_run(const float *input, size_t input_elements,
               float *logits, size_t logits_capacity, {p}_workspace_t *workspace)
{{
    return {p}_{delegate}(input, input_elements, logits, logits_capacity, workspace);
}}
''')
    return "\n".join(code)
