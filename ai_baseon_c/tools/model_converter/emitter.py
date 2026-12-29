"""Emit typed, reentrant, caller-owned C workspaces and immutable model parameters."""

from dataclasses import replace
import io
import json
from pathlib import Path

import numpy as np

from ai4c_version import VERSION
from .acceptance import contract, review
from library_sources import LIBRARY, bundled_build_notes, export_runtime
from .budget import record_budget, require_budget
from .c_graph import (emit_cnn, emit_common, emit_entry_points, emit_header, emit_int8_entry,
                      emit_recurrent, float_literal, source_intro, _write_c_array)
from .c_layout import embedded_source, render_c
from .deployment import DeploymentOptions, DeploymentPlan, plan_deployment
from .model_types import CNN_FEATURE_SCHEMAS, CNN_REP_SCHEMAS, ConversionError
from .planning import MATCHING_METHODS
from .quantization import quantize_rows
from .linear_head import projected_head
from .template_resources import (
    quantized_weight, weight_cache_metadata, weight_cache_plan, workspace_members,
)


def c_array(name, array):
    """Render one declaration for callers that need to manipulate the C text."""
    stream = io.StringIO()
    _write_c_array(stream, name, array)
    return stream.getvalue().rstrip("\n") + "\n"


def quantize_parameters(spec, weight_scaling="maxabs", mse_min_ratio=0.5, mse_steps=101):
    quantized, metrics = {}, {}
    for name, array in spec.arrays.items():
        if quantized_weight(name):
            q, scale, rowsum, error = quantize_rows(array, weight_scaling, mse_min_ratio, mse_steps)
            quantized[name + "_q"] = q
            quantized[name + "_scale"] = scale
            if name in ("w_ih", "w_hh"):
                quantized[name + "_rowsum"] = rowsum
            metrics[name] = error
    return quantized, metrics


def _fold_input_zero_point(rows, weights, zero_point):
    """Move the row-constant term into the bias of a valid, unpadded convolution."""
    if not zero_point:
        return rows
    sums = weights.reshape(len(rows), -1).sum(axis=1, dtype=np.int64)
    # Use Python integers until the entire table satisfies the C validator's bound.
    offsets = [int(b) - int(zero_point) * int(m) * int(total)
               for (m, b), total in zip(rows, sums)]
    if any(abs(value) > (2**63 - 1) // 2 for value in offsets):
        return None
    folded = rows.copy()
    folded[:, 1] = offsets
    return folded


def _plan_static_convolutions(spec, arrays, tables, calibration, zero_point, cache, bundled):
    """Plan only the fixed CHW Conv1d → ReLU → MaxPool2 blocks of the CNN exporter."""
    interleaved = set()
    if not calibration or spec.architecture != "cnn":
        return interleaved
    cached = {entry["layer"] for entry in cache}
    for index, (outputs, _, taps, _, pooled) in enumerate(spec.dimensions["conv_shapes"]):
        layer = f"conv{index}"
        key = layer + "_weight_q"
        zp = zero_point if index == 0 else 0
        rows = _fold_input_zero_point(tables[layer], arrays[key], zp)
        if rows is None:
            continue
        tables[layer] = rows
        info = calibration["layers"][layer]
        if zp:
            info["folded_input_zero_point"] = int(zp)
        if bundled and index not in cached and taps == 5 and outputs % 4 == 0 and pooled >= 4:
            interleaved.add(key)
            info["weight_layout"] = {"condition": "CNN_HAS_POOL5_INTERLEAVED",
                                     "enabled": "group_input_tap_row4", "fallback": "row_major"}
    return interleaved


def _write_model_source(stream, spec, prefix, precision, scale, input_zero_point, cache,
                        calibration, recurrent_block, bundled_target, arrays, tables, head):
    include_dir = "runtime" if bundled_target is not None else "ai_baseon_c"
    runtime_headers = sorted({"nn_platform", spec.architecture})
    includes = source_intro(prefix, precision, graph=False) + '''
#include "model.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

''' + "\n".join(f'#include "{include_dir}/{name}.h"' for name in runtime_headers)
    stream.write(includes + "\n\n")
    if precision in ("int8", "both"):
        # The unbundled package can link a prebuilt library without its private headers.
        stream.write(embedded_source(LIBRARY / "src/kernels/nn_round.h").rstrip() + "\n\n")
        stream.write('''#if NN_HAS_NEON && defined(__aarch64__) && NN_USE_ARM_HW_RNE && !defined(__OPTIMIZE_SIZE__)
#include <arm_neon.h>
#define AI4C_NEON_INPUT 1
#endif

''')
    stream.write("/* 只读模型参数。各层通过下方的描述符引用这些数组。 */\n\n")
    interleaved = _plan_static_convolutions(spec, arrays, tables, calibration, input_zero_point,
                                           cache, bundled_target is not None)
    for name, array in arrays.items():
        symbol = prefix + "_" + name
        if name in interleaved:
            # One compiled copy. Four output rows share every input window and tap.
            packed = array.reshape(array.shape[0] // 4, 4, -1, 5).transpose(0, 2, 3, 1)
            stream.write("#if CNN_HAS_POOL5_INTERLEAVED\n")
            _write_c_array(stream, symbol, packed)
            stream.write("#else\n")
        _write_c_array(stream, symbol, array)
        if name in interleaved:
            stream.write("#endif /* CNN_HAS_POOL5_INTERLEAVED */\n\n")
    for layer, table in tables.items():
        stream.write(f"static const cnn_requant_q28_t {prefix}_{layer}_q28[{len(table)}] = {{\n")
        for multiplier, bias in table:
            stream.write(f"    {{{int(multiplier)}LL, {int(bias)}LL}},\n")
        stream.write("};\n\n")
    if head and head.groups:
        stream.write(embedded_source(LIBRARY / "src/kernels/nn_shared8.h").rstrip() + "\n\n")
    graph = (emit_cnn(spec, prefix, precision, scale, input_zero_point, cache, calibration, head)
             if spec.architecture == "cnn"
             else emit_recurrent(spec, prefix, precision, scale, input_zero_point, recurrent_block=recurrent_block))
    int8_entry = emit_int8_entry(prefix) if precision in ("int8", "both") else ""
    stream.write(render_c("/* 工作区初始化与输入输出检查。 */", emit_common(prefix, cache),
                          "/* 分类器的逐层执行顺序。 */", graph,
                          "/* 公共入口。按输入类型选择转换路径。 */", int8_entry,
                          emit_entry_points(prefix, precision, scale, input_zero_point)))


def emit_model(spec, output_dir, prefix="ai_model", precision="int8", input_scale=1 / 255,
               input_zero_point=0, checkpoint_sha256=None, weight_scaling="maxabs",
               mse_min_ratio=0.5, mse_steps=101, cache_policy="none", cache_budget_bytes=None,
               activation_policy="dynamic", calibration_data=None, calibration_samples=256,
               recurrent_block=1, calibration_method="minmax", calibration_protected_classes=None,
               bundled_target=None, static_head_profile=None, fp32_depthwise=False,
               depthwise_per_channel=None, q28=False, ram_budget_bytes=None, resize_policy="auto"):
    """Convenience entry point for callers with a validated ModelSpec."""
    options = DeploymentOptions(
        prefix=prefix, precision=precision, input_scale=input_scale, input_zero_point=input_zero_point,
        weight_scaling=weight_scaling, mse_min_ratio=mse_min_ratio, mse_steps=mse_steps,
        cache_policy=cache_policy, cache_budget_bytes=cache_budget_bytes, recurrent_block=recurrent_block,
        activation_policy=activation_policy, calibration_method=calibration_method,
        fp32_depthwise=fp32_depthwise, depthwise_per_channel=depthwise_per_channel, q28=q28,
        ram_budget_bytes=ram_budget_bytes, resize_policy=resize_policy,
        runtime_target=bundled_target if bundled_target is not None else "auto",
        bundle_runtime=bundled_target is not None,
    )
    return emit_deployment(plan_deployment(spec, options), output_dir,
                           checkpoint_sha256=checkpoint_sha256, calibration_data=calibration_data,
                           calibration_samples=calibration_samples, static_head_profile=static_head_profile,
                           calibration_protected_classes=calibration_protected_classes)


def emit_deployment(deployment: DeploymentPlan, output_dir, **options) -> dict:
    """Return the public deployment manifest for a caller-owned directory."""
    manifest, _ = emit_resolved(deployment, output_dir, **options)
    return manifest


def emit_resolved(
    deployment: DeploymentPlan, output_dir, *, checkpoint_sha256=None,
    calibration_data=None, calibration_samples=256,
    calibration_protected_classes=None, static_head_profile=None,
    verify_data=None, verify_max_abs=None, verify_min_accuracy=None,
    verify_protect=(), protect_decisions=False, profile_candidates=False,
    device_profile=None, io_contract=None,
) -> tuple[dict, DeploymentPlan]:
    """Return the actual selected placement to consumers displaying costs."""
    reference_plan = deployment.original or deployment
    spec, options = deployment.spec, deployment.options
    activation_policy, calibration_method = options.activation_policy, options.calibration_method
    if type(protect_decisions) is not bool or type(profile_candidates) is not bool:
        raise ConversionError("protect_decisions and profile_candidates must be boolean")
    if protect_decisions and calibration_method not in MATCHING_METHODS:
        raise ConversionError("Decision protection requires match, algebra, sensitivity, dynamic_fit or joint and labels")
    if profile_candidates and device_profile is not None:
        raise ConversionError("Profile export and profile selection are separate operations")
    if ((profile_candidates or device_profile is not None)
            and calibration_method not in ("algebra", "sensitivity", "dynamic_fit", "joint")):
        raise ConversionError("Device profiling requires algebra, sensitivity, joint or dynamic_fit")
    if static_head_profile is not None and (activation_policy != "static" or calibration_method != "balanced"
                                            or spec.architecture != "cnn" or options.precision == "fp32"):
        raise ConversionError("A static head profile requires a balanced static CNN export with INT8 weights")
    dynamic_only = activation_policy == "dynamic" and calibration_method not in MATCHING_METHODS
    if dynamic_only and calibration_data is not None:
        raise ConversionError("Calibration data requires activation_policy=static or "
                              "calibration_method=match/algebra/sensitivity/dynamic_fit/joint")
    if calibration_protected_classes and activation_policy != "static":
        raise ConversionError("Balanced calibration requires activation_policy=static")
    io = contract(spec, options.usage, io_contract)
    sizes = deployment.resources
    if sizes["status"] == "exceeded":
        raise ConversionError(f"Device budget exceeded. RAM shortfall {sizes['ram_shortfall_bytes']} B, "
                              f"Flash shortfall {sizes['flash_shortfall_bytes']} B")
    require_budget(deployment.budget)
    if deployment.layout is not None:
        if ((dynamic_only and calibration_samples != 256)
                or calibration_protected_classes is not None):
            raise ConversionError("Invalid static calibration options for operator graph.")
        inputs = dict(checkpoint_sha256=checkpoint_sha256, calibration_data=calibration_data,
                      calibration_samples=calibration_samples)
        if calibration_method in MATCHING_METHODS:
            from .graph_matching import emit_matched

            # Sensitivity selection may change scratch placement and stream size.
            manifest, deployment = emit_matched(
                deployment, output_dir, **inputs,
                protect_decisions=protect_decisions,
                profile_candidates=profile_candidates, device_profile=device_profile)
        else:
            from .graph_emit import emit_graph

            manifest = emit_graph(deployment, output_dir, **inputs)
        # The pre-calibration placement is reusable. Publish the fitted sizes on a copy
        # without changing the wide upper bound used for subsequent calibrations.
        if "coefficient_storage" in manifest:
            payload = dict(deployment.layout.payload)
            for index, widths in manifest["coefficient_storage"]["layers"].items():
                key = f"q28_rows:{index}"
                payload[key] = payload[key] // 16 * (sum(widths) // 8)
            size = manifest["parameter_bytes"]
            if sum(payload.values()) != size:
                raise ConversionError("Inconsistent fixed-point coefficient storage")
            deployment = replace(deployment, payload=payload,
                                 memory=dict(deployment.memory, parameter_array_bytes=size),
                                 budget=dict(deployment.budget, parameter_bytes=size))
    else:
        manifest = _emit_template(deployment, output_dir, checkpoint_sha256, calibration_data,
                                  calibration_samples, calibration_protected_classes, static_head_profile)
    if calibration_method not in MATCHING_METHODS:
        record_budget(Path(output_dir), manifest, deployment.budget)
    manifest.update(tool_version=VERSION, io_contract=io, resources=deployment.resources,
                    model_budget=deployment.budget)
    if verify_protect != () or any(x is not None for x in (verify_data, verify_max_abs, verify_min_accuracy)):
        from .host_check import verify_staged

        verify_staged(deployment, Path(output_dir), manifest, verify_data,
                      calibration_data, verify_max_abs, verify_min_accuracy,
                      emit_reference=emit_deployment, protected=verify_protect,
                      reference_plan=reference_plan if reference_plan.spec is not deployment.spec else None)
    if "projection_fusion" in manifest:
        check = manifest.get("host_check", {})
        manifest["projection_fusion"] = dict(
            manifest["projection_fusion"],
            evidence=("labelled" if "labels_sha256" in check else
                      "unlabelled" if check else "structure_only"),
            accuracy=("measured" if "accuracy" in check.get("candidate", {}) else "unverified"),
        )
    manifest["acceptance"] = review(manifest.get("host_check", {}), manifest["resources"])
    (Path(output_dir) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return manifest, deployment


def _emit_template(deployment, output_dir, checkpoint_sha256, calibration_data,
                   calibration_samples, calibration_protected_classes, static_head_profile):
    reference_plan = deployment
    spec, options = deployment.spec, deployment.options
    activation_policy, calibration_method = options.activation_policy, options.calibration_method
    prefix, precision, bundled_target = options.prefix, options.precision, options.bundled_target
    scale, input_zero_point = np.float32(options.input_scale), options.input_zero_point
    weight_scaling = options.weight_scaling
    mse_min_ratio, mse_steps = options.mse_min_ratio, options.mse_steps
    recurrent_block = options.recurrent_block
    cache = deployment.memory["weight_cache"]["layers"]
    members = [(field["type"], field["name"], field["elements"])
               for field in deployment.memory["workspace_members"]]
    quantized, metrics = {}, {}
    if precision == "fp32":
        for name, array in spec.arrays.items():
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ConversionError(f"Expected finite FP32 parameter tensor: {name}")
    else:
        try:
            quantized, metrics = quantize_parameters(spec, weight_scaling, mse_min_ratio, mse_steps)
        except ValueError as error:
            raise ConversionError(str(error)) from error
    arrays = {}
    for name, value in spec.arrays.items():
        if precision in ("fp32", "both") or not quantized_weight(name):
            arrays[name] = value
    arrays.update(quantized)
    head = projected_head(spec, precision, activation_policy)
    if head:
        head.encode(arrays)
        del arrays["fc2_weight_q"], arrays["fc2_weight_scale"], metrics["fc2_weight"]
        if precision == "int8":
            del arrays["fc2_bias"]
    calibration, tables = None, {}
    if activation_policy == "static":
        from .calibration import calibrate_cnn
        calibration, tables = calibrate_cnn(spec, quantized, calibration_data, calibration_samples,
                                            scale, input_zero_point, calibration_method, calibration_protected_classes)
        if "classifier_bias_adjustment" in calibration:
            adjustment = np.asarray(calibration["classifier_bias_adjustment"]["offsets"], dtype=np.float32)
            arrays["fc2_bias_static"] = spec.arrays["fc2_bias"] + adjustment
            if not np.all(np.isfinite(arrays["fc2_bias_static"])):
                raise ConversionError("Calibrated classifier bias exceeds float32 limits")
            if precision == "int8":
                del arrays["fc2_bias"]
        if static_head_profile is not None:
            from .calibration_head import resolve_static_head
            codes, scales, bias, error = resolve_static_head(static_head_profile, spec, checkpoint_sha256,
                calibration, tables, quantized, scale, input_zero_point, weight_scaling, mse_min_ratio, mse_steps)
            arrays["fc2_weight_q"], arrays["fc2_weight_scale"], arrays["fc2_bias_static"] = codes, scales, bias
            metrics["fc2_weight"] = error
        for layer in tables:
            del arrays[layer + "_weight_scale"]
            if precision == "int8":
                del arrays[layer + "_bias"]
    parameter_bytes = sum(a.nbytes for a in arrays.values()) + sum(t.nbytes for t in tables.values())
    if parameter_bytes != deployment.memory["parameter_array_bytes"]:
        raise ConversionError("Generated parameter bytes disagree with the deployment plan")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.h").write_text(emit_header(spec, prefix, precision, members), encoding="utf-8")
    with (output / "model.c").open("w", encoding="utf-8") as stream:
        _write_model_source(stream, spec, prefix, precision, scale, input_zero_point, cache,
                            calibration, recurrent_block, bundled_target, arrays, tables, head)
    example = f'''/** @file example.c @brief 推理示例。接入应用时请将示例输入替换为实际特征。 */

#include "model.h"

#include <stdio.h>

static {prefix}_workspace_t workspace;
static const float input[{prefix.upper()}_INPUT_ELEMENTS] = {{0.0f}};

int main(void)
{{
    float logits[{prefix.upper()}_OUTPUT_ELEMENTS];
    int32_t status = {prefix}_init(&workspace, sizeof(workspace));

    if (status == 0) {{
        status = {prefix}_run(input, {prefix.upper()}_INPUT_ELEMENTS,
                              logits, {prefix.upper()}_OUTPUT_ELEMENTS, &workspace);
    }}

    if (status != 0) {{
        fprintf(stderr, "inference error %ld\\n", (long)status);
        return 1;
    }}

    for (size_t index = 0; index < {prefix.upper()}_OUTPUT_ELEMENTS; index++) {{
        printf("%.9g%c", (double)logits[index],
               index + 1u == {prefix.upper()}_OUTPUT_ELEMENTS
                   ? '\\n' : ' ');
    }}

    return 0;
}}
'''
    (output / "example.c").write_text(render_c(example), encoding="utf-8")
    manifest = {"format_version": 1, "architecture": spec.architecture, "schema": spec.schema,
                "prefix": prefix, "precision": precision, "checkpoint_sha256": checkpoint_sha256,
                "dimensions": spec.dimensions, "input_quantization": {"scale": float(scale),
                "zero_point": input_zero_point}, "parameter_bytes": parameter_bytes,
                "workspace_members": deployment.memory["workspace_members"],
                "workspace_size": "query <prefix>_workspace_size() on target ABI",
                "workspace_alignment": "query <prefix>_workspace_alignment() on target ABI",
                "weight_cache": deployment.memory["weight_cache"],
                "activation_policy": activation_policy,
                "weight_quantization_error": metrics,
                "weight_quantization": {"scale_selection": weight_scaling,
                    "mse_min_ratio": mse_min_ratio if weight_scaling in ("mse", "refine") else None,
                    "mse_steps": mse_steps if weight_scaling in ("mse", "refine") else None,
                    "rounding": "ties_to_even", "per_row_mse_not_above_maxabs": True},
                "runtime_allocation": "none", "input_layout": "CHW, batch=1" if spec.architecture == "cnn"
                else "[time][feature], batch=1, initial hidden/cell zero",
                "activation_quantization": "CNN ReLU max/255 dynamic; FC1 affine includes zero "
                "with ties-even zp and magnitude/128 constant fallback; "
                "recurrent hidden affine per time step with runtime's truncating zp",
                "bn_eps": spec.metadata.get("bn_eps", [1e-5] * 3) if spec.architecture == "cnn" else None}
    if precision == "fp32":
        # The speaker-board transport also uses input_quantization to decode
        # its byte frames for the float entry point.
        manifest["weight_quantization"] = None
        manifest["activation_quantization"] = None
    if head:
        manifest["int8_classifier"] = {"layout": "shared8" if head.groups else "projected",
            "source_columns": head.width, "stored_columns": head.columns, "mask_bytes": head.mask_bytes,
            "projection": "explicit", "scratch": "accumulators" if head.groups else None}
        manifest["activation_quantization"] = "CNN ReLU max/255 dynamic; single affine classifier"
    source_schema = spec.metadata.get("source_schema")
    if not spec.metadata.get("schema"):
        manifest["graph_source"] = "legacy_template_from_state_dict"
    if source_schema in CNN_REP_SCHEMAS:
        manifest["source_schema"] = source_schema
        manifest["branch_folding"] = "Three parallel temporal Conv5/BN and centered Conv1/BN pairs merged before PTQ."
    if source_schema in CNN_FEATURE_SCHEMAS:
        manifest["source_schema"] = source_schema
        manifest["folded_residual_blocks"] = spec.metadata["folded_residual_blocks"]
    if spec.dimensions.get("eca_kernel_size"):
        manifest["channel_attention"] = {
            "type": "eca1d", "placement": "after final MaxPool and before classifier pooling/flatten",
            "kernel_size": spec.dimensions["eca_kernel_size"], "channel_padding": "zero",
            "weights_and_gate": "float32", "activation": "sigmoid"}
        if precision in ("int8", "both"):
            manifest["channel_attention"]["int8_path"] = (
                "FP32 channel means and gate; round centered gated code ties to even, then add input "
                "zero point. Output uses the input uint8 scale and zero point.")
    if calibration:
        manifest["activation_calibration"] = calibration
        manifest["activation_quantization"] = "Dataset min/max including zero; per-channel Q28 Conv and FC1."
        if calibration_method == "balanced":
            manifest["activation_quantization"] = ("Class-balanced activation reconstruction MSE; per-channel Q28 "
                                                   "Conv and FC1; calibrated FP32 classifier bias on the INT8 path.")
            if static_head_profile is not None:
                manifest["activation_quantization"] += " Static FC2 uses the bound training-fitted head profile."
    if "optimization" in deployment.memory:
        manifest["optimization"] = deployment.memory["optimization"]
    if spec.architecture in ("rnn", "lstm") and precision in ("int8", "both"):
        manifest["recurrent_block"] = recurrent_block
    if bundled_target is not None:
        manifest["bundled_runtime"] = export_runtime(
            output / "runtime", (spec.architecture,), target=bundled_target,
            recurrent_block=manifest.get("recurrent_block"))
        build_notes = bundled_build_notes(manifest["bundled_runtime"])
    else:
        build_notes = f'''Build with the portable library (replace the library path below):
  cc -std=c99 -O3 -ffp-contract=off -fno-fast-math -I/path/to/ai_baseon_c/include -I. \\
     model.c example.c /path/to/ai_baseon_c/src/{spec.architecture}.c \\
     /path/to/ai_baseon_c/src/platform.c -lm -o model_example

Or link libai_baseon_c.a. Automatic backend selection follows compiler target macros.'''
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    readme = f'''Generated graph: {spec.schema}, precision: {precision}.

{build_notes}

Use static {prefix}_workspace_t storage (or separately aligned caller storage), initialize it,
then call {prefix}_run with exact input elements and output capacity. Separate workspaces
are reentrant. No runtime heap, OS, UART or preprocessing is required.
Weight cache policy: {options.cache_policy}; cached Conv weights use {sum(layer['bytes'] for layer in cache)}
bytes plus {4 if cache else 0} bytes of initialization state (workspace query includes ABI padding).
Call init once before inference, and again after modifying workspace storage. The copy policy
copies the original int8 bytes into ordinary writable workspace arrays once and computes from
those arrays on every backend. The packed cache
accelerates supported Cortex-M DSP Conv layers; other platforms keep their native backend.
The original immutable int8 weights remain in Flash. Fully connected weights are not cached.
int8 inputs represent x = (q - {input_zero_point}) * {float(scale):.9g}.
Floating-point quantized input saturates values outside that range. Use --input-scale and
--input-zero-point for a different preprocessing contract. This exporter does not calculate FFT.
Activation policy: {activation_policy}. For calibrated CNNs, manifest.json records the ranges,
selected feature digest and sample count. Out-of-range values saturate; compare with the
dynamic export on independent validation data. Recurrent graphs reset state for each sequence.
--precision both includes both paths and both sets of buffers/weights for validation;
use int8 for a compact deployment. Preserve ordinary IEEE float semantics; do not use fast-math.
Source schema validation cannot infer arbitrary Python control flow from tensor names.
See docs/guide.md#gui in the source repository for the Model Studio workflow and verification instructions.
'''
    (output / "README.txt").write_text(readme, encoding="utf-8")
    return manifest
