"""Read-only checkpoint inventory and accounting for the supported deployment graphs.

All operation counts describe one batch and dense theoretical MACs. They are not
device timing estimates. Memory accounting follows the emitter without emitting
files, quantizing matrices, or allocating tensors with activation-sized shapes.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
from pathlib import Path

import numpy as np
import torch

from library_sources import target_metadata
from model_converter.deployment import (
    DeploymentOptions, DeploymentPlan, plan_deployment, resolve_options,
)
from model_converter.optimization import DEFAULT_GOAL
from model_converter.model_types import RECURRENT_CELLS
from model_converter.schema import (CNN_FEATURE_SCHEMAS, CNN_REP_SCHEMAS, ConversionError, ModelSpec,
                                    parse_spec, positive_dimension)

from .i18n import message as tr
from .compatibility import load_studio_checkpoint
from .inspection import import_report, inventory_summary


@dataclass
class ModelSession:
    source: Path | None
    sha256: str
    state: dict
    metadata: dict
    spec: ModelSpec | None
    warnings: list = field(default_factory=list)
    changes: list = field(default_factory=list)
    preparation: dict | None = None


def _validate_state(state, *, allow_empty=False) -> dict[str, tuple[float, float]]:
    """Return finite ranges for this pass only. Session tensors can change between calls."""
    if not isinstance(state, Mapping) or (not state and not allow_empty):
        raise ConversionError("state_dict must be a nonempty mapping")
    integer_dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    ranges = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ConversionError("state_dict must map string keys to tensors only")
        if value.layout != torch.strided or value.device.type == "meta":
            raise ConversionError(f"Tensor {name} must contain dense, materialized strided values")
        if value.is_quantized or value.is_complex():
            raise ConversionError(f"Tensor {name} must contain unquantized real numeric values")
        if not value.is_floating_point() and value.dtype not in integer_dtypes:
            raise ConversionError(f"Tensor {name} has unsupported numeric dtype {value.dtype}")
        if value.numel() == 0:
            raise ConversionError(f"Tensor {name} is empty")
        try:
            if not value.is_floating_point():
                continue
            low, high = torch.aminmax(value.detach())
            bounds = low.item(), high.item()
        except (RuntimeError, TypeError, ValueError, NotImplementedError) as error:
            raise ConversionError(f"Tensor {name} cannot be inspected: {error}") from error
        if not all(map(math.isfinite, bounds)):
            raise ConversionError(f"Tensor {name} contains NaN/Inf")
        ranges[name] = bounds
    return ranges


def load_session(path, architecture="auto", input_length=None, seq_length=None,
                 trusted_module=False, allow_inventory=True, auto_legacy=True):
    """Use restricted loading; retain unsupported graphs as tensor inventories.

    Malformed tensor values and invalid option values always raise. A supported
    graph's shape/schema rejection is retained verbatim in inventory warnings;
    callers requiring an exportable graph can set ``allow_inventory=False``.
    """
    if architecture not in ("auto", "graph", "cnn", "rnn", "lstm"):
        raise ConversionError(f"Unsupported architecture {architecture}")
    for name, value in (("input_length", input_length), ("seq_length", seq_length)):
        if value is not None:
            positive_dimension(value, name, 0x7fffffff)
    state, metadata, digest, notices = load_studio_checkpoint(
        path, trusted_module=trusted_module, auto_legacy=auto_legacy)
    _validate_state(state, allow_empty=metadata.get("schema") == "torch_graph_v1")
    warnings = list(notices)
    if metadata.get("vision_recipe"):
        from model_converter.graph_recipe import identify_vision

        name = identify_vision(digest)
        if name:
            warnings.append(tr("按完整文件摘要匹配 TorchVision 模型 {0}。请使用原权重的 RGB 预处理和类别顺序。", name))
    if metadata.get("schema") == "torch_graph_v1" and (input_length is not None or seq_length is not None):
        warnings.append(tr("已使用图中记录的输入形状。更改形状时，请用新的样例输入重新捕获计算图。"))
        input_length = seq_length = None
    if metadata.get("source_schema") in CNN_REP_SCHEMAS:
        warnings.append(tr(
            "训练图含 {0} 个参数，5 点和 1 点卷积分支已合并。下面显示转换后的图及常量占用。",
            metadata.get('source_training_parameters', tr('未知数量的'))))
    try:
        spec = parse_spec(state, metadata, architecture, input_length, seq_length)
    except ConversionError as error:
        if not allow_inventory:
            raise
        spec = None
        warnings.append(str(error))
    if spec is not None and metadata.get("source_schema") in CNN_FEATURE_SCHEMAS:
        if any(metadata["folded_residual_blocks"]):
            warnings.append(tr("源图的恒等捷径已在导入时折入卷积核。"))
        if metadata["eca_kernel_size"]:
            warnings.append(tr("ECA 根据当前样本计算通道权重。INT8 模式的门值使用 FP32 计算。"))
    if spec is not None and spec.architecture == "graph":
        from model_converter.graph_recipe import sensitive_gates

        if sensitive_gates(spec.metadata["nodes"]):
            warnings.append(tr("SiLU、通道门控与分组卷积组合可能放大 INT8 误差。请用独立样本对照原模型，必要时选择 INT16 或 FP32。"))
    return ModelSession(Path(path).resolve(), digest, state, metadata, spec, warnings)


def _moments(array: np.ndarray, magnitude: float) -> tuple[float, float, int]:
    """Merge population moments in bounded blocks without modifying a NumPy view."""
    # A float32 deviation squared fits comfortably in float64. Only doubles
    # need normalization to handle extreme magnitudes or subnormal values.
    normalized = array.dtype == np.float64
    count = zeros = 0
    mean = squared_deviations = 0.0
    scratch = np.empty(min(array.size, 65536), dtype=np.float64)
    for values in np.nditer(array, flags=["external_loop", "buffered"], buffersize=scratch.size):
        block = scratch[:values.size]
        zeros += np.count_nonzero(values == 0)
        if normalized:
            np.divide(values, magnitude, out=block)
            values = block
        local_mean = float(values.mean(dtype=np.float64))
        np.subtract(values, local_mean, dtype=np.float64, out=block)
        np.square(block, out=block)

        # Include the distance between block means as well as within-block variance.
        total = count + block.size
        delta = local_mean - mean
        squared_deviations += float(block.sum()) + delta * delta * count * block.size / total
        mean += delta * (block.size / total)
        count = total
    std = math.sqrt(max(0.0, squared_deviations / count))
    if normalized:
        mean = max(-1.0, min(1.0, mean)) * magnitude
        std = min(1.0, std) * magnitude
    return mean, std, zeros


def _tensor_inventory(name: str, value: torch.Tensor, bounds: tuple[float, float] | None) -> dict:
    """Reuse validation extrema and skip all remaining scans for constant tensors."""
    try:
        array = None
        if bounds is None or bounds[0] != bounds[1]:
            detached = value.detach().cpu().resolve_neg()
            # NumPy cannot view a bfloat16 tensor directly.
            array = (detached.float() if detached.dtype == torch.bfloat16 else detached).numpy()
        if bounds is None:
            bounds = array.min().item(), array.max().item()
        minimum, maximum = bounds
        if minimum == maximum:
            mean, std = float(minimum), 0.0
            zeros = value.numel() if minimum == 0 else 0
        else:
            magnitude = max(abs(float(minimum)), abs(float(maximum)))
            mean, std, zeros = _moments(array, magnitude)
    except (RuntimeError, TypeError, ValueError, NotImplementedError) as error:
        raise ConversionError(f"Tensor {name} cannot be summarized: {error}") from error
    return {"name": name, "shape": [int(size) for size in value.shape],
            "dtype": str(value.dtype), "elements": int(value.numel()),
            "bytes": int(value.numel() * value.element_size()),
            "zero_elements": zeros, "zero_fraction": zeros / value.numel(), "min": minimum, "max": maximum,
            "mean": mean, "std": std}


def _layer(name, op, input_shape, output_shape, parameters=0, weight_bytes=0,
           macs=0, activation_size=4, attributes=None, notes=None, tensors=None):
    return {"name": name, "op": op, "input_shape": list(input_shape),
            "output_shape": list(output_shape), "parameters": int(parameters),
            "weight_bytes": int(weight_bytes), "macs": int(macs),
            "activation_bytes": math.prod(output_shape) * activation_size,
            "attributes": attributes or {}, "notes": notes or [], "tensors": tensors or []}


def _parameter_count(state, names):
    return sum(int(state[name].numel()) for name in names if name in state)


def _cnn_layers(session, precision, payload, activation_policy):
    d, state = session.spec.dimensions, session.state
    activation_size = 1 if precision == "int8" else 4
    layers, weight_names = [], []
    width = d["input_length"]
    for number, (index, shape) in enumerate(zip((0, 4, 8), d["conv_shapes"])):
        outputs, inputs, kernel, convolved, pooled = shape
        original = [name for name in (f"model.{index}.weight", f"model.{index}.bias")
                    if name in state]
        # Folding can create a deployment bias which was absent in the trainable source graph.
        if (session.metadata.get("source_schema") == "cnn_voice_features_v1"
                and not session.changes and not session.metadata.get("studio_history")
                and session.metadata.get("source_conv_bias", [True] * 3)[number] is False):
            original = [original[0]]
        weight_names.append(original[0])
        conv_payload = sum(payload.get(f"conv{number}_{suffix}", 0)
                           for suffix in ("weight", "bias", "requant"))
        layers.append(_layer(f"model.{index}", "Conv1d", [1, inputs, width],
                             [1, outputs, convolved], _parameter_count(state, original),
                             conv_payload, outputs * convolved * inputs * kernel,
                             activation_size, {"kernel_size": kernel, "stride": 1,
                                               "padding": 0, "groups": 1,
                                               "deployed_batchnorm_folded": True},
                             ["Deployment weights/bias include the following eval BatchNorm.",
                              "FP32 and INT8 deployment both fuse Conv/BN/ReLU/Pool; this is the logical pre-pool output."],
                             original))
        bn_names = [f"model.{index + 1}.{suffix}" for suffix in
                    ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")
                    if f"model.{index + 1}.{suffix}" in state]
        eps = session.metadata.get("bn_eps", [1e-5] * 3)[number]
        layers.append(_layer(f"model.{index + 1}", "BatchNorm1d", [1, outputs, convolved],
                             [1, outputs, convolved], 2 * outputs, activation_size=activation_size,
                             attributes={"eps": float(eps), "folded_into": f"model.{index}"},
                             notes=["Eval BatchNorm is folded into Conv; no separate deployed parameter arrays.",
                                    "Running mean/variance and batch counter are buffers, not trainable parameters."],
                             tensors=bn_names))
        layers.append(_layer(f"model.{index + 2}", "ReLU", [1, outputs, convolved],
                             [1, outputs, convolved], activation_size=activation_size))
        layers.append(_layer(f"model.{index + 3}", "MaxPool1d", [1, outputs, convolved],
                             [1, outputs, pooled], activation_size=activation_size,
                             attributes={"kernel_size": 2, "stride": 2, "ceil_mode": False}))
        width = pooled
    kernel = d.get("eca_kernel_size", 0)
    if kernel:
        channels = d["conv_shapes"][-1][0]
        weight_names.append("eca.weight")
        layers.append(_layer("eca", "ECA1d", [1, channels, width], [1, channels, width],
                             kernel, payload["eca_weight"], channels * kernel, activation_size,
                             {"kernel_size": kernel, "in_place": True, "gate_dtype": "float32",
                              "sigmoids": channels, "elementwise_products": channels * width},
                             ["MAC counts the channel convolution including padded taps. Temporal averaging, "
                              "sigmoid and feature scaling are additional work."], ["eca.weight"]))
    flatten_name = "model.12"
    if session.spec.schema == "cnn_voice_gap_v1":
        channels = d["conv_shapes"][-1][0]
        layers.append(_layer("model.12", "AdaptiveAvgPool1d", [1, channels, width],
                             [1, channels, 1], activation_size=activation_size,
                             attributes={"output_size": 1, "in_place": True,
                                         "reduced_elements": channels * width},
                             notes=["Global temporal mean per channel. INT8 retains its input scale."]))
        width = 1
        flatten_name = "model.13"
    layers.append(_layer(flatten_name, "Flatten", [1, d["conv_shapes"][-1][0], width],
                         [1, d["flatten_size"]], activation_size=activation_size,
                         attributes={"start_dim": 1, "end_dim": -1},
                         notes=["Shape-only view; activation_bytes is logical size, not a new allocation."]))
    from model_converter.linear_head import projected_head
    head = projected_head(session.spec, precision, activation_policy)
    if head and precision == "int8":
        names = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
        classes = d["num_classes"]
        weight_names.extend(("fc1.weight", "fc2.weight"))
        layers.append(_layer("fc1", "Linear", [1, head.width], [1, classes],
                             _parameter_count(state, names),
                             payload["fc1_weight"] + payload["fc1_bias"] + head.mask_bytes,
                             head.columns * classes, 4,
                             {"stored_columns": head.columns, "mask_bytes": head.mask_bytes},
                             ["INT8 uses one projection. Parameter count includes the PyTorch identity."], names))
        return layers, weight_names
    for name, inputs, outputs in (("fc1", d["flatten_size"], d["hidden_size"]),
                                  ("fc2", d["hidden_size"], d["num_classes"])):
        original = [f"{name}.weight", f"{name}.bias"]
        weight_names.append(original[0])
        layers.append(_layer(name, "Linear", [1, inputs], [1, outputs],
                             _parameter_count(state, original),
                             payload[f"{name}_weight"] + payload[f"{name}_bias"] + payload.get(f"{name}_requant", 0)
                             + (payload.get("fc1_groups", 0) if name == "fc1" else 0),
                             inputs * outputs, 1 if name == "fc1" and precision == "int8" and activation_policy == "static" else 4,
                             {"activation": "none"},
                             (["FC1 has no ReLU; eval-mode Dropout is omitted."] if name == "fc1"
                              else ["Output logits; no softmax in the deployment graph."]), original))
    return layers, weight_names


def _recurrent_layers(session, precision, payload):
    spec, state = session.spec, session.state
    d = spec.dimensions
    i, h, t, classes = (d[key] for key in ("input_size", "hidden_size", "seq_length", "num_classes"))
    gates = 4 if spec.architecture == "lstm" else 1
    prefix = next(key[:-len("weight_ih_l0")] for key in state if key.endswith("weight_ih_l0"))
    head = next(p for p in ("head.", "fc.", "classifier.") if p + "weight" in state)
    original = [prefix + suffix for suffix in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")]
    weight_names = original[:2] + [head + "weight"]
    recurrent_payload = sum(value for name, value in payload.items() if not name.startswith("out_"))
    layers = [_layer(prefix.rstrip(".") or "recurrent", spec.architecture.upper(),
                     [1, t, i], [1, t, h], _parameter_count(state, original), recurrent_payload,
                     t * gates * h * (i + h), 1 if precision == "int8" else 4,
                     {"gates": gates, "hidden_size": h, "seq_length": t, "layers": 1,
                      "bidirectional": False, "initial_state": "zero", "gate_order": "ifgo" if gates == 4 else None,
                      "layout": "[time][feature], batch=1"},
                     ["Dense input and recurrent matrix MACs counted at every time step.",
                      "Bias additions, sigmoid/tanh and elementwise gate work are excluded from MAC FLOPs.",
                      "The head consumes only the final hidden state."], original)]
    head_tensors = [head + "weight", head + "bias"]
    layers.append(_layer(head.rstrip("."), "Linear", [1, h], [1, classes],
                         _parameter_count(state, head_tensors),
                         payload["out_weight"] + payload["out_bias"], h * classes, 4,
                         {"activation": "none", "input_time_step": t - 1},
                         ["Output logits from the final hidden state."], head_tensors))
    return layers, weight_names


def _operator_layers(spec, payload):
    """Count dense matrix/conv MACs per invocation and expose the actual DAG edges."""
    layers, weights, assigned_payload = [], set(), set()
    nodes = spec.metadata["nodes"]
    for node in nodes:
        op, params, shape = node["op"], node["params"], node["shape"]
        sources = node["inputs"]
        input_shapes = [spec.dimensions["input_shape"] if index == -1 else nodes[index]["shape"] for index in sources]
        predecessors = ["input" if index == -1 else nodes[index]["name"] for index in sources]
        macs = 0
        if op in ("linear", "conv1d", "conv2d"):
            weight = params["weight"]
            weights.add(weight)
            macs = math.prod(shape) * math.prod(spec.arrays[weight].shape[1:])
        elif op in RECURRENT_CELLS:
            matrices = [array for role, array in params.items() if role.startswith("weight")]
            weights.update(matrices)
            macs = node["attrs"]["steps"] * sum(spec.arrays[key].size for key in matrices)
        arrays = list(dict.fromkeys(params.values()))
        new_arrays = [name for name in arrays if name not in assigned_payload]
        shared = len(new_arrays) != len(arrays)
        assigned_payload.update(new_arrays)
        notes = [tr("共享参数的 Flash 负载已计入首次使用它的节点。")] if shared else []
        if op == "permute":
            notes.append(tr("按新的轴顺序重排数据。MAC 为零，仍需读取、写入张量。"))
        elif op == "concat":
            notes.append(tr("沿指定轴依次复制各输入到输出。MAC 为零，输出占用工作区。"))
        elif op in ("layernorm", "groupnorm"):
            notes.append(tr("按当前输入求均值和方差，每组使用一次平方根。统计与仿射变换使用 FP32。"))
        elif op in ("softmax", "log_softmax"):
            notes.append(tr("沿指定轴减去最大值后计算指数。输出保持 FP32，指数运算不计入 MAC。"))
        elif op in ("mean", "sum", "amax", "amin"):
            notes.append(tr("按指定轴直接读原张量，使用 FP32 归约，无需转置副本。"))
        elif op in ("adaptivemaxpool1d", "adaptivemaxpool2d"):
            notes.append(tr("按目标尺寸划分窗口并取最大值。相邻窗口可以重叠。"))
        elif op == "pad":
            notes.append(tr("在工作区生成完整填充结果。请核对边界模式和填充后的张量大小。"))
        elif op == "where":
            notes.append(tr("逐元素比较并选择，两个分支都会计算。"))
        layer = _layer(node["name"], op, input_shapes[0] if len(sources) == 1 else input_shapes,
                       shape, sum(spec.arrays[key].size for key in arrays),
                       sum(payload[key] for key in new_arrays) + payload.get(f"activation_step:{len(layers)}", 0)
                       + payload.get(f"q28_rows:{len(layers)}", 0)
                       + payload.get(f"resize:{len(layers)}", 0)
                       + payload.get(f"fixed_gates:{len(layers)}", 0)
                       + payload.get(f"q28_extra:{len(layers)}", 0), macs,
                       attributes=node["attrs"], tensors=arrays, notes=notes)
        layer["input_nodes"] = predecessors
        layer["parameter_roles"] = params
        layers.append(layer)
    return layers, weights


def _describe_resize(layers, resizes):
    """Count the executed convolutions while retaining logical graph shapes."""
    by_name = {layer["name"]: layer for layer in layers}
    for name, item in resizes.items():
        notes = by_name[name]["notes"]
        notes.append(tr("插值模式 {0}，坐标表占用 {1:,} B。", item['mode'], item['table_bytes']))
        if item["strategy"] == "pointwise_first":
            consumer = by_name[item["consumer"]]
            saved = item["saved_macs"]
            consumer["macs"] -= saved
            consumer["notes"].append(tr("在原分辨率执行 1×1 卷积，少算 {0:,} MAC。", saved))
            notes.append(tr("卷积后原地扩展结果，省去放大后的输入副本。"))
        elif item["strategy"] == "fused_window":
            notes.append(tr("卷积直接读取原图，省去放大后的输入副本。"))
        else:
            notes.append(tr("在工作区生成完整输出。插值和数据搬运未计入卷积 MAC。"))
        if item["integer_edge"]:
            notes.append(tr("量化分支沿用上游的 INT8 步长。"))


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def analyze_session(session, precision="int8", weight_scaling="maxabs", cache_policy="none",
                    cache_budget_bytes=None, recurrent_block=None, activation_policy="dynamic",
                    calibration_method="minmax", fp32_depthwise=False, depthwise_per_channel=None,
                    q28: bool = False, ram_budget_bytes: int | None = None, resize_policy="auto",
                    optimize=DEFAULT_GOAL, adaptive_q28=False, flash_budget_bytes=None,
                    usage="once", instances=1, ram_regions=(), recurrent_policy="dynamic",
                    fixed_gates=None, runtime_target="auto", fraction_bits=None, device=None,
                    projection_fusion=False, peak_policy="full", mixed_activations=False):
    """Return JSON-safe graph/inventory data without exporting or running inference.

    ``weight_bytes`` is deployed constant-array payload assigned to a logical
    layer, including biases, scales, row sums and optional requantization tables.
    ``activation_bytes`` is a logical output size, even for folded/fused/views.
    The maximum is over logical layer outputs (including logits), omitting input.
    Neither value is a peak-liveness or exact ABI memory measurement.
    """
    options = DeploymentOptions(
        precision=precision, weight_scaling=weight_scaling, cache_policy=cache_policy,
        cache_budget_bytes=cache_budget_bytes, recurrent_block=recurrent_block,
        recurrent_policy=recurrent_policy, fixed_gates=fixed_gates,
        activation_policy=activation_policy, calibration_method=calibration_method,
        fp32_depthwise=fp32_depthwise, depthwise_per_channel=depthwise_per_channel,
        q28=q28, ram_budget_bytes=ram_budget_bytes, resize_policy=resize_policy,
        optimize=optimize, adaptive_q28=adaptive_q28, fraction_bits=fraction_bits,
        flash_budget_bytes=flash_budget_bytes,
        usage=usage, instances=instances, ram_regions=ram_regions, runtime_target=runtime_target,
        device=device, projection_fusion=projection_fusion, peak_policy=peak_policy,
        mixed_activations=mixed_activations,
    )
    if session.spec is None:
        return _analysis(session, resolve_options(None, options), None)
    return analyze_deployment(session, plan_deployment(session.spec, options))


def analyze_deployment(session: ModelSession, plan: DeploymentPlan) -> dict:
    """Describe the exact placement used for this Studio export."""
    if plan.original is not None and session.spec is plan.original.spec:
        # Keep the loaded session untouched for editing and FP32 comparison.
        state = {name: torch.from_numpy(array) for name, array in plan.spec.arrays.items()}
        session = replace(session, spec=plan.spec, state=state, metadata=plan.spec.metadata)
    if session.spec is not plan.spec:
        raise ConversionError("The deployment plan belongs to a different model")
    return _analysis(session, plan.options, plan)


def _analysis(session, options, plan):
    precision, weight_scaling = options.precision, options.weight_scaling
    cache_policy, cache_budget_bytes = options.cache_policy, options.cache_budget_bytes
    recurrent_block, activation_policy = options.recurrent_block, options.activation_policy
    calibration_method = options.calibration_method
    fp32_depthwise, depthwise_per_channel = options.fp32_depthwise, options.depthwise_per_channel
    q28, ram_budget_bytes = options.q28, options.ram_budget_bytes
    graph = plan is not None and plan.layout is not None
    ranges = _validate_state(session.state, allow_empty=session.metadata.get("schema") == "torch_graph_v1")
    tensors = [_tensor_inventory(name, value, ranges.get(name)) for name, value in session.state.items()]
    summary = {"total_parameters": None, "state_elements": sum(item["elements"] for item in tensors),
               "state_bytes": sum(item["bytes"] for item in tensors),
               "deployed_parameter_bytes": None, "workspace_bytes_lower_bound": None,
               "macs": None, "mac_flops": None, "max_activation_bytes": None,
               "weight_sparsity": None}
    warnings = [str(warning) for warning in session.warnings]
    if session.spec is not None and not session.metadata.get("schema"):
        warnings.append(tr(
            "权重与 {0} 的参数布局匹配。请确认训练模型的 forward 与报告中的连接关系一致，或用 save_graph_checkpoint 保存实际计算图。",
            session.spec.schema))
    layers, deployment = [], {"precision": precision, "weight_scaling": weight_scaling,
                              "cache_policy": cache_policy, "cache_budget_bytes": cache_budget_bytes,
                              "recurrent_block": recurrent_block, "activation_policy": activation_policy,
                              "peak_policy": options.peak_policy,
                              "calibration_method": calibration_method if (
                                  activation_policy == "static" or calibration_method in (
                                      "match", "sensitivity", "dynamic_fit", "joint", "algebra")) else None}
    if plan is not None:
        deployment["runtime_target"] = options.runtime_target
        deployment.update(target_metadata(options.runtime_target))
        payload, memory = plan.payload, plan.memory
        if options.mixed_activations:
            graph = plan.layout.plan
            deployment.update(mixed_activations=True, int16_activation_count=len(graph.wide_activations),
                              silu_plane_count=len(graph.silu_planes))
            if not graph.wide_activations:
                warnings.append(tr("未找到适合提高精度的 SiLU，已保留原有精度。"))
        if options.projection_fusion:
            deployment["projection_fusion"] = memory["projection_fusion"]
            if memory["projection_fusion"]["selected"]:
                warnings.append(tr("相邻投影已合并，INT8 结果可能变化。请用独立样本与原图比较。"))
        if "ai4c_linear_head" in session.spec.metadata:
            if precision == "fp32" or activation_policy != "dynamic":
                warnings.append(tr("分类头合并适合动态 INT8。当前配置不会使用分组压紧。"))
            else:
                warnings.append(tr("分类头已合并。请用独立数据验证导出的动态 INT8 结果。"))
        if options.recurrent_policy != "dynamic":
            warnings.append(tr("已启用实验性循环量化。请复核分类和数值误差，连续流需按最长运行时间检查状态漂移。"))
        if graph:
            if "ports" in session.spec.metadata:
                deployment["ports"] = session.spec.metadata["ports"]
            deployment["fp32_depthwise"] = fp32_depthwise
            deployment["depthwise_per_channel"] = depthwise_per_channel
            layers, weight_names = _operator_layers(session.spec, payload)
            if "sparse_linear" in memory:
                sparse = memory["sparse_linear"]
                deployment["sparse_linear"] = sparse
                for layer in layers:
                    encoding = sparse["layers"].get(layer["name"])
                    if encoding is not None:
                        layer["notes"].append(tr(
                            "仅存非零权重和位置。权重从 {0:,} B 减至 {1:,} B，编码不改变数值。",
                            encoding["elements"], encoding["stored_bytes"]))
            if "resize" in memory:
                _describe_resize(layers, memory["resize"])
                if ram_budget_bytes is not None:
                    deployment["ram_budget_bytes"] = ram_budget_bytes
            if q28:
                buffers = memory["q28"].get("dynamic_buffers", {})
                if buffers and ram_budget_bytes is not None and precision == "int8":
                    deployment["ram_budget_bytes"] = ram_budget_bytes
                paths = memory["q28"]["paths"]
                by_name = {}
                for path in paths:
                    by_name.setdefault(path[0], []).append(path[-1])
                tables = memory["q28"]["lookup_storage_bytes"]
                gates = memory["q28"].get("dynamic_gates", {})
                merged = memory["q28"]["fused_residuals"]
                for layer in layers:
                    name = layer["name"]
                    if name in by_name:
                        targets = "、".join(dict.fromkeys(by_name[name]))
                        layer["notes"].append(tr("从这里到 {0} 使用 INT8 整数重定标。", targets))
                    if name in buffers:
                        item = buffers[name]
                        if item["dot_passes"] == 1:
                            detail = tr("保留 {0:,} B 累加值，原地压缩", item['accumulator_bytes'])
                        elif item["mode"] == "partial":
                            detail = (tr(
                                "至少保留前 {0} 个通道，最多重算末尾 {1} 个通道",
                                item['retained_channels'], item['recomputed_channels']))
                        else:
                            detail = tr("首遍求范围，第二遍重算全部点积")
                        layer["notes"].append(tr("{0}，输出 {1:,} B。", detail, item['output_bytes']))
                    if name in tables:
                        layer["notes"].append(tr("离线生成 {0} 字节激活表。", tables[name]))
                    if name in gates.get("nodes", {}):
                        gate = gates["nodes"][name]
                        layer["notes"].append(
                            tr(
                                "{0} 直接输出 INT8。全图共用 {1} B 查找表。小信号采用线性近似或相对峰值计算，极端量程仍保留浮点保护。",
                                gate, gates['table_bytes']))
                    if name in merged:
                        layer["notes"].append(tr("跳连在定点域相加后只舍入一次。"))
            if fp32_depthwise or depthwise_per_channel:
                from model_converter.schema import depthwise_indices
                selected = [layers[i] for i in sorted(depthwise_indices(session.spec))]
                key = "fp32_depthwise_nodes" if fp32_depthwise else "depthwise_per_channel_nodes"
                deployment[key] = [layer["name"] for layer in selected]
                note = (tr("此深度卷积的输入和权重保留 FP32。") if fp32_depthwise else
                        tr("此深度卷积的每个输入通道独立计算量化步长。"))
                for layer in selected:
                    layer["notes"].append(note)
        else:
            layers, weight_names = (_cnn_layers(session, precision, payload, activation_policy)
                                    if session.spec.architecture == "cnn" else
                                    _recurrent_layers(session, precision, payload))
        by_name = {item["name"]: item for item in tensors}
        weight_elements = sum(by_name[name]["elements"] for name in weight_names)
        weight_zeros = sum(by_name[name]["zero_elements"] for name in weight_names)
        parameters = (sum(array.size for array in session.spec.arrays.values()) if graph else
                      sum(layer["parameters"] for layer in layers))
        summary.update(total_parameters=parameters,
                       deployed_parameter_bytes=sum(payload.values()),
                       workspace_bytes_lower_bound=memory["workspace_bytes_lower_bound"],
                       macs=sum(layer["macs"] for layer in layers),
                       max_activation_bytes=max((layer["activation_bytes"] for layer in layers), default=0),
                       weight_sparsity=weight_zeros / weight_elements if weight_elements else None)
        summary["mac_flops"] = 2 * summary["macs"]
        deployment.update(memory)
        deployment["context_budget"] = plan.budget
        deployment["resources"] = plan.resources
        if "optimization" in memory:
            deployment["ram_budget_bytes"] = options.ram_budget_bytes
            deployment["flash_budget_bytes"] = options.flash_budget_bytes
        deployment["array_payload_by_parameter"] = payload
        warnings.extend(("MACs are theoretical dense counts for batch=1, not measured device latency. "
                         "MAC FLOPs = 2 * MACs; non-MAC operations are excluded.",
                         "Deployed bytes count constant array payload only, not full Flash/ELF size. "
                         "Workspace is the sum of emitter members assuming 1-byte uint8, 2-byte int16 and "
                         "4-byte float/int32/int; target ABI padding/alignment is excluded.",
                         "Activation bytes describe logical layer outputs; fused/folded/view outputs "
                         "do not imply separate allocation. The maximum is not peak live RAM.",
                         "Weight sparsity counts zeros in original Conv/Linear/recurrent matrices; "
                         "BatchNorm affine vectors and biases are excluded."))
    else:
        warnings.append("Tensor inventory only: graph structure, trainable parameters, MACs and deployment memory are unknown.")
    result = {"architecture": session.spec.architecture if session.spec else "unknown",
              "schema": session.spec.schema if session.spec else None,
              "supported": session.spec is not None, "summary": summary, "layers": layers,
              "tensors": tensors, "warnings": warnings,
              "dimensions": session.spec.dimensions if session.spec else {},
              "source": {"path": str(session.source) if session.source is not None else None,
                         "sha256": session.sha256}, "changes": session.changes,
              "deployment": deployment}
    result["compatibility"] = import_report(session, precision)
    if session.spec is None:
        result["inventory"] = inventory_summary(tensors)
    return _json_safe(result)
