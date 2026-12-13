"""CPU reference evaluation using explicit graph semantics and local test data."""

import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from torch import nn

from model_converter.cnn_features import apply_eca
from model_converter.loaders import CNNVoiceClassifier
from model_converter.input_data import (MAX_SAMPLES, _check_evaluation_count, _evaluation_plan,
                                        _manifest_data, _numpy_data, _shape)
from model_converter.schema import ConversionError, parse_spec


def _validated_spec(session):
    if session.spec is None:
        raise ConversionError("Pruning/evaluation requires a supported CNN/RNN/LSTM graph")
    if session.spec.architecture == "graph":
        raise ConversionError("Studio candidate pruning and FP32 candidate comparison do not support operator graphs. "
                              "Prune in PyTorch and compare the exported C outputs "
                              "against the original model on the same inputs.")
    dimensions = session.spec.dimensions
    return parse_spec(session.state, session.metadata, session.spec.architecture,
                      input_length=dimensions.get("input_length"),
                      seq_length=dimensions.get("seq_length"))


class _CNNWithAttention(CNNVoiceClassifier):
    def __init__(self, kernel_size, global_average):
        super().__init__()
        self.eca = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.global_average = global_average

    def forward(self, values):
        features = apply_eca(self.model(values), self.eca.weight)
        head_input = features.mean(dim=-1) if self.global_average else features.flatten(1)
        return self.fc2(self.dropout(self.fc1(head_input)))


class _RecurrentClassifier(nn.Module):
    def __init__(self, recurrent, head):
        super().__init__()
        self.recurrent = recurrent
        self.head = head

    def forward(self, values):
        sequence, _ = self.recurrent(values)
        return self.head(sequence[:, -1, :])


def build_model(session):
    """Rebuild the known unfused PyTorch graph in float32 on CPU in eval mode."""
    spec = _validated_spec(session)
    _evaluation_plan(spec)
    state = {key: value.detach().cpu() for key, value in session.state.items()}
    if spec.architecture == "cnn":
        kernel_size = spec.dimensions.get("eca_kernel_size", 0)
        global_average = spec.schema == "cnn_voice_gap_v1"
        model = _CNNWithAttention(kernel_size, global_average) if kernel_size else CNNVoiceClassifier()
        layers = []
        for ordinal, index in enumerate((0, 4, 8)):
            outputs, inputs, kernel = state[f"model.{index}.weight"].shape
            epsilon = session.metadata.get("bn_eps", [1e-5] * 3)[ordinal]
            layers.extend((nn.Conv1d(inputs, outputs, kernel, bias=f"model.{index}.bias" in state),
                           nn.BatchNorm1d(outputs, eps=float(epsilon)), nn.ReLU(), nn.MaxPool1d(2)))
        if not kernel_size:
            if global_average:
                layers.append(nn.AdaptiveAvgPool1d(1))
            layers.append(nn.Flatten())
        model.model = nn.Sequential(*layers)
        model.fc1 = nn.Linear(spec.dimensions["flatten_size"], spec.dimensions["hidden_size"])
        model.fc2 = nn.Linear(spec.dimensions["hidden_size"], spec.dimensions["num_classes"])
        # Dropout between the two linear layers is an identity at inference.
        model.dropout = nn.Dropout(0.4)
        model.load_state_dict(state)
    else:
        prefix = next(key[:-len("weight_ih_l0")] for key in state if key.endswith("weight_ih_l0"))
        head_prefix = next(prefix for prefix in ("head.", "fc.", "classifier.")
                           if prefix + "weight" in state)
        factory = nn.LSTM if spec.architecture == "lstm" else nn.RNN
        recurrent = factory(spec.dimensions["input_size"], spec.dimensions["hidden_size"],
                            batch_first=True)
        recurrent.load_state_dict({key[len(prefix):]: value for key, value in state.items()
                                   if key.startswith(prefix) and key != head_prefix + "weight"
                                   and key != head_prefix + "bias"})
        head = nn.Linear(spec.dimensions["hidden_size"], spec.dimensions["num_classes"])
        head.load_state_dict({"weight": state[head_prefix + "weight"],
                              "bias": state[head_prefix + "bias"]})
        model = _RecurrentClassifier(recurrent, head)
    return model.cpu().float().eval()


def evaluate_sessions(reference, candidate, data_path, max_samples=256,
                      input_scale=1 / 255, input_zero_point=0):
    """Compare logits/predictions on local data; accuracy describes only labeled samples."""
    started = time.perf_counter()
    if (not isinstance(max_samples, int) or isinstance(max_samples, bool)
            or not 1 <= max_samples <= MAX_SAMPLES):
        raise ConversionError(f"max_samples must be an integer in [1, {MAX_SAMPLES}]")
    try:
        scale = float(input_scale)
    except (TypeError, ValueError, OverflowError) as error:
        raise ConversionError("input_scale must be finite, positive and representable in float32") from error
    if (isinstance(input_scale, bool) or not math.isfinite(scale) or scale <= 0
            or scale > np.finfo(np.float32).max or np.float32(scale) <= 0):
        raise ConversionError("input_scale must be finite, positive and representable in float32")
    if (not isinstance(input_zero_point, int) or isinstance(input_zero_point, bool)
            or not 0 <= input_zero_point <= 255):
        raise ConversionError("input_zero_point must be an integer in [0, 255]")
    ref_spec, cand_spec = _validated_spec(reference), _validated_spec(candidate)
    if (ref_spec.architecture != cand_spec.architecture or _shape(ref_spec) != _shape(cand_spec)
            or ref_spec.dimensions["num_classes"] != cand_spec.dimensions["num_classes"]):
        raise ConversionError("Reference and candidate must have matching architecture, input shape and classes")
    plan = _evaluation_plan(ref_spec, cand_spec)
    path = Path(data_path).expanduser().resolve()
    if path.is_dir():
        path = path / "manifest.csv"
    if not path.is_file():
        raise ConversionError(f"Evaluation dataset not found: {path}")
    try:
        if path.suffix.lower() == ".csv":
            inputs, labels = _manifest_data(path, ref_spec, max_samples, plan)
        elif path.suffix.lower() in (".npy", ".npz"):
            inputs, labels = _numpy_data(path, ref_spec, max_samples, plan)
        else:
            raise ConversionError("Evaluation data must be .npy, .npz or a feat_bin manifest.csv")
    except ConversionError:
        raise
    except (OSError, ValueError, TypeError, EOFError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        raise ConversionError(f"Cannot read evaluation data {path}: {error}") from error
    is_quantized = inputs.dtype == np.uint8
    _check_evaluation_count(len(inputs), max_samples, plan)
    batch_size = min(len(inputs), plan["batch_size"])
    ref_model, cand_model = build_model(reference), build_model(candidate)
    squared_error = 0.0
    maximum_error = 0.0
    agreed = ref_correct = cand_correct = 0
    with torch.inference_mode():
        for begin in range(0, len(inputs), batch_size):
            values = inputs[begin:begin + batch_size].astype(np.float32)
            if is_quantized:
                with np.errstate(over="ignore", invalid="ignore"):
                    values = (values - input_zero_point) * np.float32(scale)
            if not np.all(np.isfinite(values)):
                raise ConversionError("Dequantized inputs overflow float32; reduce input_scale")
            tensor = torch.from_numpy(np.ascontiguousarray(values))
            ref_logits = ref_model(tensor).numpy()
            cand_logits = cand_model(tensor).numpy()
            if not np.all(np.isfinite(ref_logits)) or not np.all(np.isfinite(cand_logits)):
                raise ConversionError("CPU inference produced NaN/Inf logits")
            difference = cand_logits.astype(np.float64) - ref_logits.astype(np.float64)
            maximum_error = max(maximum_error, float(np.abs(difference).max()))
            squared_error += float(np.square(difference).sum())
            ref_prediction, cand_prediction = ref_logits.argmax(1), cand_logits.argmax(1)
            agreed += int(np.count_nonzero(ref_prediction == cand_prediction))
            if labels is not None:
                expected = labels[begin:begin + len(values)]
                ref_correct += int(np.count_nonzero(ref_prediction == expected))
                cand_correct += int(np.count_nonzero(cand_prediction == expected))
    count = len(inputs)
    return {"samples": count, "max_abs_error": maximum_error,
            "rmse": math.sqrt(squared_error / (count * ref_spec.dimensions["num_classes"])),
            "prediction_agreement": agreed / count,
            "reference_accuracy": None if labels is None else ref_correct / count,
            "candidate_accuracy": None if labels is None else cand_correct / count,
            "quality_status": ("labeled_samples_only_representativeness_unverified" if labels is not None
                               else "unlabeled_comparison_only_task_accuracy_unknown"),
            "quality_note": "Random/synthetic inputs and prediction agreement do not establish task accuracy. "
                            "Accuracy, when present, applies only to the supplied labeled samples.",
            "device": "cpu", "inference_mode": True, "batch_size": batch_size,
            "cpu_evaluation_budget": dict(plan, estimated_total_macs=count * plan["estimated_macs_per_sample"],
                                          estimated_batch_working_bytes=batch_size * plan["estimated_working_bytes_per_sample"]),
            "input_interpretation": "uint8_dequantized" if is_quantized else "preprocessed_float",
            "elapsed_seconds": time.perf_counter() - started}
