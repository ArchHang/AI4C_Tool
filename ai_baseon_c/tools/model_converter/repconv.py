"""Train parallel temporal 5-tap and 1-tap branches, then fold them for inference."""

import math

import numpy as np
import torch
from torch import nn

from .quantization import fold_batch_norm
from .schema import ConversionError, positive_dimension, require_keys, tensor_array


class RepVoiceCNN(nn.Module):
    """Reference training graph for a tensor checkpoint with schema cnn_voice_rep_v1."""

    def __init__(self, input_channels, input_length, channels, hidden, classes, *, global_average=False):
        super().__init__()
        if len(channels) != 3:
            raise ValueError("Expected three convolution blocks")
        self.input_length = positive_dimension(input_length, "input_length", 0x7fffffff)
        self.global_average = global_average
        self.pointwise = nn.ModuleList()
        layers = []
        width = self.input_length
        for outputs in channels:
            width = (width - 4) // 2
            if width < 1:
                raise ValueError("Input too short for three valid Conv5/MaxPool2 blocks")
            layers.extend((nn.Conv1d(input_channels, outputs, 5, bias=False), nn.BatchNorm1d(outputs),
                           nn.ReLU(), nn.MaxPool1d(2)))
            self.pointwise.append(nn.Sequential(nn.Conv1d(input_channels, outputs, 1, bias=False),
                                                nn.BatchNorm1d(outputs)))
            input_channels = outputs
        self.model = nn.Sequential(*layers)
        self.fc1 = nn.Linear(channels[-1] * (1 if global_average else width), hidden)
        self.fc2 = nn.Linear(hidden, classes)
        self.dropout = nn.Dropout(0.4)

    def forward(self, values):
        for layer, pointwise in enumerate(self.pointwise):
            i = 4 * layer
            # Match the center of a valid width-5 window. Crop before the branch BN.
            short = pointwise(values[..., 2:-2])
            main = self.model[i + 1](self.model[i](values))
            values = self.model[i + 3](self.model[i + 2](main + short))
        if self.global_average:
            values = values.mean(dim=-1)
        return self.fc2(self.dropout(self.fc1(values.flatten(1))))

    def checkpoint(self):
        return {"state_dict": self.state_dict(), "metadata": {
            "schema": "cnn_voice_rep_v1", "input_length": self.input_length,
            "head_pooling": "global_avg" if self.global_average else "flatten",
            "bn_eps": [self.model[i].eps for i in (1, 5, 9)],
            "pointwise_bn_eps": [branch[1].eps for branch in self.pointwise]}}


def _fold_branch(state, conv, bn, weight, epsilon):
    if (isinstance(epsilon, bool) or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon) or not 0 < np.float32(epsilon) <= np.finfo(np.float32).max):
        raise ConversionError(f"Invalid BatchNorm epsilon in {bn}")
    channels = weight.shape[0]
    bias = (tensor_array(state, conv + ".bias", (channels,)) if conv + ".bias" in state
            else np.zeros(channels, np.float32))
    gamma, beta, mean, var = (tensor_array(state, bn + "." + key, (channels,))
                              for key in ("weight", "bias", "running_mean", "running_var"))
    if np.any(var < 0):
        raise ConversionError(f"Negative BatchNorm variance in {bn}")
    return fold_batch_norm(weight, bias, gamma, beta, mean, var, np.float32(epsilon))


def fold_rep_checkpoint(state, metadata):
    """Produce a regular deployable state dict without modifying source tensors."""
    pool = metadata.get("head_pooling", "flatten")
    if pool not in ("flatten", "global_avg"):
        raise ConversionError("cnn_voice_rep_v1 head_pooling must be flatten or global_avg")
    eps = metadata.get("bn_eps", [1e-5] * 3)
    short_eps = metadata.get("pointwise_bn_eps", [1e-5] * 3)
    if any(not isinstance(group, (list, tuple)) or len(group) != 3 for group in (eps, short_eps)):
        raise ConversionError("Each branch must specify three BatchNorm epsilons")
    main = {k: v for k, v in state.items() if not k.startswith("pointwise.")}
    required, optional = [], []
    for layer, index in enumerate((0, 4, 8)):
        conv, bn = f"model.{index}", f"model.{index + 1}"
        short, norm = f"pointwise.{layer}.0", f"pointwise.{layer}.1"
        required += [short + ".weight"] + [norm + "." + k for k in ("weight", "bias", "running_mean", "running_var")]
        optional += [short + ".bias", norm + ".num_batches_tracked"]
        weight = tensor_array(state, conv + ".weight")
        if weight.ndim != 3 or weight.shape[2] != 5:
            raise ConversionError("cnn_voice_rep_v1 requires a width-5 main branch")
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                folded, bias = _fold_branch(state, conv, bn, weight, eps[layer])
                pointwise = tensor_array(state, short + ".weight", (*weight.shape[:2], 1))
                taps, short_bias = _fold_branch(state, short, norm, pointwise, short_eps[layer])
                folded[:, :, 2] += taps[:, :, 0]
                bias += short_bias
        except (FloatingPointError, OverflowError) as error:
            raise ConversionError(f"Nonrepresentable folded parameters in block {layer}") from error
        main[conv + ".weight"] = torch.from_numpy(folded)
        main[conv + ".bias"] = torch.from_numpy(bias)
        # Exactly identity in eval: gamma=1 and sqrt(running_var + epsilon)=1.
        for key in ("weight", "bias", "running_mean", "running_var"):
            main[bn + "." + key] = torch.full((weight.shape[0],), float(key == "weight"), dtype=torch.float32)
    require_keys({k: v for k, v in state.items() if k.startswith("pointwise.")}, required, optional)
    trainable_count = sum(tensor.numel() for key, tensor in state.items()
                          if key.endswith((".weight", ".bias")))
    return main, {**metadata, "schema": "cnn_voice_gap_v1" if pool == "global_avg" else "cnn_voice_v1",
                  "bn_eps": [1.0] * 3, "source_schema": "cnn_voice_rep_v1",
                  "source_training_parameters": trainable_count}
