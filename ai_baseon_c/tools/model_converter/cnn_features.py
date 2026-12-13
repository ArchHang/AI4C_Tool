"""Three-block temporal CNN with optional aligned residuals and channel attention."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model_types import (ConversionError, fold_cnn_branch, positive_dimension, store_folded_branch,
                     tensor_array)


def validate_feature_values(blocks, kernel):
    if (not isinstance(blocks, (list, tuple)) or len(blocks) != 3
            or any(type(flag) is not bool for flag in blocks)):
        raise ConversionError("residual_blocks must contain three booleans")
    if type(kernel) is not int or kernel not in (0, 1, 3, 5, 7, 9):
        raise ConversionError("eca_kernel_size must be 0 (disabled) or one of 1, 3, 5, 7, 9")
    return tuple(blocks), kernel


def feature_options(metadata, *, folded):
    """Distinguish original residual additions from their already-folded provenance."""
    if folded:
        if "residual_blocks" in metadata:
            raise ConversionError("Folded CNN checkpoint still declares active training residual_blocks")
        biases = metadata.get("source_conv_bias")
        if "source_conv_bias" in metadata and (not isinstance(biases, (list, tuple)) or
                len(biases) != 3 or any(type(flag) is not bool for flag in biases)):
            raise ConversionError("source_conv_bias must contain three booleans")
        block_key = "folded_residual_blocks"
    else:
        if "folded_residual_blocks" in metadata or "source_schema" in metadata:
            raise ConversionError("Training CNN contains conflicting folded graph metadata")
        block_key = "residual_blocks"
    return validate_feature_values(metadata.get(block_key), metadata.get("eca_kernel_size"))


def apply_eca(features, weight):
    """Apply ECA to [batch, channels, time] by filtering the channel descriptors."""
    means = features.mean(dim=-1).unsqueeze(1)
    scores = F.conv1d(means, weight, padding=weight.shape[-1] // 2)
    return features * scores.sigmoid().transpose(1, 2)


class FeatureVoiceCNN(nn.Module):
    """Train a supported residual/ECA Conv1d classifier and save its graph metadata."""

    def __init__(self, input_channels, input_length, channels, hidden_size, num_classes, *,
                 residual_blocks=(False, False, False), eca_kernel_size=0, global_average=False):
        super().__init__()
        self.residual_blocks, kernel = validate_feature_values(residual_blocks, eca_kernel_size)
        if type(global_average) is not bool:
            raise ValueError("global_average must be a boolean")
        self.global_average = global_average
        self.input_length = positive_dimension(input_length, "input_length", 0x7fffffff)
        inputs = positive_dimension(input_channels, "input_channels")
        if not isinstance(channels, (tuple, list)) or len(channels) != 3:
            raise ValueError("channels must specify three convolution output widths")
        layers = []
        width = self.input_length
        for block, channel_count in enumerate(channels):
            outputs = positive_dimension(channel_count, "conv output channels")
            if self.residual_blocks[block] and inputs != outputs:
                raise ValueError(f"Residual block {block} requires equal input and output channels")
            width = (width - 4) // 2
            if width < 1:
                raise ValueError("Input too short for three valid Conv5/MaxPool2 blocks")
            layers.extend((nn.Conv1d(inputs, outputs, 5, bias=False), nn.BatchNorm1d(outputs),
                           nn.ReLU(), nn.MaxPool1d(2)))
            inputs = outputs
        # Distinct keys keep residual weights distinguishable from single-branch convolutions.
        self.features = nn.Sequential(*layers)
        self.eca = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False) if kernel else None
        hidden = positive_dimension(hidden_size, "hidden_size")
        classes = positive_dimension(num_classes, "num_classes")
        self.fc1 = nn.Linear(inputs * (1 if global_average else width), hidden)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(hidden, classes)

    def forward(self, values):
        for block, residual in enumerate(self.residual_blocks):
            i = 4 * block
            main = self.features[i + 1](self.features[i](values))
            if residual:
                main = main + values[..., 2:-2]
            values = self.features[i + 3](self.features[i + 2](main))
        if self.eca is not None:
            values = apply_eca(values, self.eca.weight)
        if self.global_average:
            values = values.mean(dim=-1)
        return self.fc2(self.dropout(self.fc1(values.flatten(1))))

    def checkpoint(self):
        return {"state_dict": self.state_dict(), "metadata": {
            "schema": "cnn_voice_features_v1", "input_length": self.input_length,
            "head_pooling": "global_avg" if self.global_average else "flatten",
            "residual_blocks": list(self.residual_blocks),
            "eca_kernel_size": self.eca.kernel_size[0] if self.eca is not None else 0,
            "bn_eps": [self.features[i].eps for i in (1, 5, 9)]}}


def fold_feature_checkpoint(state, metadata):
    """Fold aligned identity shortcuts once, preserving the live attention weights."""
    blocks, kernel = feature_options(metadata, folded=False)
    pool = metadata.get("head_pooling")
    if pool not in ("flatten", "global_avg"):
        raise ConversionError("cnn_voice_features_v1 requires flatten or global_avg head_pooling")
    epsilons = metadata.get("bn_eps", [1e-5] * 3)
    if not isinstance(epsilons, (list, tuple)) or len(epsilons) != 3:
        raise ConversionError("bn_eps must contain three BatchNorm epsilons")
    epsilons = list(epsilons)
    if any(key.startswith("model.") for key in state):
        raise ConversionError("cnn_voice_features_v1 requires original features.* convolution tensors")
    regular = {("model." + key[len("features."):] if key.startswith("features.") else key): value
               for key, value in state.items()}
    for block, residual in enumerate(blocks):
        if not residual:
            continue
        conv, bn = f"model.{4 * block}", f"model.{4 * block + 1}"
        weight = tensor_array(regular, conv + ".weight")
        if weight.ndim != 3 or weight.shape[0] != weight.shape[1] or weight.shape[2] != 5:
            raise ConversionError(f"Residual block {block} requires a 5-tap kernel with equal input and output channels")
        folded, bias = fold_cnn_branch(regular, conv, bn, weight, epsilons[block])
        diagonal = np.arange(weight.shape[0])
        folded[diagonal, diagonal, 2] += 1.0
        store_folded_branch(regular, conv, bn, folded, bias)
        epsilons[block] = 1.0
    options = dict(metadata)
    del options["residual_blocks"]
    trainable_count = sum(tensor.numel() for key, tensor in state.items()
                          if key.endswith((".weight", ".bias")) and isinstance(tensor, torch.Tensor))
    options.update(schema="cnn_voice_gap_v1" if pool == "global_avg" else "cnn_voice_v1",
                   bn_eps=epsilons, source_schema="cnn_voice_features_v1",
                   source_training_parameters=trainable_count,
                   source_conv_bias=[f"features.{i}.bias" in state for i in (0, 4, 8)],
                   folded_residual_blocks=list(blocks), eca_kernel_size=kernel)
    return regular, options
