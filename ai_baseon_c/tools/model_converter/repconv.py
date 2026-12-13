"""Train parallel temporal 5-tap and 1-tap branches, then fold them for inference."""

import numpy as np
import torch
from torch import nn

from .cnn_features import apply_eca, feature_options, validate_feature_values
from .model_types import (CNN_FEATURE_SCHEMAS, ConversionError, fold_cnn_branch, positive_dimension, require_keys,
                     store_folded_branch, tensor_array)


class RepVoiceCNN(nn.Module):
    """Train parallel convolution branches and optional identity/channel attention features."""

    def __init__(self, input_channels, input_length, channels, hidden, classes, *, global_average=False,
                 residual_blocks=(False, False, False), eca_kernel_size=0):
        super().__init__()
        if len(channels) != 3:
            raise ValueError("Expected three convolution blocks")
        self.input_length = positive_dimension(input_length, "input_length", 0x7fffffff)
        self.global_average = global_average
        self.residual_blocks, kernel = validate_feature_values(residual_blocks, eca_kernel_size)
        self.pointwise = nn.ModuleList()
        layers = []
        width = self.input_length
        for block, outputs in enumerate(channels):
            if self.residual_blocks[block] and input_channels != outputs:
                raise ValueError(f"Residual block {block} requires equal input and output channels")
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
        self.eca = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False) if kernel else None

    def forward(self, values):
        for layer, pointwise in enumerate(self.pointwise):
            i = 4 * layer
            # Match the center of a valid width-5 window. Crop before the branch BN.
            center = values[..., 2:-2]
            short = pointwise(center)
            main = self.model[i + 1](self.model[i](values))
            total = main + short
            if self.residual_blocks[layer]:
                total = total + center
            values = self.model[i + 3](self.model[i + 2](total))
        if self.eca is not None:
            values = apply_eca(values, self.eca.weight)
        if self.global_average:
            values = values.mean(dim=-1)
        return self.fc2(self.dropout(self.fc1(values.flatten(1))))

    def checkpoint(self):
        metadata = {
            "schema": "cnn_voice_rep_v1", "input_length": self.input_length,
            "head_pooling": "global_avg" if self.global_average else "flatten",
            "bn_eps": [self.model[i].eps for i in (1, 5, 9)],
            "pointwise_bn_eps": [branch[1].eps for branch in self.pointwise]}
        if self.eca is not None or any(self.residual_blocks):
            metadata.update(schema="cnn_voice_rep_features_v1", residual_blocks=list(self.residual_blocks),
                            eca_kernel_size=self.eca.kernel_size[0] if self.eca is not None else 0)
        return {"state_dict": self.state_dict(), "metadata": metadata}


def fold_rep_checkpoint(state, metadata):
    """Produce a regular deployable state dict without modifying source tensors."""
    source_schema = metadata["schema"]
    has_features = source_schema in CNN_FEATURE_SCHEMAS
    residuals = (False, False, False)
    if has_features:
        residuals, _ = feature_options(metadata, folded=False)
    pool = metadata.get("head_pooling", None if has_features else "flatten")
    if pool not in ("flatten", "global_avg"):
        raise ConversionError(f"{source_schema} head_pooling must be flatten or global_avg")
    eps = metadata.get("bn_eps", [1e-5] * 3)
    short_eps = metadata.get("pointwise_bn_eps", [1e-5] * 3)
    if any(not isinstance(group, (list, tuple)) or len(group) != 3 for group in (eps, short_eps)):
        raise ConversionError("Each branch must specify three BatchNorm epsilons")
    if any(isinstance(e, bool) or not isinstance(e, (int, float)) for group in (eps, short_eps) for e in group):
        raise ConversionError("Invalid BatchNorm epsilon in convolution branch")
    main = {k: v for k, v in state.items() if not k.startswith("pointwise.")}
    required, optional = [], []
    for layer, index in enumerate((0, 4, 8)):
        conv, bn = f"model.{index}", f"model.{index + 1}"
        short, norm = f"pointwise.{layer}.0", f"pointwise.{layer}.1"
        required += [short + ".weight"] + [norm + "." + k for k in ("weight", "bias", "running_mean", "running_var")]
        optional += [short + ".bias", norm + ".num_batches_tracked"]
        weight = tensor_array(state, conv + ".weight")
        if weight.ndim != 3 or weight.shape[2] != 5:
            raise ConversionError(f"{source_schema} requires a width-5 main branch")
        if residuals[layer] and weight.shape[0] != weight.shape[1]:
            raise ConversionError(f"Residual block {layer} requires equal input and output channels")
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                folded, bias = fold_cnn_branch(state, conv, bn, weight, eps[layer])
                pointwise = tensor_array(state, short + ".weight", (*weight.shape[:2], 1))
                taps, short_bias = fold_cnn_branch(state, short, norm, pointwise, short_eps[layer])
                folded[:, :, 2] += taps[:, :, 0]
                if residuals[layer]:
                    diagonal = np.arange(weight.shape[0])
                    folded[diagonal, diagonal, 2] += 1.0
                bias += short_bias
        except (FloatingPointError, OverflowError) as error:
            raise ConversionError(f"Nonrepresentable folded parameters in block {layer}") from error
        store_folded_branch(main, conv, bn, folded, bias)
    require_keys({k: v for k, v in state.items() if k.startswith("pointwise.")}, required, optional)
    trainable_count = sum(tensor.numel() for key, tensor in state.items()
                          if key.endswith((".weight", ".bias")) and isinstance(tensor, torch.Tensor))
    options = dict(metadata, schema="cnn_voice_gap_v1" if pool == "global_avg" else "cnn_voice_v1",
                   bn_eps=[1.0] * 3, source_schema=source_schema, source_training_parameters=trainable_count)
    if has_features:
        options["folded_residual_blocks"] = options.pop("residual_blocks")
    return main, options
