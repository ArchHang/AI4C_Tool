"""Small, repeatable graphs for measuring the generated H743 entry points.

Each name describes the complete timed graph. Comparisons of depthwise policies
share weights and input values. The view and identity graphs expose the cost of
input validation, copies and output handling even when no MACs are required.
"""

from collections.abc import Iterator

import torch
from torch import nn


_Case = tuple[str, nn.Module, torch.Tensor, dict[str, bool]]


class _Absolute(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.abs()


class _Broadcast(nn.Module):
    """Apply a frozen, nonuniform coefficient per channel."""

    def __init__(self, multiply: bool):
        super().__init__()
        self.multiply = multiply
        vector = torch.linspace(-0.7, 1.1, 8).view(1, 8, 1, 1)
        self.register_buffer("vector", vector)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.vector if self.multiply else x + self.vector


class _Add(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + x


class _Multiply(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class _Permute(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 3, 1)


class _Reshape(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(1, 8, 64)


class _Concat(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x], dim=1)


class _Branches(nn.Module):
    """Share input codes between two projections with independent weights."""

    def __init__(self):
        super().__init__()
        self.left = nn.Linear(128, 8)
        self.right = nn.Linear(128, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.left(x) + self.right(x)


class _Sequence(nn.Module):
    """Select one tensor from the recurrent layer's tuple for graph export."""

    def __init__(self, layer: nn.Module, last: bool = False):
        super().__init__()
        self.layer = layer
        self.last = last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = self.layer(x)[0]
        return sequence[:, -1] if self.last else sequence


def _norm() -> nn.BatchNorm2d:
    # Avoid an identity affine transform in the BatchNorm and fusion cases.
    layer = nn.BatchNorm2d(8)
    layer.running_mean.uniform_(-0.2, 0.2)
    layer.running_var.uniform_(0.5, 1.5)
    return layer


def _spatial(image: torch.Tensor) -> Iterator[_Case]:
    signal = image.view(1, 8, 64)
    yield "conv1d", nn.Conv1d(8, 8, 3, padding=1), signal, {}
    yield "conv2d", nn.Conv2d(8, 8, 3, padding=1), image, {}
    grouped = nn.Conv2d(8, 8, 3, padding=1, groups=2)
    yield "group2d", grouped, image, {}
    stride = nn.Conv2d(8, 8, (3, 2), stride=2, padding=(2, 1), dilation=(2, 1))
    yield "dilated_stride2", stride, image, {}
    yield "pointwise", nn.Conv2d(8, 8, 1), image, {}
    yield "pointwise_tail", nn.Conv2d(7, 9, 1), torch.randn(1, 7, 5, 9), {}
    yield "pointwise_se", nn.Conv2d(64, 16, 1), torch.randn(1, 64, 1, 1), {}
    yield "batch_norm", _norm(), image, {}
    narrow = nn.Sequential(nn.Conv2d(8, 8, 1), _norm(), nn.ReLU6())
    yield "pointwise_bn_relu6", narrow, image, {}
    wide = nn.Sequential(nn.Conv2d(16, 8, 1), _norm(), nn.Hardswish())
    yield "wide_bn_hswish", wide, torch.randn(1, 16, 8, 8), {}

    # Exercise multiplier two, uneven channel ranges and one zero channel.
    gains = torch.tensor([1, 0.25, 0.125, 0.01, 0, 0.001, 0.5, 2])
    uneven = image * gains.view(1, 8, 1, 1)
    per_channel = {"depthwise_per_channel": True}
    per_tensor = {"depthwise_per_channel": False}
    depth1d = nn.Conv1d(8, 16, 3, padding=1, groups=8)
    yield "depth1d_x2", depth1d, uneven.view(1, 8, 64), per_tensor
    yield "depth1d_x2_pc", depth1d, uneven.view(1, 8, 64), per_channel
    depth = nn.Conv2d(8, 8, 3, padding=1, groups=8)
    yield "depthwise", depth, image, per_tensor
    yield "depthwise_pc", depth, image, per_channel
    pair = nn.Sequential(depth, nn.Conv2d(8, 8, 1))
    yield "depth_point", pair, uneven, per_tensor
    yield "depth_point_pc", pair, uneven, per_channel
    yield "depth_point_mixed", pair, uneven, {"fp32_depthwise": True}

    for name, pool in (
        ("maxpool1d", nn.MaxPool1d(2)),
        ("avgpool1d", nn.AvgPool1d(2)),
        ("adaptive1d", nn.AdaptiveAvgPool1d(7)),
    ):
        yield name, pool, signal, {}
    for name, pool in (
        ("maxpool2d", nn.MaxPool2d(2)),
        ("avgpool2d", nn.AvgPool2d(2)),
        ("adaptive2d", nn.AdaptiveAvgPool2d((3, 3))),
        ("global_avg", nn.AdaptiveAvgPool2d(1)),
    ):
        yield name, pool, image, {}


def _elementwise(image: torch.Tensor) -> Iterator[_Case]:
    for name, model in (
        ("identity", nn.Identity()),
        ("flatten", nn.Flatten()),
        ("reshape", _Reshape()),
        ("permute", _Permute()),
        ("concat", _Concat()),
        ("add", _Add()),
        ("mul", _Multiply()),
        ("broadcast_add", _Broadcast(False)),
        ("broadcast_mul", _Broadcast(True)),
        ("relu", nn.ReLU()),
        ("relu6", nn.ReLU6()),
        ("leaky_relu", nn.LeakyReLU(0.125)),
        ("abs", _Absolute()),
        ("sigmoid", nn.Sigmoid()),
        ("tanh", nn.Tanh()),
        ("hardsigmoid", nn.Hardsigmoid()),
        ("hardswish", nn.Hardswish()),
        ("silu", nn.SiLU()),
        ("gelu", nn.GELU()),
        ("gelu_tanh", nn.GELU(approximate="tanh")),
        ("softplus", nn.Softplus()),
    ):
        yield name, model, image, {}
    # The INT8 implementation switches from per-value to table lookup at 64.
    yield "silu_short", nn.SiLU(), image.reshape(1, -1)[:, :63], {}


def _dense_and_recurrent() -> Iterator[_Case]:
    vector = torch.randn(1, 128)
    yield "linear", nn.Linear(128, 16), vector, {}
    yield "linear_pair_add", _Branches(), vector, {}
    signal = torch.randn(1, 13, 7)
    for name, layer in (
        ("rnn_tanh", nn.RNN(7, 9, batch_first=True)),
        ("rnn_relu", nn.RNN(7, 9, nonlinearity="relu", batch_first=True)),
        ("lstm", nn.LSTM(7, 9, batch_first=True)),
    ):
        yield name, _Sequence(layer), signal, {}
    for name, cell in (
        ("rnn_bidir2_last", nn.RNN),
        ("lstm_bidir2_last", nn.LSTM),
    ):
        layer = cell(7, 5, num_layers=2, bidirectional=True, batch_first=True)
        yield name, _Sequence(layer, last=True), signal, {}


def cases() -> Iterator[_Case]:
    """Yield (name, eval module, one FP32 sample, converter keyword options).

    Model weights and samples are constructed before yielding. The caller's
    CPU RNG is restored even if the caller only consumes part of the suite.
    """
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(743)
        image = torch.randn(1, 8, 8, 8) * 3
        fixtures = [
            *_spatial(image),
            *_elementwise(image),
            *_dense_and_recurrent(),
        ]
    for name, model, sample, options in fixtures:
        yield name, model.eval(), sample.clone(), options.copy()
