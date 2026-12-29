"""Cross-check integer graph kernels against scalar C, including their linked instructions."""

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import torch
from torch import nn

import arm_targets
import m_targets
from model_cases import _read_transcript, host_reference, write_inputs
from qemu_tools import run_command

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from model_converter import convert_checkpoint, save_graph_checkpoint


# The harness checks a float input and a byte input. For an integer-only export
# both use the same quantized model. Dual exports execute the actual FP32 graph.
ENTRY = ("-Dai_model_run_fp32=ai_model_run_quantized",)
DUAL = ("both", "resize-tables", "quad-dual", "stride-dual", "output-dual")
QUAD_CASES = ("quad-dual", "quad-i16", "stride-dual", "stride-i16", "output-dual")
INT16_CASES = ("linear-tail-i16", "wide", "quad-i16", "stride-i16")
SHORT_ROWS = ("rnn-short", "gru-short", "lstm-short", "gru-float")
RECURRENT = ("rnn", "lstm", "rnn-fixed", "lstm-fixed", "gru-tail", *SHORT_ROWS)
EIGHT_COLUMNS = ("rows-pool", "rows-depthwise", "rows-odd")
FIVE_CASES = ("five-mixed", "five-eight", "five-pool", "five-short")
STATIC_NEON = ("linear-panel", "affine-window", "image-patch", "depth-patch", "input-patch")
VECTOR_CASES = ("rows-wide", "point-join", "linear-four", "activations", "dynamic-patch",
                "dynamic-quad",
                *STATIC_NEON, *FIVE_CASES)
M4_DYNAMIC = ("unpooled", "projection", "signed")
TARGETS = ("m3", "m4", "m4-soft", "m7", "m55", "m33-on-m55", "f407-no-dsp", "virt-a7", "zynq-a9",
           "zynqmp-a53", "versal-a72", "a35-on-a53", "a64-dot", "m4-forced",
           "m4-size", "a53-size", "a53-scalar", "a64-no-dot")
CASES = ("spatial", "dynamic", "static", "wide", "linear-tail-i16", "point-post", *RECURRENT, "tails", "both", "packed",
         "separable", "partial", "chain", "resize", "resize-static", "resize-tables",
         "adaptive", "reconstruct", "auto-ram", "planes-static", "tile-static", "norm-select",
         "panel-static", "strip-static", "pool-dynamic", "pool-mixed", "narrow",
         "narrow-static", *M4_DYNAMIC, *EIGHT_COLUMNS, *VECTOR_CASES, *QUAD_CASES)
M_VARIANTS = {
    "m4": ("-DNN_GRAPH_M_CORE=4",),
    "m4-soft": ("-DNN_GRAPH_M_CORE=4", "-mno-unaligned-access"),
    # -mcpu sets the instruction set, but no CMSIS header supplies the core ID here.
    "m4-forced": ("-DNN_GRAPH_M_CORE=4", "-DNN_GRAPH_USE_WINDOW=1", "-DNN_GRAPH_DUAL_ROW=0"),
    "m4-size": ("-Os",),
    # AN547 executes the M33 instruction subset. It does not emulate an M33 pipeline.
    "m33-on-m55": ("-mcpu=cortex-m33",),
}
A_VARIANTS = {
    "a35-on-a53": ("-mcpu=cortex-a35",),
    "a64-dot": (),
    "a64-no-dot": ("-DNN_GRAPH_USE_DOTPROD=0", "-fno-tree-vectorize"),
    "a53-size": ("-Os",),
    "a53-scalar": ("-DNN_GRAPH_USE_NEON=0", "-fno-tree-vectorize"),
}


def entry_flags(case):
    """Keep the host oracle, portable target and optimized target on the same gates."""
    if case in DUAL:
        return ()
    if case in RECURRENT and case.endswith("-fixed"):
        return (*ENTRY, "-DNN_GRAPH_FIXED_GATES=1")
    return ENTRY


class Sequence(nn.Module):
    """Exercise both long rows with tails and short stacked projections."""

    def __init__(self, kind, inputs=35, hidden=17, layers=1):
        super().__init__()
        self.core = kind(inputs, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 5)

    def forward(self, values):
        out, _ = self.core(values)
        return self.head(out[:, -1, :])


class DynamicPatch(nn.Module):
    """Cover both strides, both kernel sizes, seven columns and odd channel pairs."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 19, 3, 2, 1), nn.Hardswish(),
            nn.Conv2d(19, 19, 5, 2, 2, groups=19), nn.ReLU(),
            nn.Conv2d(19, 73, 1), nn.Hardswish(),
            nn.Conv2d(73, 73, 3, padding=1, groups=73), nn.Hardswish(),
        )
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(73, 73, 1), nn.Hardsigmoid())
        self.head = nn.Sequential(nn.Conv2d(73, 11, 1), nn.AdaptiveAvgPool2d(1),
                                  nn.Flatten(), nn.Linear(11, 7))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        return self.head(features * self.gate(features))


class DynamicQuad(nn.Module):
    """Exercise private steps, non-multiple tails, a shared projection and a residual."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU())
        self.project = nn.Sequential(
            nn.Conv2d(16, 21, 1), nn.Hardswish(),
            nn.Conv2d(21, 21, 3, 1, 1, groups=21), nn.ReLU(),
            nn.Conv2d(21, 64, 1), nn.ReLU(), nn.Conv2d(64, 32, 1), nn.ReLU(),
            nn.Conv2d(32, 16, 1),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 7))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        skip = self.stem(inputs)
        return self.head(self.project(skip) + skip)


class SpatialJoin(nn.Module):
    """Exercise signed SiLU, an in-place add, odd tails and a broadcast product."""

    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(3, 7, 1)
        self.second = nn.Conv2d(7, 7, 1)
        self.activation = nn.SiLU()
        self.local = nn.AvgPool2d(2)
        self.mean = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(7 * 2 * 5, 5)

    def forward(self, x):
        value = self.activation(self.first(x))
        residual = value + torch.relu(self.second(value))
        scaled = self.mean(residual) * residual
        return self.head(self.local(scaled).flatten(1))


class SignedGates(nn.Module):
    """Use a complete Hardswish table and an odd absolute-value tail."""

    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(3, 9, 1)
        self.activation = nn.Hardswish()
        # A full projection vector is needed even under -Os. The last byte is a tail.
        self.second = nn.Conv2d(9, 17, 1)
        self.mean = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(17, 5)

    def forward(self, x):
        hidden = self.activation(self.first(x))
        return self.head(self.mean(torch.abs(self.second(hidden))).flatten(1))


class NormalizedGate(nn.Module):
    """Input-dependent reductions and both sides of a scalar threshold."""

    def __init__(self):
        super().__init__()
        self.groups = nn.GroupNorm(2, 4)
        self.layer = nn.LayerNorm((3, 7))
        self.head = nn.Linear(84, 5)

    def forward(self, x):
        value = torch.where(x >= 0.5, self.layer(x), self.groups(x))
        return self.head(value.flatten(1))


class PointwiseResidual(nn.Module):
    """Cover partial input panels, output tails, a LUT and an in-graph skip."""

    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(36, 36, 1)
        self.projection = nn.Conv2d(36, 36, 1)
        self.tail = nn.Conv2d(36, 19, 1)
        self.head = nn.Linear(19, 7)

    def forward(self, x):
        skip = torch.relu(self.first(x))
        mixed = self.projection(skip) + skip
        features = torch.nn.functional.hardswish(self.tail(mixed))
        return self.head(nn.functional.adaptive_avg_pool2d(features, 1).flatten(1))


def fixture(case):
    """Build one graph covering spatial windows or a recurrent projection."""
    if case in ("stride-dual", "stride-i16"):
        return nn.Sequential(
            nn.Conv2d(3, 5, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(5, 5, 5, stride=2, padding=2, groups=5), nn.ReLU(),
            nn.Conv2d(5, 7, 1), nn.ReLU(), nn.Flatten(), nn.Linear(126, 5),
        ), (1, 3, 9, 21)
    if case == "output-dual":
        # Direct FP32 output from integer accumulation, one logit, odd-width tail.
        return nn.Sequential(
            nn.Conv2d(4, 6, 5, padding=2, groups=2), nn.ReLU(),
            nn.Conv2d(6, 1, 5, padding=2), nn.Flatten(), nn.Linear(55, 1),
        ), (1, 4, 5, 11)
    if case in QUAD_CASES:
        return nn.Sequential(
            nn.Conv2d(3, 6, 5, padding=2), nn.ReLU(),
            nn.Conv2d(6, 6, 3, groups=6, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 6, 5, padding=2, groups=2), nn.ReLU(),
            nn.Flatten(), nn.Linear(72, 5),
        ), (1, 3, 7, 8)
    if case == "five-mixed":
        return nn.Sequential(
            nn.Conv2d(4, 6, 5, padding=2, groups=2), nn.ReLU(),
            nn.Conv2d(6, 6, 5, stride=2, padding=2, groups=6), nn.ReLU(),
            nn.Conv2d(6, 6, 3, padding=1), nn.ReLU(), nn.Conv2d(6, 4, 1),
            nn.ReLU(), nn.Flatten(), nn.Linear(4 * 4 * 11, 5),
        ), (1, 4, 7, 21)
    if case == "five-eight":
        return nn.Sequential(
            nn.Conv2d(1, 4, 5, padding=2), nn.ReLU(),
            nn.Conv2d(4, 4, 5, padding=2, groups=4), nn.ReLU(),
            nn.Conv2d(4, 4, 1), nn.ReLU(),
            nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(96, 5),
        ), (1, 1, 8, 8)
    if case == "five-pool":
        norm = nn.BatchNorm2d(6)
        with torch.no_grad():
            norm.weight[::2] = -1.25
        return nn.Sequential(
            nn.Conv2d(3, 6, 5, padding=2), norm, nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(72, 5),
        ), (1, 3, 7, 8)
    if case == "five-short":
        return nn.Sequential(
            nn.Conv2d(3, 6, 5, padding=2, groups=3), nn.ReLU(),
            nn.Flatten(), nn.Linear(90, 5),
        ), (1, 3, 3, 5)
    if case == "rows-wide":
        return nn.Sequential(
            nn.Conv2d(4, 6, 3, padding=1, groups=2), nn.ReLU(),
            nn.Conv2d(6, 6, 3, padding=1, groups=6), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 3, 1), nn.ReLU(), nn.Flatten(), nn.Linear(54, 5),
        ), (1, 4, 5, 19)
    if case == "point-join":
        return SpatialJoin(), (1, 3, 5, 11)
    if case == "dynamic-patch":
        return DynamicPatch(), (1, 3, 33, 27)
    if case == "dynamic-quad":
        return DynamicQuad(), (1, 3, 13, 21)
    if case == "point-post":
        # Two groups, two full spatial tiles, one tail and both signs of BN scale.
        norm = nn.BatchNorm2d(16)
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(-4, 4, 16))
            norm.bias.copy_(torch.linspace(3, -3, 16))
        return nn.Sequential(
            nn.Conv2d(32, 16, 1, groups=2), norm, nn.Hardswish(),
            nn.Flatten(), nn.Linear(16 * 17, 5),
        ), (1, 32, 1, 17)
    if case == "activations":
        return SignedGates(), (1, 3, 5, 13)
    if case == "linear-tail-i16":
        # Two complete rows share input blocks. Each row has a final four-element block.
        return nn.Sequential(nn.Linear(100, 9), nn.ReLU(), nn.Linear(9, 5)), (1, 100)
    if case == "linear-four":
        return nn.Sequential(nn.Linear(80, 19), nn.ReLU(), nn.Linear(19, 5)), (1, 80)
    if case == "linear-panel":
        # Packed, unaligned, packed again. Exercise both INT8 and FP32 destinations.
        return nn.Sequential(
            nn.Linear(128, 79), nn.ReLU(), nn.Linear(79, 64, bias=False), nn.ReLU(),
            nn.Linear(64, 17),
        ), (1, 128)
    if case == "input-patch":
        # Four input channels give an even number of taps. Exercise the fixed-point writer.
        # The dense head also exercises the generic NEON dot path under -Os.
        return nn.Sequential(
            nn.Conv2d(4, 13, 3, 2, 1), nn.ReLU(), nn.Conv2d(13, 8, 1),
            nn.Flatten(), nn.Linear(8 * 8 * 10, 5),
        ), (1, 4, 16, 19)
    if case == "image-patch":
        # Horizontal tail and an odd filter count, followed by 5x5 halo reuse.
        return nn.Sequential(
            nn.Conv2d(3, 15, 3, 2, 1), nn.Hardswish(),
            nn.Conv2d(15, 15, 5, 1, 2, groups=15), nn.ReLU(),
            nn.Conv2d(15, 8, 1), nn.Flatten(), nn.Linear(8 * 9 * 11, 5),
        ), (1, 3, 17, 21)
    if case == "depth-patch":
        # Exactly seven valid columns after stride two. No full eight-lane write is safe.
        return nn.Sequential(
            nn.Conv2d(16, 16, 3, 2, 1, groups=16), nn.ReLU(),
            nn.Conv2d(16, 16, 5, 1, 2, groups=16), nn.ReLU(),
            nn.Conv2d(16, 8, 1), nn.Flatten(), nn.Linear(8 * 7 * 7, 5),
        ), (1, 16, 14, 13)
    if case == "affine-window":
        return nn.Sequential(
            nn.Conv2d(16, 16, 1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1, groups=16),
            nn.ReLU(), nn.Conv2d(16, 12, 1), nn.ReLU(), nn.Flatten(), nn.Linear(12 * 51, 5),
        ), (1, 16, 3, 17)
    if case in EIGHT_COLUMNS:
        # The odd case must keep single-plane pooling. The even cases exercise
        # paired 3x3 or 1x1 filters, with both signs of the BN multiplier.
        height, outputs = (7, 5) if case == "rows-odd" else (6, 6)
        layers = [nn.Conv2d(2, 5, 3, padding=1), nn.ReLU()]
        if case == "rows-depthwise":
            layers.extend((nn.Conv2d(5, 5, 3, padding=1, groups=5), nn.ReLU(),
                           nn.Conv2d(5, outputs, 1, bias=False)))
        else:
            layers.append(nn.Conv2d(5, outputs, 3, padding=1, bias=False))
        norm = nn.BatchNorm2d(outputs)
        with torch.no_grad():
            norm.weight[::2].fill_(-1.25)
        layers.extend((norm, nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                       nn.Linear(outputs * (height // 2) * 4, 5)))
        return nn.Sequential(*layers), (1, 2, height, 8)
    if case == "unpooled":
        return nn.Sequential(
            nn.Conv2d(2, 5, 3, padding=1), nn.ReLU(),
            nn.Conv2d(5, 7, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(7 * 4 * 8, 5),
        ), (1, 2, 4, 8)
    if case == "projection":
        return nn.Sequential(
            nn.Conv2d(1, 7, 3, padding=1), nn.ReLU(),
            nn.Conv2d(7, 7, 3, padding=1, groups=7), nn.ReLU(),
            nn.Conv2d(7, 9, 1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Flatten(), nn.Linear(9 * 4 * 4, 5),
        ), (1, 1, 8, 8)
    if case == "signed":
        # Negative accumulators are valid. A ReLU shortcut would lose them.
        return nn.Sequential(
            nn.Conv2d(1, 7, 3, padding=1), nn.Conv2d(7, 3, 1),
            nn.Flatten(), nn.Linear(3 * 8 * 8, 5),
        ), (1, 1, 8, 8)
    if case in ("narrow", "narrow-static"):
        # Both horizontal borders are in the same tile. Odd height leaves
        # one unpooled row. The classifier still exercises the dot backend.
        return nn.Sequential(
            nn.Conv2d(2, 5, 3, padding=1), nn.ReLU(),
            nn.Conv2d(5, 7, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Flatten(), nn.Linear(7 * 3 * 4, 5),
        ), (1, 2, 7, 8)
    if case == "norm-select":
        return NormalizedGate(), (1, 4, 3, 7)
    if case == "panel-static":
        return PointwiseResidual(), (1, 36, 5, 7)
    if case == "pool-mixed":
        # A pooled 3x3, padded 1x5 and packed 1x3 share the same arena.
        norm = nn.BatchNorm2d(8)
        with torch.no_grad():
            norm.weight[::2].fill_(-1.25)
            norm.weight[1] = 0
        return nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), norm, nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 8, (1, 5), padding=(0, 2), groups=2), nn.ReLU(),
            nn.Conv2d(8, 12, (1, 3)), nn.ReLU(), nn.Conv2d(12, 36, 1),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(36, 4),
        ), (1, 3, 9, 49)
    if case == "pool-dynamic":
        # A private byte copy keeps the packed group kernel and avoids replay.
        norm = nn.BatchNorm1d(8)
        with torch.no_grad():
            norm.weight[::2].fill_(-1.25)
            norm.weight[1] = 0
        return nn.Sequential(
            nn.Conv1d(1, 4, 3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(4, 8, 3, groups=2), norm, nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(8, 16, 3, groups=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 4, 1), nn.Flatten(), nn.Linear(44, 4),
        ), (1, 1, 103)
    if case == "strip-static":
        # Odd input channels per group, negative gain, odd pool tail and a lookup.
        norm = nn.BatchNorm1d(10)
        with torch.no_grad():
            norm.weight[::2].fill_(-1.25)
            norm.weight[1] = 0
        return nn.Sequential(
            nn.Conv1d(6, 10, 5, groups=2), norm, nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(10, 16, 3, groups=2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(16, 5),
        ), (1, 6, 75)
    if case in ("planes-static", "tile-static"):
        direct = case == "planes-static"
        return nn.Sequential(
            nn.Conv2d(3, 17, 3, 2 if direct else 1, 1), nn.BatchNorm2d(17),
            nn.Hardswish() if direct else nn.ReLU(),
            nn.Conv2d(17, 17, 3, 1 if direct else 2, 1, groups=17), nn.ReLU(),
            nn.Conv2d(17, 4, 1), nn.Flatten(), nn.Linear(252, 5),
        ), (1, 3, 13, 17)
    if case == "resize-tables":
        return nn.Sequential(
            nn.Conv2d(3, 9, 1), nn.Upsample(size=(6, 11), mode="nearest-exact"),
            nn.Conv2d(9, 6, 1), nn.Upsample(size=(8, 13), mode="bilinear", align_corners=True),
            nn.Conv2d(6, 4, 3, padding=1), nn.Flatten(), nn.Linear(416, 5),
        ), (1, 3, 3, 5)
    if case in ("resize", "resize-static"):
        return nn.Sequential(
            nn.Conv2d(3, 9, 1), nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(9, 5, 1), nn.Upsample(scale_factor=(1, 2), mode="nearest-exact"),
            nn.Conv2d(5, 7, 3, padding=1), nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(7, 5, 1), nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(), nn.Linear(40, 5),
        ), (1, 3, 3, 5)
    if case == "chain":
        # Mixed groups, two consecutive scale-vector handoffs and a 2x multiplier.
        return nn.Sequential(
            nn.Conv1d(4, 6, 5, stride=2, padding=2, groups=2), nn.ReLU6(),
            nn.Conv1d(6, 12, 3, padding=1, groups=6), nn.Hardswish(),
            nn.Conv1d(12, 12, 5, padding=2, groups=12), nn.ReLU(),
            nn.Conv1d(12, 12, 3, stride=2, padding=1, groups=12),
            nn.Conv1d(12, 3, 1), nn.Flatten(), nn.Linear(63, 5),
        ), (1, 4, 81)
    if case in ("separable", "partial"):
        # The second width is 21. With padding 2 the NEON 5-tap stride-2 tile
        # ends at the last valid byte, including on the final input plane.
        return nn.Sequential(
            nn.Conv2d(3, 7, 1), nn.Hardswish(),
            nn.Conv2d(7, 14, 3, stride=2, padding=1, groups=7), nn.ReLU6(),
            nn.Conv2d(14, 9, 1), nn.ReLU(),
            nn.Conv2d(9, 9, 5, stride=2, padding=2, groups=9),
            nn.Conv2d(9, 5, 1), nn.Flatten(), nn.Linear(165, 5),
        ), (1, 3, 9, 41)
    if case == "rnn-short":
        return Sequence(nn.RNN, inputs=8, hidden=16, layers=2), (1, 8, 8)
    if case == "gru-tail":
        # Keep the odd hidden width and also exercise a full 16-byte SDOT input tile.
        return Sequence(nn.GRU, inputs=19, hidden=13), (1, 7, 19)
    if case in ("gru-short", "gru-float"):
        return Sequence(nn.GRU, inputs=16, hidden=8), (1, 5, 16)
    if case == "lstm-short":
        return Sequence(nn.LSTM, inputs=8, hidden=8, layers=2), (1, 7, 8)
    if case in RECURRENT:
        return Sequence(nn.RNN if case.startswith("rnn") else nn.LSTM), (1, 4, 35)
    if case == "packed":
        return nn.Sequential(
            nn.Conv1d(3, 9, 5), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(9, 7, 5), nn.ReLU(), nn.Flatten(),
            nn.Linear(7 * 27, 5),
        ), (1, 3, 129)
    if case == "tails":
        return nn.Sequential(
            nn.Conv1d(3, 3, 2, groups=3), nn.ReLU(),
            nn.Conv1d(3, 5, 4), nn.ReLU(), nn.Conv1d(5, 5, 7, groups=5),
            nn.Conv1d(5, 7, 3, stride=2, padding=2, dilation=2),
            nn.Flatten(), nn.Linear(35, 5),
        ), (1, 3, 19)
    layers = [
        nn.Conv2d(6, 10, (3, 5), padding=(1, 2), groups=2), nn.ReLU(),
        nn.Conv2d(10, 10, 3, padding=1, groups=10), nn.ReLU(),
        nn.Conv2d(10, 7, 1), nn.ReLU(), nn.Flatten(),
        nn.Linear(7 * 3 * 19, 7), nn.ReLU(), nn.Linear(7, 5),
    ]
    return nn.Sequential(*layers), (1, 6, 3, 19)


def prepare(work, case, profile):
    """Export two independent input APIs and exercise all-zero, full-scale and mixed data."""
    torch.manual_seed(5831)
    rng = np.random.default_rng(5831)
    net, shape = fixture(case)
    path = work / f"{case}-{profile}"
    path.mkdir()
    file = save_graph_checkpoint(net.eval(), torch.rand(shape), path / "graph.pth")
    frames = rng.integers(256, size=(8, int(np.prod(shape))), dtype=np.uint8)
    frames[0].fill(0)
    frames[1].fill(255)
    frames[2, 0::2], frames[2, 1::2] = 0, 255
    # Prevent automatic linking from bypassing the direct FP32-output path.
    opts = {"optimize": "manual"} if case in ("output-dual", "point-post") else {}
    if case == "gru-float":
        opts["fixed_gates"] = False
    if case == "pool-dynamic":
        opts["ram_budget_bytes"] = 1060
    if case in ("resize", "resize-static"):
        opts["resize_policy"] = "compact"
    if case in ("partial", "chain"):
        from model_converter.budget import aligned_workspace
        from model_converter.graph_resources import graph_resources
        from model_studio.analysis import load_session

        _, layout = graph_resources(load_session(file).spec, "int8", q28=True,
                                    ram_budget_bytes=0)
        opts["ram_budget_bytes"] = aligned_workspace(layout["workspace_members"])
    if case == "tile-static":
        from model_converter import DeploymentOptions, plan_checkpoint

        probe = DeploymentOptions(activation_policy="static", q28=True, ram_budget_bytes=0)
        opts["ram_budget_bytes"] = plan_checkpoint(file, options=probe)["budget"]["context_bytes"]
    if case in ("static", "resize-static", "adaptive", "reconstruct", "planes-static",
                "tile-static", "panel-static", "strip-static", "narrow-static", *STATIC_NEON):
        calibration = rng.random((16, *shape[1:]), dtype=np.float32)
        np.save(path / "calibration.npy", calibration)
        opts.update(activation_policy="static", calibration_data=path / "calibration.npy")
    if case == "panel-static":
        opts.update(calibration_method="lp3")
    if case == "adaptive":
        opts.update(adaptive_q28=True, weight_scaling="refine", optimize="balanced")
    if case == "reconstruct":
        opts.update(calibration_method="reconstruct", optimize="balanced")
    if case == "auto-ram":
        opts.update(optimize="ram")
    folder = path / "bundle"
    precision = "both" if case in DUAL else ("int16" if case in INT16_CASES else "int8")
    report = convert_checkpoint(file, folder, runtime_target=profile, precision=precision,
                                q28=case in ("dynamic", "static", "packed", "separable",
                                             "partial", "chain", "resize", "resize-static",
                                             "resize-tables", "planes-static", "tile-static",
                                             "panel-static", "strip-static", "pool-dynamic",
                                             "pool-mixed", "narrow", "narrow-static",
                                             *M4_DYNAMIC, *EIGHT_COLUMNS, *VECTOR_CASES), **opts)
    if case in VECTOR_CASES and profile == "auto":
        required = {
            "five-mixed": ("#define GRAPH_FIVE_ONLY 0", "#define GRAPH_FIVE_STEP 0"),
            "five-eight": ("#define GRAPH_FIVE_ONLY 0", "#define GRAPH_NEON_STRIPS 1"),
            "five-pool": ("#define GRAPH_FIVE_POOL 1",),
            "five-short": ("#define GRAPH_FIVE_ONLY 1", "#define GRAPH_FIVE_GROUPS 1"),
            "rows-wide": ("#define GRAPH_NEON_STRIPS 1",),
            "point-join": ("#define GRAPH_Q28_POINTWISE 1", "#define GRAPH_Q28_SILU 1",
                           ", GRAPH_JOIN_ADD,", ", GRAPH_JOIN_MUL,", ", GRAPH_JOIN_MEAN,"),
            "linear-four": ("#define GRAPH_Q28_LINEAR 1",),
            "linear-panel": ("GRAPH_PANEL_END(72)", "GRAPH_PANEL_END(0)", "GRAPH_PANEL_END(16)"),
            "affine-window": ("#define GRAPH_Q28_POINTWISE 1", "graph_neon_write8("),
            "image-patch": ("#define GRAPH_NEON_PLANE_PATCH 1", "#define GRAPH_NEON_DEPTH_PATCH 1"),
            "depth-patch": ("#define GRAPH_NEON_DEPTH_PATCH 1",),
            "dynamic-quad": ("#define GRAPH_DYNAMIC_QUAD 1", "#define GRAPH_Q28_CHANNELS 1",
                             ", GRAPH_JOIN_ADD,"),
            "dynamic-patch": ("#define GRAPH_DYNAMIC_SPATIAL 1", "#define GRAPH_DYNAMIC_GATE 1",
                              "#define GRAPH_DYNAMIC_HSWISH 1", "#define GRAPH_DYNAMIC_POINTWISE 1"),
            "input-patch": ("#define GRAPH_NEON_INPUT_PATCH 1",),
            "activations": ("#define GRAPH_Q28_HARDSWISH 1", "#define GRAPH_Q28_ABS 1"),
        }
        source = (folder / "model.c").read_text(encoding="utf8")
        for marker in required[case]:
            if marker not in source:
                raise ValueError(f"{case} failed to generate {marker}")
    if case == "pool-mixed" and profile == "auto":
        switches = report["q28"]["kernel_candidates"]["layer_windows"]
        if not (switches[0]["pool3"] and switches[2]["packed"]):
            raise ValueError("Mixed fixture did not preserve pooling and packing")
    if case == "pool-dynamic":
        stats = report["q28"]["planning"]
        if stats["extra_macs"] or stats.get("pool_relocation", {}).get("bytes") != 192:
            raise ValueError("Missing dynamic pool relocation")
    if case == "strip-static":
        strips = report["q28"]["kernel_candidates"]["static_conv1d"]
        if len(strips["nodes"]) != 2 or strips["temporary_stack_arrays_bytes"] > 512:
            raise ValueError("Unexpected static Conv1d plan")
    if case == "panel-static":
        contract = report["q28"]["kernel_candidates"]["dsp_panel"]
        if len(contract["nodes"]) != 3 or report["activation_calibration"]["method"] != "lp3":
            raise ValueError("Missing pointwise panels or LP3 calibration")
    if case == "planes-static" and not report["q28"]["direct_plane_outputs"]:
        raise ValueError("Direct plane encoding was not selected")
    if case == "tile-static" and not report["q28"]["channel_tiles"]:
        raise ValueError("The static tile fixture did not select a tile")
    if case == "adaptive" and report["q28"]["affine_fraction_bits"] <= 28:
        raise ValueError("Adaptive fixture did not increase coefficient precision")
    if case == "reconstruct":
        calibration = report["activation_calibration"]
        if not any(r.get("changed_codes") for r in calibration["reconstruction"].values()):
            raise ValueError("Reconstruction fixture did not update any weight codes")
        if not calibration["affine_bounds"]["rounded_int32"]:
            raise ValueError("Reconstruction fixture missed the narrower rounding path")
    if case == "auto-ram" and not report.get("q28", {}).get("dynamic_buffers"):
        raise ValueError("Automatic fixture did not exercise dynamic Q28")
    if case == "resize-tables":
        nearest, linear = report["resize"].values()
        if (not nearest["integer_edge"] or linear["integer_edge"]
                or nearest["table_bytes"] != 68 or linear["table_bytes"] != 168):
            raise ValueError("Unexpected coordinate tables or interpolation precision")
    if case in ("resize", "resize-static"):
        paths = report["resize"].values()
        if ({item["strategy"] for item in paths} != {"pointwise_first", "fused_window", "materialize"}
                or not all(item["integer_edge"] for item in paths)):
            raise ValueError("The integer resize fixture fell back to another schedule")
    if case == "chain":
        q28 = report["q28"]
        if (len(q28["channel_links"]) != 3 or q28["channel_step_bytes"] != 96
                or len(q28["stride2_tile_candidates"]) != 1):
            raise ValueError("The chained depthwise schedule is incomplete")
    if case in ("separable", "partial"):
        layout = report["q28"]
        if len(layout["depthwise_tile_candidates"]) != 2 or len(layout["channel_links"]) != 2:
            raise ValueError("Expected two depthwise tiles with independent input steps")
        buffers = layout["dynamic_buffers"].values()
        if case == "partial" and not any(buf["mode"] == "partial" for buf in buffers):
            raise ValueError("Expected a partially retained output")
    if case == "packed" and profile == "auto":
        buffers = report["q28"]["dynamic_buffers"].values()
        if not any(buf.get("packed_capacity_bytes") for buf in buffers):
            raise ValueError("Packed fixture did not exercise the arena planner")
    write_inputs(folder, frames)
    reference_flags = () if case in DUAL else (*entry_flags(case), "-DNN_GRAPH_USE_Q28_TILES=0")
    return folder, host_reference(folder, extra_cflags=reference_flags)


def check_static_dispatch(case, name, compiler, flags, folder, directory):
    """Check selected calls before inlining can remove their symbols from the ELF."""
    if case in ("image-patch", "depth-patch", "input-patch"):
        macros = run_command([compiler, *flags, "-I", folder, "-I", folder / "runtime",
                              "-E", "-dM", folder / "model.c"], cwd=directory, timeout=60)
        a64 = name in ("zynqmp-a53", "a35-on-a53", "versal-a72", "a64-dot", "a64-no-dot")
        depth = "#define GRAPH_USE_DEPTH_PATCH 1" in macros.splitlines()
        plane = "#define GRAPH_USE_PLANE_PATCH 1" in macros.splitlines()
        fixed = "#define GRAPH_USE_INPUT_PATCH 1" in macros.splitlines()
        if (depth != (a64 and case != "input-patch")
                or plane != (a64 and case != "depth-patch")
                or fixed != (a64 and case == "input-patch")):
            raise ValueError(f"{name}/{case}: unexpected AArch64 patch selection")
        return {"depth_patch": depth, "plane_patch": plane, "input_patch": fixed}
    if case == "linear-panel":
        macros = run_command([compiler, *flags, "-I", folder, "-I", folder / "runtime",
                              "-E", "-dM", folder / "model.c"], cwd=directory, timeout=60)
        active = "#define GRAPH_NEON_PANEL8 1" in macros.splitlines()
        if active != (name in ("zynqmp-a53", "a35-on-a53", "versal-a72", "a64-no-dot")):
            raise ValueError(f"{name}: incorrect offline panel selection")
        return {"neon_panel8": active}
    if case == "linear-four" and name == "m7":
        macros = run_command([compiler, *flags, "-I", folder, "-I", folder / "runtime",
                              "-E", "-dM", folder / "model.c"], cwd=directory, timeout=60)
        if not {"#define GRAPH_M7_DENSE_PAIR 1", "#define NN_GRAPH_DUAL_ROW 1"} <= set(macros.splitlines()):
            raise ValueError("M7 did not select the bounded two-row projection")
        return {"m7_dense_pair": True}
    if case in (*FIVE_CASES, "output-dual"):
        macros = run_command([compiler, *flags, "-I", folder, "-I", folder / "runtime",
                              "-E", "-dM", folder / "model.c"], cwd=directory, timeout=60)
        a64 = name in ("zynqmp-a53", "a35-on-a53", "versal-a72", "a64-dot", "a64-no-dot")
        enabled = "#define GRAPH_USE_FIVE 1" in macros.splitlines()
        paired = "#define GRAPH_USE_FIVE_POOL 1" in macros.splitlines()
        neon = a64 or name in ("virt-a7", "zynq-a9")
        # Armv7E-M 额外编译步长 1 的四列窗口。单平面回退在运行时按组判断。
        dsp = name in ("m4", "m4-soft", "m7") or (
            name in ("m55", "m33-on-m55") and case == "five-mixed"
        )
        if case == "output-dual" and neon and "#define GRAPH_FIVE_OUTPUT 1" not in macros.splitlines():
            raise ValueError(f"{name}/{case}: missing terminal convolution marker")
        if case == "five-eight" and ("#define GRAPH_USE_NEON_STRIPS 1" in macros.splitlines()) != neon:
            raise ValueError(f"{name}/{case}: unexpected mixed eight-column selection")
        if enabled != (neon or dsp) or paired != (neon and case == "five-pool"):
            raise ValueError(f"{name}/{case}: unexpected 5x5 window selection")
        return {"five": enabled, "five_pool": paired}
    if case in RECURRENT:
        source = (folder / "model.c").read_text(encoding="utf8")
        short = "#define GRAPH_NEON_SHORT_ROWS 1" in source.splitlines()
        if short != (case in SHORT_ROWS and name != "f407-no-dsp"):
            raise ValueError(f"{name}/{case}: incorrect projection width selection")
        return {"short_neon_candidate": short}
    if case in M4_DYNAMIC:
        feature = {"unpooled": "GRAPH_DYNAMIC_COLUMNS", "projection": "GRAPH_M4_DYNAMIC",
                   "signed": "GRAPH_M4_SIGNED_PACK"}[case]
        macros = run_command([compiler, *flags, "-I", folder, "-I", folder / "runtime",
                              "-E", "-dM", folder / "model.c"], cwd=directory, timeout=60)
        selected = f"#define {feature} 1" in macros.splitlines()
        # A forced DSP window disables automatic column selection only.
        # The core-specific projection and signed packing still apply on M4.
        expected_m4 = name in ("m4", "m4-soft") or (
            name == "m4-forced" and case in ("projection", "signed")
        )
        if selected != expected_m4:
            raise ValueError(f"{name}: unexpected {feature} selection")
        dispatch = {feature: selected}
        check_neon = name in arm_targets.TARGETS or name in A_VARIANTS
        expected = check_neon and name not in ("a53-size", "a53-scalar")
        for flag in ("GRAPH_NEON_PACK", "GRAPH_USE_VECTOR_ROWS"):
            active = f"#define {flag} 1" in macros.splitlines()
            # Both dense and depthwise 8-column projections have a row kernel.
            has_rows = case in ("unpooled", "projection")
            if active != (expected and (flag == "GRAPH_NEON_PACK" or has_rows)):
                raise ValueError(f"{name}/{case}: unexpected {flag} selection")
            dispatch[flag] = active
        return dispatch
    m4 = name in ("m4", "m4-soft", "m4-forced")
    if case == "panel-static":
        kernel, expected = "graph_panel_conv", m4 or name == "m7"
    elif case == "direct-static":
        kernel, expected = "graph_direct_max", m4
    elif case == "strip-static":
        kernel, expected = "graph_static_conv1d", m4
    elif case in ("narrow", "narrow-static"):
        if name in m_targets.TARGETS or name in M_VARIANTS:
            kernel = "graph_four_columns_int8"
            # The four-column loop only requires scalar multiply-adds.
            expected = name in ("m4", "m4-soft", "m7", "f407-no-dsp")
        else:
            kernel = "graph_eight_columns"
            expected = case == "narrow" and name not in ("a53-size", "a53-scalar")
    else:
        return {}
    source = run_command([compiler, *flags, "-I", folder, "-I", folder / "runtime",
                          "-E", "-P", folder / "model.c"], cwd=directory, timeout=60)
    # Each enabled kernel has a definition and at least one call in this fixture.
    selected = source.count(kernel + "(") >= 2
    if selected != expected:
        raise ValueError(f"{name}: {kernel} selected={selected}, expected={expected}")
    return {kernel: selected}


def run(name, directory, folder, reference, vitis, compiler, case):
    """Check outputs from the linked image and audit its instruction families."""
    flags = list(entry_flags(case))
    if name == "m7" and case in ("panel-static", "strip-static", "pool-dynamic", "pool-mixed",
                                 "linear-four", "linear-tail-i16", "dynamic-quad",
                                 *FIVE_CASES, *QUAD_CASES):
        # This target uses fpv5-sp-d16. Single precision alone cannot distinguish M4 from M7.
        flags.append("-DNN_GRAPH_M_CORE=7")
    harness = HERE / "guest_model.c"
    if name in m_targets.TARGETS or name in M_VARIANTS:
        target = "m4" if name in M_VARIANTS else name
        if name == "m33-on-m55":
            target = "m55"
        flags.extend(M_VARIANTS.get(name, ()))
        runner = m_targets
        options = {"compiler": compiler, "soft_float": name == "m4-soft"}
        cc = compiler
    else:
        target = "zynqmp-a53" if name in A_VARIANTS else name
        flags.extend(A_VARIANTS.get(name, ()))
        runner = arm_targets
        options = {"dotprod": name in ("a64-dot", "a64-no-dot")}
        cc = arm_targets.compiler_path(vitis, target)
    build = runner.run_target(target, directory, folder, harness, vitis=vitis,
                              extra_cflags=flags, **options)
    dispatch = check_static_dispatch(case, name, cc, build["flags"], folder, directory)
    if case == "linear-tail-i16" and name in ("m4", "m4-soft", "m7", "virt-a7", "zynq-a9", "a35-on-a53"):
        probe = runner.run_target(target, directory / "tail", folder, HERE / "linear_tail.c",
                                  vitis=vitis, harness_includes_model=True, **options,
                                  extra_cflags=flags)
        if "LINEAR_OK" not in probe["stdout"].splitlines():
            raise ValueError(f"{name}: incomplete projection and rounding checks")
        dispatch["linear_boundaries_verified"] = True
    check_mixed = case == "five-mixed" and name in (
        "m4", "m4-soft", "m7", "m55", "m33-on-m55", "virt-a7", "zynq-a9", "a35-on-a53", "zynqmp-a53",
    )
    check_stride_one = case == "five-pool" and name in ("m4", "m4-soft", "m7")
    if check_mixed or check_stride_one:
        probe = runner.run_target(target, directory / "five", folder, HERE / "five_windows.c",
                                  vitis=vitis, harness_includes_model=True, **options,
                                  extra_cflags=flags)
        if "FIVE_OK" not in probe["stdout"].splitlines():
            raise ValueError(f"{name}: incomplete 5x5 window checks")
        dispatch["five_boundaries_verified"] = True
    probes = {"gru-short": "gates", "point-join": "pointwise", "point-post": "post",
              "dynamic-patch": "dynamic", "dynamic-quad": "quad"}
    panel_probe = case == "dynamic-quad" and name == "m7"
    if case in probes and (name in ("a35-on-a53", "zynqmp-a53") or panel_probe):
        kind = probes[case]
        probe = runner.run_target(target, directory / kind, folder, HERE / f"neon_{kind}.c",
                                  vitis=vitis, harness_includes_model=True, **options,
                                  extra_cflags=flags)
        if f"{kind.upper()}_OK" not in probe["stdout"].splitlines():
            raise ValueError(f"{name}: incomplete NEON {kind} test")
        dispatch["dsp_pair_verified" if panel_probe else f"neon_{kind}_verified"] = True
    if case == "signed" and dispatch["GRAPH_NEON_PACK"]:
        # Include the actual generated code so the test can call internal helpers directly.
        kernels = HERE.parents[1] / "src" / "kernels"
        probe = runner.run_target(target, directory / "edges", folder, HERE / "neon_backend.c",
                                  vitis=vitis, harness_includes_model=True, **options,
                                  extra_cflags=[*flags, "-I" + str(kernels)])
        if "NEON_OK" not in probe["stdout"].splitlines():
            raise ValueError(f"{name}: incomplete NEON boundary test")
        dispatch["neon_edges_verified"] = True
    result = _read_transcript(folder, build["stdout"])
    # Newlib and the host CRT can round tanhf/expf differently. Isolate the
    # kernel change by also executing scalar C with the identical target libm.
    exact = reference
    paired = ("panel-static", "strip-static", "pool-dynamic", "pool-mixed")
    if (case in (*RECURRENT, *M4_DYNAMIC, *EIGHT_COLUMNS, *VECTOR_CASES, *QUAD_CASES,
                 "linear-tail-i16", "point-post", "narrow", "narrow-static")
            or (case in paired and name in ("m4", "m7", "m4-soft"))):
        scalar_flags = [*flags, "-DNN_FORCE_PORTABLE=1", "-fno-tree-vectorize"]
        if name in ("virt-a7", "zynq-a9") and case in (*FIVE_CASES, "linear-four", "linear-tail-i16"):
            scalar_flags += ["-DNN_USE_ARM_HW_RNE=0", "-DNN_GRAPH_FAST_DYNAMIC=0"]
        if case in FIVE_CASES + QUAD_CASES:
            scalar_flags.extend(("-UNN_GRAPH_USE_WINDOW", "-DNN_GRAPH_USE_WINDOW=0"))
        scalar = runner.run_target(target, directory / "scalar", folder, harness, vitis=vitis,
                                   extra_cflags=scalar_flags, **options)
        exact = _read_transcript(folder, scalar["stdout"])
    if case in FIVE_CASES + QUAD_CASES and name in ("m7", "a35-on-a53"):
        # A 64-byte limit fits a depthwise kernel but skips the larger dense filters.
        budget = 64 if case in ("five-mixed", "stride-i16") else 1280
        cached = runner.run_target(target, directory / "cache", folder, harness, vitis=vitis,
                                   extra_cflags=[*flags, f"-DNN_GRAPH_FILTER_CACHE_BYTES={budget}"],
                                   **options)
        warm = _read_transcript(folder, cached["stdout"])
        if any(warm[k] != exact[k] for k in ("workspace_bytes", "fp32", "int8")):
            raise ValueError(f"{case}/{name}: copied weights differ from the reference")
        dispatch["verified_filter_cache_bytes"] = budget
    if case in M4_DYNAMIC and name in ("m4", "m4-soft"):
        switches = ["-DNN_GRAPH_M4_DYNAMIC=0"]
        alternate = runner.run_target(target, directory / "baseline", folder, harness,
                                      vitis=vitis, extra_cflags=[*flags, *switches], **options)
        original = _read_transcript(folder, alternate["stdout"])
        for key in ("workspace_bytes", "fp32", "int8"):
            if original[key] != exact[key]:
                raise ValueError(f"{name} baseline differs from scalar C in {key}")
        dispatch["baseline_verified"] = True
    if case == "pool-dynamic" and name in ("m4", "m4-soft", "m7"):
        switches = ["-DNN_GRAPH_USE_WINDOW=0", "-DNN_GRAPH_KEEP_REPLAY=1"]
        alternate = runner.run_target(target, directory / "alternate", folder, harness,
                                      vitis=vitis, extra_cflags=[*flags, *switches], **options)
        scheduled = _read_transcript(folder, alternate["stdout"])
        for key in ("workspace_bytes", "fp32", "int8"):
            if scheduled[key] != exact[key]:
                raise ValueError(f"{name} scheduled pool differs from scalar C in {key}")
        dispatch["scheduled_pool_verified"] = True
    if case in ("pool-mixed", "strip-static") and name in ("m4", "m4-soft", "m7"):
        switches = ["-DNN_GRAPH_STRIP_COLUMNS=4"]
        if case == "pool-mixed":
            switches.extend(["-DNN_GRAPH_POOL3_LAYER=0", "-DNN_GRAPH_PACK_CHANNELS=8"])
        else:
            switches.extend(["-DNN_GRAPH_PLAIN_LAYER=4", "-DNN_GRAPH_DSP_LAYER=0"])
        mixed = runner.run_target(target, directory / "mixed", folder, harness,
                                  vitis=vitis, extra_cflags=[*flags, *switches], **options)
        actual = _read_transcript(folder, mixed["stdout"])
        for key in ("workspace_bytes", "fp32", "int8"):
            if actual[key] != exact[key]:
                raise ValueError(f"{name} mixed schedule differs in {key}")
        if case == "pool-mixed":
            source = run_command([cc, *mixed["flags"], "-I", folder, "-E", "-P",
                                  folder / "model.c"], cwd=directory, timeout=60)
            for kernel in ("graph_pool3_run", "graph_packed_conv", "graph_dsp_taps"):
                if source.count(kernel + "(") < 2:
                    raise ValueError(f"Missing {kernel} in mixed dispatch")
        dispatch["mixed_verified"] = True
    if case == "strip-static" and name in ("m4", "m4-soft"):
        direct = runner.run_target(target, directory / "direct", folder, harness, vitis=vitis,
                                   extra_cflags=[*flags, "-DNN_GRAPH_STATIC_PACK=0"], **options)
        dispatch.update(check_static_dispatch("direct-static", name, cc, direct["flags"], folder,
                                              directory / "direct"))
        compact = _read_transcript(folder, direct["stdout"])
        for key in ("workspace_bytes", "fp32", "int8"):
            if compact[key] != exact[key]:
                raise ValueError(f"{name} direct pool differs from scalar C in {key}")
    for key in ("workspace_bytes", "fp32", "int8"):
        if result[key] != exact[key]:
            raise ValueError(f"{name} differs from the scalar model in {key}")
    scores = np.asarray([result["fp32"], result["int8"]], np.uint32).view(np.float32)
    host = np.asarray([reference["fp32"], reference["int8"]], np.uint32).view(np.float32)
    if not np.isfinite(scores).all() or not np.allclose(scores, host, rtol=2e-5, atol=3e-5):
        raise ValueError(f"{name} deviates from the host by {np.abs(scores-host).max()}")
    if not np.array_equal(scores.argmax(-1), host.argmax(-1)):
        raise ValueError(f"{name} changed a class relative to the host")
    objdump = cc.with_name(cc.name.replace("gcc", "objdump"))
    asm = run_command([objdump, "-d", "--no-show-raw-insn", directory / "guest.elf"],
                      cwd=directory, timeout=60)
    instructions = re.findall(r"^\s*[\da-f]+:\s+([\w.]+)", asm, re.M)
    counts = {op: instructions.count(op) for op in sorted(set(instructions))
              if op.startswith(("smlad", "smlald", "smlabb", "smlatb", "smlabt",
                                "smlal.", "smull.", "vmlal.", "vmull.",
                                "vld2.", "ld2", "saddw", "vaddw.",
                                "sadalp", "vpadal.", "vcvtr.", "sdot")) or op in ("smlal", "smlal2")}
    if name == "a64-dot" and case not in INT16_CASES and not counts.get("sdot"):
        raise ValueError("The dot-product test did not execute a binary containing SDOT")
    if (name != "a64-dot" or case in INT16_CASES) and counts.get("sdot"):
        raise ValueError("Unexpected SDOT outside the dot-product target")
    dsp = any(op.startswith(("smlad", "smlald")) for op in counts)
    if (target in ("m4", "m7", "m55") and name != "f407-no-dsp") and not dsp:
        raise ValueError("No dual halfword operation in DSP image")
    if name in ("m3", "f407-no-dsp") and dsp:
        raise ValueError("Dual halfword operation on a scalar target")
    if (name in ("m4", "m4-soft") and case in M4_DYNAMIC
            and not any(op.startswith("smlatb") for op in counts)):
        raise ValueError("Missing M4 halfword multiply-accumulate")
    neon = any(op.startswith(("vmull.", "vpadal.", "vmlal.", "sadalp", "smlal2", "sdot"))
               for op in counts)
    if runner is arm_targets and neon != (name != "a53-scalar"):
        raise ValueError("Unexpected NEON instruction selection")
    return {"words_per_entry": scores[0].size, "workspace": result["workspace_bytes"],
            "host_max_abs_error": float(np.abs(scores - host).max()),
            "flags": build["flags"], "static_dispatch": dispatch,
            "instructions": counts, "elf": build["elf_sha256"], "cpu": build["cpu"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vitis", type=Path, required=True)
    parser.add_argument("--m-compiler", type=Path, required=True)
    parser.add_argument("--work-parent", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=TARGETS)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = parser.parse_args()
    results = {}
    failed = []
    with tempfile.TemporaryDirectory(dir=args.work_parent) as temp:
        work = Path(temp).resolve()
        for case in args.cases:
            bundles = {}
            for target in args.targets:
                key = f"{case}/{target}"
                profile = "stm32f407-no-dsp" if target == "f407-no-dsp" else "auto"
                # An M7-only bundle must enable the DSP path without any NEON declarations.
                if target == "m7" and case == "dynamic-quad":
                    profile = "cortex-m7-sp"
                if profile not in bundles:
                    bundles[profile] = prepare(work, case, profile)
                try:
                    results[key] = run(target, work / case / target, *bundles[profile],
                                       args.vitis.resolve(), args.m_compiler.resolve(), case)
                except (RuntimeError, ValueError, OSError) as exc:
                    results[key] = {"error": str(exc)}
                    failed.append(key)
                print(key, "failed" if key in failed else "passed", flush=True)
    report = {"failed": failed, "results": results}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    if failed:
        raise SystemExit(f"{failed[0]}: {results[failed[0]]['error']}")


if __name__ == "__main__":
    main()
