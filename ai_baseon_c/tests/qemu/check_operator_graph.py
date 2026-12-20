"""Check standalone CNN, RNN and LSTM exports on a bare-metal F407 guest."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from m_targets import run_target

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from model_converter.cli import convert_checkpoint
from model_converter.graph_ir import save_graph_checkpoint
from model_cases import _read_transcript, host_reference, write_inputs


class ResidualImageFixture(nn.Module):
    """A tiny two-channel image graph with a depthwise residual branch."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 2, (3, 1), padding=(1, 0), groups=2)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.head = nn.Linear(8, 3)

    def forward(self, image):
        values = torch.relu(self.conv(image)) + image
        return self.head(self.pool(values).flatten(1))


class StatisticsFixture(nn.Module):
    """Exercise axis reductions and a probability head on a soft-float guest."""

    def __init__(self):
        super().__init__()
        self.norm = nn.InstanceNorm2d(2, affine=True)
        self.head = nn.Linear(4, 3)

    def features(self, image):
        x = F.pad(image, (2, 1, 1, 0), mode="reflect")
        x = torch.clamp(self.norm(x), -2.0, 2.0)
        x = F.adaptive_max_pool2d(x, (3, 5))
        x = x - x.mean(dim=-2, keepdim=True)
        x = F.log_softmax(x, dim=1)
        return torch.stack((x.amin((2, 3)), x.mean((2, 3))), -1).flatten(1)

    def forward(self, image):
        return self.head(self.features(image)).softmax(-1)


class SequenceFixture(nn.Module):
    """Two stacked bidirectional layers; return a learned projection of the last time row."""

    def __init__(self, cell):
        super().__init__()
        self.core = cell(3, 4, num_layers=2, bidirectional=True, batch_first=True)
        self.head = nn.Linear(8, 3)

    def forward(self, sequence):
        values, _ = self.core(sequence)
        return self.head(values[:, -1, :])


def _codes(values, per_row=False):
    axes = tuple(range(1, values.ndim)) if per_row else tuple(range(values.ndim))
    scale = (values.abs().amax(axes, keepdim=True) / 127).clamp_min(1e-12)
    return (values / scale).round().clamp(-127, 127).double(), scale


def _quantized_reference(net, image):
    # Binary64 exactly represents the small integer dot products in this fixture.
    if isinstance(net, StatisticsFixture):
        xq, xs = _codes(net.features(image))
        wq, ws = _codes(net.head.weight, per_row=True)
        scores = F.linear(xq, wq).float() * ws.flatten() * xs + net.head.bias
        return scores.softmax(-1)
    xq, xs = _codes(image)
    wq, ws = _codes(net.conv.weight, per_row=True)
    conv = F.conv2d(xq, wq, padding=(1, 0), groups=2).float()
    conv = conv * ws.reshape(1, 2, 1, 1) * xs + net.conv.bias.reshape(1, 2, 1, 1)
    mid = net.pool(conv.relu() + image).flatten(1)
    xq, xs = _codes(mid)
    wq, ws = _codes(net.head.weight, per_row=True)
    return F.linear(xq, wq).float() * ws.flatten() * xs + net.head.bias


def check(work, model_kind, vitis, compiler, host_cc, profile="cortex-m4-no-dsp"):
    torch.manual_seed(20261124)
    if model_kind == "cnn":
        net, sample_shape = ResidualImageFixture(), (2, 5, 7)
    elif model_kind == "statistics":
        net, sample_shape = StatisticsFixture(), (2, 5, 7)
    else:
        net = SequenceFixture(nn.RNN if model_kind == "rnn" else nn.LSTM)
        sample_shape = (5, 3)
    net.eval()
    frames = np.random.default_rng(20261124).integers(0, 256, (4, np.prod(sample_shape)), dtype=np.uint8)
    frames[0] = 0
    frames[1] = 255
    samples = torch.from_numpy(frames).reshape(-1, *sample_shape).float() * np.float32(1 / 255)
    package = work / "model"
    checkpoint = save_graph_checkpoint(net, samples[:1], work / "model.pth")
    manifest = convert_checkpoint(checkpoint, package, precision="both", runtime_target=profile)
    write_inputs(package, frames)
    host = host_reference(package, host_cc)
    with torch.no_grad():
        torch_fp32 = torch.cat([net(x[None]) for x in samples]).numpy()
        torch_int8 = (torch.cat([_quantized_reference(net, x[None]) for x in samples]).numpy()
                      if model_kind in ("cnn", "statistics") else None)
    guest = run_target("f407-no-dsp", work / "guest", package, HERE / "guest_model.c",
                       vitis=vitis, compiler=compiler)
    target = _read_transcript(package, guest["stdout"])
    if target["backend"] != 1 or target["workspace_bytes"] < manifest["workspace_bytes_lower_bound"]:
        raise ValueError("Unexpected scalar backend or target workspace size")
    errors, comparison = {}, {}
    for mode in ("fp32", "int8"):
        expected = np.array(host[mode], dtype=np.uint32)
        codes = np.array(target[mode], dtype=np.uint32)
        outputs, reference = codes.view(np.float32), expected.view(np.float32)
        # Different libm versions may round sigmoid/tanh by an ulp in recurrent models.
        if model_kind == "cnn":
            np.testing.assert_array_equal(codes, expected)
        else:
            np.testing.assert_allclose(outputs, reference, rtol=2e-5, atol=1e-6)
        np.testing.assert_array_equal(outputs.argmax(1), reference.argmax(1))
        comparison[mode] = {"exact_scores": int((codes == expected).sum()), "scores": int(codes.size),
                            "max_abs_error": float(np.max(abs(outputs - reference)))}
        if mode == "fp32" or torch_int8 is not None:
            oracle = torch_fp32 if mode == "fp32" else torch_int8
            np.testing.assert_allclose(outputs, oracle, rtol=2e-5, atol=1e-6)
            errors[mode + "_vs_pytorch_" + mode] = float(np.max(abs(outputs - oracle)))
        if mode == "int8":
            errors["quantization_vs_pytorch_fp32"] = float(np.max(abs(outputs - torch_fp32)))
    return {"seed": 20261124, "machine": guest["machine"], "input_shape": list(samples[:1].shape),
            "target": profile, "multilib": guest["multilib"],
            "torch": torch.__version__, "qemu": guest["qemu_version"], "gcc": guest["compiler_version"],
            "nodes": len(manifest["nodes"]), "parameter_bytes": manifest["parameter_bytes"], "frames": 4,
            "workspace_bytes": target["workspace_bytes"], "workspace_alignment": target["workspace_alignment"],
            "max_abs_errors": errors, "target_vs_host_c": comparison,
            "linked_elf_audit": guest["elf_audit"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vitis", type=Path, default=os.environ.get("XILINX_VITIS"))
    parser.add_argument("--m-compiler", type=Path, help="Cortex-M GCC with matching Thumb libraries")
    parser.add_argument("--profile", default="cortex-m4-no-dsp",
                        choices=("cortex-m4-no-dsp", "cortex-m4-no-dsp-softfp",
                                 "cortex-m4-no-dsp-soft"))
    parser.add_argument("--host-cc", default="gcc")
    parser.add_argument("--work-parent", type=Path, help="existing parent for temporary firmware and weights")
    parser.add_argument("--output", type=Path, help="optional new JSON file for the evidence")
    args = parser.parse_args()
    if not args.vitis or not args.vitis.is_dir():
        parser.error("supply the Vitis installation via --vitis or XILINX_VITIS")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="graph-qemu-", dir=args.work_parent) as temp:
        result = {kind: check(Path(temp) / kind, kind, args.vitis, args.m_compiler, args.host_cc, args.profile)
                  for kind in ("cnn", "rnn", "lstm", "statistics")}
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
