"""Compile torchvision ImageNet models and compare native C with eager and quantized PyTorch.

Supply official checkpoint files via --weight-dir or the existing torch hub cache.
--download explicitly permits fetching missing weights from torchvision's official URLs.
The report tests agreement on sample photographs and synthetic inputs, not ImageNet accuracy.
"""

import argparse
from collections import Counter
import copy
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

import numpy as np
import PIL
from PIL import Image
import sklearn
from sklearn.datasets import load_sample_image
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))
from test_model_converter import ExportedModel
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.graph_ir import capture_graph
from model_converter.loaders import load_checkpoint
from model_converter.schema import parse_spec


WEIGHTS = {
    "mobilenet_v2": (models.MobileNet_V2_Weights.IMAGENET1K_V2,
                     "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f"),
    "squeezenet1_1": (models.SqueezeNet1_1_Weights.IMAGENET1K_V1,
                      "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b"),
    "resnet50_stage1": (models.ResNet50_Weights.IMAGENET1K_V2,
                        "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"),
}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(name, weight_dir, download, *, registry=WEIGHTS):
    weights, digest = registry[name]
    filename = weights.url.rsplit("/", 1)[1]
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    candidates = [weight_dir / filename, cache / filename]
    checkpoint = next((path for path in candidates if path.is_file()), None)
    if checkpoint is None:
        if not download:
            raise FileNotFoundError(f"Supply {filename} in --weight-dir or use --download")
        weight_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = weight_dir / filename
        torch.hub.download_url_to_file(weights.url, str(checkpoint), hash_prefix=digest)
    if file_hash(checkpoint) != digest:
        raise ValueError(f"Unexpected weight hash for {checkpoint}")
    ctor = models.resnet50 if name == "resnet50_stage1" else getattr(models, name)
    full = ctor(weights=None).eval()
    full.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = full
    if name == "resnet50_stage1":
        model = nn.Sequential(full.conv1, full.bn1, full.relu, full.maxpool, full.layer1).eval()
    return model, weights


def frames(weights, name):
    images = {"china": Image.fromarray(load_sample_image("china.jpg")),
              "flower": Image.fromarray(load_sample_image("flower.jpg"))}
    with files("matplotlib").joinpath("mpl-data/sample_data/grace_hopper.jpg").open("rb") as stream:
        images["grace_hopper"] = Image.open(stream).convert("RGB")
    images["flower_mirrored"] = images["flower"].transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    images["black"] = Image.new("RGB", (250, 231))
    grid = np.indices((251, 245)).sum(0).astype(np.uint8) % 2 * 255
    images["checkerboard"] = Image.fromarray(np.repeat(grid[:, :, None], 3, axis=2))
    preprocess = weights.transforms()
    for label, image in images.items():
        x = preprocess(image)[None]
        if name == "resnet50_stage1":
            x = x[:, :, :65, :73].contiguous()  # A rectangular feature-extractor fixture.
        yield label, x


def int_codes(values, rowwise=False):
    axes = tuple(range(1, values.ndim)) if rowwise else tuple(range(values.ndim))
    scale = (values.abs().amax(dim=axes, keepdim=True) / 127).clamp_min(1e-12)
    codes = (values / scale).round().clamp(-127, 127).double()
    return codes, scale.flatten()


class ReferenceProjection(nn.Module):
    """Float64 exactly represents these integer dot products; scaling happens in binary32."""

    def __init__(self, projection):
        super().__init__()
        self.kwargs = None
        if isinstance(projection, nn.Conv2d):
            self.kwargs = dict(stride=projection.stride, padding=projection.padding,
                               dilation=projection.dilation, groups=projection.groups)
        self.weight, self.scale = int_codes(projection.weight.detach(), rowwise=True)
        self.bias = projection.bias

    def forward(self, values):
        if self.kwargs and self.kwargs["groups"] == values.shape[1] > 1:
            # One plane per input channel. Every multiplier of this channel
            # sees the same code array and the same step.
            xs = (values.abs().amax((2, 3), keepdim=True) / 127).clamp_min(1e-12)
            x = (values / xs).round().clamp(-127, 127).double()
            xs = xs.repeat_interleave(self.weight.shape[0] // values.shape[1], dim=1)
        else:
            x, xs = int_codes(values)
        if self.kwargs is None:
            dots = F.linear(x, self.weight).float()
            shape = (1, -1)
        else:
            dots = F.conv2d(x, self.weight, **self.kwargs).float()
            shape = (1, -1, 1, 1)
        result = dots * self.scale.reshape(shape) * xs
        if self.bias is not None:
            result = result + self.bias.reshape(shape)
        return result


class FrozenNorm(nn.Module):
    def __init__(self, bn):
        super().__init__()
        factor = (bn.running_var + bn.eps).rsqrt() * bn.weight
        self.factor = factor.reshape(1, -1, 1, 1)
        self.offset = (bn.bias - bn.running_mean * factor).reshape(1, -1, 1, 1)

    def forward(self, x):
        return x * self.factor + self.offset


def quantized_reference(model):
    reference = copy.deepcopy(model)
    for name, layer in list(reference.named_modules()):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            reference.set_submodule(name, ReferenceProjection(layer))
        elif isinstance(layer, nn.BatchNorm2d):
            reference.set_submodule(name, FrozenNorm(layer))
    return reference


def errors(actual, expected):
    diff = actual.astype(np.float64) - expected
    rms = np.sqrt(np.mean(diff**2))
    scale = max(np.sqrt(np.mean(expected.astype(np.float64)**2)), 1e-12)
    return {"max_abs": float(np.abs(diff).max()), "rmse": float(rms), "relative_rms": float(rms / scale)}


def probe_architectures():
    # No downloads. Shape capture alone is reported separately from generated-C execution.
    cases = {}
    for name in ("resnet18", "regnet_x_400mf", "densenet121", "shufflenet_v2_x0_5",
                 "mobilenet_v3_small", "mnasnet0_5"):
        model = getattr(models, name)(weights=None).eval()
        try:
            _, metadata = capture_graph(model, torch.rand(1, 3, 64, 64))
        except ConversionError as exc:
            cases[name] = {"stage": "capture_refused", "reason": re.sub(r"0x[0-9a-fA-F]+", "<address>", str(exc))}
        else:
            cases[name] = {"stage": "capture_only", "nodes": len(metadata["nodes"])}
    return cases


@torch.no_grad()
def run_model(name, weight_dir, download, parent):
    model, weights = load_model(name, weight_dir, download)
    data = list(frames(weights, name))
    oracle = quantized_reference(model)
    classifier = name != "resnet50_stage1"
    report = {"weight_url": weights.url, "weight_sha256": WEIGHTS[name][1], "weight_enum": str(weights),
              "scope": "full classifier" if classifier else "stem and complete layer1 feature extractor",
              "model_parameters": sum(p.numel() for p in model.parameters()), "samples": {}}
    with tempfile.TemporaryDirectory(prefix="vision-c-", dir=parent) as tmp:
        work = Path(tmp)
        checkpoint = save_graph_checkpoint(model, data[0][1], work / "model.pth")
        state, metadata, _ = load_checkpoint(checkpoint)
        spec = parse_spec(state, metadata)
        package = work / "c"
        manifest = convert_checkpoint(checkpoint, package, precision="both", input_scale=1/32, input_zero_point=128)
        print(f"{name}: compiling {manifest['parameter_bytes']:,} bytes of model arrays", flush=True)
        binary = ExportedModel(package, spec, extra_flags=("-std=c11", "-fno-fast-math"))
        try:
            report.update(input_shape=spec.dimensions["input_shape"], output_shape=spec.dimensions["output_shape"],
                          nodes=dict(Counter(n["op"] for n in metadata["nodes"])),
                          combined_parameter_bytes=manifest["parameter_bytes"],
                          combined_workspace_bytes=binary.library.ai_model_workspace_size())
            for label, x in data:
                expected = model(x).numpy().ravel()
                quant_ref = oracle(x).numpy().ravel()
                fp = binary.run(x.numpy(), "run_fp32")
                quant = binary.run(x.numpy(), "run_quantized")
                np.testing.assert_allclose(fp, expected, rtol=5e-4, atol=2e-4, equal_nan=False)
                np.testing.assert_allclose(quant, quant_ref, rtol=2e-4, atol=2e-4, equal_nan=False)
                codes = np.rint(x.numpy() * 32 + 128).clip(0, 255).astype(np.uint8)
                decoded = (codes.astype(np.float32) - 128) / 32
                byte_output = binary.run(codes, "run_int8")
                np.testing.assert_array_equal(byte_output, binary.run(decoded, "run_quantized"))
                decoded_ref = oracle(torch.from_numpy(decoded)).numpy().ravel()
                np.testing.assert_allclose(byte_output, decoded_ref, rtol=2e-4, atol=2e-4, equal_nan=False)
                sample = {"input_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                          "fp32_vs_eager": errors(fp, expected), "int8_vs_quant_reference": errors(quant, quant_ref),
                          "int8_vs_eager": errors(quant, expected), "byte_entry_agrees": True,
                          "byte_vs_quant_reference": errors(byte_output, decoded_ref)}
                if classifier:
                    sample["top1"] = {k: int(values.argmax()) for k, values in
                                      (("eager", expected), ("fp32", fp), ("int8", quant))}
                    sample["fp32_class"] = weights.meta["categories"][sample["top1"]["fp32"]]
                    sample["int8_class"] = weights.meta["categories"][sample["top1"]["int8"]]
                    sample["top5_shared_int8_eager"] = len(
                        set(np.argsort(expected)[-5:]).intersection(np.argsort(quant)[-5:]))
                report["samples"][label] = sample
                print(f"{name}/{label}: FP32 max abs {sample['fp32_vs_eager']['max_abs']:.3g}; "
                      f"INT8 vs quant reference {sample['int8_vs_quant_reference']['max_abs']:.3g}", flush=True)
        finally:
            binary.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-dir", required=True, type=Path, help="Directory with the pinned official checkpoints")
    parser.add_argument("--download", action="store_true", help="Download missing official checkpoints to --weight-dir")
    parser.add_argument("--models", nargs="+", choices=tuple(WEIGHTS), default=list(WEIGHTS))
    parser.add_argument("--work-parent", type=Path, help="Existing parent directory for temporary source and binaries")
    parser.add_argument("--output", type=Path, required=True, help="New result JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new file")
    torch.set_num_threads(1)
    torch.manual_seed(2281)
    report = {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
              "numpy": np.__version__, "pillow": PIL.__version__, "sklearn": sklearn.__version__,
              "host": platform.machine(), "compiler": subprocess.check_output(
                  ["gcc", "--version"], text=True).splitlines()[0], "quantization": "dynamic maxabs",
              "inputs": {"china": "sklearn.datasets.load_sample_image: china.jpg",
                         "flower": "sklearn.datasets.load_sample_image: flower.jpg",
                         "grace_hopper": "matplotlib/mpl-data/sample_data/grace_hopper.jpg",
                         "flower_mirrored": "flower.jpg, horizontally mirrored before preprocessing",
                         "black": "generated RGB image, all pixels zero",
                         "checkerboard": "generated RGB image, alternating black and white pixels"},
              "preprocessing": "Official weight-enum image transform, with a subsequent top-left 65x73 crop for ResNet stage1",
              "byte_input": {"scale": 1/32, "zero_point": 128},
              "evaluation": "Unlabeled input agreement; top1 and top5 use float inputs, not ImageNet validation accuracy",
              "quant_reference": "PyTorch float64 integer-valued projections and FP32 row scaling in the original graph",
              "fp32_tolerance": {"rtol": 5e-4, "atol": 2e-4},
              "quant_reference_tolerance": {"rtol": 2e-4, "atol": 2e-4},
              "capture_on_seeded_untrained_64px_input": probe_architectures(), "compiled": {}}
    for name in args.models:
        report["compiled"][name] = run_model(name, args.weight_dir, args.download, args.work_parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
