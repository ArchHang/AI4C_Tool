"""Reproduce MobileNetV3-Small tests from a local checkpoint and RGB photo.

The default group contains two real subgraphs and a narrow timing fixture.
The full group runs the original 224-pixel classifier. No board access occurs
during fixture preparation.
"""

from collections.abc import Iterator
import hashlib
import io
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from torchvision import models
from torchvision.transforms import functional as transforms


_V1_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
_Case = tuple[str, nn.Module, torch.Tensor, dict[str, bool]]


def _variants(
    name: str, model: nn.Module, x: torch.Tensor
) -> Iterator[_Case]:
    """Use the same parameters and input for each depthwise policy."""
    yield name, model, x, {"depthwise_per_channel": False}
    yield name + "_pc", model, x, {"depthwise_per_channel": True}
    yield name + "_mix", model, x, {"fp32_depthwise": True}


def cases(
    weights: Path, image: Path, full: bool = False
) -> Iterator[_Case]:
    """Yield name, CPU eval model, batch-one tensor and converter options.

    Pass the official IMAGENET1K_V1 weight file and one photo. A different
    checkpoint raises ValueError before loading. The two subgraphs consume
    activations from the real FP32 network at its native spatial sizes.
    The narrow ten-class fixture uses seed 743 for timing only.
    """
    checkpoint = weights.read_bytes()
    if hashlib.sha256(checkpoint).hexdigest() != _V1_SHA256:
        raise ValueError("Expected MobileNetV3-Small IMAGENET1K_V1 weights")
    with Image.open(image) as source:
        transform = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
        x = transform(source.convert("RGB")).unsqueeze(0).contiguous()

    # Keep model initialization from changing other fixtures' random inputs.
    with torch.random.fork_rng(devices=[]):
        model = models.mobilenet_v3_small(weights=None).eval()
        with io.BytesIO(checkpoint) as stream:
            model.load_state_dict(
                torch.load(stream, map_location="cpu", weights_only=True)
            )
    del checkpoint
    if full:
        yield from _variants("mv3_full", model, x)
        return

    block = model.features[7]
    with torch.no_grad():
        block_input = model.features[:7](x).contiguous()
        gate_input = block.block[:2](block_input).contiguous()
    yield from _variants("mv3_block", block, block_input)

    # Expose only the SE coefficients. Elementwise multiplication with the
    # 120-channel feature map is already covered by the complete block.
    se = block.block[2]
    gate = nn.Sequential(
        se.avgpool, se.fc1, se.activation, se.fc2, se.scale_activation
    ).eval()
    yield "mv3_se", gate, gate_input, {}

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(743)
        tiny = models.mobilenet_v3_small(
            weights=None, width_mult=0.1, num_classes=10
        ).eval()
    tiny_input = transforms.resize(x, [64, 64], antialias=True)
    yield "mv3_tiny", tiny, tiny_input.contiguous(), {}
