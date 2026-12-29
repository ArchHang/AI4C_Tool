"""Training masks for projections sharing four output rows in dynamic INT8 graphs."""

from __future__ import annotations

import torch
from torch import Tensor

from .model_types import ConversionError


@torch.no_grad()
def pointwise_mask(weight: Tensor, *, pattern: str = "2:4") -> Tensor:
    """Return a boolean retention mask. Never modify the caller's parameters.

    Call on groups=1 Conv2d weights. Four output rows share the same selected
    inputs. For block patterns the four adjacent input columns are kept together.
    Freeze this mask during fine tuning and reapply it after each optimizer step.
    """
    rates = {"2:4": 2, "3:4": 3, "block50": 2, "block25": 3}
    if not isinstance(pattern, str) or pattern not in rates:
        raise ConversionError("Use 2:4, 3:4, block50 or block25")
    if (not isinstance(weight, Tensor) or weight.ndim != 4 or weight.shape[2:] != (1, 1)
            or weight.layout != torch.strided or not weight.is_floating_point()
            or weight.device.type == "meta" or not weight.numel()):
        raise ConversionError("Expected dense floating [output, input, 1, 1] weights")
    rows, columns = weight.shape[:2]
    if rows % 4 or columns % 4 or (pattern.startswith("block") and columns % 16):
        raise ConversionError("Use four-row and four-column groups, or 16 input columns for blocks")
    if weight.numel() > 16_777_216:
        raise ConversionError("Mask construction exceeds the offline capacity")

    values = weight.detach().to(device="cpu", dtype=torch.float32)
    scores = values.reshape(rows // 4, 4, columns // 4, 4).square().sum(dim=1)
    if not torch.isfinite(scores).all():
        raise ConversionError("Invalid or out-of-range weights")
    if pattern.startswith("block"):
        scores = scores.sum(dim=2)
        if not torch.isfinite(scores).all():
            raise ConversionError("Out-of-range block energy")
        count = columns * rates[pattern] // 16
    else:
        count = rates[pattern]

    # Stable ordering fixes the tie rule for zero and repeated columns.
    order = torch.argsort(scores, dim=-1, stable=True)
    selected = torch.zeros_like(scores, dtype=torch.bool)
    selected.scatter_(-1, order[..., -count:], True)
    if pattern.startswith("block"):
        selected = selected.repeat_interleave(4, dim=1)
    expanded = selected.reshape(rows // 4, 1, columns).expand(-1, 4, -1)
    return expanded.reshape(weight.shape).contiguous().to(weight.device)
