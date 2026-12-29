"""Plan a single affine output after explicit two-layer classifier projection."""

from dataclasses import dataclass

import numpy as np

from .model_types import ConversionError


@dataclass(frozen=True)
class HeadLayout:
    """Indices refer to columns of the original feature vector, shared by every class."""

    width: int
    groups: tuple[int, ...] = ()

    @property
    def columns(self):
        return 8 * len(self.groups) if self.groups else self.width

    @property
    def mask_bytes(self):
        return (self.width + 63) // 64 if self.groups else 0

    def encode(self, arrays):
        """Select columns only after per-output quantization, keeping original row scales."""
        if not self.groups:
            return
        codes = arrays["fc1_weight_q"]
        valid = np.zeros(self.width // 8, dtype=bool)
        valid[list(self.groups)] = True
        blocks = codes.reshape(len(codes), -1, 8)
        if np.any(blocks[:, ~valid]):
            raise ConversionError("Projected classifier would discard nonzero codes")
        arrays["fc1_weight_q"] = np.ascontiguousarray(blocks[:, valid])
        arrays["fc1_groups"] = np.packbits(valid, bitorder="little").view(np.int8)


def projected_head(spec, precision, policy):
    """Only a declared projection may remove the intermediate dynamic quantizer."""
    if spec.architecture != "cnn" or "ai4c_linear_head" not in spec.metadata:
        return None
    layout = spec.metadata["ai4c_linear_head"]
    if not isinstance(layout, str) or layout not in ("projected", "shared8"):
        raise ConversionError("Invalid ai4c_linear_head setting")
    identity = spec.arrays["fc2_weight"]
    classes, hidden = identity.shape
    if (classes != hidden or np.count_nonzero(identity) != classes
            or not np.all(identity.diagonal() == 1) or np.any(spec.arrays["fc2_bias"])):
        raise ConversionError("Projected classifier requires an identity fc2 with zero bias")
    if precision == "fp32" or policy != "dynamic":
        return None

    # Never pad features or change scales to obtain a particular compression ratio.
    weights = spec.arrays["fc1_weight"]
    width = weights.shape[1]
    if layout == "shared8" and width % 8 == 0:
        live = np.any(weights, axis=0).reshape(-1, 8).any(axis=1)
        indices = tuple(map(int, np.flatnonzero(live)))
        if indices and (width - 8 * len(indices)) * classes > (len(live) + 7) // 8:
            return HeadLayout(width, indices)
    return HeadLayout(width)
