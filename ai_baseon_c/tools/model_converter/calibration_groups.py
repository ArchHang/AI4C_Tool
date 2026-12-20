"""Group-aware calibration on explicitly identified deployment conditions."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np

from . import stream_samples
from .model_types import ConversionError


_MAX_GROUPS = 16


def load(path: Path, count: int, sequence) -> np.ndarray | None:
    """Read bounded integer group IDs. A recording belongs to one condition."""
    if path.suffix.lower() != ".npz":
        return None
    key = "calibration_groups"
    try:
        with zipfile.ZipFile(path) as archive:
            occurrences = archive.namelist().count(key + ".npy")
            if not occurrences:
                return None
            if occurrences != 1:
                raise ConversionError("Duplicate calibration_groups")
            groups = stream_samples._vector(archive, key, count)
    except (OSError, EOFError, KeyError, ValueError, RuntimeError,
            zipfile.BadZipFile) as exc:
        raise ConversionError(f"Invalid calibration_groups: {exc}") from exc

    if (groups.dtype.kind not in "ui" or np.any(groups < 0)
            or np.any(groups >= _MAX_GROUPS)):
        raise ConversionError("calibration_groups must be integer IDs in [0,15]")
    if sequence is not None:
        continued = sequence.controls[1:, 0] == 0
        if np.any(continued & (groups[1:] != groups[:-1])):
            raise ConversionError("A stream cannot change calibration_groups")
    return groups.astype(np.uint8)


def describe(groups: np.ndarray, holdout: np.ndarray) -> list[dict]:
    """Require real observations from every group on both sides of the split."""
    result = []
    for group in np.unique(groups):
        mask = groups == group
        fit = int(np.count_nonzero(mask & ~holdout))
        reserved = int(np.count_nonzero(mask & holdout))
        if fit < 4 or not reserved:
            raise ConversionError(
                "Each calibration_groups ID needs 4 fitting rows and at "
                "least 1 held-out row. Check the every-fourth split.")
        result.append(dict(id=int(group), fit=fit, holdout=reserved))
    if len(result) < 2:
        raise ConversionError("Provide at least two calibration groups")
    return result


def errors(values, expected, groups, holdout) -> dict:
    """Compute block RMSE per group without allocating one mask per row."""
    e = np.square(values.astype(np.float64) - expected).mean(axis=1)

    def rmse(mask):
        counts = np.bincount(groups[mask])
        sums = np.bincount(groups[mask], weights=e[mask])
        return np.sqrt(sums[counts > 0] / counts[counts > 0]).tolist()

    return dict(fit=rmse(~holdout), holdout=rmse(holdout))


def refine_rows(inputs, codes, scales, targets, groups, bounds):
    """Test a bounded number of adjacent integer codes per output row.

    The first column always represents the unmodified projection. Rank
    alternatives by the largest group MSE, requiring mean MSE to improve
    as well. No changes to the hidden transition or to activation widths.
    """
    low, high = bounds
    rows, steps = codes.copy(), scales.copy()
    masks = [groups == group for group in np.unique(groups)]
    width = inputs.shape[1]
    eye = np.eye(width, dtype=np.int16)
    changes = np.vstack((np.zeros_like(eye[:1]), eye, -eye))
    for row in range(len(rows)):
        goal = targets[:, row, None]
        for _ in range(3):
            bank = np.clip(rows[row] + changes, -127, 127)
            unscaled = inputs @ bank.T
            power = np.einsum("ij,ij->j", unscaled, unscaled)
            dot = goal[:, 0] @ unscaled
            gain = np.divide(dot, power, out=np.full_like(dot, steps[row]),
                             where=power > 0)
            gain = np.clip(gain, low[row], high[row]).astype(np.float32)
            gain[0] = steps[row]
            loss = np.square(unscaled * gain - goal)
            mean = loss.mean(axis=0)
            by_group = np.stack([loss[m].mean(axis=0) for m in masks])
            worst = by_group.max(axis=0)
            preserved = np.all(by_group <= by_group[:, :1], axis=0)
            viable = (mean < mean[0]) & preserved
            if not viable.any():
                break
            index = np.argmin(np.where(viable, worst, np.inf))
            rows[row] = bank[index]
            steps[row] = gain[index]
    return rows, steps
