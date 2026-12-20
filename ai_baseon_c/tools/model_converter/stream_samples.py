"""Explicit recording boundaries for compiled host checks and weight fitting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import zipfile

import numpy as np

from . import input_data
from .model_types import ConversionError


@dataclass(frozen=True)
class StreamSamples:
    """One (reset flag, valid time steps) pair for each ordered input block."""

    controls: np.ndarray

    @property
    def ids(self) -> np.ndarray:
        """Zero-based sequence ID for each block, in file order."""
        return np.cumsum(self.controls[:, 0], dtype=np.int64) - 1

    @property
    def tail(self) -> np.ndarray:
        """Last quarter of each recording by blocks, including its final one."""
        lengths = np.bincount(self.ids)
        ends = np.cumsum(lengths)
        first = ends - (lengths + 3) // 4
        return np.arange(len(self.controls)) >= first[self.ids]

    def describe(self) -> dict:
        """Summarize the actual lengths without storing the data itself."""
        steps = self.controls[:, 1].astype(np.int64)
        lengths = np.add.reduceat(steps, np.flatnonzero(self.controls[:, 0]))
        return dict(
            sequences=len(lengths), total_steps=int(steps.sum()),
            longest_steps=int(lengths.max()),
            control_sha256=hashlib.sha256(self.controls.tobytes()).hexdigest(),
        )

    def holdout(self) -> np.ndarray:
        """Reserve whole sequences. Never reuse the tail of a fitted stream."""
        ids = self.ids
        if ids.size == 0 or ids[-1] < 3:
            raise ConversionError("Stream matching requires at least 4 sequences")
        mask = ids % 4 == 3
        continued = self.controls[:, 0] == 0
        if not np.any(~mask & continued) or not np.any(mask & continued):
            raise ConversionError(
                "Both stream fitting and holdout need consecutive blocks")
        return mask


def _vector(archive: zipfile.ZipFile, key: str, count: int) -> np.ndarray:
    """Check the bounded NPY header before materializing any user array."""
    info = archive.getinfo(key + ".npy")
    with archive.open(info) as source:
        shape, dtype = input_data._read_numpy_header(source, info.file_size)
        if (shape != (count,) or dtype.kind not in "bui"
                or info.file_size != source.tell() + count * dtype.itemsize):
            raise ConversionError(
                f"{key} must have one integer per block. For calibration, "
                "set calibration_samples to cover the complete file.")
        payload = source.read()
    return np.frombuffer(payload, dtype=dtype, count=count)


def load(path: Path, count: int, plan) -> StreamSamples | None:
    """Read only after input_data has validated capacities and duplicates."""
    streaming = plan.options.usage == "stream"
    message = ("Continuous replay requires .npz with stream_start[N] "
               "(1 resets state, 0 continues).")
    if path.suffix.lower() != ".npz":
        if streaming:
            raise ConversionError(message)
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            keys = set(archive.namelist())
            if not streaming:
                if keys.intersection(("stream_start.npy", "stream_steps.npy")):
                    raise ConversionError("Stream metadata requires --usage stream")
                return None
            if "stream_start.npy" not in keys:
                raise ConversionError(message)
            member = archive.getinfo("inputs.npy")
            with archive.open(member) as source:
                shape, _ = input_data._read_numpy_header(source, member.file_size)
            if shape[0] != count:
                raise ConversionError(
                    "Stream calibration cannot truncate recordings. Increase "
                    "calibration_samples to cover every block.")
            starts = _vector(archive, "stream_start", count)
            if count == 0 or starts[0] != 1 or np.any((starts != 0) & (starts != 1)):
                raise ConversionError(message)
            stream = plan.memory["streaming"]
            low, high = stream["min_steps"], stream["max_steps"]
            steps = np.full(count, high, dtype=np.uint32)
            if "stream_steps.npy" in keys:
                steps = _vector(archive, "stream_steps", count)
                if steps.dtype.kind == "b" or np.any(steps < low) or np.any(steps > high):
                    raise ConversionError(f"stream_steps must be in [{low}, {high}]")
    except ConversionError:
        raise
    except (KeyError, OSError, EOFError, ValueError, RuntimeError,
            zipfile.BadZipFile) as exc:
        raise ConversionError(f"Invalid stream controls: {exc}") from exc
    controls = np.empty((count, 2), dtype=np.uint32)
    controls[:, 0], controls[:, 1] = starts, steps
    return StreamSamples(controls)
