"""Reproduce the CPU coordinate sweep and off/compact decoder comparison.

Run from the project root with Python, PyTorch, NumPy and GCC on PATH.
The JSON goes to stdout. All generated checkpoints and binaries are temporary.
"""

import argparse
from contextlib import ExitStack
import ctypes as ct
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn.functional import interpolate

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))
from test_model_converter import ExportedModel, TEST_BUILD_DIR
from model_converter import convert_checkpoint, save_graph_checkpoint
from model_converter.graph_resize import _axis
from model_studio.analysis import load_session


def _coordinates(count: int) -> dict:
    """Validate exported axis data against full contiguous CPU images."""
    torch.manual_seed(45)
    rng = np.random.default_rng(28)
    worst = {"nearest": 0., "linear": 0.}
    for trial in range(count):
        rank = 1 if trial % 4 == 0 else 2
        shape = list(map(int, rng.integers(1, 42, rank)))
        mode = ("nearest", "nearest-exact", "linear" if rank == 1 else "bilinear")[trial % 3]
        nearest = mode.startswith("nearest")
        align = None if nearest else bool(rng.integers(0, 2))
        fixed = trial % 7 == 0
        size = list(map(int, rng.integers(1, 80, rank))) if fixed else None
        scales = None
        if not fixed:
            scales = []
            for n in shape:
                # Include ratios that round down to identity or exactly twice the input.
                scale = rng.choice([1, 1.1, 2, 3.3, 1.5, 2.1, 0.45, 1 + .96 / n,
                                    2 + .96 / n, rng.uniform(.5, 3.2)])
                scales.append(max(1.01 / n, float(scale)))
        attrs = dict(size=size, scale_factor=scales, mode=mode, align_corners=align,
                     recompute_scale_factor=None if fixed else trial % 5 == 0)
        x = torch.randn(1, (1, 2, 3, 5)[(trial // 3) % 4], *shape)
        expected = interpolate(x, **attrs)
        if rank == 1:
            x, expected = x.unsqueeze(2), expected.unsqueeze(2)
        actual = x.numpy()
        for axis in (1, 0):
            n = x.shape[axis + 2]
            idx, weight = _axis(attrs, axis, n, expected.shape[2:])
            left = actual.take(idx, axis=axis + 2)
            if nearest:
                actual = left
                continue
            right = actual.take(np.minimum(idx + 1, n - 1), axis=axis + 2)
            if axis == 0:
                weight = weight[:, None]
            actual = left * (1 - weight) + right * weight
        error = float(np.max(np.abs(actual - expected.numpy())))
        if not np.isfinite(error) or error > (0. if nearest else 1.5e-6):
            raise AssertionError((trial, shape, attrs, error))
        group = "nearest" if nearest else "linear"
        worst[group] = max(worst[group], error)
    return {"cases": count, "max_abs": worst}


def _timer(model: ExportedModel, x: np.ndarray, entry: str):
    """Time the public C API including status checks. Exclude setup and allocation."""
    output = np.empty(model.dimensions["num_classes"], np.float32)
    run = getattr(model.library, "ai_model_" + entry)
    args = x.ctypes.data, x.size, output.ctypes.data, output.size, ct.byref(model.workspace)

    def timed(repeats):
        start = perf_counter_ns()
        for _ in range(repeats):
            if run(*args):
                raise RuntimeError("C inference failed during measurement")
        return (perf_counter_ns() - start) / (repeats * 1000)

    return timed


def _measure(root: Path, model: nn.Module, x: torch.Tensor, kernel: int, mode: str) -> dict:
    """Use the same serialized weights, frames, and calibration for both builds."""
    file = root / "graph.pth"
    save_graph_checkpoint(model, x, file)
    precision = "fp32" if mode == "fp32" else "int8"
    options = dict(precision=precision, q28=precision == "int8")
    if mode == "static":
        path = root / "calibration.npy"
        np.save(path, torch.randn(16, *x.shape[1:]).numpy())
        options.update(activation_policy="static", calibration_data=path)
    with ExitStack() as stack:
        native = []
        for policy in ("off", "compact"):
            directory = root / f"{kernel}_{mode}_{policy}"
            info = convert_checkpoint(file, directory, resize_policy=policy, **options)
            module = ExportedModel(directory, load_session(file).spec, precision, ("-std=c11",))
            stack.callback(module.close)
            native.append(module)
        entry = "run_fp32" if mode == "fp32" else "run_quantized"
        worst = 0.
        for frame in (x, -x, 0 * x, *(torch.randn_like(x) for _ in range(9))):
            plain, compact = [c.run(frame.numpy(), entry) for c in native]
            np.testing.assert_array_equal(plain.view("u4"), compact.view("u4"))
            expected = model(frame).numpy().ravel()
            worst = max(worst, float(np.max(np.abs(plain - expected))))
            if mode == "fp32":
                np.testing.assert_allclose(plain, expected, atol=2e-6, rtol=1e-6)

        timers = [_timer(c, x.numpy(), entry) for c in native]
        repeats = max(2, round(4000 / max(timer(8) for timer in timers)))
        samples = [[], []]
        for j in range(25):
            for i in (j % 2, (j + 1) % 2):
                samples[i].append(timers[i](repeats))
        return {"kernel": kernel, "mode": mode, "max_abs_vs_torch": worst,
                "saved_macs": next(iter(info["resize"].values()))["saved_macs"],
                "repeats": repeats, **{
                    key: {"median_us": round(median(samples[i]), 2),
                          "workspace_bytes": ct.sizeof(native[i].workspace)}
                    for i, key in enumerate(("off", "compact"))
                }}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=12500)
    args = parser.parse_args()
    if args.cases < 0:
        parser.error("--cases must be nonnegative")
    torch.set_num_threads(1)
    report = {"torch": str(torch.__version__), "coordinates": _coordinates(args.cases), "models": []}
    torch.manual_seed(170)
    x = torch.randn(1, 3, 12, 16)
    with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as folder:
        for kernel in (1, 3):
            model = nn.Sequential(nn.Conv2d(3, 24, 1), nn.Upsample(scale_factor=2),
                                  nn.Conv2d(24, 8, kernel, padding=kernel // 2),
                                  nn.Conv2d(8, 4, 1)).eval()
            for mode in ("fp32", "dynamic", "static"):
                report["models"].append(_measure(Path(folder), model, x, kernel, mode))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
