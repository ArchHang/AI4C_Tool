"""Repeatable desktop workloads. Run once per source tree on the same idle host."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
import tkinter as tk
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


def _measure(action, runs: int) -> float:
    """Return median milliseconds after an untimed warm-up."""
    action()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        action()
        samples.append((time.perf_counter() - start) * 1000)
    return median(samples)


def _canvas() -> dict:
    """Measure Tk item updates alone, without display refresh or OS input events."""
    from model_studio.gui import ModelStudio

    root = tk.Tk()
    root.withdraw()
    app = ModelStudio(root)
    try:
        canvas = tk.Canvas(root, highlightthickness=0)
        canvas.place(x=0, y=0, width=720, height=480)
        root.update_idletasks()
        app.graph = canvas
        layers = [dict(name=f"encoder.stages.12.block.3.squeeze_and_excitation.conv{i}",
                       op="Conv2d", macs=100, parameters=10, input_shape=[1, 64, 4, 4],
                       output_shape=[1, 128, 2, 2]) for i in range(500)]
        app.analysis = dict(summary={"macs": 50000}, layers=layers)
        app.visible_layers = list(range(len(layers)))
        app._draw_graph()

        def scroll() -> None:
            for row in range(200):
                canvas.yview_moveto(row / len(layers))
                app._paint_rows()
                app.selected_layer = row + 1
                app._paint_rows()

        elapsed = _measure(scroll, 3)
        return dict(median_ms=elapsed, items=len(canvas.find_all()),
                    viewport=[canvas.winfo_width(), canvas.winfo_height()])
    finally:
        app.close()


def _inventory() -> dict:
    """Include validation and statistics, excluding disk I/O and model creation."""
    from model_studio.analysis import ModelSession, analyze_session

    torch.manual_seed(345)
    weights = {f"w{i}": torch.randn(128, 512, 3, 3) for i in range(16)}
    for tensor in weights.values():
        tensor.view(-1)[::37] = 0
    session = ModelSession(None, "", weights, {}, None)
    elapsed = _measure(lambda: analyze_session(session), 9)
    rows = analyze_session(session)["tensors"]
    for item, tensor in zip(rows, weights.values()):
        ref = tensor.double().numpy()
        np.testing.assert_allclose([item["mean"], item["std"]], [ref.mean(), ref.std()],
                                   rtol=1e-12, atol=1e-14)
        if item["zero_elements"] != np.count_nonzero(ref == 0):
            raise AssertionError("Incorrect zero count")
    return dict(median_ms=elapsed, weights=sum(t.numel() for t in weights.values()))


def _evidence(action: str, report: dict) -> str:
    """Hash numerical evidence only. Host time and ranking can change between runs."""
    if action == "--compare":
        rows = report["candidates"]
        if len(rows) != 3 or any(r["status"] != "measured" for r in rows):
            raise AssertionError("Expected measured FP32, dynamic INT8 and INT16 results")
        data = [(r["candidate"], r["acceptance"], r["evidence"]) for r in rows]
    else:
        data = [report["inputs_sha256"], report["output_error"], report["first_observed_difference"],
                [(r["index"], r["end"], r.get("error")) for r in report["layers"]]]
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _host(root: Path, runs: int) -> dict:
    """Time fresh requests with no shared build directory or precomputed inference scores."""
    from model_converter import host_check, workflow
    from model_converter.graph_ir import save_graph_checkpoint
    from model_converter.loaders import load_checkpoint
    from model_converter.schema import parse_spec

    torch.manual_seed(493)
    model = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                          nn.Flatten(), nn.Linear(16, 6)).eval()
    inputs = torch.rand(12, 3, 32, 32)
    path = root / "model.pth"
    save_graph_checkpoint(model, inputs[:1], path)
    np.savez(root / "inputs.npz", inputs=inputs.numpy(), reference=model(inputs).detach().numpy())
    state, metadata, _ = load_checkpoint(path)
    spec = parse_spec(state, metadata)
    settings = dict(precision="int8", verify_data=root / "inputs.npz")
    result = {}
    for action in ("--diagnose", "--compare"):
        timings, evidence = [], set()
        for _ in range(runs):
            with patch.object(host_check, "_command", wraps=host_check._command) as calls:
                start = time.perf_counter()
                report = workflow.experiment(action, spec, settings)
                timings.append(time.perf_counter() - start)
            builds = sum(any(Path(arg).name == "model.c" for arg in call.args[0])
                         for call in calls.call_args_list)
            evidence.add((builds, _evidence(action, report)))
        if len(evidence) != 1:
            raise AssertionError(f"Inconsistent results across {action} requests")
        builds, fingerprint = evidence.pop()
        result[action[2:]] = dict(median_s=median(timings), trials_s=timings, model_builds=builds,
                                  evidence_sha256=fingerprint)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, default=Path(__file__).resolve().parents[2] / "tools",
                        help="Import this trusted checkout's ai_baseon_c/tools directory")
    parser.add_argument("--runs", type=int, default=3, help="Fresh requests per host workflow")
    args = parser.parse_args()
    if args.runs < 1 or not (args.tools / "model_studio/gui.py").is_file():
        parser.error("Provide a tools directory and a positive run count.")
    sys.path.insert(0, str(args.tools.resolve()))
    from ai4c_version import VERSION

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="ai4c-studio-") as folder:
        result = dict(version=VERSION, canvas=_canvas(), inventory=_inventory(),
                      host=_host(Path(folder), args.runs))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
