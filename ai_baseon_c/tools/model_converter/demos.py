"""Deterministic offline examples built from synthetic patterns, with known answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

from ai4c_version import VERSION
from .api import convert_checkpoint
from .c_layout import render_c
from .graph_ir import save_graph_checkpoint
from .model_types import ConversionError
from .publication import staged_export

TOLERANCE = 0.01


def _samples(name: str) -> tuple[np.ndarray, dict]:
    if name == "image":
        first = np.zeros((1, 4, 4), dtype=np.float32)
        first[:, 1, :] = 1
        second = first.swapaxes(-1, -2)
        io = dict(layout="NCHW", channels=["gray"], labels=["horizontal", "vertical"],
                  mean=[0], std=[255], unit="gray level")
    elif name == "sensor":
        first = np.array([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.float32)
        second = first[:, ::-1]
        io = dict(layout="NCT", channels=["level"], labels=["rising", "falling"],
                  mean=[0], std=[100], unit="percent")
    else:
        raise ConversionError("Choose image or sensor")
    return np.stack([first, second, first * 0.5, second * 0.5]), io


def _example(x: np.ndarray, scores: np.ndarray) -> str:
    inputs = ", ".join(f"{int(xi)}.0f" for xi in x.flat)
    return render_c(f"""/* 首个非零样本已归一化。分别调用浮点与量化入口，独立核对两个输出。 */
#include "model.h"

#include <math.h>
#include <stdio.h>

static ai_model_workspace_t workspace;
static const float input[AI_MODEL_INPUT_ELEMENTS] = {{{inputs}}};
static const float expected[2] = {{{scores[0]:.2f}f, {scores[1]:.2f}f}};

/** @brief 同时拒绝非有限值和超出容差的结果。 */
static int check_scores(const char *entry, const float *actual)
{{
    printf("%s float32 input, expected %.2f %.2f, actual %.6f %.6f\\n",
           entry, expected[0], expected[1], actual[0], actual[1]);

    for (size_t i = 0; i < 2u; i++) {{
        if (!(fabsf(actual[i] - expected[i]) <= {TOLERANCE}f)) {{
            return 1;
        }}
    }}

    return 0;
}}

/** @brief 在同一工作区顺序运行两个入口。 */
int main(void)
{{
    float output[AI_MODEL_OUTPUT_ELEMENTS];
    int failed = 0;

    if (ai_model_init(&workspace, sizeof(workspace)) != 0) {{
        return 1;
    }}

    if (ai_model_run_fp32(input, AI_MODEL_INPUT_ELEMENTS, output, 2u, &workspace) != 0) {{
        return 1;
    }}

    failed = check_scores("ai_model_run_fp32", output);

    if (ai_model_run_quantized(input, AI_MODEL_INPUT_ELEMENTS, output, 2u, &workspace) != 0) {{
        return 1;
    }}

    return failed | check_scores("ai_model_run_quantized", output);
}}
""")


def build(name: str, destination: Path) -> dict:
    """Export both C entries, running host checks only when GCC is available."""
    x, io = _samples(name)
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    # Four active cells give score 1. Only the two image bars have an overlap.
    weights = x[:2].reshape(2, -1) / 4
    reference = x.reshape(len(x), -1) @ weights.T
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(weights.shape[1], 2, bias=False)
    layer.weight = nn.Parameter(torch.from_numpy(weights), requires_grad=False)
    model = nn.Sequential(nn.Flatten(), layer).eval()
    with staged_export(destination) as root:
        save_graph_checkpoint(model, torch.from_numpy(x[:1]), root / "model.pth")
        np.savez(root / "samples.npz", inputs=x, labels=labels, reference=reference)
        np.savez(root / "wrong_order.npz", inputs=x[[1, 0, 3, 2]], labels=labels)
        (root / "io.json").write_text(json.dumps(io, indent=2) + "\n", encoding="utf-8")
        checks = {}
        if shutil.which("gcc"):
            checks = dict(verify_data=root / "samples.npz", verify_max_abs=TOLERANCE,
                          verify_min_accuracy=1.0)
        manifest = convert_checkpoint(
            root / "model.pth", root / "c99", precision="both", bundle_runtime=True,
            runtime_target="portable", io_contract=io, **checks,
        )
        (root / "c99" / "example.c").write_text(_example(x[0], reference[0]), encoding="utf-8")
        checked = manifest.get("host_check")
        if checks and (not checked or checked["entry"] != "run_quantized"
                       or checked["fp32_vs_reference"]["max_abs"] > TOLERANCE
                       or checked["fp32_c"]["correct"] != len(x)):
            raise ConversionError("Dual-entry check failed")
        report = dict(version=VERSION, demo=name, status="host_verified" if checks else "preview",
                      tolerance=TOLERANCE, first_input=x[0].tolist(), expected=reference.tolist(),
                      labels=labels.tolist(), acceptance=manifest["acceptance"])
        (root / "demo.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(args: list[str]) -> int:
    """Run the same example from source or the packaged application."""
    parser = argparse.ArgumentParser(prog="--demo", allow_abbrev=False)
    parser.add_argument("name", choices=("image", "sensor"))
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args(args)
    try:
        report = build(options.name, options.output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report))
    return 0
