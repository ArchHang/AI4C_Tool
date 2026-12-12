"""Check standalone pointwise, grouped, and contiguous signed dot-product paths."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from test_model_converter import ExportedModel, LIBRARY, TEST_BUILD_DIR
from test_model_general_graph import _q
from model_converter import convert_checkpoint, save_graph_checkpoint
from model_converter.graph_ir import parse_graph
from model_converter.loaders import load_checkpoint


def _run_variants(model, x, target="auto"):
    """Compile a single export twice so scheduling, scale selection and weights stay identical."""
    with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
        source = Path(tmp) / "pointwise.pth"
        package = Path(tmp) / "package"
        save_graph_checkpoint(model.eval(), x, source)
        spec = parse_graph(*load_checkpoint(source)[:2])
        convert_checkpoint(source, package, precision="both", runtime_target=target)
        variants = []
        for enabled in (0, 1):
            flags = ("-std=c11", "-fno-fast-math", f"-DNN_GRAPH_USE_POINTWISE={enabled}")
            binary = ExportedModel(package, spec, extra_flags=flags)
            try:
                outputs = [binary.run(x.numpy(), entry) for entry in ("run_fp32", "run_quantized")]
                variants.append(outputs)
            finally:
                binary.close()
        for generic, fast in zip(*variants):
            np.testing.assert_array_equal(generic.view(np.uint32), fast.view(np.uint32))
        return variants[1]


class PointwiseBackendTests(unittest.TestCase):
    @torch.no_grad()
    def test_grouped_2d_odd_channels_and_three_column_tail(self):
        # 15 positions cover an 8-lane group, a 4-lane group and three scalar outputs.
        torch.manual_seed(841)
        conv = nn.Conv2d(15, 21, 1, groups=3)
        model = nn.Sequential(conv, nn.ReLU6()).eval()
        x = torch.randn(1, 15, 3, 5)
        fp, quant = _run_variants(model, x)
        np.testing.assert_allclose(fp, model(x).numpy().ravel(), rtol=1e-6, atol=2e-6)

        # Integer matrix reference in group-major order, including per-output scales.
        inputs, step = _q(x.numpy().reshape(3, 5, 15))
        weights, scales = _q(conv.weight.numpy().reshape(21, 5), axis=1)
        dots = (weights.reshape(3, 7, 5) @ inputs).reshape(21, 15)
        expected = dots.astype(np.float32) * scales * step.item() + conv.bias.numpy()[:, None]
        np.testing.assert_allclose(quant, np.clip(expected, 0, 6).ravel(), rtol=1e-6, atol=2e-6)

    @torch.no_grad()
    def test_1d_branches_stride_padding_and_single_spatial_position(self):
        class Branches(nn.Module):
            def __init__(self):
                super().__init__()
                self.head = nn.Conv1d(17, 13, 1, bias=False)
                self.shift = nn.Conv1d(17, 13, 1, stride=2, padding=1)

            def forward(self, x):
                return torch.cat([self.head(nn.functional.adaptive_avg_pool1d(x, n))
                                  for n in (1, 5, 6, 8)] + [self.shift(x)], dim=2)

        torch.manual_seed(842)
        model = Branches().eval()
        x = torch.randn(1, 17, 13)
        fp, quant = _run_variants(model, x, target="portable")
        np.testing.assert_allclose(fp, model(x).numpy().ravel(), rtol=1e-6, atol=2e-6)
        self.assertTrue(np.isfinite(quant).all())

    def test_signed_dot_extremes_unaligned_and_capacity_limit(self):
        # Keep this probe independent of Torch so the helper's exact overflow contract is visible.
        source = r"""
#include "graph_int8_backend.h"

enum { MAX_TERMS = INT32_MAX / (127 * 127) };

static int8_t input[MAX_TERMS + 1];
static int8_t weights[MAX_TERMS + 3];

int main(void)
{
    if (graph_dot_s8(NULL, NULL, 0u) != 0) {
        return 1;
    }

    for (int32_t i = 0; i < MAX_TERMS; i++) {
        input[i + 1] = -127;
        weights[i + 3] = 127;
    }

    const int32_t value = graph_dot_s8(input + 1, weights + 3, MAX_TERMS);

    if (value != -MAX_TERMS * 127 * 127) {
        return 2;
    }

    int32_t sum = 0;

    for (size_t i = 0u; i < 65u; i++) {
        input[i + 1] = (int8_t)((int32_t)(i * 23u % 255u) - 127);
        weights[i + 3] = (int8_t)((int32_t)(i * 53u % 255u) - 127);
        sum += (int32_t)input[i + 1] * (int32_t)weights[i + 3];
        if (graph_dot_s8(input + 1, weights + 3, i + 1u) != sum) {
            return 3;
        }
    }

    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            app = Path(tmp) / "dot.exe"
            subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O3",
                            "-DGRAPH_ALLOW_SIMD=1", "-I", str(LIBRARY / "tools/model_converter"),
                            "-x", "c", "-", "-o", str(app)], input=source, text=True, check=True)
            subprocess.run([str(app)], check=True)


if __name__ == "__main__":
    unittest.main()
