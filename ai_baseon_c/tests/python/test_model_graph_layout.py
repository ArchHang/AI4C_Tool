"""Compile layouts that connect ordinary image features to a recurrent sequence."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from test_model_general_graph import _affine, _q, compiled
from model_converter.graph_ir_ops import infer_shape, MAX_ELEMENTS
from model_converter.schema import ConversionError


class ImageSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(2, 3, 1)
        self.recurrent = nn.RNN(12, 4, batch_first=True)
        self.head = nn.Linear(4, 3)

    def forward(self, image):
        features = self.encoder(image)
        # Keep a distinct view of the original channels-first tensor live across permutation.
        original = features.reshape(1, 5, 12)
        columns = features.permute(0, 3, 2, 1).reshape(1, 5, 12)
        states, _ = self.recurrent(original + columns)
        return self.head(states[:, -1, :])


def _quantized_hybrid(net, image):
    params = {key: value.detach().numpy() for key, value in net.named_parameters()}
    xq, xs = _q(image)
    wq, ws = _q(params["encoder.weight"], axis=(1, 2, 3))
    conv = F.conv2d(torch.from_numpy(xq).double(), torch.from_numpy(wq).double()).float().numpy()
    features = conv * ws.reshape(1, 3, 1, 1) * xs + params["encoder.bias"].reshape(1, 3, 1, 1)
    time_rows = features.reshape(5, 12) + features.transpose(0, 3, 2, 1).reshape(5, 12)
    hidden = np.zeros(4, np.float32)
    for row in time_rows:
        hidden = np.tanh(_affine(row, params["recurrent.weight_ih_l0"], params["recurrent.bias_ih_l0"])
                         + _affine(hidden, params["recurrent.weight_hh_l0"], params["recurrent.bias_hh_l0"]))
    return _affine(hidden, params["head.weight"], params["head.bias"])


class LayoutTests(unittest.TestCase):
    def test_concat_axes_aliases_and_reused_views(self):
        class Branches(nn.Module):
            def forward(self, image):
                # Nonsquare inputs expose channel-order errors after the transpose.
                a = image.transpose(2, 3)
                b = torch.concat((a, a + a), axis=-1)
                c = torch.concatenate([b, a, b], dim=3)
                d = torch.cat((c, c), dim=1)
                return torch.cat((d, d))

        model = Branches().eval()
        image = torch.arange(24).reshape(1, 2, 3, 4).float() - 11
        with tempfile.TemporaryDirectory() as tmp:
            with compiled(model, image, Path(tmp), "fp32") as binary:
                expected = model(image).numpy().ravel()
                np.testing.assert_array_equal(binary.run(image.numpy(), "run_fp32"), expected)

    def test_concat_rejects_invalid_checkpoint_shapes_and_axes(self):
        for shapes, axis in (([], 0), ([[1, 2], [2, 1]], 0), ([[1], [1, 1]], 0),
                             ([[1, 2]], True), ([[1]], 1), ([[1, MAX_ELEMENTS], [1, 1]], 1)):
            with self.subTest(shapes=shapes, axis=axis), self.assertRaises(ConversionError):
                infer_shape("concat", shapes, {"dim": axis}, {})

    def test_residual_image_layout_to_recurrent_sequence(self):
        torch.manual_seed(311)
        model = ImageSequence().eval()
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            shape = (1, 2, 4, 5)
            with compiled(model, torch.zeros(shape), Path(tmp)) as binary:
                for image in (torch.arange(40).reshape(shape).float() / 13 - 1, torch.randn(shape)):
                    scores = binary.run(image.numpy(), "run_fp32")
                    quantized = binary.run(image.numpy(), "run_quantized")
                    np.testing.assert_allclose(scores, model(image).numpy().ravel(), atol=2e-6)
                    np.testing.assert_allclose(quantized, _quantized_hybrid(model, image.numpy()), atol=3e-6)

    def test_rank_four_permutations_with_contiguous_tail_and_singleton_axis(self):
        class Transposed(nn.Module):
            def forward(self, x):
                return x.transpose(1, 2).squeeze(0).unsqueeze(0)

        # Transpose keeps the last axis contiguous, so each permutation copies a run.
        shape = (1, 2, 3, 4)
        sample = torch.arange(24).reshape(shape).float()
        with tempfile.TemporaryDirectory() as tmp:
            model = Transposed().eval()
            with compiled(model, sample, Path(tmp), "fp32") as binary:
                want = model(sample).reshape(-1).numpy()
                np.testing.assert_array_equal(binary.run(sample.numpy(), "run_fp32"), want)


if __name__ == "__main__":
    unittest.main()
