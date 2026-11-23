"""Training graph semantics, feature checkpoint normalization and rejection cases."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_converter.cnn_features import FeatureVoiceCNN
from model_converter.schema import ConversionError, normalize_cnn_checkpoint, parse_spec


class FeatureSchemaTests(unittest.TestCase):
    def test_folded_graph_matches_original_and_normalizes_once(self):
        torch.manual_seed(934)
        for gap, kernel in ((False, 0), (True, 1), (False, 5), (True, 9)):
            with self.subTest(gap=gap, kernel=kernel), torch.inference_mode():
                model = FeatureVoiceCNN(3, 63, [3, 5, 5], 7, 4, residual_blocks=(True, False, True),
                                        eca_kernel_size=kernel, global_average=gap).eval()
                for index in (1, 5, 9):
                    bn = model.features[index]
                    bn.eps = .007
                    bn.weight.normal_()
                    bn.bias.normal_()
                    bn.running_mean.normal_()
                    bn.running_var.uniform_(.2, 2.)
                checkpoint = model.checkpoint()
                state, options = checkpoint["state_dict"], checkpoint["metadata"]
                spec = parse_spec(state, options)
                normalized, metadata = normalize_cnn_checkpoint(state, options)
                self.assertNotIn("residual_blocks", metadata)
                self.assertEqual(metadata["folded_residual_blocks"], [True, False, True])
                self.assertEqual(metadata["source_training_parameters"], sum(p.numel() for p in model.parameters()))
                reread = parse_spec(normalized, metadata)
                self.assertEqual(spec.dimensions, reread.dimensions)
                for key, values in spec.arrays.items():
                    np.testing.assert_array_equal(values, reread.arrays[key])

                inputs = torch.randn(3, 3, 63)
                features = inputs
                for layer in range(3):
                    weight = torch.from_numpy(spec.arrays[f"conv{layer}_weight"])
                    bias = torch.from_numpy(spec.arrays[f"conv{layer}_bias"])
                    features = F.max_pool1d(F.relu(F.conv1d(features, weight, bias)), 2)
                if kernel:
                    # Independent channel-by-channel dot products also check the tap orientation.
                    taps = torch.from_numpy(spec.arrays["eca_weight"])
                    padded = F.pad(features.mean(-1), (kernel // 2, kernel // 2))
                    gates = (padded.unfold(-1, kernel, 1) * taps).sum(-1).sigmoid()
                    features = features * gates.unsqueeze(-1)
                if gap:
                    features = features.mean(-1)
                actual = model.fc2(model.fc1(features.flatten(1)))
                torch.testing.assert_close(actual, model(inputs), rtol=1e-5, atol=5e-6)

    def test_invalid_source_and_deployment_declarations(self):
        model = FeatureVoiceCNN(2, 64, [2, 3, 3], 4, 2, residual_blocks=(True, False, False),
                                eca_kernel_size=3)
        checkpoint = model.checkpoint()
        state, options = checkpoint["state_dict"], checkpoint["metadata"]
        for overrides in ({"residual_blocks": [1, False, False]}, {"residual_blocks": [False, True, False]},
                          {"eca_kernel_size": 0}, {"eca_kernel_size": 5}, {"eca_kernel_size": True},
                          {"head_pooling": "median"}, {"folded_residual_blocks": [False] * 3},
                          {"source_schema": "cnn_voice_rep_v1"}, {"schema": "cnn_voice_v1"}):
            with self.subTest(overrides=overrides), self.assertRaises(ConversionError):
                parse_spec(state, {**options, **overrides})
        for value in (torch.tensor([float("nan")]).expand(1, 1, 3), torch.zeros(3),
                      torch.zeros(1, 1, 3, dtype=torch.int8)):
            with self.subTest(gate=value), self.assertRaises(ConversionError):
                parse_spec({**state, "eca.weight": value}, options)
        overflow = dict(state)
        overflow["features.1.weight"] = torch.full((2,), torch.finfo(torch.float32).max)
        overflow["features.0.weight"] = torch.full((2, 2, 5), 5.0)
        with self.assertRaisesRegex(ConversionError, "folding overflowed"):
            parse_spec(overflow, options)
        folded, metadata = normalize_cnn_checkpoint(state, options)
        for bad_schema in ("lstm_ifgo_v1", "rnn_tanh_v1", "cnn_voice_rep_v1", None):
            with self.subTest(bad_schema=bad_schema), self.assertRaises(ConversionError):
                parse_spec(folded, {**metadata, "schema": bad_schema})
        residual_only = FeatureVoiceCNN(2, 64, [2, 3, 3], 4, 2, residual_blocks=(True, False, False))
        with self.assertRaises(ConversionError):
            parse_spec(residual_only.state_dict(), {}, architecture="auto")
        with self.assertRaises(ConversionError):
            parse_spec(residual_only.state_dict(), {"input_length": 64}, architecture="cnn")
        # With GAP the classifier's shape cannot reveal a missing temporal input length.
        gap_checkpoint = FeatureVoiceCNN(2, 64, (2, 3, 3), 4, 2, global_average=True).checkpoint()
        del gap_checkpoint["metadata"]["input_length"]
        with self.assertRaisesRegex(ConversionError, "input_length"):
            parse_spec(gap_checkpoint["state_dict"], gap_checkpoint["metadata"])
        explicit = parse_spec(gap_checkpoint["state_dict"], gap_checkpoint["metadata"], input_length=64)
        self.assertEqual(explicit.dimensions["input_length"], 64)


if __name__ == "__main__":
    unittest.main()
