"""Exercise attention placement, FP32 folding, mixed-precision export and Studio compression."""
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from test_model_converter import ExportedModel, LIBRARY, cnn_reference
from test_model_static_activation import reference as static_reference
from model_converter.cnn_features import FeatureVoiceCNN
from model_converter.repconv import RepVoiceCNN
from model_converter.schema import ConversionError, parse_spec
from model_studio.analysis import load_session
from model_studio.compression import prune_session, save_checkpoint
from model_studio.services import export_session
from model_studio.validation import build_model


class CNNFeatureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(132)
        self.temp = tempfile.TemporaryDirectory(dir=LIBRARY / "tests/python")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frames = np.random.default_rng(614).integers(0, 256, (12, 3, 67), dtype=np.uint8)
        self.calibration = self.root / "training.npz"
        np.savez(self.calibration, inputs=self.frames, labels=np.arange(len(self.frames)) % 3)

    def session(self, gap):
        model = FeatureVoiceCNN(3, 67, (3, 5, 5), 4, 3, residual_blocks=(True, False, True),
                                eca_kernel_size=3, global_average=gap).eval()
        with torch.no_grad():
            model.eca.weight.copy_(torch.tensor([[[1.25, -.5, 1.75]]]))
        path = self.root / ("gap.pth" if gap else "flatten.pth")
        torch.save(model.checkpoint(), path)
        return model, load_session(path, allow_inventory=False)

    @unittest.skipUnless(shutil.which("gcc"), "GCC is required for the compiled C comparison")
    def test_studio_and_compiled_c_match_training_graph_and_integer_references(self):
        for gap, policy in ((False, "dynamic"), (True, "static")):
            with self.subTest(head=gap, quantization=policy):
                model, session = self.session(gap)
                folder = self.root / policy
                result = export_session(session, folder, precision="both", activation_policy=policy,
                                        calibration_data=self.calibration if policy == "static" else None)
                manifest = result["manifest"]
                self.assertEqual(manifest["source_schema"], "cnn_voice_features_v1")
                self.assertEqual(manifest["channel_attention"]["kernel_size"], 3)
                self.assertEqual(manifest["folded_residual_blocks"], [True, False, True])
                self.assertEqual(manifest["parameter_bytes"], result["analysis"]["summary"]["deployed_parameter_bytes"])
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 result["analysis"]["summary"]["total_parameters"])
                layer = next(row for row in result["analysis"]["layers"] if row["op"] == "ECA1d")
                self.assertEqual((layer["parameters"], layer["weight_bytes"], layer["macs"]), (3, 12, 15))
                compiled = ExportedModel(folder, session.spec)
                try:
                    floating = self.frames.astype(np.float32) / np.float32(255)
                    with torch.no_grad():
                        expected = model(torch.from_numpy(floating)).numpy()
                    for frame, x, scores in zip(self.frames, floating, expected):
                        np.testing.assert_allclose(compiled.run(x, "run_fp32"), scores, rtol=1e-5, atol=2e-6)
                        oracle = (cnn_reference(session.spec, frame) if policy == "dynamic" else
                                  static_reference(session.spec, frame, manifest)[1])
                        np.testing.assert_array_equal(compiled.run(frame), oracle)
                finally:
                    compiled.close()

    def test_pruned_attention_checkpoint_rebuilds_with_new_channel_neighbours(self):
        for gap in (False, True):
            _, original = self.session(gap)
            for method in ("structured", "reconstruction"):
                with self.subTest(head=gap, method=method):
                    pruned, _ = prune_session(original, .4, method, data_path=self.calibration, max_samples=12)
                    self.assertLess(pruned.spec.dimensions["conv_shapes"][-1][0], 5)
                    path = self.root / f"{method}_{gap}.pth"
                    save_checkpoint(pruned, path)
                    restored = load_session(path, allow_inventory=False)
                    with torch.no_grad():
                        x = torch.from_numpy(self.frames.astype(np.float32)) / 255
                        torch.testing.assert_close(build_model(pruned)(x), build_model(restored)(x))
                    self.assertEqual(restored.spec.dimensions["eca_kernel_size"], 3)

    @unittest.skipUnless(shutil.which("gcc"), "GCC is required for the compiled C comparison")
    def test_parallel_branches_residuals_and_attention_export_and_roundtrip(self):
        for gap, policy in ((False, "dynamic"), (True, "static")):
            with self.subTest(global_average=gap, quantization=policy):
                model = RepVoiceCNN(3, 67, (3, 5, 5), 6, 3, residual_blocks=(True, False, True),
                                    eca_kernel_size=5, global_average=gap).eval()
                with torch.no_grad():
                    for bn in (module for module in model.modules() if isinstance(module, torch.nn.BatchNorm1d)):
                        bn.weight.uniform_(-.8, 1.2)
                        bn.bias.uniform_(-.2, .4)
                        bn.running_mean.normal_()
                        bn.running_var.uniform_(.4, 2.)
                graph = model.checkpoint()
                path = self.root / (policy + ".pth")
                torch.save(graph, path)
                session = load_session(path, allow_inventory=False)
                folded_path = self.root / ("folded_" + path.name)
                save_checkpoint(session, folded_path)
                restored = load_session(folded_path, allow_inventory=False)
                for name, weights in session.spec.arrays.items():
                    np.testing.assert_array_equal(weights, restored.spec.arrays[name])
                folder = self.root / policy
                manifest = export_session(restored, folder, precision="both", activation_policy=policy,
                                          calibration_data=self.calibration if gap else None)["manifest"]
                self.assertEqual(manifest["source_schema"], "cnn_voice_rep_features_v1")
                self.assertIn("branch_folding", manifest)
                self.assertEqual(manifest["folded_residual_blocks"], [True, False, True])
                self.assertEqual(manifest["channel_attention"]["kernel_size"], 5)
                self.assertEqual(session.metadata["source_training_parameters"], sum(p.numel() for p in model.parameters()))
                compiled = ExportedModel(folder, restored.spec)
                try:
                    floating = self.frames.astype(np.float32) / np.float32(255)
                    with torch.inference_mode():
                        expected = model(torch.from_numpy(floating)).numpy()
                    for codes, x, logits in zip(self.frames, floating, expected):
                        np.testing.assert_allclose(compiled.run(x, "run_fp32"), logits, rtol=1e-5, atol=3e-6)
                        oracle = (static_reference(restored.spec, codes, manifest)[1] if gap
                                  else cnn_reference(restored.spec, codes))
                        np.testing.assert_array_equal(compiled.run(codes), oracle)
                finally:
                    compiled.close()
                for invalid in ({"schema": "cnn_voice_rep_v1"}, {"residual_blocks": [True] * 3},
                                {"folded_residual_blocks": [False] * 3}):
                    with self.assertRaises(ConversionError):
                        parse_spec(graph["state_dict"], {**graph["metadata"], **invalid})
