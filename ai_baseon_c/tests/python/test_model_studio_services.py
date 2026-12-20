"""Export boundaries and provenance, independent of a compiler or desktop."""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
from model_converter.schema import ConversionError
from model_converter.cli import convert_checkpoint
from model_studio.analysis import analyze_session, load_session
from model_studio.compression import prune_session
from model_studio.services import export_session, state_digest, write_analysis_report


def small_cnn_state():
    torch.manual_seed(541)
    stages = []
    inputs, width = 1, 64
    for outputs in (3, 4, 5):
        stages.extend((nn.Conv1d(inputs, outputs, 5), nn.BatchNorm1d(outputs), nn.ReLU(), nn.MaxPool1d(2)))
        inputs, width = outputs, (width - 4) // 2
    state = {"model." + name: value for name, value in nn.Sequential(*stages, nn.Flatten()).state_dict().items()}
    state.update({"fc1." + name: value for name, value in nn.Linear(width * inputs, 6).state_dict().items()})
    state.update({"fc2." + name: value for name, value in nn.Linear(6, 3).state_dict().items()})
    return state


class ServicesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".studio-services-", dir=Path(__file__).parent)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / "source.pth"
        torch.save({"state_dict": small_cnn_state(), "metadata": {"input_length": 64}}, self.source)
        self.original_bytes = self.source.read_bytes()
        self.session = load_session(self.source)

    def tearDown(self):
        self.temporary.cleanup()

    def test_exports_candidate_not_original_and_provenance(self):
        candidate, _ = prune_session(self.session, 0.5)
        destination = self.directory / "export"
        result = export_session(candidate, destination, precision="both")
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["dimensions"], candidate.spec.dimensions)
        self.assertNotEqual(manifest["dimensions"], self.session.spec.dimensions)
        self.assertIsNone(manifest["checkpoint_sha256"])
        provenance = manifest["studio_provenance"]
        self.assertEqual(provenance["source_checkpoint_sha256"], self.session.sha256)
        self.assertEqual(provenance["candidate_state_sha256"], state_digest(candidate))
        self.assertNotEqual(state_digest(candidate), state_digest(self.session))
        self.assertTrue(provenance["changes"])
        self.assertEqual(manifest["quality_status"], "not_evaluated")
        self.assertEqual(manifest["target_performance"], "not_measured")
        self.assertEqual(result["analysis"]["summary"], manifest["studio_analysis"])
        self.assertIn('"runtime/cnn.h"', (destination / "model.c").read_text(encoding="utf-8"))
        readme = (destination / "README.txt").read_text(encoding="utf-8")
        self.assertIn("docs/guide.md#gui ", readme)
        self.assertNotIn("libai_baseon_c.a", readme)
        self.assertNotIn("/path/to/", readme)
        for name in manifest["bundled_runtime"]["sources"]:
            self.assertTrue((destination / "runtime" / name).is_file())
            self.assertIn("runtime/" + name, readme)
        self.assertEqual(self.source.read_bytes(), self.original_bytes)
        self.assertFalse(list(self.directory.glob(".studio-export-*")))

    def test_existing_directory_and_invalid_options_preserve_files(self):
        destination = self.directory / "keep"
        destination.mkdir()
        marker = destination / "model.c"
        marker.write_bytes(b"user file")
        with self.assertRaises(ConversionError):
            export_session(self.session, destination)
        self.assertEqual(marker.read_bytes(), b"user file")
        with self.assertRaises(ConversionError):
            export_session(self.session, self.directory / "invalid", prefix="Invalid!")
        self.assertFalse((self.directory / "invalid").exists())
        self.assertFalse(list(self.directory.glob(".studio-export-*")))

    def test_partial_export_failure_leaves_no_final_or_temporary_directory(self):
        def broken(spec, directory, **options):
            (Path(directory) / "partial.c").write_text("partial", encoding="utf-8")
            raise RuntimeError("interrupted")
        with patch("model_studio.services.emit_resolved", side_effect=broken):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                export_session(self.session, self.directory / "incomplete")
        self.assertFalse((self.directory / "incomplete").exists())
        self.assertFalse(list(self.directory.glob(".studio-export-*")))
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_balanced_static_analysis_counts_separate_classifier_bias_for_both(self):
        data = self.directory / "calibration.npz"
        inputs = np.random.default_rng(314).integers(256, size=(18, 1, 64), dtype=np.uint8)
        np.savez(data, inputs=inputs, labels=np.arange(len(inputs)) % 3)
        for precision in ("both", "int8"):
            for method in ("minmax", "balanced"):
                with self.subTest(precision=precision, method=method):
                    result = export_session(self.session, self.directory / f"{precision}-{method}",
                                            precision=precision, activation_policy="static",
                                            calibration_data=data, calibration_method=method)
                    self.assertEqual(result["analysis"]["summary"]["deployed_parameter_bytes"],
                                     result["manifest"]["parameter_bytes"])
                    self.assertEqual(sum(layer["weight_bytes"] for layer in result["analysis"]["layers"]),
                                     result["manifest"]["parameter_bytes"])

    def test_inventory_cannot_export_and_report_formats(self):
        inventory_path = self.directory / "unknown.pth"
        torch.save({"weight": torch.ones(2, 3)}, inventory_path)
        inventory = load_session(inventory_path)
        with self.assertRaises(ConversionError):
            export_session(inventory, self.directory / "unknown-export")
        analysis = analyze_session(self.session)
        json_path, csv_path = self.directory / "analysis.json", self.directory / "analysis.csv"
        write_analysis_report(analysis, json_path)
        self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), analysis)
        write_analysis_report(analysis, csv_path)
        self.assertIn("macs", csv_path.read_text(encoding="utf-8-sig").splitlines()[0])
        with self.assertRaises(FileExistsError):
            write_analysis_report(analysis, json_path)
        with self.assertRaises(ConversionError):
            write_analysis_report(analysis, self.directory / "bad.pth")

    def test_inventory_groups_and_csv_do_not_claim_trainable_parameters(self):
        path = self.directory / "group.pth"
        torch.save({"layers.0.weight": torch.ones(4, 3), "layers.1.running_mean": torch.zeros(2),
                    "layers.1.num_batches_tracked": torch.tensor(2), "  =unsafe": torch.tensor(1.)}, path)
        report = analyze_session(load_session(path))
        self.assertIsNone(report["summary"]["total_parameters"])
        self.assertIsNone(report["summary"]["macs"])
        info = report["inventory"]
        self.assertEqual(info["tensor_count"], 4)
        self.assertEqual(info["running_stat_names"], {"tensors": 2, "elements": 3, "bytes": 16})
        self.assertEqual([row["name"] for row in info["groups"]], ["layers", None])
        for key in ("groups", "dtypes"):
            self.assertEqual(sum(row["bytes"] for row in info[key]), 68)
            self.assertEqual(sum(row["zero_elements"] for row in info[key]), 2)
        self.assertEqual([row["status"] for row in report["compatibility"]["checks"]],
                         ["passed", "needs_input", "not_run", "not_run"])
        csv_path = self.directory / "weights.csv"
        write_analysis_report(report, csv_path)
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertIn("'  =unsafe", [row["name"] for row in rows])
        self.assertEqual(sum(int(row["bytes"]) for row in rows), 68)
        self.assertNotIn("macs", rows[0])

    def test_custom_graph_export_rejects_template_overrides_atomically(self):
        from model_converter import save_graph_checkpoint
        model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU()).eval()
        source = self.directory / "image.pth"
        save_graph_checkpoint(model, torch.zeros(1, 1, 4, 4), source)
        destination = self.directory / "generic"
        for options in ({"architecture": "cnn"}, {"input_length": 4}, {"seq_length": 4},
                        {"cache_policy": "copy"}, {"cache_budget_bytes": 8}, {"recurrent_block": 2},
                        {"activation_policy": "static"}, {"calibration_samples": 16}):
            with self.subTest(options=options), self.assertRaises(ConversionError):
                convert_checkpoint(source, destination, **options)
            self.assertFalse(destination.exists())
        session = load_session(source)
        with self.assertRaisesRegex(ConversionError, "do not support operator graphs"):
            prune_session(session, 0.5)
        for precision in ("fp32", "int8", "both"):
            manifest = convert_checkpoint(source, destination, architecture="graph", precision=precision)
            report = analyze_session(session, precision=precision)
            self.assertEqual(report["summary"]["macs"], 2 * 2 * 2 * 9)
            self.assertEqual(report["summary"]["total_parameters"], 2 * (9 + 1))
            self.assertEqual(report["summary"]["deployed_parameter_bytes"], manifest["parameter_bytes"])
            if precision == "fp32":
                (destination / "runtime").mkdir()
                (destination / "runtime" / "app.c").write_text("/* application owned */", encoding="utf-8")
        self.assertEqual((destination / "runtime" / "app.c").read_text(encoding="utf-8"), "/* application owned */")
        self.assertFalse(list(self.directory.glob(".studio-export-*")))

    def test_depthwise_mixed_precision_charges_shared_arrays_once_and_matches_export(self):
        from model_converter import save_graph_checkpoint
        depthwise = nn.Conv1d(4, 4, 3, padding=1, groups=4)
        model = nn.Sequential(depthwise, depthwise, nn.Conv1d(4, 4, 1, groups=2)).eval()
        source = self.directory / "depthwise.pth"
        save_graph_checkpoint(model, torch.rand(1, 4, 10), source)
        session = load_session(source)
        for precision in ("int8", "both"):
            destination = self.directory / precision
            result = export_session(session, destination, precision=precision, fp32_depthwise=True)
            analysis, manifest = result["analysis"], result["manifest"]
            self.assertEqual(analysis["deployment"]["fp32_depthwise_nodes"], manifest["fp32_depthwise_nodes"])
            self.assertEqual(len(manifest["fp32_depthwise_nodes"]), 2)
            self.assertEqual(analysis["layers"][0]["weight_bytes"], (4 * 3 + 4) * 4)
            self.assertEqual(analysis["layers"][1]["weight_bytes"], 0)
            self.assertEqual(analysis["summary"]["deployed_parameter_bytes"], manifest["parameter_bytes"])
            self.assertEqual(analysis["summary"]["workspace_bytes_lower_bound"], manifest["workspace_bytes_lower_bound"])
            result = export_session(session, self.directory / (precision + "-channel"),
                                    precision=precision, depthwise_per_channel=True)
            analysis, manifest = result["analysis"], result["manifest"]
            self.assertEqual(analysis["deployment"]["depthwise_per_channel_nodes"],
                             manifest["depthwise_per_channel_nodes"])
            self.assertEqual(len(manifest["depthwise_per_channel_nodes"]), 2)
            self.assertNotIn("fp32_depthwise_nodes", manifest)
            self.assertEqual(analysis["layers"][1]["weight_bytes"], 0)
            self.assertIn("独立计算量化步长", "".join(analysis["layers"][1]["notes"]))
            self.assertNotIn("独立计算量化步长", "".join(analysis["layers"][2]["notes"]))
            self.assertEqual(analysis["summary"]["deployed_parameter_bytes"], manifest["parameter_bytes"])
            self.assertEqual(analysis["summary"]["workspace_bytes_lower_bound"],
                             manifest["workspace_bytes_lower_bound"])
        for candidate, options in ((self.session, {"fp32_depthwise": True}),
                                   (self.session, {"depthwise_per_channel": True}),
                                   (session, {"precision": "fp32", "depthwise_per_channel": True}),
                                   (session, {"fp32_depthwise": True, "depthwise_per_channel": True}),
                                   (session, {"depthwise_per_channel": 1}),
                                   (session, {"precision": "fp32", "fp32_depthwise": True}),
                                   (session, {"fp32_depthwise": "false"})):
            with self.assertRaises(ConversionError):
                analyze_session(candidate, **options)
            destination = self.directory / "invalid"
            with self.assertRaises(ConversionError):
                export_session(candidate, destination, **options)
            self.assertFalse(destination.exists())

    def test_unknown_image_state_dict_explains_how_to_supply_graph(self):
        source = self.directory / "weights.pth"
        torch.save(nn.Conv2d(3, 8, 3).state_dict(), source)
        with self.assertRaisesRegex(ConversionError, "save_graph_checkpoint"):
            convert_checkpoint(source, self.directory / "missing-graph")
        self.assertIsNone(load_session(source).spec)

    def test_unmodified_source_digest_and_sample_comparison_scope(self):
        comparison = {"samples": 2, "prediction_agreement": 1.0}
        result = export_session(self.session, self.directory / "fp32", precision="fp32",
                                bundle_runtime=False, validation=comparison)
        self.assertEqual(result["manifest"]["checkpoint_sha256"], hashlib.sha256(self.original_bytes).hexdigest())
        self.assertEqual(result["manifest"]["candidate_fp32_comparison"], comparison)
        self.assertEqual(result["manifest"]["quality_status"], "sample_comparison_only")
        self.assertNotIn("bundled_runtime", result["manifest"])

    def test_report_never_overwrites_source_via_hardlink(self):
        alias = self.directory / "alias.json"
        try:
            os.link(self.source, alias)
        except OSError as error:
            self.skipTest(f"Hardlinks unavailable: {error}")
        with self.assertRaises(ConversionError):
            write_analysis_report(analyze_session(self.session), alias, overwrite=True)
        self.assertEqual(self.source.read_bytes(), self.original_bytes)


if __name__ == "__main__":
    unittest.main()
