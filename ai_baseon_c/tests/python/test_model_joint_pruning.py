"""Decision, isolation, serialization and target-independent C replay tests."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from model_converter import ConversionError, PruningPolicy, convert_pruned_checkpoint, save_graph_checkpoint
from model_converter import joint_pruning, pruning_regions, pruning_search
from model_converter.graph_ir import parse_graph
from model_converter.loaders import load_checkpoint
from model_converter.pruning_regions import Edit
from model_converter.pruning_search import Replay


def _classifier(pointwise: bool) -> nn.Sequential:
    layers = [nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()]
    if pointwise:
        for _ in range(4):
            layers.extend([nn.Conv2d(64, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU()])
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3)])
    return nn.Sequential(*layers).eval()


def _samples(path: Path, pointwise: bool = False) -> Path:
    rng = np.random.default_rng(50)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(50)
        model = _classifier(pointwise)
        save_graph_checkpoint(model, torch.zeros(1, 1, 8, 8), path / "source.pth")
    x = rng.random((48, 1, 8, 8), dtype=np.float32)
    np.save(path / "fit.npy", x[:16])
    np.savez(path / "check.npz", inputs=x[16:], labels=np.arange(32) % 3)
    return path / "source.pth"


class JointPruningTests(unittest.TestCase):
    def test_invalid_policy(self):
        values = ["cortex-m7", 1000, 2000, 0.01, 0.20]
        for i, value in enumerate(["auto", 0, True, np.nan, float("inf")]):
            candidate = values.copy()
            candidate[i] = value
            with self.subTest(i=i), self.assertRaises(ConversionError):
                PruningPolicy(*candidate)

    def test_hardware_and_budget_change_order_without_looking_at_reserved_labels(self):
        col = Edit("pointwise", (3,), "2:4", 0.5, 500, 500, 100)
        cut = Edit("pointwise", (3,), "channels", 0.25, 250, 200, 300)
        base = np.tile(np.array([[1, 0]], dtype=np.float32), (8, 1))
        cases = {"dense": Replay(base, 900, 100, ()), "fp32": Replay(base, 3000, 400, ()),
                 col.key: Replay(base[:4] * 0.9, 650, 100, ("layer",)),
                 cut.key: Replay(base[:4] * 0.99, 750, 80, ())}
        labels = np.zeros(8, dtype=int)

        def best(cpu: str, budget: int, error: float) -> list[str]:
            policy = PruningPolicy(cpu, budget, 150, 0, error)
            ranked = pruning_search.ranking([[col, cut]], cases, labels, policy)
            return ranked[0][2]["edits"] if ranked else ["infeasible"]

        self.assertEqual(best("cortex-a35", 900, 0.2), [col.key])
        self.assertEqual(best("cortex-m7", 900, 0.2), [cut.key])
        self.assertEqual(best("cortex-m7", 700, 0.2), [col.key])
        self.assertEqual(best("cortex-a35", 700, 0.05), ["infeasible"])
        self.assertEqual(best("cortex-a35", 900, 0), [])
        labels[4:] = 1
        self.assertEqual(best("cortex-a35", 900, 0.2), [col.key])

    def test_veto_does_not_trigger_search_on_holdout(self):
        base = np.tile(np.array([[1, 0]], dtype=np.float32), (8, 1))
        problem = joint_pruning._Problem(None, {}, {}, base, np.zeros(8, dtype=int),
                                         PruningPolicy("cortex-m7", 900, 150, 0, 0.2), Path("."))
        runs = {"dense": Replay(base, 900, 100, ()), "fp32": Replay(base, 3600, 400, ())}
        bad = base.copy()
        bad[-1] = [0, 1]
        edit = Edit("se", (1,), "channels", 0.25, 250, 200, 300)
        ranked = [((), (edit,), {"edits": [edit.key]})] * 2
        report = {"checks": []}
        with patch.object(pruning_regions, "apply", return_value=(None, {})), \
                patch.object(pruning_search, "encoded", return_value=True), \
                patch.object(pruning_search, "replay", return_value=Replay(bad, 700, 100, ())) as run:
            _, _, chosen = joint_pruning._checked_choice(problem, runs, ranked, report)
        self.assertIs(chosen, runs["dense"])
        self.assertEqual(report["checks"][0]["rejected"], "veto")
        run.assert_called_once()

    def test_disjoint_samples_and_no_partial_export(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = _samples(folder)
            destination = folder / "new"
            policy = PruningPolicy("cortex-m7", 1, 1, 0, 0)
            x = np.load(folder / "fit.npy")
            np.savez(folder / "check.npz", inputs=np.concatenate((x, x)), labels=np.zeros(32, dtype=int))
            with self.assertRaisesRegex(ConversionError, "disjoint"):
                convert_pruned_checkpoint(source, destination, fit=folder / "fit.npy",
                                          validation=folder / "check.npz", policy=policy)
            self.assertFalse(destination.exists())

    def test_edits_are_independent_and_keep_output_shape(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            state, meta, _ = load_checkpoint(_samples(folder, True))
            spec = parse_graph(state, meta)
            groups = pruning_regions.regions(spec)
            self.assertEqual(len(groups), 1)
            gram = pruning_regions.moments(spec, state, groups, np.load(folder / "fit.npy"), "cpu")
            original = {key: tensor.clone() for key, tensor in state.items()}
            for edit in groups[0]:
                trial, _ = pruning_regions.apply(spec, state, gram, (edit,))
                self.assertEqual(spec.dimensions, trial.dimensions)
                if edit.method != "channels":
                    for i in edit.sites:
                        weight = trial.arrays[meta["nodes"][i]["params"]["weight"]]
                        kept = np.any(weight.reshape(-1, 4, 64) != 0, axis=1).sum(1)
                        self.assertTrue((kept <= 32).all())
            self.assertTrue(all(torch.equal(state[k], t) for k, t in original.items()))

    def test_target_specific_choice_is_in_the_published_graph(self):
        # Loose tolerances isolate the cost ordering; production users set their own limits.
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = _samples(folder, True)
            for target in ("cortex-m7", "cortex-a35"):
                destination = folder / target
                chosen = convert_pruned_checkpoint(
                    source, destination, fit=folder / "fit.npy", validation=folder / "check.npz",
                    policy=PruningPolicy(target, 100_000, 100_000, 1, 1))
                self.assertTrue(chosen["selected"])
                self.assertLess(chosen["parameters"], chosen["baseline_parameters"])
                self.assertIn("veto", chosen["checks"][-1])
                state, meta, _ = load_checkpoint(destination / "selected.pth")
                parse_graph(state, meta)
                if target == "cortex-m7":
                    self.assertEqual(meta["nodes"][3]["shape"][1], 32)
                    self.assertFalse(chosen["indexed"])
                else:
                    self.assertEqual(len(chosen["indexed"]), 4)
                    self.assertEqual(meta["nodes"][3]["shape"][1], 64)

    def test_dense_fallback_and_budget_failure_with_real_c(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = _samples(folder)
            before = hashlib.sha256(source.read_bytes()).digest()
            args = dict(fit=folder / "fit.npy", validation=folder / "check.npz")
            policy = PruningPolicy("cortex-a35", 100_000, 100_000, 0, 0)
            chosen = convert_pruned_checkpoint(source, folder / "ok", **args, policy=policy)
            self.assertFalse(chosen["selected"])
            manifest = json.loads((folder / "ok" / "manifest.json").read_bytes())
            self.assertEqual(manifest["checkpoint_sha256"], chosen["selected_sha256"])
            with self.assertRaises(ConversionError):
                convert_pruned_checkpoint(source, folder / "ok", **args, policy=policy)
            with self.assertRaisesRegex(ConversionError, "No verified"):
                convert_pruned_checkpoint(source, folder / "bad", **args,
                                          policy=PruningPolicy("cortex-m7", 1, 1, 0, 0))
            self.assertFalse((folder / "bad").exists())
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
