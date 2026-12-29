"""Regression checks for branch-order independent operator selection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from model_converter import (
    ConversionError,
    DeploymentOptions,
    convert_checkpoint,
    plan_checkpoint,
    save_graph_checkpoint,
)
from model_converter.deployment import plan_deployment
from model_converter.graph_q28 import available
from model_studio.analysis import analyze_deployment, load_session
from model_studio.inspection import import_report
from test_model_converter import TEST_BUILD_DIR, ExportedModel
from torch import nn


class _Branches(nn.Module):
    """Two independent consumers. Only the serialization order may vary."""

    def __init__(self, interleaved: bool, *, share: bool = False) -> None:
        super().__init__()
        self.interleaved = interleaved
        self.share = share
        self.left = nn.Conv2d(5, 12, 3, padding=1)
        self.right = nn.Conv2d(5, 12, 1)
        self.norm = nn.BatchNorm2d(12)
        self.tail = nn.Conv2d(12, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = self.left(x)
        if self.interleaved:
            right = self.right(x)
        a = torch.relu(self.norm(left))
        if not self.interleaved:
            right = self.right(x)
        b = torch.relu(right)
        if self.share:
            a = a + left
        return self.tail(b + a)


class OperatorOrderTests(unittest.TestCase):
    """Check graph identity, budget enforcement and the actual emitted C."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7481)
            self.x = torch.randn(1, 5, 11, 13)
            self.model = _Branches(interleaved=True).eval()
        self.path = self.root / "branch.pth"

    def capture(self) -> None:
        save_graph_checkpoint(self.model, self.x, self.path)

    def test_interleaving_and_names_leave_the_same_integer_chain(self) -> None:
        self.model.interleaved = False
        self.capture()
        expected = convert_checkpoint(self.path, self.root / "sequence")
        self.model.interleaved = True
        self.capture()
        raw = torch.load(self.path, map_location="cpu", weights_only=True)
        renamed = {key: f"array_{j}" for j, key in enumerate(raw["state_dict"])}
        raw["state_dict"] = {renamed[k]: v for k, v in raw["state_dict"].items()}
        for i, node in enumerate(raw["metadata"]["nodes"]):
            node["name"] = f"unknown_{i}"
            node["params"] = {k: renamed[v] for k, v in node["params"].items()}
        torch.save(raw, self.path)

        data = self.path.read_bytes()
        session = load_session(self.path)
        plan = plan_deployment(session.spec, DeploymentOptions())
        actual = convert_checkpoint(self.path, self.root / "branches")
        self.assertEqual(
            actual["workspace_bytes_lower_bound"],
            expected["workspace_bytes_lower_bound"],
        )
        self.assertEqual(actual["parameter_bytes"], expected["parameter_bytes"])
        report = actual["optimization"]["operator_order"]
        self.assertTrue(report["selected"])
        self.assertEqual(plan.memory["optimization"]["operator_order"], report)
        self.assertEqual(
            actual["q28"]["integer_operators"], plan.memory["q28"]["integer_operators"]
        )
        self.assertIs(plan.original.spec, session.spec)
        self.assertEqual(session.spec.metadata, raw["metadata"])
        self.assertEqual(self.path.read_bytes(), data)
        analyze_deployment(session, plan)

        ordered = ExportedModel(self.root / "sequence", session.spec, "int8")
        self.addCleanup(ordered.close)
        grouped = ExportedModel(self.root / "branches", session.spec, "int8")
        self.addCleanup(grouped.close)
        for x in (self.x, -self.x, self.x * 0):
            flat = x.numpy().reshape(-1)
            self.assertEqual(
                ordered.run(flat, "run_quantized").tobytes(),
                grouped.run(flat, "run_quantized").tobytes(),
            )

    def test_preserve_explicit_policies_and_limits(self) -> None:
        self.capture()
        for options in (
            DeploymentOptions(optimize="manual"),
            DeploymentOptions(precision="fp32"),
            DeploymentOptions(activation_policy="static"),
            DeploymentOptions(optimize="flash"),
        ):
            info = plan_checkpoint(self.path, options=options)
            self.assertNotIn("operator_order", info["memory"].get("optimization", {}))
        limited = plan_checkpoint(
            self.path, options=DeploymentOptions(ram_budget_bytes=4)
        )
        self.assertFalse(limited["fits_budget"])
        decision = limited["memory"]["optimization"]["operator_order"]
        self.assertFalse(decision["selected"])
        self.assertEqual(decision["reason"], "budget_exceeded")

    def test_explicit_integer_request_can_use_a_private_branch(self) -> None:
        self.capture()
        self.assertTrue(available(load_session(self.path).spec, False, "tensor"))
        info = plan_checkpoint(self.path, options=DeploymentOptions(q28=True))
        self.assertTrue(info["options"]["q28"])
        self.assertTrue(info["memory"]["optimization"]["operator_order"]["selected"])

    def test_do_not_fold_a_tensor_with_a_second_reader(self) -> None:
        self.model.share = True
        self.capture()
        info = plan_checkpoint(self.path)
        fused = info["graph_optimizations"]["conv_epilogues"]
        self.assertFalse(any(group[0] == "model_left" for group in fused))

    def test_first_weight_name_does_not_identify_a_cnn(self) -> None:
        torch.save({"model.0.weight": torch.zeros(8, 3, 3, 3)}, self.path)
        with self.assertRaisesRegex(
            ConversionError, "state_dict stores tensors only"
        ) as error:
            plan_checkpoint(self.path)
        self.assertNotIn("fc1", str(error.exception))
        session = load_session(self.path)
        self.assertIsNone(session.spec)
        self.assertFalse(import_report(session, "int8")["needs_dimensions"])

    def test_partial_template_cannot_determine_a_forward_graph(self) -> None:
        state = {f"model.{i}.weight": torch.ones(8, 4, 3) for i in (0, 4, 8)}
        state.update({"fc1.weight": torch.eye(8), "fc2.weight": torch.eye(8)})
        torch.save(state, self.path)
        session = load_session(self.path)
        self.assertIsNone(session.spec)
        self.assertFalse(import_report(session, "int8")["needs_dimensions"])
