"""Check the dynamic INT8 connectivity report independently of kernel choice."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.api import plan_checkpoint
from model_converter.deployment import DeploymentOptions
from model_converter.graph_integer import Unit
from model_converter.graph_plan import GraphPlan
from model_converter.integer_segments import describe


def plan(units: dict[int, Unit]) -> GraphPlan:
    return GraphPlan(frozenset(), frozenset(), False, {}, frozenset(), {}, {},
                     dynamic_units=units)


class SegmentTests(unittest.TestCase):
    def test_branch_join_and_float_boundary(self):
        # Both arms meet at node 4. Node 5 reads INT8 but outputs FP32.
        inputs = [[-1], [0], [0], [-1], [1, 3], [4], [5], [6]]
        nodes = [dict(name=str(i), inputs=v, shape=[1, i + 1]) for i, v in enumerate(inputs)]
        units = {6: Unit(6, (7,)), 3: Unit(3, (4,)), 1: Unit(1, (4,)),
                 0: Unit(0, (1, 2, 2)), 4: Unit(4, (5,))}
        first, second = describe(nodes, plan(units))
        self.assertEqual([t["producer"] for t in first["transfers"]], ["0", "1", "3", "4"])
        self.assertEqual(first["transfers"][0]["readers"], ["1", "2"])
        self.assertEqual(first["logical_bytes"], 12)
        self.assertEqual(second["start"], "6")
        self.assertEqual(second["logical_bytes"], 7)

    def test_disconnected_invalid_and_deep(self):
        nodes = [dict(name=str(i), inputs=[i - 1], shape=[1]) for i in range(1500)]
        self.assertEqual(describe(nodes, plan({})), [])
        for unit in (Unit(0, ()), Unit(0, (0,)), Unit(0, (2,)), Unit(0, (1500,))):
            with self.assertRaises(ConversionError):
                describe(nodes, plan({0: unit}))
        chain = plan({i: Unit(i, (i + 1,)) for i in range(len(nodes) - 1)})
        self.assertEqual(describe(nodes, chain)[0]["logical_bytes"], len(nodes) - 1)

    def test_planner_matches_package(self):
        net = nn.Sequential(nn.Conv2d(2, 4, 1), nn.ReLU(), nn.Conv2d(4, 4, 3, groups=4),
                            nn.ReLU(), nn.Conv2d(4, 3, 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pth"
            save_graph_checkpoint(net.eval(), torch.ones(1, 2, 5, 5), path)
            options = DeploymentOptions(precision="int8", q28=True)
            report = plan_checkpoint(path, options=options)
            manifest = convert_checkpoint(path, path.parent / "model", precision="int8", q28=True)
            result = manifest["q28"]["segments"]
            self.assertEqual(result, report["memory"]["q28"]["segments"])
            first, second = result[0]["transfers"]
            self.assertEqual(first["readers"], [second["producer"]])
            self.assertNotEqual(first["producer"], first["output"])
            self.assertEqual(first["per_channel"], first["producer"] in manifest["q28"].get("channel_links", {}))
            self.assertEqual(result[0]["logical_bytes"], 4 * (25 + 9))
            fp = plan_checkpoint(path, options=DeploymentOptions(precision="fp32"))
            self.assertNotIn("segments", fp["memory"].get("q28", {}))
