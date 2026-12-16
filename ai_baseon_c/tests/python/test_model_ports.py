"""Portable ABI, mixed-precision inference, operator and selection guards."""

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import model_converter as mc
from model_converter.measurements import select_measured
from model_converter.elf_memory import inspect_elf
from test_model_converter import TEST_BUILD_DIR


class _Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(2, 4)
        self.final = nn.LayerNorm((4, 2, 3))
        self.linear = nn.Linear(3, 4)

    def forward(self, hour, minute):
        a = self.norm(hour)
        b = self.linear(minute)
        adjusted = self.final(a + b.reshape(1, 4, 1, 1))
        return {"field": torch.where(a >= 0, adjusted, a), "vector": b}


class _Functional(nn.Module):
    def forward(self, x):
        a = F.layer_norm(x, (2, 3), eps=0.001)
        b = F.group_norm(x, 2)
        return torch.where(torch.lt(x, 0.5), a, b)


class PortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "model.pth"
        self.dataset = self.root / "sample.npz"
        torch.manual_seed(41)
        self.model = _Dual().eval()
        self.x = torch.randn(1, 4, 2, 3)
        self.y = torch.randn(1, 3)
        self.named = dict(hour=self.x, minute=self.y)

    def test_named_abi_and_reference(self):
        mc.save_named_graph_checkpoint(self.model, self.named, self.source)
        plan = mc.plan_checkpoint(self.source)
        ports = plan["ports"]
        self.assertEqual(ports["inputs"][1]["offset"], 24)
        self.assertEqual(ports["outputs"][1]["offset"], 24)
        x = torch.cat([self.x.flatten(1), self.y], dim=1)
        y = torch.cat([v.flatten(1) for v in self.model(**self.named).values()], 1)
        np.savez(self.dataset, inputs=x.numpy(), reference=y.detach().numpy())
        for precision, tolerance in (("fp32", 3e-6), ("both", 0.04), ("int16", 2e-4)):
            out = self.root / precision
            info = mc.convert_checkpoint(self.source, out, precision=precision,
                                         verify_data=self.dataset, verify_max_abs=tolerance)
            self.assertEqual(ports, info["ports"])
            self.assertIn("AI_MODEL_OUTPUT_VECTOR_OFFSET 24u",
                          (out / "model.h").read_text(encoding="utf-8"))
            diff = info["host_check"]["vs_reference"]
            self.assertEqual(set(diff["port_max_abs"]), {"field", "vector"})
            self.assertNotIn("argmax_changed", diff)
        np.savez(self.dataset, inputs=x.numpy(), labels=[0])
        with self.assertRaisesRegex(mc.ConversionError, "multiple outputs"):
            mc.convert_checkpoint(self.source, self.root / "bad", verify_data=self.dataset)

    def test_functional_norm_constant_and_zero_variance(self):
        model = _Functional().eval()
        mc.save_graph_checkpoint(model, self.x, self.source)
        x = torch.cat([self.x, self.x * 0, self.x * 0 + 0.5, self.x * 1e-6])
        np.savez(self.dataset, inputs=x.numpy(), reference=model(x).flatten(1).numpy())
        mc.convert_checkpoint(self.source, self.root / "out", precision="fp32",
                              verify_data=self.dataset, verify_max_abs=2e-6)

    def test_invalid_ports_and_affine_shapes(self):
        mc.save_named_graph_checkpoint(self.model, self.named, self.source)
        for change in ("size", "name", "offset", "epsilon", "groups", "symbol"):
            data = torch.load(self.source, map_location="cpu", weights_only=True)
            meta = data["metadata"]
            table = meta["ports"]["inputs"]
            if change == "size":
                table[1]["shape"] = [1, 4]
            elif change == "name":
                table[1]["name"] = "HOUR"
            elif change == "offset":
                table[1]["offset"] = 23
            else:
                nodes = {node["op"]: node for node in meta["nodes"]}
                if change == "epsilon":
                    nodes["layernorm"]["attrs"]["eps"] = float("nan")
                elif change == "groups":
                    nodes["groupnorm"]["attrs"]["num_groups"] = 3
                else:
                    nodes["where"]["attrs"]["compare"] = "invalid"
            path = self.root / f"{change}.pth"
            torch.save(data, path)
            with self.subTest(change=change), self.assertRaises(mc.ConversionError):
                mc.plan_checkpoint(path)

    def test_where_rejects_runtime_threshold(self):
        class Invalid(nn.Module):
            def forward(self, x):
                return torch.where(x > x, x, x)

        with self.assertRaises(mc.ConversionError):
            mc.save_graph_checkpoint(Invalid().eval(), self.x, self.source)

    def test_static_calibration_with_norm(self):
        model = nn.Sequential(nn.GroupNorm(2, 4), nn.Conv2d(4, 4, 1),
                              nn.LayerNorm((2, 3)), nn.Conv2d(4, 3, 1)).eval()
        mc.save_graph_checkpoint(model, self.x, self.source)
        calibration = self.root / "cal.npy"
        np.save(calibration, torch.randn(16, 4, 2, 3).numpy())
        np.savez(self.dataset, inputs=self.x.numpy(),
                 reference=model(self.x).flatten(1).detach().numpy())
        mc.convert_checkpoint(self.source, self.root / "fixed", activation_policy="static",
                              calibration_data=calibration, verify_data=self.dataset,
                              verify_max_abs=0.2)


class MeasurementTests(unittest.TestCase):
    def test_linked_memory_union_and_copy(self):
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as directory:
            path = Path(directory) / "model.elf"
            for wide, order in ((False, "<"), (True, ">")):
                size, step = (64, 56) if wide else (52, 32)
                data = bytearray(320)
                data[:7] = b"\x7fELF" + bytes((2 if wide else 1, 2 if order == ">" else 1, 1))
                struct.pack_into(order + ("HHIQQQIHHH" if wide else "HHIIIIIHHH"), data, 16,
                                 2, 40, 1, 0, size, 0, 0, size, step, 2)
                for i, (vma, lma, raw, mem) in enumerate(((128, 128, 64, 64), (513, 192, 8, 24))):
                    if wide:
                        struct.pack_into(order + "IIQQQQQQ", data, size + step * i,
                                         1, 7, 192, vma, lma, raw, mem, 1)
                    else:
                        struct.pack_into(order + "IIIIIIII", data, size + step * i,
                                         1, 192, vma, lma, raw, mem, 7, 1)
                path.write_bytes(data)
                regions = dict(flash=(128, 128), ram=(512, 128))
                report = inspect_elf(path, regions, alignment=8)
                self.assertEqual(report["unmapped_bytes"], 0)
                self.assertEqual(report["regions"]["flash"]["occupied_bytes"], 72)
                self.assertEqual(report["regions"]["ram"]["largest_aligned_gap_bytes"], 96)
                self.assertEqual(inspect_elf(path, {"flash": (128, 128)})["unmapped_bytes"], 24)
                with self.assertRaises(mc.ConversionError):
                    inspect_elf(path, dict(a=(128, 32), b=(129, 32)))
                path.write_bytes(data[:180])
                with self.assertRaises(mc.ConversionError):
                    inspect_elf(path, regions)

    def test_selection_filters_resources_and_unmatched_records(self):
        digest = "a" * 64
        base = dict(id="one", clock_hz=480000000, device="device", compiler="gcc",
                    flags="-O3", memory="SRAM", weights_memory="flash", precision="int8",
                    policy="static", timing_protocol="warm", repeat_verified=True,
                    guards_verified=True, workspace_bytes=1024, parameter_bytes=8192,
                    cycles=[1000] * 5, host_sha256=digest, board_sha256=digest,
                    checkpoint_sha256=digest, input_sha256=digest,
                    model_c_sha256=digest, elf_sha256=digest)
        smaller = dict(base, id="two", workspace_bytes=512, cycles=[1010] * 5)
        self.assertEqual(select_measured([base, smaller])["selected"], "two")
        slower = dict(smaller, cycles=[1030] * 5)
        self.assertEqual(select_measured([base, slower])["selected"], "one")
        self.assertEqual(select_measured([base, slower], ram_budget=512)["selected"], "two")
        with self.assertRaises(mc.ConversionError):
            select_measured([base], parameter_budget=8191)
        for field, value in (("board_sha256", "b" * 64), ("memory", "SDRAM"),
                             ("clock_hz", 1), ("policy", "dynamic"),
                             ("cycles", [0] * 5), ("repeat_verified", False)):
            with self.subTest(field=field), self.assertRaises(mc.ConversionError):
                select_measured([base, dict(smaller, **{field: value})])


if __name__ == "__main__":
    unittest.main()
