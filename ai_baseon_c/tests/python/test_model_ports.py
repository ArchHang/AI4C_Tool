"""Portable ABI, mixed-precision inference, operator and selection guards."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import model_converter as mc
from model_converter import arm_layers, arm_object, compiler_schedule, measurements
from model_converter import arm_cost, joint_schedule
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


class PredictionTests(unittest.TestCase):
    """Exercise the offline ranking and its conservative boundaries."""

    @staticmethod
    def fixture(core, widths):
        nodes, layers = [], []
        for index, (width, outputs) in enumerate(zip(widths, widths[1:])):
            last = index == len(widths) - 2
            if index:
                nodes.append(dict(op="relu", shape=[1, width], inputs=[2 * index - 2]))
            nodes.append(dict(op="linear", shape=[1, outputs], inputs=[2 * index - 1]))
            layers.append(dict(index=index * 2, width=width, outputs=outputs,
                               rescaled=not last, replay=False, can_pair=width >= 32,
                               default_rows=1 if core == "m7" or width < 32
                               else 4 if not last and width % 16 == 0 else 2))
        kernels = ["default", "pair"] if core == "m7" else ["default", "pair", "pair8", "single"]
        candidates = [dict(id=k, code_bytes=3000, max_frame_bytes=64, load_bytes=9000,
                           sp_relative_instructions=55, dual_mac_instructions=0,
                           neon_widen_or_dot_instructions=16, stack_qualifiers=["static"])
                      for k in kernels]
        report = dict(core=core, flags=["-O3"], policy="dynamic", precision="int8",
                      compiler="Arm GCC 14.3.1" if core == "m7" else "Arm GCC 11.2.0",
                      candidates=candidates, hardware=dict(dense_layers=layers))
        return report, nodes

    def test_fixed_and_joint_use_same_prior_and_do_not_mutate_objects(self):
        report, nodes = self.fixture("m7", [53, 17, 5])
        before = json.dumps(report["candidates"])
        pick = compiler_schedule._choose(report, "auto", None, None, None, nodes=nodes)
        self.assertEqual(pick["id"], "pair")
        self.assertEqual(before, json.dumps(report["candidates"]))
        self.assertEqual(report["prediction"]["status"], "predicted")
        self.assertEqual(compiler_schedule._choose(
            report, "default", None, None, None, nodes=nodes)["id"], "default")

        layout = dict(extra_macs=0, copy_bytes=0, hardware=report.pop("hardware"))
        report["layouts"] = {"m0": layout, "m1": {**layout, "extra_macs": 40}}
        rows = report["candidates"]
        for row in rows:
            row.update(kernel=row["id"], layout="m0", ram_bytes=512, flash_bytes=9000, excluded=[])
        rows.append({**rows[1], "id": "replay", "layout": "m1"})
        self.assertIs(joint_schedule._choose(report, None, nodes=nodes)[0], rows[1])
        self.assertIs(joint_schedule._choose(report, None)[0], rows[0])
        rows[1]["excluded"] = ["stack_bytes"]
        self.assertIs(joint_schedule._choose(report, None, nodes=nodes)[0], rows[0])
        self.assertEqual(len(report["prediction"]["candidates"]), 1)

    def test_target_shape_and_policy_boundaries(self):
        for fields in (dict(core="m4"), dict(compiler="Arm GCC 14.4.0"),
                       dict(policy="static"), dict(flags=["-O2"]), dict(precision="int16")):
            report, nodes = self.fixture("m7", [53, 17, 5])
            report.update(fields)
            rows = report["candidates"]
            self.assertIs(arm_cost.choose(report, rows, rows[0], nodes), rows[0])
            self.assertEqual(report["prediction"]["status"], "fallback")
        for widths in ([1024, 32, 5], [51, 11, 7], [31, 16, 5], [1025, 8, 5]):
            report, nodes = self.fixture("m7", widths)
            rows = report["candidates"]
            self.assertIs(arm_cost.choose(report, rows, rows[0], nodes), rows[0])
        report, nodes = self.fixture("m7", [53, 17, 5])
        rows = report["candidates"]
        nodes[1]["op"] = "abs"
        self.assertIs(arm_cost.choose(report, rows, rows[0], nodes), rows[0])
        nodes[1]["op"] = "relu"
        report["hardware"]["dense_layers"][0]["replay"] = True
        self.assertIs(arm_cost.choose(report, rows, rows[0], nodes), rows[0])

    def test_neon_mixed_loops_and_scalar_tails(self):
        report, nodes = self.fixture("a35", [95, 64, 16, 5])
        rows = report["candidates"]
        self.assertIs(arm_cost.choose(report, rows, rows[0], nodes), rows[1])
        # A smaller compiled object can change the A35 ordering at fixed shape.
        rows[2]["code_bytes"] -= 2500
        self.assertIs(arm_cost.choose(report, rows, rows[0], nodes), rows[2])
        report, nodes = self.fixture("a35", [96, 13, 5])
        rows = report["candidates"]
        self.assertIs(arm_cost.choose(report, rows, rows[0], nodes), rows[0])
        layers = report["hardware"]["dense_layers"]
        x = arm_cost._features("a35", layers, rows[0])
        self.assertAlmostEqual(x[0], 96 * 12 / (96 * 13 + 13 * 5))
        self.assertEqual(x[0], x[1])

    def test_arm_workspace_includes_trailing_alignment(self):
        members = [dict(type="int32_t", elements=144), dict(type="uint8_t", elements=3)]
        args = dict(workspace_members=members, workspace_bytes_lower_bound=579)
        self.assertEqual(compiler_schedule._workspace_bytes(args), 580)
        for v in (False, -1, 0, 1 << 31):
            members[0]["elements"] = v
            with self.assertRaises(mc.ConversionError):
                compiler_schedule._workspace_bytes(args)


class ScheduleTests(unittest.TestCase):
    """Exercise the host policy without requiring an Arm toolchain in CI."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.package = self.root / "graph"
        self.package.mkdir()
        self.source = self.package / "model.c"
        self.source.write_bytes(b"#define GRAPH_ALLOW_SIMD 1\n#define GRAPH_Q28_REPLAY 0\n"
                                b"#define GRAPH_INT16 0\n#define GRAPH_Q28_STATIC 0\n"
                                b"#ifndef NN_GRAPH_KEEP_REPLAY\n#endif\n")
        (self.package / "model.h").write_bytes(b"/* model */")
        meta = dict(schema="torch_graph_v1", checkpoint_sha256="d" * 64, precision="int8",
                    bundled_runtime=dict(target="auto", sources=[]),
                    workspace_bytes_lower_bound=64, parameter_bytes=32, nodes=[{"op": "conv2d"}],
                    q28=dict(mode="dynamic", kernel_candidates={}))
        (self.package / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        mock_tool = patch.object(arm_object.Toolchain, "locate")
        tool = mock_tool.start()
        self.addCleanup(mock_tool.stop)
        tool.return_value.version = "14.3.1"
        tool.return_value.build.side_effect = self.fake_build

    @staticmethod
    def fake_build(folder, flags):
        # Two switch combinations deliberately produce identical machine code.
        simple = "-DNN_GRAPH_USE_WINDOW=0" in flags
        body = b"simple" if simple else b"regular"
        (folder / "model.o").write_bytes(body)
        return dict(object_sha256=hashlib.sha256(body).hexdigest(), instructions=10,
                    sp_relative_instructions=1, load_bytes=80 if simple else 100,
                    max_frame_bytes=32 if simple else 24, stack_qualifiers=["static"])

    def schedule(self, dest, **kwargs):
        return compiler_schedule.schedule(self.package, self.root / dest, core="m4",
                                          compiler="arm-none-eabi-gcc", **kwargs)

    def test_section_and_stack_accounting(self):
        asm = """model.o: file format elf32-littlearm
  0 .text.net 00000008  0
      CONTENTS, ALLOC, LOAD, READONLY, CODE
  1 .rodata 0000000c  0
      CONTENTS, ALLOC, LOAD, READONLY, DATA
  2 .bss 00000040  0
      ALLOC
Disassembly of section .text.net:
  0: ldr.w r0, [sp, #24]
  4: smlad r0, r2, r3, r0
  8: .word 0
"""
        self.assertEqual(arm_object.inspect_sections(asm), dict(
            code_bytes=8, load_bytes=20, instructions=2, sp_relative_instructions=1,
            dual_mac_instructions=1, neon_widen_or_dot_instructions=0))
        stack = arm_object.inspect_stack("c:2:1:run\t16\tstatic\nc:3:1:f\t32\tdynamic,bounded")
        self.assertEqual(stack["max_frame_bytes"], 32)
        self.assertEqual(stack["largest_frame_function"], "f")
        self.assertFalse(compiler_schedule._eligible(stack, None, 64, False))
        self.assertFalse(compiler_schedule._eligible(stack, None, None, True))
        for inspect, data in ((arm_object.inspect_sections, asm.replace("arm", "other")),
                              (arm_object.inspect_stack, ""), (arm_object.inspect_stack, "bad")):
            with self.assertRaises(mc.ConversionError):
                inspect(data)

    def test_neon_abi_and_bounded_projection_search(self):
        """Armv7-A and AArch64 use separate compilers and no Thumb switches."""
        for core in ("a7", "a9", "a35", "a53"):
            result = compiler_schedule.schedule(
                self.package, self.root / core, core=core, level="O3", goal="default",
                compiler="unused")
            flags = result["flags"]
            self.assertIn("-mcpu=cortex-" + core, flags)
            self.assertNotIn("-mthumb", flags)
            self.assertEqual("-marm" in flags, core in ("a7", "a9"))
            self.assertEqual("-mfloat-abi=hard" in flags, core in ("a7", "a9"))
            self.assertFalse(any("NN_GRAPH_M_CORE" in f for f in flags))
        asm = """model.o: file format elf64-littleaarch64
  0 .text 00000008 0 0 0 2**2
    CONTENTS, ALLOC, LOAD, READONLY, CODE
Disassembly of section .text:
   0: smull v2.8h, v0.8b, v1.8b
   4: smlal2 v2.8h, v0.16b, v1.16b
"""
        self.assertEqual(arm_object.inspect_sections(asm)["neon_widen_or_dot_instructions"], 2)
        dense = [dict(index=i, name=str(i), width=64, outputs=i + 4, can_pair=True, default_rows=4)
                 for i in range(20)]
        profile = dict(isa="neon", dense_layers=dense)
        variants = arm_layers.dense_variants(profile, "a35", "O3", True)
        self.assertEqual(set(variants),
                         {"single", "pair", "pair8", "narrow19", "narrow18", "narrow17"})
        self.assertEqual(arm_layers.dense_variants(profile, "a35", "Os", True), {})

    def test_dense_hint_requires_the_same_layer_and_ignores_non_numeric_ids(self):
        """Only existing numeric indices may contribute to trial flags."""
        entry = dict(name="dense", index=0, width=256, outputs=32, rescaled=True,
                     replay=False, m7_pair=True, neon_four=True)
        meta = dict(nodes=[dict(op="linear", name="dense")],
                    q28=dict(kernel_candidates=dict(dense_layers=[entry])))
        config = b"graph_cfg_0 = {1, 256, 32 GRAPH_DENSE_HINT(0, 1)};"
        source = b"#define GRAPH_M7_DENSE_PAIR 1\n" + config
        info = arm_layers.hardware(meta, source, "m7", "O3")
        self.assertEqual(info["dense_layers"][0]["default_rows"], 2)
        for invalid in (dict(index=False), dict(index="0 -D"), dict(width=255),
                        dict(outputs=0), dict(replay=1), dict(name="missing")):
            with patch.dict(entry, invalid), self.assertRaises(mc.ConversionError):
                arm_layers.hardware(meta, source, "m7", "O3")

    def test_latency_slack_guards_both_median_and_tail(self):
        """The compact outlier must lose despite having the fastest median tie."""
        rows = {name: dict(flash_bytes=size, ram_bytes=100)
                for size, name in enumerate(("tail", "slow", "near", "fast"))}
        values = {"tail": (100, 106), "slow": (106, 106), "near": (105, 105), "fast": (100, 100)}
        metrics = {name: dict(median_cycles=a, p95_cycles_nearest_rank=b)
                   for name, (a, b) in values.items()}
        with patch.object(measurements, "_compiled_runs",
                          return_value=(rows, set(rows), {}, metrics, {}, 32)):
            for slack, expected in ((0, "fast"), (4, "fast"), (5, "near")):
                actual = measurements.select_joint({}, {}, [], slack_pct=slack)
                self.assertEqual(actual["fastest"], "fast")
                self.assertEqual(actual["selected"], expected)
            for invalid in (True, -1, 6, 1.5):
                with self.assertRaises(mc.ConversionError):
                    measurements.select_joint({}, {}, [], slack_pct=invalid)

    def test_joint_memory_cost_and_exact_limits(self):
        asm = """  0 .text 00000008 0 0 0 2**2
    CONTENTS, ALLOC, LOAD, READONLY, CODE
  1 .data 00000004 0 0 0 2**2
    CONTENTS, ALLOC, LOAD, DATA
  2 .bss 00000010 0 0 0 2**3
    ALLOC
  3 .comment 000000ff 0 0 0 2**0
    CONTENTS, READONLY
"""
        stack = "c:1:1:leaf\t4\tstatic\nc:3:2:call\t16\tstatic\n"
        cost = arm_object.memory_cost(asm, stack, 12)
        self.assertEqual(cost, dict(flash_bytes=18, writable_bytes=30,
                                    model_stack_bytes=24))
        row = dict(cost, ram_bytes=100)
        self.assertEqual(joint_schedule.Limits(100, 18, 24).rejected(row), [])
        self.assertEqual(joint_schedule.Limits(99, 17, 23).rejected(row),
                         ["stack", "ram", "flash"])
        dynamic = arm_object.memory_cost(
            asm, stack.replace("static", "dynamic,bounded"), 12)
        self.assertIsNone(dynamic["model_stack_bytes"])
        self.assertIn("unbounded_stack", joint_schedule.Limits(100, 20).rejected(
            dict(dynamic, ram_bytes=None)))
        for value in (True, -1, 0, 2**32, 0.4):
            with self.assertRaises(mc.ConversionError):
                joint_schedule.Limits(value, 123)
        with self.assertRaises(mc.ConversionError):
            arm_object.memory_cost(asm.replace("2**2", "?"), stack, 12)

    def test_joint_compilation_pairs_each_object_with_its_own_layout(self):
        """Exercise real exports with a deterministic compiler fixture."""
        def compile_object(folder, flags, *, account_memory):
            self.assertTrue(account_memory)
            code = (folder / "model.c").read_bytes()
            small = "-DNN_GRAPH_USE_WINDOW=0" in flags
            body = hashlib.sha256(code + bytes([small])).digest()
            (folder / "model.o").write_bytes(body)
            return dict(object_sha256=hashlib.sha256(body).hexdigest(),
                        flash_bytes=200 if small else 201, model_stack_bytes=32,
                        writable_bytes=0, max_frame_bytes=24,
                        stack_qualifiers=["static"], load_bytes=196,
                        instructions=80, sp_relative_instructions=10)

        checkpoint = self.root / "network.pth"
        model = nn.Sequential(nn.Conv1d(1, 8, 5), nn.ReLU(), nn.MaxPool1d(2),
                              nn.Conv1d(8, 16, 3), nn.ReLU(), nn.Flatten(),
                              nn.Linear(16 * 28, 3)).eval()
        mc.save_graph_checkpoint(model, torch.randn(1, 1, 64), checkpoint)
        options = dict(limits=joint_schedule.Limits(8192, 200))
        plan = joint_schedule.plan_checkpoint
        out = self.root / "joint"
        with patch.object(arm_object.Toolchain, "locate") as locate:
            locate.return_value.version = "14.3.1"
            locate.return_value.build.side_effect = compile_object
            study = plan(checkpoint, out, emit_trials=True, **options)
            self.assertGreater(len(study["layouts"]), 1)
            self.assertEqual(study["selection"], "provisional")
            valid = [r for r in study["candidates"]
                     if not r["excluded"] and "identical_to" not in r]
            self.assertEqual({p.stem for p in (out / "trials").glob("*.o")},
                             {r["id"] for r in valid})
            self.assertEqual(study["io_bytes"], 76)
            for r in valid:
                self.assertEqual(r["flash_bytes"], 200)
                self.assertEqual(r["ram_bytes"], r["workspace_bytes"] + 76 + 32)
            timing = json.loads((out / "timings.template.json").read_bytes())
            timing.update(device="fixture", clock_hz=1000, memory="RAM",
                          weights_memory="Flash", timing_protocol="paired",
                          input_sha256="1"*64, host_sha256="2"*64)
            for i, row in enumerate(timing["runs"]):
                row.update(elf_sha256="4"*64, board_sha256="2"*64,
                           guards_verified=True, repeat_verified=True,
                           cycles=[1000-i]*5)
            path = self.root / "timing.json"
            path.write_text(json.dumps(timing), encoding="utf-8")
            chosen = self.root / "chosen"
            result = plan(checkpoint, chosen, timings=path, **options)
            winner = valid[-1]
            self.assertEqual(result["selected"], winner["id"])
            self.assertNotEqual(result["selected"], study["selected"])
            package = out / "layouts" / winner["layout"]
            for filename in ("model.c", "model.h", "manifest.json"):
                self.assertEqual((chosen / filename).read_bytes(),
                                 (package / filename).read_bytes())
            self.assertEqual((chosen / "model.o").read_bytes(),
                             (out / "trials" / (winner["id"]+".o")).read_bytes())
            self.assertFalse((chosen / "trials").exists())
            bad = self.root / "bad"
            for limits in (joint_schedule.Limits(8192, 199),
                           joint_schedule.Limits(8192, 200, 31),
                           joint_schedule.Limits(75, 201)):
                with self.assertRaises(mc.ConversionError):
                    plan(checkpoint, bad, limits=limits)
                self.assertFalse(bad.exists())
            with self.assertRaisesRegex(mc.ConversionError, "different compilation"):
                plan(checkpoint, bad, timings=path,
                     limits=joint_schedule.Limits(8191, 200))
            timing["runs"].pop()
            path.write_text(json.dumps(timing), encoding="utf-8")
            with self.assertRaises(mc.ConversionError):
                plan(checkpoint, bad, timings=path, **options)
            self.assertFalse(bad.exists())

    def test_distinct_trials_limits_and_atomic_publication(self):
        info = self.schedule("trial", emit_trials=True)
        self.assertEqual(len(info["candidates"]), 4)
        self.assertEqual(info["selected"], "default")
        trial = self.root / "trial"
        self.assertEqual(sorted(p.stem for p in (trial / "trials").iterdir()), ["default", "plain"])
        self.assertEqual(self.schedule("small", goal="size")["selected"], "plain")
        self.assertEqual((self.root / "small/model.o").read_bytes(), b"simple")
        self.assertEqual(self.schedule("frame", goal="stack")["selected"], "default")
        self.assertEqual(self.schedule("auto_cap", max_load_bytes=99)["selected"], "plain")
        for opts in (dict(goal="default", max_load_bytes=99), dict(goal="size", max_frame_bytes=20),
                     dict(goal="measured"), dict(max_load_bytes=True)):
            with self.assertRaises(mc.ConversionError):
                self.schedule("missing", **opts)
            self.assertFalse((self.root / "missing").exists())
        with self.assertRaises(mc.ConversionError):
            self.schedule("trial", goal="size")
        self.assertEqual((trial / "model.o").read_bytes(), b"regular")
        self.source.write_bytes(b"#define GRAPH_ALLOW_SIMD 0")
        with self.assertRaises(mc.ConversionError):
            self.schedule("portable")

    def test_layer_search_is_bounded_and_uses_validated_indices(self):
        path = self.package / "manifest.json"
        meta = json.loads(path.read_bytes())
        meta["nodes"] = [dict(op="conv2d", name=f"block{i}") for i in range(12)]
        windows = [dict(index=i, name=f"block{i}", macs=100+i, width=3, packed=i >= 6,
                        pool3=i < 6) for i in range(12)]
        meta["q28"]["kernel_candidates"]["layer_windows"] = windows
        source = self.source.read_bytes() + b"#define GRAPH_LAYER_SCHEDULE 1\n"
        variants = arm_layers.variants(meta, source, "m4", "O3")
        self.assertNotIn("strip4", variants)
        self.assertLessEqual(len(variants), 6)
        self.assertNotIn("layer_overrides", variants["pool3_all"])
        self.assertEqual(variants["pool35"]["switches"], ["-DNN_GRAPH_POOL3_LAYER=5"])
        self.assertEqual(variants["dsp6"]["layer_overrides"],
                         [dict(index=6, node="block6", kernel="dsp")])
        current = source + b"#ifndef NN_GRAPH_STRIP_COLUMNS\n#endif\n"
        packed = arm_layers.variants(meta, current, "m4", "O3")
        self.assertLessEqual(len(packed), 6)
        self.assertEqual(packed["strip4"]["switches"], ["-DNN_GRAPH_STRIP_COLUMNS=4"])
        self.assertNotIn("layer_overrides", packed["pool3_all_strip4"])
        self.assertIn("-DNN_GRAPH_PACK_CHANNELS=8", packed["strip4x8"]["switches"])
        with patch.dict(meta["q28"], mode="static", kernel_candidates={"layer_windows": windows[6:]}):
            static = arm_layers.variants(meta, current, "m7", "O2")
            self.assertNotIn("strip4x8", static)
            self.assertIn("-DNN_GRAPH_STATIC_PACK=1", static["strip4"]["switches"])
        self.source.write_bytes(source)
        path.write_text(json.dumps(meta), encoding="utf-8")
        info = self.schedule("layers", mix_layers=True, emit_trials=True)
        self.assertEqual(info["selected"], "default")
        self.assertEqual(len(list((self.root / "layers/trials").glob("*.o"))), 2)
        for options in (dict(mix_layers=True, level="Os"), dict(mix_layers=1)):
            with self.assertRaises(mc.ConversionError):
                self.schedule("invalid", **options)
        for invalid in (dict(index=True), dict(index=12), dict(index=1, name="block1"),
                        dict(packed=True), dict(name="bad -D"), dict(width=3.0), dict(macs=-1)):
            with self.subTest(invalid), self.assertRaises(mc.ConversionError):
                with patch.dict(windows[0], invalid):
                    arm_layers.variants(meta, source, "m7", "O2")

    def test_layer_override_must_beat_global_control_and_respect_budgets(self):
        study = self.schedule("ref")
        default, plain = study["candidates"][:2]
        control = dict(plain, id="pool3_all", object_sha256="1"*64)
        mixed = dict(plain, id="pool30", layer_overrides=[dict(index=0, kernel="pool3")],
                     object_sha256="2"*64)
        candidates = [default, plain, control, mixed]
        study["candidates"] = candidates
        timing = measurements.timing_template(study)
        timing.update(device="m4", clock_hz=168000000, memory="SRAM", weights_memory="Flash",
                      timing_protocol="paired", input_sha256="3"*64, host_sha256="4"*64)
        for run, value in zip(timing["runs"], (1200, 1100, 1000, 990)):
            run.update(elf_sha256="5"*64, board_sha256="4"*64, guards_verified=True,
                       repeat_verified=True, cycles=[value]*5)
        for series, expected in (([990]*5, "pool3_all"), ([960]*4+[1011], "pool3_all"),
                                 ([980]*5, "pool30")):
            timing["runs"][-1]["cycles"] = series
            result = measurements.select_compiled(study, timing, candidates)
            self.assertEqual(result["global_reference"], "pool3_all")
            self.assertEqual(result["selected"], expected)
        result = measurements.select_compiled(study, timing, [plain, mixed])
        self.assertEqual(result["global_reference"], "plain")
        self.assertEqual(result["selected"], "pool30")
        self.assertEqual(measurements.select_compiled(study, timing, [mixed])["selected"], "pool30")

    def test_budgeted_trials_exclude_oversize_default_and_require_full_coverage(self):
        info = self.schedule("bounded", goal="size", emit_trials=True, max_load_bytes=80)
        dest = self.root / "bounded"
        self.assertEqual(sorted(p.name for p in (dest / "trials").iterdir()), ["plain.o"])
        template = dest / "timings.template.json"
        timing = json.loads(template.read_bytes())
        self.assertEqual([r["id"] for r in timing["runs"]], ["plain"])
        timing.update(device="m4", clock_hz=168000000, memory="SRAM", weights_memory="Flash",
                      timing_protocol="paired", input_sha256="3"*64, host_sha256="4"*64)
        timing["runs"][0].update(elf_sha256="5"*64, board_sha256="4"*64, guards_verified=True,
                                 repeat_verified=True, cycles=[950]*5)
        path = self.root / "timings.json"
        path.write_text(json.dumps(timing), encoding="utf-8")
        pick = self.schedule("exact", goal="measured", timings=path, max_load_bytes=80)
        self.assertEqual(pick["selected"], "plain")
        self.assertEqual(pick["study_sha256"], info["study_sha256"])
        self.assertNotIn("paired_wins", pick["measurement"]["candidates"][0])
        for opts in (dict(max_load_bytes=100), dict(max_frame_bytes=24)):
            with self.assertRaises(mc.ConversionError):
                self.schedule("missing", goal="measured", timings=path, **opts)
            self.assertFalse((self.root / "missing").exists())
        self.schedule("frame_only", max_frame_bytes=24, emit_trials=True)
        self.assertEqual([p.name for p in (self.root / "frame_only/trials").iterdir()], ["default.o"])

    def test_measured_selection_and_rejection(self):
        study = self.schedule("study", emit_trials=True)
        path = self.root / "study/timings.template.json"
        timings = json.loads(path.read_bytes())
        with self.assertRaises(mc.ConversionError):
            self.schedule("invalid", goal="measured", timings=path)
        timings.update(device="board", clock_hz=168000000, memory="SRAM", weights_memory="Flash",
                       timing_protocol="first call", input_sha256="1"*64, host_sha256="2"*64)
        for row in timings["runs"]:
            row.update(elf_sha256="3"*64, board_sha256="2"*64, guards_verified=True,
                       repeat_verified=True, cycles=[1000]*5)
        row = timings["runs"][1]
        allowed = study["candidates"][:2]
        for series, expected in (([990]*5, "default"), ([900]*4 + [1011], "default"),
                                 ([900]*5, "plain")):
            row["cycles"] = series
            result = measurements.select_compiled(study, timings, allowed)
            self.assertEqual(result["selected"], expected)
        path.write_text(json.dumps(timings), encoding="utf-8")
        self.assertEqual(self.schedule("winner", goal="measured", timings=path)["selected"], "plain")
        self.assertEqual(json.loads((self.root / "winner/timings.json").read_bytes()), timings)
        limited = self.schedule("cap", goal="measured", timings=path, max_frame_bytes=24)
        self.assertEqual(limited["selected"], "default")
        for change in (dict(cycles=[1]*6), dict(cycles=[True]*5), dict(object_sha256="4"*64),
                       dict(id="default"), dict(board_sha256="5"*64), dict(guards_verified=False),
                       dict(repeat_verified=False), dict(clock_hz=1)):
            invalid = dict(timings, runs=[timings["runs"][0], dict(row, **change)])
            with self.subTest(change=change), self.assertRaises(mc.ConversionError):
                measurements.select_compiled(study, invalid, allowed)
        with self.assertRaises(mc.ConversionError):
            measurements.select_compiled(study, dict(timings, runs=[row]), allowed)
        self.source.write_bytes(self.source.read_bytes() + b"\n")
        with self.assertRaises(mc.ConversionError):
            self.schedule("stale", goal="measured", timings=path)
        path.write_bytes(b'{"runs": [], "runs": []}')
        with self.assertRaisesRegex(mc.ConversionError, "Duplicate"):
            compiler_schedule._read_json(path)


if __name__ == "__main__":
    unittest.main()
