"""Exercise the actual CLI and stdio pipes without adding an MCP test dependency."""

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

from ai4c_agent import interface, runner, worker
from generate_example_models import generate_examples
from model_converter import convert_checkpoint

CLI = [sys.executable, "-I", "-B", str(TOOLS / "ai4c.py")]


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get("AI4C_TEST_BUILD_DIR"))
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve() / "test models"
        generate_examples(cls.root, image_graph=True)
        cls.engine = runner.Runner(cls.root)

    def cli(self, *args, code=0):
        proc = subprocess.run([*CLI, *args, "--root", str(self.root)], capture_output=True,
                              cwd=self.root.parent, timeout=140)
        self.assertEqual(proc.returncode, code, (proc.stderr, proc.stdout))
        return json.loads(proc.stdout)

    def test_dynamic_plan_and_export_share_a_bounded_summary(self):
        options = ["--integer-rescale", "--precision", "int8"]
        plan = self.cli("plan", "image.pth", *options)
        deployed = self.cli("export", "image.pth", "dynamic_segments", *options)
        path = self.root / "dynamic_segments" / "manifest.json"
        segments = json.loads(path.read_bytes())["q28"]["segments"]
        self.assertTrue(segments)
        self.assertEqual(plan["peak_search"], deployed["peak_search"])
        self.assertEqual(plan["peak_search"], {
            "policy": "full", "predicted_layers": 0, "certified_layers": 0,
        })
        self.assertEqual(plan["integer_segments"], deployed["integer_segments"])
        self.assertEqual(plan["integer_segments"], {
            "count": len(segments),
            "transfers": sum(len(s["transfers"]) for s in segments),
            "logical_bytes": sum(s["logical_bytes"] for s in segments),
        })

    def test_mixed_activation_summary_matches_the_package(self):
        import torch
        from model_converter import save_graph_checkpoint

        layer = torch.nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False)
        layer.weight.detach().fill_(0.25)
        net = torch.nn.Sequential(torch.nn.Conv2d(2, 4, 1), torch.nn.SiLU(), layer).eval()
        save_graph_checkpoint(net, torch.ones(1, 2, 7, 9), self.root / "mixed.pth")
        options = ["--precision", "int8", "--mixed-activations"]
        plan = self.cli("plan", "mixed.pth", *options)
        export = self.cli("export", "mixed.pth", "wide", *options)
        info = json.loads((self.root / "wide/manifest.json").read_bytes())["graph_optimizations"]
        self.assertEqual(plan["int16_activation_count"], 1)
        for field, key in (("int16_activation_count", "int16_activation_nodes"),
                           ("silu_plane_count", "silu_plane_readers")):
            self.assertEqual(plan[field], export[field])
            self.assertEqual(export[field], len(info.get(key, {})))

    def test_configuration_launches_isolated_cli_and_info_needs_no_packages(self):
        config = self.cli("config", "--format", "json")["mcpServers"]["ai4c"]
        command = [config["command"], *config["args"]]
        self.assertEqual(command[:5], [*CLI, "mcp"])
        self.assertEqual(command[6], str(self.root))
        data = subprocess.check_output([*CLI[:3], "-S", CLI[3], "info"], timeout=20)
        self.assertIn("portable", json.loads(data)["targets"])
        result = self.cli("export", "image.pth", "invalid", "--trusted-module", code=2)
        self.assertEqual(result["code"], "invalid_arguments")

    def test_root_policy_and_resource_limits_apply_before_deserialization(self):
        for name in ("../model.pth", "sub/../cnn.pth", str(self.root / "cnn.pth"),
                     r"\\host\share\bad.pth", "C:data.pth", "con.pth", "file:stream.pth"):
            with self.subTest(name=name), self.assertRaises(interface.RequestError):
                interface.validate("plan", {"checkpoint": name}, self.root)
        base = dict(checkpoint="image.pth", output_dir="invalid")
        for override in ({"output_dir": ".."}, {"output_dir": "nested/out"}, {"memory_mib": 9999},
                         {"activation_policy": "static"}, {"ram_budget_bytes": True},
                         {"verify_max_abs": float("nan")}, {"runtime_target": "unknown"},
                         {"verify_min_accuracy": .8}, {"calibration_data": "missing.npy"}):
            with self.subTest(override=override), self.assertRaises(interface.RequestError):
                interface.validate("export", dict(base, **override), self.root)
        for limits in ({"timeout": 0}, {"memory_mib": 0}, {"memory_mib": 16385}):
            with self.assertRaises(interface.RequestError):
                runner.Runner(self.root, **limits)
        archive = self.root / "compressed.pth"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
            output.writestr("payload", bytes(512))
        with patch.object(interface, "MAX_UNPACKED", 511), self.assertRaises(interface.RequestError):
            worker._check_archive(str(archive))

    def test_failed_exports_preserve_files_and_remove_staging(self):
        dest = self.root / "previous"
        dest.mkdir()
        marker = dest / "keep"
        marker.write_bytes(b"untouched")
        self.assertFalse(self.engine.run("export", dict(checkpoint="cnn.pth", output_dir=dest.name))["ok"])
        self.assertEqual(marker.read_bytes(), b"untouched")
        args = dict(checkpoint="cnn.pth", output_dir="rejected")
        changed = self.engine.run("export", dict(args, expected_sha256="0" * 64))
        self.assertEqual(changed["code"], "model_changed")
        # Deterministically exercise the timeout branch even on a fast machine.
        with patch("ai4c_agent.runner.time", **{"monotonic.side_effect": [0, 300]}):
            self.assertEqual(self.engine.run("export", args)["code"], "timeout")
        self.assertFalse((self.root / "rejected").exists())
        self.assertFalse(list(self.root.glob(".ai4c-*")))

    def test_cli_plan_budget_and_no_publication_when_over_budget(self):
        opts = ("--ram-budget-bytes", "1")
        plan = self.cli("plan", "cnn.pth", *opts, code=3)
        self.assertFalse(plan["fits_budget"])
        self.assertGreater(plan["budget"]["ram_shortfall_bytes"], 0)
        self.assertFalse(self.cli("export", "cnn.pth", "too_large", *opts, code=2)["ok"])
        self.assertFalse((self.root / "too_large").exists())

    def start_server(self):
        self.proc = subprocess.Popen([*CLI, "mcp", "--root", str(self.root)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(self.stop_server)
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.collect)
        self.reader.start()

    def collect(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(b"")

    def stop_server(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=15)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.reader.join(timeout=5)
            self.proc.stdout.close()
        self.assertEqual(self.proc.returncode, 0)

    def send(self, method, call_id=None, **params):
        message = dict(jsonrpc="2.0", method=method, params=params)
        if call_id is not None:
            message["id"] = call_id
        self.proc.stdin.write(interface.encode(message) + b"\n")
        self.proc.stdin.flush()

    def receive(self, call_id):
        raw = self.lines.get(timeout=130)
        self.assertTrue(raw, "Server closed stdout before replying")
        packet = json.loads(raw)
        self.assertEqual(packet["id"], call_id)
        return packet

    def connect(self):
        self.start_server()
        self.send("initialize", 1, protocolVersion="2025-11-25", capabilities={},
                  clientInfo={"name": "ai4c-test", "version": "1"})
        self.assertIn("tools", self.receive(1)["result"]["capabilities"])
        self.send("notifications/initialized")

    def test_stateless_discovery_version_checks_and_calls(self):
        self.start_server()
        prefix = "io.modelcontextprotocol/"
        meta = {prefix + "protocolVersion": "2026-07-28", prefix + "clientCapabilities": {}}
        self.send("server/discover", 1, _meta=meta)
        discovered = self.receive(1)["result"]
        self.assertIn("2026-07-28", discovered["supportedVersions"])
        self.assertEqual(discovered["_meta"][prefix + "serverInfo"]["name"], "ai4c")
        self.send("tools/list", 2)
        self.assertEqual(self.receive(2)["error"]["code"], -32602)
        self.send("tools/list", 3, _meta={**meta, prefix + "protocolVersion": "unknown"})
        self.assertEqual(self.receive(3)["error"]["code"], -32022)
        self.send("tools/list", 4, _meta=meta)
        self.assertEqual(len(self.receive(4)["result"]["tools"]), 3)
        self.send("tools/call", 5, _meta=meta, name="ai4c_plan", arguments={"checkpoint": "rnn.pth"})
        response = self.receive(5)["result"]
        self.assertEqual(response["resultType"], "complete")
        self.assertTrue(response["structuredContent"]["fits_budget"])

    def test_stdio_recovery_busy_cancellation_and_eof(self):
        self.connect()
        self.proc.stdin.write(b"{\n" + b"x" * (interface.MAX_PACKET + 2) + b"\n")
        self.send("shell", 2)
        for code in (-32700, -32600):
            self.assertEqual(self.receive(None)["error"]["code"], code)
        self.assertEqual(self.receive(2)["error"]["code"], -32601)
        self.send("tools/call", 3, name="ai4c_export",
                  arguments=dict(checkpoint="lstm.pth", output_dir="cancelled"))
        self.send("tools/call", 4, name="ai4c_info")
        self.send("notifications/cancelled", requestId=3)
        self.send("ping", 5)
        self.assertEqual(self.receive(4)["result"]["structuredContent"]["code"], "busy")
        self.assertEqual(self.receive(5)["result"], {})
        self.doCleanups()
        self.assertFalse((self.root / "cancelled").exists())
        self.assertFalse(list(self.root.glob(".ai4c-*")))

    def test_stdio_static_export_matches_api_and_replays_c(self):
        self.connect()
        self.send("tools/list", 2)
        listing = self.receive(2)["result"]["tools"]
        self.assertEqual([t["name"] for t in listing], ["ai4c_info", "ai4c_plan", "ai4c_export"])
        self.assertTrue(all(not t["inputSchema"]["additionalProperties"] for t in listing))
        args = dict(checkpoint="image.pth", runtime_target="portable", activation_policy="static")
        self.send("tools/call", 3, name="ai4c_plan", arguments=args)
        plan = self.receive(3)["result"]["structuredContent"]
        self.assertTrue(plan["calibration_required"])
        rng = np.random.default_rng(77)
        for name in ("cal", "test"):
            np.save(self.root / (name + ".npy"), rng.random((5, 3, 16, 24), dtype=np.float32))
        (self.root / "io.json").write_text('{"layout":"NCHW","channels":["R","G","B"]}', encoding="utf-8")
        self.send("tools/call", 4, name="ai4c_export", arguments=dict(
            args, output_dir="static", expected_sha256=plan["checkpoint_sha256"],
            calibration_data="cal.npy", verify_data="test.npy", verify_max_abs=.1, io_contract="io.json"))
        result = self.receive(4)["result"]
        self.assertFalse(result["isError"], result)
        out = result["structuredContent"]
        self.assertEqual(out, json.loads(result["content"][0]["text"]))
        self.assertEqual(out["budget"], plan["budget"])
        self.assertEqual(out["verification"]["status"], "passed")
        self.assertEqual(out["verification"]["samples"], 5)
        manifest = json.loads((self.root / "static" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(out["acceptance"], manifest["acceptance"])
        self.assertEqual(out["resources"], plan["resources"])
        self.assertEqual(manifest["io_contract"]["channels"], ["R", "G", "B"])
        self.assertEqual(out["acceptance"]["numerical"]["status"], "passed")
        self.assertEqual(out["acceptance"]["task"]["status"], "not_run")
        self.assertEqual(out["acceptance"]["numerical"]["reference"], "fp32_c")
        convert_checkpoint(self.root / "image.pth", self.root / "direct", bundle_runtime=True,
                           runtime_target="portable", activation_policy="static",
                           calibration_data=self.root / "cal.npy")
        for filename in ("model.c", "model.h"):
            self.assertEqual((self.root / "direct" / filename).read_bytes(),
                             (self.root / "static" / filename).read_bytes())


if __name__ == "__main__":
    unittest.main()
