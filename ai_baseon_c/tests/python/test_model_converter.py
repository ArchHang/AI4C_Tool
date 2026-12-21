"""Compile exported graphs and compare them with PyTorch and independent integer oracles.

Run with a Python environment containing torch/numpy and gcc on PATH:
  python -m unittest discover -s tests/python -p test_model_converter.py -v
"""

import _ctypes
import ctypes as ct
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

LIBRARY = Path(__file__).resolve().parents[2]
TEST_BUILD_DIR = Path(os.environ.get("AI4C_TEST_BUILD_DIR") or tempfile.gettempdir())
REPOSITORY = LIBRARY.parent
sys.path.insert(0, str(LIBRARY / "tools"))

from ai4c_version import COPYRIGHT
from library_sources import runtime_sources
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.emitter import c_array, quantize_parameters, workspace_members
from model_converter.loaders import CNNVoiceClassifier, load_checkpoint
from model_converter.publication import staged_export
from model_converter.schema import ModelSpec, parse_spec, validate_portable_storage
from model_converter.quantization import quantize_rows
import verify_cnn_model as cnn_oracle
import verify_models as recurrent_oracle


def make_cnn(length=64, channels_per_layer=(2, 3, 4)):
    torch.manual_seed(1701)
    model = CNNVoiceClassifier()
    layers, channels, width = [], 1, length
    for outputs in channels_per_layer:
        layers.extend((nn.Conv1d(channels, outputs, 5, bias=True), nn.BatchNorm1d(outputs),
                       nn.ReLU(), nn.MaxPool1d(2)))
        width = (width - 4) // 2
        channels = outputs
    layers.append(nn.Flatten())
    model.model = nn.Sequential(*layers)
    model.dropout = nn.Dropout(0.4)
    model.fc1 = nn.Linear(width * channels, 5)
    model.fc2 = nn.Linear(5, 3)
    with torch.no_grad():
        for index in (1, 5, 9):
            model.model[index].running_mean.uniform_(-0.2, 0.2)
            model.model[index].running_var.uniform_(0.25, 1.5)
            model.model[index].weight.uniform_(0.8, 1.2)
            model.model[index].bias.uniform_(-0.2, 0.2)
    return model.eval()


def make_recurrent(kind, hidden=5, width=3, classes=3):
    torch.manual_seed(1702)
    recurrent = nn.RNN(width, hidden, batch_first=True) if kind == "rnn" else nn.LSTM(width, hidden, batch_first=True)
    head = nn.Linear(hidden, classes)
    state = {"rnn." + key: value for key, value in recurrent.state_dict().items()}
    state.update({"head." + key: value for key, value in head.state_dict().items()})
    return state, recurrent.eval(), head.eval()


def rebuild_cnn(state, metadata):
    model = CNNVoiceClassifier()
    layers = []
    for layer_index, index in enumerate((0, 4, 8)):
        outputs, inputs, _ = state[f"model.{index}.weight"].shape
        epsilon = metadata.get("bn_eps", [1e-5] * 3)[layer_index]
        layers.extend((nn.Conv1d(inputs, outputs, 5, bias=f"model.{index}.bias" in state),
                       nn.BatchNorm1d(outputs, eps=epsilon), nn.ReLU(), nn.MaxPool1d(2)))
    model.model = nn.Sequential(*layers, nn.Flatten())
    hidden, flattened = state["fc1.weight"].shape
    classes = state["fc2.weight"].shape[0]
    model.dropout = nn.Dropout(0.4)
    model.fc1, model.fc2 = nn.Linear(flattened, hidden), nn.Linear(hidden, classes)
    model.load_state_dict(state)
    return model.eval()


class CLayoutTests(unittest.TestCase):
    def check_c99(self, path, source):
        # Some hosts accept newer language features even with -std=c99.
        # Check inactive preprocessor arms and private kernel templates too.
        self.assertNotRegex(
            source,
            r"\b(?:_Alignas|_Alignof|_Atomic|_Generic|_Noreturn|_Static_assert|"
            r"_Thread_local|static_assert|max_align_t|(?:FLT|DBL|LDBL)_TRUE_MIN|"
            r"timespec_get|TIME_UTC|aligned_alloc|at_quick_exit|quick_exit)\b"
            r"|#\s*include\s*[<\"](?:stdalign|stdatomic|stdnoreturn|threads|uchar)\.h",
            str(path),
        )

    def check_layout(self, path):
        """Catch common template regressions without requiring clang-format at export time."""
        source = path.read_text(encoding="utf-8")
        self.check_c99(path, source)
        self.assertFalse(source.startswith("\n"), path)
        self.assertTrue(source.endswith("\n") and not source.endswith("\n\n"), path)
        previous = ""
        for number, line in enumerate(source.splitlines(), 1):
            where = f"{path}:{number}"
            width = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in line)
            self.assertLessEqual(width, 100, where)
            self.assertEqual(line, line.rstrip(), where)
            self.assertNotIn("\t", line, where)
            # A preprocessor boundary is not another statement in this arm.
            # Retain the closing brace across #endif to check the next line.
            if previous == "    }" and line.strip() == "#endif":
                continue
            if previous == "    }" and line.strip() == "#else":
                previous = line
                continue
            if not line:
                self.assertTrue(previous and not previous.endswith("{"), where)
            elif line.lstrip().startswith("}"):
                self.assertTrue(previous, where)
            elif previous == "    }" and line.startswith("    "):
                self.fail(f"{where} needs a paragraph after the outer block")
            elif line.startswith("    return ") and previous and not previous.startswith(("{", "#", "    /*")):
                self.fail(f"{where} needs a paragraph before the final return")
            previous = line

    def test_conditional_arm_still_needs_a_gap_before_the_next_statement(self):
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            path = Path(tmp) / "arm.c"
            branch = ("void f(void)\n{\n    #if A\n    if (a) {\n        a++;\n"
                      "    }\n    #else\n    if (b) {\n        b++;\n    }\n"
                      "    #endif\n")
            path.write_text(branch + "\n    next();\n}\n", encoding="utf-8")
            self.check_layout(path)
            path.write_text(branch + "    next();\n}\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "outer block"):
                self.check_layout(path)

    def test_c99_harnesses_and_templates(self):
        for folder in ("tests", "tools"):
            for path in (LIBRARY / folder).rglob("*"):
                if path.is_file() and path.name.endswith((".c", ".h", ".c.in", ".h.in")):
                    with self.subTest(path=path):
                        self.check_c99(path, path.read_text(encoding="utf-8"))

    def test_runtime_layout(self):
        for folder in ("include", "src", "tests/fixtures/recurrent", "tools/model_converter"):
            for path in (LIBRARY / folder).rglob("*.[ch]"):
                with self.subTest(path=path):
                    self.check_layout(path)

    def test_both_export_paths_preserve_paragraphs(self):
        TEST_BUILD_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            torch.save({"state_dict": make_cnn().state_dict(), "metadata": {"input_length": 64}},
                       root / "cnn.pth")
            save_graph_checkpoint(nn.Conv2d(1, 2, 3).eval(), torch.zeros(1, 1, 5, 5),
                                  root / "image.pth")
            for name, options in (("cnn", {"cache_policy": "packed"}), ("image", {})):
                dest = root / name
                convert_checkpoint(root / f"{name}.pth", dest, precision="both",
                                   prefix="acoustic_event_recognition_microcontroller_model", **options)
                for filename in ("model.c", "model.h", "example.c"):
                    with self.subTest(model=name, filename=filename):
                        self.check_layout(dest / filename)
                source = (dest / "model.c").read_text(encoding="utf-8")
                header = (dest / "model.h").read_text(encoding="utf-8")
                for text in (source, header):
                    self.assertEqual(text.count(f"生成工具 AI4C Tool，{COPYRIGHT}"), 1)
                self.assertEqual(source.count("@file "), 1)
                self.assertIn("默认入口调用 acoustic_event_recognition_microcontroller_model_run_fp32", source)
                if name == "cnn":
                    self.assertIn("卷积块 1", source)
                    self.assertIn("写入 q_b", source)
                else:
                    self.assertIn("内嵌源码 graph_conv.c.in", source)
                    self.assertIn("节点 0 的权重", source)
                self.assertIn("const uintptr_t second_address = (uintptr_t)second;\n\n    if", source)
                self.assertIn("return CNN_POINTER_NULL;\n    }\n\n    if (workspace_bytes", source)
                self.assertNotRegex(source, r"\n\};\nstatic const (?:float|int8_t) \w+\[")

    def test_graph_comments_track_output_storage_and_fused_views(self):
        from generate_example_models import image_classifier

        with tempfile.TemporaryDirectory(dir=TEST_BUILD_DIR) as tmp:
            root = Path(tmp)
            model = image_classifier().eval()
            checkpoint = save_graph_checkpoint(model, torch.zeros(1, 3, 16, 24), root / "image.pth")
            package = root / "export"
            convert_checkpoint(checkpoint, package, precision="int8", q28=True)
            source = (package / "model.c").read_text(encoding="utf-8")
            self.check_layout(package / "model.c")
            self.check_layout(package / "model.h")
            self.assertIn("默认入口调用 ai_model_run_quantized", source)
            self.assertIn("节点 3 至 4，conv2d + relu", source)
            self.assertIn("读取节点 5 的视图 6", source)
            self.assertIn("节点 7，linear", source)
            # The float pool output uses word indexing. The integer mean writes bytes.
            pool = re.search(r"输出 FP32 \[1 x 8 x 8 x 12\]，arena 字节偏移 (\d+)。 \*/\n"
                             r"    graph_pool\([^;]*workspace->arena \+ (\d+)u", source)
            mean = re.search(r"输出 INT8 \[1 x 8\]，arena 字节偏移 (\d+)。[^;]*"
                             r"const graph_q28_join_t join_5[^;]*;\s*"
                             r"if \(graph_q28_join\(&join_5,[^,]*workspace->arena \+ (\d+)u", source)
            self.assertIsNotNone(pool)
            self.assertIsNotNone(mean)
            self.assertEqual(int(pool[1]), 4 * int(pool[2]))
            self.assertEqual(int(mean[1]), int(mean[2]))

    def test_streamed_arrays_preserve_values_across_chunks(self):
        for dtype, value in ((np.int8, -128), (np.int32, -2147483648),
                             (np.float32, -np.finfo(np.float32).max)):
            data = np.resize(np.array([value, 0, 1], dtype=dtype), 2051)
            lines = c_array("weights", data).splitlines()[1:-1]
            self.assertLessEqual(max(map(len, lines)), 100)
            tokens = (item.strip().removesuffix("f") for item in "".join(lines).split(",") if item.strip())
            np.testing.assert_array_equal(np.fromiter(tokens, dtype=dtype), data)


class ExportedModel:
    def __init__(self, directory, spec, precision="both", extra_flags=(), cache_policy="none",
                 recurrent_block=1):
        suffix = ".dll" if os.name == "nt" else ".so"
        destination = directory / ("inference" + suffix)
        cmd = ["gcc", "-std=c99", "-pedantic-errors", "-O3", "-ffp-contract=off",
               "-Wall", "-Wextra", "-Werror",
               "-shared", "-I" + str(LIBRARY / "include"), "-I" + str(directory)]
        if os.name != "nt":
            cmd.append("-fPIC")
        cmd.extend(extra_flags)
        cmd.append(str(directory / "model.c"))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        runtime = manifest.get("bundled_runtime")
        if runtime:
            cmd.extend(str(directory / "runtime" / name) for name in runtime["sources"])
        else:
            cmd.extend(str(LIBRARY / "src" / name) for name in runtime_sources(spec.architecture))
        subprocess.run(cmd + ["-lm", "-o", str(destination)], check=True, capture_output=True, text=True)
        self.library = ct.CDLL(str(destination))
        types = {"uint8_t": ct.c_uint8, "int8_t": ct.c_int8, "int16_t": ct.c_int16, "int32_t": ct.c_int32,
                 "int": ct.c_int, "float": ct.c_float}
        members = [(item["type"], item["name"], item["elements"]) for item in manifest["workspace_members"]]
        self.workspace_type = type("Workspace", (ct.Structure,),
                                   {"_fields_": [(name, types[ctype] * size) for ctype, name, size in members]})
        self.workspace = self.workspace_type()
        self.dimensions = spec.dimensions
        for name in ("workspace_size", "workspace_alignment"):
            function = getattr(self.library, "ai_model_" + name)
            function.restype = ct.c_size_t
            function.argtypes = []
        if (self.library.ai_model_workspace_size() != ct.sizeof(self.workspace)
                or self.library.ai_model_workspace_alignment() != ct.alignment(self.workspace_type)):
            self.close()
            raise AssertionError("C workspace size or alignment disagrees with the export manifest")
        self.library.ai_model_init.argtypes = [ct.c_void_p, ct.c_size_t]
        self.library.ai_model_init.restype = ct.c_int32
        status = self.library.ai_model_init(ct.byref(self.workspace), ct.sizeof(self.workspace))
        if status != 0:
            self.close()
            raise AssertionError(f"C workspace initialization returned status {status}")
        for name in ("run", "run_fp32", "run_int8", "run_quantized"):
            function = getattr(self.library, "ai_model_" + name, None)
            if function:
                function.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p]
                function.restype = ct.c_int32

    def run(self, input_values, name="run_int8"):
        values = np.ascontiguousarray(input_values)
        logits = np.zeros(self.dimensions["num_classes"], np.float32)
        status = getattr(self.library, "ai_model_" + name)(values.ctypes.data, values.size,
                                                          logits.ctypes.data, logits.size,
                                                          ct.byref(self.workspace))
        if status != 0:
            raise AssertionError(f"{name} returned status {status}")
        return logits

    def close(self):
        if self.library is not None:
            handle = self.library._handle
            self.library = None
            if os.name == "nt":
                _ctypes.FreeLibrary(handle)
            else:
                _ctypes.dlclose(handle)


def oracle_parameters(spec, weight_scaling="maxabs"):
    q, _ = quantize_parameters(spec, weight_scaling=weight_scaling)
    p = dict(spec.arrays, **q, **spec.dimensions)
    for key in ("weight", "weight_q", "weight_scale", "bias"):
        p["out_" + ("w" if key == "weight" else "w_q" if key == "weight_q" else
                     "w_scale" if key == "weight_scale" else "b")] = p["out_" + key]
    p["w_ih_q"] = p.pop("w_ih_q")
    return p


def reference_eca_codes(feature, spec, scale):
    """Independent FP64 description of attention on the post-ReLU (zero-point 0) codes."""
    if not spec.dimensions.get("eca_kernel_size"):
        return feature
    kernel = spec.arrays["eca_weight"].astype(np.float64)
    means = np.pad(feature.mean(1) * float(scale), len(kernel) // 2)
    scores = np.correlate(means, kernel, "valid")
    gates = 1.0 / (1.0 + np.exp(-scores))
    return np.rint(feature * gates[:, None]).astype(feature.dtype)


def cnn_reference(spec, q_input, weight_scaling="maxabs"):
    quantized, _ = quantize_parameters(spec, weight_scaling=weight_scaling)
    arrays = dict(spec.arrays, **quantized)
    feature = q_input.reshape(spec.dimensions["input_channels"], spec.dimensions["input_length"])
    scale = np.float32(1 / 255)
    for layer in range(3):
        feature, scale = cnn_oracle.dyn_conv_quant(feature, arrays[f"conv{layer}_weight_q"],
                          arrays[f"conv{layer}_weight_scale"], arrays[f"conv{layer}_bias"], scale)
        feature = cnn_oracle.pool_u8(feature)
    feature = reference_eca_codes(feature, spec, scale)
    if spec.schema == "cnn_voice_gap_v1":
        feature = np.rint(np.mean(feature, axis=1)).astype(np.uint8)
    hidden = ((feature.reshape(-1).astype(np.int64) @ arrays["fc1_weight_q"].astype(np.int64).T)
              .astype(np.float32) * (arrays["fc1_weight_scale"] * scale) + arrays["fc1_bias"])
    fc_scale = max(np.float32((hidden.max() - hidden.min()) / np.float32(255)), np.float32(1e-9))
    if hidden.max() - hidden.min() < np.float32(255) * np.float32(1e-9):
        magnitude = max(abs(hidden.min()), abs(hidden.max()))
        fc_scale = np.float32(magnitude / np.float32(128)) if magnitude > 1e-9 else np.float32(1e-9)
        zp = 255 if hidden.min() < 0 else 0
    else:
        minimum = min(np.float32(hidden.min()), np.float32(0))
        maximum = max(np.float32(hidden.max()), np.float32(0))
        fc_scale = max(np.float32((maximum - minimum) / np.float32(255)), np.float32(1e-9))
        zp = int(np.rint(np.clip(np.float32(-minimum) / fc_scale, 0, 255)))
    hidden_q = cnn_oracle.quantize_u8_py(hidden, fc_scale, zp)
    logits = ((hidden_q.astype(np.int64) - zp) @ arrays["fc2_weight_q"].astype(np.int64).T).astype(np.float32)
    return logits * (arrays["fc2_weight_scale"] * fc_scale) + arrays["fc2_bias"]


@unittest.skipUnless(shutil.which("gcc"), "gcc is required for compiled generated-model validation")
class ConverterTests(unittest.TestCase):
    def test_export_root_rejects_directory_links_before_and_after_staging(self):
        regular = self.directory / "real"
        (regular / "nested").mkdir(parents=True)
        marker = regular / "notes.txt"
        marker.write_bytes(b"preserve")
        alias = self.directory / "alias"

        def link():
            if os.name == "nt":
                import _winapi
                _winapi.CreateJunction(str(regular), str(alias))
            else:
                alias.symlink_to(regular, target_is_directory=True)

        with self.assertRaisesRegex(ConversionError, "redirects elsewhere"):
            with staged_export(alias, allow_existing=True) as stage:
                (stage / "model.c").write_bytes(b"must not publish")
                link()  # The destination changes while generation is in progress.
        with self.assertRaisesRegex(ConversionError, "redirects elsewhere"):
            with staged_export(alias, allow_existing=True):
                self.fail("Generation should not start with a redirected target")
        if os.name == "nt":
            alias.rmdir()
        else:
            alias.unlink()
        self.assertEqual(list(regular.glob("model.c")), [])
        # A normal relative path ending in '..' still resolves to this existing directory.
        original_cwd = Path.cwd()
        try:
            os.chdir(self.directory)
            with staged_export(Path("real") / "nested" / "..", allow_existing=True) as stage:
                (stage / "model.c").write_bytes(b"complete")
        finally:
            os.chdir(original_cwd)
        self.assertEqual((regular / "model.c").read_bytes(), b"complete")
        self.assertEqual(marker.read_bytes(), b"preserve")

    def test_parallel_exports_can_create_a_common_parent(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        start = Barrier(4)

        def publish(dst):
            start.wait(timeout=10)
            with staged_export(dst) as stage:
                (stage / "model.c").write_text(dst.name, encoding="utf-8")
            return (dst / "model.c").read_text(encoding="utf-8")

        with ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(5):
                parent = self.directory / f"shared-{i}"
                paths = [parent / f"export-{n}" for n in range(4)]
                self.assertEqual(list(pool.map(publish, paths)), [p.name for p in paths])

    def _cli_checkpoints(self):
        paths = {}
        for arch in ("cnn", "rnn", "lstm"):
            path = self.directory / (arch + ".pth")
            if arch == "cnn":
                state, metadata = make_cnn().state_dict(), {"input_length": 64}
            else:
                state, _, _ = make_recurrent(arch)
                metadata = {"schema": "rnn_tanh_v1" if arch == "rnn" else "lstm_ifgo_v1", "seq_length": 7}
            torch.save({"state_dict": state, "metadata": metadata}, path)
            paths[arch] = path
        return paths

    def test_depthwise_cli_and_api_are_exclusive_validate_shape_and_preserve_last_export(self):
        from model_converter.cli import main
        path = self.directory / "dw.pth"
        other = self.directory / "grouped.pth"
        sample = torch.zeros(1, 4, 3, 5)
        save_graph_checkpoint(nn.Conv2d(4, 8, 1, groups=4).eval(), sample, path)
        save_graph_checkpoint(nn.Conv2d(4, 8, 1, groups=2).eval(), sample, other)
        dest = self.directory / "dw"
        args = [str(path), "--output-dir", str(dest), "--precision", "both", "--depthwise-per-channel"]
        with patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(main(args), 0)
        receipt = (dest / "manifest.json").read_bytes()
        self.assertEqual(len(json.loads(receipt)["depthwise_per_channel_nodes"]), 1)
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as rejected:
            main(args + ["--fp32-depthwise"])
        self.assertEqual(rejected.exception.code, 2)
        for checkpoint, options in ((other, {}), (path, {"fp32_depthwise": True}),
                                    (path, {"precision": "fp32"})):
            with self.subTest(options=options), self.assertRaises(ConversionError):
                convert_checkpoint(checkpoint, dest, depthwise_per_channel=True, **options)
        self.assertEqual((dest / "manifest.json").read_bytes(), receipt)
        self.assertFalse(list(self.directory.glob(".studio-export-*")))

    def test_cli_retires_only_unchanged_previous_runtime_on_architecture_and_bundle_change(self):
        paths = self._cli_checkpoints()
        output = self.directory / "package"
        output.mkdir()
        (output / "board_notes.txt").write_bytes(b"preserve")
        for arch in ("lstm", "rnn", "cnn"):
            manifest = convert_checkpoint(paths[arch], output, bundle_runtime=True)
            expected = set(manifest["bundled_runtime"]["hashes"])
            files = {p.relative_to(output / "runtime").as_posix()
                     for p in (output / "runtime").rglob("*") if p.is_file()}
            self.assertEqual(files, expected)
        runtime = output / "runtime"
        program = self.directory / ("model.exe" if os.name == "nt" else "model")
        subprocess.run(["gcc", "-std=c99", "-I" + str(runtime), str(output / "example.c"),
                        str(output / "model.c"), *map(str, runtime.glob("*.c")), "-lm", "-o", str(program)],
                       check=True, capture_output=True)
        subprocess.run([str(program)], check=True, capture_output=True)
        manifest = convert_checkpoint(paths["cnn"], output, bundle_runtime=False)
        self.assertNotIn("bundled_runtime", manifest)
        self.assertFalse(runtime.exists())
        self.assertEqual((output / "board_notes.txt").read_bytes(), b"preserve")

    def test_cli_preserves_custom_runtime_and_rolls_back_runtime_removal(self):
        paths = self._cli_checkpoints()
        output = self.directory / "package"
        convert_checkpoint(paths["lstm"], output, bundle_runtime=True)

        def snapshot():
            return {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}

        original = snapshot()
        runtime = output / "runtime"
        for name in ("lstm.c", "lstm.h", "board_local.c"):
            changed = runtime / name
            changed.write_bytes(b"local customization")
            edited = snapshot()
            with self.assertRaisesRegex(ConversionError, "choose a new export directory"):
                convert_checkpoint(paths["cnn"], output, bundle_runtime=True)
            self.assertEqual(snapshot(), edited)
            if changed.relative_to(output) in original:
                changed.write_bytes(original[changed.relative_to(output)])
            else:
                changed.unlink()

        replace = Path.replace

        def interrupt_manifest(source, destination):
            if (destination == output / "manifest.json" and source.parent.parent.name.startswith(".studio-export-")
                    and source.parent.name == "package"):
                self.assertFalse(runtime.exists())  # The old tree has actually been retired.
                raise OSError("interrupted manifest publication")
            return replace(source, destination)

        with patch.object(Path, "replace", interrupt_manifest):
            with self.assertRaisesRegex(OSError, "interrupted manifest"):
                convert_checkpoint(paths["cnn"], output, bundle_runtime=False)
        self.assertEqual(snapshot(), original)
        self.assertFalse(list(self.directory.glob(".studio-export-*")))

    def test_cli_stages_new_packages_and_rolls_back_existing_files_on_refresh(self):
        checkpoint = self.directory / "model.pth"
        torch.save({"state_dict": make_cnn().state_dict(), "metadata": {"input_length": 64}}, checkpoint)
        output = self.directory / "package"
        with patch("model_converter.emitter.export_runtime", side_effect=OSError("injected failure")):
            with self.assertRaisesRegex(OSError, "injected failure"):
                convert_checkpoint(checkpoint, output, bundle_runtime=True)
        self.assertFalse(output.exists())
        convert_checkpoint(checkpoint, output)
        original = {p.name: p.read_bytes() for p in output.iterdir()}
        (output / "user.txt").write_bytes(b"unchanged")
        (output / "runtime").write_bytes(b"file in place of directory")
        with self.assertRaisesRegex(ConversionError, "requires a directory"):
            convert_checkpoint(checkpoint, output, precision="fp32", bundle_runtime=True)
        for name, contents in original.items():
            self.assertEqual((output / name).read_bytes(), contents)
        self.assertEqual((output / "runtime").read_bytes(), b"file in place of directory")
        (output / "runtime").unlink()
        with (output / ".model-converter.lock").open("x"):
            with self.assertRaisesRegex(ConversionError, "publishing"):
                convert_checkpoint(checkpoint, output, precision="fp32", bundle_runtime=True)
        (output / ".model-converter.lock").unlink()
        convert_checkpoint(checkpoint, output, precision="fp32", bundle_runtime=True)
        self.assertNotEqual((output / "model.c").read_bytes(), original["model.c"])
        self.assertTrue((output / "runtime/cnn.c").is_file())
        self.assertEqual((output / "user.txt").read_bytes(), b"unchanged")
        self.assertFalse(list(self.directory.glob(".studio-export-*")))

    def setUp(self):
        TEST_BUILD_DIR.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="model_converter_", dir=TEST_BUILD_DIR)
        self.directory = Path(self.temp.name)
        self.report_directory = TEST_BUILD_DIR if os.environ.get("AI4C_TEST_BUILD_DIR") else self.directory
        self.native_models = []

    def tearDown(self):
        for model in self.native_models:
            model.close()
        self.temp.cleanup()

    def export(self, state, metadata, precision="both", *, oracle_sources=(), **options):
        checkpoint = self.directory / (str(len(self.native_models)) + ".pth")
        torch.save({"state_dict": state, "metadata": metadata}, checkpoint)
        destination = self.directory / ("export" + str(len(self.native_models)))
        manifest = convert_checkpoint(checkpoint, destination, precision=precision, **options)
        spec = parse_spec(state, metadata, options.get("architecture", "auto"),
                          options.get("input_length"), options.get("seq_length"))
        native = ExportedModel(destination, spec, precision, extra_flags=oracle_sources,
                               recurrent_block=options.get("recurrent_block", 1))
        self.native_models.append(native)
        return native, spec, manifest

    def test_cnn_float_and_integer_oracles(self):
        model = make_cnn()
        native, spec, _ = self.export(model.state_dict(), {"schema": "cnn_voice_v1", "input_length": 64})
        rng = np.random.default_rng(73)
        for _ in range(12):
            q = rng.integers(0, 256, 64, dtype=np.uint8)
            x = q.astype(np.float32) / np.float32(255)
            with torch.no_grad():
                expected = model(torch.from_numpy(x.reshape(1, 1, 64))).numpy().reshape(-1)
            np.testing.assert_allclose(native.run(x, "run_fp32"), expected, rtol=2e-6, atol=2e-6)
            np.testing.assert_allclose(native.run(q), cnn_reference(spec, q), rtol=0, atol=1e-7)
            np.testing.assert_array_equal(native.run(x, "run_quantized"), native.run(q))

    def test_parallel_training_branches_and_global_pool_match_exported_models(self):
        from model_converter.repconv import RepVoiceCNN
        from model_studio.analysis import analyze_session, load_session
        from test_model_static_activation import reference as static_reference

        rng = np.random.default_rng(192)
        frames = rng.integers(0, 256, (11, 3, 53), dtype=np.uint8)
        path = self.directory / "calibration.npz"
        np.savez(path, inputs=frames, labels=np.arange(len(frames)) % 3)
        for pooling in (False, True):
            torch.manual_seed(97)
            net = RepVoiceCNN(3, 53, (5, 4, 7), 8, 3, global_average=pooling).eval()
            with torch.no_grad():
                for layer in net.modules():
                    if isinstance(layer, nn.BatchNorm1d):
                        layer.weight.uniform_(-0.8, 1.4)
                        layer.bias.uniform_(-0.25, 0.5)
                        layer.running_mean.uniform_(-0.3, 0.3)
                        layer.running_var.uniform_(0.1, 2)
            graph = net.checkpoint()
            native, spec, _ = self.export(graph["state_dict"], graph["metadata"])
            inferred = load_session(self.directory / f"{len(self.native_models)-1}.pth")
            report = analyze_session(inferred)
            self.assertEqual(spec.schema, "cnn_voice_gap_v1" if pooling else "cnn_voice_v1")
            self.assertEqual(sum(layer["op"] == "AdaptiveAvgPool1d" for layer in
                                 report["layers"]), int(pooling))
            for q in frames:
                x = q.astype(np.float32) / 255
                expected = net(torch.from_numpy(x[None])).detach().numpy()[0]
                np.testing.assert_allclose(native.run(x, "run_fp32"), expected, atol=3e-6, rtol=3e-6)
                np.testing.assert_allclose(native.run(q), cnn_reference(spec, q), atol=2e-7, rtol=0)
            fixed, _, manifest = self.export(graph["state_dict"], graph["metadata"], precision="int8",
                                             activation_policy="static", calibration_data=path)
            for q in frames[::3]:
                np.testing.assert_allclose(fixed.run(q), static_reference(spec, q, manifest)[1],
                                           atol=2e-7, rtol=0)
            if pooling:
                average = native.library.cnn_global_avgpool1d_u8
                average.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_size_t]
                data = np.array([[1, 2], [2, 3], [0, 1], [254, 255]], np.uint8)
                self.assertNotEqual(average(data.ctypes.data, 4, 2, 7), 0)
                self.assertNotEqual(average(data.ctypes.data, 0, 2, 8), 0)
                self.assertNotEqual(average(None, 4, 2, 8), 0)
                self.assertEqual(average(data.ctypes.data, 4, 2, 8), 0)
                np.testing.assert_array_equal(data.ravel()[:4], [2, 2, 0, 254])
            wrong = dict(graph["state_dict"])
            del wrong["pointwise.1.0.weight"]
            with self.assertRaises(ConversionError):
                parse_spec(wrong, graph["metadata"])

    def test_global_pool_capacity_alias_and_wide_sum(self):
        state = make_cnn().state_dict()
        native, _, _ = self.export(state, {"schema": "cnn_voice_v1", "input_length": 64})
        fp32 = native.library.cnn_global_avgpool1d_f32
        u8 = native.library.cnn_global_avgpool1d_u8
        for func in (fp32, u8):
            func.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_size_t]
            self.assertNotEqual(func(None, 1, 1, 1), 0)
            self.assertNotEqual(func(ct.c_void_p(-4), 1, 8, 8), 0)
        for dtype, func in ((np.float32, fp32), (np.uint8, u8)):
            # Sentinel elements straddle the exact writable input span.
            data = np.array([9, 1, 2, 3, 4, 5, 6, 7], dtype)
            before = data.copy()
            ptr = data[1:7].ctypes.data
            for channels, width, capacity in ((0, 2, 6), (2, 0, 6), (2, 3, 5),
                                              (2**31, 2, 2**32-1)):
                self.assertNotEqual(func(ptr, channels, width, capacity), 0)
                np.testing.assert_array_equal(data, before)
            self.assertEqual(func(ptr, 6, 1, 6), 0)
            np.testing.assert_array_equal(data, before)
            self.assertEqual(func(ptr, 2, 3, 6), 0)
            np.testing.assert_array_equal(data, [9, 2, 5, 3, 4, 5, 6, 7])
        for bad in (np.nan, np.inf, -np.inf):
            data = np.array([2, 8, 1, bad], np.float32)
            bits = data.view("u4").copy()
            self.assertNotEqual(fp32(data.ctypes.data, 2, 2, 4), 0)
            np.testing.assert_array_equal(data.view("u4"), bits)
        data = np.full(4, np.finfo(np.float32).max, np.float32)
        self.assertNotEqual(fp32(data.ctypes.data + 1, 1, 1, 1), 0)
        self.assertEqual(fp32(data.ctypes.data, 1, 4, 4), 0)
        self.assertEqual(data[0], np.finfo(np.float32).max)
        # Width just over the largest row whose 255 * width fits uint32.
        wide = np.full(2**32 // 255 + 1, 255, np.uint8)
        self.assertEqual(u8(wide.ctypes.data, 1, wide.size, wide.size), 0)
        self.assertEqual(wide[0], 255)
        for metadata in ({"schema": "cnn_voice_gap_v1"}, {"schema": "cnn_voice_gap_v2"},
                         {"schema": "cnn_voice_v1", "head_pooling": "global_avg"},
                         {"schema": "cnn_voice_gap_v1", "head_pooling": "flatten"},
                         {"schema": "cnn_voice_rep_v1", "pointwise_bn_eps": [1e-5]}):
            with self.assertRaises(ConversionError):
                parse_spec(state, dict(metadata, input_length=64))

    def test_recurrent_float_hidden_integer_oracles(self):
        for kind in ("rnn", "lstm"):
            state, recurrent, head = make_recurrent(kind)
            metadata = {"schema": "rnn_tanh_v1" if kind == "rnn" else "lstm_ifgo_v1", "seq_length": 7}
            native, spec, _ = self.export(state, metadata)
            p = oracle_parameters(spec)
            rng = np.random.default_rng(74)
            for _ in range(12):
                q = rng.integers(0, 256, (7, 3), dtype=np.uint8)
                x = q.astype(np.float32) / np.float32(255)
                with torch.no_grad():
                    hidden, _ = recurrent(torch.from_numpy(x[None]))
                    expected = head(hidden[:, -1]).numpy().reshape(-1)
                np.testing.assert_allclose(native.run(x, "run_fp32"), expected, rtol=2e-6, atol=2e-6)
                c_hidden = np.ctypeslib.as_array(native.workspace.hidden).reshape(2, 5)
                np.testing.assert_allclose(c_hidden[[1, 0]], hidden.numpy()[0, -2:], rtol=2e-6, atol=2e-6)
                expected_q, expected_scale, expected_zp, _ = getattr(recurrent_oracle, kind + "_int8_ref")(q, p)
                expected_logits = recurrent_oracle.linear_int8_ref(expected_q[-1], expected_scale[-1], expected_zp[-1], p)
                actual_logits = native.run(q)
                np.testing.assert_allclose(actual_logits, expected_logits, rtol=0, atol=2e-7)
                np.testing.assert_array_equal(np.ctypeslib.as_array(native.workspace.hidden_q), expected_q[-1])

    def test_recurrent_pair_export_and_odd_tail(self):
        for kind in ("rnn", "lstm"):
            state, _, _ = make_recurrent(kind, hidden=5, width=17)
            for steps in (1, 5):
                with self.subTest(kind=kind, steps=steps):
                    metadata = {"seq_length": steps, "schema": (
                        "rnn_tanh_v1" if kind == "rnn" else "lstm_ifgo_v1")}
                    native, spec, _ = self.export(state, metadata, precision="int8", recurrent_block=2)
                    self.assertEqual(hasattr(native.workspace, "input_projection"), steps >= 2)
                    if steps >= 2:
                        self.assertEqual(len(native.workspace.input_projection),
                                         spec.dimensions["hidden_size"] * (2 if kind == "rnn" else 8))
                    q = np.random.default_rng(75).integers(0, 256, (steps, 17), dtype=np.uint8)
                    parameters = oracle_parameters(spec)
                    hidden, scale, zp, _ = getattr(recurrent_oracle, kind + "_int8_ref")(q, parameters)
                    expected = recurrent_oracle.linear_int8_ref(hidden[-1], scale[-1], zp[-1], parameters)
                    np.testing.assert_allclose(native.run(q), expected, rtol=0, atol=2e-7)
                    np.testing.assert_array_equal(native.workspace.hidden_q, hidden[-1])

    def test_api_rejects_invalid_buffers_and_nonfinite(self):
        model = make_cnn()
        native, _, _ = self.export(model.state_dict(), {"input_length": 64})
        values, outputs = np.zeros(64, np.float32), np.zeros(3, np.float32)
        call = native.library.ai_model_run
        valid = [values.ctypes.data, 64, outputs.ctypes.data, 3, ct.byref(native.workspace)]
        for index, replacement in ((0, None), (1, 63), (2, None), (3, 2), (4, None)):
            invalid = valid.copy()
            invalid[index] = replacement
            self.assertNotEqual(call(*invalid), 0)
        self.assertNotEqual(native.library.ai_model_init(ct.byref(native.workspace), ct.sizeof(native.workspace) - 1), 0)
        self.assertNotEqual(native.library.ai_model_init(ct.addressof(native.workspace) + 1, ct.sizeof(native.workspace)), 0)
        alias = valid.copy()
        alias[2] = values.ctypes.data
        self.assertNotEqual(call(*alias), 0)
        alias[2] = ct.addressof(native.workspace)
        self.assertNotEqual(call(*alias), 0)
        for value in (float("nan"), float("inf"), -float("inf")):
            values[0] = value
            self.assertNotEqual(call(*valid), 0)

    def test_single_pass_input_quantization_matches_scalar_edges(self):
        # Odd zero points distinguish round(x/scale)+zp from round(x/scale+zp).
        # Compare the generated entry with both the public scalar quantizer and
        # NumPy ties-to-even, including overflow-to-infinity after finite input.
        state, _, _ = make_recurrent("rnn", hidden=1, width=1025, classes=1)
        metadata = {"schema": "rnn_tanh_v1", "seq_length": 1}
        for scale, zero_point in ((0.125, 127), (1 / 255, 1), (1e-37, 255)):
            # Only this comparison links the public quantize_u8 reference from cnn.c.
            native, _, _ = self.export(state, metadata, precision="int8",
                                       oracle_sources=(str(LIBRARY / "src/cnn.c"),),
                                       input_scale=scale, input_zero_point=zero_point)
            scale = np.float32(scale)
            values = (np.arange(-512, 513, dtype=np.float32) + np.float32(0.5)) * scale
            values[0:4] = [np.finfo(np.float32).max, -np.finfo(np.float32).max, 0.0, -0.0]
            values[4:6] = [np.nextafter(scale * np.float32(0.5), np.float32(0.0)),
                            np.nextafter(scale * np.float32(0.5), np.float32(1.0))]
            native.run(values, "run_quantized")
            actual = np.ctypeslib.as_array(native.workspace.input_q).copy()
            scalar = np.empty(values.size, dtype=np.uint8)
            quantize = native.library.quantize_u8
            quantize.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_float, ct.c_int, ct.c_void_p]
            quantize.restype = None
            quantize(values.ctypes.data, values.size, scale, zero_point, scalar.ctypes.data)
            with np.errstate(over="ignore"):
                oracle = np.clip(np.rint(values / scale) + zero_point, 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(actual, scalar)
            np.testing.assert_array_equal(actual, oracle)
            logits = np.full(1, 123.0, np.float32)
            valid = [values.ctypes.data, values.size, logits.ctypes.data, 1,
                     ct.byref(native.workspace)]
            call = native.library.ai_model_run_quantized
            invalid_alignment = valid.copy()
            invalid_alignment[0] += 1
            self.assertNotEqual(call(*invalid_alignment), 0)
            for value in (float("nan"), float("inf"), -float("inf")):
                values[-1] = value
                self.assertNotEqual(call(*valid), 0)
                self.assertEqual(logits[0], 123.0)

    def test_invalid_tensor_and_batch_norm_arithmetic_rejected(self):
        state = make_cnn().state_dict()
        for value in (state["fc1.weight"].to_sparse(), torch.empty(5, 16, device="meta")):
            invalid = dict(state)
            invalid["fc1.weight"] = value
            with self.assertRaisesRegex(ConversionError, "dense, materialized"):
                parse_spec(invalid, {"input_length": 64})
        for epsilon in (1e100, 1e-100, None, "invalid", True, float("nan"), -1.0):
            with self.assertRaisesRegex(ConversionError, "epsilon.*float32"):
                parse_spec(state, {"input_length": 64, "bn_eps": [epsilon, 1e-5, 1e-5]})
        # Finite operands may overflow before final weights/bias are formed.
        # Previously var+eps became inf, zeroed the BN factor, and looked valid.
        invalid = dict(state)
        invalid["model.1.running_var"] = torch.full((2,), torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ConversionError, "BatchNorm folding overflowed"):
            parse_spec(invalid, {"input_length": 64,
                                "bn_eps": [float(np.finfo(np.float32).max), 1e-5, 1e-5]})

    def test_quantize_rows_rejects_invalid_numeric_arrays(self):
        for values in (np.empty((0, 2)), np.empty((2, 0)), np.array(1.0), np.ones(3),
                       np.array([[float("nan")]]), np.array([[float("inf")]]),
                       np.array([[1e100]]), np.array([[1.0 + 2.0j]])):
            with self.assertRaises(ValueError):
                quantize_rows(values)
        # Extreme finite data and deliberately tiny candidates must stay finite;
        # overflow during normalization denotes intentional endpoint clipping.
        values = np.array([[np.finfo(np.float32).max, 0.0]], np.float32)
        with np.errstate(all="raise"):
            quantized, scale, _, metrics = quantize_rows(values, weight_scaling="mse",
                                                        mse_min_ratio=1e-40, mse_steps=2)
        self.assertTrue(np.all(np.isfinite(scale)))
        self.assertTrue(np.isfinite(metrics["mse"]))
        self.assertEqual(quantized[0, 0], 127)

    def test_checkpoint_and_schema_errors(self):
        model = make_cnn()
        state = model.state_dict()
        for key, value in (("fc1.weight", torch.ones(5, 17)),
                           ("model.1.running_var", torch.full((2,), -1.0)),
                           ("fc1.bias", torch.full((5,), float("nan")))):
            malformed = dict(state)
            malformed[key] = value
            with self.assertRaises(ConversionError):
                parse_spec(malformed, {"input_length": 64})
        with self.assertRaises(ConversionError):
            parse_spec(state, {"input_length": 64}, input_length=0)
        recurrent_state, _, _ = make_recurrent("rnn")
        with self.assertRaises(ConversionError):
            parse_spec(recurrent_state, {"seq_length": 7})
        with self.assertRaises(ConversionError):
            parse_spec(recurrent_state, {"seq_length": 7, "schema": "rnn_tanh_v1", "nonlinearity": "relu"})
        stacked = dict(recurrent_state, **{"rnn.weight_hh_l1": torch.ones(5, 5)})
        with self.assertRaises(ConversionError):
            parse_spec(stacked, {"seq_length": 7}, "rnn")
        with self.assertRaises(ConversionError):
            parse_spec(recurrent_state, {}, "rnn")
        path = self.directory / "invalid.pth"
        torch.save({"state_dict": {"weight": "not a tensor"}}, path)
        with self.assertRaises(ConversionError):
            load_checkpoint(path)

    def test_mse_weight_search_never_increases_row_error(self):
        rng = np.random.default_rng(93)
        arrays = [np.zeros((3, 9), np.float32), -np.ones((3, 9), np.float32),
                  -rng.uniform(0, 2, (5, 127)).astype(np.float32),
                  rng.normal(size=(12, 513)).astype(np.float32)]
        outliers = rng.normal(0, 0.02, (4, 257)).astype(np.float32)
        outliers[:, 0] = 1.0
        arrays.append(outliers)
        for array in arrays:
            baseline_q, baseline_s, _, _ = quantize_rows(array)
            optimized_q, optimized_s, rowsum, metrics = quantize_rows(array, weight_scaling="mse")
            baseline_error = np.mean((baseline_q.astype(np.float64) * baseline_s[:, None] - array) ** 2, axis=1)
            optimized_error = np.mean((optimized_q.astype(np.float64) * optimized_s[:, None] - array) ** 2, axis=1)
            self.assertTrue(np.all(optimized_error <= baseline_error))
            self.assertTrue(np.all(np.isfinite(optimized_s)))
            self.assertTrue(np.all(optimized_s > 0))
            np.testing.assert_array_equal(rowsum, optimized_q.astype(np.int32).sum(axis=1))
            self.assertLessEqual(metrics["mse"], metrics["maxabs_baseline_mse"])
        for options in ({"mse_min_ratio": 0}, {"mse_min_ratio": float("nan")}, {"mse_steps": 1}):
            with self.assertRaises(ValueError):
                quantize_rows(arrays[-1], weight_scaling="mse", **options)

    def test_row_blocks_match_independent_scale_search(self):
        rng = np.random.default_rng(5841)
        weights = rng.normal(size=(19, 11, 3)).astype(np.float32).transpose(0, 2, 1)
        weights[4] = 0
        for mode in ("maxabs", "mse"):
            with self.subTest(mode=mode), patch("model_converter.quantization._BLOCK_ELEMENTS", 73):
                codes, scales, sums, metrics = quantize_rows(weights, mode, mse_steps=17)
                expected_mse = []
                for index, row in enumerate(weights):
                    baseline = max(np.max(np.abs(row)) / np.float32(127), np.float32(1e-12))
                    ratios = np.linspace(1, .5, 17, dtype=np.float32) if mode == "mse" else [np.float32(1)]
                    best = float("inf")
                    for ratio in ratios:
                        scale = max(baseline * ratio, np.float32(1e-12))
                        q = np.clip(np.rint(row / scale), -127, 127).astype(np.int8)
                        error = np.mean((q.astype(np.float64) * scale - row) ** 2)
                        if error < best:
                            best, best_scale, best_codes = error, scale, q
                    self.assertEqual(scales[index], best_scale)
                    np.testing.assert_array_equal(codes[index], best_codes)
                    self.assertEqual(sums[index], best_codes.sum())
                    expected_mse.append(best)
                self.assertAlmostEqual(metrics["mse"], np.mean(expected_mse), places=15)
                self.assertEqual(metrics["zero_rows"], 1)
                weights_with_nan = weights.copy()
                weights_with_nan[-1, -1, -1] = np.nan
                with self.assertRaisesRegex(ValueError, "finite"):
                    quantize_rows(weights_with_nan, mode, mse_steps=17)

    def test_mse_export_matches_integer_oracle(self):
        model = make_cnn()
        native, spec, manifest = self.export(model.state_dict(), {"input_length": 64},
                                             weight_scaling="mse")
        q = np.arange(64, dtype=np.uint8) * 4
        np.testing.assert_allclose(native.run(q), cnn_reference(spec, q, "mse"), rtol=0, atol=1e-7)
        self.assertEqual(manifest["weight_quantization"]["scale_selection"], "mse")
        for metrics in manifest["weight_quantization_error"].values():
            self.assertLessEqual(metrics["mse"], metrics["maxabs_baseline_mse"])

    def test_all_precision_choices_compile(self):
        for kind in ("cnn", "rnn", "lstm"):
            if kind == "cnn":
                state, metadata = make_cnn().state_dict(), {"input_length": 64}
            else:
                state, _, _ = make_recurrent(kind)
                metadata = {"schema": "rnn_tanh_v1" if kind == "rnn" else "lstm_ifgo_v1", "seq_length": 7}
            for precision in ("fp32", "int8"):
                native, spec, manifest = self.export(state, metadata, precision)
                values = np.zeros(spec.dimensions["input_elements"], np.float32)
                self.assertTrue(np.all(np.isfinite(native.run(values, "run"))))
                self.assertEqual(manifest["precision"], precision)
                source = (self.directory / f"export{len(self.native_models)-1}" / "model.c").read_text(
                    encoding="utf-8")
                self.assertEqual("nn_round_bounded_i32(" in source, precision == "int8")

    def test_fp32_skips_weight_search_and_preserves_byte_input_contract(self):
        paths = self._cli_checkpoints()
        with patch("model_converter.emitter.quantize_rows", side_effect=AssertionError("unexpected INT8 search")):
            for name, checkpoint in paths.items():
                reference = self.directory / (name + "_default")
                optimized = self.directory / (name + "_mse")
                convert_checkpoint(checkpoint, reference, precision="fp32")
                manifest = convert_checkpoint(checkpoint, optimized, precision="fp32", weight_scaling="mse",
                                              mse_steps=10001, input_scale=1/64, input_zero_point=128)
                for file in ("model.c", "model.h"):
                    self.assertEqual((reference / file).read_bytes(), (optimized / file).read_bytes())
                self.assertEqual(manifest["input_quantization"], {"scale": 1/64, "zero_point": 128})
                self.assertIsNone(manifest["weight_quantization"])
                self.assertIsNone(manifest["activation_quantization"])
                self.assertEqual(manifest["weight_quantization_error"], {})

        output = self.directory / "rejected"
        for option in ({"weight_scaling": "invalid"}, {"mse_min_ratio": float("nan")},
                       {"mse_min_ratio": 0}, {"mse_steps": 1}, {"mse_steps": 10002}):
            with self.subTest(option=option), self.assertRaises(ConversionError):
                convert_checkpoint(paths["cnn"], output, precision="fp32", **option)
            self.assertFalse(output.exists())

    def test_export_scopes_dsp_kernels_to_recurrent_int8(self):
        models = {
            "cnn": (make_cnn().state_dict(), {"schema": "cnn_voice_v1", "input_length": 64}),
            "rnn": (make_recurrent("rnn")[0], {"schema": "rnn_tanh_v1", "seq_length": 5}),
            "lstm": (make_recurrent("lstm")[0], {"schema": "lstm_ifgo_v1", "seq_length": 5}),
        }
        for arch, (state, metadata) in models.items():
            checkpoint = self.directory / f"{arch}.pth"
            torch.save({"state_dict": state, "metadata": metadata}, checkpoint)
            cases = (("int8", 1),) if arch == "cnn" else (("fp32", 1), ("int8", 1), ("int8", 2))
            for precision, block in cases:
                with self.subTest(arch=arch, precision=precision, block=block):
                    output = self.directory / f"{arch}_{precision}_{block}"
                    convert_checkpoint(checkpoint, output, precision=precision, recurrent_block=block,
                                       bundle_runtime=True)
                    header = (output / "runtime/nn_platform.h").read_text(encoding="utf-8")
                    prefix = "#define NN_RECURRENT_DSP_"
                    flags = {line[len(prefix):].split()[0] for line in header.splitlines()
                             if line.startswith(prefix)}
                    optimized = arch in ("rnn", "lstm") and precision == "int8"
                    self.assertEqual(bool(flags), optimized)
                    self.assertEqual("TILE" in flags, optimized and arch == "lstm")
                    self.assertEqual("PAIR" in flags, optimized and block == 2)
                    self.assertEqual("FOLD" in flags, optimized and block == 2)

    def test_f407_profile_bundles_scalar_sources_and_abi_flags(self):
        from library_sources import F407_FLAGS
        state, _, _ = make_recurrent("lstm")
        checkpoint = self.directory / "lstm.pth"
        torch.save({"state_dict": state, "metadata": {"schema": "lstm_ifgo_v1", "seq_length": 5}}, checkpoint)
        destination = self.directory / "scalar"
        manifest = convert_checkpoint(checkpoint, destination, architecture="lstm", seq_length=5,
                                      recurrent_block=2, runtime_target="stm32f407-no-dsp")
        runtime = manifest["bundled_runtime"]
        self.assertEqual(runtime["target"], "stm32f407-no-dsp")
        self.assertEqual(runtime["arm_gcc_target_flags"], list(F407_FLAGS))
        header = (destination / "runtime/nn_platform.h").read_text(encoding="utf-8")
        self.assertIn("#define NN_FORCE_PORTABLE 1", header)
        self.assertNotIn("#define NN_RECURRENT_DSP_FOLD 1", header)
        readme = (destination / "README.txt").read_text(encoding="utf-8")
        self.assertIn(" ".join(F407_FLAGS), readme)
        self.assertLess(readme.index("arm-none-eabi-gcc"), readme.index("Hosted example"))
        self.assertNotIn("libai_baseon_c.a", readme)
        self.assertNotIn("/path/to/", readme)
        self.assertTrue(all("runtime/" + name in readme for name in runtime["sources"]))
        unbundled = self.directory / "unbundled"
        convert_checkpoint(checkpoint, unbundled)
        self.assertIn("libai_baseon_c.a", (unbundled / "README.txt").read_text(encoding="utf-8"))
        self.assertFalse((unbundled / "runtime").exists())
        with self.assertRaisesRegex(ConversionError, "packed"):
            convert_checkpoint(checkpoint, self.directory / "invalid", cache_policy="packed", runtime_target="portable")

    def test_bundled_runtime_compiles(self):
        state, _, _ = make_recurrent("lstm")
        checkpoint = self.directory / "bundle.pth"
        torch.save({"state_dict": state, "metadata": {"schema": "lstm_ifgo_v1", "seq_length": 7}}, checkpoint)
        destination = self.directory / "bundle"
        manifest = convert_checkpoint(checkpoint, destination, bundle_runtime=True)
        terms = (REPOSITORY / "LICENSE").read_text(encoding="utf-8")
        self.assertEqual(
            terms.split("Redistribution and use", 1)[0].strip(),
            f"BSD 3-Clause License\n\n{COPYRIGHT}. All rights reserved.",
        )
        status = (destination / "runtime/nn_status.h").read_text(encoding="utf-8")
        self.assertEqual(status.count(terms.rstrip()), 1)
        executable = destination / ("example.exe" if os.name == "nt" else "example")
        runtime = manifest["bundled_runtime"]["sources"]
        subprocess.run(["gcc", "-std=c99", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                        "-I" + str(destination / "runtime"), str(destination / "model.c"),
                        str(destination / "example.c")] + [str(destination / "runtime" / source) for source in runtime]
                       + ["-lm", "-o", str(executable)], check=True, capture_output=True, text=True)
        result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
        self.assertEqual(len(result.stdout.split()), 3)

    def test_constant_fc_quantization_preserves_nonzero(self):
        for value in (-2.0, 0.0, 2.0):
            model = make_cnn()
            with torch.no_grad():
                model.fc1.weight.zero_()
                model.fc1.bias.fill_(value)
            native, spec, _ = self.export(model.state_dict(), {"input_length": 64})
            q = np.zeros(64, np.uint8)
            np.testing.assert_allclose(native.run(q), cnn_reference(spec, q), rtol=0, atol=1e-7)
            x = q.astype(np.float32)
            np.testing.assert_allclose(native.run(q), native.run(x, "run_fp32"), rtol=0, atol=0.02)

    def test_same_sign_fc_ranges_preserve_endpoints(self):
        # An identity head exposes activation reconstruction directly, without
        # reproducing the converter's scale/zero-point formulas in the oracle.
        for sign in (-1.0, 1.0):
            model = make_cnn()
            expected = sign * np.array([1.0, 2.0, 5.0], np.float32)
            with torch.no_grad():
                model.fc1.weight.zero_()
                model.fc1.bias.copy_(torch.arange(1, 6, dtype=torch.float32) * sign)
                model.fc2.weight.zero_()
                model.fc2.bias.zero_()
                for output, hidden in enumerate((0, 1, 4)):
                    model.fc2.weight[output, hidden] = 1.0
            native, _, _ = self.export(model.state_dict(), {"input_length": 64})
            q = np.zeros(64, np.uint8)
            np.testing.assert_array_equal(native.run(q.astype(np.float32), "run_fp32"), expected)
            # Both same-sign ranges span magnitude five, hence nearest rounding
            # is bounded by half one uint8 step plus float arithmetic error.
            np.testing.assert_allclose(native.run(q), expected, rtol=0,
                                       atol=5.0 / (2.0 * 255.0) + 2e-6)
            self.assertAlmostEqual(float(native.run(q)[-1]), float(expected[-1]), places=5)

    def test_portable32_storage_limits_reject_without_large_allocations(self):
        for kind in ("rnn", "lstm"):
            state, _, _ = make_recurrent(kind, hidden=1, width=1000, classes=1)
            metadata = {"schema": "rnn_tanh_v1" if kind == "rnn" else "lstm_ifgo_v1",
                        "seq_length": 600000}
            with self.assertRaisesRegex(ConversionError, "float input.*portable 32-bit"):
                parse_spec(state, metadata)
            metadata["seq_length"] = (0x7fffffff // 4) // 1000
            spec = parse_spec(state, metadata)
            self.assertLessEqual(spec.dimensions["input_elements"], 0x7fffffff // 4)
        # Synthetic dimensions exercise matrix guards without allocating a
        # multi-gigabyte tensor just to check its logical storage requirement.
        spec = ModelSpec("lstm", "lstm_ifgo_v1",
                         {"input_elements": 1, "num_classes": 1, "hidden_size": 12000,
                          "input_size": 1, "seq_length": 1}, {}, {})
        with self.assertRaisesRegex(ConversionError, "recurrent_weights.*portable 32-bit"):
            validate_portable_storage(spec)

    def test_trained_recurrent_checkpoints_5000_samples(self):
        from train_models import make_dataset
        report = {}
        torch.set_num_threads(1)
        for kind in ("rnn", "lstm"):
            path = LIBRARY / "tests/fixtures/recurrent" / (kind + "_params.npz")
            if not path.is_file():
                self.skipTest("Trained recurrent NPZ fixtures unavailable")
            parameters = np.load(path)
            recurrent, head = recurrent_oracle.build_torch_model(kind, parameters)
            state = {"rnn." + key: value for key, value in recurrent.state_dict().items()}
            state.update({"head." + key: value for key, value in head.state_dict().items()})
            metadata = {"schema": "rnn_tanh_v1" if kind == "rnn" else "lstm_ifgo_v1", "seq_length": 16}
            native, spec, _ = self.export(state, metadata)
            x, labels = make_dataset(5000, 16, int(parameters["input_size"]),
                                      int(parameters["num_classes"]), seed=20260808)
            q = np.rint(x * np.float32(255)).astype(np.uint8)
            with torch.no_grad():
                hidden, _ = recurrent(torch.from_numpy(x))
                expected = head(hidden[:, -1]).numpy()
            fp32 = np.stack([native.run(frame, "run_fp32") for frame in x])
            int8 = np.stack([native.run(frame, "run_int8") for frame in q])
            np.testing.assert_allclose(fp32, expected, rtol=0, atol=5e-4)
            np.testing.assert_array_equal(int8.argmax(1), expected.argmax(1))
            self.assertTrue(np.all(np.isfinite(int8)))
            report[kind] = {"samples": 5000, "fp32_correct": int(np.sum(fp32.argmax(1) == labels)),
                            "int8_correct": int(np.sum(int8.argmax(1) == labels)),
                            "prediction_mismatches": int(np.sum(fp32.argmax(1) != int8.argmax(1))),
                            "fp32_torch_max_abs_error": float(np.max(np.abs(fp32 - expected))),
                            "quantized_vs_fp32_max_abs_error": float(np.max(np.abs(int8 - fp32)))}
        (self.report_directory / "converter_recurrent_accuracy.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def test_train_export_uses_unified_converter(self):
        from types import SimpleNamespace
        import train_models
        for kind, schema in (("rnn", "rnn_tanh_v1"), ("lstm", "lstm_ifgo_v1")):
            _, recurrent, head = make_recurrent(kind)
            args = SimpleNamespace(input_dim=3, hidden=5, num_classes=3, seq_len=7)
            train_models.export_params(kind, recurrent, head, args, output_root=self.directory)
            folder = self.directory / "model"
            destination = folder / "generated" / kind
            self.assertTrue((folder / f"{kind}.pth").is_file())
            self.assertTrue((folder / f"{kind}_model.h").is_file())
            self.assertTrue((folder / f"{kind}_params.npz").is_file())
            manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], schema)
            self.assertEqual(manifest["dimensions"]["seq_length"], 7)
            executable = destination / ("example.exe" if os.name == "nt" else "example")
            subprocess.run(["gcc", "-std=c99", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                            "-I" + str(destination / "runtime"), str(destination / "model.c"),
                            str(destination / "example.c")] +
                           [str(destination / "runtime" / source) for source in manifest["bundled_runtime"]["sources"]]
                           + ["-lm", "-o", str(executable)], check=True, capture_output=True, text=True)
            subprocess.run([str(executable)], check=True, capture_output=True, text=True)

    def test_marker_training_seed_controls_initialization_and_shuffling(self):
        from types import SimpleNamespace
        from train_models import make_dataset, train

        with self.assertRaisesRegex(ValueError, "num_classes"):
            make_dataset(8, 4, 2, 3, 7)
        options = SimpleNamespace(train_n=16, test_n=8, seq_len=4, hidden=4, input_dim=2,
                                  num_classes=2, seed=7, epochs=1, batch=4, lr=0.001)
        with patch("torch.cuda.is_available", return_value=False), torch.random.fork_rng(devices=[]):
            first = train("rnn", options)
            torch.manual_seed(555)
            second = train("rnn", options)
            for original, rerun in zip(first, second):
                for key, tensor in original.state_dict().items():
                    torch.testing.assert_close(tensor, rerun.state_dict()[key], atol=0, rtol=0)

    def test_marker_training_keeps_fixtures_until_both_exports_succeed(self):
        import train_models

        root = self.directory
        fixtures = root / "tests/fixtures/recurrent"
        fixtures.mkdir(parents=True)
        for kind in ("rnn", "lstm"):
            for name in (f"{kind}_params.npz", f"{kind}_model.h"):
                (fixtures / name).write_bytes(b"previous")

        def export(kind, _rnn, _head, _args, *, output_root):
            (output_root / "model").mkdir(exist_ok=True)
            for name in (f"{kind}_params.npz", f"{kind}_model.h"):
                (output_root / "model" / name).write_bytes(kind.encode())

        with patch.object(train_models, "ROOT", str(root)), patch.object(train_models, "train",
                  return_value=(None, None)), patch.object(train_models, "export_params", side_effect=export):
            train_models.main([])
            runs = list((root / "build/marker-training").iterdir())
            self.assertEqual(len(runs), 1)
            for kind in ("rnn", "lstm"):
                for name in (f"{kind}_params.npz", f"{kind}_model.h"):
                    self.assertEqual((fixtures / name).read_bytes(), b"previous")
                    self.assertEqual((runs[0] / "model" / name).read_bytes(), kind.encode())
            with patch.object(train_models, "train", side_effect=[(None, None), RuntimeError("interrupted")]):
                failed = root / "failed"
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train_models.main(["--refresh-fixtures", "--output-dir", str(failed)])
                self.assertEqual(list(failed.iterdir()), [])
                self.assertEqual((fixtures / "rnn_params.npz").read_bytes(), b"previous")
            train_models.main(["--refresh-fixtures", "--output-dir", str(root / "confirmed")])
            self.assertEqual((fixtures / "rnn_params.npz").read_bytes(), b"rnn")
            self.assertEqual((fixtures / "lstm_model.h").read_bytes(), b"lstm")

    def test_verification_refuses_existing_evidence_and_discards_failed_dumps(self):
        output = self.directory / "evidence"
        output.mkdir()
        prior = output / "report.json"
        prior.write_bytes(b"original")
        args = ["--output-dir", str(output), "--model", str(prior),
                "--manifest", str(prior), "--exe", str(prior)]
        with self.assertRaises((ValueError, OSError)):
            cnn_oracle.main(args)
        self.assertEqual(prior.read_bytes(), b"original")
        fresh = self.directory / "rerun"
        args[1] = str(fresh)

        def fail(_args, staging):
            (staging / "selected_features.bin").write_bytes(b"partial")
            raise ValueError("failed comparison")

        with patch.object(cnn_oracle, "verify", side_effect=fail), self.assertRaisesRegex(ValueError, "failed comparison"):
            cnn_oracle.main(args)
        self.assertEqual(list(fresh.iterdir()), [])
        self.assertEqual(prior.read_bytes(), b"original")

    def test_real_cnn_all_dataset_frames(self):
        checkpoint = REPOSITORY / "speech/weights/best_voice_classifier.pth"
        manifest_path = REPOSITORY / "datasets" / "test_int8" / "manifest.csv"
        if not checkpoint.exists() or not manifest_path.exists():
            self.skipTest("Repository CNN/dataset unavailable")
        state, metadata, _ = load_checkpoint(checkpoint, trusted_module=True)
        native, spec, default_manifest = self.export(state, metadata)
        optimized, _, mse_manifest = self.export(state, metadata, weight_scaling="mse")
        self.assertEqual(default_manifest["parameter_bytes"], mse_manifest["parameter_bytes"])
        self.assertEqual(default_manifest["workspace_members"], mse_manifest["workspace_members"])
        features, labels = [], []
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                feature_path = manifest_path.parent / Path(row["feat_bin"].replace("\\", "/"))
                values = np.fromfile(feature_path, dtype=np.uint8)
                self.assertEqual(values.size % 2048, 0)
                frames = values.reshape(-1, 2048)
                features.extend(frames)
                labels.extend([int(row["label_id"])] * len(frames))
        q = np.stack(features)
        x = q.astype(np.float32) / np.float32(255)
        torch.set_num_threads(1)
        model = rebuild_cnn(state, metadata)
        with torch.no_grad():
            expected = np.concatenate([model(torch.from_numpy(chunk[:, None])).numpy()
                                       for chunk in np.array_split(x, 16)])
        fp32 = np.stack([native.run(frame, "run_fp32") for frame in x])
        int8 = np.stack([native.run(frame, "run_int8") for frame in q])
        int8_mse = np.stack([optimized.run(frame, "run_int8") for frame in q])
        self.assertTrue(np.all(np.isfinite(fp32)))
        self.assertTrue(np.all(np.isfinite(int8)))
        self.assertTrue(np.all(np.isfinite(int8_mse)))
        np.testing.assert_allclose(fp32, expected, rtol=2e-5, atol=2e-5)
        report = {"samples": len(labels), "fp32_correct": int(np.sum(fp32.argmax(1) == labels)),
                  "int8_correct": int(np.sum(int8.argmax(1) == labels)),
                  "prediction_mismatches": int(np.sum(fp32.argmax(1) != int8.argmax(1))),
                  "fp32_torch_max_abs_error": float(np.max(np.abs(fp32 - expected))),
                  "quantized_vs_fp32_max_abs_error": float(np.max(np.abs(int8 - fp32))),
                  "quantized_vs_fp32_rmse": float(np.sqrt(np.mean((int8.astype(np.float64) - fp32) ** 2))),
                  "mse_int8_correct": int(np.sum(int8_mse.argmax(1) == labels)),
                  "mse_prediction_mismatches_vs_fp32": int(np.sum(fp32.argmax(1) != int8_mse.argmax(1))),
                  "mse_quantized_vs_fp32_max_abs_error": float(np.max(np.abs(int8_mse - fp32))),
                  "mse_quantized_vs_fp32_rmse": float(np.sqrt(np.mean((int8_mse.astype(np.float64) - fp32) ** 2))),
                  "mse_weight_metrics": mse_manifest["weight_quantization_error"]}
        (self.report_directory / "converter_cnn_accuracy.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def test_real_repository_cnn_checkpoint(self):
        checkpoint = REPOSITORY / "speech/weights/best_voice_classifier.pth"
        if not checkpoint.exists():
            self.skipTest("Repository CNN checkpoint unavailable")
        with self.assertRaises(ConversionError):
            load_checkpoint(checkpoint)
        state, metadata, _ = load_checkpoint(checkpoint, trusted_module=True)
        native, spec, manifest = self.export(state, metadata)
        self.assertEqual(manifest["dimensions"]["input_elements"], 2048)
        self.assertEqual(manifest["dimensions"]["flatten_size"], 4032)
        model = rebuild_cnn(state, metadata)
        rng = np.random.default_rng(75)
        for _ in range(6):
            q = rng.integers(0, 256, 2048, dtype=np.uint8)
            x = q.astype(np.float32) / np.float32(255)
            with torch.no_grad():
                expected = model(torch.from_numpy(x.reshape(1, 1, 2048))).numpy().reshape(-1)
            np.testing.assert_allclose(native.run(x, "run_fp32"), expected, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(native.run(q), cnn_reference(spec, q), rtol=0, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
