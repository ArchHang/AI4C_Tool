"""Cross-check emitted streams, malformed lengths, tail rows and no-op overlays."""

import ctypes as ct
from pathlib import Path
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory

import numpy as np

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "model_converter"
sys.path.insert(0, str(TOOLS))
from weight_overlay import Package, inspect  # noqa: E402
from weight_stream import layouts, pack, unpack  # noqa: E402

HARNESS = """
typedef struct { int inputs; int outputs; } graph_dense_t;
#define AI4C_STARTUP_CACHE 1
#define AI4C_EXACT_DOT 1
#include "weight_stream.h"
void probe(const int8_t *p, int8_t *dst, const int8_t *x, int *sums, int rows, int cols)
{
    const graph_dense_t shape = {cols, rows};
    graph_sparse_cursor_t cur = graph_sparse_begin(p, &shape);
    ai4c_restore(dst, p, (size_t)rows * (size_t)cols);
    for (int i = 0; i < rows; ++i) {
        sums[i] = graph_sparse_dot(&cur, x, cols);
    }
}
"""


class StreamTest(unittest.TestCase):
    def test_cost_and_tail(self) -> None:
        values: np.ndarray = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
        x: np.ndarray
        for x in (values, np.zeros(7, np.int8), np.tile(values, 257)):
            for choice in layouts(x):
                block = pack(x, choice)
                self.assertEqual(len(block), choice.size)
                if choice.label != "raw":
                    np.testing.assert_array_equal(unpack(block, x.size), x)
                    for bad in (block[:-1], block + b"\x00", b"\xff" + block[1:]):
                        with self.assertRaises(ValueError):
                            unpack(bad, x.size)

    def test_bad_shape(self) -> None:
        a: np.ndarray
        for a in [np.zeros(0, np.int8), np.ones(3, np.int16)]:
            with self.assertRaises(ValueError):
                layouts(a)

    def test_invalid_overlay(self) -> None:
        meta = {
            "architecture": "cnn",
            "precision": "int8",
            "prefix": "ai_model",
            "activation_policy": "dynamic",
            "model_budget": {"usage": "once", "instances": 1},
            "optimization": {"goal": "balanced"},
            "bundled_runtime": {"target": "portable"},
        }
        code = "static const int8_t ai_model_fc1_weight_q[2] = {\n    256, 34,\n};"
        with self.assertRaises(ValueError):
            inspect(code, meta)
        self.assertEqual(inspect(code, dict(meta, precision="int16")), [])
        self.assertEqual(inspect(code, dict(meta, activation_policy="static")), [])
        pkg = Package(
            "", "", dict(meta, checkpoint_sha256="test", parameter_bytes=0), []
        )
        self.assertEqual(pkg.generate(0)[2]["bytes_saved"], 0)
        with self.assertRaises(ValueError):
            pkg.generate(1, direct=True)
        with self.assertRaises(ValueError):
            pkg.generate(-1)

    def test_budget_and_fallback(self) -> None:
        meta = {
            "architecture": "cnn",
            "precision": "int8",
            "prefix": "ai_model",
            "activation_policy": "dynamic",
            "model_budget": {
                "usage": "once",
                "instances": 1,
                "ram_required_bytes": 256,
                "ram_budget_bytes": 280,
            },
            "optimization": {"goal": "balanced"},
            "bundled_runtime": {"target": "portable"},
            "checkpoint_sha256": "test",
            "parameter_bytes": 128,
        }
        src = (
            "static const int8_t ai_model_fc1_weight_q[128] = {\n"
            + " 0," * 128
            + "\n};"
        )
        arrays = inspect(src, meta)
        self.assertEqual(len(arrays), 1)
        pkg = Package(src, "", meta, arrays)
        self.assertEqual(pkg.generate(24)[0], src)
        with self.assertRaises(ValueError):
            pkg.generate(25)
        with self.assertRaises(ValueError):
            inspect(src, dict(meta, model_budget={"usage": "stream"}))
        with self.assertRaises(ValueError):
            inspect(src + "\n" + src, meta)

    def test_stream_reset_rehydrates_cache(self) -> None:
        meta = {
            "architecture": "cnn",
            "precision": "int8",
            "prefix": "ai_model",
            "activation_policy": "dynamic",
            "model_budget": {"usage": "once", "instances": 1},
            "optimization": {"goal": "balanced"},
            "bundled_runtime": {"target": "portable"},
            "checkpoint_sha256": "test",
            "parameter_bytes": 128,
        }
        src = (
            "static const int8_t ai_model_fc1_weight_q[128] = {\n"
            + " 0," * 128
            + "\n};\n"
            + """int32_t ai_model_init(void) {
    memset(workspace, 0, sizeof(*workspace));
    return CNN_NORMAL;
}
int32_t ai_model_stream_reset(void) {
    memset(stream, 0, sizeof(*stream));
    return CNN_NORMAL;
}
void infer(void) { use(ai_model_fc1_weight_q); }
"""
        )
        header = "} ai_model_workspace_t;\nai_model_workspace_t workspace;"
        pkg = Package(src, header, meta, inspect(src, meta))
        self.assertEqual(pkg.generate(0)[0], src)
        text = pkg.generate(128)[0].split("int32_t ai_model_stream_reset(")[1]
        restore = "return ai_model_init(&stream->workspace, sizeof(stream->workspace));"
        self.assertLess(text.index("memset(stream"), text.index(restore))
        bad = Package(src, "} ai_model_workspace_t;", meta, inspect(src, meta))
        with self.assertRaises(ValueError):
            bad.generate(128)

    def test_c_readers(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "probe.c").write_text(HARNESS, encoding="utf-8")
            for opt in ("-O0", "-O3"):
                dll = root / (opt[1:] + ".dll")
                subprocess.run(
                    [
                        "gcc",
                        "-std=c99",
                        "-shared",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        opt,
                        "-I",
                        str(TOOLS),
                        str(root / "probe.c"),
                        "-o",
                        str(dll),
                    ],
                    check=True,
                )
                self._check(dll)

    def _check(self, dll: Path) -> None:
        import _ctypes

        lib = ct.CDLL(str(dll))
        call = lib.probe
        call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2
        call.restype = None
        gen = np.random.default_rng(20261227)
        try:
            for width in (
                1,
                2,
                7,
                8,
                9,
                15,
                16,
                17,
                31,
                32,
                33,
                63,
                64,
                65,
                127,
                129,
                576,
                1024,
                1280,
            ):
                x = gen.integers(-128, 128, width, dtype=np.int8)
                a = gen.integers(-128, 128, (7, width), dtype=np.int8)
                a[0] = 0
                a[1, ::2] = 0
                a[2] = -128
                a[-1] = 127
                for c in layouts(a)[1:]:
                    raw = np.frombuffer(pack(a, c), np.int8)
                    dst = np.full(a.size + 2, 73, np.int8)
                    sums: np.ndarray = np.zeros(len(a), np.int32)
                    call(
                        raw.ctypes.data,
                        dst.ctypes.data + 1,
                        x.ctypes.data,
                        sums.ctypes.data,
                        len(a),
                        width,
                    )
                    np.testing.assert_array_equal(dst[1:-1], a.reshape(-1))
                    np.testing.assert_array_equal(dst[[0, -1]], [73, 73])
                    np.testing.assert_array_equal(sums, a.astype(np.int64) @ x)
        finally:
            if sys.platform == "win32":
                _ctypes.FreeLibrary(lib._handle)
            else:
                _ctypes.dlclose(lib._handle)
