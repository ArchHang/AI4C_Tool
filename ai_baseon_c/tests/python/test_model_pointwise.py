"""Compare the exported Abs/SiLU graph and native signed-byte kernels with independent oracles."""
import _ctypes
import ctypes as ct
from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from test_model_converter import LIBRARY
from test_model_general_graph import compiled
from model_converter import ConversionError, save_graph_checkpoint


class AbsAliases(nn.Module):
    def forward(self, x):
        return torch.absolute(torch.abs(abs(x), out=None)).absolute().abs()


class AbsSiluTests(unittest.TestCase):
    def test_generated_precisions_and_signed_endpoints(self):
        for count, model in ((63, nn.SiLU()), (64, nn.SiLU()), (513, nn.SiLU()), (256, AbsAliases())):
            for precision in ('fp32', 'int8', 'both'):
                with self.subTest(count=count, precision=precision), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    values = np.resize(np.array([-4, -0., 0., .25, -.75, 1., 4., -2.5, .5],
                                                dtype=np.float32), count).reshape(1, -1)
                    with compiled(model, torch.from_numpy(values), root, precision) as binary:
                        manifest = json.loads((root/'package/manifest.json').read_bytes())
                        names = {m['name'] for m in manifest['workspace_members']}
                        self.assertNotIn('codes', names)
                        if count in (64, 513):
                            self.assertEqual('silu_table' in names, precision != 'fp32')
                        if count == 63 or isinstance(model, AbsAliases):
                            self.assertNotIn('silu_table', names)
                        if precision != 'int8':
                            actual = binary.run(values, 'run_fp32')
                            expected = model(torch.from_numpy(values)).numpy().ravel()
                            np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=3e-7)
                            np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
                        if precision != 'fp32':
                            scale = np.max(np.abs(values)) / np.float32(127)
                            q = np.rint(values.ravel() / scale)
                            expected = (np.abs(q) if isinstance(model, AbsAliases) else
                                        np.rint(q / (1 + np.exp(-q.astype(np.float64) * scale))))
                            np.testing.assert_array_equal(binary.run(values, 'run_quantized'),
                                                          expected.astype(np.float32) * scale)
                        entry = 'ai_model_run_fp32' if precision == 'fp32' else 'ai_model_run_quantized'
                        for bad in (float('nan'), float('inf'), -float('inf')):
                            invalid = values.copy()
                            invalid[0, -1] = bad
                            output = np.full(count, 42, np.float32)
                            result = getattr(binary.library, entry)(invalid.ctypes.data, count,
                                     output.ctypes.data, count, ct.byref(binary.workspace))
                            self.assertNotEqual(result, 0)
                            self.assertTrue(np.all(output == 42))

    def test_dense_signed_interval_against_pytorch(self):
        values = torch.linspace(-18, 18, 8193).reshape(1, -1)
        reference = F.silu(values).numpy().ravel()
        scale = np.float32(18/127)
        for flags in ((), ('-DNN_FAST_ACTIVATIONS=1',)):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                with compiled(nn.SiLU(), values, Path(tmp), extra_flags=flags) as binary:
                    actual = binary.run(values.numpy(), 'run_fp32')
                    np.testing.assert_allclose(actual, reference, atol=3e-7, rtol=6e-7)
                    q = np.rint(values.numpy().ravel() / scale).astype(np.float64)
                    codes = np.rint(q / (1 + np.exp(-q * scale)))
                    actual = binary.run(values.numpy(), 'run_quantized')
                    np.testing.assert_array_equal(actual, codes.astype(np.float32) * scale)
                    self.assertLess(np.max(np.abs(actual - reference)), 1.06 * scale)

    def test_finite_extremes_and_fast_profile(self):
        values = np.array([-np.finfo(np.float32).max, -100, -90, -88, -80, -20, -3., -0., 0.,
                           1e-37, .3, 2, 20, 90, np.finfo(np.float32).max], np.float32)[None]
        for model in (nn.SiLU(), AbsAliases()):
            expected = model(torch.from_numpy(values)).numpy().ravel()
            for flags in ((), ('-DNN_FAST_ACTIVATIONS=1',)):
                with self.subTest(op=type(model).__name__, flags=flags), tempfile.TemporaryDirectory() as tmp:
                    with compiled(model, torch.from_numpy(values), Path(tmp), extra_flags=flags) as binary:
                        actual = binary.run(values, 'run_fp32')
                        self.assertTrue(np.isfinite(actual).all())
                        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-37)
                        quantized = binary.run(values, 'run_quantized')
                        self.assertTrue(np.isfinite(quantized).all())
                        self.assertEqual(quantized[-1], values[0, -1])
                        self.assertEqual(quantized[0], values[0, -1] if isinstance(model, AbsAliases) else 0)

    def test_inplace_requires_unaliased_intermediate(self):
        class Safe(nn.Module):
            def __init__(self):
                super().__init__()
                self.activation = nn.SiLU(inplace=True)

            def forward(self, x):
                return self.activation(torch.abs_(x + x)).absolute_()

        class Invalid(nn.Module):
            def forward(self, x):
                return F.silu(x, inplace=True)

        class Aliased(nn.Module):
            def forward(self, x):
                y = x + x
                z = y.abs_()
                return z + y

        class Out(nn.Module):
            def forward(self, x):
                return torch.abs(x, out=x)

        values = torch.linspace(-2, 2, 23).reshape(1, -1)
        with tempfile.TemporaryDirectory() as tmp:
            with compiled(Safe(), values, Path(tmp)) as binary:
                np.testing.assert_allclose(binary.run(values.numpy(), 'run_fp32'),
                                           Safe()(values).numpy().ravel(), atol=2e-7, rtol=3e-7)
            for invalid in (Invalid(), Aliased(), Out()):
                with self.subTest(op=type(invalid).__name__), self.assertRaises(ConversionError):
                    save_graph_checkpoint(invalid, values.clone(), Path(tmp)/'invalid.pth')

    def test_native_codes_at_every_binary32_rounding_transition(self):
        # Expose the small-vector path as well as the public table API under test.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrapper = root / 'direct.c'
            wrapper.write_text('#include "kernels/nn_silu_s8.h"\n'
                               'int direct(int code,float scale) {\n'
                               '    return nn_silu_s8_code((int8_t)code,nn_silu_scale_q48(scale));\n}\n',
                               encoding='ascii')
            path = root / ('codes.dll' if os.name == 'nt' else 'codes.so')
            subprocess.run(['gcc', '-O3', '-std=c99', '-shared', '-fPIC', '-I'+str(LIBRARY/'src'),
                            '-I'+str(LIBRARY/'include'),
                            str(wrapper), str(LIBRARY/'src/cnn.c'), str(LIBRARY/'src/platform.c'),
                            '-lm', '-o', str(path)], check=True, capture_output=True)
            lib = ct.CDLL(str(path))
            try:
                self._verify_native(lib)
            finally:
                if os.name == 'nt':
                    _ctypes.FreeLibrary(lib._handle)

    def _verify_native(self, lib):
        table_type = ct.c_int8 * 256
        table = table_type()
        lib.cnn_prepare_silu_s8.argtypes = [ct.c_float, ct.c_void_p]
        lib.cnn_silu_s8.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p]
        lib.cnn_abs_s8.argtypes = [ct.c_void_p, ct.c_uint32]
        lib.direct.argtypes = [ct.c_int, ct.c_float]
        codes = table_type(*range(-128, 128))
        lib.cnn_abs_s8(codes, 256)
        self.assertEqual(list(codes), [min(abs(q), 127) for q in range(-128, 128)])
        lib.cnn_abs_s8(None, 0)

        with localcontext() as context:
            context.prec = 90
            logs = [Decimal(2*i+1).ln() for i in range(128)]
            scales_checked = 0
            for n in range(1, 129):
                for k in range(n // 2):
                    boundary = logs[n-k-1] - logs[k]
                    center = np.float32(float(boundary / n))
                    for s in (np.nextafter(center, np.float32(0)), center,
                              np.nextafter(center, np.float32(np.inf))):
                        tail = k + int(n * Decimal.from_float(float(s)) < boundary)
                        self.assertEqual(lib.cnn_prepare_silu_s8(s, table), 0)
                        for q in ((-n, n) if n < 128 else (-n,)):
                            expected = -tail if q < 0 else n-tail
                            self.assertEqual(lib.direct(q, s), expected, (q, s))
                            self.assertEqual(table[q + 128], expected, (q, s))
                        scales_checked += 1
            self.assertEqual(scales_checked, 12288)

            for step in (np.nextafter(np.float32(0), np.float32(1)), 1e-12, .001, 1/127, .25, 5.99,
                         6., np.finfo(np.float32).max):
                step = float(np.float32(step))
                s = Decimal.from_float(step)
                self.assertEqual(lib.cnn_prepare_silu_s8(step, table), 0)
                codes = table_type(*range(-128, 128))
                self.assertEqual(lib.cnn_silu_s8(codes, 256, table), 0)
                for q in range(-128, 128):
                    if abs(q) * s > 100:
                        expected = max(q, 0)
                    else:
                        expected = round(Decimal(q) / (1 + (-q*s).exp()))
                    self.assertEqual(codes[q+128], expected)
                    self.assertEqual(lib.direct(q, step), expected)
        before = bytes(table)
        for invalid in (-1., 0., float('nan'), float('inf')):
            self.assertNotEqual(lib.cnn_prepare_silu_s8(invalid, table), 0)
            self.assertEqual(bytes(table), before)
        self.assertNotEqual(lib.cnn_prepare_silu_s8(1., None), 0)
        self.assertNotEqual(lib.cnn_silu_s8(None, 1, table), 0)
        self.assertNotEqual(lib.cnn_silu_s8(codes, 1, None), 0)
        self.assertNotEqual(lib.cnn_silu_s8(table, 1, table), 0)
        self.assertEqual(bytes(table), before)
        self.assertEqual(lib.cnn_silu_s8(codes, 0, table), 0)
