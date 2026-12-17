"""Train two digit readers and a causal sequence regressor, then compare their emitted C."""

import argparse
from contextlib import contextmanager, ExitStack
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))
from test_model_converter import ExportedModel
from test_model_general_graph import _affine
from model_converter import ConversionError, convert_checkpoint, save_graph_checkpoint
from model_converter.loaders import load_checkpoint
from model_converter.schema import parse_spec


class RowReader(nn.Module):
    """Read the eight pixel rows, with different operators and state access in each model."""

    def __init__(self, kind):
        super().__init__()
        self.tanh_rnn = kind == "rnn"
        if self.tanh_rnn:
            self.core = nn.RNN(8, 32, num_layers=2, batch_first=True)
        else:
            self.core = nn.LSTM(8, 23, bidirectional=True, batch_first=False)
        self.readout = nn.Linear(self.core.hidden_size, 10)

    def forward(self, rows):
        sequence, state = self.core(rows)
        if self.tanh_rnn:
            return self.readout(sequence[:, -1, :])
        hidden, _ = state
        return self.readout(torch.tanh(hidden[0] + hidden[1]))

    def layout(self, images):
        return images if self.tanh_rnn else images.transpose(0, 1).contiguous()


class CausalFilter(nn.Module):
    """Predict two continuous signals at every step; each output depends on its past."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Conv1d(2, 6, 1)
        self.memory = nn.LSTM(6, 9, batch_first=True, bias=False)
        self.readout = nn.Linear(9, 2)

    def forward(self, samples):
        features = self.encode(samples).tanh().transpose(1, 2)
        sequence, _ = self.memory(features)
        return self.readout(sequence)


def _filter_target(samples):
    """Analytic causal IIR targets, driven by a fixed mixing of the two input channels."""
    drive = samples.transpose(1, 2) @ samples.new_tensor([[.75, .20], [-.25, .80]])
    previous = torch.zeros_like(drive[:, 0])
    retention = samples.new_tensor([.75, .4])
    rows = []
    for row in drive.unbind(1):
        previous = previous * retention + (1 - retention) * row
        rows.append(previous)
    return torch.stack(rows, dim=1)


def _train(model, x, y, epochs, loss_fn, layout):
    optimizer = torch.optim.Adam(model.parameters(), lr=.005)
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(x)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(layout(x[indices])), y[indices]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
    return model.eval()


@contextmanager
def _package(checkpoint, destination, precision, scale, zero, weight_scaling="maxabs",
             extra_flags=(), probe=False):
    manifest = convert_checkpoint(checkpoint, destination, precision=precision, input_scale=scale,
                                  input_zero_point=zero, weight_scaling=weight_scaling)
    state, meta, _ = load_checkpoint(checkpoint)
    if probe:
        # Test-only symbols in this temporary translation unit expose the actual
        # emitted activation and time batches of real public C inference calls.
        with (destination / "model.c").open("a", encoding="ascii") as stream:
            stream.write(_RNN_PROBE)
    native = ExportedModel(destination, parse_spec(state, meta), precision,
                           extra_flags=("-std=c11", "-fno-fast-math", "-pedantic", *extra_flags))
    try:
        metrics = {"parameter_array_bytes": manifest["parameter_bytes"],
                   "workspace_bytes": native.library.ai_model_workspace_size()}
        if weight_scaling == "mse":
            errors = manifest["weight_quantization_error"].values()
            if any(error["mse"] > error["maxabs_baseline_mse"] for error in errors):
                raise AssertionError("MSE weight search increased reconstruction error")
            metrics["improved_weight_rows"] = sum(error["improved_rows"] for error in errors)
        yield native, metrics
    finally:
        native.close()


def _errors(actual, expected):
    diff = (actual.astype(np.float64) - expected).ravel()
    return {"scores": int(diff.size), "max_abs": float(np.abs(diff).max()),
            "rmse": float(np.sqrt(np.mean(diff ** 2)))}


def _digit_oracle(net, weights, frame):
    """Independent integer projections and IFGO gates on a stratified subset."""
    seq = frame
    terminal = []
    for layer in range(net.core.num_layers):
        directions = []
        for reverse in range(2 if net.core.bidirectional else 1):
            suffix = f"_l{layer}" + ("_reverse" if reverse else "")
            h = np.zeros(net.core.hidden_size, np.float32)
            cell = np.zeros_like(h)
            states = []
            for x in seq[::-1] if reverse else seq:
                g = (_affine(x, weights["weight_ih" + suffix], weights["bias_ih" + suffix])
                     + _affine(h, weights["weight_hh" + suffix], weights["bias_hh" + suffix]))
                if net.tanh_rnn:
                    h = np.tanh(g)
                else:
                    i, f, c, o = np.split(g, 4)
                    cell = cell / (1 + np.exp(-f)) + np.tanh(c) / (1 + np.exp(-i))
                    h = np.tanh(cell) / (1 + np.exp(-o))
                states.append(h)
            terminal.append(h)
            directions.append(states[::-1] if reverse else states)
        seq = np.concatenate(directions, axis=1)
    last = seq[-1] if net.tanh_rnn else np.tanh(terminal[-2] + terminal[-1])
    return _affine(last, net.readout.weight.detach().numpy(), net.readout.bias.detach().numpy())


def _digit_case(kind, x, y, train, test, codes, work, replay):
    torch.manual_seed(732 if kind == "rnn" else 733)
    net = RowReader(kind)
    _train(net, x[train], y[train], 40, nn.functional.cross_entropy, net.layout)
    checkpoint = save_graph_checkpoint(net, net.layout(x[train[:1]]), work / (kind + ".pth"))
    # Evaluate PyTorch at the single-item shape actually deployed, including its batch axis.
    with torch.no_grad():
        eager = np.concatenate([net(net.layout(x[i:i + 1])).numpy() for i in test])
    labels = y[test].numpy()
    baseline = eager.argmax(1)
    torch_correct = int((baseline == labels).sum())
    if torch_correct / len(test) < .85:
        raise AssertionError(f"{kind}: the trained classification fixture is too weak to qualify")
    replay[kind + "_torch"] = eager
    metrics = {"trainable_parameters": sum(p.numel() for p in net.parameters()),
               "input_shape": list(net.layout(x[train[:1]]).shape), "torch_correct": torch_correct,
               "layers": net.core.num_layers, "bidirectional": net.core.bidirectional,
               "hidden": net.core.hidden_size}
    for precision, method in (("fp32", "maxabs"), ("int8", "maxabs"), ("int8", "mse")):
        key = "int8_mse" if method == "mse" else precision
        entry = "run_fp32" if precision == "fp32" else "run_int8"
        with _package(checkpoint, work / (kind + "_" + key), precision, 1/8, 8, method) as (native, size):
            data = x.numpy() if precision == "fp32" else codes
            actual = np.stack([native.run(data[i], entry) for i in test])
            np.testing.assert_array_equal(native.run(data[test[0]], entry).view(np.uint32), actual[0].view(np.uint32))
            if precision == "fp32":
                np.testing.assert_allclose(actual, eager, atol=4e-5, rtol=2e-5)
                np.testing.assert_array_equal(actual.argmax(1), baseline)
            else:
                from_float = np.stack([native.run(x[i].numpy(), "run_quantized") for i in test])
                np.testing.assert_array_equal(from_float.view(np.uint32), actual.view(np.uint32))
                if (actual.argmax(1) == labels).mean() < torch_correct / len(test) - .02:
                    raise AssertionError(f"{kind}: INT8 accuracy dropped by more than two percentage points")
            if key == "int8":
                selected = np.concatenate([np.flatnonzero(labels == digit)[:3] for digit in range(10)])
                weights = {k: p.detach().numpy() for k, p in net.core.named_parameters()}
                oracle = np.stack([_digit_oracle(net, weights, x[test[i]].numpy()) for i in selected])
                oracle_err = _errors(actual[selected], oracle)
                np.testing.assert_allclose(actual[selected], oracle, atol=1e-4, rtol=2e-5)
                metrics["int8_independent_reference"] = {"stratified_frames": len(selected), **oracle_err}
            predictions = actual.argmax(1)
            changed = predictions != baseline
            if method == "maxabs":
                replay[kind + "_" + precision] = actual
            metrics[key] = {**size, **_errors(actual, eager), "correct": int((predictions == labels).sum()),
                            "changed_top1": int(changed.sum()), "changed_dataset_indices": test[changed].tolist(),
                            "confusion_true_by_pred": np.bincount(10 * labels + predictions,
                                                                  minlength=100).reshape(10, 10).tolist()}
    return metrics


_RNN_PROBE = """
void test_tanh_array(const float *inputs, float *outputs, size_t count)
{
    for (size_t i = 0u; i < count; ++i) {
        outputs[i] = graph_rnn_tanh(inputs[i]);
    }
}

int test_rnn_batch(const void *inputs, size_t count, int quantized,
                   ai_model_workspace_t *workspace, float *checksum)
{
    float logits[AI_MODEL_OUTPUT_ELEMENTS];
    for (size_t i = 0u; i < count; ++i) {
        const size_t offset = i * AI_MODEL_INPUT_ELEMENTS;
        int status;
        if (quantized) {
            status = ai_model_run_int8((const uint8_t *)inputs + offset, AI_MODEL_INPUT_ELEMENTS,
                                       logits, AI_MODEL_OUTPUT_ELEMENTS, workspace);
        } else {
            status = ai_model_run_fp32((const float *)inputs + offset, AI_MODEL_INPUT_ELEMENTS,
                                       logits, AI_MODEL_OUTPUT_ELEMENTS, workspace);
        }
        if (status != 0) {
            return status;
        }
        *checksum += logits[0];
    }
    return 0;
}
"""


def _portable_rnn(work, replay):
    checkpoint = work / "rnn.pth"
    codes = np.ascontiguousarray(replay["codes"])
    floats = np.ascontiguousarray((codes.astype(np.float32) - 8) / 8)
    inputs = {"fp32": floats, "int8": codes}
    labels = replay["labels"]
    # Include the original half-integer trigger, branch neighbours, small
    # normal/subnormal values and both signed zero encodings.
    edges = np.asarray([0, 2, 4, 8, 9.125, np.finfo(np.float32).tiny,
                        np.finfo(np.float32).max], np.float32)
    edges = np.concatenate([edges, np.nextafter(edges, np.float32(-np.inf)),
                            np.nextafter(edges[:-1], np.float32(np.inf))])
    probe = np.concatenate([edges, -edges, np.linspace(-12, 12, 500001, dtype=np.float32),
                            np.array([0xbed53890], np.uint32).view(np.float32)])
    oracle = np.tanh(probe.astype(np.float64)).astype(np.float32)
    times = {}
    outputs = {}
    result = {}
    with ExitStack() as stack:
        libraries = {}
        for name, flags in (("libm", ()), ("portable", ("-DAI_MODEL_PORTABLE_RNN_TANH=1",))):
            native, size = stack.enter_context(_package(checkpoint, work / ("tanh_" + name),
                                                        "both", .125, 8, extra_flags=flags, probe=True))
            libraries[name] = native
            scan = native.library.test_tanh_array
            scan.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            scan.restype = None
            observed = np.empty_like(probe)
            scan(probe.ctypes.data, observed.ctypes.data, len(probe))
            if not np.allclose(observed, oracle, atol=3e-7, rtol=0) or np.max(np.abs(observed)) > 1:
                raise AssertionError("tanh range or approximation bound exceeded")
            zero = probe == 0
            np.testing.assert_array_equal(np.signbit(observed[zero]), np.signbit(probe[zero]))
            run = native.library.test_rnn_batch
            run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
            run.restype = ctypes.c_int
            outputs[name] = {mode: np.stack([native.run(item, "run_" + mode) for item in data])
                             for mode, data in inputs.items()}
            result[name] = {"tanh_vs_fp64": _errors(observed, oracle), **size}
            for mode, scores in outputs[name].items():
                pred = scores.argmax(1)
                result[name][mode] = {**_errors(scores, replay["rnn_torch"]),
                                      "correct": int(np.sum(pred == labels))}
                np.testing.assert_array_equal(pred, replay["rnn_" + mode].argmax(1))
                if mode == "fp32":
                    np.testing.assert_allclose(scores, replay["rnn_torch"], atol=4e-5, rtol=2e-5)
                times[name, mode] = []
        # Interleave variants; the first batch per variant/precision is warm-up.
        for epoch in range(10):
            names = ("libm", "portable") if epoch % 2 == 0 else ("portable", "libm")
            for name in names:
                native = libraries[name]
                for mode, data in inputs.items():
                    checksum = ctypes.c_float(0)
                    start = time.perf_counter_ns()
                    status = native.library.test_rnn_batch(data.ctypes.data, len(data), mode == "int8",
                                                           ctypes.byref(native.workspace), ctypes.byref(checksum))
                    duration = time.perf_counter_ns() - start
                    if status or not np.isfinite(checksum.value):
                        raise AssertionError("Host benchmark failed")
                    if epoch:
                        times[name, mode].append(duration / (1e3 * len(data)))
    for (name, mode), values in times.items():
        result[name][mode]["host_us_per_frame_median_9_batches"] = float(np.median(values))
    result["portable_vs_libm"] = {mode: _errors(outputs["portable"][mode], outputs["libm"][mode])
                                  for mode in inputs}
    return result


def trained_filter():
    """Reproduce the causal filter weights without using any evaluation inputs."""
    torch.manual_seed(734)
    train_codes = torch.randint(0, 256, (1024, 2, 17))
    inputs = (train_codes.float() - 128) / 128
    return _train(CausalFilter(), inputs, _filter_target(inputs), 35, nn.functional.mse_loss, lambda x: x)


def filter_test_inputs():
    rng = np.random.default_rng(735)
    for steps in (1, 2, 17, 65):
        raw = rng.integers(0, 256, (64, 2, steps), dtype=np.uint8)
        raw[0:3] = np.asarray([128, 0, 255], np.uint8)[:, None, None]
        raw[3:6] = 128
        for i, t in enumerate((0, steps // 2, steps - 1)):
            raw[3 + i, 0, t] = 255
            raw[3 + i, 1, t] = 0
        raw[6, :, ::2], raw[6, :, 1::2] = 255, 0
        x = (torch.from_numpy(raw).float() - 128) / 128
        yield steps, raw, x


def _regression_cases(work):
    model = trained_filter()
    results = {}
    for steps, raw, x in filter_test_inputs():
        # One deployment shape per export; use the *same weights* for all lengths.
        target = _filter_target(x).numpy()
        checkpoint = save_graph_checkpoint(model, x[:1], work / f"filter_{steps}.pth")
        with torch.no_grad():
            eager = np.stack([model(item[None]).numpy().ravel() for item in x])
        with _package(checkpoint, work / f"c_filter_{steps}", "both", 1/128, 128) as (native, size):
            f = np.stack([native.run(item.numpy(), "run_fp32") for item in x])
            q = np.stack([native.run(item, "run_int8") for item in raw])
            from_float = np.stack([native.run(item.numpy(), "run_quantized") for item in x])
            np.testing.assert_allclose(f, eager, atol=3e-6, rtol=2e-5)
            np.testing.assert_array_equal(q.view(np.uint32), from_float.view(np.uint32))
            np.testing.assert_array_equal(native.run(raw[3], "run_int8").view(np.uint32), q[3].view(np.uint32))
        qm = _errors(q, eager)
        if qm["rmse"] > .025 or qm["max_abs"] > .15:
            raise AssertionError(f"filter length {steps}: excessive quantization error {qm}")
        true_values = target.reshape(len(x), -1)
        learned = _errors(eager, true_values)["rmse"]
        trivial = _errors(np.zeros_like(true_values), true_values)["rmse"]
        if learned >= trivial:
            raise AssertionError(f"filter length {steps}: learner failed to beat zero prediction")
        results[steps] = {"frames": len(x), "output_shape": [1, steps, 2], "both": size,
                          "fp32_vs_eager": _errors(f, eager), "int8_vs_eager": qm,
                          "int8_vs_teacher_rmse": _errors(q, true_values)["rmse"],
                          "torch_vs_teacher_rmse": learned, "zero_baseline_rmse": trivial}
    return results


def _unsupported_sequences(work):
    class ReadSequence(nn.Module):
        def __init__(self, core, external_state=False, tuple_output=False):
            super().__init__()
            self.core, self.external_state, self.tuple_output = core, external_state, tuple_output
            self.register_buffer("initial", torch.ones(1, 1, 4))

        def forward(self, x):
            out = self.core(x, self.initial) if self.external_state else self.core(x)
            return out if self.tuple_output else out[0]

    cases = {
        "projected_lstm": (ReadSequence(nn.LSTM(3, 4, proj_size=2, batch_first=True)), "projected LSTM"),
        "explicit_rnn_state": (ReadSequence(nn.RNN(3, 4, batch_first=True), external_state=True), "initial state"),
        "tuple_output": (ReadSequence(nn.LSTM(3, 4, batch_first=True), tuple_output=True), "select one tensor"),
        "explicit_gru_state": (ReadSequence(nn.GRU(3, 4, batch_first=True), external_state=True), "initial state"),
    }
    sample = torch.zeros(1, 7, 3)
    destination = work / "protected_previous.pth"
    previous = (work / "lstm.pth").read_bytes()
    destination.write_bytes(previous)
    reasons = {}
    for name, (model, detail) in cases.items():
        try:
            save_graph_checkpoint(model.eval(), sample, destination)
        except ConversionError as error:
            if detail not in str(error):
                raise
            reasons[name] = str(error)
        else:
            raise AssertionError("Unexpectedly accepted " + name)
        if destination.read_bytes() != previous:
            raise AssertionError("Failed capture modified the previous checkpoint")
    return reasons


def verify(work, replay_dir):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    digits = load_digits()
    codes = digits.images.astype(np.uint8)
    x = (torch.from_numpy(codes).float() - 8) / 8
    y = torch.from_numpy(digits.target.astype(np.int64))
    train, test = train_test_split(np.arange(len(y)), stratify=digits.target, random_state=731, test_size=.2)
    replay = dict(codes=codes[test].reshape(len(test), -1), labels=digits.target[test], indices=test)
    readers = {kind: _digit_case(kind, x, y, train, test, codes, work, replay) for kind in ("rnn", "lstm")}
    tanh_result = _portable_rnn(work, replay)
    filters = _regression_cases(work)
    refusals = _unsupported_sequences(work)
    if replay_dir:
        replay_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=replay_dir.parent) as staging:
            bundle = Path(staging) / "replay"
            bundle.mkdir()
            for kind in readers:
                shutil.copyfile(work / (kind + ".pth"), bundle / (kind + ".pth"))
            np.savez_compressed(bundle / "digits.npz", **replay)
            if replay_dir.exists():
                raise FileExistsError(replay_dir)
            bundle.rename(replay_dir)
    return {"dataset": "sklearn.datasets.load_digits", "split_seed": 731, "input_scale": .125,
            "input_zero_point": 8, "train": len(train), "test": len(test),
            "test_indices_sha256": hashlib.sha256(test.astype("<i4").tobytes()).hexdigest(),
            "train_config": {"epochs": 40, "batch_size": 64, "optimizer": "Adam", "lr": .005,
                             "grad_clip": 2, "rnn_seed": 732, "lstm_seed": 733},
            "torch": str(torch.__version__), "sklearn": sklearn.__version__,
            "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
            "digit_readers": readers, "causal_filter": filters, "rejected_sequences": refusals,
            "rnn_tanh_comparison": tanh_result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON file for the run metrics")
    parser.add_argument("--save-replay", type=Path, help="New directory for digit checkpoints, inputs and scores")
    parser.add_argument("--work-parent", type=Path, help="Existing parent for temporary C builds")
    args = parser.parse_args()
    if any(path is not None and path.exists() for path in (args.output, args.save_replay)):
        parser.error("choose unused destinations for results and replay")
    with tempfile.TemporaryDirectory(prefix="ai4c-sequence-", dir=args.work_parent) as temp:
        result = verify(Path(temp).resolve(), args.save_replay)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
        print(f"Wrote sequence comparison to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
