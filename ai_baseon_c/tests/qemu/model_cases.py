"""Generate public synthetic CLI exports and check guest results against three references."""
import hashlib
import json
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
LIBRARY = HERE.parents[1]
sys.path.insert(0, str(LIBRARY / "tests" / "python"))
from test_model_converter import (cnn_reference, make_cnn, make_recurrent, oracle_parameters,
                                  recurrent_oracle)
from test_model_static_activation import reference as static_reference
from model_converter.c_graph import float_literal
from model_converter.schema import parse_spec


def write_inputs(package, frames):
    """Write the byte frames and the exact decoder required by the exported C model."""
    package = Path(package)
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    quant = manifest["input_quantization"]
    graph = manifest["schema"] == "torch_graph_v1"
    if not quant:
        raise ValueError("The dual-precision QEMU fixture needs an exported byte input entry")
    scale, zero_point = np.float32(quant["scale"]), quant["zero_point"]
    if not np.isfinite(scale) or scale <= 0 or type(zero_point) is not int or not 0 <= zero_point <= 255:
        raise ValueError("Invalid input scale or zero point in manifest")
    if not graph and (scale != np.float32(1 / 255) or zero_point != 0):
        raise ValueError("The QEMU fixture expects input scale 1/255 and zero point 0")
    frames = np.asarray(frames)
    if (frames.dtype != np.uint8 or frames.ndim != 2 or not frames.shape[0] or
            frames.shape[1] != manifest["dimensions"]["input_elements"]):
        raise ValueError("Expected uint8 frames of shape [frames, model input elements]")
    with (package / "case_inputs.h").open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"#define CASE_FRAME_COUNT {len(frames)}u\n")
        if graph:
            stream.write("#define CASE_STANDALONE_GRAPH 1\n")
            stream.write(f"#define CASE_INPUT_SCALE {float_literal(scale)}\n")
            stream.write(f"#define CASE_INPUT_ZERO_POINT {float_literal(zero_point)}\n")
        stream.write("static const uint8_t case_inputs[CASE_FRAME_COUNT][AI_MODEL_INPUT_ELEMENTS] = {\n")
        for frame in frames:
            stream.write("    {")
            stream.write(",".join(str(int(x)) for x in frame))
            stream.write("},\n")
        stream.write("};\n")


def _read_transcript(package, text):
    header = (package / "case_inputs.h").read_text(encoding="ascii").splitlines()[0]
    count = int(re.fullmatch(r"#define CASE_FRAME_COUNT ([0-9]+)u", header)[1])
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    classes = manifest["dimensions"]["num_classes"]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    starts = [i for i, line in enumerate(lines) if line.startswith("BEGIN ")]
    ends = [i for i, line in enumerate(lines) if line == "END"]
    if len(starts) != 1 or len(ends) != 1 or ends[0] - starts[0] != 1 + 2 * count:
        raise ValueError(f"{package.name}: missing, repeated or incomplete guest result: {text[-1200:]}")
    begin, end = starts[0], ends[0]
    control = re.fullmatch(r"BEGIN ([0-9a-f]{8}) ([0-9a-f]{8}) ([0-9a-f]{8})", lines[begin])
    if not control:
        raise ValueError(f"Malformed guest header: {lines[begin]}")
    if any(line.startswith(("BEGIN", "FP32", "INT8", "FAIL", "END"))
           for line in lines[:begin] + lines[end + 1:]):
        raise ValueError("Unexpected guest result outside the framed transcript")
    backend, workspace, alignment = (int(token, 16) for token in control.groups())
    if alignment == 0 or alignment & (alignment - 1) or workspace == 0 or workspace % alignment:
        raise ValueError(f"Invalid guest workspace size {workspace} or alignment {alignment}")
    result = {"backend": backend, "workspace_bytes": workspace, "workspace_alignment": alignment,
              "fp32": [], "int8": []}
    for offset, line in enumerate(lines[begin + 1:end]):
        mode = ("FP32", "INT8")[offset % 2]
        tokens = line.split()
        if (len(tokens) != classes + 2 or tokens[0] != mode or tokens[1] != f"{offset // 2:08x}"
                or any(re.fullmatch("[0-9a-f]{8}", x) is None for x in tokens[2:])):
            raise ValueError(f"{package.name}: bad row at offset {offset}: {line}")
        result[mode.lower()].append([int(x, 16) for x in tokens[2:]])
    return result


def host_reference(package, host_cc="gcc", *, extra_cflags=()):
    """Compile the exported C files and this same entry point with a forced scalar backend."""
    package = Path(package).resolve()
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="qemu-host-", dir=package.parent) as temp:
        entry = Path(temp) / "host.c"
        entry.write_text('#include <stdio.h>\nvoid qemu_write(const char *s) { fputs(s, stdout); }\n'
                         'int run_models(void);\nint main(void) { return run_models(); }\n',
                         encoding="ascii")
        exe = Path(temp) / ("host.exe" if os.name == "nt" else "host")
        runtime = package / "runtime"
        sources = [runtime / name for name in manifest["bundled_runtime"]["sources"]]
        command = [str(host_cc), "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                   "-fno-fast-math", "-ffp-contract=off", "-DNN_FORCE_PORTABLE=1", *extra_cflags,
                   "-I", str(package), "-I", str(runtime), str(entry), str(HERE / "guest_model.c"),
                   str(package / "model.c"), *map(str, sources), "-lm", "-o", str(exe)]
        subprocess.run(command, check=True, timeout=120)
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        if run.returncode != 0:
            raise ValueError(f"{package.name}: scalar reference failed: {run.stdout} {run.stderr}")
        reference = _read_transcript(package, run.stdout)
    if reference["backend"] != 1:
        raise ValueError("Scalar backend required for the host reference")
    return reference


def verify_output(package, stdout, expected_backend, expected=None):
    """Require exact guest/backend/frame identity and compare all scores with scalar C."""
    package = Path(package)
    if expected is None:
        expected = json.loads((package / "expected.json").read_text(encoding="utf-8"))
    result = _read_transcript(package, stdout)
    if result["backend"] != expected_backend:
        raise ValueError(f"{package.name}: expected backend {expected_backend}, got {result['backend']}")
    metrics = {key: result[key] for key in ("backend", "workspace_bytes", "workspace_alignment")}
    for mode in ("fp32", "int8"):
        raw = np.asarray(result[mode], dtype=np.uint32)
        target = np.asarray(expected[mode], dtype=np.uint32)
        if raw.shape != target.shape or not np.isfinite(raw.view(np.float32)).all():
            raise ValueError(f"{package.name}/{mode}: shape mismatch or nonfinite results")
        equal = raw == target
        if not equal.all():
            sample, channel = np.argwhere(~equal)[0]
            raise ValueError(f"{package.name}/{mode}: {int((~equal).sum())} differing score(s); "
                             f"frame {sample}, class {channel}: got {raw[sample,channel]:08x}, "
                             f"expected {target[sample,channel]:08x}")
        metrics[mode] = {"frames": len(raw), "exact_scores": int(equal.sum()),
                         "matching_predictions": len(raw),
                         "output_sha256": hashlib.sha256(raw.astype("<u4").tobytes()).hexdigest()}
    return metrics


def _frames(elements):
    rng = np.random.default_rng(20261123)
    samples = rng.integers(0, 256, (3, elements), dtype=np.uint8)
    samples[2, 0] = 255
    samples[2, 1:] = 0
    return np.stack([samples[0], np.zeros(elements, np.uint8), np.full(elements, 255, np.uint8),
                     np.resize(np.array([0, 255], np.uint8), elements),
                     np.linspace(0, 255, elements, dtype=np.uint8), samples[1], samples[2],
                     samples[0]])


def _net(architecture):
    if architecture == "cnn":
        model = make_cnn(length=65, channels_per_layer=(5, 5, 3))
        def classify(x):
            return model(x.reshape(-1, 1, 65))
        return model.state_dict(), {"schema": "cnn_voice_v1", "input_length": 65}, classify
    state, recurrent, head = make_recurrent(architecture, width=17, hidden=9)
    def classify(x):
        outputs, _ = recurrent(x.reshape(-1, 7, 17))
        return head(outputs[:, -1])
    schema = "rnn_tanh_v1" if architecture == "rnn" else "lstm_ifgo_v1"
    return state, {"schema": schema, "seq_length": 7}, classify


def _integer_reference(spec, frame, manifest, recurrent_parameters):
    if spec.architecture == "cnn":
        if manifest["activation_policy"] == "static":
            return static_reference(spec, frame, manifest)[1]
        return cnn_reference(spec, frame)
    sequence = frame.reshape(spec.dimensions["seq_length"], spec.dimensions["input_size"])
    oracle = getattr(recurrent_oracle, spec.architecture + "_int8_ref")
    hidden, scale, zero, _ = oracle(sequence, recurrent_parameters)
    return recurrent_oracle.linear_int8_ref(hidden[-1], scale[-1], zero[-1], recurrent_parameters)


def prepare_cases(work_dir, host_cc="gcc", runtime_target="auto"):
    """Export six packages via the public CLI; the caller owns a fresh work directory."""
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cases = []
    for architecture in ("cnn", "rnn", "lstm"):
        state, metadata, classify = _net(architecture)
        checkpoint = work / (architecture + ".pth")
        spec = parse_spec(state, metadata)
        elements = spec.dimensions["input_elements"]
        rng = np.random.default_rng(8192)
        calibration = rng.integers(0, 256, (32, elements), dtype=np.uint8)
        with torch.inference_mode():
            # Center the classifier on a separate synthetic calibration batch so test frames
            # exercise more than just the largest randomly initialized classifier bias.
            bias = "fc2.bias" if architecture == "cnn" else "head.bias"
            state[bias].sub_(classify(torch.from_numpy(calibration.astype(np.float32) / 255)).mean(0))
        spec = parse_spec(state, metadata)
        torch.save({"state_dict": state, "metadata": metadata}, checkpoint)
        parameters = None if architecture == "cnn" else oracle_parameters(spec)
        if architecture == "cnn":
            calibration_file = work / "calibration.npz"
            np.savez(calibration_file, inputs=calibration)
            variants = {"cnn_dynamic": [], "cnn_static": ["--activation-policy", "static",
                                                          "--calibration-data", str(calibration_file)]}
        else:
            variants = {f"{architecture}_{block}": ["--recurrent-block", str(block)]
                        for block in (1, 2)}
        frames = _frames(elements)
        with torch.inference_mode():
            fp_oracle = classify(torch.from_numpy(frames.astype(np.float32) / 255)).numpy()
        for name, options in variants.items():
            directory = work / name
            subprocess.run([sys.executable, "-B", str(LIBRARY / "tools" / "convert_model.py"),
                            str(checkpoint), "--output-dir", str(directory), "--bundle-runtime",
                            "--runtime-target", runtime_target, "--precision", "both", *options],
                           check=True, timeout=120)
            write_inputs(directory, frames)
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            expected = host_reference(directory, host_cc)
            int_oracle = np.stack([_integer_reference(spec, f, manifest, parameters) for f in frames])
            errors = {}
            for mode, oracle, tolerance in (("fp32", fp_oracle, 2e-6), ("int8", int_oracle, 2e-7)):
                raw = np.asarray(expected[mode], dtype=np.uint32)
                scores = raw.view(np.float32)
                np.testing.assert_allclose(scores, oracle, rtol=0, atol=tolerance)
                np.testing.assert_array_equal(scores.argmax(1), oracle.argmax(1))
                np.testing.assert_array_equal(raw[0], raw[-1])
                errors[mode] = float(np.max(np.abs(scores - oracle)))
            expected["max_abs_oracle_error"] = errors
            expected["input_sha256"] = hashlib.sha256(frames.tobytes()).hexdigest()
            (directory / "expected.json").write_text(json.dumps(expected, indent=2) + "\n",
                                                     encoding="utf-8")
            cases.append(directory)
    return cases
