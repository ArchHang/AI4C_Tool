"""Measure Studio pruning against labeled speech frames with the actual exported C.

Supply a directory with cnn/rnn/lstm.pth in the legacy template formats and
train/test NPZ files with uint8 inputs [frame,mel,time], labels and file_ids.
Every candidate starts from the same source checkpoint for that architecture.
"""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from test_model_studio_system import BundledExportedModel, COMPILER
from test_model_converter import cnn_reference, oracle_parameters
from model_studio.analysis import load_session
from model_studio.compression import prune_session, save_checkpoint
from model_studio.services import export_session, state_digest
from model_studio.validation import build_model
from speaker_benchmark.fp32_reference import assess_fp32
import verify_models


METHODS = ("structured", "fpgm", "distillation", "taylor", "unstructured", "reconstruction", "svd")
SCALE = np.float32(1 / 255)


def dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        inputs, labels, ids = (archive[key] for key in ("inputs", "labels", "file_ids"))
    if (inputs.dtype != np.uint8 or inputs.ndim != 3 or not inputs.size or
            labels.shape != (len(inputs),) or labels.dtype.kind not in "iu" or
            ids.shape != labels.shape or ids.dtype.kind not in "US"):
        raise ValueError("Expected aligned uint8 [frames,mel,time], integer labels and recording IDs")
    # The corpus prefixes recording IDs with the split. Compare class/filename
    # so a train and a test file with the same recording identity is detected.
    groups = {"/".join(str(value).replace("\\", "/").split("/")[-2:]) for value in np.unique(ids.astype(str))}
    return inputs, labels.astype(np.int64, copy=False), groups


def layout(values, spec):
    dims = spec.dimensions
    expected = ((dims["input_channels"], dims["input_length"]) if spec.architecture == "cnn"
                else tuple(spec.metadata.get("speaker_input_shape", (dims["input_size"], dims["seq_length"]))))
    if values.shape[1:] != expected or np.prod(expected) != dims["input_elements"]:
        raise ValueError(f"Input mel/time dimensions {values.shape[1:]} incompatible with {expected}")
    if spec.architecture == "cnn":
        return values
    rows = values.transpose(0, 2, 1).reshape(-1, dims["seq_length"], dims["input_size"])
    return np.ascontiguousarray(rows)


def classification(scores, labels, reference):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite output from exported C")
    pred = scores.argmax(axis=1)
    correct, original = pred == labels, reference == labels
    classes = scores.shape[1]
    matrix = np.bincount(labels * classes + pred, minlength=classes**2).reshape(classes, classes)
    supported = matrix.sum(axis=1) > 0
    return {"correct": int(correct.sum()), "accuracy": float(correct.mean()),
            "macro_recall": float((matrix.diagonal()[supported] / matrix.sum(axis=1)[supported]).mean()),
            "confusion_true_by_pred": matrix.tolist(), "top1_changes": int((pred != reference).sum()),
            "correct_to_wrong": int((original & ~correct).sum()),
            "wrong_to_correct": int((~original & correct).sum())}


def integer_reference(spec, policy, frames, labels, scores):
    # Four evenly spaced frames from each represented class are sufficient to
    # check the quantized equations separately from full-set task accuracy.
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    selected = np.concatenate([group[np.linspace(0, len(group) - 1, min(4, len(group)), dtype=int)]
                               for group in groups])
    if spec.architecture == "cnn":
        expected = [cnn_reference(spec, frames[i], weight_scaling=policy) for i in selected]
    else:
        parameters = oracle_parameters(spec, weight_scaling=policy)
        recurrent = verify_models.rnn_int8_ref if spec.architecture == "rnn" else verify_models.lstm_int8_ref
        expected = []
        for i in selected:
            codes, scales, zeros, _ = recurrent(frames[i], parameters)
            expected.append(verify_models.linear_int8_ref(codes[-1], scales[-1], zeros[-1], parameters))
    expected = np.stack(expected)
    np.testing.assert_allclose(scores[selected], expected, atol=2e-7, rtol=0)
    return {"frames": len(selected), "atol": 2e-7, "rtol": 0.0,
            "max_abs": float(np.abs(scores[selected] - expected).max())}


def replay(session, policy, frames, labels, reference, work):
    checkpoint = work / "candidate.pth"
    save_checkpoint(session, checkpoint)
    candidate = load_session(checkpoint, allow_inventory=False)
    digest = state_digest(session)
    if state_digest(candidate) != digest:
        raise ValueError("A saved candidate did not restore identical parameters")
    fp_inputs = frames.astype(np.float32) * SCALE
    model = build_model(candidate)
    with torch.inference_mode():
        expected = np.concatenate([model(torch.from_numpy(fp_inputs[i:i + 64])).numpy()
                                   for i in range(0, len(frames), 64)])
    row = {"candidate_sha256": digest}
    for precision, data, entry in (("fp32", fp_inputs, "run_fp32"), ("int8", frames, "run_int8")):
        bundle = work / precision
        exported = export_session(candidate, bundle, precision=precision, weight_scaling=policy)
        info = exported["analysis"]["summary"]
        with closing(BundledExportedModel(bundle, candidate.spec, exported["manifest"])) as native:
            values = np.stack([native.run(x, entry) for x in data])
            workspace = native.library.ai_model_workspace_size()
        if precision not in reference:
            reference[precision] = values.argmax(axis=1)
        row["parameters"], row["macs"] = info["total_parameters"], info["macs"]
        row[precision] = {**classification(values, labels, reference[precision]),
                          "array_bytes": info["deployed_parameter_bytes"], "workspace_bytes": workspace,
                          "max_abs_vs_candidate_torch_fp32": float(np.abs(values - expected).max()),
                          "top1_changes_vs_candidate_torch_fp32": int((values.argmax(1) != expected.argmax(1)).sum())}
        if precision == "fp32":
            check = assess_fp32(candidate.spec, fp_inputs, values, expected, allow_ordered=True,
                                activation_contract=exported["manifest"]["bundled_runtime"].get("activation_math_contract"))
            if check["class_disagreements_to_pytorch"]:
                raise AssertionError("Exported FP32 predictions disagree with the reconstructed candidate")
            row[precision]["numerical_check"] = {k: v for k, v in check.items() if k != "challenged_frames"}
        else:
            row[precision]["numerical_check"] = integer_reference(candidate.spec, policy, frames, labels, values)
    return row


def run(args):
    torch.set_num_threads(1)
    train, train_labels, train_groups = dataset(args.train)
    test, labels, test_groups = dataset(args.test)
    if train_groups & test_groups:
        raise ValueError("Calibration and evaluation recording IDs overlap")
    reporter = {"frames": len(labels), "train_recordings": len(train_groups), "test_recordings": len(test_groups),
                "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                "test_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
                "compiler": subprocess.check_output([COMPILER, "--version"], text=True).splitlines()[0],
                "torch": str(torch.__version__), "calibration_per_class": 32, "models": {}}
    for arch in args.architectures:
        source = load_session(args.models / (arch + ".pth"), allow_inventory=False)
        if source.spec.architecture != arch:
            raise ValueError(f"Expected {arch} template")
        classes = source.spec.dimensions["num_classes"]
        if min(labels.min(), train_labels.min()) < 0 or max(labels.max(), train_labels.max()) >= classes:
            raise ValueError("Label outside model output range")
        groups = [np.flatnonzero(train_labels == class_id) for class_id in range(classes)]
        if min(map(len, groups)) < 32:
            raise ValueError("Calibration needs 32 training inputs for each class")
        indices = np.concatenate([group[np.linspace(0, len(group) - 1, 32, dtype=int)] for group in groups])
        frames = layout(test, source.spec)
        original = state_digest(source)
        policy = "maxabs" if arch == "lstm" else "mse"
        candidates = []
        reporter["models"][arch] = {"source_checkpoint_sha256": source.sha256, "source_state_sha256": original,
                                    "weight_quantization": policy, "cases": candidates}
        reference = {}
        methods = [method for method in args.methods if arch == "cnn" or method not in ("reconstruction", "svd")]
        cases = [("original", 0.0)] + [(method, ratio) for method in methods for ratio in (0.25, 0.50)]
        with tempfile.TemporaryDirectory(prefix="studio-template-", dir=args.work_parent) as temporary:
            root = Path(temporary).resolve()
            calibration = root / "train.npy"
            np.save(calibration, layout(train[indices], source.spec))
            for method, ratio in cases:
                student = source
                if method != "original":
                    student, _ = prune_session(source, ratio, method, data_path=calibration, max_samples=len(indices))
                with tempfile.TemporaryDirectory(dir=root) as work:
                    row = replay(student, policy, frames, labels, reference, Path(work))
                if state_digest(source) != original:
                    raise ValueError("Compression mutated the original model")
                candidates.append({"method": method, "requested_fraction": ratio, **row})
                print(f"{arch} {method} {ratio:.2f}: FP32 {row['fp32']['correct']}, INT8 {row['int8']['correct']}"
                      f" / {len(labels)}", flush=True)
    return reporter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "train", "test", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--architectures", nargs="+", choices=("cnn", "rnn", "lstm"), default=("cnn", "rnn", "lstm"))
    parser.add_argument("--work-parent", type=Path, help="Existing directory for temporary exports and C builds")
    args = parser.parse_args()
    if not COMPILER or args.output.exists():
        parser.error("Provide gcc on PATH and a new output filename")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
