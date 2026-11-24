"""Measure Model Studio's compression support on trained digit readers and a sequence regressor."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from verify_sequence_compatibility import ExportedModel, _errors, _filter_target, filter_test_inputs, trained_filter
from model_converter import ConversionError, save_graph_checkpoint
from model_studio.analysis import load_session
from model_studio.compression import prune_session
from model_studio.services import export_session, state_digest


METHODS = ("structured", "unstructured", "fpgm", "taylor", "svd", "reconstruction", "distillation")
EXPORTS = (("fp32", "fp32", "maxabs"), ("maxabs", "int8", "maxabs"), ("mse", "int8", "mse"))


def check_candidate_support(session):
    """Distinguish the graph capability gate from a missing calibration set or shape error."""
    before = state_digest(session)
    refusals = {}
    for method in METHODS:
        for amount in (.25, .50):
            try:
                prune_session(session, amount, method)
            except ConversionError as error:
                if "do not support operator graphs" not in str(error):
                    raise AssertionError(f"{method} at {amount:g} failed for another reason: {error}") from error
                refusals[method] = str(error)
            else:
                raise AssertionError(f"{method} now accepts this graph; evaluate the emitted candidate on the holdout")
    if state_digest(session) != before or session.changes:
        raise AssertionError("Rejected pruning modified the baseline session")
    return {"requested_fractions": [.25, .50], "methods_rejected": list(refusals),
            "diagnostics": sorted(set(refusals.values())), "baseline_unchanged": True}


def studio_runs(session, codes, scale, zero, work):
    """Use each public Studio export and the same compiled floating/byte ABI as a caller would."""
    if (codes.dtype != np.uint8 or codes.ndim < 2 or not len(codes)
            or np.prod(codes.shape[1:]) != session.spec.dimensions["input_elements"]):
        raise ValueError("Expected uint8 frames of the model's fixed input size")
    values = (codes.astype(np.float32) - np.float32(zero)) * np.float32(scale)
    for tag, precision, scaling in EXPORTS:
        dest = work / tag
        package = export_session(session, dest, precision=precision, input_scale=scale,
                                 input_zero_point=zero, weight_scaling=scaling, runtime_target="portable")
        manifest, summary = package["manifest"], package["analysis"]["summary"]
        binary = ExportedModel(dest, session.spec, precision, extra_flags=("-std=c11", "-fno-fast-math"))
        try:
            if tag == "fp32":
                scores = np.stack([binary.run(x, "run_fp32") for x in values])
            else:
                scores = np.stack([binary.run(x, "run_int8") for x in codes])
                decoded = np.stack([binary.run(x, "run_quantized") for x in values])
                np.testing.assert_array_equal(scores.view(np.uint32), decoded.view(np.uint32))
            if not np.isfinite(scores).all():
                raise AssertionError("Nonfinite C output")
            size = {"parameter_array_bytes": manifest["parameter_bytes"],
                    "workspace_bytes": binary.library.ai_model_workspace_size(),
                    "macs": summary["macs"], "parameters": int(summary["total_parameters"])}
            if size["parameter_array_bytes"] != summary["deployed_parameter_bytes"]:
                raise AssertionError("Manifest and Studio inventory disagree on parameter bytes")
            if tag == "mse":
                errors = manifest["weight_quantization_error"].values()
                if any(e["mse"] > e["maxabs_baseline_mse"] for e in errors):
                    raise AssertionError("MSE search increased weight reconstruction error")
                size["improved_weight_rows"] = sum(e["improved_rows"] for e in errors)
        finally:
            binary.close()
        yield tag, scores, size


def classification(scores, reference, labels, indices):
    top = scores.argmax(1)
    original = reference.argmax(1)
    changes = np.flatnonzero(top != original)
    correct, was_correct = top == labels, original == labels
    return {**_errors(scores, reference), "correct": int(correct.sum()),
            "accuracy": float(correct.mean()), "delta_pp_vs_fp32": float(100 * (correct.mean() - was_correct.mean())),
            "gains": int(np.sum(correct & ~was_correct)), "losses": int(np.sum(~correct & was_correct)),
            "changed": [{"dataset_index": int(indices[i]), "expected": int(labels[i]),
                         "fp32": int(original[i]), "current": int(top[i])} for i in changes],
            "class_support": np.bincount(labels, minlength=10).tolist(),
            "class_correct": np.bincount(labels[correct], minlength=10).tolist()}


def digit_results(cnn, replay_dir, work):
    dataset = load_digits()
    _, expected_indices = train_test_split(np.arange(len(dataset.target)), test_size=.2, random_state=731,
                                           stratify=dataset.target)
    with np.load(replay_dir / "digits.npz", allow_pickle=False) as data:
        codes, labels, indices = (data[k] for k in ("codes", "labels", "indices"))
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(codes, dataset.images[indices].reshape(len(indices), -1))
        np.testing.assert_array_equal(labels, dataset.target[indices])
        result = {"dataset": "sklearn.datasets.load_digits", "held_out": len(labels), "split_seed": 731,
                  "input_sha256": hashlib.sha256(codes.tobytes()).hexdigest(), "models": {}}
        for kind, path, scale, zero in (("cnn", cnn, 1/16, 0), ("rnn", replay_dir / "rnn.pth", 1/8, 8),
                                        ("lstm", replay_dir / "lstm.pth", 1/8, 8)):
            session = load_session(path, allow_inventory=False)
            row = {"schema": session.spec.schema, "source_sha256": session.sha256, "input_scale": scale,
                   "input_zero_point": zero, "pruning": check_candidate_support(session), "exports": {}}
            for tag, scores, size in studio_runs(session, codes, scale, zero, work / kind):
                if tag == "fp32":
                    baseline = scores
                    if kind != "cnn":
                        np.testing.assert_allclose(baseline, data[kind + "_torch"], rtol=2e-5, atol=4e-5)
                row["exports"][tag] = {**size, **classification(scores, baseline, labels, indices)}
            result["models"][kind] = row
    return result


def filter_results(work):
    model = trained_filter()
    result = {}
    with torch.no_grad():
        for steps, codes, x in filter_test_inputs():
            checkpoint = save_graph_checkpoint(model, x[:1], work / f"filter_{steps}.pth")
            session = load_session(checkpoint, allow_inventory=False)
            eager = np.stack([model(item[None]).numpy().ravel() for item in x])
            target = _filter_target(x).numpy().reshape(len(x), -1)
            row = {"frames": len(x), "steps": steps, "outputs": target.size,
                   "state_sha256": state_digest(session), "input_sha256": hashlib.sha256(codes.tobytes()).hexdigest(),
                   "pruning": check_candidate_support(session), "exports": {}}
            for tag, scores, size in studio_runs(session, codes, 1/128, 128, work / f"filter_{steps}"):
                if tag == "fp32":
                    np.testing.assert_allclose(scores, eager, rtol=2e-5, atol=3e-6)
                    baseline = scores
                row["exports"][tag] = {**size, "vs_fp32_c": _errors(scores, baseline),
                                        "vs_filter_target": _errors(scores, target)}
            result[steps] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, required=True, help="Checkpoint from verify_image_digits.py --save-graph")
    parser.add_argument("--replay", type=Path, required=True,
                        help="Directory from verify_sequence_compatibility.py --save-replay")
    parser.add_argument("--output", type=Path, required=True, help="New JSON path for measurements")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="ai4c-studio-compression-") as temp:
        work = Path(temp).resolve()
        result = {"torch": str(torch.__version__), "numpy": np.__version__,
                  "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                  "digits": digit_results(args.cnn, args.replay, work), "causal_filter": filter_results(work)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
