"""Cross-compile an exported PyTorch graph and compare its guest scores to native C."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import arm_targets
import mb_targets
import m_targets
from model_cases import _read_transcript, host_reference, write_inputs
from model_converter import convert_checkpoint
from run_matrix import write_report


HERE = Path(__file__).resolve().parent
TARGETS = {key: module for module in (m_targets, arm_targets, mb_targets) for key in module.TARGETS}
ATOL, RTOL = 3e-5, 2e-5


def samples(path, per_class):
    """Inputs are byte tensors in the model's contiguous order. Axis zero enumerates frames."""
    with np.load(path, allow_pickle=False) as data:
        codes = data["codes"]
        if codes.ndim < 2 or not codes.size or codes.dtype != np.uint8:
            raise ValueError("codes must be a nonempty uint8 array with a leading sample dimension")
        labels = data["labels"] if "labels" in data else None
        if labels is not None and (labels.shape != (len(codes),) or labels.dtype.kind not in "iu"):
            raise ValueError("labels must have one integer per sample")
        index = np.arange(len(codes))
        if per_class is not None:
            if labels is None or per_class < 1:
                raise ValueError("--per-class needs integer labels and a positive count")
            index = np.sort(np.concatenate([index[labels == label][:per_class] for label in np.unique(labels)]))
        return codes.reshape(len(codes), -1)[index], None if labels is None else labels[index], index


def compare(observed, host, labels):
    result = {}
    for mode in ("fp32", "int8"):
        bits = np.array(observed[mode], np.uint32)
        reference = np.array(host[mode], np.uint32)
        actual, expected = bits.view(np.float32), reference.view(np.float32)
        if actual.shape != expected.shape or not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            raise ValueError(f"{mode}: non-finite output or incorrect shape")
        errors = np.abs(actual.astype(np.float64) - expected)
        matches = errors <= ATOL + RTOL * np.abs(expected.astype(np.float64))
        row, channel = np.unravel_index(np.argmax(errors), errors.shape)
        record = {"scores": int(bits.size), "bit_exact": int(np.sum(bits == reference)),
                  "outside_tolerance": int(np.sum(~matches)), "max_abs_error": float(errors[row, channel]),
                  "worst_replay_row": int(row), "output_element": int(channel),
                  "rows_outside_tolerance": np.flatnonzero(~matches.all(axis=1)).tolist()}
        if labels is not None:
            if labels.min() < 0 or labels.max() >= actual.shape[1]:
                raise ValueError("label outside model output range")
            predictions = actual.argmax(axis=1)
            record.update(top1_changes=int(np.sum(predictions != expected.argmax(axis=1))),
                          correct=int(np.sum(predictions == labels)))
        result[mode] = record
    return result


def replay(args, work):
    frames, labels, index = samples(args.inputs, args.per_class)
    names = list(dict.fromkeys(args.targets))
    profiles = {name: "stm32f407-no-dsp" if name == "f407-no-dsp" else "portable" for name in names}
    extra_cflags = ["-DAI_MODEL_PORTABLE_RNN_TANH=1"] if args.portable_rnn_tanh else []
    report = {"graph_sha256": hashlib.sha256(args.graph.read_bytes()).hexdigest(),
              "input_sha256": hashlib.sha256(frames.tobytes()).hexdigest(), "rows_in_input": index.tolist(),
              "frames": len(frames), "atol": ATOL, "rtol": RTOL, "input_scale": args.input_scale,
              "zero_point": args.zero_point, "extra_cflags": extra_cflags, "targets": {}}
    bundles = {}
    for profile in dict.fromkeys(profiles.values()):
        path = work / profile
        manifest = convert_checkpoint(args.graph, path, architecture="graph", precision="both",
                                      input_zero_point=args.zero_point, input_scale=args.input_scale,
                                      runtime_target=profile)
        write_inputs(path, frames)
        host = host_reference(path, args.host_cc, extra_cflags=extra_cflags)
        bundles[profile] = path, host
        report.update(input_shape=manifest["dimensions"]["input_shape"], output_shape=manifest["dimensions"]["output_shape"],
                      parameter_bytes_both=manifest["parameter_bytes"])

    def run(name):
        path, host = bundles[profiles[name]]
        options = {"compiler": args.m_compiler} if name in m_targets.TARGETS else {}
        try:
            build = TARGETS[name].run_target(name, work / name, path, HERE / "guest_model.c",
                                             vitis=args.vitis, timeout=args.timeout, extra_cflags=extra_cflags, **options)
            observed = _read_transcript(path, build["stdout"])
            if observed["backend"] != 1 or observed["workspace_bytes"] != host["workspace_bytes"]:
                raise ValueError("Unexpected scalar graph declaration or target workspace size")
            results = compare(observed, host, labels)
            info = {k: v for k, v in build.items() if k not in ("stdout", "expected_backend")}
            info.update(results=results, workspace_bytes=observed["workspace_bytes"],
                        passed=all(not r["outside_tolerance"] and not r.get("top1_changes") for r in results.values()))
        except (RuntimeError, OSError, ValueError) as error:
            info = {"passed": False, "error": str(error)}
        print(f"{name}: {'passed' if info['passed'] else 'failed'}", flush=True)
        return info

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        report["targets"] = dict(zip(names, pool.map(run, names)))
    report["passed"] = all(result["passed"] for result in report["targets"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="trained torch_graph_v1 checkpoint")
    parser.add_argument("inputs", type=Path, help="NPZ containing uint8 codes and optional class labels")
    parser.add_argument("--input-scale", type=float, required=True)
    parser.add_argument("--zero-point", type=int, default=0)
    parser.add_argument("--per-class", type=int, help="take the first N samples of each class, in input order")
    parser.add_argument("--portable-rnn-tanh", action="store_true",
                        help="Compile the same portable RNN tanh implementation on host and guests")
    parser.add_argument("--vitis", type=Path, default=os.environ.get("XILINX_VITIS"))
    parser.add_argument("--m-compiler", type=Path, help="ARM GCC with M-profile libraries")
    parser.add_argument("--host-cc", default="gcc")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=list(TARGETS))
    parser.add_argument("--work-parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.vitis or not args.vitis.is_dir() or args.jobs < 1 or args.timeout < 1 or args.output.exists():
        parser.error("Supply the Vitis directory, positive jobs/timeout and a new report path")
    if args.work_parent:
        args.work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work_parent, prefix="graph-replay-") as tmp:
        report = replay(args, Path(tmp).resolve())
    write_report(args.output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
