"""Train a small CNN on the offline sklearn digits and verify both exported C entry points."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from test_model_converter import ExportedModel
from model_converter import convert_checkpoint, save_graph_checkpoint
from model_converter.loaders import load_checkpoint
from model_converter.schema import parse_spec


def _verify_f407(work, checkpoint, frames, scores, vitis, compiler):
    qemu_tools = Path(__file__).resolve().parents[1] / "qemu"
    sys.path.insert(0, str(qemu_tools))
    from m_targets import run_target
    from model_cases import verify_output, write_inputs

    package = work / "f407-model"
    manifest = convert_checkpoint(checkpoint, package, precision="both", input_scale=1/16,
                                  runtime_target="stm32f407-no-dsp")
    write_inputs(package, frames.reshape(len(frames), -1))
    guest = run_target("f407-no-dsp", work / "guest", package, qemu_tools / "guest_model.c",
                       vitis=vitis, compiler=compiler)
    comparison = verify_output(package, guest["stdout"], expected_backend=1, expected=scores)
    return {"machine": guest["machine"], "cpu": guest["cpu"], "qemu": guest["qemu_version"],
            "compiler": guest["compiler_version"], "target_flags": manifest["bundled_runtime"]["arm_gcc_target_flags"],
            "input_shape": manifest["dimensions"]["input_shape"], "input_scale": 1/16, "zero_point": 0,
            "input_bytes_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
            "combined_parameter_bytes": manifest["parameter_bytes"], "scores_vs_pc_c": comparison,
            "linked_elf_audit": guest["elf_audit"]}


def verify(vitis=None, compiler=None, work_parent=None, save_graph=None):
    seed, epochs = 731, 30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    digits = load_digits()
    codes = digits.images[:, None].astype(np.uint8)
    x = torch.from_numpy(codes).float() / 16
    y = torch.from_numpy(digits.target.astype(np.int64))
    train, test = train_test_split(np.arange(len(y)), stratify=digits.target,
                                   random_state=seed, test_size=0.2)
    net = nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(256, 10))
    optimizer = torch.optim.Adam(net.parameters(), lr=.003)
    training = torch.from_numpy(train)
    for _ in range(epochs):
        for batch in training[torch.randperm(len(train))].split(64):
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(x[batch]), y[batch]).backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        expected = net(x[test]).numpy()
    with tempfile.TemporaryDirectory(prefix="ai4c-image-digits-", dir=work_parent) as tmp:
        path = Path(tmp)
        checkpoint = save_graph_checkpoint(net, x[train[:1]], path / "digits.pth")
        state, metadata, _ = load_checkpoint(checkpoint)
        spec = parse_spec(state, metadata)
        measures, scores = {}, {}
        for precision in ("fp32", "int8"):
            package = path / precision
            manifest = convert_checkpoint(checkpoint, package, precision=precision, input_scale=1/16)
            native = ExportedModel(package, spec, precision=precision)
            try:
                if precision == "fp32":
                    actual = np.stack([native.run(x[i].numpy(), "run_fp32") for i in test])
                    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=1e-5)
                else:
                    actual = np.stack([native.run(codes[i], "run_int8") for i in test])
                    floats = np.stack([native.run(x[i].numpy(), "run_quantized") for i in test])
                    np.testing.assert_array_equal(actual, floats)
                scores[precision] = actual.view(np.uint32)
                measures[precision] = {
                    "correct": int(np.sum(actual.argmax(1) == digits.target[test])),
                    "changed_top1_vs_torch": int(np.sum(actual.argmax(1) != expected.argmax(1))),
                    "max_abs_logit_error": float(np.max(abs(actual - expected))),
                    "logit_rmse": float(np.sqrt(np.mean((actual - expected).astype(np.float64) ** 2))),
                    "parameter_bytes": manifest["parameter_bytes"],
                    "workspace_bytes": native.library.ai_model_workspace_size(),
                }
            finally:
                native.close()
        guest = _verify_f407(path, checkpoint, codes[test], scores, vitis, compiler) if vitis else None
        if save_graph is not None:
            save_graph.parent.mkdir(parents=True, exist_ok=True)
            with save_graph.open("xb") as destination:
                destination.write(checkpoint.read_bytes())
    result = {"dataset": "sklearn.datasets.load_digits", "seed": seed, "epochs": epochs,
            "torch": str(torch.__version__), "sklearn": sklearn.__version__, "train": len(train),
            "test": len(test), "test_indices_sha256": hashlib.sha256(test.astype("<i4").tobytes()).hexdigest(),
            "parameters": sum(p.numel() for p in net.parameters()),
            "torch_correct": int(np.sum(expected.argmax(1) == digits.target[test])), "c": measures}
    if guest is not None:
        result["f407"] = guest
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new JSON result file")
    parser.add_argument("--save-graph", type=Path, help="Keep the verified checkpoint for use in Studio")
    parser.add_argument("--vitis", type=Path, help="also run all 360 held-out images on Vitis F407 QEMU")
    parser.add_argument("--m-compiler", type=Path, help="Cortex-M GCC with Thumb soft-float libraries")
    parser.add_argument("--work-parent", type=Path, help="existing parent for temporary weights and firmware")
    args = parser.parse_args()
    if args.vitis and not args.vitis.is_dir():
        parser.error("--vitis requires a Vitis installation directory")
    if args.m_compiler and not args.vitis:
        parser.error("--m-compiler requires --vitis")
    result = json.dumps(verify(args.vitis, args.m_compiler, args.work_parent, args.save_graph), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
