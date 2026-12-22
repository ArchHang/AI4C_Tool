"""Cross-check existing Arm operator fixtures on FS01 without semihosting."""

import argparse
import json
from pathlib import Path
import sys

from build import HERE, QEMU, link_image

sys.path.insert(0, str(QEMU))
from check_arm_kernels import CASES, entry_flags, prepare
from model_cases import _read_transcript, prepare_cases

LIB_CASES = ("cnn_dynamic", "cnn_static", "rnn_1", "rnn_2", "lstm_1", "lstm_2")


def build_library(work, relink):
    """Also link the separate runtime sources copied by the public CLI."""
    root = work / "library"
    if not relink:
        import torch

        torch.manual_seed(5831)
        prepare_cases(root)
    for case in LIB_CASES:
        package = root / case
        runtime = package / "runtime"
        manifest = json.loads((package / "manifest.json").read_text(encoding="utf8"))
        sources = [HERE / "start.S", HERE / "transcript.c", QEMU / "guest_model.c", package / "model.c"]
        sources.extend(runtime / name for name in manifest["bundled_runtime"]["sources"])
        link_image(work / "bin" / ("case_lib_" + case), ["-I", package, "-I", runtime], sources)


def build(work, cases, relink):
    root = work / "operators"
    root.mkdir(exist_ok=True)
    for case in cases:
        tag = "case_" + case.replace("-", "_")
        if relink:
            package = root / f"{case}-auto/bundle"
        else:
            package, expected = prepare(root, case, "auto")
            (package / "expected.json").write_text(json.dumps(expected), encoding="utf8")
        sources = [HERE / "start.S", HERE / "transcript.c", QEMU / "guest_model.c", package / "model.c"]
        link_image(work / "bin" / tag, ["-I", package, *entry_flags(case)], sources)


def verify(work, run, cases, library):
    import numpy as np
    from run_board import check

    check(run)
    for case in cases:
        package = work / "library" / case if library else work / "operators" / f"{case}-auto/bundle"
        expected = json.loads((package / "expected.json").read_text(encoding="utf8"))
        tag = ("case_lib_" if library else "case_") + case.replace("-", "_")
        first = None
        for core in (0, 1):
            raw = (run / f"{tag}_c{core}_m1.raw").read_bytes()
            result = _read_transcript(package, raw[256:].rstrip(b"\0").decode("ascii"))
            if result["backend"] != (3 if library else 1):
                raise ValueError("unexpected runtime backend: " + case)
            if first is not None and result != first:
                raise ValueError("core mismatch: " + case)
            first = result
        for name in ("workspace_bytes", "workspace_alignment"):
            if first[name] != expected[name]:
                raise ValueError("workspace mismatch: " + case)
        ref = np.array([expected[k] for k in ("fp32", "int8")], dtype=np.uint32).view(np.float32)
        got = np.array([first[k] for k in ("fp32", "int8")], dtype=np.uint32).view(np.float32)
        if not np.isfinite(got).all() or not np.isfinite(ref).all():
            raise ValueError("nonfinite value: " + case)
        bits = np.count_nonzero(got.view(np.uint32) != ref.view(np.uint32))
        print(case, np.max(np.abs(got - ref)), bits, got.size)
        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(got.argmax(-1), ref.argmax(-1))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--verify", type=Path, help="check an existing run offline")
    cli.add_argument("--relink", action="store_true", help="reuse existing C bundles")
    cli.add_argument("--library", action="store_true", help="six bundled C runtime packages")
    cli.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = cli.parse_args()
    if args.verify:
        verify(args.work, args.verify, LIB_CASES if args.library else args.cases, args.library)
    elif args.library:
        build_library(args.work.resolve(), args.relink)
    else:
        build(args.work.resolve(), args.cases, args.relink)


if __name__ == "__main__":
    main()
