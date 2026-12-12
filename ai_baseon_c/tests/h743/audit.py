"""Check raw H743 captures against exported C and independent FP32 references."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def _record(path: Path, data: dict) -> None:
    """Keep the first report intact and check it on every replay."""
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError(f"Recomputed results differ from {path}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _measure(row, folder, words, count):
    references = folder / row["name"] / "reference.npz"
    modes = ["fp32"] if row["precision"] == "fp32" else ["fp32", "quantized"]
    size = row["size"]
    report = {"shape": row["shape"], "outputs": size, "workspace": int(words[1]),
              "parameter_bytes": row["parameter_bytes"]}
    if not row["workspace"] <= report["workspace"] <= row["workspace"] + 3:
        raise ValueError("Inconsistent workspace size")
    index = 2
    with np.load(references, allow_pickle=False) as refs:
        for name in modes:
            ticks = words[index:index + count]
            if ticks.size != count or np.min(ticks) == 0:
                raise ValueError("DWT counts missing")
            index += count
            values = words[index:index + size].view("<f4")
            index += size
            expected = refs[name]
            if not np.all(np.isfinite(values)) or not np.all(np.isfinite(expected)):
                raise ValueError("Nonfinite output")
            np.testing.assert_allclose(values, expected, rtol=2e-5, atol=2e-5,
                                       err_msg=row["name"] + "/" + name)
            if name == "fp32":
                np.testing.assert_allclose(values, refs["torch"], rtol=1e-4, atol=2e-4)
            result = {
                "p50": float(np.median(ticks)), "p95": float(np.percentile(ticks, 95)),
                "min": int(ticks.min()), "max": int(ticks.max()),
                "exact": int((values.view("<u4") == expected.view("<u4")).sum()),
                "max_abs_host": float(abs(values - expected).max()),
                "mean_abs_pytorch": float(abs(values - refs["torch"]).mean()),
            }
            if row["name"].startswith("mv3_full"):
                result["top5"] = np.argsort(-values)[:5].tolist()
            report[name] = result
    return report, index


def main() -> None:
    """Validate every part, rejecting an incomplete or stale result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for path in sorted(args.out.glob("*/models.json")):
        meta = json.loads(path.read_bytes())
        part = path.parent
        if hashlib.sha256((part / "models.elf").read_bytes()).hexdigest() != meta["elf_sha256"]:
            raise ValueError("Unexpected ELF digest")
        words = np.fromfile(part / "capture.bin", dtype="<u4")
        if (words.size != meta["words"] or words[:4].tolist() !=
                [0x45444745, 0x444F4E45, words.size, meta["suite_id"]]):
            raise ValueError("Capture does not match the suite")
        if (int(words[4]) & 0x38 != 0x18 or int(words[6]) & 0x30000 != 0x30000
                or int(words[7]) & 0xffff != 0x02bf or int(words[8]) != 0x474f2121):
            raise ValueError("Unexpected clock, cache or boot status")
        if meta["edge"]:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f446"))
            import check_models

            report = check_models.audit_capture(path, part / "capture.bin")
            if results.keys() & report["cases"].keys():
                raise ValueError("Duplicate case across captures")
            _record(part / "audited.json", report)
            results.update(report["cases"])
            continue
        index = 9
        for i, row in enumerate(meta["cases"]):
            if words[index] != i or row["name"] in results:
                raise ValueError("Invalid case ordering")
            result, used = _measure(row, args.exports, words[index:], meta["repetitions"])
            results[row["name"]] = result
            index += used
            print(row["name"], *(result[m]["p50"] for m in ("fp32", "quantized") if m in result))
        if index != words.size:
            raise ValueError("Unexpected trailing data")
    if not results:
        parser.error("No cases")
    _record(args.out / "summary.json", results)


if __name__ == "__main__":
    main()
