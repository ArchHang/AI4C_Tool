"""Run converter exports on Vitis QEMU and compare every guest score to the host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_identity(package):
    reference = json.loads((package / "expected.json").read_text(encoding="utf-8"))
    files = ("model.c", "model.h", "manifest.json", "case_inputs.h", "expected.json")
    return {"sha256": {name: digest(package / name) for name in files},
            "max_abs_oracle_error": reference["max_abs_oracle_error"],
            "input_sha256": reference["input_sha256"]}


def check_package(target, runner, work, package, vitis, timeout, **options):
    from model_cases import verify_output

    record = {"case": package.name}
    try:
        build = runner(target, work, package, HERE / "guest_model.c",
                       vitis=vitis, timeout=timeout, **options)
        record.update(build)
        record["comparison"] = verify_output(package, build["stdout"], build["expected_backend"])
        record["passed"] = True
    except Exception as error:
        record.update(passed=False, error=f"{type(error).__name__}: {error}")
    print(f"{target} / {package.name}: " +
          ("passed" if record["passed"] else record["error"]), flush=True)
    return record


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    import arm_targets
    import mb_targets
    import m_targets

    runners = {name: arm_targets.run_target for name in arm_targets.TARGETS}
    m_names = tuple(m_targets.TARGETS)
    runners.update(dict.fromkeys(m_names, m_targets.run_target))
    runners.update(dict.fromkeys(mb_targets.TARGETS, mb_targets.run_target))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vitis", type=Path, default=os.environ.get("XILINX_VITIS"),
                        help="Vitis 2022.2 installation root (or set XILINX_VITIS)")
    parser.add_argument("--host-cc", default="gcc", help="native GCC executable")
    parser.add_argument("--m-compiler", type=Path, help="optional Cortex-M arm-none-eabi-gcc")
    parser.add_argument("--targets", choices=list(runners), nargs="+", default=list(runners))
    parser.add_argument("--jobs", type=int, default=2, help="maximum concurrent guest builds")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per build or guest run")
    parser.add_argument("--work-parent", type=Path, help="parent of the temporary build directory")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file for the evidence")
    args = parser.parse_args()
    if not args.vitis or not args.vitis.is_dir():
        parser.error("supply the Vitis installation with --vitis or XILINX_VITIS")
    host_cc = shutil.which(args.host_cc)
    if host_cc is None:
        parser.error(f"native compiler not found: {args.host_cc}")
    if args.output.exists() or args.jobs < 1 or args.timeout < 1:
        parser.error("--output must be new; --jobs and --timeout must be positive")
    if args.work_parent:
        args.work_parent.mkdir(parents=True, exist_ok=True)

    from model_cases import prepare_cases
    targets = list(dict.fromkeys(args.targets))
    profile = {name: "stm32f407-no-dsp" if name == "f407-no-dsp" else "auto" for name in targets}
    report = {"schema": 1, "passed": False, "packages": {}, "targets": {}}
    try:
        with tempfile.TemporaryDirectory(prefix="ai4c-qemu-", dir=args.work_parent) as tmp:
            work = Path(tmp).resolve()
            packages = {}
            for policy in dict.fromkeys(profile.values()):
                packages[policy] = list(prepare_cases(work / policy, host_cc, policy))
                if not packages[policy]:
                    raise ValueError(f"No model packages for {policy}")
                report["packages"][policy] = {p.name: package_identity(p) for p in packages[policy]}
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                runs = []
                for name in targets:
                    extra = {"compiler": args.m_compiler} if args.m_compiler and name in m_names else {}
                    report["targets"][name] = []
                    for package in packages[profile[name]]:
                        future = pool.submit(check_package, name, runners[name],
                                             work / "build" / name / package.name, package,
                                             args.vitis, args.timeout, **extra)
                        runs.append((name, future))
                for name, future in runs:
                    report["targets"][name].append(future.result())
        report["passed"] = all(row["passed"] for rows in report["targets"].values() for row in rows)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        print(report["error"], file=sys.stderr, flush=True)
    write_report(args.output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
