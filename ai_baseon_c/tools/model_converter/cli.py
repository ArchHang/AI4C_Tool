"""Command-line adapter for the file-based export and read-only planning APIs."""

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import arm_profiles
from ai4c_version import VERSION
from library_sources import RISCV_TARGETS, RUNTIME_TARGETS

from .api import PLAN_FORMAT, convert_checkpoint, plan_checkpoint
from .deployment import DeploymentOptions
from .device import DEVICE_FIELDS, take_device
from .optimization import DEFAULT_GOAL, GOALS
from .planning import PEAK_POLICIES, RECURRENT_POLICIES
from .quantization import WEIGHT_SCALINGS
from .schema import ConversionError


class _PlanParser(argparse.ArgumentParser):
    """Keep machine-mode option errors on the same structured output channel."""

    def error(self, message):
        raise ConversionError(message)


def _inspect(args: argparse.Namespace) -> int:
    if args.io_contract is not None:
        raise ConversionError("--io-contract requires --output-dir")
    checks = (args.verify_data, args.verify_max_abs, args.verify_min_accuracy)
    if args.verify_protect or any(x is not None for x in checks):
        raise ConversionError("Host verification requires --output-dir")
    if (args.protect_decisions or args.profile_candidates or args.device_profile
            or args.calibration_data is not None or args.calibration_samples != 256
            or args.calibration_protected_classes is not None or args.static_head_profile is not None):
        raise ConversionError("Omit calibration files, samples and class overrides for --plan. "
                              "Use --activation-policy static or --calibration-method match without data.")
    options = DeploymentOptions(**{f.name: getattr(args, f.name) for f in fields(DeploymentOptions)})
    report = plan_checkpoint(
        args.checkpoint, architecture=args.architecture, input_length=args.input_length,
        seq_length=args.seq_length, trusted_module=args.trusted_module, options=options,
    )
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))
    return 0 if report["fits_budget"] else 3


def _parser(planning: bool) -> argparse.ArgumentParser:
    parser_class = _PlanParser if planning else argparse.ArgumentParser
    parser = parser_class(description="Inspect or convert a PyTorch checkpoint to heap-free C",
                          epilog="Prefix the model path with --save-project, --compare or --diagnose. "
                                 "Replay with --project project.ai4c --output-dir NEW_FOLDER. "
                                 "Try --demo image --output-dir NEW_FOLDER or --demo sensor --output-dir NEW_FOLDER. "
                                 "For signed prequantized models see --lite-int8 --help. "
                                 "For integer scheduling see --joint --help or --schedule --help.",
                          allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-data", type=Path,
                        help="Compile fresh C with host GCC and replay .npy/.npz/manifest.csv before publishing")
    parser.add_argument("--verify-max-abs", type=float,
                        help="Reject max error above this limit vs reference or FP32 C")
    parser.add_argument("--verify-min-accuracy", type=float,
                        help="Require labelled classification accuracy in [0,1]")
    parser.add_argument("--verify-protect", action="append", type=int,
                        help="Reject a recall loss for this labelled class index (repeatable)")
    action.add_argument("--plan", action="store_true",
                        help="Print a JSON deployment plan without generating files or calibrating")
    parser.add_argument("--architecture", choices=("auto", "graph", "cnn", "rnn", "lstm"), default="auto",
                        help="Detect the model automatically (default), or require a specific weight layout. "
                             "Use rnn to confirm tanh for a matching state_dict that omits the activation.")
    parser.add_argument("--precision", choices=("int8", "int16", "fp32", "both"), default="int8",
                        help="int16: W16A16 operator graph with int64 sums. both: FP32 and INT8.")
    parser.add_argument("--mixed-activations", action="store_true",
                        help="Use INT16 for eligible standalone spatial SiLU in dynamic INT8 "
                             "graphs. No calibration. Adds a shared table when used.")
    depthwise = parser.add_mutually_exclusive_group()
    depthwise.add_argument("--depthwise-per-channel", action="store_true", default=None,
                           help="Use separate input scales for depthwise convolutions (default).")
    depthwise.add_argument("--depthwise-per-tensor", dest="depthwise_per_channel",
                           action="store_false", default=None,
                           help="Share one activation scale. Verify accuracy before deployment.")
    depthwise.add_argument("--fp32-depthwise", action="store_true",
                           help="Keep depthwise convolutions in FP32 in the quantized operator graph.")
    parser.add_argument("--prefix", default="ai_model")
    parser.add_argument("--input-length", type=int, help="CNN input width; cnn_voice_v1 defaults to 2048")
    parser.add_argument("--seq-length", type=int, help="Fixed recurrent sequence length; required without metadata")
    parser.add_argument("--recurrent-block", type=int, choices=(1, 2),
                        help="Pin INT8 RNN/GRU/LSTM input projection to 1 or 2 steps (default auto)")
    parser.add_argument("--fixed-gates", action=argparse.BooleanOptionalAction,
                        help="Require the shared 516-byte integer gate table or disable it "
                             "with --no-fixed-gates. Default: automatic for INT8 graphs.")
    parser.add_argument("--recurrent-policy", choices=RECURRENT_POLICIES, default="dynamic",
                        help="INT8 RNN/GRU/LSTM feedback. dynamic rescales each step, "
                             "mixed uses INT16 codes up to width 512, bounded uses "
                             "1/127 for bounded states. Validate long sequences.")
    parser.add_argument("--input-scale", type=float, default=1 / 255)
    parser.add_argument("--input-zero-point", type=int, default=0)
    parser.add_argument("--resize-policy", choices=("auto", "compact", "off"), default="auto",
                        help="Move safe 1x1 convolutions first (auto), also read larger windows "
                             "from the original image (compact), or keep explicit resizes (off). "
                             "Auto considers compact windows when the RAM budget is tight.")
    parser.add_argument("--optimize", choices=GOALS, default=DEFAULT_GOAL,
                        help="Default balanced. speed favors integer coverage without extra MACs, "
                             "ram minimizes required RAM, flash minimizes constant arrays, "
                             "manual uses the specified settings without a search.")
    parser.add_argument("--full-range-relu", action="store_true",
                        help="Use 256 activation levels before eligible dynamic INT8 pointwise convolutions")
    parser.add_argument("--projection-fusion", action="store_true",
                        help="Fold affine chains, branches and global means in dynamic INT8. "
                             "Requires no calibration. Decisions may change. "
                             "Use --verify-data to compare against the original FP32 graph.")
    shifts = parser.add_mutually_exclusive_group()
    shifts.add_argument("--fraction-bits", type=int, metavar="BITS",
                        help="Fractional bits for the INT8 requantization multiplier and bias "
                             "(16..48). Default: derive from quantized weights. "
                             "Dynamic channels retain integer range protection.")
    shifts.add_argument("--normalize-multiplier", dest="adaptive_q28", action="store_true",
                        help="Normalize dynamic multipliers per output channel or maximize "
                             "safe static fractional precision at export.")
    shifts.add_argument("--adaptive-q28", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--q28", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--integer-rescale", dest="q28", action="store_true",
                        help="Require integer requantization between compatible INT8 operators. "
                             "Requires int8 or both. Check accuracy after export.")
    parser.add_argument("--activation-policy", choices=("dynamic", "static"), default="dynamic",
                        help="Static PTQ requires representative inputs for a feed-forward graph or CNN")
    parser.add_argument("--peak-policy", choices=PEAK_POLICIES, default="full",
                        help="Dynamic INT8 range search. Full uses this input. Certified may skip "
                             "proven redundant range work. Predict checks the current prefix "
                             "and replays the layer once on a miss. See manifest for eligible sites.")
    parser.add_argument("--calibration-data", type=Path,
                        help="Training features in .npy, .npz or feat_bin manifest.csv. "
                             "For matching, optional calibration_groups[N] identifies conditions.")
    parser.add_argument("--protect-decisions", action="store_true",
                        help="Protect correct labels and constrain changes to classification margins.")
    profiling = parser.add_mutually_exclusive_group()
    profiling.add_argument("--profile-candidates", action="store_true",
                           help="Export algebra, dynamic_fit, sensitivity or joint variants to a new timing directory.")
    profiling.add_argument("--device-profile", type=Path,
                           help="Select a measured variant using the filled device profile JSON.")
    parser.add_argument("--calibration-samples", type=int, default=256,
                        help="Maximum calibration frames (default 256); minmax reads a prefix, balanced samples across classes")
    parser.add_argument("--calibration-method", choices=(
                        "minmax", "balanced", "reconstruct", "lp3", "match",
                        "sensitivity", "dynamic_fit", "joint", "algebra"),
                        default="minmax", help="Use algebra for calibrated INT8 affine fusion. Use match for dynamic INT8 graph weight selection, "
                        "terminal Linear calibration and stream feedback fitting. Optional labels "
                        "or task_targets protect task quality on calibration data. "
                        "sensitivity also measures mixed activation "
                        "precision per matrix on recurrent graphs (GCC and 16+ samples required). "
                        "dynamic_fit optimizes INT8 weights while keeping dynamic activation ranges. "
                        "joint compares activation-aware INT8 weights, static feed-forward "
                        "or mixed recurrent candidates and optional device costs. "
                        "For static PTQ use lp3 for INT8 graph "
                        "range search, reconstruct for INT8 "
                        "operator graphs with 16+ training samples or balanced for labeled CNNs.")
    parser.add_argument("--calibration-protected-classes", type=int, nargs="+", metavar="CLASS",
                        help="Optional balanced PTQ margin protection for selected zero-based class IDs. Can increase false positives.")
    parser.add_argument("--static-head-profile", type=Path,
                        help="Optional fitted classifier JSON for the matching checkpoint and balanced static calibration")
    parser.add_argument("--weight-scaling", choices=WEIGHT_SCALINGS, default="maxabs",
                        help="Per-row scales. refine uses least squares after MSE. dc limits both "
                             "the row MSE and constant-input response error versus MaxAbs.")
    parser.add_argument("--mse-min-ratio", type=float, default=0.5,
                        help="Smallest maxabs scale multiplier searched by mse (default 0.5)")
    parser.add_argument("--mse-steps", type=int, default=101,
                        help="Number of candidate ratios including the exact maxabs baseline (default 101)")
    parser.add_argument("--cache-policy", choices=("none", "copy", "packed"), default="none",
                        help="Copy INT8 Conv weights to workspace RAM on any backend (copy), "
                             "or pre-expand supported layers for ARM DSP (packed)")
    parser.add_argument("--cache-budget-bytes", type=int, default=None,
                        help="Max total bytes of cached weights; default 4096 for copy, "
                             "unlimited for eligible packed layers. Excludes state and alignment.")
    parser.add_argument("--trusted-module", action="store_true",
                        help="Allow the CNNVoiceClassifier full module and its validated layer types")
    parser.add_argument("--bundle-runtime", action="store_true",
                        help="Copy the required C runtime into the export for a self-contained build")
    targets = ("auto", "portable", *arm_profiles.ARM_CPUS, *RISCV_TARGETS)
    parser.add_argument("--replay-profile", type=Path,
                        help="Binary record for this target and memory. Generate with --replay-probe --output-dir DIR")
    parser.add_argument("--runtime-target", choices=RUNTIME_TARGETS,
                        metavar="CPU", default="auto",
                        help="Deployment target: " + ", ".join(targets) +
                        ". Append -project to cortex-m4/m7/m33 to inherit the firmware FPU and ABI.")
    parser.add_argument("--arm-backend", choices=("dsp", "neon", "scalar"),
                        help="Select integer kernels independently of the FPU")
    parser.add_argument("--arm-fpu", choices=("none", "single", "double"),
                        help="FPU available to the firmware, subject to CPU support")
    parser.add_argument("--arm-float-abi", choices=("hard", "softfp", "soft"),
                        help="Match the firmware ABI. Both hard and softfp use the FPU.")
    parser.add_argument("--io-contract", type=Path, help="JSON describing caller-side input and output conventions")
    physical = parser.add_argument_group("Device totals in bytes, including FP32 I/O per instance")
    for key in DEVICE_FIELDS:
        kind = {"action": "store_true"} if key.startswith("reuse_") else {"type": int}
        physical.add_argument("--" + key.replace("_", "-"), default=argparse.SUPPRESS, **kind)
    parser.add_argument("--flash-budget-bytes", type=int, help="Available bytes for constant parameter arrays only")
    parser.add_argument("--usage", choices=("once", "stream"), default="once",
                        help="Streaming verification and matching require .npz with "
                             "stream_start flags and optional stream_steps per block")
    parser.add_argument("--instances", type=int, default=1)
    parser.add_argument("--ram-region", dest="ram_regions", type=int, action="append",
                        help="Usable contiguous region in bytes, repeat for independent regions")
    parser.add_argument("--ram-budget-bytes", type=int,
                        help="Total bytes for all contexts. Dynamic INT8 can recompute "
                             "selected dot products to fit this limit.")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--lite-int8"]:
        from . import lite_int8

        return lite_int8.main(argv[1:])
    if argv[:1] == ["--demo"]:
        from . import demos

        return demos.main(argv[1:])
    if argv == ["--version"]:
        print("AI4C Tool " + VERSION)
        return 0
    if argv[:1] == ["--joint"]:
        from . import joint_schedule

        return joint_schedule.main(argv[1:])
    if argv[:1] == ["--schedule"]:
        from . import compiler_schedule

        return compiler_schedule.main(argv[1:])
    action = argv.pop(0) if argv[:1] and argv[0] in (
        "--save-project", "--compare", "--diagnose", "--project") else None
    planning = "--plan" in argv
    try:
        if argv[:1] == ["--replay-probe"] and action is None:
            from . import replay_probe

            return replay_probe.main(argv[1:])
        if action == "--project":
            from .projects import replay

            parser = argparse.ArgumentParser(prog="--project", allow_abbrev=False)
            parser.add_argument("project", type=Path)
            parser.add_argument("--output-dir", type=Path, required=True)
            command = parser.parse_args(argv)
            report = replay(command.project, command.output_dir)
            print(json.dumps({k: report[k] for k in (
                "project_sha256", "tool_version", "acceptance", "resources")}))
            return 0
        if action and planning:
            raise ConversionError("This command writes a new directory. Use --output-dir.")
        args = _parser(planning).parse_args(argv)
        if (action or planning) and args.replay_profile is not None:
            from .replay_profile import load_record

            args.replay_profile = load_record(args.replay_profile)
        options = vars(args)
        args.device = take_device(options)
        backend = options.pop("arm_backend")
        try:
            args.runtime_target = arm_profiles.select_arm_target(
                args.runtime_target,
                backend={"scalar": "portable", "dsp": "arm_dsp"}.get(backend, backend),
                fpu=options.pop("arm_fpu"), abi=options.pop("arm_float_abi"),
            )
        except ValueError as error:
            raise ConversionError(str(error)) from error
        args.ram_regions = tuple(args.ram_regions or ())
        args.verify_protect = tuple(args.verify_protect or ())
        if action:
            from .workflow import run

            print(json.dumps(run(action, vars(args)), allow_nan=False))
            return 0
        if args.plan:
            return _inspect(args)
        manifest = convert_checkpoint(**{k: v for k, v in vars(args).items() if k != "plan"})
    except (ConversionError, OSError) as error:
        if planning:
            print(json.dumps({"format": PLAN_FORMAT, "ok": False, "error": str(error)}))
        else:
            print(f"conversion failed: {error}", file=sys.stderr)
            if hasattr(error, "acceptance"):
                print(json.dumps(error.acceptance), file=sys.stderr)
        return 2
    print(f"exported {manifest['schema']} ({manifest['precision']}) to {args.output_dir.absolute()}")
    if "input_graph" in manifest:
        print(f"TorchVision graph by SHA-256: {manifest['input_graph']['name']}. "
              "Use the original RGB preprocessing and class order.")
    if args.mixed_activations:
        nodes = manifest["graph_optimizations"]["int16_activation_nodes"]
        if nodes:
            print(f"Dynamic INT16 activation coding at {len(nodes)} spatial SiLU nodes. "
                  "See graph_optimizations.int16_activation_nodes in manifest.json.")
        else:
            print("No eligible spatial SiLU nodes. The INT8 schedule is unchanged.")
    if manifest.get("validation_advice") == "compare_gated_depthwise_int8":
        print("SiLU, channel gates and grouped convolution can amplify INT8 error. "
              "Check independent inputs against the source model. Consider INT16 or FP32 if needed.",
              file=sys.stderr)
    if "optimization" in manifest:
        search = manifest["optimization"]
        chosen = search["candidates"][search["selected"]]
        print(f"{search['goal']}: {len(search['candidates'])} schedules, "
              f"workspace={chosen['workspace_bytes']} bytes, integer_rescale={chosen['q28']}, "
              f"replayed MACs={chosen['replay_macs']}")
    if "integer_rescale" in manifest:
        rescale = manifest["integer_rescale"]
        shift = rescale["fraction_bits"]
        value = f"K={shift}" if shift is not None else "per-channel K"
        print(f"INT8 integer rescaling ({rescale['selection']}), {value}")
    if manifest.get("depthwise_activation") == "per_tensor":
        print("Depthwise inputs share a scale. Compare with per-channel and FP32 "
              "on representative data before deployment.", file=sys.stderr)
    if manifest.get("graph_source") == "legacy_template_from_state_dict":
        print(f"Weights match {manifest['schema']}. Verify that the training model uses these connections, "
              "or capture its forward with save_graph_checkpoint.", file=sys.stderr)
    dimensions = manifest["dimensions"]
    output_elements = dimensions.get("output_elements", dimensions["num_classes"])
    print(f"input={dimensions['input_elements']}, output={output_elements}, "
          f"parameters={manifest['parameter_bytes']} bytes")
    if "host_check" in manifest:
        check = manifest["host_check"]
        metrics = check["candidate"]
        comparison = check.get("vs_reference", check.get("vs_fp32_c"))
        evidence = manifest["acceptance"]
        summary = (f"host_check={check['status']}, n={check['samples']}, "
                   f"numerical={evidence['numerical']['status']}, task={evidence['task']['status']}")
        if "accuracy" in metrics:
            summary += f", accuracy={metrics['accuracy']:.2%}, macro recall={metrics['macro_recall']:.2%}"
        if comparison is not None:
            reference = "reference" if "vs_reference" in check else "FP32 C"
            summary += f", max_abs={comparison['max_abs']:.6g} vs {reference}"
            if "lost" in comparison:
                summary += f", lost={comparison['lost']}, recovered={comparison['recovered']}"
        print(summary + " (details in manifest.json)")
    sizes = manifest["resources"]
    if sizes["status"] != "not_checked":
        print(f"Known RAM={sizes['known_ram_bytes']} B, Flash={sizes['known_flash_bytes']} B. "
              "Firmware not linked. Peak stack not measured.")
    if "deployment_budget" in manifest:
        size = manifest["deployment_budget"]["workspace_bytes_aligned"]
        total = manifest["deployment_budget"]["ram_required_bytes"]
        print(f"workspace={size} bytes, all contexts={total} bytes (estimated). "
              "Verify code, I/O and stack separately.")
    return 0
