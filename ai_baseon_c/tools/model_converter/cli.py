"""Command-line adapter for the file-based export and read-only planning APIs."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys

from library_sources import RUNTIME_TARGETS
from .api import PLAN_FORMAT, convert_checkpoint, plan_checkpoint
from .deployment import DeploymentOptions
from .optimization import DEFAULT_GOAL, GOALS
from .planning import RECURRENT_POLICIES
from .quantization import WEIGHT_SCALINGS
from .schema import ConversionError


class _PlanParser(argparse.ArgumentParser):
    """Keep machine-mode option errors on the same structured output channel."""

    def error(self, message):
        raise ConversionError(message)


def _inspect(args: argparse.Namespace) -> int:
    checks = (args.verify_data, args.verify_max_abs, args.verify_min_accuracy)
    if args.verify_protect or any(x is not None for x in checks):
        raise ConversionError("Host verification requires --output-dir")
    if (args.calibration_data is not None or args.calibration_samples != 256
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
                          epilog="For Q28 use --joint --help (checkpoint) or --schedule --help (C package).",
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
    parser.add_argument("--fixed-gates", action="store_true",
                        help="Use one 1028-byte Q20 gate table for quantized graph RNN (tanh), GRU and LSTM")
    parser.add_argument("--recurrent-policy", choices=RECURRENT_POLICIES, default="dynamic",
                        help="INT8 graph RNN/GRU/LSTM only. Optional bounded hidden scale and/or "
                             "Q28 projection merge. Validate long streams before use.")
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
    parser.add_argument("--adaptive-q28", action="store_true",
                        help="Static INT8 graph: select 28 to 48 fractional bits for Conv/Linear "
                             "during export. Implies --q28.")
    parser.add_argument("--q28", action="store_true",
                        help="Use fixed-point rescaling between compatible INT8 operators. "
                             "Requires int8 or both. Check accuracy after export.")
    parser.add_argument("--activation-policy", choices=("dynamic", "static"), default="dynamic",
                        help="Static PTQ requires representative inputs for a feed-forward graph or CNN")
    parser.add_argument("--calibration-data", type=Path,
                        help="Preprocessed training features in .npy, .npz or feat_bin manifest.csv")
    parser.add_argument("--calibration-samples", type=int, default=256,
                        help="Maximum calibration frames (default 256); minmax reads a prefix, balanced samples across classes")
    parser.add_argument("--calibration-method", choices=("minmax", "balanced", "reconstruct", "lp3", "match"),
                        default="minmax", help="Use match for dynamic INT8 graph weight selection "
                        "(GCC and 16+ calibration samples required). For static PTQ use lp3 for INT8 graph "
                        "range search, reconstruct for INT8 "
                        "operator graphs with 16+ training samples or balanced for labeled CNNs.")
    parser.add_argument("--calibration-protected-classes", type=int, nargs="+", metavar="CLASS",
                        help="Optional balanced PTQ margin protection for selected zero-based class IDs. Can increase false positives.")
    parser.add_argument("--static-head-profile", type=Path,
                        help="Optional fitted classifier JSON for the matching checkpoint and balanced static calibration")
    parser.add_argument("--weight-scaling", choices=WEIGHT_SCALINGS, default="maxabs",
                        help="Per-row scale selection. refine improves the MSE grid by least squares on the host.")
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
    parser.add_argument("--runtime-target", choices=RUNTIME_TARGETS, default="auto",
                        help="Select a deployment target. Explicit targets include build flags and runtime sources.")
    parser.add_argument("--flash-budget-bytes", type=int, help="Available bytes for constant parameter arrays only")
    parser.add_argument("--usage", choices=("once", "stream"), default="once")
    parser.add_argument("--instances", type=int, default=1)
    parser.add_argument("--ram-region", dest="ram_regions", type=int, action="append",
                        help="Usable contiguous region in bytes, repeat for independent regions")
    parser.add_argument("--ram-budget-bytes", type=int,
                        help="Total bytes for all contexts. Dynamic INT8 Q28 can recompute "
                             "selected dot products to fit this limit.")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--joint"]:
        from . import joint_schedule

        return joint_schedule.main(argv[1:])
    if argv[:1] == ["--schedule"]:
        from . import compiler_schedule

        return compiler_schedule.main(argv[1:])
    planning = "--plan" in argv
    try:
        args = _parser(planning).parse_args(argv)
        args.ram_regions = tuple(args.ram_regions or ())
        args.verify_protect = tuple(args.verify_protect or ())
        if args.plan:
            return _inspect(args)
        manifest = convert_checkpoint(**{k: v for k, v in vars(args).items() if k != "plan"})
    except (ConversionError, OSError) as error:
        if planning:
            print(json.dumps({"format": PLAN_FORMAT, "ok": False, "error": str(error)}))
        else:
            print(f"conversion failed: {error}", file=sys.stderr)
        return 2
    print(f"exported {manifest['schema']} ({manifest['precision']}) to {args.output_dir.absolute()}")
    if "optimization" in manifest:
        search = manifest["optimization"]
        chosen = search["candidates"][search["selected"]]
        print(f"{search['goal']}: {len(search['candidates'])} schedules, "
              f"workspace={chosen['workspace_bytes']} bytes, Q28={chosen['q28']}, "
              f"replayed MACs={chosen['replay_macs']}")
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
        summary = f"host_check={check['status']}, n={check['samples']}"
        if "accuracy" in metrics:
            summary += f", accuracy={metrics['accuracy']:.2%}, macro recall={metrics['macro_recall']:.2%}"
        if comparison is not None:
            reference = "reference" if "vs_reference" in check else "FP32 C"
            summary += f", max_abs={comparison['max_abs']:.6g} vs {reference}"
            if "lost" in comparison:
                summary += f", lost={comparison['lost']}, recovered={comparison['recovered']}"
        print(summary + " (details in manifest.json)")
    if "deployment_budget" in manifest:
        size = manifest["deployment_budget"]["workspace_bytes_aligned"]
        total = manifest["deployment_budget"]["ram_required_bytes"]
        print(f"workspace={size} bytes, all contexts={total} bytes (estimated). "
              "Verify code, I/O and stack separately.")
    return 0
