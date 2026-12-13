"""Export PyTorch operator graphs and supported CNN/RNN/LSTM checkpoints to C."""

import argparse
from pathlib import Path
import sys

from .budget import enforce_budget
from .emitter import emit_model
from .loaders import load_checkpoint
from .publication import staged_export
from .schema import ConversionError, parse_spec
from library_sources import RUNTIME_TARGETS


def convert_checkpoint(checkpoint, output_dir, architecture="auto", precision="int8",
                       prefix="ai_model", input_length=None, seq_length=None,
                       input_scale=1 / 255, input_zero_point=0, trusted_module=False,
                       bundle_runtime=False, weight_scaling="maxabs", mse_min_ratio=0.5,
                       mse_steps=101, cache_policy="none", cache_budget_bytes=None,
                       activation_policy="dynamic", calibration_data=None, calibration_samples=256,
                       recurrent_block=1, calibration_method="minmax", runtime_target="auto",
                       calibration_protected_classes=None, static_head_profile=None, fp32_depthwise=False,
                       depthwise_per_channel=False, flash_budget_bytes: int | None = None,
                       ram_budget_bytes: int | None = None, q28: bool = False) -> dict:
    """Write a validated checkpoint's C package atomically and return its manifest.

    Use save_graph_checkpoint in the training environment to capture a custom
    model's operators, parameters and fixed input shape. For a supported weight
    layout without input dimensions, supply input_length or seq_length.
    Depthwise convolutions in quantized graphs use one input scale by default.
    Set depthwise_per_channel to scale each input channel independently, or
    fp32_depthwise to keep these convolutions in floating point.
    """
    if runtime_target not in RUNTIME_TARGETS:
        raise ConversionError("Unknown runtime target: " + str(runtime_target))
    if runtime_target != "auto" and cache_policy == "packed":
        raise ConversionError("DSP-packed weights require the automatic target. Select none or copy for portable C.")
    state, metadata, digest = load_checkpoint(checkpoint, trusted_module)
    spec = parse_spec(state, metadata, architecture, input_length, seq_length)
    bundled_target = runtime_target if bundle_runtime or runtime_target != "auto" else None
    with staged_export(output_dir, allow_existing=True) as staging:
        manifest = emit_model(spec, staging, prefix, precision, input_scale, input_zero_point, digest,
                          weight_scaling, mse_min_ratio, mse_steps, cache_policy=cache_policy,
                          cache_budget_bytes=cache_budget_bytes, activation_policy=activation_policy,
                          calibration_data=calibration_data, calibration_samples=calibration_samples,
                          recurrent_block=recurrent_block, calibration_method=calibration_method,
                          calibration_protected_classes=calibration_protected_classes,
                          static_head_profile=static_head_profile, bundled_target=bundled_target,
                          fp32_depthwise=fp32_depthwise, depthwise_per_channel=depthwise_per_channel,
                          q28=q28, ram_budget_bytes=ram_budget_bytes)
        enforce_budget(staging, manifest, flash_budget_bytes, ram_budget_bytes)
        return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert a PyTorch operator graph or supported "
                                                 "CNN/RNN/LSTM checkpoint to heap-free C")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--architecture", choices=("auto", "graph", "cnn", "rnn", "lstm"), default="auto",
                        help="Detect the model automatically (default), or require a specific weight layout. "
                             "Use rnn to confirm tanh for a matching state_dict that omits the activation.")
    parser.add_argument("--precision", choices=("int8", "int16", "fp32", "both"), default="int8",
                        help="int16: W16A16 operator graph with int64 sums. both: FP32 and INT8.")
    depthwise = parser.add_mutually_exclusive_group()
    depthwise.add_argument("--depthwise-per-channel", action="store_true",
                           help="Compute a separate activation scale for each channel "
                                "of a depthwise Conv1d/Conv2d in an operator graph.")
    depthwise.add_argument("--fp32-depthwise", action="store_true",
                           help="Keep depthwise convolutions in FP32 in the quantized operator graph.")
    parser.add_argument("--prefix", default="ai_model")
    parser.add_argument("--input-length", type=int, help="CNN input width; cnn_voice_v1 defaults to 2048")
    parser.add_argument("--seq-length", type=int, help="Fixed recurrent sequence length; required without metadata")
    parser.add_argument("--recurrent-block", type=int, choices=(1, 2), default=1,
                        help="INT8 RNN/LSTM input-projection time steps per block (2 trades RAM for weight reuse)")
    parser.add_argument("--input-scale", type=float, default=1 / 255)
    parser.add_argument("--input-zero-point", type=int, default=0)
    parser.add_argument("--q28", action="store_true",
                        help="Use fixed-point rescaling between compatible INT8 operators. "
                             "Requires int8 or both. Check accuracy after export.")
    parser.add_argument("--activation-policy", choices=("dynamic", "static"), default="dynamic",
                        help="Static PTQ requires representative inputs for a feed-forward graph or CNN")
    parser.add_argument("--calibration-data", type=Path,
                        help="Preprocessed training features in .npy, .npz or feat_bin manifest.csv")
    parser.add_argument("--calibration-samples", type=int, default=256,
                        help="Maximum calibration frames (default 256); minmax reads a prefix, balanced samples across classes")
    parser.add_argument("--calibration-method", choices=("minmax", "balanced"), default="minmax",
                        help="Static CNN: min/max coverage, or labeled class-balanced range and classifier calibration")
    parser.add_argument("--calibration-protected-classes", type=int, nargs="+", metavar="CLASS",
                        help="Optional balanced PTQ margin protection for selected zero-based class IDs. Can increase false positives.")
    parser.add_argument("--static-head-profile", type=Path,
                        help="Optional fitted classifier JSON for the matching checkpoint and balanced static calibration")
    parser.add_argument("--weight-scaling", choices=("maxabs", "mse"), default="maxabs",
                        help="Per-row scale selection; mse may clip weights to reduce reconstruction MSE")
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
                        help="Embedded backend policy. Selecting a portable target includes the runtime and compiler instructions.")
    parser.add_argument("--flash-budget-bytes", type=int, help="Available bytes for constant parameter arrays only")
    parser.add_argument("--ram-budget-bytes", type=int,
                        help="Bytes for one aligned workspace. Dynamic INT8 Q28 can recompute "
                             "selected dot products to fit this limit.")
    args = parser.parse_args(argv)
    try:
        manifest = convert_checkpoint(**vars(args))
    except (ConversionError, OSError) as error:
        print(f"conversion failed: {error}", file=sys.stderr)
        return 2
    print(f"exported {manifest['schema']} ({manifest['precision']}) to {args.output_dir.absolute()}")
    if manifest.get("graph_source") == "legacy_template_from_state_dict":
        print(f"Weights match {manifest['schema']}. Verify that the training model uses these connections, "
              "or capture its forward with save_graph_checkpoint.", file=sys.stderr)
    dimensions = manifest["dimensions"]
    output_elements = dimensions.get("output_elements", dimensions["num_classes"])
    print(f"input={dimensions['input_elements']}, output={output_elements}, "
          f"parameters={manifest['parameter_bytes']} bytes")
    if "deployment_budget" in manifest:
        size = manifest["deployment_budget"]["workspace_bytes_aligned"]
        print(f"workspace={size} bytes (estimated). Verify code, I/O and stack separately.")
    return 0
