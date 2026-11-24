"""Attach an existing PyTorch state_dict to its original forward graph for AI4C."""

import argparse
from collections.abc import Mapping
import importlib
from pathlib import Path
import sys

import numpy as np
import torch

from model_converter import ConversionError, save_graph_checkpoint
from model_converter.graph_ir_ops import checked_shape


def prepare(checkpoint, factory, input_shape, output, example_input=None):
    """Instantiate a user-specified trusted factory, then strictly load tensor weights."""
    checkpoint, output = Path(checkpoint), Path(output)
    if checkpoint.resolve() == output.resolve():
        raise ConversionError("Choose a different output path to preserve the original checkpoint")
    if (input_shape is None) == (example_input is None):
        raise ConversionError("Supply either an input shape or a representative FP32 .npy tensor")
    if example_input is not None and Path(example_input).resolve() == output.resolve():
        raise ConversionError("Choose a different output path to preserve the example tensor")
    if example_input is None:
        shape = checked_shape(input_shape, "input shape")
        example = torch.zeros(1, dtype=torch.float32).expand(shape)
    else:
        try:
            values = np.load(example_input, allow_pickle=False, mmap_mode="r")
        except (OSError, ValueError) as exc:
            raise ConversionError(f"Unable to load example tensor: {exc}") from exc
        if isinstance(values, np.lib.npyio.NpzFile):
            values.close()
            raise ConversionError("Expected a single float32 .npy array, received an .npz archive")
        if not isinstance(values, np.ndarray) or values.dtype != np.float32:
            raise ConversionError("Expected a single float32 .npy array with the full batch shape")
        checked_shape(values.shape, "example shape")
        example = torch.from_numpy(np.array(values, order="C", copy=True))
    module_name, sep, attribute = factory.partition(":")
    if not sep or not attribute.isidentifier() or not all(s.isidentifier() for s in module_name.split(".")):
        raise ConversionError("Specify an importable trusted training module and factory as module:callable")
    try:
        model = getattr(importlib.import_module(module_name), attribute)()
    except Exception as exc:
        raise ConversionError(f"Could not construct {factory} from the training environment: {exc}") from exc
    if not isinstance(model, torch.nn.Module):
        raise ConversionError(f"{factory} must return an nn.Module with the original architecture")
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ConversionError(f"Unable to load tensor checkpoint {checkpoint}: {exc}") from exc
    if isinstance(state, Mapping):
        state = state.get("state_dict", state.get("model_state_dict", state))
    if not isinstance(state, Mapping) or any(type(k) is not str or not isinstance(v, torch.Tensor)
                                           for k, v in state.items()):
        raise ConversionError("Expected a state_dict or checkpoint wrapping a tensor state_dict")
    expected = model.state_dict()
    if state and set(state) != set(expected) and all(k.startswith("module.") for k in state):
        unwrapped = {k[7:]: v for k, v in state.items()}
        if set(unwrapped) == set(expected):
            state = unwrapped
    for key in state.keys() & expected.keys():
        if state[key].dtype != expected[key].dtype:
            raise ConversionError(f"{key}: checkpoint dtype {state[key].dtype} differs from factory "
                                  f"dtype {expected[key].dtype}")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ConversionError(f"Checkpoint does not match {factory}: {exc}") from exc
    return save_graph_checkpoint(model.eval(), example, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--factory", required=True, help="Trusted importable training module:factory. "
                        "This executes the named factory. It must take no arguments and return your model.")
    parser.add_argument("--project-dir", type=Path, help="Optional trusted training project import directory")
    sample = parser.add_mutually_exclusive_group(required=True)
    sample.add_argument("--input-shape", type=int, nargs="+", help="Check an all-zero sample of this fixed shape")
    sample.add_argument("--example-input", type=Path, help="Representative float32 .npy tensor including batch")
    parser.add_argument("--output", required=True, type=Path, help="Destination graph checkpoint")
    args = parser.parse_args(argv)
    project_dir = args.project_dir
    del args.project_dir
    try:
        if project_dir is not None:
            if not project_dir.is_dir():
                raise ConversionError(f"Training project directory not found: {project_dir}")
            sys.path.insert(0, str(project_dir.resolve()))
        destination = prepare(**vars(args))
    except (ConversionError, OSError) as exc:
        print(f"graph preparation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Saved deployment graph to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
