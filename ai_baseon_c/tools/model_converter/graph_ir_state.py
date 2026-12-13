"""Isolate a trusted training model while tracing its deterministic inference path."""

from contextlib import contextmanager
from copy import deepcopy
import random

import numpy as np
import torch

from .model_types import ConversionError


def _numpy_state_changed(before):
    after = np.random.get_state()
    return (before[0] != after[0] or not np.array_equal(before[1], after[1])
            or before[2:] != after[2:])


@contextmanager
def _random_guard():
    # FX can execute Python branches on random tensors that do not depend on a Proxy.
    # A single output comparison cannot distinguish a frozen branch from a faithful trace.
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    try:
        yield
    finally:
        changed = False
        if random.getstate() != python_state:
            random.setstate(python_state)
            changed = True
        if _numpy_state_changed(numpy_state):
            np.random.set_state(numpy_state)
            changed = True
        if not torch.equal(cpu_state, torch.get_rng_state()):
            torch.set_rng_state(cpu_state)
            changed = True
        for device, state in enumerate(cuda_states):
            if not torch.equal(state, torch.cuda.get_rng_state(device)):
                torch.cuda.set_rng_state(state, device)
                changed = True
    if changed:
        raise ConversionError("The inference path consumed random numbers during capture; "
                              "use a deterministic eval forward")


def _state(model):
    tensors = dict(model.named_parameters(remove_duplicate=False))
    tensors.update(model.named_buffers(remove_duplicate=False))
    return tensors


@contextmanager
def frozen_model(original):
    with _random_guard():
        try:
            model = deepcopy(original)
        except Exception as exc:
            raise ConversionError(f"Could not isolate the inference model for FX capture: {exc}") from exc
        reference = _state(original)
        tensors = _state(model)
        if model is original or tensors.keys() != reference.keys() or any(
                value is reference[name] for name, value in tensors.items()):
            raise ConversionError("The model cannot provide an isolated copy of its inference state")
        # PyTorch version counters also catch a normal in-place write followed by restoring the value.
        versions = {name: value._version for name, value in tensors.items()}
        yield model
        current = _state(model)
        if (current.keys() != tensors.keys() or any(
                current[name] is not value or value._version != versions[name]
                or not torch.equal(value, reference[name]) for name, value in tensors.items())):
            raise ConversionError("The inference path modified a model parameter or buffer; "
                                  "use stateless weights and frozen inference statistics")
