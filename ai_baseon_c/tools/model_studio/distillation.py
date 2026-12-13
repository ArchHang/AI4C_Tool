"""Recover a physically pruned dense network using its original teacher on CPU."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from model_converter.schema import ConversionError
from .advanced_pruning import _calibration, _prefixes
from model_converter.input_data import MAX_CPU_TOTAL_MACS, _evaluation_plan, _graph_cpu_cost
from .validation import build_model


TEMPERATURE = 4.0
MAX_EPOCHS = 24


def _outputs(model, inputs, batch):
    with torch.no_grad():
        logits = torch.cat([model(chunk) for chunk in inputs.split(batch)])
        if not torch.isfinite(logits).all():
            raise ConversionError("Distillation encountered non-finite model outputs")
        return F.log_softmax(logits / TEMPERATURE, dim=1)


def _loss(predicted, targets):
    return F.kl_div(predicted, targets, log_target=True, reduction="batchmean") * TEMPERATURE ** 2


def _store_parameters(model, candidate):
    recurrent = candidate.spec.architecture != "cnn"
    if recurrent:
        prefix, head = _prefixes(candidate.state)
    for name, parameter in model.named_parameters():
        key = name
        if recurrent:
            key = (prefix + name.removeprefix("recurrent.") if name.startswith("recurrent.")
                   else head + name.removeprefix("head."))
        candidate.state[key] = parameter.detach().cpu().contiguous().clone()


@torch.inference_mode(False)
@torch.enable_grad()
def distill_student(reference, candidate, data_path, max_samples, scale, zero_point):
    inputs, provenance = _calibration(reference, data_path, max_samples, scale, zero_point, ridge_head=False)
    if len(inputs) < 8:
        raise ConversionError("Distillation needs at least 8 representative calibration samples")
    # Reserve teacher/student evaluation activations, gradients, optimizer
    # moments and the best student snapshot before constructing either model.
    plan = _evaluation_plan(reference.spec, *([candidate.spec] * 5))
    batch = min(16, plan["batch_size"])
    indices = torch.arange(len(inputs))
    holdout = indices[::5]
    fit = indices[indices % 5 != 0]
    teacher_cost = _graph_cpu_cost(reference.spec)["macs_per_sample"]
    student_cost = _graph_cpu_cost(candidate.spec)["macs_per_sample"]
    fixed_cost = len(inputs) * teacher_cost + len(holdout) * student_cost
    epoch_cost = (3 * len(fit) + len(holdout)) * student_cost
    epochs = min(MAX_EPOCHS, (MAX_CPU_TOTAL_MACS - fixed_cost) // epoch_cost)
    if epochs < 1:
        raise ConversionError("Distillation CPU budget exceeded; use fewer calibration samples")
    # Constructors consume random numbers even though all parameters are
    # immediately replaced by weights from the checkpoint.
    with torch.random.fork_rng(devices=[]):
        teacher = build_model(reference).requires_grad_(False)
        student = build_model(candidate)
    target = _outputs(teacher, inputs, batch)
    del teacher
    holdout_inputs, holdout_targets = inputs[holdout], target[holdout]
    initial = float(_loss(_outputs(student, holdout_inputs, batch), holdout_targets))
    best_loss, best_epoch, best = initial, 0, None
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    generator = torch.Generator(device="cpu").manual_seed(2718)
    # Keep batch normalization statistics fixed and training dropout disabled.
    # Gradients still update all learnable student parameters in eval mode.
    for epoch in range(1, epochs + 1):
        for positions in fit[torch.randperm(len(fit), generator=generator)].split(batch):
            prediction = F.log_softmax(student(inputs[positions]) / TEMPERATURE, dim=1)
            loss = _loss(prediction, target[positions])
            if not torch.isfinite(loss):
                raise ConversionError("Distillation loss is non-finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            if not torch.isfinite(norm):
                raise ConversionError("Distillation gradients are non-finite")
            optimizer.step()
        score = float(_loss(_outputs(student, holdout_inputs, batch), holdout_targets))
        if score < best_loss:
            best_loss, best_epoch, best = score, epoch, deepcopy(student.state_dict())
    if best is not None:
        student.load_state_dict(best)
        _store_parameters(student, candidate)
    provenance.update(purpose="teacher/student transfer with disjoint calibration holdout",
                      fit_samples=len(fit), holdout_samples=len(holdout),
                      holdout_selection="indices 0,5,10,... of selected calibration inputs",
                      estimated_total_macs=fixed_cost + epochs * epoch_cost)
    return {"criterion": "FPGM physical pruning followed by label-free teacher distillation",
            "reference": "https://arxiv.org/abs/1503.02531",
            "calibration": provenance, "temperature": TEMPERATURE, "epochs": epochs,
            "selected_epoch": best_epoch, "holdout_kl_before": initial, "holdout_kl_after": best_loss,
            "quality_note": "The best epoch minimizes teacher KL on a calibration holdout; evaluate the exported INT8 model on independent labeled data."}
