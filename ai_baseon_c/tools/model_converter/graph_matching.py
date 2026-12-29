"""Choose per-row weight encoders using compiled graph outputs on training inputs."""

import hashlib
from pathlib import Path
import shutil
import tempfile

import numpy as np

from . import calibration_groups
from . import device_profile as profiles
from . import feedback_fit
from . import host_check
from . import joint_quantization
from . import output_calibration
from . import stream_samples
from .budget import record_budget, require_budget
from .deployment import DeploymentOptions, DeploymentPlan, plan_deployment
from .graph_calibration import _samples
from .graph_emit import emit_graph
from .model_types import ConversionError
from .planning import SEARCH_METHODS
from .quantization import SEARCH_SCALINGS


def _candidates(plan):
    """Bound the search by matrix role count, independent of network depth."""
    keys = sorted(plan.layout.kinds[1])
    baseline = dict.fromkeys(keys, plan.options.weight_scaling)
    yield baseline
    groups = {}
    for node in plan.spec.metadata["nodes"]:
        for role, key in node["params"].items():
            if key in baseline:
                group = ("input" if role.startswith("weight_ih") else
                         "feedback" if role.startswith("weight_hh") else node["op"])
                groups.setdefault(group, set()).add(key)
    for method in SEARCH_SCALINGS:
        if method == plan.options.weight_scaling:
            continue
        yield dict.fromkeys(keys, method)
        if len(groups) > 1:
            for group in groups.values():
                yield {**baseline, **dict.fromkeys(sorted(group), method)}


def _source_digest(directory):
    with (Path(directory) / "model.c").open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _search_space(plan, inputs, sequence, holdout, hidden, profile, *, refine=False):
    """Try the configured baseline first. Fit state moments on training rows only."""
    if not refine:
        for methods in _candidates(plan):
            yield methods, None
    if hidden is not None:
        for projection in feedback_fit.candidates(
                plan, inputs, sequence, ~holdout, hidden, profile, refine=refine):
            methods = dict.fromkeys(sorted(plan.layout.kinds[1]), plan.options.weight_scaling)
            methods.update(dict.fromkeys(projection.matrices, "stream_projection"))
            yield methods, projection


def _errors(values, expected, holdout, tail):
    """Score equally weighted block endpoints, without aggregating raw inputs."""
    squared = np.square(values.astype(np.float64) - expected).mean(axis=1)
    scores = dict(fit_rmse=float(np.sqrt(squared[~holdout].mean())),
                  holdout_rmse=float(np.sqrt(squared[holdout].mean())))
    if tail is not None:
        scores["holdout_tail_rmse"] = float(np.sqrt(squared[tail].mean()))
    return scores


def _fit_choice(trials, anchor=0, *, original_only=False):
    """Rank candidates under the prior stage's training loss, without holdout."""
    base = trials[anchor]
    eligible = [anchor]
    for i, trial in enumerate(trials):
        if original_only and trial.get("coordinate_refinement"):
            continue
        if "task" in base and trial["task"]["fit"] > base["task"]["fit"]:
            continue
        eligible.append(i)
    return min(eligible, key=lambda i: (trials[i]["fit_rmse"],
                                        trials[i]["workspace_bytes"], i))


def _winner(trials, best=None, *, allow_equal=False):
    """Reserve whole recordings for a single veto, never for a second search."""
    if best is None:
        best = min(range(len(trials)), key=lambda i: trials[i]["fit_rmse"])
    base, trial = trials[0], trials[best]
    if "_correct" in base and np.any(base["_correct"] & ~trial["_correct"]):
        return best, 0, "lost_correct_label"
    if "task" in trial:
        for key in trial["task"]:
            if trial["task"][key] > base["task"][key]:
                return best, 0, "task_" + key
    if (trial["holdout_rmse"] > base["holdout_rmse"]
            or (not allow_equal and trial["holdout_rmse"] == base["holdout_rmse"])):
        return best, 0, "holdout"
    if trial.get("output_method") == "group_codes":
        for field in ("groups", "group_task"):
            if field in trial:
                for split in ("fit", "holdout"):
                    if np.any(np.greater(trial[field][split], base[field][split])):
                        return best, 0, field + "_" + split
    if trial.get("holdout_tail_rmse", 0) > base.get("holdout_tail_rmse", 0):
        return best, 0, "tail"
    if "hidden" in trial:
        for key in ("holdout_rmse", "holdout_tail_rmse"):
            if trial["hidden"][key] > base["hidden"][key]:
                return best, 0, "hidden_" + key
    return best, best, None


def _task_error(values, targets, holdout, tail):
    """Measure classification error or regression RMSE without changing the objective."""
    if targets.ndim == 1:
        losses = (values.argmax(axis=1) != targets).astype(np.float64)
    else:
        losses = np.square(values.astype(np.float64) - targets).mean(axis=1)

    def error(mask):
        mean = float(losses[mask].mean())
        return mean if targets.ndim == 1 else mean ** 0.5

    scores = dict(fit=error(~holdout), holdout=error(holdout))
    if tail is not None:
        scores["holdout_tail"] = error(tail)
    return scores


def _select_precision(plan, trials, projections, measure, refit=None):
    """Lock both fit winners before using held-out scores as acceptance gates."""
    from . import graph_sensitivity

    count = len(trials)
    original = _fit_choice(trials, original_only=True)
    parent = _fit_choice(trials, original)
    report = dict(original_trial=original, weight_trial=parent, first_mixed_trial=count,
                  task_constrained="task" in trials[0])
    for candidate in graph_sensitivity.candidates(plan, report):
        measure(candidate, trials[parent]["methods"], projections[parent])

    # Single-site deltas above share weights. Refit just one promising layout
    # under its actual activation steps, keeping compiler cost independent of depth.
    report["first_refit_trial"] = len(trials)
    if refit is not None and len(trials) > count:
        site = min(range(count, len(trials)), key=lambda i: trials[i]["fit_rmse"])
        report["refit_parent"] = site
        refit(site)
    best = _fit_choice(trials, parent)

    # Keep the independently approved weight-only export if widening fails.
    # No second-best mixed candidate is selected on reserved recordings.
    _, fallback, reason = _winner(trials[:count], parent)
    report["approved_weight_trial"] = fallback
    if reason and parent:
        report["weight_veto"] = reason
    best, chosen, veto = _winner(trials, best)
    if chosen >= count and fallback == parent and parent:
        _, accepted, reason = _winner([trials[parent], trials[chosen]], 1)
        if not accepted:
            chosen, veto = fallback, "mixed_" + reason
    if best >= count and veto:
        chosen = fallback
    return best, chosen, veto, report


def _accept_output(trials, start, previous):
    """Pick a single challenger on training scores. Holdout may only veto."""
    parent, approved, _ = previous
    options = [parent, *range(start, len(trials))]
    best = options[_fit_choice([trials[i] for i in options])]
    if best == parent:
        return previous
    for anchor in dict.fromkeys((0, approved)):
        _, accepted, reason = _winner([trials[anchor], trials[best]], 1)
        if not accepted:
            return best, approved, "output_" + reason
    return best, best, None


def _select(plan, frames, compiler, work, sequence=None, task=None,
            groups=None, protect_decisions=False, profiling=None):
    options = plan.options
    joint = {} if options.calibration_method in SEARCH_METHODS else None
    holdout = (sequence.holdout() if sequence is not None
               else np.arange(len(frames)) % 4 == 3)
    tail = holdout & sequence.tail if sequence is not None else None
    if groups is not None:
        conditions = calibration_groups.describe(groups, holdout)
    reference = plan_deployment(plan.spec, DeploymentOptions(
        prefix=options.prefix, precision="fp32", input_scale=options.input_scale,
        input_zero_point=options.input_zero_point,
    ))
    target = work / "reference"
    emit_graph(reference, target)
    inputs = host_check.float_inputs(frames, options)
    hidden, reason = feedback_fit.trace_buffer(plan, sequence)
    profile = {"skipped": reason} if reason else {}
    expected, _ = host_check._run(compiler, target, reference, work, inputs,
                                  "run_fp32", sequence, hidden=hidden)
    actual = np.empty_like(hidden) if hidden is not None else None
    entry = "run_int8" if frames.dtype == np.uint8 else "run_quantized"
    target = work / "candidate"
    trials, projections, plans, seen = [], [], [], set()
    output = output_calibration.terminal_key(plan)
    labels_absent = task is None or task.ndim != 1
    anchor = 0
    captured = None

    def measure(candidate, methods, projection, *, optional=None, equivalent=None):
        """Compile each distinct C implementation once, replaying identical inputs."""
        nonlocal captured
        try:
            manifest = emit_graph(
                candidate, target, row_methods=methods, projection=projection,
                **joint_quantization.calibration_args(candidate, work))
        except ConversionError as exc:
            if optional is None:
                raise
            # A legal dynamic graph may have no safe static multiplier.
            # Compilation and execution failures below must never be hidden.
            joint["excluded"][optional] = str(exc)
            return
        record_budget(target, manifest, candidate.budget)
        digest = _source_digest(target)
        header = hashlib.sha256((target / "model.h").read_bytes()).hexdigest()
        if (digest, header) in seen:
            return
        seen.add((digest, header))
        values, size = host_check._run(compiler, target, candidate, work, frames,
                                       entry, sequence, hidden=actual)
        if size != candidate.budget["workspace_bytes_aligned"]:
            raise ConversionError("Host workspace does not match the plan")
        recurrent = candidate.layout.plan.recurrent
        trial = dict(methods=methods, model_c_sha256=digest, model_h_sha256=header, workspace_bytes=size,
                     int16_activations=recurrent.get("int16_activations", []),
                     **_errors(values, expected, holdout, tail))
        if joint is not None:
            trial.update(joint_quantization.costs(candidate))
            if options.calibration_method == "dynamic_fit":
                trial["scores_sha256"] = host_check._digest(values)
                if equivalent is not None and trial["scores_sha256"] != equivalent:
                    raise ConversionError("Changing the accumulator layout changed C scores")
        if groups is not None:
            trial["groups"] = calibration_groups.errors(
                values, expected, groups, holdout)
            if task is not None and task.ndim == 2:
                trial["group_task"] = calibration_groups.errors(
                    values, task, groups, holdout)
        if task is not None:
            trial["task"] = _task_error(values, task, holdout, tail)
            if protect_decisions:
                # Equal aggregate accuracy may hide newly lost examples.
                trial["_correct"] = np.packbits(values.argmax(axis=1) == task)
        if hidden is not None:
            trial["hidden"] = _errors(actual, hidden, holdout, tail)
            trial["hidden_code_limit"] = projection.limit if projection else 127
            if projection is not None and projection.refined:
                trial["coordinate_refinement"] = True
        trials.append(trial)
        projections.append(projection)
        plans.append(candidate)
        if projection is not None and projection.output_key is not None:
            trial["output_method"] = projection.output_method
            if groups is None or not labels_absent:
                return
        if output is not None:
            # Tightening the fit constraint never dislodges its own winner.
            # Save only that winner's rows before C reuses the state buffer.
            leader = _fit_choice(trials, anchor)
            if leader == len(trials) - 1:
                captured = leader, output_calibration.observations(
                    ~holdout, values, expected,
                    task if protect_decisions or labels_absent else None,
                    hidden, actual, groups)

    for methods, projection in _search_space(plan, inputs, sequence, holdout, hidden, profile):
        measure(plan, methods, projection)

    if options.calibration_method == "sensitivity" or (
            joint is not None and plan.layout.plan.recurrent
            and options.recurrent_policy == "dynamic"):
        def refine(index):
            candidate = plans[index]
            for methods, projection in _search_space(
                    candidate, inputs, sequence, holdout, hidden, {}, refine=True):
                measure(candidate, methods, projection)

        anchor = _fit_choice(trials)
        if hidden is not None:
            refine(0)
        anchor = _fit_choice(trials, anchor)
        best, chosen, veto, sensitivity = _select_precision(
            plan, trials, projections, measure, refine if hidden is not None else None)
    else:
        best, chosen, veto = _winner(trials, _fit_choice(trials))
        sensitivity = None
    # Generate proposals from the training leader even if holdout rejected it.
    # The approved parent is used only for comparison and fallback.
    reconstruction = None
    if captured is not None:
        if captured[0] != best:
            raise ConversionError("Output reconstruction lost its training trace")
        start = len(trials)
        reconstruction = dict(
            key=output, parent=best, first_trial=start,
            previous_selected=chosen, samples=len(captured[1].scores),
            task_balanced=captured[1].targets is not None,
        )
        anchor = best
        for methods, projection in output_calibration.proposals(
                plans[best], output, trials[best], projections[best], captured[1]):
            measure(plans[best], methods, projection)
        best, chosen, veto = _accept_output(trials, start, (best, chosen, veto))
        if groups is not None and labels_absent:
            if captured[0] != best:
                raise ConversionError("Group calibration lost its fitting trace")
            data = captured[1]
            if len(np.unique(data.groups)) == len(conditions):
                first = len(trials)
                reconstruction.update(group_parent=best, group_first_trial=first,
                                      before_group_selected=chosen)
                for methods, projection in output_calibration.proposals(
                        plans[best], output, trials[best], projections[best],
                        data, grouped=True):
                    measure(plans[best], methods, projection)
                best, chosen, veto = _accept_output(
                    trials, first, (best, chosen, veto))
            else:
                reconstruction["group_skip"] = "trace_budget"
    if joint is not None:
        # The ordinary search remains an independently approved fallback.
        # The new proposals may observe its fitting leader only.
        output = None
        start = len(trials)
        samples = joint_quantization.propose(
            plan, reference, frames, inputs, expected, holdout, compiler,
            work, plans[best], measure, joint, streaming=sequence is not None)
        best, chosen, veto = joint_quantization.choose(
            trials, start, (best, chosen, veto), joint,
            _joint_veto, options.optimize)
        if joint["dynamic_only"] and samples is not None:
            # These alternatives were prepared exclusively from fitting frames.
            # The earlier approved program stays available as a safe fallback.
            start = len(trials)
            stage = joint["refinement"] = {}
            joint_quantization.refine_dynamic(plan, samples, measure)
            best, chosen, veto = joint_quantization.choose(
                trials, start, (best, chosen, veto), stage,
                _joint_veto, options.optimize)
        if joint["dynamic_only"] and profiling is not None:
            parent = trials[best]
            for layout in joint_quantization.smaller_layouts(plans[best]):
                measure(layout, parent["methods"], projections[best],
                        equivalent=parent["scores_sha256"])
    report = dict(reference="fp32_c", entry=entry,
                  inputs_sha256=host_check._digest(frames), samples=len(frames),
                  holdout_samples=int(holdout.sum()), split="every_fourth_reserved",
                  trials=trials, fit_winner=best, selected=chosen)
    if groups is not None:
        report["calibration_groups"] = conditions
        report["groups_sha256"] = host_check._digest(groups)
    if sequence is not None:
        report.update(entry="stream_" + entry, stream=sequence.describe(),
                      split="every_fourth_sequence_reserved", feedback_fit=profile)
    if task is not None:
        report["task_metric"] = "class_error" if task.ndim == 1 else "regression_rmse"
        report["task_sha256"] = host_check._digest(np.ascontiguousarray(task))
        if protect_decisions:
            report["protect_correct_labels"] = True
    if veto and best:
        report["veto"] = veto
    if sensitivity is not None:
        report["sensitivity"] = sensitivity
    if reconstruction is not None:
        report["output_reconstruction"] = reconstruction
    if joint is not None:
        report["joint"] = joint
        joint.update(target=options.runtime_target, goal=options.optimize)
    if profiling is not None:
        _profile(profiling, report, target, plans, projections)
        chosen = report["selected"]
    if sensitivity is not None:
        from . import graph_sensitivity
        graph_sensitivity.summarize(sensitivity, trials, chosen)
    if protect_decisions:
        for trial in trials:
            del trial["_correct"]
    return report, projections[chosen], plans[chosen]


def _joint_veto(base, trial):
    """Reject even a local regression on supplied calibration groups."""
    for field in ("groups", "group_task"):
        if field in base:
            for split in ("fit", "holdout"):
                if np.any(np.greater(trial[field][split], base[field][split])):
                    return field + "_" + split
    # Equal error can be useful when RAM or Flash are smaller. Never skip
    # the later checks on the end of a recording or the hidden states.
    return _winner([base, trial], 1, allow_equal=True)[2]


def _profile(request, report, target, plans, projections):
    """Bind the board profile to the same source files as the CPU check."""
    def render(index):
        candidate = plans[index]
        trial = report["trials"][index]
        info = emit_graph(candidate, target, row_methods=trial["methods"],
                          projection=projections[index],
                          **joint_quantization.calibration_args(candidate, target.parent),
                          checkpoint_sha256=request.checkpoint)
        record_budget(target, info, candidate.budget)
        _verify_source(target, trial)
        return target

    def approve(base, challenger):
        if "joint" in report:
            return _joint_veto(base, challenger) is None
        return _winner([base, challenger], 1)[1] == 1

    profiles.apply(request, report, render, approve)


def _verify_source(directory, trial):
    """Check both files after final emission, including ABI budget guards."""
    header = hashlib.sha256((Path(directory) / "model.h").read_bytes()).hexdigest()
    if (_source_digest(directory) != trial["model_c_sha256"]
            or header != trial["model_h_sha256"]):
        raise ConversionError("Selected model.c or model.h differs from the measured candidate")


def emit_matched(deployment: DeploymentPlan, output_dir, *, checkpoint_sha256,
                 calibration_data, calibration_samples, protect_decisions=False,
                 profile_candidates=False, device_profile=None) -> tuple[dict, DeploymentPlan]:
    """Emit the measured winner and return its actual allocation for verification."""
    frames, labels = _samples(deployment.spec, calibration_data, calibration_samples,
                              with_labels=True)
    if len(frames) < 16:
        raise ConversionError("Output matching requires at least 16 calibration samples")
    if len(frames) * deployment.spec.dimensions["num_classes"] > host_check._MAX_SCORES:
        raise ConversionError("Output matching exceeds the score budget. Reduce calibration_samples.")
    path = Path(calibration_data).expanduser()
    sequence = stream_samples.load(path, len(frames), deployment)
    groups = calibration_groups.load(path, len(frames), sequence)
    task = host_check.regression_targets(path, len(frames),
                                         deployment.spec.dimensions["num_classes"], labels)
    if labels is not None:
        if deployment.spec.dimensions["num_classes"] < 2:
            raise ConversionError("Use task_targets for single-score regression")
        task = labels
    if protect_decisions and labels is None:
        raise ConversionError("Decision protection requires classification labels")
    if deployment.options.calibration_method in SEARCH_METHODS and labels is not None:
        protect_decisions = True
    compiler = shutil.which("gcc")
    if not compiler:
        raise ConversionError("Output matching requires GCC on PATH")
    profiling = None
    if profile_candidates or device_profile is not None:
        if device_profile is not None and not isinstance(device_profile, (str, Path)):
            raise ConversionError("Expected a device profile JSON path")
        profiling = profiles.Request(
            checkpoint_sha256,
            Path(output_dir) / "benchmark.zip" if profile_candidates else None,
            Path(device_profile).expanduser() if device_profile is not None else None)
    with tempfile.TemporaryDirectory(prefix="ai4c-match-") as tmp:
        work = Path(tmp).resolve()
        if deployment.options.calibration_method == "algebra":
            from . import algebra_search

            if sequence is not None or groups is not None:
                raise ConversionError("Graph algebra requires ungrouped, independent samples")
            report, deployment = algebra_search.select(
                deployment, frames, compiler, work, task=task, protect=protect_decisions,
                profile=profiling)
            require_budget(deployment.budget)
            manifest = emit_graph(deployment, output_dir, checkpoint_sha256=checkpoint_sha256)
            record_budget(Path(output_dir), manifest, deployment.budget)
            algebra_search.verify_program(Path(output_dir), report["trials"][report["selected"]])
            manifest["graph_algebra"] = report
            return manifest, deployment
        report, projection, deployment = _select(
            deployment, frames, compiler, work, sequence, task, groups,
            protect_decisions, profiling)
        trial = report["trials"][report["selected"]]
        require_budget(deployment.budget)
        manifest = emit_graph(
            deployment, output_dir, checkpoint_sha256=checkpoint_sha256,
            row_methods=trial["methods"], matching_report=report,
            projection=projection,
            **joint_quantization.calibration_args(deployment, work))
    record_budget(Path(output_dir), manifest, deployment.budget)
    _verify_source(output_dir, trial)
    return manifest, deployment
