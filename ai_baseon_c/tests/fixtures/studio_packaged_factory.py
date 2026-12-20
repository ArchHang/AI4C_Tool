"""Trusted synthetic training project copied to an isolated directory by verify_windows_exe."""

import json
from pathlib import Path
import sys
import traceback

import torch
from torch import nn


class _ImageHead(nn.Sequential):
    def forward(self, x):
        if x.dim() != 4:
            return x.max(dim=-1).indices
        y = self[1](self[0](x))
        n, c, h, w = y.size()
        # A singleton reduction leaves the independent INT8 oracle unchanged.
        y = y.reshape(n, c * h * w, 1).max(dim=-1).values
        return self[3](self[2](y))


def network():
    return _ImageHead(nn.Conv2d(1, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32, 3))


def studio_check():
    """Run the same public preparation, export and compression services used by the GUI."""
    root = Path(__file__).resolve().parent
    try:
        from model_studio.analysis import analyze_session, load_session
        from model_studio.factories import inspect_source
        from model_studio.compression import prune_session, save_checkpoint
        from model_studio.preparation import Preparation, prepared_checkpoint
        from model_studio.services import export_session

        torch.set_num_threads(1)
        result = {"frozen": bool(getattr(sys, "frozen", False)), "torch": str(torch.__version__),
                  "torch_cuda_build": torch.version.cuda}
        if result["frozen"]:
            import numpy
            import model_converter
            result["imports_from_bundle"] = all(Path(module.__file__).resolve().is_relative_to(
                Path(sys._MEIPASS).resolve()) for module in (torch, numpy, model_converter))
        source = Path(__file__)
        info = inspect_source(source)
        entry = "studio_packaged_factory:network"
        if entry not in info.candidates:
            raise AssertionError("No candidate for the fixture network")
        request = Preparation(root / "weights.pth", entry, root / "graph.pth",
                              project=info.project, shape=(1, 1, 4, 4), code=source)
        inventory = analyze_session(load_session(request.source))
        result["inventory_tensors"] = inventory["inventory"]["tensor_count"]
        report = {}
        with prepared_checkpoint(request, report=report) as staged:
            load_session(staged, allow_inventory=False)
        result["import_checks"] = [row["status"] for row in report["checks"]]
        result["forward_checks"] = [row["status"] for row in report["path_checks"]]
        if not {"info", "inactive"}.issubset(result["forward_checks"]):
            raise AssertionError("Packaged forward path was not observed")
        for name in ("graph", "cnn", "rnn", "lstm"):
            path = root / "graph.pth" if name == "graph" else root / "examples" / (name + ".pth")
            session = load_session(path, allow_inventory=False)
            export_session(session, root / name, precision="both", runtime_target="portable")
            if name == "rnn":
                candidate, details = prune_session(session, .4, "distillation",
                                                    data_path=root / "calibration.npz", max_samples=24)
                result["distillation"] = {field: details[field] for field in
                    ("weights_before", "weights_after", "epochs", "selected_epoch",
                     "holdout_kl_before", "holdout_kl_after")}
                result["torch_dynamo_loaded"] = "torch._dynamo" in sys.modules
                save_checkpoint(candidate, root / "candidate.pth")
                export_session(candidate, root / "candidate", precision="both", runtime_target="portable")
        (root / "workbench.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    except Exception:
        (root / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    return network()
