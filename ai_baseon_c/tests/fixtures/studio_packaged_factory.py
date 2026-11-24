"""Trusted synthetic training project copied to an isolated directory by verify_windows_exe."""

import json
from pathlib import Path
import sys
import traceback

import torch
from torch import nn


def network():
    return nn.Sequential(nn.Conv2d(1, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32, 3))


def studio_check():
    """Run the same public preparation, export and compression services used by the GUI."""
    root = Path(__file__).resolve().parent
    try:
        from model_studio.analysis import load_session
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
        request = Preparation(root / "weights.pth", "studio_packaged_factory:network",
                              root / "graph.pth", project=root, shape=(1, 1, 4, 4))
        with prepared_checkpoint(request) as staged:
            load_session(staged, allow_inventory=False)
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
