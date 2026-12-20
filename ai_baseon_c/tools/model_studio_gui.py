"""Start Model Studio. Interpreter selection needs only the standard library and Tk."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import os
from pathlib import Path
import subprocess
import sys


@contextmanager
def external_environment():
    """Let a separately installed Python load its own native and Tcl/Tk libraries."""
    if not getattr(sys, "frozen", False):
        yield None
        return
    import ctypes
    bundle = Path(sys._MEIPASS)
    env = os.environ.copy()
    def in_bundle(entry):
        return entry and Path(entry).is_absolute() and Path(entry).is_relative_to(bundle)
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not in_bundle(p))
    for key in ("TCL_LIBRARY", "TK_LIBRARY"):
        if in_bundle(env.get(key)):
            del env[key]
    # The Windows bootloader sets this process-wide. This launcher is still single-threaded.
    set_directory = ctypes.windll.kernel32.SetDllDirectoryW
    set_directory.argtypes = [ctypes.c_wchar_p]
    if not set_directory(None):
        raise ctypes.WinError()
    try:
        yield env
    finally:
        if not set_directory(str(bundle)):
            raise ctypes.WinError()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--version"]:
        from ai4c_version import VERSION
        if sys.stdout:
            print(f"AI4C Tool {VERSION}")
        return 0
    if argv[:1] == ["--joint"]:
        from model_converter import joint_schedule

        with external_environment():
            return joint_schedule.main(argv[1:])
    if argv[:1] == ["--schedule"]:
        from model_converter import compiler_schedule

        with external_environment():
            return compiler_schedule.main(argv[1:])
    if argv[:1] == ["--prepare-graph"]:
        from prepare_graph import main as prepare
        return prepare(argv[1:])
    if argv[:1] == ["--convert"]:
        from model_converter.cli import main as convert
        return convert(argv[1:])
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--choose-python", action="store_true")
    parser.add_argument("--check-environment", action="store_true")
    parser.add_argument("--language", choices=("zh", "en"))
    options, studio_args = parser.parse_known_args(argv)
    if options.language:
        studio_args.extend(("--language", options.language))
    if options.choose_python:
        from tkinter import Tk, filedialog, messagebox
        from model_studio import i18n
        from model_studio.i18n import tr
        i18n.set_language(options.language or i18n.read_language(i18n.preference_path()))
        root = Tk()
        root.withdraw()
        try:
            selected = filedialog.askopenfilename(parent=root, title=tr("选择运行 Model Studio 的 Python 解释器"))
            if not selected:
                return 0
            frozen = getattr(sys, "frozen", False)
            launcher = (Path(sys._MEIPASS) / "source" / "ai_baseon_c" / "tools" / "model_studio_gui.py"
                        if frozen else Path(__file__).resolve())
            command = [selected, "-s", "-B", "-X", "utf8", str(launcher)]
            try:
                with external_environment() as env:
                    check = subprocess.run([*command, "--check-environment"], capture_output=True,
                                           encoding="utf-8", errors="replace", env=env, timeout=90)
                    if check.returncode:
                        messagebox.showerror(tr("环境检查未通过"), check.stderr.strip() or
                                             tr("所选解释器需要支持 Tk、NumPy 和 PyTorch CPU 推理。"), parent=root)
                        return check.returncode
                    if options.check_environment:
                        if sys.stdout:
                            print(check.stdout.strip())
                        return 0
                    child = subprocess.Popen([*command, *studio_args], env=env)
                # Keep the one-file extraction alive while the external GUI uses its source tree.
                return child.wait() if frozen else 0
            except (OSError, subprocess.TimeoutExpired) as error:
                messagebox.showerror(tr("无法启动解释器"), str(error), parent=root)
                return 2
        finally:
            root.destroy()

    if options.check_environment:
        try:
            from model_studio.gui import ModelStudio
            import torch
            import numpy as np
            probe = torch.from_numpy(np.array([2.0], dtype=np.float32))
            if probe.square().item() != 4 or probe.device.type != "cpu":
                raise RuntimeError("PyTorch CPU tensor check failed")
        except (ImportError, OSError, RuntimeError, SyntaxError, TypeError) as error:
            if sys.stderr:
                print(f"{sys.executable}: {error}", file=sys.stderr)
            return 2
        if sys.stdout:
            print(f"{sys.executable}\nPython {sys.version.split()[0]} | PyTorch {torch.__version__} | NumPy {np.__version__} | CPU")
        return 0

    if "--help" in studio_args or "-h" in studio_args:
        print("--choose-python       Choose a Python environment before opening Studio")
        print("--check-environment   Check imports and CPU tensor operations without opening a window")
    from model_studio.gui import main as launch
    return launch(studio_args)

if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        import multiprocessing
        multiprocessing.freeze_support()
        # A windowed bootloader may have no Python streams, even when the caller
        # captured native handles. The factory worker keeps its own UTF-8 diagnostics.
        worker_log = os.environ.pop("_AI4C_FACTORY_LOG", None)
        if worker_log and sys.argv[1:2] == ["--prepare-graph"]:
            with open(worker_log, "a", encoding="utf-8") as stream:
                with redirect_stdout(stream), redirect_stderr(stream):
                    raise SystemExit(main())
    raise SystemExit(main())
