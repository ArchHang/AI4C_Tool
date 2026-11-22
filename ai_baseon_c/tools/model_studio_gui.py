"""Start Model Studio. Interpreter selection needs only the standard library and Tk."""

import argparse
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--choose-python", action="store_true")
    parser.add_argument("--check-environment", action="store_true")
    options, studio_args = parser.parse_known_args(argv)
    if options.choose_python:
        from tkinter import Tk, filedialog, messagebox
        root = Tk()
        root.withdraw()
        try:
            selected = filedialog.askopenfilename(parent=root, title="选择运行 Model Studio 的 Python 解释器")
            if not selected:
                return 0
            command = [selected, "-s", "-B", "-X", "utf8", str(Path(__file__).resolve())]
            try:
                check = subprocess.run([*command, "--check-environment"], capture_output=True,
                                       encoding="utf-8", errors="replace", timeout=90)
                if check.returncode:
                    messagebox.showerror("环境检查未通过", check.stderr.strip() or
                                         "所选解释器需要支持 Tk、NumPy 和 PyTorch CPU 推理。", parent=root)
                    return check.returncode
                if options.check_environment:
                    if sys.stdout:
                        print(check.stdout.strip())
                    return 0
                subprocess.Popen([*command, *studio_args])
                return 0
            except (OSError, subprocess.TimeoutExpired) as error:
                messagebox.showerror("无法启动解释器", str(error), parent=root)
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
    raise SystemExit(main())
