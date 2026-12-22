"""Tie Tk variable callbacks to the window or view that owns them."""

from collections.abc import Callable
import tkinter as tk


def bind_arm_compiler(owner, core: tk.StringVar, compiler: tk.StringVar) -> tuple[str, ...]:
    """Follow the selected ABI until the user supplies a custom toolchain path."""
    from arm_profiles import ARM_TARGETS, SCHEDULE_CORES

    initial = compiler.get()
    previous = initial

    def update(*_):
        nonlocal previous
        profile = ARM_TARGETS["cortex-" + core.get().lower()]
        suggestion = profile.compiler if profile.abi == "aapcs64" else initial
        if compiler.get() == previous:
            compiler.set(suggestion)
        previous = suggestion

    WriteTraces(owner).add(core, update)
    return tuple(key.upper() for key in SCHEDULE_CORES)


class WriteTraces:
    """Remove Tcl commands on the GUI thread when their owner is destroyed."""

    def __init__(self, owner: tk.Misc):
        self._tokens: list[tuple[tk.Variable, str]] = []

        def release(event: tk.Event) -> None:
            # A toplevel's bind tag also receives events from its descendants.
            if event.widget is owner:
                self.clear()

        owner.bind("<Destroy>", release, add="+")

    def add(self, variable: tk.Variable, callback: Callable) -> None:
        self._tokens.append((variable, variable.trace_add("write", callback)))

    def clear(self) -> None:
        for variable, token in self._tokens:
            variable.trace_remove("write", token)
        self._tokens.clear()
