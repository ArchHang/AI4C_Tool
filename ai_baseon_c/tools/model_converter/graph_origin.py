"""Optional per-import source locations, never serialized in a graph."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from typing import Iterator


class ForwardPath:
    """Observe one source file during FX capture, without replacing a debugger."""

    def __init__(self, source: Path):
        self.filename = source.name
        # Imports via a junction, symlink or Windows short path can retain the
        # original spelling. Resolve once, outside the per-call trace hook.
        self._paths = {os.path.normcase(str(source)), os.path.normcase(str(source.resolve()))}
        self._stack: list[int] = []
        self.lines: set[int] = set()
        self.complete = False

    @property
    def location(self) -> str | None:
        if self._stack:
            return f"{self.filename}:{self._stack[-1]}"
        return None

    def _on_call(self, frame, event, arg):
        if event != "call":
            return None
        filename = frame.f_code.co_filename
        if os.path.normcase(filename) not in self._paths:
            return None
        self._stack.append(frame.f_lineno)
        return self._on_line

    def _on_line(self, frame, event, arg):
        if event == "line":
            self._stack[-1] = frame.f_lineno
            self.lines.add(frame.f_lineno)
        elif event == "return":
            self._stack.pop()

    @contextmanager
    def observe(self) -> Iterator[None]:
        """Restrict line evidence to this thread and this symbolic forward."""
        self.complete = False
        self.lines.clear()
        if sys.gettrace() is not None:
            yield
            return
        observer = self._on_call
        try:
            sys.settrace(observer)
        except (PermissionError, RuntimeError):
            yield
            return
        try:
            yield
            self.complete = sys.gettrace() is observer and bool(self.lines)
        finally:
            if sys.gettrace() is observer:
                sys.settrace(None)
            self._stack.clear()
