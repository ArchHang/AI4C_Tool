"""Allocate a fresh run directory without replacing earlier measurements."""

from contextlib import contextmanager
from pathlib import Path
import tempfile


@contextmanager
def fresh_run_directory(requested, default_parent):
    """Reserve a new/empty work directory for the duration of one verification or training run."""
    if requested is None:
        parent = Path(default_parent).absolute()
        parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    else:
        directory = Path(requested).absolute()
        directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".verification-run.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Output directory is in use: {directory}") from error
    try:
        if any(path != lock for path in directory.iterdir()):
            raise ValueError(f"Output directory is not empty: {directory}")
        yield directory
    finally:
        lock.unlink()
        if requested is None and not any(directory.iterdir()):
            directory.rmdir()
