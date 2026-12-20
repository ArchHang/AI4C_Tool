"""Stage a complete conversion before publishing it to a local directory."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time

from library_sources import LIBRARY, matches_runtime_sources
from .schema import ConversionError


def _runtime_conflict(detail):
    return ConversionError(f"{detail}. Existing runtime preserved; choose a new export directory.")


def _check_export_root(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        info = None
    if info is not None:
        # On Windows 3.10 an NTFS junction has a mount-point tag but is_symlink() is false.
        junction = os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
        if stat.S_ISLNK(info.st_mode) or junction:
            raise ConversionError(f"Export destination redirects elsewhere: {path}")
    if path.resolve() != path:
        raise ConversionError(f"Export destination redirects elsewhere: {path}")


def _move(source, destination, *, replace=True):
    """Windows may briefly deny a rename just after newly generated files have closed."""
    operation = source.replace if replace else source.rename
    for delay in (0.02, 0.05, 0.1):
        try:
            return operation(destination)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    return operation(destination)


def _runtime_inventory(previous):
    """Allow only documented bundle paths which still map to maintained library sources."""
    owned_dirs = set()
    hashes = {}
    for name, identity in previous["hashes"].items():
        if (not isinstance(name, str) or not re.fullmatch(r"(?:[a-z0-9_]+/)*[a-z0-9_]+\.[ch]", name)
                or not isinstance(identity, dict)
                or identity.get("canonical") not in (f"src/{name}", f"include/ai_baseon_c/{name}")
                or not (LIBRARY / identity["canonical"]).is_file()
                or not all(isinstance(identity.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", identity[key])
                           for key in ("canonical_sha256", "exported_sha256"))):
            raise _runtime_conflict(f"Unrecognized runtime inventory entry: {name}")
        relative = Path(name)
        hashes[relative] = identity["exported_sha256"]
        owned_dirs.update(relative.parents)
    return hashes, owned_dirs


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_runtime(destination, new_bundle):
    """Return whether the complete previous runtime directory is safe to replace or retire."""
    runtime = destination / "runtime"
    if runtime.is_symlink() or runtime.resolve() != runtime:
        raise _runtime_conflict(f"Runtime path redirects elsewhere: {runtime}")
    if not runtime.exists():
        return False
    manifest_path = destination / "manifest.json"
    old = None
    if manifest_path.exists():
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise _runtime_conflict("Existing manifest is not a regular file")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            old = manifest.get("bundled_runtime")
            # Self-contained operator graphs own model.c and model.h, never runtime/.
            if manifest.get("architecture") == "graph" and isinstance(old, dict) and old.get("sources") == []:
                old = None
            if old is not None:
                arch = manifest["architecture"]
                sources = old["sources"]
                if (manifest.get("format_version") != 1 or not matches_runtime_sources(arch, sources)
                        or not isinstance(old["hashes"], dict)
                        or not set(sources).issubset(old["hashes"])):
                    raise ValueError("unexpected runtime inventory")
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise _runtime_conflict("Could not verify the existing runtime manifest") from error
    if old is None and not new_bundle:
        return False  # A local runtime which was never part of an export belongs to its caller.
    if not runtime.is_dir():
        raise _runtime_conflict(f"Export requires a directory: {runtime}")
    if old is None:
        if any(runtime.iterdir()):
            raise _runtime_conflict(f"No previous manifest owns the contents of {runtime}")
        return True

    hashes, owned_dirs = _runtime_inventory(old)
    pending = [runtime]
    while pending:
        for item in pending.pop().iterdir():
            relative = item.relative_to(runtime)
            if item.is_symlink() or item.resolve() != item:
                raise _runtime_conflict(f"Runtime contains a redirected path: {relative}")
            if item.is_dir() and relative in owned_dirs:
                pending.append(item)
            elif relative not in hashes or not item.is_file():
                raise _runtime_conflict(f"Runtime contains an untracked entry: {relative}")
            elif _file_digest(item) != hashes[relative]:
                raise _runtime_conflict(f"Runtime source differs from the previous export: {relative}")
    return True


def _merge_export(staging, destination, backup):
    """Refresh generated files in place, preserving unrelated files and rolling back on error."""
    lock = destination / ".model-converter.lock"
    try:
        lock_stream = lock.open("x")
    except FileExistsError as error:
        raise ConversionError(f"Another export is publishing to {destination}") from error
    saved, installed = [], []
    try:
        has_runtime = _verify_runtime(destination, (staging / "runtime").is_dir())
        names = {item.name for item in staging.iterdir()}
        if has_runtime:
            names.add("runtime")
        backup.mkdir()
        # Install the manifest last. Readers needing a single-version snapshot should use a fresh directory.
        for name in sorted(names, key=lambda value: (value == "manifest.json", value)):
            source = staging / name
            target = destination / name
            if target.is_symlink() or target.resolve() != target:
                raise ConversionError(f"Export path redirects elsewhere: {target}")
            if target.exists():
                if name != "runtime" and not target.is_file():
                    raise ConversionError(f"Export requires a regular file: {target}")
                previous = backup / name
                _move(target, previous)
                saved.append((previous, target))
            if source.exists():
                _move(source, target)
                installed.append((target, source))
    except BaseException:
        for target, source in reversed(installed):
            _move(target, source)
        for previous, target in reversed(saved):
            _move(previous, target)
        raise
    finally:
        lock_stream.close()
        lock.unlink()


@contextmanager
def staged_export(path, *, allow_existing=False):
    """Publish new packages by rename; CLI refreshes can also update an existing directory."""
    requested = Path(path).expanduser()
    # Windows can resolve a missing suffix twice when another worker creates
    # the shared parent mid-lookup. Resolve only the existing parent strictly.
    # Keep the final component intact to check for links before and after work.
    requested.parent.mkdir(parents=True, exist_ok=True)
    parent = requested.parent.resolve(strict=True)
    destination = Path(os.path.normpath(parent / requested.name))
    _check_export_root(destination)
    if destination.exists() and (not allow_existing or not destination.is_dir()):
        raise ConversionError(f"Export destination already exists or is unsuitable: {destination}")
    # IDEs may recursively discover *.c in an existing package; keep all staging and backups outside it.
    with tempfile.TemporaryDirectory(prefix=".studio-export-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "package"
        staging.mkdir()
        yield staging
        _check_export_root(destination)
        if destination.exists():
            if not allow_existing or not destination.is_dir():
                raise ConversionError(f"Export destination appeared during conversion: {destination}")
            _merge_export(staging, destination, Path(temporary) / "previous")
        else:
            _move(staging, destination, replace=False)
