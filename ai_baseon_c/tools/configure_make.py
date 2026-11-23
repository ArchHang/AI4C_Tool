"""Record Make flags and remove only validated, project-local build products."""

import argparse
import json
import os
from pathlib import Path
import sys


LIBRARY = Path(os.path.abspath(__file__)).parents[1]
RUNTIME_UNITS = ("cnn", "rnn", "lstm", "platform")
TEST_UNITS = tuple("test_" + name for name in (
    "kernels", "fused", "rnn", "lstm", "backend", "weight_cache", "folded_pool", "recurrent_compact"))
LEGACY_PRODUCTS = ("libai_baseon_c.a", *(name + ".o" for name in RUNTIME_UNITS),
                   *(name + ".exe" for name in TEST_UNITS))
BUILD_PRODUCTS = (*LEGACY_PRODUCTS, "build_config.json", *(name + ".o" for name in TEST_UNITS),
                  *(name + ".d" for name in (*RUNTIME_UNITS, *TEST_UNITS)))


def validated_directory(path):
    directory = Path(os.path.abspath(path))
    build_root = LIBRARY / "build"
    if directory == build_root or build_root not in directory.parents:
        raise ValueError("Build directory must be strictly below ai_baseon_c/build")
    if directory.resolve() != directory:
        raise ValueError("Build directory must not redirect through a symbolic link or junction")
    return directory


def clean_build(directory):
    """Remove Make outputs while preserving other files beside them."""
    for parent, names in ((directory, BUILD_PRODUCTS), (LIBRARY, LEGACY_PRODUCTS)):
        for name in names:
            path = parent / name
            if path.is_file() or path.is_symlink():
                path.unlink()
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--cflags", default="")
    parser.add_argument("--cppflags", default="")
    parser.add_argument("--arch-flags", default="")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    try:
        directory = validated_directory(args.directory)
    except ValueError as error:
        parser.error(str(error))
    if args.clean:
        clean_build(directory)
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    configuration = {"cc": args.cc, "cflags": args.cflags,
                     "cppflags": args.cppflags, "arch_flags": args.arch_flags}
    text = json.dumps(configuration, indent=2, sort_keys=True) + "\n"
    path = directory / "build_config.json"
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
