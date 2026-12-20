"""Headless AI4C commands and local MCP entry point. No GUI or Torch on startup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    if sys.version_info < (3, 10):
        # Report this before importing converter modules that require Python 3.10.
        diagnostic = {"ok": False, "code": "python_version",
                      "message": f"AI4C requires Python 3.10+. Found {sys.version.split()[0]} "
                                 f"at {sys.executable}. Choose a project Python environment."}
        stream = sys.stderr if sys.argv[1:2] == ["mcp"] else sys.stdout
        print(json.dumps(diagnostic), file=stream)
        raise SystemExit(2)
    # Isolated Python (-I) intentionally drops the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai4c_agent import interface, runner


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise interface.RequestError(message)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"AI4C Tool {interface.VERSION}")
    commands = parser.add_subparsers(dest="action", required=True)
    actions = dict(interface.TOOLS, mcp="Serve local MCP over stdin/stdout.",
                   config="Print an MCP client configuration without modifying it.")
    for name, text in actions.items():
        cmd = commands.add_parser(name, help=text, description=text, allow_abbrev=False)
        explicit = name in ("mcp", "config")
        cmd.add_argument("--root", type=Path, required=explicit, default=Path.cwd(),
                         help="Allowed data directory." + ("" if explicit else " Default: current directory."))
        cmd.add_argument("--timeout-seconds", type=int, default=120,
                         help="Worker timeout in seconds, 1..900. Default: 120.")
        cmd.add_argument("--memory-mib", type=int, default=interface.DEFAULT_MEMORY,
                         help=f"Worker limit, 512..16384 MiB. Default: {interface.DEFAULT_MEMORY}.")
        if name == "config":
            cmd.add_argument("--format", choices=("codex", "json"), default="codex")
        if name not in interface.TOOLS:
            continue
        for key, field in interface.schema(name)["properties"].items():
            kwargs = {"help": field["description"], "default": argparse.SUPPRESS}
            if "enum" in field:
                kwargs["choices"] = field["enum"]
            if field["type"] == "boolean":
                kwargs["action"] = "store_true"
            elif field["type"] != "string":
                kwargs["type"] = int if field["type"] == "integer" else float
            option = key if key in ("checkpoint", "output_dir") else "--" + key.replace("_", "-")
            cmd.add_argument(option, **kwargs)
    return parser


def _config(engine: runner.Runner, style: str) -> None:
    command = str(Path(sys.executable).absolute())
    args = ["-I", "-B", str(Path(__file__).resolve()), "mcp", "--root", str(engine.root),
            "--timeout-seconds", str(engine.timeout), "--memory-mib", str(engine.memory_mib)]
    if style == "json":
        config = {"mcpServers": {"ai4c": {"command": command, "args": args}}}
        sys.stdout.buffer.write(interface.encode(config) + b"\n")
    else:
        toml = (f"[mcp_servers.ai4c]\ncommand = {json.dumps(command, ensure_ascii=False)}\n"
                f"args = {json.dumps(args, ensure_ascii=False)}\n"
                f"tool_timeout_sec = {engine.timeout + 15}\n")
        sys.stdout.buffer.write(toml.encode())


def main(argv: list[str] | None = None) -> int:
    """Return 0 on success, 3 on oversized plan, 2 on invalid or failed operations."""
    try:
        values = vars(_parser().parse_args(argv))
        action = values.pop("action")
        engine = runner.Runner(values.pop("root").resolve(strict=True),
                               values.pop("timeout_seconds"), values.pop("memory_mib"))
        if action == "config":
            _config(engine, values["format"])
            return 0
        if action == "mcp":
            from ai4c_agent import stdio

            return stdio.serve(engine)
        result = engine.run(action, values)
    except (interface.RequestError, OSError) as error:
        result = interface.failure("invalid_arguments", str(error))
    sys.stdout.buffer.write(interface.encode(result) + b"\n")
    if not result["ok"]:
        return 2
    return 0 if result.get("fits_budget", True) else 3


if __name__ == "__main__":
    raise SystemExit(main())
