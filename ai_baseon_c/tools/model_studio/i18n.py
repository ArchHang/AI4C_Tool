"""Presentation strings for the single Model Studio UI in this process.

Only registered messages and label maps are translated. Paths, tensor names,
option values, JSON keys and compiler command lines are never searched.
"""

import os
from pathlib import Path
import re
import tempfile


LANGUAGES = {"zh": "中文", "en": "English"}
_catalog: dict[str, str] = {}
_maps: list[tuple[dict, dict]] = []


def preference_path() -> Path:
    """Keep desktop preferences separate from projects and exported models."""
    folder = os.environ.get("APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME")
    base = Path(folder) if folder else Path.home() / ".config"
    return base / "AI4C" / "ModelStudio" / "language"


def read_language(path: Path) -> str:
    """Unconfigured, corrupt and unreadable settings all start in Chinese."""
    try:
        with path.open(encoding="ascii") as stream:
            value = stream.read(16).strip()
    except (OSError, UnicodeError):
        return "zh"
    return value if value in LANGUAGES else "zh"


def save_language(path: Path, value: str) -> None:
    """Publish only a validated language code, even with two open processes."""
    if value not in LANGUAGES:
        raise ValueError(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_text(value, encoding="ascii")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def tr(source: str, *values: object) -> str:
    """Translate a fixed template before formatting user-supplied values."""
    template = _catalog.get(source, source)
    return template.format(*values) if values else template


def diagnostic(error: Exception) -> str:
    """Localize known converter errors only. Preserve arbitrary backend text."""
    text = str(error)
    if not _catalog:
        return text
    if text in (
        "保留深度卷积后没有可量化算子，请选择 FP32 或关闭深度卷积保护。",
        "没有可用的 INT8 整数重定标连接。请检查分支、激活与池化条件。",
    ):
        return tr(text)

    prefix = "部署预算超限。"
    if not text.startswith(prefix):
        return text
    number = r"(\d+)"
    formats = (
        ("{0} 需 {1} B，可用 {2} B，超出 {3} B", ("(RAM|Flash)", number, number, number)),
        ("RAM 每实例需 {0} B，可连续分配 {1} B，缺 {2} B", (number, number, number)),
    )
    details = []
    for issue in text[len(prefix):].split("。"):
        for template, fields in formats:
            match = re.fullmatch(template.format(*fields), issue)
            if match:
                details.append(tr(template, *match.groups()))
                break
        else:
            return text
    return " ".join((tr(prefix), *details))


def _entry(value):
    if isinstance(value, tuple):
        return tuple(_entry(item) for item in value)
    return tr(value) if isinstance(value, str) else value


def _populate(target: dict, source: dict) -> None:
    target.clear()
    target.update((_entry(k), _entry(v)) for k, v in source.items())


def labels(source: dict) -> dict:
    """Keep imported label maps live across a language change."""
    target = {}
    _maps.append((target, source))
    _populate(target, source)
    return target


def set_language(value: str) -> None:
    """Select one UI language on the main thread between worker jobs."""
    if value not in LANGUAGES:
        raise ValueError(value)
    _catalog.clear()
    if value == "en":
        from .english import MESSAGES
        _catalog.update(MESSAGES)
    for target, source in _maps:
        _populate(target, source)


class Message(str):
    """A JSON-compatible report note retaining its template for redisplay."""

    def __new__(cls, template: str, *values: object):
        obj = super().__new__(cls, tr(template, *values))
        obj.template = template
        obj.values = values
        return obj

    def __getnewargs__(self):
        return (self.template, *self.values)


def message(template: str, *values: object) -> Message:
    """Create a note that can change language without rereading a checkpoint."""
    return Message(template, *values)


def refresh_notes(data):
    """Relocalize only marked fields of a cached report, preserving user data."""
    if isinstance(data, Message):
        return message(data.template, *(refresh_notes(v) for v in data.values))
    if isinstance(data, dict):
        for key, item in data.items():
            data[key] = refresh_notes(item)
    elif isinstance(data, list):
        for i, item in enumerate(data):
            data[i] = refresh_notes(item)
    return data
