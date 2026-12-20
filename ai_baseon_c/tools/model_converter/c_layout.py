"""Layout for the converter's own C fragments. Templates mark logical paragraphs.

Large parameter arrays use the streaming writer in emitter.py. Keeping them out
of this pass bounds temporary storage by graph size, independent of weight count.
"""

import re


COLUMN_LIMIT = 100
# Prefer commas in argument lists, then operators and finally the start of a call.
_BREAK = re.compile(r"(?<=,) +| +(?=(?:&&|\|\||==|!=|<=|>=|[+?:*/%-]) )|(?<= =) +")
_CALL = re.compile(r"\b[A-Za-z_]\w*\(")
_EXTRA_LINES = re.compile(r"\n{3,}")


def embedded_source(path):
    """Keep template provenance without declaring another Doxygen file in model.c."""
    source = path.read_text(encoding="utf-8")
    # Only repository templates are accepted. Never publish a local absolute path.
    header = re.match(r"/\*\*\s*(?:\*\s*)?@file[ \t]+[\w.-]+[ \t]*\n", source)
    if header:
        body = source[header.end():].replace("@brief ", "", 1)
        return f"/* 内嵌源码 {path.name}\n" + body
    return f"/* 内嵌源码 {path.name} */\n" + source


def _wrap_expression(line):
    """Wrap long calls, initializers and index expressions after substitution."""
    if len(line) <= COLUMN_LIMIT or line.lstrip().startswith(("/*", "* ", "//")):
        return line
    if '"' in line or "'" in line:
        return line

    indent = len(line) - len(line.lstrip())
    call = _CALL.search(line)
    # Align continued arguments when the opening parenthesis is near the left.
    # Deep calls and initializers use one continuation indent instead.
    column = indent + 4
    if call and call.end() <= 48 and " = {" not in line:
        longest = max(map(len, line[call.end():].split(", ")))
        if call.end() + longest + 1 <= COLUMN_LIMIT:  # allow a trailing comma
            column = call.end()
    continuation = " " * column
    parts = []
    while len(line) > COLUMN_LIMIT:
        start = len(line) - len(line.lstrip()) + 1
        cuts = [m.start() for m in _BREAK.finditer(line, start, COLUMN_LIMIT + 4)
                if m.start() <= COLUMN_LIMIT]
        commas = [i for i in cuts if line[i - 1] == ","]
        cut = (commas or cuts or [0])[-1]
        call = _CALL.search(line, 0, COLUMN_LIMIT)
        if call and cut < call.end() and not commas:
            cut = call.end()
        if not cut:
            break
        parts.append(line[:cut])
        line = continuation + line[cut:].lstrip()
    return "\n".join([*parts, line])


def render_c(*sections):
    """Separate sections once, including when optional templates are empty."""
    source = "\n\n".join(part.strip("\n") for part in sections if part)
    lines = []
    continued = False
    for raw in source.splitlines():
        line = raw.rstrip()
        directive = continued or line.lstrip().startswith("#")
        lines.append(line if directive else _wrap_expression(line))
        continued = directive and line.endswith("\\")
    return _EXTRA_LINES.sub("\n\n", "\n".join(lines)).strip("\n") + "\n"
