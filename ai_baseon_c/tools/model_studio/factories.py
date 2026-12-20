"""Discover possible training entry points without importing the training project."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from .i18n import message as tr


@dataclass(frozen=True)
class SourceFinding:
    """Static review item, with a line number independent of its UI text."""

    line: int
    detail: str
    declaration: bool = False


@dataclass(frozen=True)
class SourceInfo:
    """Candidates and review hints, never a claim that an operator runs."""

    project: Path
    module: str
    candidates: tuple[str, ...]
    findings: tuple[SourceFinding, ...]

    @property
    def hints(self) -> tuple[str, ...]:
        return tuple(tr("第 {0} 行   {1}", item.line, item.detail) for item in self.findings)

    def path_checks(self, filename: str, lines: set[int], complete: bool,
                    check: dict) -> list[dict]:
        """Only a completed, observed trace can rule out an unvisited line."""
        rows = []
        blocked = None
        if check["status"] == "failed":
            blocked = check.get("location")
            rows.append(dict(status="blocked", location=blocked,
                             detail=check["detail"]))
        for item in self.findings:
            location = f"{filename}:{item.line}"
            if location == blocked:
                continue
            if item.declaration:
                status = "info"
            elif not complete:
                status = "potential"
            elif item.line in lines:
                status = "info"
            else:
                status = "inactive"
            rows.append(dict(status=status, location=location,
                             detail=item.detail))
        return rows

    def report(self, filename: str) -> dict:
        """Describe exactly the evidence available without executing user code."""
        count = len(self.candidates)
        candidates = tr("{0} 个候选，最多展示 20 个。\n", count) + "\n".join(self.candidates[:20])
        return {
            "title": tr("源码检查 · 未执行训练代码"),
            "file": filename,
            "action": tr("仅扫描当前文件。请核对入口和实际执行路径，最终以运行检查为准。"),
            "checks": [
                {"name": tr("解析 Python 源码"), "status": "passed", "detail": self.module},
                {"name": tr("模型入口"), "status": "review" if count else "needs_input",
                 "detail": candidates if count else tr("未找到明显的无参入口，可手动填写。")},
                {"name": tr("权重匹配和前向图"), "status": "not_run",
                 "detail": tr("本次未导入模型，也没有验证张量形状或算子是否支持转换。")},
            ],
            "source_hints": list(self.hints),
        }


def _no_required_arguments(node: ast.FunctionDef, *, method: bool = False) -> bool:
    args = node.args
    required = len(args.posonlyargs) + len(args.args) - len(args.defaults)
    return required <= int(method) and None not in args.kw_defaults


def _candidate(node: ast.stmt) -> bool:
    if isinstance(node, ast.FunctionDef):
        return not node.name.startswith("_") and _no_required_arguments(node)
    if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
        return False
    methods = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
    is_model = "forward" in methods or any(
        getattr(base, "attr", None) == "Module" or getattr(base, "id", None) == "Module"
        for base in node.bases)
    return is_model and ("__init__" not in methods or
                         _no_required_arguments(methods["__init__"], method=True))


def _call_hint(node: ast.Call) -> SourceFinding | None:
    name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
    if name == "MultiheadAttention":
        return SourceFinding(node.lineno, tr("声明了多头注意力。仅在前向调用时才会阻塞转换。"), True)
    if name in ("max", "min") and isinstance(node.func, ast.Attribute):
        if node.args or any(k.arg in ("dim", "axis") for k in node.keywords):
            return SourceFinding(
                node.lineno, tr("{0} 沿固定轴归约时可取数值。使用索引或返回整个结果会阻塞转换。", name))
    if name in ("MaxPool1d", "MaxPool2d", "AdaptiveMaxPool1d", "AdaptiveMaxPool2d",
                "max_pool1d", "max_pool2d", "adaptive_max_pool1d", "adaptive_max_pool2d"):
        if any(k.arg == "return_indices" and isinstance(k.value, ast.Constant)
               and k.value.value is True for k in node.keywords):
            return SourceFinding(node.lineno, tr("最大池化可保留数值，暂不支持使用索引。"),
                                 name[0].isupper())
    if name in ("matmul", "bmm"):
        return SourceFinding(node.lineno, tr("请核对 {0} 调用。当前没有对应的矩阵乘法规则。", name))
    return None


def _source_hints(tree: ast.Module) -> tuple[SourceFinding, ...]:
    hints = []
    shape_names = ("dim", "size", "shape", "ndim", "ndimension", "numel", "nelement")
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            if any(isinstance(expr, ast.Attribute) and expr.attr in shape_names
                   for expr in ast.walk(node.test)):
                hints.append(SourceFinding(
                    node.lineno, tr("固定尺寸可在转换时判断。改变输入形状后需要重新生成模型。")))
        elif isinstance(node, ast.Call):
            hint = _call_hint(node)
            if hint:
                hints.append(hint)
        if len(hints) >= 20:
            break
    return tuple(sorted(set(hints), key=lambda item: (item.line, item.detail)))


def inspect_source(file: Path) -> SourceInfo:
    """Read just the selected UTF-8 source. Nothing in it is imported or run."""
    path = file.resolve()
    if not path.is_file() or path.suffix.lower() != ".py":
        raise ValueError(tr("请选择定义模型的 Python 文件（.py）。"))
    parts = [] if path.name == "__init__.py" else [path.stem]
    project = path.parent
    while (project / "__init__.py").is_file() and project.parent != project:
        parts.insert(0, project.name)
        project = project.parent
    if not parts or not all(part.isidentifier() for part in parts):
        raise ValueError(tr("文件或包名无法用 Python 导入。请手动指定可导入的模块和入口。"))
    module = ".".join(parts)
    limit = 2 * 1024 * 1024
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(tr("源码超过 2 MiB，请手动填写模型入口。"))
    try:
        tree = ast.parse(data.decode("utf-8-sig"), filename=path.name)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(tr("无法分析源码，请检查 UTF-8 编码和语法或手动填写入口。\n{0}", exc)) from exc
    entries = tuple(dict.fromkeys(f"{module}:{item.name}" for item in tree.body if _candidate(item)))
    return SourceInfo(project, module, entries, _source_hints(tree))
