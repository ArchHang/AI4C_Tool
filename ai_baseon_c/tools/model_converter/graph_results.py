"""Project PyTorch (values, indices) results onto a single existing IR value."""

from __future__ import annotations

import builtins
from dataclasses import dataclass
import operator
from typing import Any

from torch.fx import Node

from .model_types import ConversionError


@dataclass(frozen=True)
class _ValuePair:
    ref: int
    named: bool


def _field(source: Node, user: Node, named: bool) -> int:
    """Recognize only exact selectors, never slices or tensor indices."""
    if (user.op == "call_function" and len(user.args) == 2
            and user.args[0] is source and not user.kwargs):
        key = user.args[1]
        if user.target is operator.getitem and type(key) is int:
            if -2 <= key < 2:
                return key % 2
        if named and user.target is builtins.getattr:
            if key in ("values", "indices"):
                return int(key == "indices")
    raise ConversionError(
        "Expected a values/indices pair selector. Only the values tensor "
        "can be exported, not the entire tuple or a dynamic selection."
    )


def bind_pair(ctx: Any, node: Node, *, named: bool) -> None:
    """Check every consumer before dropping indices from a deployment graph."""
    aliases = 0
    for user in node.users:
        if _field(node, user, named) == 0:
            aliases += 1
        elif user.users:
            # Unpacking 'values, _' produces an unused getitem(1) in FX.
            raise ConversionError(
                "The model reads indices from a values/indices pair. "
                "An integer index output is unsupported."
            )
    ref = ctx.refs[node]
    if aliases > 1:
        ctx.shared_values.add(ref)
    ctx.refs[node] = _ValuePair(ref, named)


def project_pair(ctx: Any, node: Node) -> bool:
    """Reuse the computed tensor for every value selector, with no extra copy."""
    if not node.args or not isinstance(node.args[0], Node):
        return False
    pair = ctx.refs.get(node.args[0])
    if not isinstance(pair, _ValuePair):
        return False
    if _field(node.args[0], node, pair.named) == 0:
        ctx.refs[node] = pair.ref
    return True
