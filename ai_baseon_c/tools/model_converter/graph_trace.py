"""Specialize only tensor dimensions proved by the fixed deployment graph."""

from __future__ import annotations

from math import prod
import operator
from typing import Any

import torch
from torch.fx import Node, Proxy, Tracer

from .graph_ir_capture import capture_call
from .graph_origin import ForwardPath
from .model_types import ConversionError


def lower_node(context: Any, node: Node, root: torch.nn.Module) -> None:
    """Attach the original call site to both shape and final lowering errors."""
    try:
        capture_call(context, node, root)
    except (ConversionError, ValueError, TypeError, IndexError, KeyError) as exc:
        error = ConversionError(f"{node.name} ({node.target}): {exc}")
        error.source_location = node.meta.get("ai4c_origin")
        raise error from exc


class _TensorProxy(Proxy):
    """Keep tensor data symbolic, including comparisons and in-place writes."""

    def __iadd__(self, other):
        return self.tracer.create_proxy(
            "call_function", operator.iadd, (self, other), {})

    def __isub__(self, other):
        return self.tracer.create_proxy(
            "call_function", operator.isub, (self, other), {})

    def __imul__(self, other):
        return self.tracer.create_proxy(
            "call_function", operator.imul, (self, other), {})

    @property
    def shape(self) -> torch.Size:
        return self.tracer.shape_of(self.node)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return self.ndim

    def ndimension(self) -> int:
        return self.ndim

    def size(self, dim: int | None = None) -> torch.Size | int:
        shape = self.shape
        if dim is None:
            return shape
        if type(dim) is not int or not -len(shape) <= dim < len(shape):
            raise ConversionError("size() needs a valid constant dimension")
        return shape[dim]

    def numel(self) -> int:
        return prod(self.shape)

    def nelement(self) -> int:
        return self.numel()

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def values(self) -> Proxy:
        # FX normally creates a lazy Attribute proxy here. Materialize the
        # selector so that a subsequent .shape still uses our shape rules.
        return self.tracer.create_proxy(
            "call_function", getattr, (self, "values"), {}
        )


class ShapeTracer(Tracer):
    """Resolve shape queries on demand with the normal graph lowering rules.

    Only the shape context is provisional. The caller must lower the final
    graph again when all alias, index and mutation consumers are known.
    """

    def __init__(self, shape_context: Any, path: ForwardPath | None = None):
        super().__init__()
        self._context = shape_context
        self._path = path
        self._seen: set[Node] = set()
        self._inferring = False

    def create_node(self, *args, **kwargs) -> Node:
        node = super().create_node(*args, **kwargs)
        if self._path is not None and self._path.location:
            node.meta["ai4c_origin"] = self._path.location
        return node

    def proxy(self, node: Node) -> Proxy:
        return _TensorProxy(node, self)

    def getattr(self, attr: str, attr_val: Any, parameter_proxy_cache: dict):
        # FX intercepts module.weight while tracing. The shape checker must
        # inspect the actual constant, without appending get_attr nodes.
        if self._inferring:
            return attr_val
        return super().getattr(attr, attr_val, parameter_proxy_cache)

    def create_proxy(self, kind, target, args, kwargs, *extra, **options):
        if kind == "call_function" and target is torch.numel:
            if len(args) == 1 and not kwargs:
                source = args[0]
            elif not args and set(kwargs) == {"input"}:
                source = kwargs["input"]
            else:
                raise ConversionError("numel() expects one tensor")
            if isinstance(source, Proxy):
                return prod(self.shape_of(source.node))
        return super().create_proxy(kind, target, args, kwargs, *extra, **options)

    def shape_of(self, node: Node) -> torch.Size:
        """Return immutable dimensions without executing any example tensor."""
        ctx = self._context
        if self._inferring:
            raise ConversionError("A shape depends on an unresolved tensor")
        self._inferring = True
        try:
            self._infer_dependencies(node)
        finally:
            self._inferring = False
        value = ctx.constants.get(node)
        if isinstance(value, torch.Tensor):
            return torch.Size(value.shape)
        return torch.Size(ctx.shape(ctx.tensor(node)))

    def _infer_dependencies(self, target: Node) -> None:
        # Visit only predecessors, once per trace. Iteration also works for
        # very deep chains of convolutions with a single final shape query.
        stack = [target]
        while stack:
            node = stack[-1]
            if node in self._seen:
                stack.pop()
                continue
            missing = [dep for dep in node.all_input_nodes if dep not in self._seen]
            if missing:
                stack.extend(reversed(missing))
                continue
            if node.op == "placeholder":
                self._context.refs[node] = -1
            else:
                lower_node(self._context, node, self.root)
            self._seen.add(node)
            stack.pop()
