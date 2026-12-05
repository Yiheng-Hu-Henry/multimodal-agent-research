"""Deterministic tools the agent can call."""

from __future__ import annotations

import ast
import operator
from typing import Callable, Dict, Tuple

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

KNOWN_FACTS: Dict[str, str] = {
    "shanghai": "Shanghai",
    "beijing": "Beijing",
    "tongji": "Tongji University",
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculator(expr: str) -> str:
    """Evaluate a basic arithmetic expression safely (no eval)."""
    value = _eval_node(ast.parse(expr.strip(), mode="eval"))
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


def word_count(text: str) -> str:
    """Count whitespace-separated tokens."""
    return str(len(text.split()))


def lookup(key: str) -> str:
    """Look up a fact in a tiny static table."""
    return KNOWN_FACTS.get(key.strip().lower(), "unknown")


TOOL_REGISTRY: Dict[str, Tuple[Callable[[str], str], str]] = {
    "calc": (calculator, "calc(<arithmetic expression>)"),
    "wc": (word_count, "wc(<text>)"),
    "lookup": (lookup, "lookup(<key>)"),
}


def call_tool(action: str) -> str:
    """Execute `name(arg)` and return the observation string."""
    if "(" not in action or not action.endswith(")"):
        raise ValueError(f"malformed tool call: {action!r}")
    name, arg = action.split("(", 1)
    name = name.strip()
    arg = arg[:-1]
    if name not in TOOL_REGISTRY:
        raise ValueError(f"unknown tool: {name!r}")
    func, _ = TOOL_REGISTRY[name]
    return func(arg)


def tool_help() -> str:
    return "\n".join(f"- {desc}" for _, desc in TOOL_REGISTRY.values())
