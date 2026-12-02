"""Safe AST-based arithmetic calculator tool with exponent DoS guard."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

from evoca.agent.tools.base import Tool, ToolResult

_BIN_OPS: dict[type[ast.operator], Callable[[float | int, float | int], float | int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _safe_eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.UnaryOp):
        val = _safe_eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000 or abs(left) > 10**12:
                raise ValueError("Exponent or base too large")
            res: int | float = left**right
            return res
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op_fn(left, right)
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


class CalculatorTool(Tool):
    name = "calculator"
    description = "Safely evaluate exact arithmetic expressions (+, -, *, /, //, %, **)."
    parameters_schema = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Arithmetic expression, e.g. '12345678 * 87654321'",
            }
        },
        "required": ["expression"],
    }

    def execute(self, args: dict[str, Any], context: dict[str, Any] | None = None) -> ToolResult:
        expr = str(args.get("expression", "")).strip()
        if not expr or len(expr) > 300:
            return ToolResult(output="Invalid expression length", ok=False)
        try:
            tree = ast.parse(expr, mode="eval")
            val = _safe_eval_node(tree)
            return ToolResult(output=str(val), ok=True)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(output=f"Calculator error: {exc}", ok=False)
