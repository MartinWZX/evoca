"""Sandboxed Python execution tool delegating strictly to core.sandbox.run_python."""

from __future__ import annotations

from typing import Any

from evoca.agent.tools.base import Tool, ToolResult
from evoca.core.sandbox import run_python


class PythonExecTool(Tool):
    name = "python_exec"
    description = (
        "Execute pure Python snippet inside an isolated AST-checked sandbox and return stdout."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to run; print() the computed result.",
            }
        },
        "required": ["code"],
    }

    def execute(self, args: dict[str, Any], context: dict[str, Any] | None = None) -> ToolResult:
        code = str(args.get("code", ""))
        if not code.strip():
            return ToolResult(output="Empty code", ok=False)
        res = run_python(code, timeout=8, mem_mb=512)
        if res.ok:
            return ToolResult(output=res.stdout.strip() or "(no output)", ok=True)
        return ToolResult(output=f"Sandbox error: {res.violation or res.stderr[:300]}", ok=False)
