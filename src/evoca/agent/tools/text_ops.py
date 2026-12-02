"""Deterministic text & date utility tool (char_count, length, date_diff, regex_count)."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from evoca.agent.tools.base import Tool, ToolResult


class TextOpsTool(Tool):
    name = "text_ops"
    description = (
        "Perform exact string/date operations: op='char_count' (text, char), "
        "op='length' (text), op='date_diff' (date1, date2 in YYYY-MM-DD), "
        "or op='regex_count' (text, pattern)."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["char_count", "length", "date_diff", "regex_count"]},
            "text": {"type": "string"},
            "char": {"type": "string"},
            "pattern": {"type": "string"},
            "date1": {"type": "string"},
            "date2": {"type": "string"},
        },
        "required": ["op"],
    }

    def execute(self, args: dict[str, Any], context: dict[str, Any] | None = None) -> ToolResult:
        op = str(args.get("op", ""))
        try:
            if op == "char_count":
                text = str(args.get("text", ""))
                ch = str(args.get("char", ""))
                return ToolResult(output=str(text.count(ch)), ok=True)
            if op == "length":
                return ToolResult(output=str(len(str(args.get("text", "")))), ok=True)
            if op == "date_diff":
                d1 = date.fromisoformat(str(args.get("date1", "")).strip())
                d2 = date.fromisoformat(str(args.get("date2", "")).strip())
                return ToolResult(output=str(abs((d2 - d1).days)), ok=True)
            if op == "regex_count":
                text = str(args.get("text", ""))
                pat = str(args.get("pattern", ""))
                return ToolResult(output=str(len(re.findall(pat, text))), ok=True)
            return ToolResult(output=f"Unknown op: {op}", ok=False)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(output=f"text_ops error: {exc}", ok=False)
