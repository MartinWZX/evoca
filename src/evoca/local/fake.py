"""Deterministic FakeLocalLLM for verifying L1/L2/L3 evolution without GPU."""

from __future__ import annotations

import json
import re
from typing import Any

from evoca.core.types import UsageStats
from evoca.local.client import LocalResponse, ToolCallRequest

_BIG_MUL_RE = re.compile(r"(\d{6,})\s*\*\s*(\d{6,})")
_SIMPLE_ADD_RE = re.compile(r"(\d+)\s*\+\s*(\d+)")
_SIMPLE_MUL_RE = re.compile(r"(\d+)\s*\*\s*(\d+)")


class FakeLocalLLM:
    """Rule-based local LLM simulator proving prompt and tool-harness evolution."""

    def __init__(self, model: str = "evoca-fake") -> None:
        self.model = model

    def _extract_texts(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, str, list[dict[str, Any]]]:
        system_txt = ""
        user_parts: list[str] = []
        tool_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if isinstance(content, list):
                txt = " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            else:
                txt = str(content)
            if role == "system":
                system_txt += " " + txt
            elif role == "user":
                user_parts.append(txt)
            elif role == "tool":
                tool_msgs.append(m)
        return system_txt, "\n".join(user_parts), tool_msgs

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        model_override: str | None = None,
    ) -> LocalResponse:
        system_txt, user_txt, tool_msgs = self._extract_texts(messages)
        tool_names = {
            str(t.get("function", {}).get("name", "")) for t in (tools or []) if isinstance(t, dict)
        }

        has_format_rule = "final answer:" in system_txt.lower()
        has_cot_rule = "step by step" in system_txt.lower()

        # If a tool result already came back, format final answer from tool output.
        if tool_msgs:
            last_tool = str(tool_msgs[-1].get("content", "")).strip()
            prefix = "Step by step: used tool result. Final answer: " if has_format_rule else ""
            return LocalResponse(
                text=f"{prefix}{last_tool}",
                usage=UsageStats(input_tokens=40, output_tokens=15, total_tokens=55),
            )

        # Large-number multiplication requires the calculator tool!
        big_match = _BIG_MUL_RE.search(user_txt)
        if big_match:
            expr = f"{big_match.group(1)} * {big_match.group(2)}"
            if "calculator" in tool_names:
                return LocalResponse(
                    text="",
                    tool_calls=[
                        ToolCallRequest(
                            id="call_fake_calc",
                            name="calculator",
                            arguments=json.dumps({"expression": expr}),
                        )
                    ],
                    usage=UsageStats(input_tokens=40, output_tokens=20, total_tokens=60),
                )
            # Without calculator tool, fake model guesses wrong on large numbers.
            return LocalResponse(
                text="Final answer: 123456789" if has_format_rule else "probably 123456789",
                usage=UsageStats(input_tokens=30, output_tokens=10, total_tokens=40),
            )

        # Standard math tasks succeed ONLY when system prompt has both Final answer: and step by step.
        mul_match = _SIMPLE_MUL_RE.search(user_txt)
        add_match = _SIMPLE_ADD_RE.search(user_txt)
        if mul_match or add_match:
            if has_format_rule and has_cot_rule:
                if mul_match:
                    ans = int(mul_match.group(1)) * int(mul_match.group(2))
                else:
                    assert add_match is not None
                    ans = int(add_match.group(1)) + int(add_match.group(2))
                return LocalResponse(
                    text=f"Let's think step by step.\nComputed result = {ans}.\nFinal answer: {ans}",
                    usage=UsageStats(input_tokens=30, output_tokens=25, total_tokens=55),
                )
            return LocalResponse(
                text="I am not sure, maybe 0.",
                usage=UsageStats(input_tokens=20, output_tokens=8, total_tokens=28),
            )

        # Generic fallback echoing expected format if rule is present.
        if has_format_rule:
            return LocalResponse(
                text="Final answer: 0",
                usage=UsageStats(input_tokens=20, output_tokens=6, total_tokens=26),
            )
        return LocalResponse(
            text="0",
            usage=UsageStats(input_tokens=20, output_tokens=3, total_tokens=23),
        )
