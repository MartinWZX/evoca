"""Anthropic Messages API teacher backend."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
from pydantic import BaseModel

from evoca.core.types import UsageStats
from evoca.teachers.base import TeacherBackend, TeacherReply, TeacherRole


class AnthropicTeacher(TeacherBackend):
    """Async httpx client for the Anthropic Messages API."""

    def __init__(
        self,
        name: str,
        model: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        timeout_seconds: int = 120,
    ) -> None:
        self.name = name
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        return bool(os.environ.get(self.api_key_env))

    async def complete(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        role: TeacherRole = "proposer",
    ) -> TeacherReply:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing API key env var: {self.api_key_env}")

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        started = time.monotonic()
        async with httpx.AsyncClient(timeout=float(self.timeout_seconds)) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        latency = time.monotonic() - started
        blocks = data.get("content", [])
        text = "".join(
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )
        raw_usage = data.get("usage", {}) or {}
        in_tok = int(raw_usage.get("input_tokens", 0))
        out_tok = int(raw_usage.get("output_tokens", 0))
        return TeacherReply(
            text=text,
            usage=UsageStats(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
            latency_s=latency,
            model=self.model,
            backend=self.name,
        )
