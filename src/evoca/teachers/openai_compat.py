"""OpenAI-compatible HTTP teacher backend (works with OpenAI or Gemini OpenAI endpoint)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
from pydantic import BaseModel

from evoca.core.types import UsageStats
from evoca.teachers.base import TeacherBackend, TeacherReply, TeacherRole


class OpenAICompatTeacher(TeacherBackend):
    """Async httpx client for OpenAI-compatible chat completions APIs."""

    def __init__(
        self,
        name: str,
        model: str,
        base_url_env: str = "OPENAI_BASE_URL",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: int = 120,
    ) -> None:
        self.name = name
        self.model = model
        self.base_url_env = base_url_env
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
        base_url = os.environ.get(self.base_url_env, "https://api.openai.com/v1").rstrip("/")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            }

        started = time.monotonic()
        async with httpx.AsyncClient(timeout=float(self.timeout_seconds)) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        latency = time.monotonic() - started
        choices = data.get("choices", [])
        text = ""
        if choices:
            text = str(choices[0].get("message", {}).get("content", ""))
        raw_usage = data.get("usage", {}) or {}
        usage = UsageStats(
            input_tokens=int(raw_usage.get("prompt_tokens", 0)),
            output_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
        )
        return TeacherReply(
            text=text,
            usage=usage,
            latency_s=latency,
            model=self.model,
            backend=self.name,
        )
