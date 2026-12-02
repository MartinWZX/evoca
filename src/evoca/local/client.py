"""Async OpenAI-compatible local LLM client supporting multimodal images and tools."""

from __future__ import annotations

import base64
import mimetypes
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from evoca.core.types import UsageStats
from evoca.paths import project_root, safe_join


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: str


class LocalResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    raw: dict[str, Any] = Field(default_factory=dict)


def encode_image_data_url(image_path: str | Path) -> str:
    """Encode an image inside the project directory into a base64 data URL."""
    p = Path(image_path)
    resolved = safe_join(project_root(), p) if not p.is_absolute() else p.resolve()
    if not resolved.is_relative_to(project_root()):
        raise ValueError(f"Image path escapes project root: {resolved}")
    mime, _ = mimetypes.guess_type(str(resolved))
    mime_type = mime or "image/png"
    b64 = base64.b64encode(resolved.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def build_multimodal_user_message(
    text: str,
    image_paths: Sequence[str | Path] | None = None,
    max_pixels: int | None = None,
) -> dict[str, Any]:
    if not image_paths:
        return {"role": "user", "content": text}
    content: list[dict[str, Any]] = []
    for img in image_paths:
        url = encode_image_data_url(img)
        img_part: dict[str, Any] = {"type": "image_url", "image_url": {"url": url}}
        if max_pixels is not None:
            img_part["max_pixels"] = max_pixels
        content.append(img_part)
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


class LocalLLM:
    """Async client communicating with local vLLM / SGLang OpenAI-compatible server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "evoca-local",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        model_override: str | None = None,
    ) -> LocalResponse:
        payload: dict[str, Any] = {
            "model": model_override or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        async with httpx.AsyncClient(timeout=self.timeout_seconds, trust_env=False) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices", [])
        msg = choices[0].get("message", {}) if choices else {}
        text = str(msg.get("content") or "")
        raw_calls = msg.get("tool_calls") or []
        tool_calls = [
            ToolCallRequest(
                id=str(tc.get("id", f"call_{i}")),
                name=str(tc.get("function", {}).get("name", "")),
                arguments=str(tc.get("function", {}).get("arguments", "{}")),
            )
            for i, tc in enumerate(raw_calls)
            if isinstance(tc, dict)
        ]
        raw_usage = data.get("usage") or {}
        usage = UsageStats(
            input_tokens=int(raw_usage.get("prompt_tokens", 0)),
            output_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
        )
        return LocalResponse(text=text, tool_calls=tool_calls, usage=usage, raw=data)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        model_override: str | None = None,
    ) -> AsyncIterator[str]:
        payload: dict[str, Any] = {
            "model": model_override or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with (
            httpx.AsyncClient(timeout=self.timeout_seconds, trust_env=False) as client,
            client.stream("POST", f"{self.base_url}/chat/completions", json=payload) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                yield chunk
