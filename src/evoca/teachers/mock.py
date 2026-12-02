"""Deterministic scripted mock teacher for offline CI and unit tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from evoca.core.types import UsageStats
from evoca.teachers.base import TeacherBackend, TeacherReply, TeacherRole


class MockTeacher(TeacherBackend):
    """Scripted teacher backend returning deterministic replies."""

    def __init__(
        self,
        replies: list[str | dict[str, Any]] | None = None,
        responder: Callable[[str, type[BaseModel] | None, TeacherRole], str | dict[str, Any]]
        | None = None,
        model: str = "mock-teacher-v1",
        name: str = "mock",
    ) -> None:
        self.name = name
        self.model = model
        self._replies = list(replies or [])
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        return True

    async def complete(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        role: TeacherRole = "proposer",
    ) -> TeacherReply:
        self.calls.append({"prompt": prompt, "schema": schema, "role": role})
        if self._responder is not None:
            raw = self._responder(prompt, schema, role)
        elif self._replies:
            raw = self._replies.pop(0)
        else:
            raw = {"ok": True, "rationale": "mock default"}

        if isinstance(raw, dict):
            return TeacherReply(
                text=json.dumps(raw, ensure_ascii=False),
                parsed=raw,
                usage=UsageStats(input_tokens=100, output_tokens=50, total_tokens=150),
                latency_s=0.01,
                model=self.model,
                backend=self.name,
            )
        return TeacherReply(
            text=str(raw),
            usage=UsageStats(input_tokens=100, output_tokens=50, total_tokens=150),
            latency_s=0.01,
            model=self.model,
            backend=self.name,
        )
