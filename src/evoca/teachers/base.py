"""Base interfaces and data contracts for external teacher backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from evoca.core.types import UsageStats

TeacherRole = Literal["proposer", "judge", "generator"]


class TeacherReply(BaseModel):
    text: str
    parsed: dict[str, Any] | None = None
    usage: UsageStats = Field(default_factory=UsageStats)
    latency_s: float = 0.0
    model: str = ""
    backend: str = ""
    cached: bool = False


class TeacherBackend(ABC):
    """Abstract base class for external LLM/Agent teachers."""

    name: str
    model: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this backend can currently be invoked."""

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        role: TeacherRole = "proposer",
    ) -> TeacherReply:
        """Send prompt to the external teacher and return a TeacherReply."""
