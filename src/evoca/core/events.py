"""Structured event definitions for evolution tracking and dashboard streaming."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class EvolutionEvent(BaseModel):
    run_id: str
    stage: str
    iteration: int
    event_type: str
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
