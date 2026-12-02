"""Live integration test calling agy CLI teacher for structured JSON."""

from __future__ import annotations

import shutil
import uuid

import pytest
from pydantic import BaseModel

from evoca.core.budget import BudgetTracker
from evoca.teachers.cache import TeacherCache
from evoca.teachers.cli_agent import CliAgentTeacher
from evoca.teachers.router import TeacherRouter


class _PingSchema(BaseModel):
    ok: bool
    summary: str


@pytest.mark.teacher
async def test_live_agy_structured_json() -> None:
    if shutil.which("agy") is None:
        pytest.skip("agy CLI not installed")

    cache_rel = f"runs/test_live_agy_{uuid.uuid4().hex[:6]}.db"
    cache = TeacherCache(db_path=cache_rel)
    try:
        teacher = CliAgentTeacher(
            name="agy_carbon_test",
            preset="agy",
            command="agy",
            model="gemini-4-carbon-low",
            timeout_seconds=60,
            sandbox=True,
        )
        router = TeacherRouter(
            backends={"agy_carbon": teacher},
            roles={"proposer": ["agy_carbon"]},
            cache=cache,
            budget=BudgetTracker(max_calls=3, max_tokens=100_000),
            use_cache=False,
        )
        parsed, reply = await router.complete_structured(
            "Reply with JSON ok=true and a short 3-word summary.",
            schema=_PingSchema,
            role="proposer",
        )
        assert parsed.ok is True
        assert len(parsed.summary) > 0
        assert reply.usage.total_tokens > 0
    finally:
        cache.db_path.unlink(missing_ok=True)
