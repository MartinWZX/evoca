"""Core data contracts and stage protocols for the EVOCA evolution engine."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

StageName = Literal["l1", "l2", "l3", "l4", "l5"]
SplitName = Literal["train", "minibatch", "dev", "holdout"]


class UsageStats(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0


class Candidate(BaseModel):
    id: str
    stage: StageName
    parent_ids: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_by: str = "baseline"
    rationale: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvalResult(BaseModel):
    candidate_id: str
    split: SplitName
    per_task: dict[str, float] = Field(default_factory=dict)
    mean: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)
    traces_path: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class GateDecision(BaseModel):
    passed: bool
    reason: str
    dev_delta: float = 0.0
    bootstrap_prob: float = 0.0
    holdout_delta: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class ProposalContext(BaseModel):
    stage: StageName
    iteration: int
    champion: Candidate
    champion_eval: EvalResult | None = None
    parents: list[Candidate] = Field(default_factory=list)
    parent_evals: list[EvalResult] = Field(default_factory=list)
    failed_traces: list[dict[str, Any]] = Field(default_factory=list)
    pareto_summary: list[dict[str, Any]] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class Proposer(Protocol):
    async def propose(self, ctx: ProposalContext) -> list[Candidate]: ...


@runtime_checkable
class Applier(Protocol):
    async def apply(self, candidate: Candidate) -> Candidate: ...


@runtime_checkable
class Evaluator(Protocol):
    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult: ...


@runtime_checkable
class Stage(Protocol):
    name: StageName

    def initial_candidate(self) -> Candidate: ...

    async def propose(self, ctx: ProposalContext) -> list[Candidate]: ...

    async def apply(self, candidate: Candidate) -> Candidate: ...

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult: ...

    def check_gate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision: ...

    async def promote(self, candidate: Candidate, eval_result: EvalResult) -> None: ...
