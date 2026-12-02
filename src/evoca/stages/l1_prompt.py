"""L1 stage: External-teacher-driven PromptBundle evolution with Pareto merge."""

from __future__ import annotations

import json
import uuid

from pydantic import BaseModel

from evoca.agent.harness import HarnessSpec
from evoca.agent.loop import AgentLoop
from evoca.agent.prompt import PromptBundle
from evoca.bench.runner import BenchmarkRunner
from evoca.bench.tasks import SuiteName, Task
from evoca.core.gate import PairedBootstrapGate
from evoca.core.types import (
    Candidate,
    EvalResult,
    GateDecision,
    ProposalContext,
    SplitName,
    StageName,
)
from evoca.local.client import LocalLLM
from evoca.local.fake import FakeLocalLLM
from evoca.teachers.router import TeacherRouter, render_prompt


class L1ProposalSchema(BaseModel):
    analysis: str
    new_bundle: PromptBundle
    rationale: str


class L1PromptStage:
    """Evolves PromptBundle (system prompt, rules, few-shot, output format) on local LLM."""

    name: StageName = "l1"

    def __init__(
        self,
        router: TeacherRouter,
        client: LocalLLM | FakeLocalLLM,
        harness: HarnessSpec | None = None,
        concurrency: int = 8,
        suites: list[SuiteName] | None = None,
        custom_splits: dict[SplitName, list[Task]] | None = None,
        gate: PairedBootstrapGate | None = None,
        champion_yaml_path: str = "artifacts/l1/champion.yaml",
    ) -> None:
        self.router = router
        self.client = client
        self.harness = harness or HarnessSpec(mode="direct", max_tokens=512)
        self.runner = BenchmarkRunner(concurrency=concurrency)
        self.agent = AgentLoop(client)
        self.suites = suites
        self.custom_splits = custom_splits
        self.gate = gate or PairedBootstrapGate(
            min_delta=0.01,
            bootstrap_samples=1000,
            bootstrap_prob=0.90,
            max_holdout_regression=0.02,
        )
        self.champion_yaml_path = champion_yaml_path

    def initial_candidate(self) -> Candidate:
        bundle = PromptBundle(
            system_prompt="You are a helpful assistant.",
            rules=[],
            few_shot=[],
            output_format="",
        )
        return Candidate(
            id="l1-baseline",
            stage="l1",
            parent_ids=[],
            payload=bundle.model_dump(),
            created_by="baseline",
            rationale="L1 初始极简基线提示词（无格式与推理规则）",
        )

    async def propose(self, ctx: ProposalContext) -> list[Candidate]:
        primary_parent = ctx.parents[0] if ctx.parents else ctx.champion
        is_merge = ctx.iteration % 3 == 0 and len(ctx.parents) >= 2
        second_parent_json = (
            json.dumps(ctx.parents[1].payload, ensure_ascii=False, indent=2) if is_merge else None
        )
        prompt = render_prompt(
            "l1_propose.j2",
            iteration=ctx.iteration,
            mode="merge" if is_merge else "mutate",
            champion_score=round(ctx.champion_eval.mean, 4) if ctx.champion_eval else 0.0,
            parent_bundle_json=json.dumps(primary_parent.payload, ensure_ascii=False, indent=2),
            second_parent_json=second_parent_json,
            failed_traces=ctx.failed_traces[:8],
            pareto_summary=json.dumps(ctx.pareto_summary, ensure_ascii=False),
        )
        parsed, reply = await self.router.complete_structured(
            prompt,
            schema=L1ProposalSchema,
            role="proposer",
        )
        parent_ids = [primary_parent.id]
        if is_merge:
            parent_ids.append(ctx.parents[1].id)
        return [
            Candidate(
                id=f"l1-iter{ctx.iteration}-{uuid.uuid4().hex[:6]}",
                stage="l1",
                parent_ids=parent_ids,
                payload=parsed.new_bundle.model_dump(),
                created_by=reply.model,
                rationale=f"[{'merge' if is_merge else 'mutate'}] {parsed.rationale}",
            )
        ]

    async def apply(self, candidate: Candidate) -> Candidate:
        # Validate payload schema cleanly
        PromptBundle.model_validate(candidate.payload)
        return candidate

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult:
        bundle = PromptBundle.model_validate(candidate.payload)

        async def _solve(task: Task) -> str:
            return await self.agent.run_task(task, bundle, self.harness)

        if self.custom_splits is not None and split in self.custom_splits:
            return await self.runner.evaluate_tasks(
                candidate.id, split, self.custom_splits[split], _solve
            )
        return await self.runner.evaluate_split(candidate.id, split, _solve, suites=self.suites)

    def check_gate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision:
        return self.gate.evaluate(candidate_dev, champion_dev, candidate_holdout, champion_holdout)

    async def promote(self, candidate: Candidate, eval_result: EvalResult) -> None:
        bundle = PromptBundle.model_validate(candidate.payload)
        bundle.save_yaml(self.champion_yaml_path)
