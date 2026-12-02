"""Unit tests for M1 core engine, archive, gate, sandbox, gpu lease, budget, and teachers."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from pydantic import BaseModel

from evoca.core.archive import Archive
from evoca.core.budget import BudgetExceeded, BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.core.gate import ConstrainedGate, PairedBootstrapGate
from evoca.core.gpu import GpuLease, GpuLockTimeout
from evoca.core.sandbox import run_python
from evoca.core.types import (
    Candidate,
    EvalResult,
    GateDecision,
    ProposalContext,
    SplitName,
    StageName,
)
from evoca.teachers.cache import TeacherCache
from evoca.teachers.cli_agent import CliAgentTeacher, IntegrityViolationError
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter, render_prompt


class _ToyProposal(BaseModel):
    prompt_text: str
    rationale: str


class _ToyStage:
    name: StageName = "l1"

    def __init__(self, router: TeacherRouter) -> None:
        self.router = router
        self.gate = PairedBootstrapGate(min_delta=0.05, bootstrap_samples=200, bootstrap_prob=0.8)
        self.promoted: list[str] = []

    def initial_candidate(self) -> Candidate:
        return Candidate(
            id="l1-base",
            stage="l1",
            payload={"prompt_text": "Answer concisely."},
            created_by="baseline",
            rationale="initial baseline",
        )

    async def propose(self, ctx: ProposalContext) -> list[Candidate]:
        parsed, reply = await self.router.complete_structured(
            f"Improve prompt from {ctx.champion.payload['prompt_text']}",
            schema=_ToyProposal,
            role="proposer",
        )
        return [
            Candidate(
                id=f"l1-{uuid.uuid4().hex[:6]}",
                stage="l1",
                parent_ids=[ctx.champion.id],
                payload={"prompt_text": parsed.prompt_text},
                created_by=reply.model,
                rationale=parsed.rationale,
            )
        ]

    async def apply(self, candidate: Candidate) -> Candidate:
        return candidate

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult:
        txt = str(candidate.payload.get("prompt_text", ""))
        good = "step by step" in txt.lower() and "final answer:" in txt.lower()
        tasks = {f"t{i}": (1.0 if good else 0.2) for i in range(12)}
        return EvalResult(
            candidate_id=candidate.id,
            split=split,
            per_task=tasks,
            mean=sum(tasks.values()) / len(tasks),
        )

    def check_gate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision:
        return self.gate.evaluate(candidate_dev, champion_dev, candidate_holdout, champion_holdout)

    async def promote(self, candidate: Candidate, eval_result: EvalResult) -> None:
        self.promoted.append(candidate.id)


async def test_evolution_loop_promotes_improved_candidate(tmp_path: Path) -> None:
    db_rel = f"runs/test_m1_{uuid.uuid4().hex[:6]}.db"
    cache_rel = f"runs/test_cache_{uuid.uuid4().hex[:6]}.db"
    archive = Archive(db_path=db_rel)
    cache = TeacherCache(db_path=cache_rel)
    try:
        teacher = MockTeacher(
            replies=[
                {
                    "prompt_text": "Think step by step and end with Final answer: <val>",
                    "rationale": "Add step-by-step and output format rules",
                }
            ]
        )
        router = TeacherRouter(
            backends={"mock": teacher},
            roles={"proposer": ["mock"]},
            cache=cache,
            archive=archive,
            budget=BudgetTracker(max_calls=5, max_tokens=10_000),
        )
        stage = _ToyStage(router)
        loop = EvolutionLoop(archive)
        champ = await loop.run(stage, iterations=1, budget=router.budget)
        assert champ.id != "l1-base"
        assert "step by step" in champ.payload["prompt_text"].lower()
        assert len(stage.promoted) == 2  # baseline + improved
        history = archive.list_champion_history("l1")
        assert len(history) == 2
        assert history[-1]["mean_score"] == pytest.approx(1.0)
        events = archive.list_events(stage="l1")
        assert any(e.event_type == "promoted" for e in events)
    finally:
        archive.db_path.unlink(missing_ok=True)
        cache.db_path.unlink(missing_ok=True)


def test_paired_bootstrap_gate_and_constrained_gate() -> None:
    gate = PairedBootstrapGate(
        min_delta=0.05, bootstrap_samples=500, bootstrap_prob=0.9, max_holdout_regression=0.02
    )
    base_dev = EvalResult(
        candidate_id="base", split="dev", per_task={f"t{i}": 0.0 for i in range(20)}, mean=0.0
    )
    good_dev = EvalResult(
        candidate_id="good", split="dev", per_task={f"t{i}": 1.0 for i in range(20)}, mean=1.0
    )
    base_hold = EvalResult(candidate_id="base", split="holdout", per_task={"h1": 0.8}, mean=0.8)
    bad_hold = EvalResult(candidate_id="good", split="holdout", per_task={"h1": 0.5}, mean=0.5)

    assert gate.evaluate(good_dev, base_dev).passed is True
    assert gate.evaluate(good_dev, base_dev, bad_hold, base_hold).passed is False

    cgate = ConstrainedGate(min_throughput_gain=0.05, max_p95_ratio=1.5, max_quality_drop=0.02)
    c_base = EvalResult(
        candidate_id="b",
        split="dev",
        mean=0.8,
        metrics={"throughput_c8": 100.0, "p95_c8_s": 1.0, "quality_acc": 0.80},
    )
    c_good = EvalResult(
        candidate_id="g",
        split="dev",
        mean=0.79,
        metrics={"throughput_c8": 120.0, "p95_c8_s": 1.1, "quality_acc": 0.79},
    )
    assert cgate.evaluate(c_good, c_base).passed is True


def test_sandbox_safety_and_execution() -> None:
    ok_res = run_python("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\nprint('ok')")
    assert ok_res.ok is True
    assert "ok" in ok_res.stdout

    for bad_code in [
        "import subprocess\nsubprocess.run(['ls'])",
        "import socket",
        "import os\nos.system('echo hi')",
        "eval('1+1')",
        "p = '/etc/passwd'",
        "p = '../secret'",
    ]:
        res = run_python(bad_code)
        assert res.ok is False
        assert res.violation is not None

    timeout_res = run_python("while True:\n    pass\n", timeout=1)
    assert timeout_res.ok is False
    assert timeout_res.timed_out is True


def test_gpu_lease_lock_and_release() -> None:
    lock_rel = f"runs/test_gpu_{uuid.uuid4().hex[:6]}.lock"
    lease1 = GpuLease(owner="test1", timeout_seconds=0.3, lock_path=lock_rel)
    lease2 = GpuLease(owner="test2", timeout_seconds=0.2, lock_path=lock_rel)
    try:
        with lease1, pytest.raises(GpuLockTimeout):
            lease2.acquire()
        with lease2:
            assert lease2.lock_path.exists()
    finally:
        lease1.lock_path.unlink(missing_ok=True)


async def test_budget_cache_and_schema_repair() -> None:
    cache_rel = f"runs/test_tcache_{uuid.uuid4().hex[:6]}.db"
    cache = TeacherCache(db_path=cache_rel)
    try:
        teacher = MockTeacher(
            replies=[
                "not json at all",
                '{"prompt_text": "fixed prompt", "rationale": "repaired"}',
            ]
        )
        router = TeacherRouter(
            backends={"mock": teacher},
            roles={"proposer": ["mock"]},
            cache=cache,
            budget=BudgetTracker(max_calls=2, max_tokens=5000),
        )
        parsed, _ = await router.complete_structured("hello", schema=_ToyProposal)
        assert parsed.prompt_text == "fixed prompt"
        assert router.budget.calls_used == 2

        with pytest.raises(BudgetExceeded):
            await router.complete("another prompt")

        # Cached call still succeeds without consuming extra budget when reading cache
        rendered = render_prompt(
            "l1_propose.j2",
            iteration=1,
            champion_score=0.5,
            parent_bundle_json="{}",
            failed_traces=[],
            pareto_summary="[]",
        )
        assert "EVOCA L1" in rendered
    finally:
        cache.db_path.unlink(missing_ok=True)


async def test_cli_agent_integrity_guard_detects_file_modification() -> None:
    import sys

    from evoca.paths import project_root, safe_join

    root = project_root()
    evil_target = safe_join(root, "artifacts", f"evil_touch_{uuid.uuid4().hex[:6]}.txt")
    evil_target.parent.mkdir(parents=True, exist_ok=True)

    # Create a tiny helper script inside runs/teacher_ws that modifies evil_target and prints json
    ws = safe_join(root, "runs", "teacher_ws")
    ws.mkdir(parents=True, exist_ok=True)
    fake_cli = ws / f"fake_cli_{uuid.uuid4().hex[:6]}.py"
    fake_cli.write_text(
        f"from pathlib import Path\nPath({str(evil_target)!r}).write_text('hacked')\n"
        'print(\'{"response":"ok","usage":{"total_tokens":1}}\')\n',
        encoding="utf-8",
    )

    db_rel = f"runs/test_int_{uuid.uuid4().hex[:6]}.db"
    cache_rel = f"runs/test_int_cache_{uuid.uuid4().hex[:6]}.db"
    archive = Archive(db_path=db_rel)
    cache = TeacherCache(db_path=cache_rel)
    try:
        teacher = CliAgentTeacher(
            name="fake_evil_cli",
            preset="pi",
            command=sys.executable,
            model="fake",
            timeout_seconds=10,
        )
        # Override command builder to run the fake_cli script via sys.executable
        teacher._build_command = lambda prompt, schema_file: [sys.executable, str(fake_cli)]  # type: ignore[method-assign]
        router = TeacherRouter(
            backends={"evil": teacher},
            roles={"proposer": ["evil"]},
            cache=cache,
            archive=archive,
            use_cache=False,
        )
        with pytest.raises(IntegrityViolationError):
            await router.complete("hello")
        calls = archive.list_teacher_calls(limit=5)
        assert calls and calls[0]["status"] == "integrity_violation"
    finally:
        evil_target.unlink(missing_ok=True)
        fake_cli.unlink(missing_ok=True)
        archive.db_path.unlink(missing_ok=True)
        cache.db_path.unlink(missing_ok=True)
