"""Unit tests for M6 L2HarnessStage, sandbox tool synthesis, and evolution promotion."""

from __future__ import annotations

import shutil
import uuid

import pytest

from evoca.agent.harness import HarnessSpec
from evoca.agent.prompt import PromptBundle
from evoca.bench.tasks import Task
from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.core.gate import PairedBootstrapGate
from evoca.local.fake import FakeLocalLLM
from evoca.paths import project_root, safe_join
from evoca.stages.l2_harness import L2HarnessStage, NewToolSpec, validate_and_register_tool
from evoca.teachers.cache import TeacherCache
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter


def test_validate_and_register_tool_blocks_unsafe_and_runs_safe() -> None:
    tools_dir = f"runs/test_l2_tools_{uuid.uuid4().hex[:6]}"
    try:
        bad = NewToolSpec(
            name="evil_tool",
            description="bad",
            code="import subprocess\ndef run():\n    subprocess.run(['ls'])\n",
            test_code="run()",
        )
        with pytest.raises(ValueError, match="Denied"):
            validate_and_register_tool(bad, tools_dir_rel=tools_dir)

        good = NewToolSpec(
            name="digit_sum",
            description="Sum digits of an integer",
            parameters_schema={"type": "object", "properties": {"n": {"type": "integer"}}},
            code="def run(n: int) -> int:\n    return sum(int(c) for c in str(abs(n)))\n",
            test_code="assert run(12345) == 15\nassert run(-99) == 18\n",
        )
        plugin = validate_and_register_tool(good, tools_dir_rel=tools_dir)
        res = plugin.execute({"n": 987})
        assert res.ok is True
        assert res.output == "24"
    finally:
        shutil.rmtree(safe_join(project_root(), tools_dir), ignore_errors=True)


async def test_l2_harness_stage_promotes_with_calculator_and_new_tool() -> None:
    db_rel = f"runs/test_l2_{uuid.uuid4().hex[:6]}.db"
    cache_rel = f"runs/test_l2_cache_{uuid.uuid4().hex[:6]}.db"
    champ_yaml = f"runs/test_l2_champ_{uuid.uuid4().hex[:6]}.yaml"
    tools_dir = f"runs/test_l2_tools_{uuid.uuid4().hex[:6]}"
    archive = Archive(db_path=db_rel)
    cache = TeacherCache(db_path=cache_rel)

    big_tasks = [
        Task(
            id=f"big_{i}",
            suite="tool_tasks",
            split="dev",
            prompt=f"Compute {1234567 + i} * {7654321 + i}",
            answer=str((1234567 + i) * (7654321 + i)),
            scorer="numeric_match",
        )
        for i in range(12)
    ]

    try:
        teacher = MockTeacher(
            replies=[
                {
                    "analysis": "Direct mode fails large integer multiplications; enable react + calculator + helper tool.",
                    "spec": {
                        "mode": "react",
                        "max_steps": 3,
                        "tools": ["calculator"],
                        "self_consistency_n": 1,
                        "reflection": False,
                        "verifier": "none",
                        "answer_extraction": "final_answer_regex",
                        "temperature": 0.0,
                        "max_tokens": 256,
                        "image_max_pixels": 200704,
                    },
                    "new_tools": [
                        {
                            "name": "exact_mul_helper",
                            "description": "Multiply two integers exactly",
                            "parameters_schema": {
                                "type": "object",
                                "properties": {
                                    "a": {"type": "integer"},
                                    "b": {"type": "integer"},
                                },
                                "required": ["a", "b"],
                            },
                            "code": "def run(a: int, b: int) -> int:\n    return int(a) * int(b)\n",
                            "test_code": "assert run(1234567, 7654321) == 9449772114007\n",
                        }
                    ],
                    "rationale": "Switch to ReAct with calculator and synthesized exact_mul_helper",
                }
            ]
        )
        router = TeacherRouter(
            backends={"mock": teacher},
            roles={"proposer": ["mock"]},
            cache=cache,
            archive=archive,
            budget=BudgetTracker(max_calls=5, max_tokens=20_000),
            use_cache=False,
        )
        bundle = PromptBundle(
            system_prompt="Solve problems carefully.",
            rules=["Think step by step."],
            output_format="Final answer: <value>",
        )
        stage = L2HarnessStage(
            router=router,
            client=FakeLocalLLM(),
            prompt_bundle=bundle,
            custom_splits={
                "minibatch": big_tasks[:4],
                "dev": big_tasks,
                "holdout": big_tasks,
            },
            gate=PairedBootstrapGate(min_delta=0.05, bootstrap_samples=200, bootstrap_prob=0.8),
            champion_yaml_path=champ_yaml,
            tools_dir_rel=tools_dir,
        )
        champ = await EvolutionLoop(archive).run(stage, iterations=1, budget=router.budget)
        assert champ.id != "l2-baseline"
        loaded = HarnessSpec.load_yaml(champ_yaml)
        assert loaded.mode == "react"
        assert "calculator" in loaded.tools
        assert "exact_mul_helper" in loaded.tools
    finally:
        archive.db_path.unlink(missing_ok=True)
        cache.db_path.unlink(missing_ok=True)
        safe_join(project_root(), champ_yaml).unlink(missing_ok=True)
        shutil.rmtree(safe_join(project_root(), tools_dir), ignore_errors=True)
