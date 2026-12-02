"""Unit tests for M5 agent tools, AgentLoop, and L1PromptStage evolution."""

from __future__ import annotations

import uuid
from pathlib import Path

from PIL import Image

from evoca.agent.harness import HarnessSpec
from evoca.agent.loop import AgentLoop, build_default_registry
from evoca.agent.prompt import PromptBundle
from evoca.agent.tools.base import SandboxPluginTool
from evoca.bench.tasks import Task
from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.core.gate import PairedBootstrapGate
from evoca.local.fake import FakeLocalLLM
from evoca.paths import project_root, safe_join
from evoca.stages.l1_prompt import L1PromptStage
from evoca.teachers.cache import TeacherCache
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter


def test_builtin_tools_and_sandbox_plugin() -> None:
    reg = build_default_registry(load_plugins=False)

    calc = reg.get("calculator")
    assert calc is not None
    assert calc.execute({"expression": "123456 * 654321"}).output == str(123456 * 654321)
    assert calc.execute({"expression": "9 ** 9999"}).ok is False

    py = reg.get("python_exec")
    assert py is not None
    assert py.execute({"code": "print(sum(range(10)))"}).output == "45"
    assert py.execute({"code": "import subprocess"}).ok is False

    txt = reg.get("text_ops")
    assert txt is not None
    assert txt.execute({"op": "char_count", "text": "strawberry", "char": "r"}).output == "3"
    assert (
        txt.execute({"op": "date_diff", "date1": "2024-01-01", "date2": "2024-01-31"}).output
        == "30"
    )

    # Test image_crop tool
    crop = reg.get("image_crop")
    assert crop is not None
    rel_img = f"runs/test_crop_src_{uuid.uuid4().hex[:6]}.png"
    abs_img = safe_join(project_root(), rel_img)
    abs_img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 200), (100, 150, 200)).save(abs_img)
    try:
        cres = crop.execute({"box": [0.0, 0.0, 0.5, 0.5]}, context={"image_paths": [rel_img]})
        assert cres.ok is True
        assert len(cres.image_paths) == 1
        cropped_abs = safe_join(project_root(), cres.image_paths[0])
        assert cropped_abs.is_file()
        cropped_abs.unlink(missing_ok=True)
    finally:
        abs_img.unlink(missing_ok=True)

    # Test SandboxPluginTool
    plugin_path = safe_join(project_root(), "runs", f"plugin_{uuid.uuid4().hex[:6]}.py")
    plugin_path.write_text("def run(x: int) -> int:\n    return x * 3\n", encoding="utf-8")
    try:
        ptool = SandboxPluginTool(
            "triple", "Triple int", {"type": "object", "properties": {}}, plugin_path
        )
        assert ptool.execute({"x": 7}).output == "21"
    finally:
        plugin_path.unlink(missing_ok=True)


async def test_agent_loop_react_uses_calculator() -> None:
    fake = FakeLocalLLM()
    loop = AgentLoop(fake)
    bundle = PromptBundle(
        system_prompt="Solve math carefully.",
        rules=["Think step by step."],
        output_format="End with Final answer: <value>",
    )
    harness = HarnessSpec(mode="react", max_steps=3, tools=["calculator"])
    task = Task(
        id="big1",
        suite="tool_tasks",
        split="dev",
        prompt="Compute 1234567 * 7654321",
        answer=str(1234567 * 7654321),
        scorer="numeric_match",
    )
    out = await loop.run_task(task, bundle, harness)
    assert str(1234567 * 7654321) in out


async def test_l1_prompt_stage_promotes_with_mock_teacher_and_fake_llm() -> None:
    db_rel = f"runs/test_l1_{uuid.uuid4().hex[:6]}.db"
    cache_rel = f"runs/test_l1_cache_{uuid.uuid4().hex[:6]}.db"
    champ_yaml = f"runs/test_l1_champ_{uuid.uuid4().hex[:6]}.yaml"
    archive = Archive(db_path=db_rel)
    cache = TeacherCache(db_path=cache_rel)

    math_tasks = [
        Task(
            id=f"m_{i}",
            suite="gsm8k",
            split="dev",
            prompt=f"What is {10 + i} + {20 + i}?",
            answer=str(30 + 2 * i),
            scorer="numeric_match",
        )
        for i in range(12)
    ]

    try:
        teacher = MockTeacher(
            replies=[
                {
                    "analysis": "Baseline lacks step-by-step reasoning and Final answer format.",
                    "new_bundle": {
                        "system_prompt": "You are a precise reasoning assistant.",
                        "rules": ["Always think step by step before answering."],
                        "few_shot": [],
                        "output_format": "Always end with: Final answer: <value>",
                    },
                    "rationale": "Add step-by-step and explicit Final answer format.",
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
        stage = L1PromptStage(
            router=router,
            client=FakeLocalLLM(),
            custom_splits={
                "minibatch": math_tasks[:4],
                "dev": math_tasks,
                "holdout": math_tasks,
            },
            gate=PairedBootstrapGate(min_delta=0.05, bootstrap_samples=200, bootstrap_prob=0.8),
            champion_yaml_path=champ_yaml,
        )
        champ = await EvolutionLoop(archive).run(stage, iterations=1, budget=router.budget)
        assert champ.id != "l1-baseline"
        assert Path(safe_join(project_root(), champ_yaml)).is_file()
        loaded = PromptBundle.load_yaml(champ_yaml)
        assert "Final answer:" in loaded.output_format
    finally:
        archive.db_path.unlink(missing_ok=True)
        cache.db_path.unlink(missing_ok=True)
        safe_join(project_root(), champ_yaml).unlink(missing_ok=True)
