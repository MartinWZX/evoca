"""Unit tests for M4 benchmark scorers, synthetic suites, and async runner."""

from __future__ import annotations

from evoca.bench.runner import BenchmarkRunner, make_direct_solver
from evoca.bench.scorers import (
    score_code_sandbox,
    score_exact_ci_match,
    score_numeric_match,
    score_task,
)
from evoca.bench.suites.tool_tasks import build_tool_tasks
from evoca.bench.suites.vision_synth import build_vision_synth
from evoca.bench.tasks import Task
from evoca.local.fake import FakeLocalLLM
from evoca.paths import project_root, safe_join


def test_scorers_numeric_exact_and_code_sandbox() -> None:
    assert score_numeric_match("Step by step... Final answer: 42", "42").value == 1.0
    assert score_numeric_match(r"Result is \boxed{1,234.5}", "1234.5").value == 1.0
    bad_num = score_numeric_match("I guess 99", "42")
    assert bad_num.value == 0.0
    assert "42" in bad_num.feedback

    assert score_exact_ci_match("Final answer: B", "b").value == 1.0
    assert score_exact_ci_match("Final answer: 4827", "4827").value == 1.0
    assert score_exact_ci_match("Final answer: red", "blue").value == 0.0

    code_ok = score_code_sandbox(
        "```python\ndef sq(x):\n    return x * x\n```",
        "assert sq(4) == 16\nassert sq(-2) == 4",
    )
    assert code_ok.value == 1.0

    code_bad = score_code_sandbox(
        "```python\nimport subprocess\nsubprocess.run(['ls'])\n```",
        "assert True",
    )
    assert code_bad.value == 0.0
    assert "Denied" in code_bad.feedback


def test_synthetic_suites_deterministic_and_contained() -> None:
    v_tasks = build_vision_synth(
        seed=1234, counts={"train": 4, "dev": 4, "holdout": 4}, save_manifest=False
    )
    assert len(v_tasks) == 12
    for t in v_tasks:
        assert len(t.image_paths) == 1
        abs_img = safe_join(project_root(), t.image_paths[0])
        assert abs_img.is_file()

    tool_tasks = build_tool_tasks(
        seed=1234, counts={"train": 4, "dev": 4, "holdout": 4}, save_manifest=False
    )
    assert len(tool_tasks) == 12
    crop_tasks = [t for t in tool_tasks if t.meta.get("kind") == "crop_read"]
    assert len(crop_tasks) == 3
    for t in crop_tasks:
        assert safe_join(project_root(), t.image_paths[0]).is_file()


async def test_benchmark_runner_with_fake_llm() -> None:
    tasks = [
        Task(
            id="m1",
            suite="gsm8k",
            split="dev",
            prompt="What is 12 + 30?",
            answer="42",
            scorer="numeric_match",
        ),
        Task(
            id="m2",
            suite="gsm8k",
            split="dev",
            prompt="What is 6 * 7?",
            answer="42",
            scorer="numeric_match",
        ),
    ]
    fake = FakeLocalLLM()
    runner = BenchmarkRunner(concurrency=4)

    res_bad = await runner.evaluate_tasks(
        "base", "dev", tasks, make_direct_solver(fake, system_prompt="Answer.")
    )
    assert res_bad.mean == 0.0

    res_good = await runner.evaluate_tasks(
        "good",
        "dev",
        tasks,
        make_direct_solver(
            fake, system_prompt="Think step by step and end with Final answer: <val>"
        ),
    )
    assert res_good.mean == 1.0
    assert res_good.traces_path is not None
    assert safe_join(project_root(), res_good.traces_path).is_file()

    # Check score_task dispatcher directly
    assert score_task(tasks[0], "Final answer: 42").value == 1.0
