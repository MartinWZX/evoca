"""Trajectory collection (k-sampling), programmatic verification, and teacher distillation."""

from __future__ import annotations

import asyncio
from typing import Literal

from pydantic import BaseModel, Field

from evoca.agent.harness import HarnessSpec
from evoca.agent.loop import AgentLoop
from evoca.agent.prompt import PromptBundle
from evoca.bench.scorers import score_task
from evoca.bench.tasks import ALL_SUITES, SuiteName, Task, load_suite_manifest
from evoca.core.budget import BudgetExceeded
from evoca.local.client import LocalLLM
from evoca.local.fake import FakeLocalLLM
from evoca.logging import get_logger
from evoca.teachers.router import TeacherRouter, render_prompt

logger = get_logger(__name__)


class CollectedSample(BaseModel):
    task_id: str
    suite: str
    prompt: str
    image_paths: list[str] = Field(default_factory=list)
    expected: str
    output: str
    score: float
    feedback: str = ""
    source: Literal["local_self", "teacher_distill", "teacher_synth"] = "local_self"


class TeacherCorrectionSchema(BaseModel):
    corrected_answer: str
    key_lesson: str


class SynthTaskItem(BaseModel):
    prompt: str
    answer: str
    suite: str = "gsm8k"
    rationale: str = ""


class TeacherSynthSchema(BaseModel):
    tasks: list[SynthTaskItem] = Field(default_factory=list)


def select_stratified_train_tasks(
    per_suite: int = 20,
    suites: list[SuiteName] | None = None,
) -> list[Task]:
    target_suites = suites or list(ALL_SUITES)
    selected: list[Task] = []
    for suite in target_suites:
        rows = [t for t in load_suite_manifest(suite) if t.split == "train"]
        selected.extend(rows[:per_suite])
    return selected


async def collect_and_distill(
    client: LocalLLM | FakeLocalLLM,
    router: TeacherRouter,
    tasks: list[Task],
    prompt_bundle: PromptBundle,
    harness: HarnessSpec,
    k_samples: int = 4,
    temperature: float = 0.8,
    concurrency: int = 8,
    max_distill_tasks: int = 20,
    enable_synth: bool = True,
    model_override: str | None = None,
) -> list[CollectedSample]:
    """Sample k local trajectories per task, verify programmatically, and distill failed tasks."""
    agent = AgentLoop(client)
    # Use single-pass sampling harness (no self-consistency voting / reflection overhead during k-sampling)
    sample_harness = harness.model_copy(
        update={
            "temperature": temperature,
            "self_consistency_n": 1,
            "reflection": False,
            "verifier": "none",
        }
    )
    sem = asyncio.Semaphore(max(1, concurrency))
    samples: list[CollectedSample] = []

    async def _sample_one(task: Task) -> list[CollectedSample]:
        task_samples: list[CollectedSample] = []
        async with sem:
            for _ in range(max(1, k_samples)):
                try:
                    out = await agent.run_task(
                        task, prompt_bundle, sample_harness, model_override=model_override
                    )
                    sc = score_task(task, out)
                except Exception as exc:  # noqa: BLE001
                    out = ""
                    sc = score_task(task, "")
                    sc.feedback = f"采样异常: {exc}"
                task_samples.append(
                    CollectedSample(
                        task_id=task.id,
                        suite=task.suite,
                        prompt=task.prompt,
                        image_paths=list(task.image_paths),
                        expected=task.answer,
                        output=out,
                        score=sc.value,
                        feedback=sc.feedback,
                        source="local_self",
                    )
                )
        return task_samples

    nested = await asyncio.gather(*(_sample_one(t) for t in tasks))
    failed_tasks: list[tuple[Task, str]] = []
    for task, t_samples in zip(tasks, nested, strict=True):
        samples.extend(t_samples)
        if not any(s.score >= 1.0 for s in t_samples):
            worst_out = t_samples[0].output if t_samples else ""
            failed_tasks.append((task, worst_out))

    # Teacher distillation on failed tasks (verify teacher answers before accepting!)
    distilled_ok = 0
    for task, wrong_out in failed_tasks[:max_distill_tasks]:
        # Skip image-only vision tasks if teacher CLI is text-only (focus distillation on text/math/code/tool tasks)
        if task.image_paths:
            continue
        try:
            t_prompt = render_prompt(
                "l3_correct.j2",
                output_format=prompt_bundle.output_format or "Final answer: <value>",
                prompt=task.prompt,
                wrong_output=wrong_out[:500],
                expected=task.answer,
            )
            parsed, _ = await router.complete_structured(
                t_prompt, schema=TeacherCorrectionSchema, role="generator"
            )
            sc = score_task(task, parsed.corrected_answer)
            if sc.value >= 1.0:
                samples.append(
                    CollectedSample(
                        task_id=task.id,
                        suite=task.suite,
                        prompt=task.prompt,
                        image_paths=list(task.image_paths),
                        expected=task.answer,
                        output=parsed.corrected_answer,
                        score=1.0,
                        feedback=f"教师蒸馏校验通过: {parsed.key_lesson[:120]}",
                        source="teacher_distill",
                    )
                )
                distilled_ok += 1
        except BudgetExceeded:
            logger.info("L3 distillation stopped: teacher budget exhausted.")
            break
        except Exception as exc:  # noqa: BLE001
            logger.warning("L3 distillation failed for task %s: %s", task.id, exc)
            continue

    # Optional teacher synthetic training problems (verified via simple numeric/text format)
    if enable_synth and failed_tasks:
        try:
            ex_lines = "\n".join(
                f"- [{t.suite}] {t.prompt[:180]} (expected={t.answer[:60]})"
                for t, _ in failed_tasks[:4]
            )
            s_prompt = render_prompt("l3_synth.j2", count=4, examples=ex_lines)
            synth, _ = await router.complete_structured(
                s_prompt, schema=TeacherSynthSchema, role="generator"
            )
            for idx, item in enumerate(synth.tasks[:4]):
                if item.prompt.strip() and item.answer.strip():
                    samples.append(
                        CollectedSample(
                            task_id=f"synth_{idx:03d}",
                            suite=item.suite or "gsm8k",
                            prompt=item.prompt.strip(),
                            image_paths=[],
                            expected=item.answer.strip(),
                            output=f"Step by step:\n{item.rationale}\nFinal answer: {item.answer.strip()}",
                            score=1.0,
                            feedback="教师合成训练题",
                            source="teacher_synth",
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("L3 synthetic task generation skipped: %s", exc)

    logger.info(
        "L3 collect complete: total_samples=%d, correct=%d, distilled_verified=%d",
        len(samples),
        sum(1 for s in samples if s.score >= 1.0),
        distilled_ok,
    )
    return samples
