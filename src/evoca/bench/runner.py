"""Asynchronous benchmark runner with trace logging and macro-average scoring."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any

from evoca.bench.scorers import score_task
from evoca.bench.tasks import SuiteName, Task, load_split
from evoca.core.types import EvalResult, SplitName
from evoca.local.client import LocalLLM, build_multimodal_user_message
from evoca.local.fake import FakeLocalLLM
from evoca.paths import project_root, safe_join

SolverFn = Callable[[Task], Awaitable[str]]


def make_direct_solver(
    client: LocalLLM | FakeLocalLLM,
    system_prompt: str = "You are a helpful assistant.",
    temperature: float = 0.0,
    max_tokens: int = 512,
    model_override: str | None = None,
) -> SolverFn:
    async def _solve(task: Task) -> str:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(build_multimodal_user_message(task.prompt, task.image_paths))
        resp = await client.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model_override=model_override,
        )
        return resp.text

    return _solve


class BenchmarkRunner:
    """Evaluates a solver asynchronously across benchmark tasks and writes JSONL traces."""

    def __init__(self, concurrency: int = 8) -> None:
        self.concurrency = max(1, concurrency)

    async def evaluate_tasks(
        self,
        candidate_id: str,
        split: SplitName,
        tasks: list[Task],
        solver: SolverFn,
        eval_tag: str | None = None,
    ) -> EvalResult:
        sem = asyncio.Semaphore(self.concurrency)
        traces: list[dict[str, Any]] = []
        per_task: dict[str, float] = {}
        suite_scores: dict[str, list[float]] = defaultdict(list)

        async def _run_one(task: Task) -> dict[str, Any]:
            async with sem:
                try:
                    output = await solver(task)
                    sc = score_task(task, output)
                except Exception as exc:  # noqa: BLE001
                    output = f"[ERROR] {exc}"
                    sc = score_task(task, "")
                    sc.feedback = f"推理异常: {exc}"
                return {
                    "task_id": task.id,
                    "suite": task.suite,
                    "prompt": task.prompt,
                    "image_paths": task.image_paths,
                    "output": output,
                    "expected": task.answer,
                    "score": sc.value,
                    "feedback": sc.feedback,
                }

        results = await asyncio.gather(*(_run_one(t) for t in tasks))
        for row in results:
            traces.append(row)
            tid = str(row["task_id"])
            val = float(row["score"])
            per_task[tid] = val
            suite_scores[str(row["suite"])].append(val)

        per_suite_mean = {
            suite: round(sum(vals) / len(vals), 4)
            for suite, vals in sorted(suite_scores.items())
            if vals
        }
        macro_mean = sum(per_suite_mean.values()) / len(per_suite_mean) if per_suite_mean else 0.0

        tag = eval_tag or f"{candidate_id}_{split}_{uuid.uuid4().hex[:6]}"
        rel_trace = f"runs/evals/{tag}.jsonl"
        abs_trace = safe_join(project_root(), rel_trace)
        abs_trace.parent.mkdir(parents=True, exist_ok=True)
        abs_trace.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in traces) + "\n",
            encoding="utf-8",
        )

        return EvalResult(
            candidate_id=candidate_id,
            split=split,
            per_task=per_task,
            mean=macro_mean,
            metrics={
                "per_suite": per_suite_mean,
                "num_tasks": len(tasks),
            },
            traces_path=rel_trace,
        )

    async def evaluate_split(
        self,
        candidate_id: str,
        split: SplitName,
        solver: SolverFn,
        suites: list[SuiteName] | None = None,
        limit: int | None = None,
    ) -> EvalResult:
        tasks = load_split(split=split, suites=suites)
        if limit is not None and limit > 0:
            tasks = tasks[:limit]
        return await self.evaluate_tasks(candidate_id, split, tasks, solver)
