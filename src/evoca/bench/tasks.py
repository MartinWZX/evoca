"""Task and Score definitions plus JSONL manifest persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from evoca.core.types import SplitName
from evoca.paths import project_root, safe_join

ScorerType = Literal["numeric_match", "exact_ci_match", "code_sandbox"]
SuiteName = Literal["vision_synth", "gsm8k", "mbpp", "tool_tasks"]
ALL_SUITES: tuple[SuiteName, ...] = ("vision_synth", "gsm8k", "mbpp", "tool_tasks")


class Task(BaseModel):
    id: str
    suite: SuiteName
    split: Literal["train", "dev", "holdout"]
    prompt: str
    image_paths: list[str] = Field(default_factory=list)
    answer: str
    scorer: ScorerType
    meta: dict[str, Any] = Field(default_factory=dict)


class Score(BaseModel):
    value: float
    feedback: str


def manifest_path(suite: SuiteName) -> Path:
    return safe_join(project_root(), "artifacts", "bench", f"{suite}.jsonl")


def save_suite_manifest(suite: SuiteName, tasks: list[Task]) -> Path:
    path = manifest_path(suite)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [t.model_dump_json() for t in tasks]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_suite_manifest(suite: SuiteName) -> list[Task]:
    path = manifest_path(suite)
    if not path.exists():
        return []
    tasks: list[Task] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(Task.model_validate_json(line))
    return tasks


def load_split(
    split: SplitName,
    suites: list[SuiteName] | None = None,
    minibatch_per_suite: int = 2,
) -> list[Task]:
    """Load tasks for a split; minibatch deterministically picks 2 dev tasks per suite."""
    target_suites = suites or list(ALL_SUITES)
    selected: list[Task] = []
    for suite in target_suites:
        all_tasks = load_suite_manifest(suite)
        if split == "minibatch":
            dev_tasks = [t for t in all_tasks if t.split == "dev"]
            selected.extend(dev_tasks[:minibatch_per_suite])
        else:
            selected.extend(t for t in all_tasks if t.split == split)
    return selected


def parse_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
