"""MBPP sanitized Python coding benchmark loader with sandbox test assertions."""

from __future__ import annotations

import os
import random
from typing import Any

from datasets import load_dataset

from evoca.bench.tasks import Task, save_suite_manifest
from evoca.logging import get_logger

logger = get_logger(__name__)


def _load_mbpp_dataset(revision: str = "main") -> Any:
    try:
        return load_dataset("google-research-datasets/mbpp", "sanitized", revision=revision)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Primary HF mbpp download failed (%s); retrying hf-mirror.com", exc)
        old = os.environ.get("HF_ENDPOINT")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        try:
            return load_dataset("google-research-datasets/mbpp", "sanitized", revision=revision)
        finally:
            if old is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = old


def _row_to_task(row: dict[str, Any], split: str, idx: int) -> Task:
    prompt_text = str(row.get("prompt") or row.get("text") or "")
    test_imports = row.get("test_imports") or []
    test_list = row.get("test_list") or []
    test_block = "\n".join([*test_imports, *test_list])
    full_prompt = (
        f"{prompt_text}\n\n"
        "Write a clean Python function solving this task inside a ```python``` code block. "
        f"Your solution must pass these assertions:\n{test_list[0] if test_list else ''}"
    )
    return Task(
        id=f"mbpp_{split}_{idx:04d}",
        suite="mbpp",
        split=split,  # type: ignore[arg-type]
        prompt=full_prompt,
        answer=test_block,
        scorer="code_sandbox",
        meta={"task_id": row.get("task_id")},
    )


def build_mbpp(
    seed: int = 1234,
    n_train: int = 200,
    n_dev: int = 40,
    n_holdout: int = 40,
) -> list[Task]:
    ds = _load_mbpp_dataset()
    rng = random.Random(seed)

    # Combine all available sanitized splits cleanly without overlap.
    all_rows: list[dict[str, Any]] = []
    for sp in ("train", "validation", "test", "prompt"):
        if sp in ds:
            all_rows.extend(list(ds[sp]))

    rng.shuffle(all_rows)
    tasks: list[Task] = []
    for idx, row in enumerate(all_rows[:n_train]):
        tasks.append(_row_to_task(row, "train", idx))
    offset = n_train
    for idx, row in enumerate(all_rows[offset : offset + n_dev]):
        tasks.append(_row_to_task(row, "dev", idx))
    offset += n_dev
    for idx, row in enumerate(all_rows[offset : offset + n_holdout]):
        tasks.append(_row_to_task(row, "holdout", idx))

    save_suite_manifest("mbpp", tasks)
    return tasks
