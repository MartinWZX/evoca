"""GSM8K math benchmark loader with fixed-seed splitting and hf-mirror fallback."""

from __future__ import annotations

import os
import random
from typing import Any

from datasets import load_dataset

from evoca.bench.tasks import Task, save_suite_manifest
from evoca.logging import get_logger

logger = get_logger(__name__)


def _extract_gsm8k_answer(raw: str) -> str:
    if "####" in raw:
        return raw.split("####")[-1].strip().replace(",", "")
    return raw.strip().replace(",", "")


def _load_gsm8k_dataset(revision: str = "main") -> Any:
    try:
        return load_dataset("openai/gsm8k", "main", revision=revision)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Primary HF gsm8k download failed (%s); retrying hf-mirror.com", exc)
        old = os.environ.get("HF_ENDPOINT")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        try:
            return load_dataset("openai/gsm8k", "main", revision=revision)
        finally:
            if old is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = old


def build_gsm8k(
    seed: int = 1234,
    n_train: int = 300,
    n_dev: int = 60,
    n_holdout: int = 60,
) -> list[Task]:
    ds = _load_gsm8k_dataset()
    rng = random.Random(seed)

    train_rows = list(ds["train"])
    test_rows = list(ds["test"])
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)

    tasks: list[Task] = []
    for idx, row in enumerate(train_rows[:n_train]):
        tasks.append(
            Task(
                id=f"gsm8k_train_{idx:04d}",
                suite="gsm8k",
                split="train",
                prompt=str(row["question"]),
                answer=_extract_gsm8k_answer(str(row["answer"])),
                scorer="numeric_match",
            )
        )
    for idx, row in enumerate(test_rows[:n_dev]):
        tasks.append(
            Task(
                id=f"gsm8k_dev_{idx:04d}",
                suite="gsm8k",
                split="dev",
                prompt=str(row["question"]),
                answer=_extract_gsm8k_answer(str(row["answer"])),
                scorer="numeric_match",
            )
        )
    for idx, row in enumerate(test_rows[n_dev : n_dev + n_holdout]):
        tasks.append(
            Task(
                id=f"gsm8k_holdout_{idx:04d}",
                suite="gsm8k",
                split="holdout",
                prompt=str(row["question"]),
                answer=_extract_gsm8k_answer(str(row["answer"])),
                scorer="numeric_match",
            )
        )

    save_suite_manifest("gsm8k", tasks)
    return tasks
