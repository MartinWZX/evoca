"""SFT and DPO multimodal dataset builder with anti-forgetting replay mixing."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Any

from pydantic import BaseModel

from evoca.paths import project_root, safe_join
from evoca.stages.l3_weights.collect import CollectedSample


class DatasetBundle(BaseModel):
    iter_name: str
    sft_path: str
    dpo_path: str
    summary_path: str
    sft_count: int
    dpo_count: int
    replay_count: int
    local_correct_count: int
    teacher_distill_count: int


def build_sft_and_dpo_datasets(
    samples: list[CollectedSample],
    system_message: str,
    iter_name: str,
    prior_sft_paths: list[str] | None = None,
    replay_ratio: float = 0.20,
    max_sft: int = 450,
    seed: int = 1234,
) -> DatasetBundle:
    """Build verified SFT JSONL (with replay) and DPO preference pairs JSONL."""
    rng = random.Random(seed)
    root = project_root()

    # Group samples by task_id to deduplicate positives and construct DPO pairs
    by_task: dict[str, list[CollectedSample]] = defaultdict(list)
    for s in samples:
        by_task[s.task_id].append(s)

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    local_ok_cnt = 0
    distill_ok_cnt = 0

    for task_id, group in sorted(by_task.items()):
        positives = [s for s in group if s.score >= 1.0 and s.output.strip()]
        negatives = [s for s in group if s.score < 1.0 and s.output.strip()]

        seen_outputs: set[str] = set()
        kept_pos: list[CollectedSample] = []
        for pos in positives:
            norm = pos.output.strip()
            if norm in seen_outputs:
                continue
            seen_outputs.add(norm)
            kept_pos.append(pos)
            if len(kept_pos) >= 2:
                break

        for pos in kept_pos:
            if pos.source == "local_self":
                local_ok_cnt += 1
            else:
                distill_ok_cnt += 1
            sft_rows.append(
                {
                    "task_id": task_id,
                    "suite": pos.suite,
                    "source": pos.source,
                    "image_paths": pos.image_paths,
                    "messages": [
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": pos.prompt},
                        {"role": "assistant", "content": pos.output.strip()},
                    ],
                }
            )

        if kept_pos and negatives:
            dpo_rows.append(
                {
                    "task_id": task_id,
                    "suite": kept_pos[0].suite,
                    "system": system_message,
                    "prompt": kept_pos[0].prompt,
                    "image_paths": kept_pos[0].image_paths,
                    "chosen": kept_pos[0].output.strip(),
                    "rejected": negatives[0].output.strip(),
                }
            )

    # Mix replay data from prior iterations to mitigate catastrophic forgetting
    replay_rows: list[dict[str, Any]] = []
    if prior_sft_paths and sft_rows and replay_ratio > 0:
        pool: list[dict[str, Any]] = []
        for rel_p in prior_sft_paths:
            abs_p = safe_join(root, rel_p)
            if abs_p.is_file():
                for line in abs_p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        pool.append(json.loads(line))
        if pool:
            n_replay = min(len(pool), max(1, int(len(sft_rows) * replay_ratio)))
            replay_rows = rng.sample(pool, n_replay)
            sft_rows.extend(replay_rows)

    rng.shuffle(sft_rows)
    if len(sft_rows) > max_sft:
        sft_rows = sft_rows[:max_sft]

    sft_rel = f"runs/l3/data/{iter_name}/sft.jsonl"
    dpo_rel = f"runs/l3/data/{iter_name}/dpo.jsonl"
    summary_rel = f"artifacts/l3/data/{iter_name}/summary.json"

    sft_abs = safe_join(root, sft_rel)
    dpo_abs = safe_join(root, dpo_rel)
    sum_abs = safe_join(root, summary_rel)
    sft_abs.parent.mkdir(parents=True, exist_ok=True)
    sum_abs.parent.mkdir(parents=True, exist_ok=True)

    sft_abs.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + ("\n" if sft_rows else ""),
        encoding="utf-8",
    )
    dpo_abs.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + ("\n" if dpo_rows else ""),
        encoding="utf-8",
    )

    bundle = DatasetBundle(
        iter_name=iter_name,
        sft_path=sft_rel,
        dpo_path=dpo_rel,
        summary_path=summary_rel,
        sft_count=len(sft_rows),
        dpo_count=len(dpo_rows),
        replay_count=len(replay_rows),
        local_correct_count=local_ok_cnt,
        teacher_distill_count=distill_ok_cnt,
    )
    sum_abs.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    return bundle
