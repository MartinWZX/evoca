"""Unit tests for M7 L3 weight RSI dataset builder, prompt masking, and fake evolution."""

from __future__ import annotations

import shutil
import uuid

from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.core.gate import PairedBootstrapGate
from evoca.paths import project_root, safe_join
from evoca.stages.l3_weights.collect import CollectedSample
from evoca.stages.l3_weights.dataset import build_sft_and_dpo_datasets
from evoca.stages.l3_weights.stage import L3WeightsStage
from evoca.stages.l3_weights.train_sft import mask_prompt_labels
from evoca.teachers.cache import TeacherCache
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter


def test_mask_prompt_labels() -> None:
    ids = [10, 11, 12, 13, 14, 0, 0]
    masked = mask_prompt_labels(ids, prompt_len=3, pad_token_id=0)
    assert masked == [-100, -100, -100, 13, 14, -100, -100]


def test_build_sft_and_dpo_datasets_with_replay() -> None:
    tag1 = f"test_iter1_{uuid.uuid4().hex[:6]}"
    tag2 = f"test_iter2_{uuid.uuid4().hex[:6]}"
    root = project_root()
    try:
        samples1 = [
            CollectedSample(
                task_id="t1",
                suite="gsm8k",
                prompt="2+2?",
                expected="4",
                output="Final answer: 4",
                score=1.0,
                source="local_self",
            ),
            CollectedSample(
                task_id="t1",
                suite="gsm8k",
                prompt="2+2?",
                expected="4",
                output="Final answer: 5",
                score=0.0,
                source="local_self",
            ),
            CollectedSample(
                task_id="t2",
                suite="gsm8k",
                prompt="3+3?",
                expected="6",
                output="Step by step: 3+3=6. Final answer: 6",
                score=1.0,
                source="teacher_distill",
            ),
            CollectedSample(
                task_id="t2",
                suite="gsm8k",
                prompt="3+3?",
                expected="6",
                output="7",
                score=0.0,
                source="local_self",
            ),
        ]
        b1 = build_sft_and_dpo_datasets(samples1, "System", tag1)
        assert b1.sft_count == 2
        assert b1.dpo_count == 2
        assert b1.local_correct_count == 1
        assert b1.teacher_distill_count == 1

        # Second iteration should mix replay samples from iter1
        b2 = build_sft_and_dpo_datasets(
            samples1, "System", tag2, prior_sft_paths=[b1.sft_path], replay_ratio=0.5
        )
        assert b2.replay_count >= 1
        assert b2.sft_count == 2 + b2.replay_count
    finally:
        for t in (tag1, tag2):
            shutil.rmtree(safe_join(root, "runs", "l3", "data", t), ignore_errors=True)
            shutil.rmtree(safe_join(root, "artifacts", "l3", "data", t), ignore_errors=True)


async def test_l3_stage_fake_mode_promotes() -> None:
    db_rel = f"runs/test_l3_{uuid.uuid4().hex[:6]}.db"
    cache_rel = f"runs/test_l3_cache_{uuid.uuid4().hex[:6]}.db"
    champ_json = f"runs/test_l3_champ_{uuid.uuid4().hex[:6]}.json"
    archive = Archive(db_path=db_rel)
    cache = TeacherCache(db_path=cache_rel)
    try:
        router = TeacherRouter(
            backends={"mock": MockTeacher()},
            roles={"proposer": ["mock"], "generator": ["mock"]},
            cache=cache,
            archive=archive,
            budget=BudgetTracker(max_calls=5, max_tokens=10_000),
        )
        stage = L3WeightsStage(
            router=router,
            fake_mode=True,
            gate=PairedBootstrapGate(min_delta=0.05, bootstrap_samples=200, bootstrap_prob=0.8),
            champion_json_path=champ_json,
        )
        champ = await EvolutionLoop(archive).run(stage, iterations=1, budget=router.budget)
        assert champ.id != "l3-baseline"
        assert safe_join(project_root(), champ_json).is_file()
    finally:
        archive.db_path.unlink(missing_ok=True)
        cache.db_path.unlink(missing_ok=True)
        safe_join(project_root(), champ_json).unlink(missing_ok=True)
