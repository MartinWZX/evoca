"""Unit and GPU tests for M10: full orchestrator, promote/rollback, and MoE upcycling graft."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from evoca.cli import app
from evoca.core.archive import Archive
from evoca.core.types import Candidate, EvalResult
from evoca.orchestrator import list_stage_statuses, run_full_pipeline, set_stage_champion
from evoca.stages.l4_arch.graft import Qwen3UpcycledMoE


def test_list_stage_statuses_all_implemented() -> None:
    statuses = list_stage_statuses()
    assert [s.stage for s in statuses] == ["l1", "l2", "l3", "l4", "l5"]
    assert all(s.implemented for s in statuses)


def test_promote_and_rollback_isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "orch.db"
    monkeypatch.setenv("EVOCA_DB_PATH", str(db_path))

    arch = Archive(db_path=db_path)
    c1 = Candidate(
        id="l1-base-test",
        stage="l1",
        payload={"system_prompt": "v1", "rules": [], "few_shot": [], "output_format": ""},
        created_by="baseline",
        rationale="v1",
    )
    c2 = Candidate(
        id="l1-v2-test",
        stage="l1",
        parent_ids=[c1.id],
        payload={"system_prompt": "v2", "rules": ["r1"], "few_shot": [], "output_format": ""},
        created_by="teacher",
        rationale="v2",
    )
    arch.save_candidate(c1)
    arch.save_candidate(c2)
    arch.save_eval(EvalResult(candidate_id=c1.id, split="dev", mean=0.70))
    arch.save_eval(EvalResult(candidate_id=c2.id, split="dev", mean=0.80))

    res_p = set_stage_champion("l1", c2.id, action="promote", archive=arch, export_artifacts=False)
    assert res_p["candidate_id"] == c2.id
    champ_p = arch.get_champion("l1")
    assert champ_p is not None and champ_p.id == c2.id

    res_r = set_stage_champion("l1", c1.id, action="rollback", archive=arch, export_artifacts=False)
    assert res_r["candidate_id"] == c1.id
    champ_r = arch.get_champion("l1")
    assert champ_r is not None and champ_r.id == c1.id


def test_full_pipeline_fake_mode_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "e2e_fake.db"
    monkeypatch.setenv("EVOCA_DB_PATH", str(db_path))
    arch = Archive(db_path=db_path)
    summary = run_full_pipeline(iterations=1, teacher_budget=20, fake=True, archive=arch)
    assert set(summary["champions"].keys()) == {"l1", "l2", "l3", "l1_polish", "l4", "l5"}
    for st in ("l1", "l2", "l3", "l4", "l5"):
        assert arch.get_champion(st) is not None

    runner = CliRunner()
    try:
        res = runner.invoke(app, ["evolve", "all", "--iterations", "1", "--fake"])
        assert res.exit_code == 0, res.stdout
    finally:
        import shutil

        for rel in (
            "artifacts/l1_fake",
            "artifacts/l2_fake",
            "artifacts/l3_fake",
            "artifacts/l4_fake",
            "artifacts/l5_fake",
            "runs/l4_fake",
            "runs/l5_fake",
        ):
            shutil.rmtree(rel, ignore_errors=True)


def test_qwen3_upcycled_moe_module_shapes() -> None:
    base = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(), torch.nn.Linear(32, 16))
    moe = Qwen3UpcycledMoE(base, hidden_size=16, n_experts=4, top_k=2)
    x = torch.randn(2, 6, 16)
    out = moe(x)
    assert out.shape == x.shape
    loss = out.pow(2).mean()
    loss.backward()
    assert moe.router.weight.grad is not None
