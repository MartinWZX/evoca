"""Unified EvolutionLoop driving all five RSI stages."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from evoca.core.archive import Archive
from evoca.core.budget import BudgetExceeded, BudgetTracker
from evoca.core.events import EvolutionEvent
from evoca.core.types import Candidate, EvalResult, ProposalContext, Stage
from evoca.paths import project_root, safe_join


def _load_failed_traces(traces_path: str | None, limit: int = 8) -> list[dict[str, Any]]:
    if not traces_path:
        return []
    try:
        resolved = safe_join(project_root(), traces_path)
    except ValueError:
        p = Path(traces_path)
        if not p.is_absolute() or not p.is_relative_to(project_root()):
            return []
        resolved = p
    if not resolved.exists():
        return []
    failed: list[dict[str, Any]] = []
    for line in resolved.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if float(row.get("score", 1.0)) < 1.0:
            failed.append(
                {
                    "task_id": row.get("task_id", ""),
                    "prompt": str(row.get("prompt", ""))[:400],
                    "output": str(row.get("output", ""))[:400],
                    "expected": str(row.get("expected", ""))[:200],
                    "feedback": str(row.get("feedback", ""))[:300],
                    "score": row.get("score", 0.0),
                }
            )
            if len(failed) >= limit:
                break
    return failed


class EvolutionLoop:
    """Executes propose -> apply -> minibatch -> dev -> gate -> holdout -> promote."""

    def __init__(self, archive: Archive) -> None:
        self.archive = archive

    def _emit(
        self,
        run_id: str,
        stage: str,
        iteration: int,
        event_type: str,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        self.archive.record_event(
            EvolutionEvent(
                run_id=run_id,
                stage=stage,
                iteration=iteration,
                event_type=event_type,
                message=message,
                data=data or {},
            )
        )

    async def run(
        self,
        stage: Stage,
        iterations: int = 3,
        budget: BudgetTracker | None = None,
        run_id: str | None = None,
    ) -> Candidate:
        rid = run_id or f"{stage.name}-{uuid.uuid4().hex[:8]}"
        tracker = budget or BudgetTracker()

        self._emit(
            rid, stage.name, 0, "run_started", f"启动阶段 {stage.name} 进化（{iterations} 轮）"
        )

        champion = self.archive.get_champion(stage.name)
        if champion is None:
            champion = stage.initial_candidate()
            champion = await stage.apply(champion)
            self.archive.save_candidate(champion)
            champ_dev = await stage.evaluate(champion, "dev")
            self.archive.save_eval(champ_dev)
            champ_mini = await stage.evaluate(champion, "minibatch")
            self.archive.save_eval(champ_mini)
            champ_holdout = await stage.evaluate(champion, "holdout")
            self.archive.save_eval(champ_holdout)
            await stage.promote(champion, champ_dev)
            self.archive.set_champion(stage.name, champion.id, champ_dev.mean)
            self._emit(
                rid,
                stage.name,
                0,
                "baseline_initialized",
                f"初始化基线冠军 {champion.id}，dev={champ_dev.mean:.4f}, holdout={champ_holdout.mean:.4f}",
                {
                    "candidate_id": champion.id,
                    "dev_mean": champ_dev.mean,
                    "holdout_mean": champ_holdout.mean,
                },
            )
        else:
            champ_dev = self.archive.get_latest_eval(champion.id, "dev") or await stage.evaluate(
                champion, "dev"
            )
            champ_mini = self.archive.get_latest_eval(
                champion.id, "minibatch"
            ) or await stage.evaluate(champion, "minibatch")
            champ_holdout = self.archive.get_latest_eval(
                champion.id, "holdout"
            ) or await stage.evaluate(champion, "holdout")

        for it in range(1, iterations + 1):
            try:
                tracker.check_available()
            except BudgetExceeded as exc:
                self._emit(rid, stage.name, it, "budget_exhausted", str(exc))
                break

            parents = self.archive.select_pareto_parents(stage.name, split="dev", k=2)
            if not parents:
                parents = [champion]

            parent_evals: list[EvalResult] = []
            for p in parents:
                ev = self.archive.get_latest_eval(p.id, "dev")
                if ev is not None:
                    parent_evals.append(ev)

            failed_traces = _load_failed_traces(champ_dev.traces_path, limit=8)
            pareto_summary = [
                {
                    "id": p.id,
                    "dev_mean": (
                        ev.mean
                        if (ev := self.archive.get_latest_eval(p.id, "dev")) is not None
                        else 0.0
                    ),
                    "rationale": p.rationale[:120],
                }
                for p in parents
            ]
            ctx = ProposalContext(
                stage=stage.name,
                iteration=it,
                champion=champion,
                champion_eval=champ_dev,
                parents=parents,
                parent_evals=parent_evals,
                failed_traces=failed_traces,
                pareto_summary=pareto_summary,
            )

            self._emit(rid, stage.name, it, "proposing", f"第 {it} 轮：向外部教师请求新候选")
            try:
                proposals = await stage.propose(ctx)
            except BudgetExceeded as exc:
                self._emit(rid, stage.name, it, "budget_exhausted", str(exc))
                break
            except Exception as exc:  # noqa: BLE001
                self._emit(rid, stage.name, it, "propose_error", f"提案失败: {exc}")
                continue

            for cand in proposals:
                try:
                    cand = await stage.apply(cand)
                except Exception as exc:  # noqa: BLE001
                    self._emit(
                        rid,
                        stage.name,
                        it,
                        "apply_failed",
                        f"候选 {cand.id} 物化失败: {exc}",
                        {"candidate_id": cand.id},
                    )
                    continue
                self.archive.save_candidate(cand)

                mini_res = await stage.evaluate(cand, "minibatch")
                self.archive.save_eval(mini_res)
                self._emit(
                    rid,
                    stage.name,
                    it,
                    "minibatch_evaluated",
                    f"候选 {cand.id} minibatch={mini_res.mean:.4f} (冠军={champ_mini.mean:.4f})",
                    {"candidate_id": cand.id, "minibatch_mean": mini_res.mean},
                )

                if (
                    not mini_res.metrics.get("skip_minibatch_prune")
                    and mini_res.mean < champ_mini.mean - 0.13
                    and len(mini_res.per_task) > 0
                ):
                    self._emit(
                        rid,
                        stage.name,
                        it,
                        "minibatch_pruned",
                        f"候选 {cand.id} minibatch={mini_res.mean:.4f} < {champ_mini.mean - 0.13:.4f}，跳过完整 dev",
                    )
                    continue

                dev_res = await stage.evaluate(cand, "dev")
                self.archive.save_eval(dev_res)
                dev_decision = stage.check_gate(dev_res, champ_dev)
                if not dev_decision.passed:
                    self._emit(
                        rid,
                        stage.name,
                        it,
                        "gate_rejected",
                        f"候选 {cand.id} dev={dev_res.mean:.4f} 未过门控：{dev_decision.reason}",
                        {"candidate_id": cand.id, "dev_mean": dev_res.mean},
                    )
                    continue

                holdout_res = await stage.evaluate(cand, "holdout")
                self.archive.save_eval(holdout_res)
                final_decision = stage.check_gate(dev_res, champ_dev, holdout_res, champ_holdout)
                if final_decision.passed:
                    await stage.promote(cand, dev_res)
                    self.archive.set_champion(stage.name, cand.id, dev_res.mean)
                    champion = cand
                    champ_dev = dev_res
                    champ_mini = mini_res
                    champ_holdout = holdout_res
                    self._emit(
                        rid,
                        stage.name,
                        it,
                        "promoted",
                        f"候选 {cand.id} 晋升为新冠军！dev={dev_res.mean:.4f}, holdout={holdout_res.mean:.4f}",
                        {
                            "candidate_id": cand.id,
                            "dev_mean": dev_res.mean,
                            "holdout_mean": holdout_res.mean,
                        },
                    )
                else:
                    self._emit(
                        rid,
                        stage.name,
                        it,
                        "holdout_rejected",
                        f"候选 {cand.id} 未过 holdout 门控：{final_decision.reason}",
                        {"candidate_id": cand.id, "holdout_mean": holdout_res.mean},
                    )

        self._emit(
            rid,
            stage.name,
            iterations,
            "run_finished",
            f"阶段 {stage.name} 进化完成，当前冠军 {champion.id}",
        )
        return champion
