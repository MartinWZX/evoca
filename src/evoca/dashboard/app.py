"""FastAPI dashboard application for visualizing all five EVOCA RSI stages."""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from evoca.cli import collect_doctor_report
from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.core.gate import PairedBootstrapGate
from evoca.core.types import (
    Candidate,
    EvalResult,
    GateDecision,
    ProposalContext,
    SplitName,
    StageName,
)
from evoca.paths import project_root, safe_join
from evoca.teachers.cache import TeacherCache
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter

STAGE_TITLES: dict[StageName, str] = {
    "l1": "L1：外部智能提示词与规则进化",
    "l2": "L2：本地智能体 Harness 与工具进化",
    "l3": "L3：Qwen3 本地模型权重 RSI（QLoRA）",
    "l4": "L4：模型基础架构自进化",
    "l5": "L5：AI Infra 与 Triton 算子优化",
}

_DEMO_JOBS: dict[str, dict[str, Any]] = {}


class _DemoProposal(BaseModel):
    config_text: str
    rationale: str


class _DemoStage:
    """Lightweight deterministic Stage used by Dashboard /api/demo/run for UI demonstration."""

    def __init__(self, stage: StageName, router: TeacherRouter) -> None:
        self.name: StageName = stage
        self.router = router
        self.gate = PairedBootstrapGate(min_delta=0.05, bootstrap_samples=200, bootstrap_prob=0.8)

    def initial_candidate(self) -> Candidate:
        return Candidate(
            id=f"{self.name}-demo-base",
            stage=self.name,
            payload={"version": 0, "strategy": "baseline_direct", "rules": ["简明作答"]},
            created_by="baseline",
            rationale="演示初始基线配置",
        )

    async def propose(self, ctx: ProposalContext) -> list[Candidate]:
        parsed, reply = await self.router.complete_structured(
            f"Demo improve stage={self.name} iter={ctx.iteration}",
            schema=_DemoProposal,
            role="proposer",
        )
        return [
            Candidate(
                id=f"{self.name}-demo-{uuid.uuid4().hex[:6]}",
                stage=self.name,
                parent_ids=[ctx.champion.id],
                payload={
                    "version": ctx.iteration,
                    "strategy": parsed.config_text,
                    "rules": ["逐步推理", "严格按 Final answer 输出"],
                },
                created_by=reply.model,
                rationale=parsed.rationale,
            )
        ]

    async def apply(self, candidate: Candidate) -> Candidate:
        return candidate

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult:
        ver = int(candidate.payload.get("version", 0))
        base = 0.45 + min(ver, 3) * 0.18
        tasks = {f"demo_t{i}": min(1.0, base + (0.05 if i % 2 == 0 else 0.0)) for i in range(12)}
        return EvalResult(
            candidate_id=candidate.id,
            split=split,
            per_task=tasks,
            mean=sum(tasks.values()) / len(tasks),
            metrics={
                "demo": True,
                "throughput_c8": 100.0 + ver * 15.0,
                "p95_c8_s": 1.1,
                "quality_acc": base,
                "vram_mb": 11200,
                "engine": "demo",
            },
        )

    def check_gate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision:
        return self.gate.evaluate(candidate_dev, champion_dev, candidate_holdout, champion_holdout)

    async def promote(self, candidate: Candidate, eval_result: EvalResult) -> None:
        return None


def _get_archive() -> Archive:
    db_path = os.environ.get("EVOCA_DB_PATH", "runs/evoca.db")
    return Archive(db_path=db_path)


def create_app() -> FastAPI:
    app = FastAPI(title="EVOCA 五阶段 RSI 监控面板")
    dash_dir = Path(__file__).resolve().parent
    templates = Jinja2Templates(directory=str(dash_dir / "templates"))
    app.mount("/static", StaticFiles(directory=str(dash_dir / "static")), name="static")

    def _overview_payload(archive: Archive) -> dict[str, Any]:
        cards: list[dict[str, Any]] = []
        datasets: list[dict[str, Any]] = []
        colors = ["#38bdf8", "#34d399", "#fbbf24", "#c084fc", "#f87171"]
        max_len = 0
        for idx, (st, label) in enumerate(STAGE_TITLES.items()):
            cands = archive.list_candidates(st)
            champ = archive.get_champion(st)
            history = archive.list_champion_history(st)
            champ_score = history[-1]["mean_score"] if history else 0.0
            cards.append(
                {
                    "stage": st,
                    "label": label,
                    "champion_id": champ.id if champ else None,
                    "champion_score": champ_score,
                    "candidate_count": len(cands),
                    "promotion_count": len(history),
                    "status": "已晋升" if len(history) > 1 else ("已初始化" if champ else "待运行"),
                }
            )
            scores = [round(float(h["mean_score"]), 4) for h in history]
            max_len = max(max_len, len(scores))
            datasets.append(
                {
                    "label": st.upper(),
                    "data": scores,
                    "borderColor": colors[idx % len(colors)],
                    "tension": 0.2,
                }
            )
        labels = [f"晋升 #{i}" for i in range(max(max_len, 1))]
        recent_events = [e.model_dump(mode="json") for e in archive.list_events(limit=25)]
        return {
            "stage_cards": cards,
            "timeline": {"labels": labels, "datasets": datasets},
            "recent_events": recent_events,
        }

    def _stage_payload(archive: Archive, stage: StageName) -> dict[str, Any]:
        cands = archive.list_candidates(stage)
        champ = archive.get_champion(stage)
        rows: list[dict[str, Any]] = []
        chart_labels: list[str] = []
        chart_scores: list[float] = []
        for c in cands:
            mini = archive.get_latest_eval(c.id, "minibatch")
            dev = archive.get_latest_eval(c.id, "dev")
            holdout = archive.get_latest_eval(c.id, "holdout")
            rows.append(
                {
                    "id": c.id,
                    "parent_ids": c.parent_ids,
                    "created_by": c.created_by,
                    "rationale": c.rationale,
                    "minibatch_mean": mini.mean if mini else None,
                    "dev_mean": dev.mean if dev else None,
                    "holdout_mean": holdout.mean if holdout else None,
                }
            )
            if dev is not None:
                chart_labels.append(c.id)
                chart_scores.append(round(dev.mean, 4))

        champion_diff = ""
        if champ is not None and champ.parent_ids:
            parent = archive.get_candidate(champ.parent_ids[0])
            if parent is not None:
                before = json.dumps(parent.payload, ensure_ascii=False, indent=2).splitlines()
                after = json.dumps(champ.payload, ensure_ascii=False, indent=2).splitlines()
                champion_diff = "\n".join(
                    difflib.unified_diff(
                        before, after, fromfile=parent.id, tofile=champ.id, lineterm=""
                    )
                )

        return {
            "stage": stage,
            "stage_title": STAGE_TITLES[stage],
            "champion_id": champ.id if champ else None,
            "candidates": rows,
            "champion_diff": champion_diff,
            "chart": {
                "labels": chart_labels,
                "datasets": [
                    {
                        "label": f"{stage.upper()} Dev 分数",
                        "data": chart_scores,
                        "borderColor": "#38bdf8",
                        "backgroundColor": "rgba(56,189,248,0.2)",
                        "tension": 0.25,
                    }
                ],
            },
        }

    def _teachers_payload(archive: Archive) -> dict[str, Any]:
        calls = archive.list_teacher_calls(limit=100)
        total = len(calls)
        cached = sum(1 for c in calls if c["cached"])
        total_tok = sum(int(c["total_tokens"]) for c in calls)
        non_cached = [c for c in calls if not c["cached"]]
        avg_lat = (
            sum(float(c["latency_s"]) for c in non_cached) / len(non_cached) if non_cached else 0.0
        )
        ok_cnt = sum(1 for c in calls if c["status"] in ("success", "cached"))
        return {
            "summary": {
                "total_calls": total,
                "cached_calls": cached,
                "total_tokens": total_tok,
                "avg_latency_s": avg_lat,
                "success_rate": (ok_cnt / total) if total else 1.0,
            },
            "calls": calls,
        }

    def _infra_payload(archive: Archive) -> dict[str, Any]:
        evals = archive.list_evals(stage="l5", split="dev")
        rows: list[dict[str, Any]] = []
        points: list[dict[str, float]] = []
        for ev in evals:
            tput = float(ev.metrics.get("throughput_c8", 0.0))
            p95 = float(ev.metrics.get("p95_c8_s", 0.0))
            rows.append(
                {
                    "candidate_id": ev.candidate_id,
                    "throughput_c8": tput,
                    "p95_c8_s": p95,
                    "quality_acc": float(ev.metrics.get("quality_acc", ev.mean)),
                    "vram_mb": ev.metrics.get("vram_mb", "-"),
                    "engine": ev.metrics.get("engine", "vllm"),
                }
            )
            points.append({"x": round(p95, 4), "y": round(tput, 2)})
        return {"rows": rows, "points": points}

    @app.get("/", response_class=HTMLResponse)
    async def page_overview(request: Request) -> HTMLResponse:
        data = _overview_payload(_get_archive())
        return templates.TemplateResponse(
            request,
            "overview.html",
            {
                "active": "overview",
                "stage_cards": data["stage_cards"],
                "recent_events": data["recent_events"],
                "timeline_json": json.dumps(data["timeline"], ensure_ascii=False),
            },
        )

    @app.get("/stage/{stage}", response_class=HTMLResponse)
    async def page_stage(request: Request, stage: StageName) -> HTMLResponse:
        data = _stage_payload(_get_archive(), stage)
        return templates.TemplateResponse(
            request,
            "stage.html",
            {
                "active": stage,
                **data,
                "chart_json": json.dumps(data["chart"], ensure_ascii=False),
            },
        )

    @app.get("/bench", response_class=HTMLResponse)
    async def page_bench(request: Request) -> HTMLResponse:
        archive = _get_archive()
        evals = [e.model_dump(mode="json") for e in archive.list_evals()[-30:]]
        img_dir = safe_join(project_root(), "runs", "bench_images")
        sample_images: list[str] = []
        if img_dir.exists():
            sample_images = sorted(str(p.relative_to(img_dir)) for p in img_dir.rglob("*.png"))[:12]
        return templates.TemplateResponse(
            request,
            "bench.html",
            {"active": "bench", "evals": evals, "sample_images": sample_images},
        )

    @app.get("/bench/image/{rel_path:path}")
    async def serve_bench_image(rel_path: str) -> FileResponse:
        img_dir = safe_join(project_root(), "runs", "bench_images")
        try:
            target = safe_join(img_dir, rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Forbidden path") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(target)

    @app.get("/teachers", response_class=HTMLResponse)
    async def page_teachers(request: Request) -> HTMLResponse:
        data = _teachers_payload(_get_archive())
        return templates.TemplateResponse(
            request,
            "teachers.html",
            {"active": "teachers", **data},
        )

    @app.get("/infra", response_class=HTMLResponse)
    async def page_infra(request: Request) -> HTMLResponse:
        data = _infra_payload(_get_archive())
        return templates.TemplateResponse(
            request,
            "infra.html",
            {
                "active": "infra",
                "rows": data["rows"],
                "scatter_json": json.dumps(data["points"], ensure_ascii=False),
            },
        )

    def _redact_local_root(value: Any) -> Any:
        root_str = str(project_root())
        if isinstance(value, str):
            return value.replace(root_str, "<PROJECT_ROOT>")
        if isinstance(value, dict):
            return {k: _redact_local_root(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_redact_local_root(v) for v in value]
        return value

    @app.get("/doctor", response_class=HTMLResponse)
    async def page_doctor(request: Request) -> HTMLResponse:
        report_path = safe_join(project_root(), "runs", "doctor_last.json")
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            report = collect_doctor_report()
        safe_report = _redact_local_root(report)
        return templates.TemplateResponse(
            request,
            "doctor.html",
            {"active": "doctor", "report": safe_report},
        )

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    async def page_run_detail(request: Request, run_id: str) -> HTMLResponse:
        events = [e.model_dump(mode="json") for e in _get_archive().list_events(run_id=run_id)]
        return templates.TemplateResponse(
            request,
            "run_detail.html",
            {"active": "overview", "run_id": run_id, "events": events},
        )

    @app.get("/logs/view", response_class=HTMLResponse)
    async def page_log_view(request: Request, path: str = Query(...)) -> HTMLResponse:
        runs_dir = safe_join(project_root(), "runs")
        rel = path[5:] if path.startswith("runs/") else path
        try:
            target = safe_join(runs_dir, rel)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Path must stay inside runs/") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Log file not found")
        content = target.read_text(encoding="utf-8", errors="replace")[-30000:]
        content = content.replace(str(project_root()), "<PROJECT_ROOT>")
        return templates.TemplateResponse(
            request,
            "log_view.html",
            {"active": "overview", "rel_path": f"runs/{rel}", "content": content},
        )

    @app.get("/api/overview")
    async def api_overview() -> dict[str, Any]:
        return _overview_payload(_get_archive())

    @app.get("/api/stage/{stage}")
    async def api_stage(stage: StageName) -> dict[str, Any]:
        return _stage_payload(_get_archive(), stage)

    @app.get("/api/teachers")
    async def api_teachers() -> dict[str, Any]:
        return _teachers_payload(_get_archive())

    @app.get("/api/infra")
    async def api_infra() -> dict[str, Any]:
        return _infra_payload(_get_archive())

    @app.get("/api/runs/{run_id}")
    async def api_run_detail(run_id: str) -> dict[str, Any]:
        events = [e.model_dump(mode="json") for e in _get_archive().list_events(run_id=run_id)]
        return {"run_id": run_id, "events": events}

    @app.post("/api/demo/run")
    async def api_demo_run(stage: StageName = "l1") -> dict[str, Any]:
        job_id = f"demo-{stage}-{uuid.uuid4().hex[:8]}"
        _DEMO_JOBS[job_id] = {
            "job_id": job_id,
            "stage": stage,
            "status": "running",
            "champion_id": None,
            "error": None,
        }

        async def _worker() -> None:
            try:
                archive = _get_archive()
                cache = TeacherCache(db_path="runs/demo_teacher_cache.db")
                mock_teacher = MockTeacher(
                    replies=[
                        {
                            "config_text": f"demo_optimized_{stage}_v1",
                            "rationale": "第1轮演示：引入逐步推理规范与结构化校验",
                        },
                        {
                            "config_text": f"demo_optimized_{stage}_v2",
                            "rationale": "第2轮演示：结合 Pareto 父代融合输出约束",
                        },
                    ]
                )
                router = TeacherRouter(
                    backends={"mock": mock_teacher},
                    roles={"proposer": ["mock"]},
                    cache=cache,
                    archive=archive,
                    budget=BudgetTracker(max_calls=10, max_tokens=50_000),
                    use_cache=False,
                )
                demo_stage = _DemoStage(stage, router)
                champ = await EvolutionLoop(archive).run(
                    demo_stage, iterations=2, budget=router.budget, run_id=job_id
                )
                _DEMO_JOBS[job_id]["status"] = "completed"
                _DEMO_JOBS[job_id]["champion_id"] = champ.id
            except Exception as exc:  # noqa: BLE001
                _DEMO_JOBS[job_id]["status"] = "failed"
                _DEMO_JOBS[job_id]["error"] = str(exc)

        asyncio.create_task(_worker())
        return {"job_id": job_id, "status": "running"}

    @app.get("/api/demo/status/{job_id}")
    async def api_demo_status(job_id: str) -> dict[str, Any]:
        job = _DEMO_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    return app


app = create_app()
