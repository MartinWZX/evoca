"""EVOCA L5 stage: external-teacher-driven inference serving & AI Infra optimization."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from evoca.core.gate import ConstrainedGate
from evoca.core.types import (
    Candidate,
    EvalResult,
    GateDecision,
    ProposalContext,
    SplitName,
    StageName,
)
from evoca.paths import project_root, safe_join
from evoca.stages.l5_infra.launcher import benchmark_infra_candidate
from evoca.stages.l5_infra.spec import InfraSpec
from evoca.teachers.router import TeacherRouter, render_prompt


class L5Proposal(BaseModel):
    """Structured teacher proposal for a new serving infrastructure configuration."""

    analysis: str
    infra_spec: InfraSpec
    rationale: str


def baseline_infra_spec() -> InfraSpec:
    """Conservative baseline vLLM config leaving measurable headroom for L5 optimization."""
    return InfraSpec(
        engine="vllm",
        quantization="none",
        kv_cache_dtype="auto",
        max_model_len=8192,
        max_num_seqs=4,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.75,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        enforce_eager=True,
        speculative=None,
        mm_max_pixels=1003520,
    )


class L5InfraStage:
    """EVOCA L5 stage: serving throughput/latency/quality optimization with ConstrainedGate."""

    name: StageName = "l5"

    def __init__(
        self,
        router: TeacherRouter,
        model_path: str = "models/Qwen3-VL-4B-Instruct",
        port: int = 8000,
        fake_mode: bool = False,
        data_dir: str = "runs/l5",
        artifacts_dir: str = "artifacts/l5",
        min_throughput_gain: float = 0.05,
        max_p95_ratio: float = 1.50,
        max_quality_drop: float = 0.02,
    ) -> None:
        self.router = router
        self.model_path = model_path
        self.port = port
        self.fake_mode = fake_mode
        self.data_dir = (
            Path(data_dir) if Path(data_dir).is_absolute() else safe_join(project_root(), data_dir)
        )
        self.artifacts_dir = (
            Path(artifacts_dir)
            if Path(artifacts_dir).is_absolute()
            else safe_join(project_root(), artifacts_dir)
        )
        self.gate = ConstrainedGate(
            min_throughput_gain=min_throughput_gain,
            max_p95_ratio=max_p95_ratio,
            max_quality_drop=max_quality_drop,
        )
        self._history_rows: list[dict[str, Any]] = []

    def initial_candidate(self) -> Candidate:
        spec = baseline_infra_spec()
        return Candidate(
            id="l5-baseline",
            stage="l5",
            payload={"infra_spec": spec.model_dump(mode="json")},
            created_by="baseline",
            rationale="L5 保守基线（vLLM eager 模式、关闭 Prefix Caching/Chunked Prefill、max_num_seqs=4）",
        )

    def _format_history(self, ctx: ProposalContext) -> str:
        if self._history_rows:
            return json.dumps(self._history_rows[-10:], ensure_ascii=False, indent=2)
        champ_m = ctx.champion_eval.metrics if ctx.champion_eval is not None else {}
        return json.dumps(
            [
                {
                    "id": ctx.champion.id,
                    "throughput_c8": champ_m.get("throughput_c8", 0.0),
                    "p95_c8_s": champ_m.get("p95_c8_s", 0.0),
                    "ttft_p50_ms": champ_m.get("ttft_p50_ms", 0.0),
                    "quality_acc": champ_m.get("quality_acc", 0.0),
                    "vram_mb": champ_m.get("vram_mb", 0),
                    "infra_spec": ctx.champion.payload.get("infra_spec", {}),
                }
            ],
            ensure_ascii=False,
            indent=2,
        )

    async def propose(self, ctx: ProposalContext) -> list[Candidate]:
        champ_spec = ctx.champion.payload.get("infra_spec", {})
        prompt = render_prompt(
            "l5_propose.j2",
            max_quality_drop=self.gate.max_quality_drop,
            max_p95_ratio=self.gate.max_p95_ratio,
            history=self._format_history(ctx),
            champion_infra_json=json.dumps(champ_spec, ensure_ascii=False, indent=2),
        )
        proposal, reply = await self.router.complete_structured(
            prompt,
            schema=L5Proposal,
            role="proposer",
        )
        cand_id = f"l5-iter{ctx.iteration}-{uuid.uuid4().hex[:6]}"
        return [
            Candidate(
                id=cand_id,
                stage="l5",
                parent_ids=[ctx.champion.id],
                payload={
                    "infra_spec": proposal.infra_spec.model_dump(mode="json"),
                    "analysis": proposal.analysis,
                },
                created_by=reply.model,
                rationale=proposal.rationale,
            )
        ]

    async def apply(self, candidate: Candidate) -> Candidate:
        spec = InfraSpec.model_validate(candidate.payload.get("infra_spec", {}))
        spec_path = self.data_dir / "specs" / f"{candidate.id}.yaml"
        spec.to_yaml(spec_path)
        candidate.payload["infra_spec"] = spec.model_dump(mode="json")
        try:
            candidate.payload["spec_path"] = str(spec_path.relative_to(project_root()))
        except ValueError:
            candidate.payload["spec_path"] = str(spec_path)
        return candidate

    def _run_benchmark_once(self, candidate: Candidate) -> dict[str, Any]:
        result_path = self.data_dir / "results" / f"{candidate.id}.json"
        if result_path.is_file():
            return dict(json.loads(result_path.read_text(encoding="utf-8")))

        spec = InfraSpec.model_validate(candidate.payload["infra_spec"])
        result_path.parent.mkdir(parents=True, exist_ok=True)

        if self.fake_mode:
            # Deterministic synthetic infra metrics reflecting CUDA Graph / batching / prefix caching gains.
            tput = 110.0
            if not spec.enforce_eager:
                tput += 45.0
            if spec.enable_prefix_caching:
                tput += 20.0
            if spec.enable_chunked_prefill:
                tput += 15.0
            if spec.max_num_seqs >= 8:
                tput += 35.0
            p95 = max(0.35, 1.8 - (tput - 110.0) * 0.004)
            qual = 0.7750
            report: dict[str, Any] = {
                "launch_failed": False,
                "engine": spec.engine,
                "throughput_c1": round(tput * 0.25, 2),
                "throughput_c4": round(tput * 0.65, 2),
                "throughput_c8": round(tput, 2),
                "p50_c8_s": round(p95 * 0.75, 4),
                "p95_c8_s": round(p95, 4),
                "ttft_p50_ms": 65.0,
                "tpot_ms": round(1000.0 / max(1.0, tput / 8.0), 2),
                "error_rate": 0.0,
                "vram_mb": int(spec.gpu_memory_utilization * 15500),
                "quality_acc": qual,
                "dev_per_suite": {
                    "gsm8k": 0.9,
                    "mbpp": 0.7,
                    "tool_tasks": 0.6,
                    "vision_synth": 0.9,
                },
                "dev_per_task": {f"fake_t{i}": 1.0 if i < 31 else 0.0 for i in range(40)},
                "holdout_quality_acc": qual,
                "holdout_per_suite": {
                    "gsm8k": 0.9,
                    "mbpp": 0.7,
                    "tool_tasks": 0.6,
                    "vision_synth": 0.9,
                },
                "holdout_per_task": {f"fake_h{i}": 1.0 if i < 15 else 0.0 for i in range(20)},
            }
        else:
            report = benchmark_infra_candidate(
                spec=spec,
                candidate_id=candidate.id,
                model_path=self.model_path,
                port=self.port,
            )

        result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        self._history_rows.append(
            {
                "id": candidate.id,
                "launch_failed": report.get("launch_failed", False),
                "error": report.get("error", ""),
                "throughput_c1": report.get("throughput_c1", 0.0),
                "throughput_c4": report.get("throughput_c4", 0.0),
                "throughput_c8": report.get("throughput_c8", 0.0),
                "p95_c8_s": report.get("p95_c8_s", 0.0),
                "ttft_p50_ms": report.get("ttft_p50_ms", 0.0),
                "quality_acc": report.get("quality_acc", 0.0),
                "holdout_quality_acc": report.get("holdout_quality_acc", 0.0),
                "vram_mb": report.get("vram_mb", 0),
                "infra_spec": candidate.payload.get("infra_spec", {}),
            }
        )
        return report

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult:
        report = await asyncio.to_thread(self._run_benchmark_once, candidate)
        tput_c8 = float(report.get("throughput_c8", 0.0))
        metrics: dict[str, Any] = {
            "launch_failed": bool(report.get("launch_failed", False)),
            "engine": report.get("engine", "vllm"),
            "throughput_c1": float(report.get("throughput_c1", 0.0)),
            "throughput_c4": float(report.get("throughput_c4", 0.0)),
            "throughput_c8": tput_c8,
            "p50_c8_s": float(report.get("p50_c8_s", 0.0)),
            "p95_c8_s": float(report.get("p95_c8_s", 0.0)),
            "ttft_p50_ms": float(report.get("ttft_p50_ms", 0.0)),
            "tpot_ms": float(report.get("tpot_ms", 0.0)),
            "error_rate": float(report.get("error_rate", 0.0)),
            "vram_mb": int(report.get("vram_mb", 0)),
            "quality_acc": float(report.get("quality_acc", 0.0)),
            "holdout_quality_acc": float(report.get("holdout_quality_acc", 0.0)),
            "per_suite": report.get("dev_per_suite", {})
            if split != "holdout"
            else report.get("holdout_per_suite", {}),
            "skip_minibatch_prune": True,
        }
        per_task = (
            dict(report.get("holdout_per_task", {}))
            if split == "holdout"
            else dict(report.get("dev_per_task", {}))
        )
        return EvalResult(
            candidate_id=candidate.id,
            split=split,
            per_task=per_task,
            mean=round(tput_c8, 4),
            metrics=metrics,
        )

    def check_gate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision:
        if candidate_dev.metrics.get("launch_failed"):
            return GateDecision(passed=False, reason="推理服务启动或压测失败")
        if float(candidate_dev.metrics.get("error_rate", 0.0)) > 0.05:
            return GateDecision(
                passed=False,
                reason=f"并发错误率过高: {candidate_dev.metrics.get('error_rate')}",
            )
        decision = self.gate.evaluate(candidate_dev, champion_dev)
        if not decision.passed:
            return decision
        if candidate_holdout is not None and champion_holdout is not None:
            cand_hq = float(candidate_holdout.metrics.get("holdout_quality_acc", 0.0))
            champ_hq = float(champion_holdout.metrics.get("holdout_quality_acc", 0.0))
            hq_delta = cand_hq - champ_hq
            if round(hq_delta, 6) < -0.05:
                return GateDecision(
                    passed=False,
                    reason=f"Holdout 质量探针下降 {-hq_delta:.3f} > 0.050",
                    dev_delta=decision.dev_delta,
                    holdout_delta=hq_delta,
                )
        return decision

    async def promote(self, candidate: Candidate, eval_result: EvalResult) -> None:
        spec = InfraSpec.model_validate(candidate.payload["infra_spec"])
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        spec.to_yaml(self.artifacts_dir / "champion_infra.yaml")

        serving_spec = spec.to_serving_spec(model_path=self.model_path, port=self.port)
        serving_yaml = self.artifacts_dir / "champion_serving.yaml"
        serving_yaml.write_text(
            yaml.safe_dump(
                serving_spec.model_dump(mode="json"),
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        meta_path = self.artifacts_dir / "champion_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "candidate_id": candidate.id,
                    "throughput_c8": eval_result.metrics.get("throughput_c8"),
                    "p95_c8_s": eval_result.metrics.get("p95_c8_s"),
                    "ttft_p50_ms": eval_result.metrics.get("ttft_p50_ms"),
                    "quality_acc": eval_result.metrics.get("quality_acc"),
                    "holdout_quality_acc": eval_result.metrics.get("holdout_quality_acc"),
                    "vram_mb": eval_result.metrics.get("vram_mb"),
                    "rationale": candidate.rationale,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
