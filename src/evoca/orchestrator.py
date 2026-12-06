"""Top-level pipeline orchestrator across L1-L5 plus manual promote/rollback helpers."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Any

import yaml

from evoca.agent.harness import HarnessSpec
from evoca.agent.prompt import PromptBundle
from evoca.bench.suites import ensure_suites_built
from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.core.events import EvolutionEvent
from evoca.core.types import Candidate, StageName
from evoca.local.client import LocalLLM
from evoca.local.fake import FakeLocalLLM
from evoca.local.server import ServerManager, ServingSpec
from evoca.paths import project_root, safe_join
from evoca.stages.l1_prompt import L1PromptStage
from evoca.stages.l2_harness import L2HarnessStage
from evoca.stages.l3_weights.stage import L3WeightsStage
from evoca.stages.l4_arch.spec import ArchSpec
from evoca.stages.l4_arch.stage import L4ArchStage
from evoca.stages.l5_infra.kernels.bench import evolve_triton_kernels
from evoca.stages.l5_infra.spec import InfraSpec
from evoca.stages.l5_infra.stage import L5InfraStage
from evoca.teachers.cache import TeacherCache
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter


@dataclass
class StageStatus:
    stage: str
    implemented: bool
    description: str


def list_stage_statuses() -> list[StageStatus]:
    return [
        StageStatus("l1", True, "L1 外部智能提示词与规则进化（PromptBundle）"),
        StageStatus("l2", True, "L2 本地智能体 Harness 与沙盒工具插件进化"),
        StageStatus("l3", True, "L3 Qwen3-VL 本地权重 RSI（ReST-EM + QLoRA + DPO）"),
        StageStatus("l4", True, "L4 模型基础架构自进化与 Qwen3-0.6B MoE 嫁接"),
        StageStatus("l5", True, "L5 AI Infra 推理调优与 Triton GPU 算子自进化"),
    ]


def export_champion_artifacts(
    stage: StageName,
    candidate: Candidate,
    archive: Archive,
) -> list[str]:
    """Export the champion artifact files for a given stage when promoting or rolling back."""
    root = project_root()
    eval_dev = archive.get_latest_eval(candidate.id, "dev")
    written: list[str] = []

    if stage == "l1":
        dest = safe_join(root, "artifacts", "l1", "champion.yaml")
        PromptBundle.model_validate(candidate.payload).save_yaml(dest)
        written.append("artifacts/l1/champion.yaml")
    elif stage == "l2":
        dest = safe_join(root, "artifacts", "l2", "champion.yaml")
        HarnessSpec.model_validate(candidate.payload.get("spec", {})).save_yaml(dest)
        written.append("artifacts/l2/champion.yaml")
    elif stage == "l3":
        dest = safe_join(root, "artifacts", "l3", "champion.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "candidate_id": candidate.id,
            "model_path": candidate.payload.get("model_path"),
            "adapter_path": candidate.payload.get("adapter_path"),
            "dev_mean": eval_dev.mean if eval_dev else 0.0,
            "per_suite": eval_dev.metrics.get("per_suite", {}) if eval_dev else {},
            "train_meta": candidate.payload.get("train_meta", {}),
        }
        dest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append("artifacts/l3/champion.json")
    elif stage == "l4":
        dest = safe_join(root, "artifacts", "l4", "champion_arch.yaml")
        spec = ArchSpec.model_validate(candidate.payload.get("arch_spec", {}))
        spec.to_yaml(dest)
        meta = safe_join(root, "artifacts", "l4", "champion_meta.json")
        meta.write_text(
            json.dumps(
                {
                    "candidate_id": candidate.id,
                    "val_loss": eval_dev.metrics.get("val_loss") if eval_dev else None,
                    "perplexity": eval_dev.metrics.get("perplexity") if eval_dev else None,
                    "tokens_per_sec": eval_dev.metrics.get("tokens_per_sec") if eval_dev else None,
                    "total_params": eval_dev.metrics.get("total_params") if eval_dev else None,
                    "active_params": eval_dev.metrics.get("active_params") if eval_dev else None,
                    "rationale": candidate.rationale,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        written.extend(["artifacts/l4/champion_arch.yaml", "artifacts/l4/champion_meta.json"])
    elif stage == "l5":
        infra_dest = safe_join(root, "artifacts", "l5", "champion_infra.yaml")
        infra_spec = InfraSpec.model_validate(candidate.payload.get("infra_spec", {}))
        infra_spec.to_yaml(infra_dest)
        serving_spec = infra_spec.to_serving_spec()
        serv_dest = safe_join(root, "artifacts", "l5", "champion_serving.yaml")
        serv_dest.write_text(
            yaml.safe_dump(
                serving_spec.model_dump(mode="json"), sort_keys=False, allow_unicode=True
            ),
            encoding="utf-8",
        )
        meta_dest = safe_join(root, "artifacts", "l5", "champion_meta.json")
        meta_dest.write_text(
            json.dumps(
                {
                    "candidate_id": candidate.id,
                    "throughput_c8": eval_dev.metrics.get("throughput_c8") if eval_dev else None,
                    "p95_c8_s": eval_dev.metrics.get("p95_c8_s") if eval_dev else None,
                    "ttft_p50_ms": eval_dev.metrics.get("ttft_p50_ms") if eval_dev else None,
                    "quality_acc": eval_dev.metrics.get("quality_acc") if eval_dev else None,
                    "holdout_quality_acc": (
                        eval_dev.metrics.get("holdout_quality_acc") if eval_dev else None
                    ),
                    "vram_mb": eval_dev.metrics.get("vram_mb") if eval_dev else None,
                    "rationale": candidate.rationale,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        written.extend(
            [
                "artifacts/l5/champion_infra.yaml",
                "artifacts/l5/champion_serving.yaml",
                "artifacts/l5/champion_meta.json",
            ]
        )
    return written


def set_stage_champion(
    stage: StageName,
    candidate_id: str,
    action: str = "promote",
    archive: Archive | None = None,
    export_artifacts: bool = True,
) -> dict[str, Any]:
    """Manually promote or roll back a stage champion in Archive and optionally export artifacts."""
    arch = archive or Archive()
    cand = arch.get_candidate(candidate_id)
    if cand is None or cand.stage != stage:
        raise ValueError(f"Candidate '{candidate_id}' not found in stage '{stage}'")

    ev = arch.get_latest_eval(candidate_id, "dev")
    score = ev.mean if ev is not None else 0.0
    arch.set_champion(stage, candidate_id, score)
    arch.record_event(
        EvolutionEvent(
            run_id=f"manual-{action}-{stage}-{uuid.uuid4().hex[:6]}",
            stage=stage,
            iteration=0,
            event_type=f"manual_{action}",
            message=f"手动{'晋升' if action == 'promote' else '回滚'}阶段 {stage} 冠军为 {candidate_id} (dev={score:.4f})",
            data={"candidate_id": candidate_id, "score": score},
        )
    )
    files = export_champion_artifacts(stage, cand, arch) if export_artifacts else []
    return {"stage": stage, "candidate_id": candidate_id, "score": score, "exported": files}


def _build_fake_router(archive: Archive, budget: BudgetTracker) -> TeacherRouter:
    mock_replies: list[str | dict[str, Any]] = [
        {
            "analysis": "Fake L1 prompt optimization",
            "new_bundle": {
                "system_prompt": "You are an accurate problem solver.",
                "rules": ["Think step by step before answering."],
                "few_shot": [],
                "output_format": "End with: Final answer: <value>",
            },
            "rationale": "Fake E2E L1 prompt boost",
        },
        {
            "analysis": "Fake L2 harness optimization",
            "spec": {
                "mode": "react",
                "max_steps": 3,
                "tools": ["calculator", "text_ops"],
                "self_consistency_n": 1,
                "reflection": False,
                "verifier": "none",
                "answer_extraction": "final_answer_regex",
                "temperature": 0.0,
                "max_tokens": 256,
                "image_max_pixels": 200704,
            },
            "new_tools": [],
            "rationale": "Fake E2E L2 harness boost",
        },
        {
            "solution": "Final answer: 42",
        },
        {
            "analysis": "Fake L1 polish optimization",
            "new_bundle": {
                "system_prompt": "You are EVOCA's refined problem solver.",
                "rules": ["Verify arithmetic with tools when available."],
                "few_shot": [],
                "output_format": "Final answer: <value>",
            },
            "rationale": "Fake E2E L1 post-L3 polish",
        },
        {
            "analysis": "Fake L4 architecture optimization",
            "arch_spec": {
                "d_model": 64,
                "n_layers": 2,
                "vocab_size": 8192,
                "max_seq_len": 64,
                "layer_pattern": ["mamba", "attn"],
                "attention": {"kind": "gqa", "n_heads": 4, "n_kv_heads": 2, "qk_norm": True},
                "mlp": {"kind": "swiglu", "d_ff": 128},
                "norm": "rmsnorm",
            },
            "custom_block": None,
            "rationale": "Fake E2E L4 Mamba + GQA + RMSNorm",
        },
        {
            "analysis": "Fake L5 infra optimization",
            "infra_spec": {
                "engine": "vllm",
                "quantization": "none",
                "kv_cache_dtype": "auto",
                "max_model_len": 8192,
                "max_num_seqs": 16,
                "max_num_batched_tokens": 4096,
                "gpu_memory_utilization": 0.82,
                "enable_prefix_caching": True,
                "enable_chunked_prefill": True,
                "enforce_eager": False,
                "speculative": None,
                "mm_max_pixels": 602112,
            },
            "rationale": "Fake E2E L5 CUDA Graph + Prefix Caching",
        },
    ]
    return TeacherRouter(
        backends={"mock": MockTeacher(replies=mock_replies)},
        roles={"proposer": ["mock"], "generator": ["mock"], "judge": ["mock"]},
        cache=TeacherCache(db_path="runs/fake_teacher_cache.db"),
        archive=archive,
        budget=budget,
        use_cache=False,
    )


async def run_full_pipeline_async(
    iterations: int = 2,
    teacher_budget: int = 40,
    fake: bool = False,
    concurrency: int = 8,
    l4_time_budget: float = 120.0,
    archive: Archive | None = None,
) -> dict[str, Any]:
    """Run the complete EVOCA L1 -> L2 -> L3 -> L1(polish) -> L4 -> L5 RSI pipeline."""
    ensure_suites_built()
    arch = archive or Archive()
    budget = BudgetTracker(max_calls=teacher_budget, max_tokens=2_500_000)
    run_tag = f"all-{uuid.uuid4().hex[:8]}"

    arch.record_event(
        EvolutionEvent(
            run_id=run_tag,
            stage="l1",
            iteration=0,
            event_type="pipeline_started",
            message=f"启动五阶段全链路进化（L1->L2->L3->L1->L4->L5, fake={fake}, iterations={iterations}）",
        )
    )

    if fake:
        router = _build_fake_router(arch, budget)
        client: LocalLLM | FakeLocalLLM = FakeLocalLLM()
        loop = EvolutionLoop(arch)

        c_l1 = await loop.run(
            L1PromptStage(
                router=router,
                client=client,
                concurrency=concurrency,
                champion_yaml_path="artifacts/l1_fake/champion.yaml",
            ),
            iterations=iterations,
            budget=budget,
            run_id=f"{run_tag}-l1",
        )
        l1_fake_bundle = PromptBundle.load_yaml("artifacts/l1_fake/champion.yaml")
        c_l2 = await loop.run(
            L2HarnessStage(
                router=router,
                client=client,
                prompt_bundle=l1_fake_bundle,
                concurrency=concurrency,
                champion_yaml_path="artifacts/l2_fake/champion.yaml",
                tools_dir_rel="artifacts/l2_fake/tools",
            ),
            iterations=iterations,
            budget=budget,
            run_id=f"{run_tag}-l2",
        )
        c_l3 = await loop.run(
            L3WeightsStage(
                router=router,
                fake_mode=True,
                concurrency=concurrency,
                champion_json_path="artifacts/l3_fake/champion.json",
            ),
            iterations=iterations,
            budget=budget,
            run_id=f"{run_tag}-l3",
        )
        c_l1_polish = await loop.run(
            L1PromptStage(
                router=router,
                client=client,
                concurrency=concurrency,
                champion_yaml_path="artifacts/l1_fake/champion.yaml",
            ),
            iterations=1,
            budget=budget,
            run_id=f"{run_tag}-l1-polish",
        )
        c_l4 = await loop.run(
            L4ArchStage(
                router=router,
                time_budget_s=1.0,
                fake_mode=True,
                data_dir="runs/l4_fake",
                artifacts_dir="artifacts/l4_fake",
            ),
            iterations=iterations,
            budget=budget,
            run_id=f"{run_tag}-l4",
        )
        c_l5 = await loop.run(
            L5InfraStage(
                router=router,
                fake_mode=True,
                data_dir="runs/l5_fake",
                artifacts_dir="artifacts/l5_fake",
            ),
            iterations=iterations,
            budget=budget,
            run_id=f"{run_tag}-l5",
        )
        summary = {
            "run_id": run_tag,
            "fake": True,
            "champions": {
                "l1": c_l1.id,
                "l2": c_l2.id,
                "l3": c_l3.id,
                "l1_polish": c_l1_polish.id,
                "l4": c_l4.id,
                "l5": c_l5.id,
            },
            "teacher_calls_used": budget.calls_used,
        }
        arch.record_event(
            EvolutionEvent(
                run_id=run_tag,
                stage="l5",
                iteration=iterations,
                event_type="pipeline_finished",
                message="五阶段全链路进化（fake 模式）完成",
                data=summary,
            )
        )
        return summary

    # Live GPU execution: manage single-GPU inference server cleanly between stages.
    router = TeacherRouter.from_config(archive=arch, budget=budget)
    loop = EvolutionLoop(arch)

    spec = ServingSpec.from_yaml("configs/serving/default_vllm.yaml")
    mgr = ServerManager(spec)
    if not mgr.is_healthy():
        spec = mgr.start(log_name="vllm_all_l1_l2.log")
    try:
        local_client = LocalLLM(base_url=f"{mgr.base_url}/v1", model=spec.served_model_name)
        c_l1 = await loop.run(
            L1PromptStage(router=router, client=local_client, concurrency=concurrency),
            iterations=iterations,
            budget=budget,
            run_id=f"{run_tag}-l1",
        )
        c_l2 = await loop.run(
            L2HarnessStage(router=router, client=local_client, concurrency=concurrency),
            iterations=iterations,
            budget=budget,
            run_id=f"{run_tag}-l2",
        )
    finally:
        mgr.stop()

    l3_stage = L3WeightsStage(router=router, fake_mode=False, concurrency=concurrency)
    try:
        c_l3 = await loop.run(l3_stage, iterations=1, budget=budget, run_id=f"{run_tag}-l3")
    finally:
        l3_stage.stop_server()

    # Short post-L3 prompt polish using latest serving config.
    if not mgr.is_healthy():
        spec = mgr.start(log_name="vllm_all_l1_polish.log")
    try:
        local_client = LocalLLM(base_url=f"{mgr.base_url}/v1", model=spec.served_model_name)
        c_l1_polish = await loop.run(
            L1PromptStage(router=router, client=local_client, concurrency=concurrency),
            iterations=1,
            budget=budget,
            run_id=f"{run_tag}-l1-polish",
        )
    finally:
        mgr.stop()

    c_l4 = await loop.run(
        L4ArchStage(router=router, time_budget_s=l4_time_budget, fake_mode=False),
        iterations=iterations,
        budget=budget,
        run_id=f"{run_tag}-l4",
    )
    c_l5 = await loop.run(
        L5InfraStage(router=router, fake_mode=False),
        iterations=iterations,
        budget=budget,
        run_id=f"{run_tag}-l5",
    )
    await evolve_triton_kernels(router=router, ops=("rmsnorm", "swiglu"), iterations=2)

    summary = {
        "run_id": run_tag,
        "fake": False,
        "champions": {
            "l1": c_l1.id,
            "l2": c_l2.id,
            "l3": c_l3.id,
            "l1_polish": c_l1_polish.id,
            "l4": c_l4.id,
            "l5": c_l5.id,
        },
        "teacher_calls_used": budget.calls_used,
    }
    arch.record_event(
        EvolutionEvent(
            run_id=run_tag,
            stage="l5",
            iteration=iterations,
            event_type="pipeline_finished",
            message="五阶段全链路真实进化完成",
            data=summary,
        )
    )
    return summary


def run_full_pipeline(
    iterations: int = 2,
    teacher_budget: int = 40,
    fake: bool = False,
    concurrency: int = 8,
    l4_time_budget: float = 120.0,
    archive: Archive | None = None,
) -> dict[str, Any]:
    """Synchronous entry point for CLI and tests."""
    return asyncio.run(
        run_full_pipeline_async(
            iterations=iterations,
            teacher_budget=teacher_budget,
            fake=fake,
            concurrency=concurrency,
            l4_time_budget=l4_time_budget,
            archive=archive,
        )
    )
