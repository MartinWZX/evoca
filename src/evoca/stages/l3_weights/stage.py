"""L3 stage: ReST-EM / STaR + teacher distillation + subprocess QLoRA + vLLM LoRA eval."""

from __future__ import annotations

import json
import subprocess  # nosec B404
import sys
import uuid
from typing import Any

from evoca.agent.harness import HarnessSpec
from evoca.agent.loop import AgentLoop
from evoca.agent.prompt import PromptBundle
from evoca.bench.runner import BenchmarkRunner
from evoca.bench.tasks import SuiteName, Task
from evoca.core.gate import PairedBootstrapGate
from evoca.core.gpu import GpuLease
from evoca.core.types import (
    Candidate,
    EvalResult,
    GateDecision,
    ProposalContext,
    SplitName,
    StageName,
)
from evoca.local.client import LocalLLM
from evoca.local.fake import FakeLocalLLM
from evoca.local.server import ServerManager, ServingSpec
from evoca.logging import get_logger
from evoca.paths import project_root, safe_join
from evoca.stages.l3_weights.collect import collect_and_distill, select_stratified_train_tasks
from evoca.stages.l3_weights.dataset import build_sft_and_dpo_datasets
from evoca.teachers.router import TeacherRouter

logger = get_logger(__name__)


def _run_subprocess_logged(
    cmd: list[str], log_rel: str, timeout: int = 1800
) -> subprocess.CompletedProcess[str]:
    root = project_root()
    log_abs = safe_join(root, log_rel)
    log_abs.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(  # nosec B603
        cmd,
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    combined = (
        f"$ {' '.join(cmd)}\n\n=== STDOUT ===\n{proc.stdout}\n\n=== STDERR ===\n{proc.stderr}\n"
    )
    log_abs.write_text(combined, encoding="utf-8")
    return proc


class L3WeightsStage:
    """Evolves local Qwen3-VL weights via ReST-EM, verified teacher distillation, and QLoRA."""

    name: StageName = "l3"

    def __init__(
        self,
        router: TeacherRouter,
        serving_config: str = "configs/serving/default_vllm.yaml",
        fake_mode: bool = False,
        per_suite_train: int = 20,
        k_samples: int = 4,
        max_distill_tasks: int = 20,
        concurrency: int = 8,
        suites: list[SuiteName] | None = None,
        custom_splits: dict[SplitName, list[Task]] | None = None,
        gate: PairedBootstrapGate | None = None,
        champion_json_path: str = "artifacts/l3/champion.json",
        max_steps: int = -1,
    ) -> None:
        self.router = router
        self.serving_config = serving_config
        self.base_spec = ServingSpec.from_yaml(serving_config)
        self.fake_mode = fake_mode
        self.per_suite_train = per_suite_train
        self.k_samples = k_samples
        self.max_distill_tasks = max_distill_tasks
        self.concurrency = concurrency
        self.suites = suites
        self.custom_splits = custom_splits
        self.gate = gate or PairedBootstrapGate(
            min_delta=0.01,
            bootstrap_samples=1000,
            bootstrap_prob=0.90,
            max_holdout_regression=0.02,
        )
        self.champion_json_path = champion_json_path
        self.max_steps = max_steps

        # Load L1 champion bundle and ensure a clean output format rule for consistent SFT distillation
        bundle = PromptBundle.load_yaml("artifacts/l1/champion.yaml")
        if not bundle.output_format.strip():
            bundle.output_format = "Always end with: Final answer: <value>"
        self.prompt_bundle = bundle
        # Evaluate intrinsic weight gains cleanly in direct mode
        self.eval_harness = HarnessSpec(
            mode="direct",
            tools=[],
            max_tokens=512,
            image_max_pixels=401408,
            temperature=0.0,
        )
        self.runner = BenchmarkRunner(concurrency=concurrency)
        self._active_lora_key: str | None = None
        self._server_mgr: ServerManager | None = None
        self._prior_sft_paths: list[str] = []

    def stop_server(self) -> None:
        if self._server_mgr is not None:
            self._server_mgr.stop()
            self._server_mgr = None
            self._active_lora_key = None
        else:
            ServerManager(self.base_spec).stop()

    def _ensure_server(
        self, lora_name: str | None = None, adapter_dir: str | None = None
    ) -> LocalLLM:
        desired_key = f"{lora_name}={adapter_dir}" if lora_name and adapter_dir else "base"
        if (
            self._server_mgr is not None
            and self._active_lora_key == desired_key
            and self._server_mgr.is_healthy()
        ):
            return LocalLLM(
                base_url=f"{self._server_mgr.base_url}/v1",
                model=self._server_mgr.spec.served_model_name,
            )

        self.stop_server()
        spec = self.base_spec.model_copy(deep=True)
        if lora_name and adapter_dir:
            spec.enable_lora = True
            spec.max_lora_rank = 64
            spec.lora_modules = {lora_name: adapter_dir}
        else:
            spec.enable_lora = False
            spec.lora_modules = {}

        mgr = ServerManager(spec)
        log_name = f"vllm_l3_{lora_name or 'base'}.log"
        used = mgr.start(log_name=log_name)
        self._server_mgr = mgr
        self._active_lora_key = desired_key
        return LocalLLM(base_url=f"{mgr.base_url}/v1", model=used.served_model_name)

    def initial_candidate(self) -> Candidate:
        return Candidate(
            id="l3-baseline",
            stage="l3",
            parent_ids=[],
            payload={
                "model_path": self.base_spec.model_path,
                "adapter_path": None,
                "sft_count": 0,
                "dpo_count": 0,
            },
            created_by="baseline",
            rationale="L3 基线未微调权重（Qwen3-VL 原始权重）",
        )

    async def propose(self, ctx: ProposalContext) -> list[Candidate]:
        iter_name = f"iter_{ctx.iteration}_{uuid.uuid4().hex[:6]}"
        cand_id = f"l3-{iter_name}"

        if self.fake_mode:
            return [
                Candidate(
                    id=cand_id,
                    stage="l3",
                    parent_ids=[ctx.champion.id],
                    payload={
                        "iter_name": iter_name,
                        "model_path": self.base_spec.model_path,
                        "adapter_path": f"runs/l3/adapters/{iter_name}",
                        "sft_count": 64,
                        "dpo_count": 16,
                        "fake_improved": True,
                    },
                    created_by="mock-qlora",
                    rationale="L3 模拟 ReST-EM + 教师蒸馏 QLoRA 权重迭代",
                )
            ]

        client = self._ensure_server()
        train_tasks = select_stratified_train_tasks(
            per_suite=self.per_suite_train, suites=self.suites
        )
        samples = await collect_and_distill(
            client=client,
            router=self.router,
            tasks=train_tasks,
            prompt_bundle=self.prompt_bundle,
            harness=self.eval_harness,
            k_samples=self.k_samples,
            temperature=0.8,
            concurrency=self.concurrency,
            max_distill_tasks=self.max_distill_tasks,
            enable_synth=True,
        )
        ds_bundle = build_sft_and_dpo_datasets(
            samples=samples,
            system_message=self.prompt_bundle.render_system_message(),
            iter_name=iter_name,
            prior_sft_paths=list(self._prior_sft_paths),
            replay_ratio=0.20,
            max_sft=450,
        )
        self._prior_sft_paths.append(ds_bundle.sft_path)

        return [
            Candidate(
                id=cand_id,
                stage="l3",
                parent_ids=[ctx.champion.id],
                payload={
                    "iter_name": iter_name,
                    "model_path": self.base_spec.model_path,
                    "sft_path": ds_bundle.sft_path,
                    "dpo_path": ds_bundle.dpo_path,
                    "summary_path": ds_bundle.summary_path,
                    "sft_count": ds_bundle.sft_count,
                    "dpo_count": ds_bundle.dpo_count,
                    "local_correct_count": ds_bundle.local_correct_count,
                    "teacher_distill_count": ds_bundle.teacher_distill_count,
                    "adapter_path": f"runs/l3/adapters/{iter_name}",
                    "meta_path": f"artifacts/l3/adapters/{iter_name}/meta.json",
                },
                created_by="rest-em+teacher-distill",
                rationale=(
                    f"ReST-EM 采样({ds_bundle.local_correct_count} 条本地正确) + "
                    f"教师蒸馏({ds_bundle.teacher_distill_count} 条验证纠错) + "
                    f"DPO 偏好对({ds_bundle.dpo_count} 条) QLoRA 微调"
                ),
            )
        ]

    async def apply(self, candidate: Candidate) -> Candidate:
        adapter_path = candidate.payload.get("adapter_path")
        if not adapter_path or self.fake_mode:
            return candidate

        sft_path = str(candidate.payload.get("sft_path", ""))
        dpo_path = str(candidate.payload.get("dpo_path", ""))
        meta_path = str(candidate.payload.get("meta_path", "artifacts/l3/adapters/last_meta.json"))
        model_path = str(candidate.payload.get("model_path", self.base_spec.model_path))

        # Stop vLLM BEFORE acquiring GPU lock so full 16GB VRAM is available to child trainer process
        self.stop_server()

        with GpuLease("l3_qlora_train", timeout_seconds=60.0):
            succeeded = False
            last_err = ""
            for seq_len in (2048, 1024):
                cmd = [
                    sys.executable,
                    "-m",
                    "evoca.stages.l3_weights.train_sft",
                    "--model",
                    model_path,
                    "--dataset",
                    sft_path,
                    "--output-dir",
                    str(adapter_path),
                    "--meta-path",
                    meta_path,
                    "--seq-len",
                    str(seq_len),
                    "--max-pixels",
                    "200704",
                    "--lora-r",
                    "16",
                    "--lora-alpha",
                    "32",
                    "--lr",
                    "1e-4",
                    "--grad-accum",
                    "8",
                    "--epochs",
                    "1.0",
                    "--max-steps",
                    str(self.max_steps),
                ]
                proc = _run_subprocess_logged(cmd, "runs/l3/train_last.log", timeout=1800)
                if proc.returncode == 0:
                    succeeded = True
                    break
                last_err = proc.stderr[-800:] or proc.stdout[-800:]
                logger.warning(
                    "L3 SFT failed at seq_len=%d (rc=%d), retrying lower seq_len if available",
                    seq_len,
                    proc.returncode,
                )

            if not succeeded:
                raise RuntimeError(f"L3 QLoRA SFT failed: {last_err}")

            # Optional lightweight DPO refinement when sufficient preference pairs exist
            dpo_count = int(candidate.payload.get("dpo_count", 0))
            if dpo_count >= 8 and dpo_path:
                dpo_cmd = [
                    sys.executable,
                    "-m",
                    "evoca.stages.l3_weights.train_dpo",
                    "--model",
                    model_path,
                    "--adapter-dir",
                    str(adapter_path),
                    "--dataset",
                    dpo_path,
                    "--meta-path",
                    meta_path,
                    "--beta",
                    "0.1",
                    "--lr",
                    "5e-5",
                    "--max-steps",
                    "12",
                    "--seq-len",
                    "1024",
                ]
                dpo_proc = _run_subprocess_logged(
                    dpo_cmd, "runs/l3/train_dpo_last.log", timeout=900
                )
                if dpo_proc.returncode != 0:
                    logger.warning(
                        "L3 optional DPO step failed (keeping SFT adapter): %s",
                        dpo_proc.stderr[-300:],
                    )

        meta_abs = safe_join(project_root(), meta_path)
        if meta_abs.is_file():
            candidate.payload["train_meta"] = json.loads(meta_abs.read_text(encoding="utf-8"))
        return candidate

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult:
        if self.fake_mode:
            improved = bool(candidate.payload.get("fake_improved"))
            tasks = (
                self.custom_splits[split]
                if self.custom_splits and split in self.custom_splits
                else [
                    Task(
                        id=f"fake_l3_{i}",
                        suite="gsm8k",
                        split="dev",
                        prompt=f"What is {i + 1} + {i + 2}?",
                        answer=str(2 * i + 3),
                        scorer="numeric_match",
                    )
                    for i in range(12)
                ]
            )
            fake = FakeLocalLLM()
            bundle = (
                PromptBundle(
                    system_prompt="Solve carefully.",
                    rules=["Think step by step."],
                    output_format="Final answer: <value>",
                )
                if improved
                else PromptBundle(system_prompt="Answer.")
            )
            agent = AgentLoop(fake)

            async def _fake_solve(t: Task) -> str:
                return await agent.run_task(t, bundle, self.eval_harness)

            res = await self.runner.evaluate_tasks(candidate.id, split, tasks, _fake_solve)
            res.metrics["skip_minibatch_prune"] = True
            return res

        adapter_path = candidate.payload.get("adapter_path")
        if adapter_path:
            client = self._ensure_server(lora_name=candidate.id, adapter_dir=str(adapter_path))
            model_override: str | None = candidate.id
        else:
            client = self._ensure_server()
            model_override = None

        agent = AgentLoop(client)

        async def _solve(task: Task) -> str:
            return await agent.run_task(
                task,
                self.prompt_bundle,
                self.eval_harness,
                model_override=model_override,
            )

        if self.custom_splits is not None and split in self.custom_splits:
            res = await self.runner.evaluate_tasks(
                candidate.id, split, self.custom_splits[split], _solve
            )
        else:
            res = await self.runner.evaluate_split(candidate.id, split, _solve, suites=self.suites)
        res.metrics["skip_minibatch_prune"] = True
        if "train_meta" in candidate.payload:
            res.metrics["train_meta"] = candidate.payload["train_meta"]
        return res

    def check_gate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision:
        return self.gate.evaluate(candidate_dev, champion_dev, candidate_holdout, champion_holdout)

    async def promote(self, candidate: Candidate, eval_result: EvalResult) -> None:
        dest = safe_join(project_root(), self.champion_json_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "candidate_id": candidate.id,
            "model_path": candidate.payload.get("model_path"),
            "adapter_path": candidate.payload.get("adapter_path"),
            "dev_mean": eval_result.mean,
            "per_suite": eval_result.metrics.get("per_suite", {}),
            "train_meta": candidate.payload.get("train_meta", {}),
        }
        dest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
