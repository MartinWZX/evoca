"""EVOCA L4 stage: external-teacher-driven model architecture self-evolution."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess  # nosec B404
import sys
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evoca.core.gate import PairedBootstrapGate
from evoca.core.gpu import GpuLease
from evoca.core.sandbox import run_python
from evoca.core.types import (
    Candidate,
    EvalResult,
    GateDecision,
    ProposalContext,
    SplitName,
    StageName,
)
from evoca.local.server import ServerManager, ServingSpec
from evoca.paths import project_root, safe_join
from evoca.stages.l4_arch.data import prepare_tinystories_data
from evoca.stages.l4_arch.model import EvocaArchLM
from evoca.stages.l4_arch.spec import ArchSpec, AttentionSpec, CustomBlockSpec, MlpSpec
from evoca.stages.l4_arch.train import train_and_evaluate
from evoca.teachers.router import TeacherRouter, render_prompt

logger = logging.getLogger(__name__)


class L4Proposal(BaseModel):
    """Structured teacher proposal for a new neural architecture."""

    analysis: str
    arch_spec: ArchSpec
    custom_block: CustomBlockSpec | None = None
    rationale: str


_CUSTOM_BLOCK_TEST_HARNESS = """
import torch
import torch.nn as nn

assert "CustomBlock" in globals(), "Missing class CustomBlock"
assert issubclass(CustomBlock, nn.Module), "CustomBlock must inherit nn.Module"

torch.manual_seed(0)
block = CustomBlock(64)
block.eval()

x1 = torch.randn(2, 16, 64, requires_grad=True)
y1 = block(x1)
assert y1.shape == x1.shape, f"Expected shape {x1.shape}, got {y1.shape}"
assert torch.isfinite(y1).all(), "Output contains non-finite values"

# Strict causality check: perturb tokens t >= 8, verify outputs for t < 8 are unchanged.
x2 = x1.detach().clone()
x2[:, 8:, :] = x2[:, 8:, :] + 5.0
y2 = block(x2)
max_diff = (y1.detach()[:, :8, :] - y2[:, :8, :]).abs().max().item()
assert max_diff <= 1e-4, f"Causality violation! max_diff on prefix [:8] = {max_diff}"

# Gradient check.
block.train()
x3 = torch.randn(2, 16, 64, requires_grad=True)
y3 = block(x3)
y3.pow(2).mean().backward()
assert x3.grad is not None and torch.isfinite(x3.grad).all(), "Input gradient non-finite"
param_grads = [p.grad for p in block.parameters() if p.grad is not None]
assert len(param_grads) > 0, "No parameter received gradient"
assert all(torch.isfinite(g).all() for g in param_grads), "Parameter gradient non-finite"
print("CUSTOM_BLOCK_OK")
"""


def validate_custom_block(block: CustomBlockSpec, timeout: int = 30) -> tuple[bool, str]:
    """Validate teacher-generated custom PyTorch block for AST safety, shape, causality, and grads."""
    res = run_python(
        code=block.code,
        tests=_CUSTOM_BLOCK_TEST_HARNESS,
        timeout=timeout,
        mem_mb=None,
    )
    if res.ok and "CUSTOM_BLOCK_OK" in res.stdout:
        return True, "ok"
    detail = res.violation or res.stderr.strip() or res.stdout.strip() or f"exit={res.exit_code}"
    return False, detail[:400]


def baseline_arch_spec(max_params: int = 25_000_000) -> ArchSpec:
    """Standard 6-layer homogeneous MHA + SwiGLU + LayerNorm Transformer baseline."""
    return ArchSpec(
        d_model=384,
        n_layers=6,
        vocab_size=8192,
        max_seq_len=256,
        layer_pattern=["attn", "attn", "attn", "attn", "attn", "attn"],
        attention=AttentionSpec(
            kind="mha",
            n_heads=6,
            n_kv_heads=6,
            qk_norm=False,
            gated=False,
            rope_theta=10000.0,
        ),
        mlp=MlpSpec(kind="swiglu", d_ff=1024),
        norm="layernorm",
        tie_embeddings=True,
        dropout=0.0,
        max_params=max_params,
    )


class L4ArchStage:
    """EVOCA L4 stage: fixed wall-clock architecture evolution on RTX 5070 Ti."""

    name: StageName = "l4"

    def __init__(
        self,
        router: TeacherRouter,
        time_budget_s: float = 120.0,
        batch_size: int = 32,
        lr: float = 8e-4,
        max_params: int = 25_000_000,
        fake_mode: bool = False,
        data_dir: str = "runs/l4",
        artifacts_dir: str = "artifacts/l4",
        use_triton_kernels: bool = False,
    ) -> None:
        self.router = router
        self.time_budget_s = time_budget_s
        self.batch_size = batch_size
        self.lr = lr
        self.max_params = max_params
        self.fake_mode = fake_mode
        self.data_dir = (
            Path(data_dir) if Path(data_dir).is_absolute() else safe_join(project_root(), data_dir)
        )
        self.artifacts_dir = (
            Path(artifacts_dir)
            if Path(artifacts_dir).is_absolute()
            else safe_join(project_root(), artifacts_dir)
        )
        self.use_triton_kernels = use_triton_kernels
        self.gate = PairedBootstrapGate(
            min_delta=0.01,
            bootstrap_samples=1000,
            bootstrap_prob=0.90,
            max_holdout_regression=0.02,
        )
        self._history_rows: list[dict[str, Any]] = []
        self._data_ready = False

    def _ensure_data(self) -> None:
        if self._data_ready:
            return
        prepare_tinystories_data(
            vocab_size=8192,
            data_dir=self.data_dir,
            tokenizer_path=self.artifacts_dir / "tokenizer.json",
            synthetic_only=self.fake_mode,
        )
        self._data_ready = True

    def initial_candidate(self) -> Candidate:
        spec = baseline_arch_spec(max_params=self.max_params)
        if self.fake_mode:
            spec = ArchSpec(
                d_model=64,
                n_layers=2,
                vocab_size=8192,
                max_seq_len=64,
                layer_pattern=["attn", "attn"],
                attention=AttentionSpec(kind="mha", n_heads=2, n_kv_heads=2),
                mlp=MlpSpec(kind="swiglu", d_ff=128),
                norm="layernorm",
                max_params=self.max_params,
            )
        return Candidate(
            id="l4-baseline",
            stage="l4",
            payload={"arch_spec": spec.model_dump(mode="json")},
            created_by="baseline",
            rationale="L4 标准 6 层均质 MHA + SwiGLU + LayerNorm Transformer 基线",
        )

    def _format_leaderboard(self, ctx: ProposalContext) -> str:
        rows = sorted(self._history_rows, key=lambda r: float(r.get("dev_loss", 99.0)))
        if not rows:
            champ_m = ctx.champion_eval.metrics if ctx.champion_eval is not None else {}
            champ_mean = ctx.champion_eval.mean if ctx.champion_eval is not None else -10.0
            rows = [
                {
                    "id": ctx.champion.id,
                    "dev_loss": champ_m.get("val_loss", round(-champ_mean, 4)),
                    "perplexity": champ_m.get("perplexity", "-"),
                    "tokens_per_sec": champ_m.get("tokens_per_sec", "-"),
                    "total_params": champ_m.get("total_params", "-"),
                    "active_params": champ_m.get("active_params", "-"),
                    "layer_pattern": ctx.champion.payload.get("arch_spec", {}).get("layer_pattern"),
                    "attn_kind": ctx.champion.payload.get("arch_spec", {})
                    .get("attention", {})
                    .get("kind"),
                    "mlp_kind": ctx.champion.payload.get("arch_spec", {})
                    .get("mlp", {})
                    .get("kind"),
                    "norm": ctx.champion.payload.get("arch_spec", {}).get("norm"),
                }
            ]
        return json.dumps(rows[:10], ensure_ascii=False, indent=2)

    async def propose(self, ctx: ProposalContext) -> list[Candidate]:
        champ_spec = ctx.champion.payload.get("arch_spec", {})
        prompt = render_prompt(
            "l4_propose.j2",
            max_params=self.max_params,
            time_budget_s=int(self.time_budget_s),
            leaderboard=self._format_leaderboard(ctx),
            champion_arch_json=json.dumps(champ_spec, ensure_ascii=False, indent=2),
        )
        proposal, reply = await self.router.complete_structured(
            prompt,
            schema=L4Proposal,
            role="proposer",
        )
        spec_data = proposal.arch_spec.model_dump(mode="json")
        spec_data["max_params"] = self.max_params
        if self.fake_mode:
            spec_data["d_model"] = min(int(spec_data.get("d_model", 64)), 64)
            spec_data["n_layers"] = min(int(spec_data.get("n_layers", 2)), 2)
            spec_data["max_seq_len"] = min(int(spec_data.get("max_seq_len", 64)), 64)

        payload: dict[str, Any] = {
            "arch_spec": spec_data,
            "analysis": proposal.analysis,
        }
        if proposal.custom_block is not None:
            payload["custom_block"] = proposal.custom_block.model_dump(mode="json")

        cand_id = f"l4-iter{ctx.iteration}-{uuid.uuid4().hex[:6]}"
        return [
            Candidate(
                id=cand_id,
                stage="l4",
                parent_ids=[ctx.champion.id],
                payload=payload,
                created_by=reply.model,
                rationale=proposal.rationale,
            )
        ]

    async def apply(self, candidate: Candidate) -> Candidate:
        raw_spec = dict(candidate.payload.get("arch_spec", {}))
        raw_spec["max_params"] = self.max_params

        raw_custom = candidate.payload.get("custom_block")
        if raw_custom is not None:
            cb = CustomBlockSpec.model_validate(raw_custom)
            ok, msg = validate_custom_block(cb)
            if not ok:
                raise ValueError(f"CustomBlock {cb.name} failed sandbox check: {msg}")
            cb_dir = self.artifacts_dir / "custom_blocks"
            cb_dir.mkdir(parents=True, exist_ok=True)
            cb_path = cb_dir / f"{candidate.id}_{cb.name}.py"
            cb_path.write_text(cb.code, encoding="utf-8")
            try:
                raw_spec["custom_block_path"] = str(cb_path.relative_to(project_root()))
            except ValueError:
                raw_spec["custom_block_path"] = str(cb_path)
            if "custom" not in raw_spec.get("layer_pattern", []):
                # Place the validated custom block into alternating layers if teacher forgot.
                n_l = int(raw_spec.get("n_layers", 6))
                pat = list(raw_spec.get("layer_pattern", ["attn"] * n_l))
                if pat:
                    pat[0] = "custom"
                    raw_spec["layer_pattern"] = pat

        spec = ArchSpec.model_validate(raw_spec)
        # Validate instantiation and parameter cap on CPU before GPU execution.
        model = EvocaArchLM(spec, use_triton_kernels=False, enforce_max_params=True)
        counts = model.count_params()
        del model

        spec_path = self.data_dir / "specs" / f"{candidate.id}.yaml"
        spec.to_yaml(spec_path)

        candidate.payload["arch_spec"] = spec.model_dump(mode="json")
        candidate.payload["total_params"] = counts["total_params"]
        candidate.payload["active_params"] = counts["active_params"]
        try:
            candidate.payload["spec_path"] = str(spec_path.relative_to(project_root()))
        except ValueError:
            candidate.payload["spec_path"] = str(spec_path)
        return candidate

    def _stop_any_inference_server(self) -> None:
        try:
            spec = ServingSpec.from_yaml("configs/serving/default_vllm.yaml")
            mgr = ServerManager(spec)
            if mgr.is_healthy():
                mgr.stop()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ignoring stop_server error before L4 training: %s", exc)

    def _run_training_once(self, candidate: Candidate) -> dict[str, Any]:
        result_path = self.data_dir / "results" / f"{candidate.id}.json"
        if result_path.is_file():
            return dict(json.loads(result_path.read_text(encoding="utf-8")))

        self._ensure_data()
        raw_spec_path = str(candidate.payload["spec_path"])
        spec_path = (
            Path(raw_spec_path)
            if Path(raw_spec_path).is_absolute()
            else safe_join(project_root(), raw_spec_path)
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)

        if self.fake_mode:
            spec = ArchSpec.from_yaml(spec_path)
            res = train_and_evaluate(
                spec=spec,
                data_dir=self.data_dir,
                time_budget_s=min(self.time_budget_s, 1.5),
                batch_size=4,
                lr=self.lr,
                eval_batches=6,
                device_str="cpu",
                seed=42,
                use_triton_kernels=False,
                max_steps=3,
            )
            # In fake_mode, give non-baseline modern specs a deterministic boost for CI gate testing.
            if candidate.id != "l4-baseline":
                bonus = 0.50
                res["dev_loss"] = round(max(0.1, float(res["dev_loss"]) - bonus), 5)
                res["dev_mean"] = round(-float(res["dev_loss"]), 5)
                res["dev_per_task"] = {
                    k: round(float(v) + bonus, 6) for k, v in res["dev_per_task"].items()
                }
                res["holdout_loss"] = round(max(0.1, float(res["holdout_loss"]) - bonus), 5)
                res["holdout_mean"] = round(-float(res["holdout_loss"]), 5)
                res["holdout_per_task"] = {
                    k: round(float(v) + bonus, 6) for k, v in res["holdout_per_task"].items()
                }
            result_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            return res

        # Live GPU run: stop inference server, acquire exclusive GPU lease, train in child subprocess.
        self._stop_any_inference_server()
        cmd = [
            sys.executable,
            "-m",
            "evoca.stages.l4_arch.train",
            "--spec",
            str(spec_path),
            "--data-dir",
            str(self.data_dir),
            "--out",
            str(result_path),
            "--time-budget",
            str(self.time_budget_s),
            "--batch-size",
            str(self.batch_size),
            "--lr",
            str(self.lr),
            "--eval-batches",
            "20",
            "--device",
            "auto",
            "--seed",
            "42",
        ]
        if self.use_triton_kernels:
            cmd.append("--use-triton")

        log_path = safe_join(project_root(), "runs", "logs", f"l4_{candidate.id}.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)

        with GpuLease(owner=f"l4:{candidate.id}", timeout_seconds=60.0):
            timeout_s = max(180, int(self.time_budget_s) + 180)
            proc = subprocess.run(  # nosec B603
                cmd,
                cwd=str(project_root()),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            log_path.write_text(
                f"CMD: {' '.join(cmd)}\nEXIT: {proc.returncode}\n"
                f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
                encoding="utf-8",
            )
            if proc.returncode != 0 or not result_path.is_file():
                raise RuntimeError(
                    f"L4 training subprocess failed (rc={proc.returncode}): {proc.stderr[-500:]}"
                )

        res = dict(json.loads(result_path.read_text(encoding="utf-8")))
        spec_dict = candidate.payload.get("arch_spec", {})
        self._history_rows.append(
            {
                "id": candidate.id,
                "dev_loss": res["dev_loss"],
                "holdout_loss": res["holdout_loss"],
                "perplexity": res["dev_perplexity"],
                "tokens_per_sec": res["tokens_per_sec"],
                "steps": res["steps"],
                "peak_vram_mb": res["peak_vram_mb"],
                "total_params": res["total_params"],
                "active_params": res["active_params"],
                "layer_pattern": spec_dict.get("layer_pattern"),
                "attn_kind": spec_dict.get("attention", {}).get("kind"),
                "mlp_kind": spec_dict.get("mlp", {}).get("kind"),
                "norm": spec_dict.get("norm"),
            }
        )
        return res

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult:
        res = await asyncio.to_thread(self._run_training_once, candidate)

        base_metrics: dict[str, Any] = {
            "val_loss": res["dev_loss"] if split != "holdout" else res["holdout_loss"],
            "perplexity": res["dev_perplexity"]
            if split != "holdout"
            else res["holdout_perplexity"],
            "tokens_per_sec": res["tokens_per_sec"],
            "steps": res["steps"],
            "peak_vram_mb": res["peak_vram_mb"],
            "total_params": res["total_params"],
            "active_params": res["active_params"],
            "loss_curve": res.get("loss_curve", []),
            "skip_minibatch_prune": True,
        }

        if split == "holdout":
            return EvalResult(
                candidate_id=candidate.id,
                split="holdout",
                per_task=dict(res["holdout_per_task"]),
                mean=float(res["holdout_mean"]),
                metrics=base_metrics,
            )

        return EvalResult(
            candidate_id=candidate.id,
            split=split,
            per_task=dict(res["dev_per_task"]),
            mean=float(res["dev_mean"]),
            metrics=base_metrics,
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
        spec = ArchSpec.model_validate(candidate.payload["arch_spec"])
        out_path = self.artifacts_dir / "champion_arch.yaml"
        spec.to_yaml(out_path)
        meta_path = self.artifacts_dir / "champion_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "candidate_id": candidate.id,
                    "val_loss": eval_result.metrics.get("val_loss"),
                    "perplexity": eval_result.metrics.get("perplexity"),
                    "tokens_per_sec": eval_result.metrics.get("tokens_per_sec"),
                    "total_params": eval_result.metrics.get("total_params"),
                    "active_params": eval_result.metrics.get("active_params"),
                    "rationale": candidate.rationale,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
