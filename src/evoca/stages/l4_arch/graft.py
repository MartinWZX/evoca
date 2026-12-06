"""Qwen3-0.6B dense-to-SparseMoE upcycling graft with KL self-distillation repair."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from evoca.core.gpu import GpuLease
from evoca.paths import project_root, safe_join


class Qwen3UpcycledMoE(nn.Module):
    """4-expert top-2 SparseMoE block initialized by upcycling a pretrained Qwen3MLP."""

    def __init__(
        self,
        base_mlp: nn.Module,
        hidden_size: int = 1024,
        n_experts: int = 4,
        top_k: int = 2,
        noise_std: float = 0.002,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(hidden_size, n_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.01)

        experts: list[nn.Module] = []
        for idx in range(n_experts):
            exp = copy.deepcopy(base_mlp)
            if idx > 0 and noise_std > 0.0:
                with torch.no_grad():
                    for p in exp.parameters():
                        p.add_(torch.randn_like(p) * noise_std)
            experts.append(exp)
        self.experts = nn.ModuleList(experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        probs = F.softmax(self.router(flat).float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)).to(flat.dtype)

        out = torch.zeros_like(flat)
        for e_idx, expert in enumerate(self.experts):
            mask = topk_idx == e_idx
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            if tok_ids.numel() == 0:
                continue
            exp_out = cast(torch.Tensor, expert(flat.index_select(0, tok_ids)))
            w = topk_w[tok_ids, slot_ids].unsqueeze(-1)
            out.index_add_(0, tok_ids, exp_out * w)
        return out.view(orig_shape)


def _prepare_qwen_tinystories_sequences(
    model_dir: Path,
    seq_len: int = 256,
    n_train: int = 128,
    n_val: int = 32,
    revision: str = "main",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode TinyStories train & val slices using Qwen3-0.6B tokenizer (with offline fallback)."""
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)  # nosec B615
    root = project_root()
    cache_dir = safe_join(root, "runs", "l4", "graft_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_texts: list[str]
    val_texts: list[str]
    try:
        from datasets import load_dataset

        ds_tr = load_dataset("roneneldan/TinyStories", split="train[:400]", revision=revision)
        ds_va = load_dataset("roneneldan/TinyStories", split="validation[:150]", revision=revision)
        train_texts = [str(r["text"]) for r in ds_tr if r.get("text")]
        val_texts = [str(r["text"]) for r in ds_va if r.get("text")]
    except Exception:  # noqa: BLE001
        from evoca.stages.l4_arch.data import _generate_synthetic_stories

        train_texts = _generate_synthetic_stories(400, seed=7)
        val_texts = _generate_synthetic_stories(150, seed=99)

    def _pack(texts: list[str], target_seqs: int) -> torch.Tensor:
        eos = tok.eos_token_id or 151645
        all_ids: list[int] = []
        for t in texts:
            all_ids.extend(tok.encode(t, add_special_tokens=False))
            all_ids.append(eos)
            if len(all_ids) >= target_seqs * (seq_len + 1):
                break
        needed = target_seqs * (seq_len + 1)
        if len(all_ids) < needed:
            reps = (needed // max(1, len(all_ids))) + 1
            all_ids = (all_ids * reps)[:needed]
        arr = np.array(all_ids[:needed], dtype=np.int64).reshape(target_seqs, seq_len + 1)
        return torch.from_numpy(arr)

    return _pack(train_texts, n_train), _pack(val_texts, n_val)


def _eval_lm_perplexity(
    model: nn.Module,
    val_seqs: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for i in range(0, len(val_seqs), batch_size):
            batch = val_seqs[i : i + batch_size].to(device)
            inputs = batch[:, :-1]
            labels = batch[:, 1:]
            logits = model(input_ids=inputs).logits
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            losses.append(float(loss.item()))
    mean_loss = sum(losses) / max(1, len(losses))
    return round(mean_loss, 5), round(math.exp(min(mean_loss, 20.0)), 3)


def run_qwen3_moe_graft(
    model_path: str = "models/Qwen3-0.6B",
    target_layers: tuple[int, ...] = (6, 13, 20, 27),
    n_experts: int = 4,
    top_k: int = 2,
    steps: int = 30,
    lr: float = 2e-4,
    out_path: str = "artifacts/l4/moe_graft_report.json",
) -> dict[str, Any]:
    """Upcycle selected Qwen3-0.6B MLP layers to 4-expert top-2 SparseMoE and run KL+CE repair."""
    root = project_root()
    model_dir = safe_join(root, model_path)
    out_file = safe_join(root, out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    train_seqs, val_seqs = _prepare_qwen_tinystories_sequences(model_dir, seq_len=256)

    with GpuLease(owner="l4:qwen3_moe_graft", timeout_seconds=60.0):
        t0 = time.monotonic()
        teacher: Any = AutoModelForCausalLM.from_pretrained(  # nosec B615
            str(model_dir),
            local_files_only=True,
            dtype=dtype,
        )
        teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        dense_params = sum(p.numel() for p in teacher.parameters())
        dense_loss, dense_ppl = _eval_lm_perplexity(teacher, val_seqs, device=device)

        student: Any = AutoModelForCausalLM.from_pretrained(  # nosec B615
            str(model_dir),
            local_files_only=True,
            dtype=dtype,
        )
        student.to(device)
        for p in student.parameters():
            p.requires_grad_(False)

        # Replace chosen MLP layers with 4-expert top-2 SparseMoE and mark them trainable.
        layers = student.model.layers
        grafted_indices: list[int] = []
        trainable_params: list[torch.nn.Parameter] = []
        for idx in target_layers:
            if 0 <= idx < len(layers):
                moe = Qwen3UpcycledMoE(
                    layers[idx].mlp,
                    hidden_size=student.config.hidden_size,
                    n_experts=n_experts,
                    top_k=top_k,
                    noise_std=0.005,
                ).to(device=device, dtype=dtype)
                for p in moe.parameters():
                    p.requires_grad_(True)
                    trainable_params.append(p)
                layers[idx].mlp = moe
                grafted_indices.append(idx)

        graft_total_params = sum(p.numel() for p in student.parameters())
        step0_loss, step0_ppl = _eval_lm_perplexity(student, val_seqs, device=device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        student.gradient_checkpointing_enable()
        student.config.use_cache = False
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        student.train()
        train_losses: list[float] = []
        batch_size = 2
        for step in range(steps):
            idx_start = (step * batch_size) % len(train_seqs)
            batch = train_seqs[idx_start : idx_start + batch_size].to(device)
            inputs = batch[:, :-1]
            labels = batch[:, 1:]

            with torch.no_grad():
                t_logits = teacher(input_ids=inputs).logits

            s_logits = student(input_ids=inputs).logits
            ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), labels.reshape(-1))
            kl = F.kl_div(
                F.log_softmax(s_logits.float(), dim=-1),
                F.softmax(t_logits.float(), dim=-1),
                reduction="batchmean",
            )
            loss = 0.5 * ce + 0.5 * kl
            optimizer.zero_grad(set_to_none=True)
            cast(Any, loss).backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            train_losses.append(round(float(loss.item()), 4))

        repaired_loss, repaired_ppl = _eval_lm_perplexity(student, val_seqs, device=device)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )
        elapsed_s = round(time.monotonic() - t0, 2)

        report: dict[str, Any] = {
            "base_model": model_path,
            "grafted_layers": grafted_indices,
            "n_experts": n_experts,
            "top_k": top_k,
            "dense_params": dense_params,
            "grafted_total_params": graft_total_params,
            "trainable_params": sum(p.numel() for p in trainable_params),
            "dense_val_loss": dense_loss,
            "dense_val_ppl": dense_ppl,
            "step0_graft_val_loss": step0_loss,
            "step0_graft_val_ppl": step0_ppl,
            "repaired_val_loss": repaired_loss,
            "repaired_val_ppl": repaired_ppl,
            "steps": steps,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_s": elapsed_s,
            "train_loss_start": train_losses[0] if train_losses else None,
            "train_loss_end": train_losses[-1] if train_losses else None,
        }
        out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-0.6B MoE upcycling graft & KL repair")
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    res = run_qwen3_moe_graft(steps=args.steps)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
