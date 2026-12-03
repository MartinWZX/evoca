"""Isolated subprocess trainer for EVOCA L4 fixed wall-clock architecture benchmarking."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evoca.stages.l4_arch.model import EvocaArchLM
from evoca.stages.l4_arch.spec import ArchSpec


def _sample_train_batch(
    tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token array too small ({len(tokens)}) for seq_len={seq_len}")
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([tokens[s : s + seq_len] for s in starts]).astype(np.int64)
    y_np = np.stack([tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    return torch.from_numpy(x_np).to(device, non_blocking=True), torch.from_numpy(y_np).to(
        device, non_blocking=True
    )


def _eval_split_batches(
    model: EvocaArchLM,
    tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    offset_batches: int,
    prefix: str,
    device: torch.device,
    use_bf16: bool,
) -> tuple[dict[str, float], float]:
    model.eval()
    per_batch_neg_loss: dict[str, float] = {}
    losses: list[float] = []
    stride = batch_size * seq_len
    total_len = len(tokens)

    with torch.no_grad():
        for i in range(n_batches):
            base = ((offset_batches + i) * stride) % max(1, total_len - seq_len - 2)
            x_rows: list[np.ndarray] = []
            y_rows: list[np.ndarray] = []
            for b in range(batch_size):
                pos = (base + b * seq_len) % max(1, total_len - seq_len - 1)
                x_rows.append(tokens[pos : pos + seq_len])
                y_rows.append(tokens[pos + 1 : pos + 1 + seq_len])
            x = torch.from_numpy(np.stack(x_rows).astype(np.int64)).to(device)
            y = torch.from_numpy(np.stack(y_rows).astype(np.int64)).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                _, ce_loss, _ = model(x, y)
            val = float(ce_loss.item()) if ce_loss is not None else 10.0
            if not math.isfinite(val):
                val = 15.0
            losses.append(val)
            per_batch_neg_loss[f"{prefix}_b{i:02d}"] = round(-val, 6)

    mean_loss = sum(losses) / max(1, len(losses))
    return per_batch_neg_loss, mean_loss


def train_and_evaluate(
    spec: ArchSpec,
    data_dir: Path,
    time_budget_s: float = 120.0,
    batch_size: int = 32,
    lr: float = 8e-4,
    weight_decay: float = 0.1,
    eval_batches: int = 20,
    device_str: str = "auto",
    seed: int = 42,
    use_triton_kernels: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Train EvocaArchLM for fixed wall-clock seconds and evaluate dev + holdout splits."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_bf16 = device.type == "cuda"

    train_tokens = np.fromfile(data_dir / "train.bin", dtype=np.uint16)
    val_tokens = np.fromfile(data_dir / "val.bin", dtype=np.uint16)

    model = EvocaArchLM(spec, use_triton_kernels=use_triton_kernels).to(device)
    param_counts = model.count_params()

    # Use weight decay only on >= 2D weight tensors.
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    rng = np.random.default_rng(seed)
    seq_len = spec.max_seq_len
    warmup_steps = 20
    loss_curve: list[dict[str, float]] = []
    tokens_processed = 0
    steps = 0
    nan_detected = False

    start = time.monotonic()
    model.train()

    while True:
        elapsed = time.monotonic() - start
        if max_steps is not None and steps >= max_steps:
            break
        if steps > 0 and elapsed >= time_budget_s:
            break

        # Linear warmup + time-based cosine decay down to 10% of peak LR.
        progress = min(1.0, elapsed / max(1e-3, time_budget_s))
        if steps < warmup_steps:
            cur_lr = lr * float(steps + 1) / float(warmup_steps)
        else:
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        x, y = _sample_train_batch(train_tokens, batch_size, seq_len, rng, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, ce_loss, aux_loss = model(x, y)
            assert ce_loss is not None
            loss = ce_loss + aux_loss

        if not torch.isfinite(loss):
            nan_detected = True
            break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        steps += 1
        tokens_processed += batch_size * seq_len
        if steps == 1 or steps % 25 == 0:
            loss_curve.append(
                {
                    "step": float(steps),
                    "elapsed_s": round(time.monotonic() - start, 2),
                    "train_loss": round(float(ce_loss.item()), 4),
                    "lr": round(cur_lr, 6),
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_elapsed = max(1e-4, time.monotonic() - start)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    if nan_detected:
        dev_per_batch = {f"dev_b{i:02d}": -15.0 for i in range(eval_batches)}
        holdout_per_batch = {f"holdout_b{i:02d}": -15.0 for i in range(eval_batches)}
        dev_loss = 15.0
        holdout_loss = 15.0
    else:
        dev_per_batch, dev_loss = _eval_split_batches(
            model,
            val_tokens,
            batch_size=min(batch_size, 32),
            seq_len=seq_len,
            n_batches=eval_batches,
            offset_batches=0,
            prefix="dev",
            device=device,
            use_bf16=use_bf16,
        )
        holdout_per_batch, holdout_loss = _eval_split_batches(
            model,
            val_tokens,
            batch_size=min(batch_size, 32),
            seq_len=seq_len,
            n_batches=eval_batches,
            offset_batches=eval_batches,
            prefix="holdout",
            device=device,
            use_bf16=use_bf16,
        )

    return {
        "device": str(device),
        "steps": steps,
        "train_elapsed_s": round(train_elapsed, 2),
        "tokens_processed": tokens_processed,
        "tokens_per_sec": round(tokens_processed / train_elapsed, 1),
        "peak_vram_mb": peak_vram_mb,
        "nan_detected": nan_detected,
        "total_params": param_counts["total_params"],
        "active_params": param_counts["active_params"],
        "dev_loss": round(dev_loss, 5),
        "dev_perplexity": round(math.exp(min(dev_loss, 20.0)), 3),
        "dev_mean": round(-dev_loss, 5),
        "dev_per_task": dev_per_batch,
        "holdout_loss": round(holdout_loss, 5),
        "holdout_perplexity": round(math.exp(min(holdout_loss, 20.0)), 3),
        "holdout_mean": round(-holdout_loss, 5),
        "holdout_per_task": holdout_per_batch,
        "loss_curve": loss_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EVOCA L4 isolated architecture trainer")
    parser.add_argument("--spec", type=str, required=True, help="Path to ArchSpec YAML")
    parser.add_argument(
        "--data-dir", type=str, required=True, help="Directory with train.bin/val.bin"
    )
    parser.add_argument("--out", type=str, required=True, help="Output JSON metrics path")
    parser.add_argument("--time-budget", type=float, default=120.0, help="Wall-clock seconds")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-triton", action="store_true")
    args = parser.parse_args()

    spec = ArchSpec.from_yaml(args.spec)
    result = train_and_evaluate(
        spec=spec,
        data_dir=Path(args.data_dir),
        time_budget_s=args.time_budget,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_batches=args.eval_batches,
        device_str=args.device,
        seed=args.seed,
        use_triton_kernels=args.use_triton,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
