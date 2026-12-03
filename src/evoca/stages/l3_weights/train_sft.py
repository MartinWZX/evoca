"""Subprocess-isolated 4-bit NF4 QLoRA SFT trainer for Qwen3-VL (frozen visual tower)."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from evoca.paths import project_root, safe_join


def mask_prompt_labels(
    input_ids: list[int],
    prompt_len: int,
    pad_token_id: int | None,
) -> list[int]:
    """Mask prompt tokens and pad tokens to -100 so loss is computed only on assistant tokens."""
    labels = list(input_ids)
    limit = min(max(0, prompt_len), len(labels))
    for i in range(limit):
        labels[i] = -100
    if pad_token_id is not None:
        for i, tok in enumerate(labels):
            if tok == pad_token_id:
                labels[i] = -100
    return labels


def _build_qwen_messages(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert stored SFT row into (full_messages, prompt_only_messages) for Qwen3-VL template."""
    raw_msgs = row["messages"]
    image_paths: list[str] = list(row.get("image_paths") or [])
    full_msgs: list[dict[str, Any]] = []
    for m in raw_msgs:
        role = m["role"]
        content = str(m["content"])
        if role == "user" and image_paths:
            parts: list[dict[str, Any]] = [{"type": "image"} for _ in image_paths]
            parts.append({"type": "text", "text": content})
            full_msgs.append({"role": "user", "content": parts})
        else:
            full_msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
    prompt_msgs = [m for m in full_msgs if m["role"] != "assistant"]
    return full_msgs, prompt_msgs


def run_qlora_sft(
    model_path: str,
    dataset_path: str,
    output_dir: str,
    meta_path: str,
    seq_len: int = 2048,
    max_pixels: int = 200704,
    lora_r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 1.0e-4,
    grad_accum: int = 8,
    epochs: float = 1.0,
    max_steps: int = -1,
) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from PIL import Image
    from torch.utils.data import Dataset
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen3VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
    )

    root = project_root()
    model_abs = safe_join(root, model_path)
    data_abs = safe_join(root, dataset_path)
    out_abs = safe_join(root, output_dir)
    meta_abs = safe_join(root, meta_path)
    out_abs.mkdir(parents=True, exist_ok=True)
    meta_abs.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        json.loads(line)
        for line in data_abs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty SFT dataset: {data_abs}")

    processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]  # nosec B615
        str(model_abs), max_pixels=max_pixels, local_files_only=True
    )
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["visual", "model.visual", "lm_head"],
    )
    base_model: Any = Qwen3VLForConditionalGeneration.from_pretrained(  # nosec B615
        str(model_abs),
        quantization_config=bnb_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    base_model.config.use_cache = False

    # Explicitly freeze vision tower parameters
    for name, param in base_model.named_parameters():
        if "visual" in name:
            param.requires_grad = False

    base_model = prepare_model_for_kbit_training(  # type: ignore[no-untyped-call]
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    for name, param in base_model.named_parameters():
        if "visual" in name:
            param.requires_grad = False
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model: Any = get_peft_model(base_model, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[L3 SFT] Model={model_path} samples={len(rows)} trainable={trainable_params:,}/{total_params:,}",
        flush=True,
    )

    class _ListDataset(Dataset[dict[str, Any]]):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self._items[idx]

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        # batch_size=1 guarantees clean text-only vs multimodal handling without mixed-batch vision bugs
        row = batch[0]
        full_msgs, prompt_msgs = _build_qwen_messages(row)
        full_text = processor.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )
        prompt_text = processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        pil_images: list[Image.Image] = []
        for rel_img in row.get("image_paths") or []:
            img_abs = safe_join(root, rel_img)
            if img_abs.is_file():
                pil_images.append(Image.open(img_abs).convert("RGB"))

        if pil_images:
            enc = processor(
                text=[full_text],
                images=pil_images,
                padding=True,
                truncation=True,
                max_length=seq_len,
                return_tensors="pt",
            )
            p_enc = processor(
                text=[prompt_text],
                images=pil_images,
                padding=True,
                truncation=True,
                max_length=seq_len,
                return_tensors="pt",
            )
        else:
            enc = processor(
                text=[full_text],
                padding=True,
                truncation=True,
                max_length=seq_len,
                return_tensors="pt",
            )
            p_enc = processor(
                text=[prompt_text],
                padding=True,
                truncation=True,
                max_length=seq_len,
                return_tensors="pt",
            )

        input_ids = enc["input_ids"]
        prompt_len = int(p_enc["input_ids"].shape[1])
        masked = mask_prompt_labels(
            input_ids[0].tolist(),
            prompt_len=prompt_len,
            pad_token_id=tokenizer.pad_token_id,
        )
        # Ensure at least the last token contributes loss if prompt got truncated
        if all(x == -100 for x in masked) and len(masked) > 1:
            masked[-1] = int(input_ids[0, -1].item())
        enc["labels"] = torch.tensor([masked], dtype=torch.long)
        return dict(enc)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()
    training_args = TrainingArguments(
        output_dir=str(out_abs / "_trainer_tmp"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        max_steps=max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=1,
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        optim="paged_adamw_8bit",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=_ListDataset(rows),
        data_collator=_collate,
    )
    train_out = trainer.train()
    elapsed = time.monotonic() - t0

    model.save_pretrained(str(out_abs))
    tokenizer.save_pretrained(str(out_abs))

    losses = [
        float(entry["loss"])
        for entry in trainer.state.log_history
        if isinstance(entry, dict) and "loss" in entry
    ]
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    meta: dict[str, Any] = {
        "model_path": model_path,
        "dataset_path": dataset_path,
        "adapter_dir": output_dir,
        "num_samples": len(rows),
        "steps": int(trainer.state.global_step),
        "start_loss": losses[0] if losses else float(train_out.training_loss),
        "end_loss": losses[-1] if losses else float(train_out.training_loss),
        "avg_loss": float(train_out.training_loss),
        "loss_curve": losses,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": round(elapsed, 2),
        "trainable_params": trainable_params,
        "seq_len": seq_len,
        "lora_r": lora_r,
    }
    meta_abs.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[L3 SFT DONE] {json.dumps(meta, ensure_ascii=False)}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated 4-bit NF4 QLoRA SFT for Qwen3-VL.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--meta-path", required=True)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()
    run_qlora_sft(
        model_path=args.model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        meta_path=args.meta_path,
        seq_len=args.seq_len,
        max_pixels=args.max_pixels,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        learning_rate=args.lr,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
