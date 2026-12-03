"""Memory-efficient QLoRA DPO refinement using PEFT disable_adapter() as implicit reference."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from evoca.paths import project_root, safe_join


def run_qlora_dpo(
    model_path: str,
    adapter_dir: str,
    dpo_dataset_path: str,
    meta_path: str,
    beta: float = 0.1,
    learning_rate: float = 5.0e-5,
    max_steps: int = 20,
    seq_len: int = 1024,
    max_pixels: int = 200704,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    root = project_root()
    model_abs = safe_join(root, model_path)
    adapter_abs = safe_join(root, adapter_dir)
    data_abs = safe_join(root, dpo_dataset_path)
    meta_abs = safe_join(root, meta_path)

    rows = [
        json.loads(line)
        for line in data_abs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        return {"skipped": True, "reason": "empty dpo dataset"}

    processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]  # nosec B615
        str(model_abs), max_pixels=max_pixels, local_files_only=True
    )
    bnb_cfg = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["visual", "model.visual", "lm_head"],
    )
    base = Qwen3VLForConditionalGeneration.from_pretrained(  # nosec B615
        str(model_abs),
        quantization_config=bnb_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(adapter_abs), is_trainable=True)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
    )

    def _seq_logprob(row: dict[str, Any], answer_text: str) -> torch.Tensor:
        image_paths: list[str] = list(row.get("image_paths") or [])
        user_content: list[dict[str, Any]] = [{"type": "image"} for _ in image_paths]
        user_content.append({"type": "text", "text": str(row["prompt"])})
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": str(row.get("system", ""))}]},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": answer_text}]},
        ]
        full_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        pil_imgs = [
            Image.open(safe_join(root, p)).convert("RGB")
            for p in image_paths
            if safe_join(root, p).is_file()
        ]
        if pil_imgs:
            enc = processor(
                text=[full_txt],
                images=pil_imgs,
                truncation=True,
                max_length=seq_len,
                return_tensors="pt",
            )
        else:
            enc = processor(
                text=[full_txt],
                truncation=True,
                max_length=seq_len,
                return_tensors="pt",
            )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        logits = model(**enc).logits[:, :-1, :]
        target = enc["input_ids"][:, 1:]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        return tok_lp.mean()

    t0 = time.monotonic()
    losses: list[float] = []
    steps = min(max_steps, len(rows))
    for idx in range(steps):
        row = rows[idx]
        optimizer.zero_grad(set_to_none=True)
        pi_chosen = _seq_logprob(row, str(row["chosen"]))
        pi_rejected = _seq_logprob(row, str(row["rejected"]))
        with torch.no_grad(), model.disable_adapter():
            ref_chosen = _seq_logprob(row, str(row["chosen"]))
            ref_rejected = _seq_logprob(row, str(row["rejected"]))
        logits_diff = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
        loss = -F.logsigmoid(logits_diff)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    model.save_pretrained(str(adapter_abs))
    elapsed = time.monotonic() - t0
    meta = {
        "dpo_steps": steps,
        "dpo_start_loss": losses[0] if losses else 0.0,
        "dpo_end_loss": losses[-1] if losses else 0.0,
        "dpo_elapsed_s": round(elapsed, 2),
        "beta": beta,
    }
    if meta_abs.exists():
        existing = json.loads(meta_abs.read_text(encoding="utf-8"))
        existing.update(meta)
        meta_abs.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[L3 DPO DONE] {json.dumps(meta, ensure_ascii=False)}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run memory-efficient QLoRA DPO refinement.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--meta-path", required=True)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=1024)
    args = parser.parse_args()
    run_qlora_dpo(
        model_path=args.model,
        adapter_dir=args.adapter_dir,
        dpo_dataset_path=args.dataset,
        meta_path=args.meta_path,
        beta=args.beta,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        seq_len=args.seq_len,
    )


if __name__ == "__main__":
    main()
