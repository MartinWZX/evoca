"""GPU smoke test for M7 L3: 2B QLoRA 10-step subprocess training + vLLM LoRA inference."""

from __future__ import annotations

import json
import shutil
import subprocess  # nosec B404
import sys
import uuid

import pytest

from evoca.bench.tasks import load_suite_manifest
from evoca.core.gpu import GpuLease
from evoca.local.client import LocalLLM
from evoca.local.server import ServerManager, ServingSpec
from evoca.paths import project_root, safe_join


@pytest.mark.gpu
async def test_l3_2b_qlora_and_vllm_lora_smoke() -> None:
    root = project_root()
    model_rel = "models/Qwen3-VL-2B-Instruct"
    if not safe_join(root, model_rel).exists():
        pytest.skip("Qwen3-VL-2B-Instruct not downloaded")

    tag = f"smoke2b_{uuid.uuid4().hex[:6]}"
    sft_rel = f"runs/l3/data/{tag}/sft.jsonl"
    adapter_rel = f"runs/l3/adapters/{tag}"
    meta_rel = f"runs/l3/adapters/{tag}_meta.json"

    sft_abs = safe_join(root, sft_rel)
    sft_abs.parent.mkdir(parents=True, exist_ok=True)

    # Mix 6 text + 6 multimodal vision_synth samples (12 total)
    rows: list[dict[str, object]] = []
    for i in range(6):
        rows.append(
            {
                "task_id": f"smoke_math_{i}",
                "image_paths": [],
                "messages": [
                    {"role": "system", "content": "Think step by step. Final answer: <value>"},
                    {"role": "user", "content": f"Compute {11 + i} * 7."},
                    {
                        "role": "assistant",
                        "content": f"{11 + i} * 7 = {(11 + i) * 7}.\nFinal answer: {(11 + i) * 7}",
                    },
                ],
            }
        )
    vis_tasks = load_suite_manifest("vision_synth")[:6]
    for t in vis_tasks:
        rows.append(
            {
                "task_id": t.id,
                "image_paths": list(t.image_paths),
                "messages": [
                    {"role": "system", "content": "Answer concisely. Final answer: <value>"},
                    {"role": "user", "content": t.prompt},
                    {"role": "assistant", "content": f"Final answer: {t.answer}"},
                ],
            }
        )
    sft_abs.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    mgr: ServerManager | None = None
    try:
        ServerManager(ServingSpec.from_yaml("configs/serving/smoke_2b.yaml")).stop()
        with GpuLease("m7_smoke_train", timeout_seconds=60.0):
            proc = subprocess.run(  # nosec B603
                [
                    sys.executable,
                    "-m",
                    "evoca.stages.l3_weights.train_sft",
                    "--model",
                    model_rel,
                    "--dataset",
                    sft_rel,
                    "--output-dir",
                    adapter_rel,
                    "--meta-path",
                    meta_rel,
                    "--seq-len",
                    "1024",
                    "--grad-accum",
                    "1",
                    "--max-steps",
                    "10",
                ],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        assert proc.returncode == 0, (
            f"2B QLoRA failed:\nSTDOUT:{proc.stdout[-800:]}\nSTDERR:{proc.stderr[-800:]}"
        )
        meta = json.loads(safe_join(root, meta_rel).read_text(encoding="utf-8"))
        assert meta["steps"] == 10
        assert meta["peak_vram_mb"] > 0

        # Mount LoRA adapter in vLLM and verify inference succeeds
        spec = ServingSpec.from_yaml("configs/serving/smoke_2b.yaml")
        spec.enable_lora = True
        spec.max_lora_rank = 64
        spec.lora_modules = {tag: adapter_rel}
        mgr = ServerManager(spec)
        mgr.start(log_name="vllm_m7_2b_lora_smoke.log")

        client = LocalLLM(base_url=f"{mgr.base_url}/v1", model=spec.served_model_name)
        resp = await client.chat(
            [
                {"role": "system", "content": "Think step by step. Final answer: <value>"},
                {"role": "user", "content": "Compute 15 * 7."},
            ],
            temperature=0.0,
            max_tokens=128,
            model_override=tag,
        )
        assert "105" in resp.text, f"Expected 105 from LoRA model, got: {resp.text!r}"
    finally:
        if mgr is not None:
            mgr.stop()
        shutil.rmtree(safe_join(root, "runs", "l3", "data", tag), ignore_errors=True)
        shutil.rmtree(safe_join(root, adapter_rel), ignore_errors=True)
        safe_join(root, meta_rel).unlink(missing_ok=True)
