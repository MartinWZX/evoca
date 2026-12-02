"""GPU integration smoke test for local vLLM serving (text + multimodal image)."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404
import time

import pytest
from PIL import Image, ImageDraw, ImageFont

from evoca.local.client import LocalLLM, build_multimodal_user_message
from evoca.local.server import ServerManager, ServingSpec
from evoca.paths import project_root, safe_join


def _create_smoke_image() -> str:
    root = project_root()
    img_path = safe_join(root, "runs", "bench_images", "smoke", "digits_4827.png")
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (360, 140), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 64)
    except OSError:
        font = ImageFont.load_default()
    draw.text((75, 32), "4827", fill=(10, 10, 10), font=font)
    img.save(img_path)
    return "runs/bench_images/smoke/digits_4827.png"


def _query_vram() -> str:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return "nvidia-smi not found"
    proc = subprocess.run(  # nosec B603
        [nvsmi, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return proc.stdout.strip()


@pytest.mark.gpu
async def test_vllm_2b_text_and_image_smoke() -> None:
    root = project_root()
    model_dir = safe_join(root, "models", "Qwen3-VL-2B-Instruct")
    if not model_dir.exists():
        pytest.skip("Qwen3-VL-2B-Instruct not downloaded")

    spec = ServingSpec.from_yaml("configs/serving/smoke_2b.yaml")
    mgr = ServerManager(spec)
    started_here = False
    if not mgr.is_healthy():
        spec = mgr.start(log_name="vllm_2b_smoke.log")
        started_here = True

    try:
        client = LocalLLM(base_url=f"{mgr.base_url}/v1", model=spec.served_model_name)

        t0 = time.monotonic()
        r_text = await client.chat(
            [{"role": "user", "content": "Calculate 17 * 23 and give the exact integer."}],
            temperature=0.0,
            max_tokens=128,
        )
        lat_text = time.monotonic() - t0
        assert "391" in r_text.text, f"Expected 391 in {r_text.text!r}"

        rel_img = _create_smoke_image()
        t1 = time.monotonic()
        r_img = await client.chat(
            [
                build_multimodal_user_message(
                    "Read the exact 4-digit number shown in this image.",
                    image_paths=[rel_img],
                )
            ],
            temperature=0.0,
            max_tokens=128,
        )
        lat_img = time.monotonic() - t1
        assert "4827" in r_img.text, f"Expected 4827 in {r_img.text!r}"

        vram = _query_vram()
        log_path = safe_join(root, "runs", "serve", "m3_smoke.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "\n".join(
                [
                    f"=== M3 vLLM 冒烟校验 ({spec.model_path}) ===",
                    f"enforce_eager={spec.enforce_eager}, env={spec.env}",
                    f"VRAM: {vram}",
                    "",
                    "[1] 文本请求: Calculate 17 * 23 and give the exact integer.",
                    f"耗时: {lat_text:.2f}s",
                    f"回复: {r_text.text.strip()}",
                    "",
                    f"[2] 图像请求 ({rel_img}): Read the exact 4-digit number shown in this image.",
                    f"耗时: {lat_img:.2f}s",
                    f"回复: {r_img.text.strip()}",
                ]
            ),
            encoding="utf-8",
        )
    finally:
        if started_here:
            mgr.stop()
