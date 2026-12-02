"""Unit tests for M3 local serving command builder, image encoding, and FakeLocalLLM."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from PIL import Image

from evoca.local.client import encode_image_data_url
from evoca.local.fake import FakeLocalLLM
from evoca.local.models import _is_model_complete, download_model
from evoca.local.server import ServerManager, ServingSpec, build_serve_command
from evoca.paths import project_root, safe_join


def test_build_serve_command_variants() -> None:
    spec_vllm = ServingSpec(
        engine="vllm",
        model_path="models/Qwen3-VL-4B-Instruct",
        enable_lora=False,
    )
    cmd_vllm = build_serve_command(spec_vllm)
    assert "vllm" in cmd_vllm
    assert "serve" in cmd_vllm
    assert "--tool-call-parser" in cmd_vllm
    assert "hermes" in cmd_vllm
    assert "--enable-lora" not in cmd_vllm

    spec_lora = ServingSpec(
        engine="vllm",
        model_path="models/Qwen3-VL-4B-Instruct",
        enable_lora=True,
        max_lora_rank=32,
        lora_modules={"iter1": "artifacts/l3/adapters/iter_1"},
    )
    cmd_lora = build_serve_command(spec_lora)
    assert "--enable-lora" in cmd_lora
    assert "--lora-modules" in cmd_lora
    assert any(arg.startswith("iter1=") for arg in cmd_lora)

    spec_sglang = ServingSpec(
        engine="sglang",
        model_path="models/Qwen3-VL-2B-Instruct",
    )
    cmd_sg = build_serve_command(spec_sglang)
    assert "sglang.launch_server" in cmd_sg


def test_server_manager_status_when_stopped() -> None:
    spec = ServingSpec(port=18999)
    mgr = ServerManager(spec)
    st = mgr.status()
    assert st["healthy"] is False
    assert st["engine"] == "vllm"


def test_encode_image_data_url_containment() -> None:
    with pytest.raises(ValueError, match="escapes"):
        encode_image_data_url("/etc/passwd")

    img_path = safe_join(project_root(), "runs", f"test_img_{uuid.uuid4().hex[:6]}.png")
    img_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        Image.new("RGB", (32, 32), color=(255, 0, 0)).save(img_path)
        url = encode_image_data_url(img_path)
        assert url.startswith("data:image/png;base64,")
    finally:
        Path(img_path).unlink(missing_ok=True)


async def test_fake_local_llm_rules() -> None:
    fake = FakeLocalLLM()
    # Without rules -> wrong answer
    r_bad = await fake.chat([{"role": "user", "content": "What is 12 + 30?"}])
    assert "42" not in r_bad.text

    # With both step by step and Final answer: -> correct
    r_good = await fake.chat(
        [
            {"role": "system", "content": "Think step by step. End with Final answer: <value>"},
            {"role": "user", "content": "What is 12 + 30?"},
        ]
    )
    assert "Final answer: 42" in r_good.text

    # Big number multiplication without calculator -> wrong
    r_big_no_tool = await fake.chat(
        [
            {"role": "system", "content": "Think step by step. Final answer: <value>"},
            {"role": "user", "content": "Compute 1234567 * 7654321"},
        ]
    )
    assert "9449772114007" not in r_big_no_tool.text

    # With calculator tool -> emits tool call
    tools = [{"type": "function", "function": {"name": "calculator", "parameters": {}}}]
    r_big_tool = await fake.chat(
        [
            {"role": "system", "content": "Think step by step. Final answer: <value>"},
            {"role": "user", "content": "Compute 1234567 * 7654321"},
        ],
        tools=tools,
    )
    assert len(r_big_tool.tool_calls) == 1
    assert r_big_tool.tool_calls[0].name == "calculator"


def test_download_model_detects_incomplete_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import shutil

    fake_dir = safe_join(project_root(), "runs", f"fake_model_{uuid.uuid4().hex[:6]}")
    fake_dir.mkdir(parents=True, exist_ok=True)
    try:
        (fake_dir / "config.json").write_text("{}", encoding="utf-8")
        (fake_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}),
            encoding="utf-8",
        )
        assert _is_model_complete(fake_dir) is False

        called: list[str] = []

        def _fake_snapshot(repo_id: str, revision: str, local_dir: str) -> str:
            called.append(repo_id)
            (Path(local_dir) / "model-00001-of-00002.safetensors").write_bytes(b"ok")
            return local_dir

        monkeypatch.setattr("evoca.local.models.resolve_model_dir", lambda _name: fake_dir)
        monkeypatch.setattr("evoca.local.models.snapshot_download", _fake_snapshot)

        download_model("Qwen3-VL-4B-Instruct")
        assert called == ["Qwen/Qwen3-VL-4B-Instruct"]
        assert _is_model_complete(fake_dir) is True

        # Second call skips snapshot_download now that all shards exist
        download_model("Qwen3-VL-4B-Instruct")
        assert len(called) == 1
    finally:
        shutil.rmtree(fake_dir, ignore_errors=True)
