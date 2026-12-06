"""Unit and GPU tests for M9: L5 serving optimization, ConstrainedGate, and Triton kernels."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import torch

from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.core.gate import ConstrainedGate
from evoca.core.types import EvalResult
from evoca.local.server import build_serve_command
from evoca.stages.l4_arch.model import EvocaArchLM
from evoca.stages.l4_arch.spec import ArchSpec, AttentionSpec, MlpSpec
from evoca.stages.l5_infra.kernels.bench import validate_and_bench_kernel
from evoca.stages.l5_infra.kernels.registry import (
    clear_registry,
    get_kernel,
    load_kernel_from_file,
)
from evoca.stages.l5_infra.spec import InfraSpec
from evoca.stages.l5_infra.stage import L5InfraStage, baseline_infra_spec
from evoca.teachers.cache import TeacherCache
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter


def test_infra_spec_guards_and_vllm_flags(tmp_path: Path) -> None:
    # Clamp VRAM utilization <= 0.85 and emit explicit disable flags for vLLM V1.
    spec = InfraSpec(
        engine="vllm",
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        enforce_eager=True,
        mm_max_pixels=602112,
    )
    assert spec.gpu_memory_utilization == 0.85
    assert spec.max_num_batched_tokens == spec.max_model_len

    serving = spec.to_serving_spec()
    cmd = build_serve_command(serving)
    assert "--disable-prefix-caching" in cmd
    assert "--disable-chunked-prefill" in cmd
    assert "--enforce-eager" in cmd
    assert "--mm-processor-kwargs" in cmd

    out_yaml = spec.to_yaml(tmp_path / "infra.yaml")
    assert InfraSpec.from_yaml(out_yaml).model_dump() == spec.model_dump()


def test_constrained_gate_pass_and_reject() -> None:
    gate = ConstrainedGate(min_throughput_gain=0.05, max_p95_ratio=1.50, max_quality_drop=0.02)
    champ = EvalResult(
        candidate_id="base",
        split="dev",
        mean=100.0,
        metrics={"throughput_c8": 100.0, "p95_c8_s": 1.0, "quality_acc": 0.76},
    )
    good = EvalResult(
        candidate_id="good",
        split="dev",
        mean=140.0,
        metrics={"throughput_c8": 140.0, "p95_c8_s": 1.1, "quality_acc": 0.75},
    )
    bad_qual = EvalResult(
        candidate_id="bad_qual",
        split="dev",
        mean=160.0,
        metrics={"throughput_c8": 160.0, "p95_c8_s": 0.9, "quality_acc": 0.70},
    )
    assert gate.evaluate(good, champ).passed
    assert not gate.evaluate(bad_qual, champ).passed


def test_l5_stage_fake_mode_promotes_and_exports(tmp_path: Path) -> None:
    archive = Archive(db_path=tmp_path / "l5.db")
    budget = BudgetTracker(max_calls=5)
    mock_reply: dict[str, Any] = {
        "analysis": "Enable CUDA graphs, prefix caching, chunked prefill, and higher batch concurrency",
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
        "rationale": "开启 CUDA Graph 与 Prefix Caching 提升 C8 吞吐",
    }
    router = TeacherRouter(
        backends={"mock": MockTeacher(replies=[mock_reply])},
        roles={"proposer": ["mock"]},
        cache=TeacherCache(db_path=tmp_path / "cache.db"),
        archive=archive,
        budget=budget,
        use_cache=False,
    )
    stage = L5InfraStage(
        router=router,
        fake_mode=True,
        data_dir=str(tmp_path / "l5_runs"),
        artifacts_dir=str(tmp_path / "l5_art"),
    )
    champ = asyncio.run(EvolutionLoop(archive).run(stage, iterations=1, budget=budget))
    assert champ.id != "l5-baseline"
    assert (tmp_path / "l5_art" / "champion_serving.yaml").is_file()
    assert (tmp_path / "l5_art" / "champion_infra.yaml").is_file()
    base = baseline_infra_spec()
    assert base.enforce_eager is True


def test_kernel_registry_loads_safe_kernel_and_rejects_unsafe(tmp_path: Path) -> None:
    clear_registry()
    safe_file = tmp_path / "rmsnorm.py"
    safe_file.write_text(
        "import torch\n"
        "def run_kernel(x, weight, eps=1e-6):\n"
        "    inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)\n"
        "    return (x.float() * inv).to(x.dtype) * weight\n",
        encoding="utf-8",
    )
    fn = load_kernel_from_file("rmsnorm", safe_file)
    assert get_kernel("rmsnorm") is fn
    x = torch.randn(2, 4, 8)
    w = torch.ones(8)
    assert fn(x, w, 1e-6).shape == x.shape
    clear_registry()

    bad = validate_and_bench_kernel(
        "rmsnorm", "import subprocess\n@triton.jit\ndef f(): pass", use_gpu_lease=False
    )
    assert not bad["ok"]


@pytest.mark.gpu
def test_triton_rmsnorm_kernel_sandbox_and_l4_hook(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    triton_rmsnorm_code = """
import torch
import triton
import triton.language as tl

@triton.jit
def _rmsnorm_fwd(X, W, Y, stride_x, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd * w
    tl.store(Y + row * stride_x + cols, y, mask=mask)

def run_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.contiguous().view(-1, orig_shape[-1])
    w = weight.contiguous()
    y_2d = torch.empty_like(x_2d)
    rows, n_cols = x_2d.shape
    block_size = triton.next_power_of_2(n_cols)
    _rmsnorm_fwd[(rows,)](x_2d, w, y_2d, x_2d.stride(0), n_cols, eps, BLOCK_SIZE=block_size)
    return y_2d.view(orig_shape)
"""
    bench = validate_and_bench_kernel(
        "rmsnorm", triton_rmsnorm_code, timeout=60, use_gpu_lease=False
    )
    assert bench["ok"], bench
    assert bench["max_abs_err"] <= 0.1
    assert bench["speedup"] > 0.5

    # Verify L4 EvocaArchLM executes cleanly on CUDA with use_triton_kernels=True.
    clear_registry()
    kfile = tmp_path / "rmsnorm.py"
    kfile.write_text(triton_rmsnorm_code, encoding="utf-8")
    load_kernel_from_file("rmsnorm", kfile)
    try:
        spec = ArchSpec(
            d_model=64,
            n_layers=2,
            vocab_size=256,
            max_seq_len=32,
            layer_pattern=["attn", "attn"],
            attention=AttentionSpec(kind="gqa", n_heads=4, n_kv_heads=2, qk_norm=True),
            mlp=MlpSpec(kind="swiglu", d_ff=128),
            norm="rmsnorm",
        )
        model = EvocaArchLM(spec, use_triton_kernels=True).to(device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 256, (2, 16), device="cuda")
        logits, _, _ = model(ids)
        assert logits.shape == (2, 16, 256)
        assert torch.isfinite(logits).all()
    finally:
        clear_registry()
