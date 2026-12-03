"""Unit tests for M8: L4 model architecture blocks, causality, custom block sandbox, and evolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.engine import EvolutionLoop
from evoca.stages.l4_arch.blocks import (
    CausalAttention,
    GatedDeltaNetBlock,
    MambaBlock,
    SparseMoE,
    SwiGLUMLP,
)
from evoca.stages.l4_arch.data import prepare_tinystories_data
from evoca.stages.l4_arch.model import EvocaArchLM
from evoca.stages.l4_arch.spec import (
    ArchSpec,
    AttentionSpec,
    CustomBlockSpec,
    MlpSpec,
    MoESpec,
    SsmSpec,
)
from evoca.stages.l4_arch.stage import L4ArchStage, validate_custom_block
from evoca.stages.l4_arch.train import train_and_evaluate
from evoca.teachers.cache import TeacherCache
from evoca.teachers.mock import MockTeacher
from evoca.teachers.router import TeacherRouter


def _assert_strictly_causal(module: torch.nn.Module, d_model: int = 32, seq_len: int = 20) -> None:
    """Perturb input tokens t >= 8 and verify outputs for t < 8 are identical."""
    torch.manual_seed(0)
    module.eval()
    x1 = torch.randn(2, seq_len, d_model)
    x2 = x1.clone()
    x2[:, 8:, :] += 7.5

    out1 = module(x1)
    out2 = module(x2)
    y1 = out1[0] if isinstance(out1, tuple) else out1
    y2 = out2[0] if isinstance(out2, tuple) else out2

    assert y1.shape == x1.shape
    assert torch.isfinite(y1).all()
    max_diff = (y1[:, :8, :] - y2[:, :8, :]).abs().max().item()
    assert max_diff < 1e-4, f"{module.__class__.__name__} leaked future tokens: diff={max_diff}"


@pytest.mark.parametrize("kind", ["mha", "gqa", "mla", "sliding"])
def test_causal_attention_variants_strictly_causal(kind: str) -> None:
    spec = AttentionSpec(
        kind=kind,  # type: ignore[arg-type]
        n_heads=4,
        n_kv_heads=2 if kind != "mha" else 4,
        kv_lora_rank=16,
        window_size=8,
        qk_norm=True,
        gated=True,
    )
    block = CausalAttention(d_model=32, spec=spec, max_seq_len=32)
    _assert_strictly_causal(block, d_model=32, seq_len=20)


def test_mamba_and_deltanet_strictly_causal() -> None:
    ssm = SsmSpec(d_state=8, expand=2, d_conv=4, chunk_size=8)
    _assert_strictly_causal(MambaBlock(d_model=32, spec=ssm), d_model=32, seq_len=20)
    _assert_strictly_causal(
        GatedDeltaNetBlock(d_model=32, n_heads=4, spec=ssm), d_model=32, seq_len=20
    )


@pytest.mark.parametrize("balance", ["aux_loss", "aux_free"])
def test_mlp_and_sparse_moe_causality_and_balancing(balance: str) -> None:
    swiglu = SwiGLUMLP(d_model=32, d_ff=64)
    _assert_strictly_causal(swiglu, d_model=32, seq_len=16)

    mlp_spec = MlpSpec(
        kind="moe",
        d_ff=64,
        moe=MoESpec(n_experts=4, top_k=2, n_shared=1, balance=balance),  # type: ignore[arg-type]
    )
    moe = SparseMoE(d_model=32, spec=mlp_spec)
    _assert_strictly_causal(moe, d_model=32, seq_len=16)

    moe.train()
    x = torch.randn(2, 16, 32)
    out, aux = moe(x)
    assert out.shape == x.shape
    if balance == "aux_loss":
        assert aux.item() > 0.0
    else:
        assert aux.item() == 0.0
        assert moe.expert_bias.abs().sum().item() > 0.0


def test_arch_spec_normalization_and_hybrid_lm_causality(tmp_path: Path) -> None:
    spec = ArchSpec(
        d_model=64,
        n_layers=4,
        vocab_size=512,
        max_seq_len=32,
        layer_pattern=["mamba", "deltanet", "attn"],  # will cycle to length 4
        attention=AttentionSpec(kind="gqa", n_heads=4, n_kv_heads=3),  # aligns kv_heads to 2 or 4
        mlp=MlpSpec(kind="moe", d_ff=128, moe=MoESpec(n_experts=4, top_k=2, balance="aux_free")),
        norm="rmsnorm",
    )
    assert len(spec.layer_pattern) == 4
    assert spec.attention.n_heads % spec.attention.n_kv_heads == 0

    yaml_path = spec.to_yaml(tmp_path / "spec.yaml")
    reloaded = ArchSpec.from_yaml(yaml_path)
    assert reloaded.model_dump() == spec.model_dump()

    model = EvocaArchLM(spec)
    counts = model.count_params()
    assert counts["active_params"] < counts["total_params"]

    # Full LM strict causality check on token IDs.
    model.eval()
    ids1 = torch.randint(0, 512, (2, 16))
    ids2 = ids1.clone()
    ids2[:, 8:] = (ids2[:, 8:] + 13) % 512
    logits1, _, _ = model(ids1)
    logits2, _, _ = model(ids2)
    assert (logits1[:, :8, :] - logits2[:, :8, :]).abs().max().item() < 1e-4

    # Parameter limit enforcement.
    with pytest.raises(ValueError, match="exceeds max_params"):
        too_small_cap = spec.model_copy(update={"max_params": 100_000})
        EvocaArchLM(too_small_cap, enforce_max_params=True)


def test_custom_block_sandbox_validation() -> None:
    good_code = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x.transpose(1, 2), (2, 0))
        h = F.silu(self.conv(h).transpose(1, 2))
        return self.proj(h)
"""
    ok, msg = validate_custom_block(CustomBlockSpec(name="CausalConvMixer", code=good_code))
    assert ok, msg

    leaky_code = """
import torch
import torch.nn as nn

class CustomBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x + x.mean(dim=1, keepdim=True))
"""
    ok_leaky, msg_leaky = validate_custom_block(CustomBlockSpec(name="LeakyBlock", code=leaky_code))
    assert not ok_leaky
    assert "Causality violation" in msg_leaky

    unsafe_code = """
import subprocess
import torch.nn as nn

class CustomBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
    def forward(self, x):
        return x
"""
    ok_unsafe, msg_unsafe = validate_custom_block(
        CustomBlockSpec(name="BadBlock", code=unsafe_code)
    )
    assert not ok_unsafe
    assert "Denied import" in msg_unsafe


def test_tiny_train_and_fake_l4_evolution(tmp_path: Path) -> None:
    data_dir = tmp_path / "l4_data"
    tok_path = tmp_path / "tok.json"
    prepare_tinystories_data(
        train_limit=300,
        val_limit=100,
        vocab_size=512,
        data_dir=data_dir,
        tokenizer_path=tok_path,
        synthetic_only=True,
    )

    spec = ArchSpec(
        d_model=64,
        n_layers=2,
        vocab_size=512,
        max_seq_len=32,
        layer_pattern=["mamba", "attn"],
        attention=AttentionSpec(kind="gqa", n_heads=4, n_kv_heads=2),
        mlp=MlpSpec(kind="swiglu", d_ff=128),
        norm="rmsnorm",
    )
    res = train_and_evaluate(
        spec=spec,
        data_dir=data_dir,
        time_budget_s=1.0,
        batch_size=4,
        eval_batches=4,
        device_str="cpu",
    )
    assert res["steps"] >= 1
    assert res["dev_loss"] < 15.0
    assert len(res["dev_per_task"]) == 4
    assert len(res["holdout_per_task"]) == 4

    # Fake L4 evolution loop test.
    archive = Archive(db_path=tmp_path / "l4_test.db")
    budget = BudgetTracker(max_calls=5)
    mock_reply: dict[str, Any] = {
        "analysis": "Switch to hybrid Mamba + GQA + RMSNorm",
        "arch_spec": {
            "d_model": 64,
            "n_layers": 2,
            "vocab_size": 8192,
            "max_seq_len": 64,
            "layer_pattern": ["mamba", "attn"],
            "attention": {"kind": "gqa", "n_heads": 4, "n_kv_heads": 2, "qk_norm": True},
            "mlp": {"kind": "swiglu", "d_ff": 128},
            "norm": "rmsnorm",
        },
        "custom_block": None,
        "rationale": "混合 Mamba 与 GQA 并启用 QK-Norm 和 RMSNorm",
    }
    router = TeacherRouter(
        backends={"mock": MockTeacher(replies=[mock_reply])},
        roles={"proposer": ["mock"]},
        cache=TeacherCache(db_path=tmp_path / "cache.db"),
        archive=archive,
        budget=budget,
        use_cache=False,
    )
    stage = L4ArchStage(
        router=router,
        time_budget_s=1.0,
        fake_mode=True,
        data_dir=str(tmp_path / "stage_data"),
        artifacts_dir=str(tmp_path / "stage_artifacts"),
    )
    import asyncio

    champ = asyncio.run(EvolutionLoop(archive).run(stage, iterations=1, budget=budget))
    assert champ.id != "l4-baseline"
    assert (tmp_path / "stage_artifacts" / "champion_arch.yaml").is_file()
