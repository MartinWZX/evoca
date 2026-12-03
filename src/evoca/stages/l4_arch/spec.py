"""Declarative specification for EVOCA L4 neural architectures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from evoca.paths import project_root, safe_join

AttentionKind = Literal["mha", "gqa", "mla", "sliding"]
MlpKind = Literal["swiglu", "moe"]
MoEBalance = Literal["aux_loss", "aux_free"]
LayerKind = Literal["attn", "mamba", "deltanet", "custom"]
NormKind = Literal["rmsnorm", "layernorm"]


class AttentionSpec(BaseModel):
    """Attention block configuration supporting MHA, GQA, MLA, and Sliding Window."""

    kind: AttentionKind = "mha"
    n_heads: int = Field(default=6, ge=1, le=32)
    n_kv_heads: int = Field(default=6, ge=1, le=32)
    kv_lora_rank: int = Field(default=64, ge=16, le=512)
    window_size: int = Field(default=64, ge=8, le=512)
    qk_norm: bool = False
    gated: bool = False
    rope_theta: float = Field(default=10000.0, gt=0.0)


class MoESpec(BaseModel):
    """Sparse Mixture-of-Experts configuration."""

    n_experts: int = Field(default=4, ge=2, le=16)
    top_k: int = Field(default=2, ge=1, le=8)
    n_shared: int = Field(default=1, ge=0, le=4)
    balance: MoEBalance = "aux_loss"
    aux_coeff: float = Field(default=0.01, ge=0.0, le=1.0)
    bias_lr: float = Field(default=0.001, ge=0.0, le=0.1)

    @model_validator(mode="after")
    def _align_top_k(self) -> MoESpec:
        if self.top_k > self.n_experts:
            self.top_k = self.n_experts
        return self


class MlpSpec(BaseModel):
    """Feed-forward network configuration (dense SwiGLU or sparse MoE)."""

    kind: MlpKind = "swiglu"
    d_ff: int = Field(default=1024, ge=64, le=4096)
    moe: MoESpec = Field(default_factory=MoESpec)


class SsmSpec(BaseModel):
    """State-space / linear recurrence hyperparameters for Mamba and Gated DeltaNet."""

    d_state: int = Field(default=32, ge=8, le=128)
    expand: int = Field(default=2, ge=1, le=4)
    d_conv: int = Field(default=4, ge=2, le=8)
    chunk_size: int = Field(default=32, ge=4, le=128)


class CustomBlockSpec(BaseModel):
    """Teacher-synthesized custom causal PyTorch nn.Module block."""

    name: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$")
    block_type: Literal["mixer", "mlp", "layer"] = "mixer"
    code: str = Field(min_length=20)


def _default_layer_pattern() -> list[LayerKind]:
    return ["attn", "attn", "attn", "attn", "attn", "attn"]


class ArchSpec(BaseModel):
    """Complete hybrid language model architecture specification."""

    d_model: int = Field(default=384, ge=64, le=1024)
    n_layers: int = Field(default=6, ge=1, le=24)
    vocab_size: int = Field(default=8192, ge=256, le=65536)
    max_seq_len: int = Field(default=256, ge=32, le=2048)
    layer_pattern: list[LayerKind] = Field(default_factory=_default_layer_pattern)
    attention: AttentionSpec = Field(default_factory=AttentionSpec)
    mlp: MlpSpec = Field(default_factory=MlpSpec)
    ssm: SsmSpec = Field(default_factory=SsmSpec)
    norm: NormKind = "layernorm"
    tie_embeddings: bool = True
    dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    max_params: int = Field(default=25_000_000, ge=100_000, le=100_000_000)
    custom_block_path: str | None = None

    @model_validator(mode="after")
    def _normalize_dimensions(self) -> ArchSpec:
        # Ensure layer_pattern matches n_layers by cycling/truncating.
        if not self.layer_pattern:
            self.layer_pattern = ["attn"] * self.n_layers
        elif len(self.layer_pattern) != self.n_layers:
            pat = list(self.layer_pattern)
            self.layer_pattern = [pat[i % len(pat)] for i in range(self.n_layers)]

        # Ensure d_model is even and divisible by n_heads with even head_dim >= 4 (for RoPE).
        n_heads = max(1, min(self.attention.n_heads, self.d_model // 4))
        valid_heads = [h for h in range(1, self.d_model // 4 + 1) if self.d_model % (h * 2) == 0]
        if valid_heads:
            if n_heads not in valid_heads:
                n_heads = min(valid_heads, key=lambda h: abs(h - n_heads))
        else:
            # Make d_model a multiple of 8 and use 2 heads as safe fallback.
            self.d_model = max(64, (self.d_model // 8) * 8)
            n_heads = 2
        self.attention.n_heads = n_heads

        # Align n_kv_heads to divide n_heads.
        if self.attention.kind == "mha":
            self.attention.n_kv_heads = n_heads
        else:
            target_kv = max(1, min(self.attention.n_kv_heads, n_heads))
            divisors = [d for d in range(1, n_heads + 1) if n_heads % d == 0]
            self.attention.n_kv_heads = min(divisors, key=lambda d: abs(d - target_kv))

        # Keep kv_lora_rank bounded by d_model.
        self.attention.kv_lora_rank = max(16, min(self.attention.kv_lora_rank, self.d_model))

        # Keep window_size <= max_seq_len.
        self.attention.window_size = max(8, min(self.attention.window_size, self.max_seq_len))

        # Align chunk_size to be <= max_seq_len.
        self.ssm.chunk_size = max(4, min(self.ssm.chunk_size, self.max_seq_len))

        return self

    def to_yaml(self, path: str | Path) -> Path:
        target = safe_join(project_root(), path) if not Path(path).is_absolute() else Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = self.model_dump(mode="json")
        target.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_yaml(cls, path: str | Path) -> ArchSpec:
        target = safe_join(project_root(), path) if not Path(path).is_absolute() else Path(path)
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
