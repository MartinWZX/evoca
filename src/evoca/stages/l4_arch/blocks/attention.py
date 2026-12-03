"""Strictly causal attention blocks (MHA/GQA/MLA/Sliding) with RoPE, QK-Norm, and Gating."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from evoca.stages.l4_arch.spec import AttentionSpec, NormKind


def _try_get_triton_op(name: str) -> Callable[..., torch.Tensor] | None:
    try:
        from evoca.stages.l5_infra.kernels.registry import get_kernel

        fn = get_kernel(name)
        return cast(Callable[..., torch.Tensor] | None, fn)
    except Exception:  # noqa: BLE001
        return None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with optional Triton kernel hook."""

    def __init__(self, dim: int, eps: float = 1e-6, use_triton: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.use_triton = use_triton
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton and x.is_cuda:
            kernel = _try_get_triton_op("rmsnorm")
            if kernel is not None:
                return kernel(x, self.weight, self.eps)
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(orig_dtype) * self.weight


def build_norm(kind: NormKind, dim: int, use_triton: bool = False) -> nn.Module:
    """Build RMSNorm or LayerNorm according to ArchSpec."""
    if kind == "rmsnorm":
        return RMSNorm(dim, use_triton=use_triton)
    return nn.LayerNorm(dim)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, T, D); cos, sin: (1, 1, T, D)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class CausalAttention(nn.Module):
    """Unified strictly causal attention block supporting MHA, GQA, MLA, and Sliding Window."""

    def __init__(
        self,
        d_model: int,
        spec: AttentionSpec,
        max_seq_len: int = 256,
        dropout: float = 0.0,
        use_triton: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.spec = spec
        self.kind = spec.kind
        self.n_heads = spec.n_heads
        self.n_kv_heads = spec.n_kv_heads
        self.head_dim = d_model // spec.n_heads
        self.dropout = dropout
        self.window_size = spec.window_size

        self.q_proj = nn.Linear(d_model, self.n_heads * self.head_dim, bias=False)
        if self.kind == "mla":
            self.kv_down_proj = nn.Linear(d_model, spec.kv_lora_rank, bias=False)
            self.kv_norm = RMSNorm(spec.kv_lora_rank, use_triton=use_triton)
            self.k_up_proj = nn.Linear(
                spec.kv_lora_rank, self.n_kv_heads * self.head_dim, bias=False
            )
            self.v_up_proj = nn.Linear(
                spec.kv_lora_rank, self.n_kv_heads * self.head_dim, bias=False
            )
        else:
            self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, use_triton=use_triton) if spec.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, use_triton=use_triton) if spec.qk_norm else None
        self.gate_proj = nn.Linear(d_model, d_model, bias=False) if spec.gated else None
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Precompute RoPE cache up to max_seq_len.
        inv_freq = 1.0 / (
            spec.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_seq_len = 0
        self.rope_cos: torch.Tensor
        self.rope_sin: torch.Tensor
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        self._ensure_rope_cache(max_seq_len, torch.device("cpu"))

    def _ensure_rope_cache(self, seq_len: int, device: torch.device) -> None:
        if seq_len <= self._rope_seq_len and self.rope_cos.device == device:
            return
        inv_freq = cast(torch.Tensor, self.inv_freq).to(device)
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.rope_cos = emb.cos().unsqueeze(0).unsqueeze(0)
        self.rope_sin = emb.sin().unsqueeze(0).unsqueeze(0)
        self._rope_seq_len = seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        self._ensure_rope_cache(seq_len, x.device)

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        if self.kind == "mla":
            latent = self.kv_norm(self.kv_down_proj(x))
            k = self.k_up_proj(latent).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            v = self.v_up_proj(latent).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        else:
            k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)  # (B, H_kv, T, D)
        v = v.transpose(1, 2)

        cos = self.rope_cos[:, :, :seq_len, :].to(q.dtype)
        sin = self.rope_sin[:, :, :seq_len, :].to(q.dtype)
        q, k = _apply_rope(q, k, cos, sin)

        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        drop_p = self.dropout if self.training else 0.0
        if self.kind == "sliding" and self.window_size < seq_len:
            idx = torch.arange(seq_len, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
            allowed = (diff >= 0) & (diff < self.window_size)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, dropout_p=drop_p, is_causal=False
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True
            )

        out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        if self.gate_proj is not None:
            out = out * torch.sigmoid(self.gate_proj(x))
        return cast(torch.Tensor, self.o_proj(out))
