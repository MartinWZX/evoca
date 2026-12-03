"""Strictly causal chunked Gated DeltaNet block (WY triangular formulation) in pure PyTorch."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from evoca.stages.l4_arch.blocks.attention import RMSNorm
from evoca.stages.l4_arch.spec import SsmSpec


class GatedDeltaNetBlock(nn.Module):
    """Pure-PyTorch strictly causal Gated DeltaNet with chunked WY triangular solve."""

    def __init__(self, d_model: int, n_heads: int, spec: SsmSpec) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_conv = spec.d_conv
        self.chunk_size = spec.chunk_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)

        # Initialize alpha bias slightly positive so retention starts near ~0.88.
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        # Strictly causal short depthwise convolutions on Q, K, V.
        self.q_conv = nn.Conv1d(
            d_model, d_model, kernel_size=self.d_conv, groups=d_model, padding=0
        )
        self.k_conv = nn.Conv1d(
            d_model, d_model, kernel_size=self.d_conv, groups=d_model, padding=0
        )
        self.v_conv = nn.Conv1d(
            d_model, d_model, kernel_size=self.d_conv, groups=d_model, padding=0
        )

        self.o_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        x_t = F.pad(x.transpose(1, 2), (self.d_conv - 1, 0))
        return F.silu(conv(x_t).transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype

        q = self._causal_conv(self.q_proj(x), self.q_conv).view(
            bsz, seq_len, self.n_heads, self.head_dim
        )
        k = self._causal_conv(self.k_proj(x), self.k_conv).view(
            bsz, seq_len, self.n_heads, self.head_dim
        )
        v = self._causal_conv(self.v_proj(x), self.v_conv).view(
            bsz, seq_len, self.n_heads, self.head_dim
        )
        gate = F.silu(self.g_proj(x))

        # Transpose to (B, H, T, D) and promote to float32 for exact WY chunk solve.
        q_f = F.normalize(q.transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k_f = F.normalize(k.transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v_f = v.transpose(1, 2).float()

        alpha = torch.sigmoid(self.alpha_proj(x).float()).clamp(min=1e-3, max=0.999)
        beta = torch.sigmoid(self.beta_proj(x).float())
        alpha = alpha.transpose(1, 2)  # (B, H, T)
        beta = beta.transpose(1, 2)  # (B, H, T)

        csz = min(self.chunk_size, max(1, seq_len))
        pad_len = (csz - (seq_len % csz)) % csz
        if pad_len > 0:
            q_f = F.pad(q_f, (0, 0, 0, pad_len))
            k_f = F.pad(k_f, (0, 0, 0, pad_len))
            v_f = F.pad(v_f, (0, 0, 0, pad_len))
            alpha = F.pad(alpha, (0, pad_len), value=1.0)
            beta = F.pad(beta, (0, pad_len), value=0.0)

        n_chunks = q_f.shape[2] // csz
        q_c = q_f.view(bsz, self.n_heads, n_chunks, csz, self.head_dim)
        k_c = k_f.view(bsz, self.n_heads, n_chunks, csz, self.head_dim)
        v_c = v_f.view(bsz, self.n_heads, n_chunks, csz, self.head_dim)
        log_alpha_c = torch.log(alpha).view(bsz, self.n_heads, n_chunks, csz)
        beta_c = beta.view(bsz, self.n_heads, n_chunks, csz)

        eye = torch.eye(csz, device=x.device, dtype=torch.float32)
        strict_tril = torch.tril(
            torch.ones(csz, csz, device=x.device, dtype=torch.bool), diagonal=-1
        )
        tril = torch.tril(torch.ones(csz, csz, device=x.device, dtype=torch.bool), diagonal=0)

        # Recurrent state per head: S in (B, H, D_v, D_k)
        state = torch.zeros(
            bsz, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32
        )
        outputs: list[torch.Tensor] = []

        for idx in range(n_chunks):
            qk = q_c[:, :, idx]  # (B, H, C, D)
            kk = k_c[:, :, idx]  # (B, H, C, D)
            vk = v_c[:, :, idx]  # (B, H, C, D)
            la = log_alpha_c[:, :, idx]  # (B, H, C)
            bt = beta_c[:, :, idx]  # (B, H, C)

            # Cumulative log decay: log_g[t] = sum_{m=0..t} log(alpha_m) <= 0.
            log_g = torch.cumsum(la, dim=-1)  # (B, H, C)
            g = torch.exp(log_g)  # (B, H, C)

            # Decay ratio matrix Gamma[t, j] = exp(log_g[t] - log_g[j]) for j <= t.
            log_ratio = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)  # (B, H, C, C)
            gamma_tril = torch.exp(log_ratio.masked_fill(~tril, -1e9)) * tril
            gamma_strict = torch.exp(log_ratio.masked_fill(~strict_tril, -1e9)) * strict_tril

            # Build strictly lower-triangular WY system: (I + L) U = beta * (V - g * (K @ S^T))
            kk_t = torch.matmul(kk, kk.transpose(-1, -2))  # (B, H, C, C)
            l_mat = eye + (bt.unsqueeze(-1) * gamma_strict * kk_t)

            # Prior state readout at keys: (B, H, C, D)
            prior_k = torch.matmul(kk, state.transpose(-1, -2))
            rhs = bt.unsqueeze(-1) * (vk - g.unsqueeze(-1) * prior_k)

            # Exact unit lower-triangular solve for rank-1 updates U: (B, H, C, D)
            u_mat = torch.linalg.solve_triangular(l_mat, rhs, upper=False, unitriangular=True)

            # Chunk output: y = g * (Q @ S^T) + (Gamma_tril * (Q @ K^T)) @ U
            qk_t = torch.matmul(qk, kk.transpose(-1, -2))
            y_intra = torch.matmul(gamma_tril * qk_t, u_mat)
            y_inter = g.unsqueeze(-1) * torch.matmul(qk, state.transpose(-1, -2))
            outputs.append(y_intra + y_inter)

            # Update recurrent state to end of chunk:
            # S_next = g[-1] * S + sum_j (g[-1] / g[j]) * u_j k_j^T
            end_log_ratio = log_g[:, :, -1:].contiguous() - log_g  # (B, H, C) <= 0
            end_decay = torch.exp(end_log_ratio).unsqueeze(-1)  # (B, H, C, 1)
            state = g[:, :, -1].unsqueeze(-1).unsqueeze(-1) * state + torch.matmul(
                (u_mat * end_decay).transpose(-1, -2), kk
            )

        y = torch.cat(outputs, dim=2)[:, :, :seq_len, :].to(orig_dtype)  # (B, H, T, D)
        y = self.o_norm(y).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        y = y * gate
        return cast(torch.Tensor, self.o_proj(y))
