"""Strictly causal chunked selective SSM (Mamba-style) block in pure PyTorch."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from evoca.stages.l4_arch.spec import SsmSpec


class MambaBlock(nn.Module):
    """Pure-PyTorch chunked strictly causal selective state-space block."""

    def __init__(self, d_model: int, spec: SsmSpec) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * spec.expand
        self.d_state = spec.d_state
        self.d_conv = spec.d_conv
        self.chunk_size = spec.chunk_size
        self.dt_rank = max(8, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=0,
            bias=True,
        )
        # Project x -> (dt_raw, B, C)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Diagonal negative decay parameter A = -exp(A_log).
        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.a_log = nn.Parameter(torch.log(a_init))
        self.d_skip = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = u.shape
        orig_dtype = u.dtype

        xz = self.in_proj(u)
        x_raw, z = xz.chunk(2, dim=-1)

        # Strictly causal depthwise Conv1d: left-pad by (d_conv - 1) and zero right-pad.
        x_conv = F.pad(x_raw.transpose(1, 2), (self.d_conv - 1, 0))
        x = F.silu(self.conv1d(x_conv).transpose(1, 2))  # (B, T, d_inner)

        proj = self.x_proj(x)
        dt_raw, b_proj, c_proj = torch.split(
            proj, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        # Perform chunked selective scan in float32 for numerical stability.
        dt = F.softplus(self.dt_proj(dt_raw).float()).clamp(min=1e-4, max=2.0)  # (B, T, D)
        x_f = x.float()
        b_f = b_proj.float()  # (B, T, N)
        c_f = c_proj.float()  # (B, T, N)
        a_neg = -torch.exp(self.a_log.float()).clamp(max=16.0)  # (D, N), strictly negative

        # Pad sequence length to a multiple of chunk_size.
        csz = min(self.chunk_size, max(1, seq_len))
        pad_len = (csz - (seq_len % csz)) % csz
        if pad_len > 0:
            x_f = F.pad(x_f, (0, 0, 0, pad_len))
            dt = F.pad(dt, (0, 0, 0, pad_len))
            b_f = F.pad(b_f, (0, 0, 0, pad_len))
            c_f = F.pad(c_f, (0, 0, 0, pad_len))

        n_chunks = x_f.shape[1] // csz
        # Reshape into chunks: (B, K, C, ...)
        x_c = x_f.view(bsz, n_chunks, csz, self.d_inner)
        dt_c = dt.view(bsz, n_chunks, csz, self.d_inner)
        b_c = b_f.view(bsz, n_chunks, csz, self.d_state)
        c_c = c_f.view(bsz, n_chunks, csz, self.d_state)

        # Log-decay per step: log_a[b, k, c, d, n] = dt * A_neg <= 0.
        log_a = dt_c.unsqueeze(-1) * a_neg.view(1, 1, 1, self.d_inner, self.d_state)
        # Input injection per step: dx[b, k, c, d, n] = dt * x * B.
        dx = (dt_c * x_c).unsqueeze(-1) * b_c.unsqueeze(-2)

        # Strictly lower-triangular mask for intra-chunk decay (j <= i).
        tril_mask = torch.tril(torch.ones(csz, csz, device=u.device, dtype=torch.bool))

        h = torch.zeros(bsz, self.d_inner, self.d_state, device=u.device, dtype=torch.float32)
        chunk_outputs: list[torch.Tensor] = []

        for k_idx in range(n_chunks):
            la_k = log_a[:, k_idx]  # (B, C, D, N)
            dx_k = dx[:, k_idx]  # (B, C, D, N)
            c_k = c_c[:, k_idx]  # (B, C, N)

            # Cumulative log-decay within chunk: L[i] = sum_{m=0..i} log_a[m] <= 0.
            cum_la = torch.cumsum(la_k, dim=1)  # (B, C, D, N)

            # Intra-chunk pairwise log-decay diff: L[i] - L[j] <= 0 for j <= i.
            diff = cum_la.unsqueeze(2) - cum_la.unsqueeze(1)  # (B, C_i, C_j, D, N)
            diff = diff.masked_fill(~tril_mask.view(1, csz, csz, 1, 1), -1e9)
            decay_mat = torch.exp(diff) * tril_mask.view(1, csz, csz, 1, 1)

            # Intra-chunk state: h_intra[b, i, d, n] = sum_{j<=i} decay_mat[b, i, j, d, n] * dx[b, j, d, n]
            h_intra = torch.einsum("bijdn,bjdn->bidn", decay_mat, dx_k)
            # Inter-chunk contribution from previous state h: exp(L[i]) * h
            h_inter = torch.exp(cum_la) * h.unsqueeze(1)
            h_all = h_intra + h_inter  # (B, C, D, N)

            # Readout y[b, i, d] = sum_n h_all[b, i, d, n] * C[b, i, n]
            y_k = torch.einsum("bidn,bin->bid", h_all, c_k)
            chunk_outputs.append(y_k)

            # Carry final state of this chunk to next chunk.
            h = h_all[:, -1]

        y = torch.cat(chunk_outputs, dim=1)[:, :seq_len, :]  # (B, T, D)
        y = y + x_f[:, :seq_len, :] * self.d_skip.view(1, 1, -1)
        y = y.to(orig_dtype) * F.silu(z)
        return cast(torch.Tensor, self.out_proj(y))
