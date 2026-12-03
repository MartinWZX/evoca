"""Dense SwiGLU MLP and Sparse MoE blocks with aux_loss and aux_free load balancing."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from evoca.stages.l4_arch.blocks.attention import _try_get_triton_op
from evoca.stages.l4_arch.spec import MlpSpec


class SwiGLUMLP(nn.Module):
    """Standard SwiGLU feed-forward block with optional Triton SwiGLU activation hook."""

    def __init__(self, d_model: int, d_ff: int, use_triton: bool = False) -> None:
        super().__init__()
        self.use_triton = use_triton
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.use_triton and x.is_cuda:
            kernel = _try_get_triton_op("swiglu")
            hidden = kernel(gate, up) if kernel is not None else F.silu(gate) * up
        else:
            hidden = F.silu(gate) * up
        out = cast(torch.Tensor, self.down_proj(hidden))
        return out, x.new_zeros((), dtype=torch.float32)


class SparseMoE(nn.Module):
    """Sparse Mixture-of-Experts with optional shared experts and aux_loss / aux_free balancing."""

    def __init__(self, d_model: int, spec: MlpSpec, use_triton: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.moe_spec = spec.moe
        self.n_experts = spec.moe.n_experts
        self.top_k = spec.moe.top_k
        self.n_shared = spec.moe.n_shared
        self.balance = spec.moe.balance
        self.aux_coeff = spec.moe.aux_coeff
        self.bias_lr = spec.moe.bias_lr

        # Scale per-expert d_ff so MoE stays parameter-efficient when n_experts > 2.
        expert_d_ff = max(64, spec.d_ff // max(1, self.top_k))
        self.expert_d_ff = expert_d_ff
        self.router = nn.Linear(d_model, self.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUMLP(d_model, expert_d_ff, use_triton=use_triton) for _ in range(self.n_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [SwiGLUMLP(d_model, expert_d_ff, use_triton=use_triton) for _ in range(self.n_shared)]
        )
        # Dynamic expert bias used by DeepSeek-style aux-loss-free balancing.
        self.register_buffer("expert_bias", torch.zeros(self.n_experts, dtype=torch.float32))

    def active_param_count(self) -> int:
        """Compute active parameter count per token (router + shared + top_k routed experts)."""
        router_params = sum(p.numel() for p in self.router.parameters())
        shared_params = sum(p.numel() for p in self.shared_experts.parameters())
        per_expert = sum(p.numel() for p in self.experts[0].parameters()) if self.experts else 0
        return router_params + shared_params + per_expert * self.top_k

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        flat = x.reshape(-1, d_model)  # (N, D)
        n_tokens = flat.shape[0]

        logits = self.router(flat).float()  # (N, E)
        probs = F.softmax(logits, dim=-1)

        if self.balance == "aux_free":
            selection_scores = probs + cast(torch.Tensor, self.expert_bias).unsqueeze(0)
            _, topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1)
            topk_weights = torch.gather(probs, dim=-1, index=topk_idx)
        else:
            topk_weights, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)

        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)
        topk_weights = topk_weights.to(flat.dtype)

        # Compute routed expert outputs token-wise without cross-token leakage.
        out = torch.zeros_like(flat)
        expert_counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)

        for e_idx, expert in enumerate(self.experts):
            mask = topk_idx == e_idx  # (N, K)
            token_indices, slot_indices = torch.nonzero(mask, as_tuple=True)
            if token_indices.numel() == 0:
                continue
            expert_counts[e_idx] = float(token_indices.numel())
            expert_in = flat.index_select(0, token_indices)
            expert_out, _ = expert(expert_in)
            weights = topk_weights[token_indices, slot_indices].unsqueeze(-1)
            out.index_add_(0, token_indices, expert_out * weights)

        # Add shared experts if configured.
        for shared in self.shared_experts:
            s_out, _ = shared(flat)
            out = out + s_out

        # Compute load-balancing loss or update aux-free bias.
        aux_loss = x.new_zeros((), dtype=torch.float32)
        if self.balance == "aux_loss":
            frac = expert_counts / max(1.0, float(n_tokens * self.top_k))
            mean_prob = probs.mean(dim=0)
            aux_loss = self.aux_coeff * float(self.n_experts) * torch.sum(frac * mean_prob)
        elif self.balance == "aux_free" and self.training:
            with torch.no_grad():
                target = float(n_tokens * self.top_k) / float(self.n_experts)
                load_err = target - expert_counts
                bias_buf = cast(torch.Tensor, self.expert_bias)
                bias_buf.add_(self.bias_lr * torch.sign(load_err))
                bias_buf.clamp_(-1.0, 1.0)

        return out.view(bsz, seq_len, d_model), aux_loss
