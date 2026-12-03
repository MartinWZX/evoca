"""Modular causal neural building blocks for EVOCA L4 architectures."""

from __future__ import annotations

from evoca.stages.l4_arch.blocks.attention import CausalAttention, RMSNorm, build_norm
from evoca.stages.l4_arch.blocks.deltanet import GatedDeltaNetBlock
from evoca.stages.l4_arch.blocks.mamba import MambaBlock
from evoca.stages.l4_arch.blocks.mlp_moe import SparseMoE, SwiGLUMLP

__all__ = [
    "CausalAttention",
    "GatedDeltaNetBlock",
    "MambaBlock",
    "RMSNorm",
    "SparseMoE",
    "SwiGLUMLP",
    "build_norm",
]
