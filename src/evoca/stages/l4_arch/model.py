"""EvocaArchLM: hybrid Transformer / MoE / Mamba / Gated DeltaNet / Custom causal LM."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from evoca.core.sandbox import check_ast_safety
from evoca.paths import project_root, safe_join
from evoca.stages.l4_arch.blocks import (
    CausalAttention,
    GatedDeltaNetBlock,
    MambaBlock,
    SparseMoE,
    SwiGLUMLP,
    build_norm,
)
from evoca.stages.l4_arch.spec import ArchSpec, LayerKind


def _load_custom_block_class(path_str: str) -> type[nn.Module]:
    """Load an AST-checked CustomBlock(nn.Module) from a workspace-contained file."""
    path = (
        safe_join(project_root(), path_str) if not Path(path_str).is_absolute() else Path(path_str)
    )
    if not path.resolve().is_relative_to(project_root().resolve()):
        raise ValueError(f"Custom block path outside project root: {path}")
    code = path.read_text(encoding="utf-8")
    check_ast_safety(code)

    spec = importlib.util.spec_from_file_location(f"evoca_custom_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load custom block module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, "CustomBlock", None)
    if cls is None or not isinstance(cls, type) or not issubclass(cls, nn.Module):
        raise TypeError("Custom block file must define class CustomBlock(nn.Module)")
    return cls


class HybridLayer(nn.Module):
    """Single pre-norm residual layer pairing a token mixer with a dense or MoE MLP."""

    def __init__(
        self,
        spec: ArchSpec,
        layer_kind: LayerKind,
        use_triton_kernels: bool = False,
        custom_cls: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.layer_kind = layer_kind
        self.norm1 = build_norm(spec.norm, spec.d_model, use_triton=use_triton_kernels)
        self.norm2 = build_norm(spec.norm, spec.d_model, use_triton=use_triton_kernels)

        if layer_kind == "attn":
            self.mixer: nn.Module = CausalAttention(
                d_model=spec.d_model,
                spec=spec.attention,
                max_seq_len=spec.max_seq_len,
                dropout=spec.dropout,
                use_triton=use_triton_kernels,
            )
        elif layer_kind == "mamba":
            self.mixer = MambaBlock(d_model=spec.d_model, spec=spec.ssm)
        elif layer_kind == "deltanet":
            self.mixer = GatedDeltaNetBlock(
                d_model=spec.d_model,
                n_heads=spec.attention.n_heads,
                spec=spec.ssm,
            )
        elif layer_kind == "custom":
            if custom_cls is None:
                raise ValueError("layer_pattern uses 'custom' but no custom_block_path provided")
            self.mixer = custom_cls(spec.d_model)
        else:
            raise ValueError(f"Unsupported layer_kind: {layer_kind}")

        if spec.mlp.kind == "moe":
            self.mlp: SwiGLUMLP | SparseMoE = SparseMoE(
                d_model=spec.d_model,
                spec=spec.mlp,
                use_triton=use_triton_kernels,
            )
        else:
            self.mlp = SwiGLUMLP(
                d_model=spec.d_model,
                d_ff=spec.mlp.d_ff,
                use_triton=use_triton_kernels,
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + cast(torch.Tensor, self.mixer(self.norm1(x)))
        mlp_out, aux_loss = self.mlp(self.norm2(x))
        x = x + mlp_out
        return x, aux_loss


class EvocaArchLM(nn.Module):
    """Causal language model constructed from a declarative ArchSpec."""

    def __init__(
        self,
        spec: ArchSpec,
        use_triton_kernels: bool = False,
        enforce_max_params: bool = True,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.use_triton_kernels = use_triton_kernels

        custom_cls: type[nn.Module] | None = None
        if "custom" in spec.layer_pattern:
            if not spec.custom_block_path:
                raise ValueError("layer_pattern contains 'custom' without custom_block_path")
            custom_cls = _load_custom_block_class(spec.custom_block_path)

        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.layers = nn.ModuleList(
            [
                HybridLayer(
                    spec=spec,
                    layer_kind=kind,
                    use_triton_kernels=use_triton_kernels,
                    custom_cls=custom_cls,
                )
                for kind in spec.layer_pattern
            ]
        )
        self.final_norm = build_norm(spec.norm, spec.d_model, use_triton=use_triton_kernels)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        if spec.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

        counts = self.count_params()
        if enforce_max_params and counts["total_params"] > spec.max_params:
            raise ValueError(
                f"Architecture total_params={counts['total_params']:,} exceeds max_params={spec.max_params:,}"
            )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_params(self) -> dict[str, int]:
        """Return unique total_params and per-token active_params."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()

        inactive = 0
        for layer in self.layers:
            mlp = cast(HybridLayer, layer).mlp
            if isinstance(mlp, SparseMoE):
                all_moe = sum(p.numel() for p in mlp.parameters())
                inactive += max(0, all_moe - mlp.active_param_count())

        return {
            "total_params": total,
            "active_params": max(0, total - inactive),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        x = self.tok_emb(input_ids)
        total_aux = x.new_zeros((), dtype=torch.float32)

        for layer in self.layers:
            x, aux = cast(HybridLayer, layer)(x)
            total_aux = total_aux + aux

        x = cast(torch.Tensor, self.final_norm(x))
        logits = cast(torch.Tensor, self.lm_head(x))

        ce_loss: torch.Tensor | None = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
        return logits, ce_loss, total_aux
