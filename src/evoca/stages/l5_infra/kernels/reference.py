"""PyTorch reference implementations and signatures for EVOCA L5 Triton kernel evolution."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms).to(orig_dtype) * weight


def ref_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def ref_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos.float() + rot.float() * sin.float()).to(x.dtype)


def ref_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_dtype = x.dtype
    h = x.float() + residual.float()
    inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (h * inv_rms).to(orig_dtype) * weight


OP_SPECS: dict[str, dict[str, str]] = {
    "rmsnorm": {
        "signature": "def run_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:",
        "reference_code": (
            "def ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:\n"
            "    orig_dtype = x.dtype\n"
            "    x_f = x.float()\n"
            "    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)\n"
            "    return (x_f * inv_rms).to(orig_dtype) * weight\n"
        ),
    },
    "swiglu": {
        "signature": "def run_kernel(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:",
        "reference_code": (
            "def ref_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:\n"
            "    return (torch.nn.functional.silu(gate.float()) * up.float()).to(gate.dtype)\n"
        ),
    },
    "rope": {
        "signature": "def run_kernel(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:",
        "reference_code": (
            "def ref_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:\n"
            "    half = x.shape[-1] // 2\n"
            "    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)\n"
            "    return (x.float() * cos.float() + rot.float() * sin.float()).to(x.dtype)\n"
        ),
    },
    "fused_add_rmsnorm": {
        "signature": "def run_kernel(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:",
        "reference_code": (
            "def ref_fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:\n"
            "    orig_dtype = x.dtype\n"
            "    h = x.float() + residual.float()\n"
            "    inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)\n"
            "    return (h * inv_rms).to(orig_dtype) * weight\n"
        ),
    },
}
