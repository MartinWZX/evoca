"""Runtime registry loading verified AST-checked Triton kernels for L4/L5 reuse."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from evoca.core.sandbox import check_ast_safety
from evoca.paths import project_root, safe_join

KernelFn = Callable[..., torch.Tensor]
_REGISTRY: dict[str, KernelFn] = {}


def register_kernel(op_name: str, fn: KernelFn) -> None:
    """Register a validated kernel function in memory."""
    _REGISTRY[op_name] = fn


def load_kernel_from_file(op_name: str, path: str | Path) -> KernelFn:
    """AST-check and dynamically import run_kernel from a workspace-contained kernel file."""
    target = safe_join(project_root(), path) if not Path(path).is_absolute() else Path(path)
    if not target.resolve().is_relative_to(project_root().resolve()):
        raise ValueError(f"Kernel path escapes project root: {target}")
    code = target.read_text(encoding="utf-8")
    check_ast_safety(code)

    spec = importlib.util.spec_from_file_location(f"evoca_triton_{op_name}_{target.stem}", target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load kernel module from {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn: Any = getattr(module, "run_kernel", None)
    if not callable(fn):
        raise TypeError(f"Kernel file {target} does not expose callable run_kernel")
    _REGISTRY[op_name] = fn
    return fn  # type: ignore[no-any-return]


def get_kernel(
    op_name: str,
    kernels_dir: str | Path = "artifacts/l5/kernels",
) -> KernelFn | None:
    """Return a registered Triton kernel, lazily loading from artifacts/l5/kernels/<op>.py."""
    if op_name in _REGISTRY:
        return _REGISTRY[op_name]
    kdir = (
        safe_join(project_root(), kernels_dir)
        if not Path(kernels_dir).is_absolute()
        else Path(kernels_dir)
    )
    candidate_file = kdir / f"{op_name}.py"
    if candidate_file.is_file():
        return load_kernel_from_file(op_name, candidate_file)
    return None


def list_registered_kernels() -> list[str]:
    return sorted(_REGISTRY.keys())


def clear_registry() -> None:
    _REGISTRY.clear()
