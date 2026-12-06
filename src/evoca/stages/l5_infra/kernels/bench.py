"""Sandboxed Triton kernel correctness validation, do_bench benchmarking, and teacher evolution."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evoca.core.gpu import GpuLease
from evoca.core.sandbox import run_python
from evoca.paths import project_root, safe_join
from evoca.stages.l5_infra.kernels.reference import OP_SPECS
from evoca.stages.l5_infra.kernels.registry import load_kernel_from_file
from evoca.teachers.router import TeacherRouter, render_prompt

logger = logging.getLogger(__name__)


class KernelProposal(BaseModel):
    """Structured teacher proposal for a Triton GPU kernel."""

    op_name: str
    kernel_code: str
    rationale: str


def _build_bench_harness(op_name: str) -> str:
    if op_name not in OP_SPECS:
        raise ValueError(f"Unsupported kernel op_name: {op_name}")
    ref_code = OP_SPECS[op_name]["reference_code"]
    return f"""
import json
import torch
import triton
import triton.testing

{ref_code}

assert "run_kernel" in globals() and callable(run_kernel), "Missing run_kernel"
assert torch.cuda.is_available(), "CUDA required for Triton kernel benchmark"

shapes = [(2, 128, 256), (4, 512, 512), (8, 1024, 1024)]
dtypes = [torch.float16, torch.bfloat16]
max_err = 0.0

def _make_inputs(op_name, shape, dtype):
    b, s, d = shape
    torch.manual_seed(0)
    if op_name == "rmsnorm":
        x = torch.randn(b, s, d, device="cuda", dtype=dtype)
        w = torch.randn(d, device="cuda", dtype=dtype)
        return (x, w, 1e-6)
    if op_name == "swiglu":
        g = torch.randn(b, s, d, device="cuda", dtype=dtype)
        u = torch.randn(b, s, d, device="cuda", dtype=dtype)
        return (g, u)
    if op_name == "rope":
        x = torch.randn(b, s, d, device="cuda", dtype=dtype)
        angles = torch.randn(1, s, d, device="cuda", dtype=dtype)
        return (x, torch.cos(angles), torch.sin(angles))
    if op_name == "fused_add_rmsnorm":
        x = torch.randn(b, s, d, device="cuda", dtype=dtype)
        res = torch.randn(b, s, d, device="cuda", dtype=dtype)
        w = torch.randn(d, device="cuda", dtype=dtype)
        return (x, res, w, 1e-6)
    raise ValueError(op_name)

ref_fn = globals()["ref_{op_name}"]

for dtype in dtypes:
    for shape in shapes:
        args = _make_inputs("{op_name}", shape, dtype)
        ref_out = ref_fn(*args)
        tri_out = run_kernel(*args)
        assert tri_out.shape == ref_out.shape, f"Shape mismatch: {{tri_out.shape}} != {{ref_out.shape}}"
        assert tri_out.dtype == ref_out.dtype, f"Dtype mismatch: {{tri_out.dtype}} != {{ref_out.dtype}}"
        assert torch.isfinite(tri_out).all(), f"Non-finite output for {{shape}} {{dtype}}"
        diff = (tri_out.float() - ref_out.float()).abs().max().item()
        max_err = max(max_err, diff)
        assert torch.allclose(tri_out, ref_out, atol=1e-2, rtol=1e-2), (
            f"Accuracy mismatch on {{shape}} {{dtype}}: max_abs_err={{diff:.5f}}"
        )

bench_args = _make_inputs("{op_name}", (8, 1024, 1024), torch.bfloat16)
torch.cuda.synchronize()
ref_ms = float(triton.testing.do_bench(lambda: ref_fn(*bench_args), warmup=25, rep=100))
tri_ms = float(triton.testing.do_bench(lambda: run_kernel(*bench_args), warmup=25, rep=100))
speedup = ref_ms / max(tri_ms, 1e-9)
print("KERNEL_BENCH_JSON:" + json.dumps({{
    "op_name": "{op_name}",
    "max_abs_err": round(max_err, 6),
    "ref_ms": round(ref_ms, 5),
    "triton_ms": round(tri_ms, 5),
    "speedup": round(speedup, 4),
}}))
"""


def validate_and_bench_kernel(
    op_name: str,
    kernel_code: str,
    timeout: int = 60,
    use_gpu_lease: bool = True,
) -> dict[str, Any]:
    """Validate Triton kernel AST safety, fp16/bf16 allclose correctness, and do_bench speedup."""
    if op_name not in OP_SPECS:
        return {"ok": False, "error": f"Unsupported op_name: {op_name}", "speedup": 0.0}
    if "@triton.jit" not in kernel_code:
        return {
            "ok": False,
            "error": "Kernel code must define a @triton.jit kernel",
            "speedup": 0.0,
        }

    harness = _build_bench_harness(op_name)

    def _exec() -> dict[str, Any]:
        res = run_python(code=kernel_code, tests=harness, timeout=timeout, mem_mb=None)
        if not res.ok:
            err = res.violation or res.stderr.strip() or res.stdout.strip() or f"rc={res.exit_code}"
            return {"ok": False, "error": err[-600:], "speedup": 0.0}
        for line in res.stdout.splitlines():
            if line.startswith("KERNEL_BENCH_JSON:"):
                payload: dict[str, Any] = json.loads(line[len("KERNEL_BENCH_JSON:") :])
                payload["ok"] = True
                return payload
        return {"ok": False, "error": "Missing KERNEL_BENCH_JSON output", "speedup": 0.0}

    if use_gpu_lease:
        with GpuLease(owner=f"l5_kernel:{op_name}", timeout_seconds=60.0):
            return _exec()
    return _exec()


async def evolve_triton_kernels(
    router: TeacherRouter,
    ops: tuple[str, ...] = ("rmsnorm", "swiglu"),
    iterations: int = 2,
    artifacts_dir: str | Path = "artifacts/l5/kernels",
    fake_mode: bool = False,
) -> dict[str, Any]:
    """Use external teacher to synthesize, validate, and benchmark Triton GPU kernels."""
    out_dir = (
        safe_join(project_root(), artifacts_dir)
        if not Path(artifacts_dir).is_absolute()
        else Path(artifacts_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for op_name in ops:
        if op_name not in OP_SPECS:
            continue
        history: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None
        best_code: str | None = None

        for it in range(1, iterations + 1):
            prompt = render_prompt(
                "kernel_propose.j2",
                op_name=op_name,
                expected_signature=OP_SPECS[op_name]["signature"],
                reference_code=OP_SPECS[op_name]["reference_code"],
                bench_history=json.dumps(history, ensure_ascii=False, indent=2)
                if history
                else "暂无历史记录",
            )
            try:
                proposal, reply = await router.complete_structured(
                    prompt,
                    schema=KernelProposal,
                    role="proposer",
                )
            except Exception as exc:  # noqa: BLE001
                history.append({"iteration": it, "ok": False, "error": f"teacher_error: {exc}"})
                continue

            if fake_mode:
                bench = {
                    "ok": True,
                    "op_name": op_name,
                    "max_abs_err": 0.0005,
                    "ref_ms": 0.25,
                    "triton_ms": 0.14,
                    "speedup": 1.7857,
                    "fake": True,
                }
            else:
                bench = validate_and_bench_kernel(op_name, proposal.kernel_code, timeout=90)

            entry = {
                "iteration": it,
                "teacher": reply.model,
                "rationale": proposal.rationale,
                **bench,
            }
            history.append(entry)
            if bench.get("ok") and (
                best is None
                or float(str(bench.get("speedup", 0.0))) > float(str(best.get("speedup", 0.0)))
            ):
                best = entry
                best_code = proposal.kernel_code

        promoted = False
        if (
            best is not None
            and best_code is not None
            and float(str(best.get("speedup", 0.0))) > 1.0
        ):
            kernel_path = out_dir / f"{op_name}.py"
            kernel_path.write_text(best_code, encoding="utf-8")
            if not fake_mode:
                try:
                    load_kernel_from_file(op_name, kernel_path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to load promoted kernel %s: %s", op_name, exc)
            promoted = True

        summary[op_name] = {
            "promoted": promoted,
            "best": best,
            "history": history,
        }

    (out_dir / "bench_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
