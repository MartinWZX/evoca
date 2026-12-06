"""Managed server lifecycle wrapper for benchmarking L5 InfraSpec candidates."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from evoca.core.gpu import GpuLease
from evoca.local.server import ServerManager
from evoca.stages.l5_infra.loadgen import run_loadgen_and_quality_probe
from evoca.stages.l5_infra.spec import InfraSpec

logger = logging.getLogger(__name__)


def _failure_report(spec: InfraSpec, error: str) -> dict[str, Any]:
    return {
        "launch_failed": True,
        "error": error[:500],
        "engine": spec.engine,
        "throughput_c1": 0.0,
        "throughput_c4": 0.0,
        "throughput_c8": 0.0,
        "p50_c8_s": 999.0,
        "p95_c8_s": 999.0,
        "ttft_p50_ms": 999000.0,
        "tpot_ms": 999.0,
        "error_rate": 1.0,
        "vram_mb": 0,
        "quality_acc": 0.0,
        "dev_per_suite": {},
        "dev_per_task": {},
        "holdout_quality_acc": 0.0,
        "holdout_per_suite": {},
        "holdout_per_task": {},
    }


def benchmark_infra_candidate(
    spec: InfraSpec,
    candidate_id: str,
    model_path: str = "models/Qwen3-VL-4B-Instruct",
    port: int = 8000,
    dev_per_suite: int = 10,
    holdout_per_suite: int = 5,
) -> dict[str, Any]:
    """Start local inference server for spec under GpuLease, run loadgen + quality probe, then stop."""
    serving_spec = spec.to_serving_spec(model_path=model_path, port=port)
    mgr = ServerManager(serving_spec)

    with GpuLease(owner=f"l5:{candidate_id}", timeout_seconds=120.0):
        mgr.stop()
        try:
            launched = mgr.start(log_name=f"l5_{candidate_id}.log", try_fallbacks=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("L5 server launch failed for %s: %s", candidate_id, exc)
            mgr.stop()
            return _failure_report(spec, f"Server launch failed: {exc}")

        try:
            report = asyncio.run(
                run_loadgen_and_quality_probe(
                    base_url=mgr.base_url,
                    model_name=launched.served_model_name,
                    candidate_id=candidate_id,
                    mm_max_pixels=spec.mm_max_pixels,
                    dev_per_suite=dev_per_suite,
                    holdout_per_suite=holdout_per_suite,
                )
            )
            report["engine"] = launched.engine
            return report
        except Exception as exc:  # noqa: BLE001
            logger.warning("L5 benchmark failed for %s: %s", candidate_id, exc)
            return _failure_report(spec, f"Benchmark failed: {exc}")
        finally:
            mgr.stop()
