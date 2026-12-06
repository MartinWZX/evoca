"""Async SSE streaming load generator and quality probe for EVOCA L5 serving evaluation."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess  # nosec B404
import time
from collections import defaultdict
from typing import Any

import httpx

from evoca.bench.runner import BenchmarkRunner, make_direct_solver
from evoca.bench.tasks import Task, load_split
from evoca.local.client import LocalLLM, build_multimodal_user_message


def query_gpu_vram_mb() -> int:
    """Query current GPU memory usage in MiB via nvidia-smi (0 if unavailable)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return 0
    try:
        proc = subprocess.run(  # nosec B603
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            first = proc.stdout.strip().splitlines()[0].strip()
            return int(float(first))
    except Exception:  # noqa: BLE001
        return 0
    return 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, int(math.ceil(idx)))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def sample_balanced_tasks(split: str, per_suite: int) -> list[Task]:
    """Sample a deterministic balanced subset across all four benchmark suites."""
    all_tasks = load_split(split)  # type: ignore[arg-type]
    by_suite: dict[str, list[Task]] = defaultdict(list)
    for t in all_tasks:
        by_suite[t.suite].append(t)
    selected: list[Task] = []
    for suite in sorted(by_suite.keys()):
        selected.extend(by_suite[suite][:per_suite])
    return selected


def build_loadgen_payloads(
    tasks: list[Task],
    model_name: str,
    max_tokens: int = 96,
    max_pixels: int | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI streaming chat completion payloads with shared system prefix."""
    system_prompt = (
        "You are EVOCA's local multimodal reasoning engine. "
        "Solve the task accurately, concisely, and end with Final answer: <value>."
    )
    payloads: list[dict[str, Any]] = []
    for t in tasks:
        user_msg = build_multimodal_user_message(t.prompt, t.image_paths, max_pixels=max_pixels)
        payloads.append(
            {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    user_msg,
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
    return payloads


async def _stream_single_request(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    start = time.monotonic()
    first_token_t: float | None = None
    chunk_count = 0
    completion_tokens = 0
    try:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    completion_tokens = int(usage["completion_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") or delta.get("reasoning_content")
                    if content:
                        if first_token_t is None:
                            first_token_t = time.monotonic()
                        chunk_count += 1
        end = time.monotonic()
        tokens = completion_tokens if completion_tokens > 0 else max(1, chunk_count)
        ttft = (first_token_t - start) if first_token_t is not None else (end - start)
        return {
            "ok": True,
            "ttft_s": ttft,
            "e2e_s": end - start,
            "completion_tokens": tokens,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "ttft_s": 0.0,
            "e2e_s": time.monotonic() - start,
            "completion_tokens": 0,
            "error": str(exc),
        }


async def _run_concurrency_level(
    client: httpx.AsyncClient,
    url: str,
    payloads: list[dict[str, Any]],
    concurrency: int,
    num_requests: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    selected = [payloads[i % len(payloads)] for i in range(num_requests)]

    async def _worker(p: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await _stream_single_request(client, url, p)

    wall_start = time.monotonic()
    rows = await asyncio.gather(*(_worker(p) for p in selected))
    wall_elapsed = max(1e-4, time.monotonic() - wall_start)

    ok_rows = [r for r in rows if r["ok"]]
    total_tokens = sum(int(r["completion_tokens"]) for r in ok_rows)
    ttfts = [float(r["ttft_s"]) for r in ok_rows]
    e2es = [float(r["e2e_s"]) for r in ok_rows]
    tpot_vals = [
        max(0.0, (float(r["e2e_s"]) - float(r["ttft_s"])) / max(1, int(r["completion_tokens"]) - 1))
        for r in ok_rows
        if int(r["completion_tokens"]) > 1
    ]
    return {
        "concurrency": concurrency,
        "requests": num_requests,
        "ok": len(ok_rows),
        "error_rate": round(1.0 - len(ok_rows) / max(1, num_requests), 4),
        "wall_elapsed_s": round(wall_elapsed, 3),
        "total_tokens": total_tokens,
        "throughput_tok_s": round(total_tokens / wall_elapsed, 2),
        "ttft_p50_ms": round(_percentile(ttfts, 50) * 1000.0, 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95) * 1000.0, 2),
        "p50_s": round(_percentile(e2es, 50), 4),
        "p95_s": round(_percentile(e2es, 95), 4),
        "tpot_ms": round((sum(tpot_vals) / len(tpot_vals) * 1000.0) if tpot_vals else 0.0, 2),
    }


async def run_loadgen_and_quality_probe(
    base_url: str,
    model_name: str,
    candidate_id: str,
    mm_max_pixels: int | None = None,
    dev_per_suite: int = 10,
    holdout_per_suite: int = 5,
    max_tokens_loadgen: int = 96,
) -> dict[str, Any]:
    """Run streaming C=1/4/8 loadgen + balanced multimodal quality probe against a running server."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    dev_tasks = sample_balanced_tasks("dev", per_suite=dev_per_suite)
    holdout_tasks = sample_balanced_tasks("holdout", per_suite=holdout_per_suite)

    # Use 16 diverse dev tasks (4 per suite, including vision_synth images) for streaming loadgen.
    load_tasks = sample_balanced_tasks("dev", per_suite=4)
    payloads = build_loadgen_payloads(
        load_tasks,
        model_name=model_name,
        max_tokens=max_tokens_loadgen,
        max_pixels=mm_max_pixels,
    )

    async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
        # 2 warmup requests to prime kernels / prefix cache / CUDA graphs.
        for p in payloads[:2]:
            await _stream_single_request(client, url, p)

        c1 = await _run_concurrency_level(client, url, payloads, concurrency=1, num_requests=4)
        c4 = await _run_concurrency_level(client, url, payloads, concurrency=4, num_requests=8)
        c8 = await _run_concurrency_level(client, url, payloads, concurrency=8, num_requests=16)

    vram_mb = query_gpu_vram_mb()

    # Quality probes (dev 40 tasks + holdout 20 tasks) to protect accuracy under ConstrainedGate.
    llm = LocalLLM(base_url=f"{base_url.rstrip('/')}/v1", model=model_name, timeout_seconds=120.0)
    solver = make_direct_solver(llm, temperature=0.0, max_tokens=512)
    runner = BenchmarkRunner(concurrency=8)

    dev_eval = await runner.evaluate_tasks(
        candidate_id=candidate_id,
        split="dev",
        tasks=dev_tasks,
        solver=solver,
        eval_tag=f"l5_{candidate_id}_dev",
    )
    holdout_eval = await runner.evaluate_tasks(
        candidate_id=candidate_id,
        split="holdout",
        tasks=holdout_tasks,
        solver=solver,
        eval_tag=f"l5_{candidate_id}_holdout",
    )

    return {
        "launch_failed": False,
        "c1": c1,
        "c4": c4,
        "c8": c8,
        "throughput_c1": c1["throughput_tok_s"],
        "throughput_c4": c4["throughput_tok_s"],
        "throughput_c8": c8["throughput_tok_s"],
        "p50_c8_s": c8["p50_s"],
        "p95_c8_s": c8["p95_s"],
        "ttft_p50_ms": c8["ttft_p50_ms"],
        "tpot_ms": c8["tpot_ms"],
        "error_rate": c8["error_rate"],
        "vram_mb": vram_mb,
        "quality_acc": round(dev_eval.mean, 4),
        "dev_per_suite": dev_eval.metrics.get("per_suite", {}),
        "dev_per_task": dev_eval.per_task,
        "holdout_quality_acc": round(holdout_eval.mean, 4),
        "holdout_per_suite": holdout_eval.metrics.get("per_suite", {}),
        "holdout_per_task": holdout_eval.per_task,
    }
