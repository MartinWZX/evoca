"""Benchmark suite builders and manifest bootstrap helpers."""

from __future__ import annotations

from evoca.bench.suites.gsm8k import build_gsm8k
from evoca.bench.suites.mbpp import build_mbpp
from evoca.bench.suites.tool_tasks import build_tool_tasks
from evoca.bench.suites.vision_synth import build_vision_synth
from evoca.bench.tasks import ALL_SUITES, SuiteName, manifest_path


def build_all_suites(seed: int = 1234, include_hf: bool = True) -> dict[SuiteName, int]:
    counts: dict[SuiteName, int] = {}
    counts["vision_synth"] = len(build_vision_synth(seed=seed))
    counts["tool_tasks"] = len(build_tool_tasks(seed=seed))
    if include_hf:
        counts["gsm8k"] = len(build_gsm8k(seed=seed))
        counts["mbpp"] = len(build_mbpp(seed=seed))
    return counts


def ensure_suites_built(seed: int = 1234, include_hf: bool = True) -> None:
    missing = [s for s in ALL_SUITES if not manifest_path(s).exists()]
    if not missing:
        return
    if "vision_synth" in missing:
        build_vision_synth(seed=seed)
    if "tool_tasks" in missing:
        build_tool_tasks(seed=seed)
    if include_hf:
        if "gsm8k" in missing:
            build_gsm8k(seed=seed)
        if "mbpp" in missing:
            build_mbpp(seed=seed)
