"""Top-level pipeline orchestrator across L1-L5 (expanded as stages land)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StageStatus:
    stage: str
    implemented: bool
    description: str


def list_stage_statuses() -> list[StageStatus]:
    return [
        StageStatus("l1", False, "L1 外部智能提示词进化（待 M5 实现）"),
        StageStatus("l2", False, "L2 本地智能体 Harness 与工具进化（待 M6 实现）"),
        StageStatus("l3", False, "L3 Qwen3 本地模型权重 RSI / QLoRA（待 M7 实现）"),
        StageStatus("l4", False, "L4 模型基础架构自进化（待 M8 实现）"),
        StageStatus("l5", False, "L5 推理基础设施与 Triton 算子优化（待 M9 实现）"),
    ]
