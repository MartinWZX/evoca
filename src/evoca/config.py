"""Configuration models and YAML loaders for EVOCA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from evoca.paths import project_root, safe_join


class PathsConfig(BaseModel):
    db_path: str = "runs/evoca.db"
    artifacts_dir: str = "artifacts"
    runs_dir: str = "runs"
    models_dir: str = "models"
    teacher_ws_dir: str = "runs/teacher_ws"


class EvolutionConfig(BaseModel):
    minibatch_size: int = 8
    gate_min_delta: float = 0.01
    gate_bootstrap_samples: int = 1000
    gate_bootstrap_prob: float = 0.90
    gate_max_holdout_regression: float = 0.02


class L3WeightsConfig(BaseModel):
    k_samples: int = 4
    sample_temperature: float = 0.8
    lora_r: int = 16
    lora_alpha: int = 32
    seq_len: int = 2048
    batch_size: int = 1
    grad_accum: int = 8
    learning_rate: float = 1.0e-4
    epochs: int = 1
    max_pixels: int = 200704
    replay_ratio: float = 0.20


class L4ArchConfig(BaseModel):
    budget_seconds: int = 300
    smoke_budget_seconds: int = 15
    vocab_size: int = 8192
    max_params: int = 25_000_000


class L5InfraConfig(BaseModel):
    concurrencies: list[int] = Field(default_factory=lambda: [1, 4, 8])
    probe_tasks: int = 60
    min_throughput_gain: float = 0.05
    max_p95_ratio: float = 1.50
    max_quality_drop: float = 0.02


class DashboardConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class EvocaConfig(BaseModel):
    project_name: str = "evoca"
    default_model: str = "Qwen/Qwen3-VL-4B-Instruct"
    smoke_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    l4_graft_model: str = "Qwen/Qwen3-0.6B"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    l3_weights: L3WeightsConfig = Field(default_factory=L3WeightsConfig)
    l4_arch: L4ArchConfig = Field(default_factory=L4ArchConfig)
    l5_infra: L5InfraConfig = Field(default_factory=L5InfraConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)


class BudgetConfig(BaseModel):
    max_calls: int = 30
    max_tokens: int = 1_500_000


class RoleRoutingConfig(BaseModel):
    primary: str
    fallbacks: list[str] = Field(default_factory=list)


class TeacherBackendConfig(BaseModel):
    type: str
    preset: str | None = None
    command: str | None = None
    model: str = ""
    timeout_seconds: int = 120
    sandbox: bool = True
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    extra: dict[str, Any] = Field(default_factory=dict)


class TeachersConfig(BaseModel):
    default_budget: BudgetConfig = Field(default_factory=BudgetConfig)
    roles: dict[str, RoleRoutingConfig] = Field(default_factory=dict)
    backends: dict[str, TeacherBackendConfig] = Field(default_factory=dict)


def load_yaml(path: Path | str) -> dict[str, Any]:
    resolved = safe_join(project_root(), path)
    if not resolved.exists():
        return {}
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_evoca_config(path: str = "configs/evoca.yaml") -> EvocaConfig:
    return EvocaConfig.model_validate(load_yaml(path))


def load_teachers_config(path: str = "configs/teachers.yaml") -> TeachersConfig:
    return TeachersConfig.model_validate(load_yaml(path))
