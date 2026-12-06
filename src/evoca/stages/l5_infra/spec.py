"""Declarative serving infrastructure specification for EVOCA L5."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from evoca.local.server import ServingSpec
from evoca.paths import project_root, safe_join

EngineKind = Literal["vllm", "sglang"]
QuantKind = Literal["none", "fp8", "bitsandbytes"]
KvDtypeKind = Literal["auto", "bfloat16", "float16", "fp8", "fp8_e4m3", "fp8_e5m2"]


class InfraSpec(BaseModel):
    """Tunable local LLM/VLM serving configuration under 16 GB VRAM constraint."""

    engine: EngineKind = "vllm"
    quantization: QuantKind = "none"
    kv_cache_dtype: KvDtypeKind = "auto"
    max_model_len: int = Field(default=8192, ge=2048, le=16384)
    max_num_seqs: int = Field(default=16, ge=1, le=128)
    max_num_batched_tokens: int = Field(default=4096, ge=256, le=16384)
    gpu_memory_utilization: float = Field(default=0.80, ge=0.50, le=0.90)
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    enforce_eager: bool = False
    speculative: dict[str, Any] | None = None
    mm_max_pixels: int | None = Field(default=None, ge=100352, le=1605632)

    @model_validator(mode="after")
    def _enforce_hardware_guards(self) -> InfraSpec:
        # Hard guard: keep VRAM utilization <= 0.85 on single 16 GB WSL2 desktop GPU.
        if self.gpu_memory_utilization > 0.85:
            self.gpu_memory_utilization = 0.85
        # vLLM requires max_num_batched_tokens >= max_num_seqs.
        if self.max_num_batched_tokens < max(256, self.max_num_seqs):
            self.max_num_batched_tokens = max(512, self.max_num_seqs)
        # When chunked prefill is disabled, vLLM requires max_num_batched_tokens >= max_model_len
        # OR vLLM V1 handles it cleanly; clamp to at least 1024 to avoid scheduling errors.
        if not self.enable_chunked_prefill and self.max_num_batched_tokens < self.max_model_len:
            self.max_num_batched_tokens = self.max_model_len
        return self

    def to_serving_spec(
        self,
        model_path: str = "models/Qwen3-VL-4B-Instruct",
        served_model_name: str = "evoca-local",
        port: int = 8000,
    ) -> ServingSpec:
        """Convert InfraSpec into a launchable ServingSpec."""
        return ServingSpec(
            engine=self.engine,
            model_path=model_path,
            served_model_name=served_model_name,
            host="127.0.0.1",
            port=port,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            quantization=self.quantization,
            kv_cache_dtype=self.kv_cache_dtype,
            max_num_seqs=self.max_num_seqs,
            max_num_batched_tokens=self.max_num_batched_tokens,
            enable_prefix_caching=self.enable_prefix_caching,
            enable_chunked_prefill=self.enable_chunked_prefill,
            enforce_eager=self.enforce_eager,
            speculative=self.speculative,
            mm_max_pixels=self.mm_max_pixels,
            startup_timeout_seconds=360,
        )

    def to_yaml(self, path: str | Path) -> Path:
        target = safe_join(project_root(), path) if not Path(path).is_absolute() else Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_yaml(cls, path: str | Path) -> InfraSpec:
        target = safe_join(project_root(), path) if not Path(path).is_absolute() else Path(path)
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
