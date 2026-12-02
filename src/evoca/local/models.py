"""Local model registry and Hugging Face download with hf-mirror fallback."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from evoca.logging import get_logger
from evoca.paths import project_root, safe_join

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    local_name: str
    modality: str
    notes: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "Qwen3-VL-4B-Instruct": ModelSpec(
        repo_id="Qwen/Qwen3-VL-4B-Instruct",
        local_name="Qwen3-VL-4B-Instruct",
        modality="multimodal",
        notes="主力本地图文多模态模型（BF16 ~8.9GB，支持 vLLM LoRA 与 QLoRA 微调）",
    ),
    "Qwen3-VL-2B-Instruct": ModelSpec(
        repo_id="Qwen/Qwen3-VL-2B-Instruct",
        local_name="Qwen3-VL-2B-Instruct",
        modality="multimodal",
        notes="快速迭代与 CI/冒烟图文多模态模型",
    ),
    "Qwen3-0.6B": ModelSpec(
        repo_id="Qwen/Qwen3-0.6B",
        local_name="Qwen3-0.6B",
        modality="text",
        notes="L4 MoE Graft 扩展实验目标模型",
    ),
}


def resolve_model_dir(name_or_repo: str) -> Path:
    spec = MODEL_REGISTRY.get(name_or_repo)
    if spec is None:
        for item in MODEL_REGISTRY.values():
            if item.repo_id == name_or_repo:
                spec = item
                break
    folder = spec.local_name if spec else name_or_repo.split("/")[-1]
    return safe_join(project_root(), "models", folder)


def _is_model_complete(dest: Path) -> bool:
    """Verify config.json and all safetensors weight shards exist under dest."""
    if not (dest / "config.json").is_file():
        return False
    index_path = dest / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        shards = {str(v) for v in weight_map.values()}
        return all((dest / shard).is_file() for shard in shards)
    return (dest / "model.safetensors").is_file()


def download_model(name_or_repo: str, force: bool = False, revision: str = "main") -> Path:
    """Download a Hugging Face model repo into project-local models/<name>/ with mirror fallback."""
    spec = MODEL_REGISTRY.get(name_or_repo)
    repo_id = spec.repo_id if spec else name_or_repo
    if spec is None:
        for item in MODEL_REGISTRY.values():
            if item.repo_id == name_or_repo:
                repo_id = item.repo_id
                break

    dest = resolve_model_dir(name_or_repo)
    if dest.exists() and not force and _is_model_complete(dest):
        logger.info("Model %s already present at %s", repo_id, dest)
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    try:
        logger.info("Downloading %s -> %s", repo_id, dest)
        snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(dest))
        return dest
    except Exception as exc:  # noqa: BLE001
        logger.warning("Primary HF download failed (%s); retrying via hf-mirror.com", exc)
        old_ep = os.environ.get("HF_ENDPOINT")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        try:
            snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(dest))
            return dest
        finally:
            if old_ep is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = old_ep
