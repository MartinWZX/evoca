"""Path resolution and containment helpers ensuring all I/O stays inside project root."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the resolved EVOCA project root directory."""
    env_root = os.environ.get("EVOCA_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def safe_join(base: Path | str, *parts: str | Path) -> Path:
    """Join parts under base and verify the resolved path stays inside project_root() and base."""
    root = project_root()
    base_path = Path(base)
    if not base_path.is_absolute():
        base_path = root / base_path
    base_resolved = base_path.resolve()
    if not base_resolved.is_relative_to(root):
        raise ValueError(f"Base path escapes project root: {base_resolved}")

    candidate = base_resolved
    for part in parts:
        candidate = candidate / part
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base_resolved) or not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes allowed directory: {resolved}")
    return resolved


def ensure_project_dirs() -> dict[str, Path]:
    """Create and return standard project-local directories."""
    root = project_root()
    dirs = {
        "artifacts": safe_join(root, "artifacts"),
        "runs": safe_join(root, "runs"),
        "models": safe_join(root, "models"),
        "cache": safe_join(root, ".cache"),
        "tmp": safe_join(root, ".tmp"),
        "teacher_ws": safe_join(root, "runs", "teacher_ws"),
        "sandbox": safe_join(root, "runs", "sandbox"),
        "serve": safe_join(root, "runs", "serve"),
        "evals": safe_join(root, "runs", "evals"),
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs
