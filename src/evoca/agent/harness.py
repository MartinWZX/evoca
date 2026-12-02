"""HarnessSpec defining agent execution mode, tools, reflection, and self-consistency."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from evoca.paths import project_root, safe_join


class HarnessSpec(BaseModel):
    mode: Literal["direct", "react", "plan_then_act"] = "direct"
    max_steps: int = 4
    tools: list[str] = Field(default_factory=list)
    self_consistency_n: int = 1
    reflection: bool = False
    verifier: Literal["none", "self_check"] = "none"
    answer_extraction: Literal["final_answer_regex", "json"] = "final_answer_regex"
    temperature: float = 0.0
    max_tokens: int = 512
    image_max_pixels: int = 200704

    def save_yaml(self, rel_path: str | Path = "artifacts/l2/champion.yaml") -> Path:
        dest = safe_join(project_root(), rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            yaml.safe_dump(self.model_dump(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return dest

    @classmethod
    def load_yaml(cls, rel_path: str | Path = "artifacts/l2/champion.yaml") -> HarnessSpec:
        dest = safe_join(project_root(), rel_path)
        if not dest.exists():
            return cls()
        data = yaml.safe_load(dest.read_text(encoding="utf-8"))
        return cls.model_validate(data or {})
