"""PromptBundle schema and rendering/YAML persistence for L1 evolution."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from evoca.paths import project_root, safe_join


class FewShotExample(BaseModel):
    user: str
    assistant: str


class PromptBundle(BaseModel):
    system_prompt: str = "You are a helpful assistant."
    rules: list[str] = Field(default_factory=list)
    few_shot: list[FewShotExample] = Field(default_factory=list)
    output_format: str = ""

    def render_system_message(self) -> str:
        parts = [self.system_prompt.strip()]
        if self.rules:
            rules_block = "\n".join(f"- {r}" for r in self.rules)
            parts.append(f"Rules:\n{rules_block}")
        if self.output_format.strip():
            parts.append(f"Output Format:\n{self.output_format.strip()}")
        if self.few_shot:
            ex_lines: list[str] = ["Examples:"]
            for ex in self.few_shot:
                ex_lines.append(f"User: {ex.user}\nAssistant: {ex.assistant}")
            parts.append("\n".join(ex_lines))
        return "\n\n".join(p for p in parts if p)

    def save_yaml(self, rel_path: str | Path = "artifacts/l1/champion.yaml") -> Path:
        dest = safe_join(project_root(), rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            yaml.safe_dump(self.model_dump(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return dest

    @classmethod
    def load_yaml(cls, rel_path: str | Path = "artifacts/l1/champion.yaml") -> PromptBundle:
        dest = safe_join(project_root(), rel_path)
        if not dest.exists():
            return cls()
        data = yaml.safe_load(dest.read_text(encoding="utf-8"))
        return cls.model_validate(data or {})
