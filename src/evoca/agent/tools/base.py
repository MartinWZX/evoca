"""Base Tool abstraction, sandboxed plugin wrapper, and ToolRegistry."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from evoca.core.sandbox import run_python
from evoca.paths import project_root, safe_join


class ToolResult(BaseModel):
    output: str
    image_paths: list[str] = Field(default_factory=list)
    ok: bool = True


class Tool(ABC):
    name: str
    description: str
    parameters_schema: dict[str, Any]

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }

    @abstractmethod
    def execute(self, args: dict[str, Any], context: dict[str, Any] | None = None) -> ToolResult:
        """Execute the tool with parsed JSON arguments."""


class SandboxPluginTool(Tool):
    """Executes a teacher-generated Python tool plugin strictly inside core.sandbox."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters_schema: dict[str, Any],
        code_path: Path,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters_schema = parameters_schema
        self.code_path = safe_join(project_root(), code_path)

    def execute(self, args: dict[str, Any], context: dict[str, Any] | None = None) -> ToolResult:
        code = self.code_path.read_text(encoding="utf-8")
        runner = (
            "import json\n"
            f"_args = json.loads({json.dumps(json.dumps(args, ensure_ascii=False))})\n"
            "res = run(**_args)\n"
            "print(res)\n"
        )
        sb = run_python(code, tests=runner, timeout=8, mem_mb=512)
        if sb.ok:
            return ToolResult(output=sb.stdout.strip(), ok=True)
        return ToolResult(output=f"Tool error: {sb.violation or sb.stderr[:300]}", ok=False)


class ToolRegistry:
    """Registry managing built-in tools and dynamically validated L2 plugin tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def openai_schemas(self, enabled_names: list[str]) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for n in enabled_names:
            t = self._tools.get(n)
            if t is not None:
                schemas.append(t.openai_schema())
        return schemas

    def load_plugins_from_dir(self, rel_dir: str = "artifacts/l2/tools") -> list[str]:
        plugins_dir = safe_join(project_root(), rel_dir)
        loaded: list[str] = []
        if not plugins_dir.exists():
            return loaded
        for meta_file in sorted(plugins_dir.glob("*.meta.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                name = str(meta["name"])
                code_file = safe_join(plugins_dir, f"{name}.py")
                if not code_file.is_file():
                    continue
                self.register(
                    SandboxPluginTool(
                        name=name,
                        description=str(meta.get("description", name)),
                        parameters_schema=dict(
                            meta.get("parameters_schema", {"type": "object", "properties": {}})
                        ),
                        code_path=code_file,
                    )
                )
                loaded.append(name)
            except Exception:  # noqa: BLE001
                continue
        return loaded
