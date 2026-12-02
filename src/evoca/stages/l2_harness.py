"""L2 stage: External-teacher-driven HarnessSpec & sandboxed tool plugin evolution."""

from __future__ import annotations

import json
import re
import shutil
import subprocess  # nosec B404
import uuid
from typing import Any

from pydantic import BaseModel, Field

from evoca.agent.harness import HarnessSpec
from evoca.agent.loop import AgentLoop, build_default_registry
from evoca.agent.prompt import PromptBundle
from evoca.agent.tools.base import SandboxPluginTool
from evoca.bench.runner import BenchmarkRunner
from evoca.bench.tasks import SuiteName, Task
from evoca.core.gate import PairedBootstrapGate
from evoca.core.sandbox import check_ast_safety, run_python
from evoca.core.types import (
    Candidate,
    EvalResult,
    GateDecision,
    ProposalContext,
    SplitName,
    StageName,
)
from evoca.local.client import LocalLLM
from evoca.local.fake import FakeLocalLLM
from evoca.paths import project_root, safe_join
from evoca.teachers.router import TeacherRouter, render_prompt

_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,36}$")


class NewToolSpec(BaseModel):
    name: str
    description: str
    parameters_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    code: str
    test_code: str


class L2ProposalSchema(BaseModel):
    analysis: str
    spec: HarnessSpec
    new_tools: list[NewToolSpec] = Field(default_factory=list)
    rationale: str


def validate_and_register_tool(
    tool_spec: NewToolSpec,
    tools_dir_rel: str = "artifacts/l2/tools",
) -> SandboxPluginTool:
    """Validate teacher-generated tool via AST check, ruff lint, and sandbox unit tests."""
    if not _TOOL_NAME_RE.match(tool_spec.name):
        raise ValueError(f"Invalid tool name: {tool_spec.name!r}")

    # 1. Static AST safety check on both code and tests
    check_ast_safety(tool_spec.code)
    check_ast_safety(tool_spec.test_code)

    # 2. Ruff lint check in isolated temporary sandbox directory
    root = project_root()
    check_dir = safe_join(root, "runs", "sandbox", f"ruff_{uuid.uuid4().hex[:8]}")
    check_dir.mkdir(parents=True, exist_ok=True)
    try:
        tmp_py = check_dir / f"{tool_spec.name}.py"
        tmp_py.write_text(tool_spec.code, encoding="utf-8")
        ruff_exe = shutil.which("ruff")
        if ruff_exe:
            proc = subprocess.run(  # nosec B603
                [ruff_exe, "check", "--select", "E9,F63,F7,F82", str(tmp_py)],
                cwd=str(check_dir),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0:
                raise ValueError(
                    f"Ruff check failed for tool {tool_spec.name}: {proc.stdout or proc.stderr}"
                )
    finally:
        shutil.rmtree(check_dir, ignore_errors=True)

    # 3. Execute teacher unit tests inside sandbox
    sb = run_python(tool_spec.code, tests=tool_spec.test_code, timeout=10, mem_mb=512)
    if not sb.ok:
        raise ValueError(
            f"Sandbox test failed for tool {tool_spec.name}: {sb.violation or sb.stderr[:300]}"
        )

    # 4. Persist validated plugin code and metadata under artifacts/l2/tools/
    tools_dir = safe_join(root, tools_dir_rel)
    tools_dir.mkdir(parents=True, exist_ok=True)
    code_path = safe_join(tools_dir, f"{tool_spec.name}.py")
    meta_path = safe_join(tools_dir, f"{tool_spec.name}.meta.json")
    code_path.write_text(tool_spec.code, encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "name": tool_spec.name,
                "description": tool_spec.description,
                "parameters_schema": tool_spec.parameters_schema,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return SandboxPluginTool(
        name=tool_spec.name,
        description=tool_spec.description,
        parameters_schema=tool_spec.parameters_schema,
        code_path=code_path,
    )


class L2HarnessStage:
    """Evolves HarnessSpec and synthesizes sandbox-validated Python tool plugins."""

    name: StageName = "l2"

    def __init__(
        self,
        router: TeacherRouter,
        client: LocalLLM | FakeLocalLLM,
        prompt_bundle: PromptBundle | None = None,
        concurrency: int = 8,
        suites: list[SuiteName] | None = None,
        custom_splits: dict[SplitName, list[Task]] | None = None,
        gate: PairedBootstrapGate | None = None,
        champion_yaml_path: str = "artifacts/l2/champion.yaml",
        tools_dir_rel: str = "artifacts/l2/tools",
    ) -> None:
        self.router = router
        self.client = client
        self.prompt_bundle = prompt_bundle or PromptBundle.load_yaml("artifacts/l1/champion.yaml")
        self.registry = build_default_registry(load_plugins=True)
        self.agent = AgentLoop(client, registry=self.registry)
        self.runner = BenchmarkRunner(concurrency=concurrency)
        self.suites = suites
        self.custom_splits = custom_splits
        self.gate = gate or PairedBootstrapGate(
            min_delta=0.01,
            bootstrap_samples=1000,
            bootstrap_prob=0.90,
            max_holdout_regression=0.02,
        )
        self.champion_yaml_path = champion_yaml_path
        self.tools_dir_rel = tools_dir_rel

    def initial_candidate(self) -> Candidate:
        spec = HarnessSpec(mode="direct", tools=[], max_tokens=512)
        return Candidate(
            id="l2-baseline",
            stage="l2",
            parent_ids=[],
            payload={"spec": spec.model_dump(), "new_tools": []},
            created_by="baseline",
            rationale="L2 初始基线 Harness（direct 直出，未启用工具）",
        )

    async def propose(self, ctx: ProposalContext) -> list[Candidate]:
        parent = ctx.parents[0] if ctx.parents else ctx.champion
        parent_spec = parent.payload.get("spec", parent.payload)
        prompt = render_prompt(
            "l2_propose.j2",
            iteration=ctx.iteration,
            champion_score=round(ctx.champion_eval.mean, 4) if ctx.champion_eval else 0.0,
            parent_harness_json=json.dumps(parent_spec, ensure_ascii=False, indent=2),
            available_tools=self.registry.list_names(),
            failed_traces=ctx.failed_traces[:8],
            pareto_summary=json.dumps(ctx.pareto_summary, ensure_ascii=False),
        )
        parsed, reply = await self.router.complete_structured(
            prompt,
            schema=L2ProposalSchema,
            role="proposer",
        )
        return [
            Candidate(
                id=f"l2-iter{ctx.iteration}-{uuid.uuid4().hex[:6]}",
                stage="l2",
                parent_ids=[parent.id],
                payload={
                    "spec": parsed.spec.model_dump(),
                    "new_tools": [t.model_dump() for t in parsed.new_tools],
                },
                created_by=reply.model,
                rationale=parsed.rationale,
            )
        ]

    async def apply(self, candidate: Candidate) -> Candidate:
        spec = HarnessSpec.model_validate(candidate.payload.get("spec", {}))
        raw_tools = candidate.payload.get("new_tools") or []
        validated_names: list[str] = []
        for raw_t in raw_tools:
            t_spec = NewToolSpec.model_validate(raw_t)
            plugin = validate_and_register_tool(t_spec, tools_dir_rel=self.tools_dir_rel)
            self.registry.register(plugin)
            validated_names.append(plugin.name)

        # Ensure spec.tools only references registered tools
        valid_tool_set = set(self.registry.list_names())
        spec.tools = [t for t in spec.tools if t in valid_tool_set]
        for vn in validated_names:
            if vn not in spec.tools:
                spec.tools.append(vn)
        candidate.payload["spec"] = spec.model_dump()
        candidate.payload["validated_tools"] = validated_names
        return candidate

    async def evaluate(self, candidate: Candidate, split: SplitName) -> EvalResult:
        spec = HarnessSpec.model_validate(candidate.payload.get("spec", {}))

        async def _solve(task: Task) -> str:
            return await self.agent.run_task(task, self.prompt_bundle, spec)

        if self.custom_splits is not None and split in self.custom_splits:
            return await self.runner.evaluate_tasks(
                candidate.id, split, self.custom_splits[split], _solve
            )
        return await self.runner.evaluate_split(candidate.id, split, _solve, suites=self.suites)

    def check_gate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision:
        return self.gate.evaluate(candidate_dev, champion_dev, candidate_holdout, champion_holdout)

    async def promote(self, candidate: Candidate, eval_result: EvalResult) -> None:
        spec = HarnessSpec.model_validate(candidate.payload.get("spec", {}))
        spec.save_yaml(self.champion_yaml_path)
