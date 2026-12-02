"""Configurable local agent execution loop (direct / react / plan_then_act / self-consistency)."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from evoca.agent.harness import HarnessSpec
from evoca.agent.prompt import PromptBundle
from evoca.agent.tools.base import ToolRegistry
from evoca.agent.tools.calculator import CalculatorTool
from evoca.agent.tools.image_crop import ImageCropTool
from evoca.agent.tools.python_exec import PythonExecTool
from evoca.agent.tools.text_ops import TextOpsTool
from evoca.bench.scorers import extract_final_answer
from evoca.bench.tasks import Task
from evoca.local.client import LocalLLM, ToolCallRequest, build_multimodal_user_message
from evoca.local.fake import FakeLocalLLM

_JSON_TOOL_RE = re.compile(
    r'\{\s*"tool"\s*:\s*"([^"]+)"\s*,\s*"(?:args|arguments)"\s*:\s*(\{[\s\S]*?\})\s*\}'
)


def build_default_registry(load_plugins: bool = True) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    reg.register(PythonExecTool())
    reg.register(ImageCropTool())
    reg.register(TextOpsTool())
    if load_plugins:
        reg.load_plugins_from_dir()
    return reg


def _parse_fallback_tool_calls(text: str) -> list[ToolCallRequest]:
    calls: list[ToolCallRequest] = []
    for idx, match in enumerate(_JSON_TOOL_RE.finditer(text)):
        calls.append(
            ToolCallRequest(
                id=f"fallback_{idx}",
                name=match.group(1),
                arguments=match.group(2),
            )
        )
    return calls


class AgentLoop:
    """Executes benchmark tasks using PromptBundle + HarnessSpec + ToolRegistry."""

    def __init__(
        self,
        client: LocalLLM | FakeLocalLLM,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.client = client
        self.registry = registry or build_default_registry()

    async def _run_single(
        self,
        task: Task,
        prompt_bundle: PromptBundle,
        harness: HarnessSpec,
        temperature: float,
        model_override: str | None = None,
    ) -> str:
        sys_msg = prompt_bundle.render_system_message()
        messages: list[dict[str, Any]] = []
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append(
            build_multimodal_user_message(
                task.prompt,
                image_paths=task.image_paths,
                max_pixels=harness.image_max_pixels if task.image_paths else None,
            )
        )

        tools_schema = (
            self.registry.openai_schemas(harness.tools)
            if harness.mode in ("react", "plan_then_act") and harness.tools
            else None
        )

        if harness.mode == "plan_then_act":
            plan_messages = [
                *messages,
                {
                    "role": "user",
                    "content": "First write a concise 2-step plan to solve the problem, then execute.",
                },
            ]
            plan_resp = await self.client.chat(
                plan_messages,
                temperature=temperature,
                max_tokens=200,
                model_override=model_override,
            )
            messages.append({"role": "assistant", "content": plan_resp.text})
            messages.append(
                {
                    "role": "user",
                    "content": "Now execute the plan using tools if helpful and give the final answer.",
                }
            )

        max_steps = 1 if harness.mode == "direct" else max(1, harness.max_steps)
        last_text = ""
        ctx = {"image_paths": list(task.image_paths), "task_id": task.id}
        ended_with_tool_output = False

        for _ in range(max_steps):
            ended_with_tool_output = False
            resp = await self.client.chat(
                messages,
                tools=tools_schema,
                temperature=temperature,
                max_tokens=harness.max_tokens,
                model_override=model_override,
            )
            last_text = resp.text
            calls = resp.tool_calls
            used_native_calls = bool(resp.tool_calls)
            if not calls and tools_schema and resp.text:
                calls = _parse_fallback_tool_calls(resp.text)

            if not calls or not tools_schema:
                break

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.text or ""}
            if used_native_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in resp.tool_calls
                ]
            messages.append(assistant_msg)

            extra_images: list[str] = []
            for tc in calls:
                tool = self.registry.get(tc.name)
                if tool is None:
                    out_txt = f"Unknown tool: {tc.name}"
                else:
                    try:
                        parsed_args = json.loads(tc.arguments) if tc.arguments else {}
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                    t_res = tool.execute(parsed_args, context=ctx)
                    out_txt = t_res.output
                    extra_images.extend(t_res.image_paths)

                if used_native_calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": out_txt,
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[Tool {tc.name} output]: {out_txt}",
                        }
                    )
            if extra_images:
                messages.append(
                    build_multimodal_user_message(
                        "Here is the zoomed image produced by the tool. Continue solving.",
                        image_paths=extra_images,
                        max_pixels=harness.image_max_pixels,
                    )
                )
            ended_with_tool_output = True

        if ended_with_tool_output or not last_text.strip():
            final_resp = await self.client.chat(
                messages,
                tools=None,
                temperature=temperature,
                max_tokens=harness.max_tokens,
                model_override=model_override,
            )
            if final_resp.text.strip():
                last_text = final_resp.text

        if harness.reflection or harness.verifier == "self_check":
            messages.append({"role": "assistant", "content": last_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Verify your answer carefully for any arithmetic, coding, or formatting mistakes. "
                        "Provide the verified final answer."
                    ),
                }
            )
            verify_resp = await self.client.chat(
                messages,
                temperature=0.0,
                max_tokens=harness.max_tokens,
                model_override=model_override,
            )
            if verify_resp.text.strip():
                last_text = verify_resp.text

        return last_text

    async def run_task(
        self,
        task: Task,
        prompt_bundle: PromptBundle,
        harness: HarnessSpec,
        model_override: str | None = None,
    ) -> str:
        n = max(1, harness.self_consistency_n)
        if n == 1:
            return await self._run_single(
                task,
                prompt_bundle,
                harness,
                temperature=harness.temperature,
                model_override=model_override,
            )

        sample_temp = max(0.6, harness.temperature)
        outputs = [
            await self._run_single(
                task,
                prompt_bundle,
                harness,
                temperature=sample_temp,
                model_override=model_override,
            )
            for _ in range(n)
        ]
        extracted = [extract_final_answer(o)[0].strip().lower() for o in outputs]
        winner, _ = Counter(extracted).most_common(1)[0]
        for out, ext in zip(outputs, extracted, strict=True):
            if ext == winner:
                return out
        return outputs[0]
