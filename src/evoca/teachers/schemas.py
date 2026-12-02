"""Structured JSON extraction and Pydantic validation helpers for teacher replies."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ValidationError

_CODE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, object]:
    """Extract a JSON object from raw teacher output or fenced markdown blocks."""
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass

    for match in _CODE_BLOCK_RE.finditer(text):
        block = match.group(1).strip()
        try:
            loaded = json.loads(block)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            continue

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        snippet = text[first_brace : last_brace + 1]
        loaded = json.loads(snippet)
        if isinstance(loaded, dict):
            return loaded

    raise ValueError("No valid JSON object found in teacher reply")


def parse_and_validate[TModel: BaseModel](
    text: str,
    schema: type[TModel],
    pre_parsed: dict[str, object] | None = None,
) -> TModel:
    """Parse JSON from teacher output and validate against a Pydantic schema."""
    if pre_parsed is not None:
        try:
            return schema.model_validate(pre_parsed)
        except ValidationError:
            pass
    obj = extract_json_object(text)
    return schema.model_validate(obj)


def build_repair_prompt(
    original_prompt: str,
    bad_output: str,
    error: Exception,
    schema: type[BaseModel],
) -> str:
    """Build a concise repair prompt feeding validation error back to the teacher."""
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return (
        f"{original_prompt}\n\n"
        "---\n"
        "上一次输出未通过 JSON Schema 校验。请严格只输出符合以下 Schema 的单个 JSON 对象，不要包含额外解释：\n"
        f"Schema: {schema_json}\n"
        f"校验错误: {error}\n"
        f"上一次输出片段: {bad_output[:600]}\n"
    )
