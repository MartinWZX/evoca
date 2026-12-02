"""Programmatic scorers returning [0, 1] scores and teacher-ready feedback."""

from __future__ import annotations

import math
import re

from evoca.bench.tasks import Score, Task
from evoca.core.sandbox import run_python

_FINAL_ANSWER_RE = re.compile(r"final\s+answer\s*[:：]\s*(.+)", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_final_answer(text: str) -> tuple[str, bool]:
    """Extract final answer string and return (extracted, matched_explicit_format)."""
    matches = list(_FINAL_ANSWER_RE.finditer(text))
    if matches:
        raw = matches[-1].group(1).strip()
        raw = raw.splitlines()[0].strip()
        boxed = _BOXED_RE.search(raw)
        if boxed:
            raw = boxed.group(1).strip()
        return raw.strip(" .$*`\"'。"), True

    boxed_all = list(_BOXED_RE.finditer(text))
    if boxed_all:
        return boxed_all[-1].group(1).strip(" .$*`\"'。"), False

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return (lines[-1] if lines else ""), False


def _parse_number(s: str) -> float | None:
    nums = _NUM_RE.findall(s)
    if not nums:
        return None
    raw = nums[-1].replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def score_numeric_match(output: str, expected: str) -> Score:
    exp_val = _parse_number(expected)
    if exp_val is None:
        return Score(value=0.0, feedback=f"无法解析期望数值: {expected!r}")

    extracted, used_fmt = extract_final_answer(output)
    pred_val = _parse_number(extracted)
    if pred_val is None:
        pred_val = _parse_number(output)
    if pred_val is None:
        return Score(
            value=0.0,
            feedback=f"未从模型输出中解析出数值（期望 {expected}）；建议要求以 'Final answer: <数字>' 结尾。",
        )

    tol = 1e-4 * max(1.0, abs(exp_val))
    if math.isclose(pred_val, exp_val, abs_tol=tol, rel_tol=1e-6):
        return Score(value=1.0, feedback="数值匹配正确")
    fmt_note = "" if used_fmt else "（且未包含 'Final answer:' 规范格式）"
    return Score(
        value=0.0,
        feedback=f"数值错误{fmt_note}：解析得到 {pred_val:g}，期望 {exp_val:g}。",
    )


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def score_exact_ci_match(output: str, expected: str) -> Score:
    exp_norm = _norm_token(expected)
    extracted, used_fmt = extract_final_answer(output)
    ext_norm = _norm_token(extracted)

    if ext_norm == exp_norm:
        return Score(value=1.0, feedback="精确匹配正确")

    # For single-letter options or short codes, check word boundary match in extracted line.
    if re.search(rf"\b{re.escape(expected.strip())}\b", extracted, re.IGNORECASE):
        return Score(value=1.0, feedback="关键词匹配正确")

    fmt_note = "" if used_fmt else "（未按 'Final answer:' 输出）"
    return Score(
        value=0.0,
        feedback=f"文本不匹配{fmt_note}：提取得到 {extracted!r}，期望 {expected!r}。",
    )


def extract_python_code(output: str) -> str:
    blocks = list(_CODE_FENCE_RE.finditer(output))
    if blocks:
        return blocks[-1].group(1).strip()
    return output.strip()


def score_code_sandbox(output: str, tests: str) -> Score:
    code = extract_python_code(output)
    if not code:
        return Score(value=0.0, feedback="输出为空，未提取到 Python 代码。")
    res = run_python(code, tests=tests, timeout=10, mem_mb=512)
    if res.ok:
        return Score(value=1.0, feedback="沙箱单元测试全部通过")
    reason = res.violation or (res.stderr.strip() or f"退出码 {res.exit_code}")
    return Score(value=0.0, feedback=f"代码未通过沙箱测试：{reason[:280]}")


def score_task(task: Task, output: str) -> Score:
    if task.scorer == "numeric_match":
        return score_numeric_match(output, task.answer)
    if task.scorer == "exact_ci_match":
        return score_exact_ci_match(output, task.answer)
    if task.scorer == "code_sandbox":
        return score_code_sandbox(output, task.answer)
    raise ValueError(f"Unknown scorer: {task.scorer}")
