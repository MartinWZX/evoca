"""CLI-agent teacher backend supporting agy, claude, and pi presets."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evoca.core.types import UsageStats
from evoca.logging import get_logger
from evoca.paths import project_root, safe_join
from evoca.teachers.base import TeacherBackend, TeacherReply, TeacherRole

logger = get_logger(__name__)

_MAX_PROMPT_CHARS = 95_000
_ADVISOR_PREFIX = (
    "你只作为顾问回答：禁止调用任何工具、禁止读写或修改任何文件、禁止执行命令；"
    "直接输出符合要求的 JSON。\n\n"
)
_GUARDED_DIRS = ("src", "configs", "artifacts")


class IntegrityViolationError(RuntimeError):
    """Raised when an external CLI teacher modifies guarded project directories."""


def snapshot_guarded_metadata(root: Path | None = None) -> dict[str, tuple[int, int]]:
    """Snapshot (mtime_ns, size) metadata for files under src/, configs/, artifacts/."""
    base = root or project_root()
    snap: dict[str, tuple[int, int]] = {}
    for rel_dir in _GUARDED_DIRS:
        target = safe_join(base, rel_dir)
        if not target.exists():
            continue
        for p in target.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                st = p.stat()
                snap[str(p.relative_to(base))] = (st.st_mtime_ns, st.st_size)
    return snap


def diff_snapshots(
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> list[str]:
    """Return list of relative paths added, deleted, or modified between snapshots."""
    changed: list[str] = []
    all_keys = set(before) | set(after)
    for k in sorted(all_keys):
        if before.get(k) != after.get(k):
            changed.append(k)
    return changed


class CliAgentTeacher(TeacherBackend):
    """Invoke external AI agent CLIs (agy / claude / pi) in isolated teacher workspace."""

    def __init__(
        self,
        name: str,
        preset: str,
        command: str,
        model: str,
        timeout_seconds: int = 180,
        sandbox: bool = True,
    ) -> None:
        self.name = name
        self.preset = preset
        self.command = command
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.sandbox = sandbox

    def is_available(self) -> bool:
        return shutil.which(self.command) is not None

    def _teacher_ws(self) -> Path:
        ws = safe_join(project_root(), "runs", "teacher_ws")
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    def _prepare_prompt(self, prompt: str) -> str:
        full_prompt = f"{_ADVISOR_PREFIX}{prompt}"
        if len(full_prompt) <= _MAX_PROMPT_CHARS:
            return full_prompt
        logger.warning(
            "Prompt length %d exceeds %d chars for CLI teacher %s; truncating middle.",
            len(full_prompt),
            _MAX_PROMPT_CHARS,
            self.name,
        )
        budget = _MAX_PROMPT_CHARS - len(_ADVISOR_PREFIX) - 64
        head = prompt[: budget // 2]
        tail = prompt[-(budget // 2) :]
        return f"{_ADVISOR_PREFIX}{head}\n\n...[truncated for CLI length limit]...\n\n{tail}"

    def _build_command(
        self,
        prompt: str,
        schema_file: Path | None,
    ) -> list[str]:
        exe = shutil.which(self.command) or self.command
        if self.preset == "agy":
            cmd = [
                exe,
                "-p",
                prompt,
                "--model",
                self.model,
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--mode",
                "plan",
                "--print-timeout",
                f"{self.timeout_seconds}s",
            ]
            if self.sandbox:
                cmd.append("--sandbox")
            if schema_file is not None:
                cmd.extend(["--json-schema", str(schema_file)])
            return cmd
        if self.preset == "claude":
            return [
                exe,
                "-p",
                prompt,
                "--output-format",
                "json",
                "--model",
                self.model,
            ]
        if self.preset == "pi":
            return [exe, "-p", prompt]
        raise ValueError(f"Unsupported CLI teacher preset: {self.preset}")

    async def complete(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        role: TeacherRole = "proposer",
    ) -> TeacherReply:
        if not self.is_available():
            raise RuntimeError(f"CLI teacher command not found: {self.command}")

        ws = self._teacher_ws()
        schema_file: Path | None = None
        if schema is not None and self.preset == "agy":
            schema_file = safe_join(ws, f".schema_{uuid.uuid4().hex[:8]}.json")
            schema_file.write_text(
                json.dumps(schema.model_json_schema(), ensure_ascii=False),
                encoding="utf-8",
            )

        prepared = self._prepare_prompt(prompt)
        cmd = self._build_command(prepared, schema_file)
        started = time.monotonic()
        before_snap = snapshot_guarded_metadata()

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(ws),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=float(self.timeout_seconds + 15),
                )
            except TimeoutError:
                proc.kill()
                await proc.wait()
                raise TimeoutError(
                    f"Teacher {self.name} timed out after {self.timeout_seconds}s"
                ) from None
        finally:
            if schema_file is not None and schema_file.exists():
                schema_file.unlink(missing_ok=True)
            after_snap = snapshot_guarded_metadata()

        changed_files = diff_snapshots(before_snap, after_snap)
        if changed_files:
            logger.error(
                "Integrity violation by CLI teacher %s: modified guarded files %s",
                self.name,
                changed_files,
            )
            raise IntegrityViolationError(
                f"Teacher {self.name} modified guarded files: {changed_files}"
            )

        latency = time.monotonic() - started
        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()

        if proc.returncode != 0:
            raise RuntimeError(
                f"Teacher {self.name} exited with code {proc.returncode}: {stderr or stdout[:400]}"
            )

        return self._parse_stdout(stdout, latency)

    def _parse_stdout(self, stdout: str, latency: float) -> TeacherReply:
        if self.preset in ("agy", "claude"):
            try:
                data: dict[str, Any] = json.loads(stdout)
            except json.JSONDecodeError:
                return TeacherReply(
                    text=stdout,
                    latency_s=latency,
                    model=self.model,
                    backend=self.name,
                )

            maybe_usage = data.get("usage")
            raw_usage: dict[str, Any] = maybe_usage if isinstance(maybe_usage, dict) else {}
            usage = UsageStats(
                input_tokens=int(raw_usage.get("input_tokens", 0)),
                output_tokens=int(raw_usage.get("output_tokens", 0)),
                thinking_tokens=int(raw_usage.get("thinking_tokens", 0)),
                total_tokens=int(raw_usage.get("total_tokens", 0)),
            )
            structured = data.get("structured_output")
            parsed: dict[str, Any] | None = structured if isinstance(structured, dict) else None
            text = str(data.get("response") or data.get("result") or stdout)
            return TeacherReply(
                text=text,
                parsed=parsed,
                usage=usage,
                latency_s=latency,
                model=self.model,
                backend=self.name,
            )

        return TeacherReply(
            text=stdout,
            latency_s=latency,
            model=self.model,
            backend=self.name,
        )
