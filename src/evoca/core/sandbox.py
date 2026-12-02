"""AST-checked, resource-limited subprocess sandbox for teacher-generated code."""

from __future__ import annotations

import ast
import os
import resource
import shutil
import subprocess  # nosec B404
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from evoca.paths import project_root, safe_join

DENIED_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "pty",
        "fcntl",
        "resource",
        "importlib",
        "multiprocessing",
        "http.server",
        "xmlrpc",
        "ftplib",
        "smtplib",
        "poplib",
        "telnetlib",
        "webbrowser",
    }
)

DENIED_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "breakpoint",
    }
)

DENIED_ATTRS: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "rmtree",
        "fork",
        "forkpty",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
    }
)


class SandboxSecurityError(ValueError):
    """Raised when code violates static AST security rules."""


@dataclass
class SandboxResult:
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    violation: str | None = None


def check_ast_safety(code: str) -> None:
    """Inspect Python source AST and reject dangerous imports, calls, and paths."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxSecurityError(f"SyntaxError: {exc}") from exc

    root_str = str(project_root())

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if alias.name in DENIED_MODULES or top in DENIED_MODULES:
                    raise SandboxSecurityError(f"Denied import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if mod in DENIED_MODULES or top in DENIED_MODULES:
                raise SandboxSecurityError(f"Denied import-from: {mod}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DENIED_CALLS:
                raise SandboxSecurityError(f"Denied builtin call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in DENIED_ATTRS:
                raise SandboxSecurityError(f"Denied attribute call: .{node.func.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if (
                val.startswith("/")
                and not val.startswith(root_str)
                and val != "/dev/null"
                and val.startswith(
                    ("/etc/", "/root/", "/home/", "/var/", "/usr/", "/bin/", "/tmp/")  # nosec B108
                )
            ):
                raise SandboxSecurityError(f"Denied external absolute path literal: {val}")
            if "../" in val or "..\\" in val:
                raise SandboxSecurityError(f"Denied path traversal literal: {val}")


def _build_safe_env(sandbox_dir: Path) -> dict[str, str]:
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(sandbox_dir),
        "TMPDIR": str(sandbox_dir),
        "PYTHONNOUSERSITE": "1",
    }
    for passthrough in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "TRITON_CACHE_DIR"):
        val = os.environ.get(passthrough)
        if val:
            env[passthrough] = val
    return env


def run_python(
    code: str,
    tests: str = "",
    timeout: int = 15,
    mem_mb: int | None = 1024,
    keep_dir: bool = False,
) -> SandboxResult:
    """Validate code + tests via AST, then execute in an isolated subprocess."""
    combined = f"{code}\n\n{tests}" if tests else code
    try:
        check_ast_safety(combined)
    except SandboxSecurityError as exc:
        return SandboxResult(
            ok=False,
            exit_code=-1,
            stdout="",
            stderr=str(exc),
            violation=str(exc),
        )

    sandbox_dir = safe_join(project_root(), "runs", "sandbox", uuid.uuid4().hex[:12])
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    script_path = sandbox_dir / "run_sandbox.py"
    script_path.write_text(combined, encoding="utf-8")

    def _set_limits() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
        if mem_mb is not None and mem_mb > 0:
            limit_bytes = mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    try:
        proc = subprocess.run(  # nosec B603
            [sys.executable, "-I", str(script_path)],
            cwd=str(sandbox_dir),
            env=_build_safe_env(sandbox_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=_set_limits,
            check=False,
        )
        return SandboxResult(
            ok=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        return SandboxResult(
            ok=False,
            exit_code=-1,
            stdout=out,
            stderr=err or f"Timed out after {timeout}s",
            timed_out=True,
        )
    finally:
        if not keep_dir:
            shutil.rmtree(sandbox_dir, ignore_errors=True)
