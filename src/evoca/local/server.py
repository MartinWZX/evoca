"""Managed vLLM / SGLang inference server lifecycle with Blackwell fallback."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess  # nosec B404
import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from evoca.config import load_yaml
from evoca.logging import get_logger
from evoca.paths import project_root, safe_join

logger = get_logger(__name__)


class ServingSpec(BaseModel):
    engine: Literal["vllm", "sglang"] = "vllm"
    model_path: str = "models/Qwen3-VL-4B-Instruct"
    served_model_name: str = "evoca-local"
    host: str = "127.0.0.1"
    port: int = 8000
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.80
    quantization: str = "none"
    kv_cache_dtype: str = "auto"
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 4096
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    enforce_eager: bool = False
    limit_mm_per_prompt: str = '{"image":2}'
    enable_auto_tool_choice: bool = True
    tool_call_parser: str = "hermes"
    enable_lora: bool = False
    max_lora_rank: int = 64
    lora_modules: dict[str, str] = Field(default_factory=dict)
    speculative: dict[str, Any] | None = None
    mm_max_pixels: int | None = None
    startup_timeout_seconds: int = 600
    env: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str = "configs/serving/default_vllm.yaml") -> ServingSpec:
        return cls.model_validate(load_yaml(path))


def build_serve_command(spec: ServingSpec) -> list[str]:
    """Construct the uv subprocess command to launch vLLM or SGLang."""
    root = project_root()
    model_abs = safe_join(root, spec.model_path)

    if spec.engine == "vllm":
        proj_dir = safe_join(root, "engines", "vllm")
        cmd = [
            "uv",
            "run",
            "--project",
            str(proj_dir),
            "vllm",
            "serve",
            str(model_abs),
            "--served-model-name",
            spec.served_model_name,
            "--host",
            spec.host,
            "--port",
            str(spec.port),
            "--max-model-len",
            str(spec.max_model_len),
            "--gpu-memory-utilization",
            str(spec.gpu_memory_utilization),
            "--max-num-seqs",
            str(spec.max_num_seqs),
            "--max-num-batched-tokens",
            str(spec.max_num_batched_tokens),
            "--limit-mm-per-prompt",
            spec.limit_mm_per_prompt,
        ]
        if spec.quantization and spec.quantization != "none":
            cmd.extend(["--quantization", spec.quantization])
        if spec.kv_cache_dtype and spec.kv_cache_dtype != "auto":
            cmd.extend(["--kv-cache-dtype", spec.kv_cache_dtype])
        if spec.enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        else:
            cmd.append("--disable-prefix-caching")
        if spec.enable_chunked_prefill:
            cmd.append("--enable-chunked-prefill")
        else:
            cmd.append("--disable-chunked-prefill")
        if spec.mm_max_pixels is not None:
            import json as _json

            cmd.extend(["--mm-processor-kwargs", _json.dumps({"max_pixels": spec.mm_max_pixels})])
        if spec.enforce_eager:
            cmd.append("--enforce-eager")
        if spec.enable_auto_tool_choice:
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", spec.tool_call_parser])
        if spec.enable_lora:
            cmd.extend(["--enable-lora", "--max-lora-rank", str(spec.max_lora_rank)])
            if spec.lora_modules:
                mods = [
                    f"{name}={safe_join(root, path)}" for name, path in spec.lora_modules.items()
                ]
                cmd.extend(["--lora-modules", *mods])
        if spec.speculative:
            import json

            cmd.extend(["--speculative-config", json.dumps(spec.speculative)])
        return cmd

    proj_dir = safe_join(root, "engines", "sglang")
    cmd = [
        "uv",
        "run",
        "--project",
        str(proj_dir),
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model_abs),
        "--served-model-name",
        spec.served_model_name,
        "--host",
        spec.host,
        "--port",
        str(spec.port),
        "--context-length",
        str(spec.max_model_len),
        "--mem-fraction-static",
        str(spec.gpu_memory_utilization),
    ]
    return cmd


class ServerManager:
    """Starts, health-checks, monitors, and stops the local inference server process group."""

    def __init__(self, spec: ServingSpec | None = None) -> None:
        self.spec = spec or ServingSpec.from_yaml()
        root = project_root()
        self.serve_dir = safe_join(root, "runs", "serve")
        self.serve_dir.mkdir(parents=True, exist_ok=True)
        self.pid_file = safe_join(self.serve_dir, "server.pid")
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.spec.host}:{self.spec.port}"

    def is_healthy(self, timeout: float = 2.0) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/health", timeout=timeout, trust_env=False)
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def _read_pid(self) -> int | None:
        if not self.pid_file.exists():
            return None
        try:
            return int(self.pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            return None

    def _is_pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def status(self) -> dict[str, Any]:
        pid = self._read_pid()
        alive = self._is_pid_alive(pid) if pid is not None else False
        healthy = self.is_healthy(timeout=1.5) if alive else self.is_healthy(timeout=1.0)
        return {
            "engine": self.spec.engine,
            "base_url": self.base_url,
            "pid": pid,
            "alive": alive,
            "healthy": healthy,
            "model_path": self.spec.model_path,
        }

    def stop(self, timeout: float = 15.0) -> None:
        pid = self._read_pid()
        if pid is not None and self._is_pid_alive(pid):
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and self._is_pid_alive(pid):
                time.sleep(0.25)
            if self._is_pid_alive(pid):
                try:
                    pgid = os.getpgid(pid)
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    with contextlib.suppress(OSError):
                        os.kill(pid, signal.SIGKILL)
        if self._proc is not None:
            with contextlib.suppress(Exception):
                self._proc.wait(timeout=3)
            self._proc = None
        self.pid_file.unlink(missing_ok=True)

    def _launch_once(self, spec: ServingSpec, log_name: str) -> bool:
        cmd = build_serve_command(spec)
        log_path = safe_join(self.serve_dir, log_name)
        env = os.environ.copy()
        for k, v in spec.env.items():
            env[str(k)] = str(v)

        logger.info("Launching %s server -> log %s", spec.engine, log_path)
        with log_path.open("wb") as log_fh:
            proc = subprocess.Popen(  # nosec B603
                cmd,
                cwd=str(project_root()),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self._proc = proc
        self.pid_file.write_text(str(proc.pid), encoding="utf-8")

        deadline = time.monotonic() + float(spec.startup_timeout_seconds)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                logger.warning("Server process exited early with code %s", proc.returncode)
                return False
            if self.is_healthy(timeout=2.0):
                self.spec = spec
                return True
            time.sleep(2.0)

        logger.warning("Server startup timed out after %ss", spec.startup_timeout_seconds)
        return False

    def start(self, log_name: str = "vllm.log", try_fallbacks: bool = True) -> ServingSpec:
        """Start inference server, retrying Blackwell fallback flags if initial launch fails."""
        if self.is_healthy(timeout=1.5):
            return self.spec
        self.stop()

        attempts: list[ServingSpec] = [self.spec.model_copy(deep=True)]
        if try_fallbacks and self.spec.engine == "vllm":
            s1 = self.spec.model_copy(deep=True)
            s1.enforce_eager = True
            attempts.append(s1)

            s2 = s1.model_copy(deep=True)
            s2.env["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
            attempts.append(s2)

            s3 = s2.model_copy(deep=True)
            s3.env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
            attempts.append(s3)

        for idx, candidate_spec in enumerate(attempts):
            attempt_log = log_name if idx == 0 else f"fallback_{idx}_{log_name}"
            if self._launch_once(candidate_spec, attempt_log):
                return candidate_spec
            self.stop()

        raise RuntimeError(
            f"Failed to start {self.spec.engine} server after {len(attempts)} attempt(s); check runs/serve/{log_name}"
        )
