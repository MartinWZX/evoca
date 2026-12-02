"""Role-based teacher routing, fallback chain, caching, budget, and schema repair."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel

from evoca.config import TeachersConfig, load_teachers_config
from evoca.core.archive import Archive
from evoca.core.budget import BudgetTracker
from evoca.core.types import UsageStats
from evoca.paths import project_root, safe_join
from evoca.teachers.anthropic import AnthropicTeacher
from evoca.teachers.base import TeacherBackend, TeacherReply, TeacherRole
from evoca.teachers.cache import TeacherCache, make_cache_key
from evoca.teachers.cli_agent import CliAgentTeacher, IntegrityViolationError
from evoca.teachers.openai_compat import OpenAICompatTeacher
from evoca.teachers.schemas import build_repair_prompt, parse_and_validate

TModel = TypeVar("TModel", bound=BaseModel)


def render_prompt(template_name: str, **context: Any) -> str:
    """Render a Jinja2 prompt template from teachers/prompts/."""
    prompts_dir = safe_join(Path(__file__).resolve().parent, "prompts")
    if not prompts_dir.is_relative_to(project_root()):
        raise ValueError("Prompts directory outside project root")
    env = Environment(
        loader=FileSystemLoader(str(prompts_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template(template_name)
    return template.render(**context)


def build_backend_from_config(name: str, cfg: TeachersConfig) -> TeacherBackend:
    bcfg = cfg.backends[name]
    if bcfg.type == "cli_agent":
        return CliAgentTeacher(
            name=name,
            preset=bcfg.preset or "agy",
            command=bcfg.command or "agy",
            model=bcfg.model,
            timeout_seconds=bcfg.timeout_seconds,
            sandbox=bcfg.sandbox,
        )
    if bcfg.type == "openai_compat":
        return OpenAICompatTeacher(
            name=name,
            model=bcfg.model,
            base_url_env=bcfg.base_url_env,
            api_key_env=bcfg.api_key_env,
            timeout_seconds=bcfg.timeout_seconds,
        )
    if bcfg.type == "anthropic":
        return AnthropicTeacher(
            name=name,
            model=bcfg.model,
            api_key_env=bcfg.api_key_env,
            timeout_seconds=bcfg.timeout_seconds,
        )
    raise ValueError(f"Unknown teacher backend type: {bcfg.type}")


class TeacherRouter:
    """Routes teacher requests by role with fallback, caching, budget, and schema repair."""

    def __init__(
        self,
        backends: dict[str, TeacherBackend],
        roles: dict[str, list[str]],
        cache: TeacherCache | None = None,
        archive: Archive | None = None,
        budget: BudgetTracker | None = None,
        use_cache: bool = True,
    ) -> None:
        self.backends = backends
        self.roles = roles
        self.cache = cache or TeacherCache()
        self.archive = archive
        self.budget = budget or BudgetTracker()
        self.use_cache = use_cache

    @classmethod
    def from_config(
        cls,
        cfg: TeachersConfig | None = None,
        archive: Archive | None = None,
        budget: BudgetTracker | None = None,
        cache: TeacherCache | None = None,
    ) -> TeacherRouter:
        tcfg = cfg or load_teachers_config()
        backends = {name: build_backend_from_config(name, tcfg) for name in tcfg.backends}
        roles = {
            role_name: [rcfg.primary, *rcfg.fallbacks] for role_name, rcfg in tcfg.roles.items()
        }
        return cls(
            backends=backends,
            roles=roles,
            cache=cache,
            archive=archive,
            budget=budget
            or BudgetTracker(
                max_calls=tcfg.default_budget.max_calls,
                max_tokens=tcfg.default_budget.max_tokens,
            ),
        )

    def _candidates_for_role(self, role: TeacherRole) -> list[TeacherBackend]:
        names = self.roles.get(role, list(self.backends.keys()))
        result: list[TeacherBackend] = []
        for n in names:
            backend = self.backends.get(n)
            if backend is not None and backend.is_available():
                result.append(backend)
        if not result:
            for backend in self.backends.values():
                if backend.is_available():
                    result.append(backend)
        return result

    async def complete(
        self,
        prompt: str,
        role: TeacherRole = "proposer",
        schema: type[BaseModel] | None = None,
    ) -> TeacherReply:
        available = self._candidates_for_role(role)
        if not available:
            raise RuntimeError(f"No available teacher backend for role '{role}'")

        last_err: Exception | None = None
        for backend in available:
            cache_key = make_cache_key(prompt, backend.model, schema)
            if self.use_cache:
                cached = self.cache.get(cache_key)
                if cached is not None:
                    if self.archive is not None:
                        self.archive.record_teacher_call(
                            backend=backend.name,
                            model=backend.model,
                            role=role,
                            prompt_hash=cache_key,
                            input_tokens=0,
                            output_tokens=0,
                            total_tokens=0,
                            latency_s=0.0,
                            cached=True,
                            status="cached",
                        )
                    return cached

            self.budget.check_available()
            try:
                reply = await backend.complete(prompt, schema=schema, role=role)
                self.budget.record(reply.usage, cached=False)
                if self.use_cache:
                    self.cache.put(cache_key, reply)
                if self.archive is not None:
                    self.archive.record_teacher_call(
                        backend=backend.name,
                        model=backend.model,
                        role=role,
                        prompt_hash=cache_key,
                        input_tokens=reply.usage.input_tokens,
                        output_tokens=reply.usage.output_tokens,
                        total_tokens=reply.usage.total_tokens,
                        latency_s=reply.latency_s,
                        cached=False,
                        status="success",
                    )
                return reply
            except IntegrityViolationError as exc:
                if self.archive is not None:
                    self.archive.record_teacher_call(
                        backend=backend.name,
                        model=backend.model,
                        role=role,
                        prompt_hash=cache_key,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        latency_s=0.0,
                        cached=False,
                        status="integrity_violation",
                        error=str(exc)[:500],
                    )
                self.budget.record(UsageStats(), cached=False)
                raise
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if self.archive is not None:
                    self.archive.record_teacher_call(
                        backend=backend.name,
                        model=backend.model,
                        role=role,
                        prompt_hash=cache_key,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        latency_s=0.0,
                        cached=False,
                        status="error",
                        error=str(exc)[:500],
                    )
                self.budget.record(UsageStats(), cached=False)
                continue

        raise RuntimeError(f"All teacher backends failed for role '{role}': {last_err}")

    async def complete_structured(
        self,
        prompt: str,
        schema: type[TModel],
        role: TeacherRole = "proposer",
        max_retries: int = 2,
    ) -> tuple[TModel, TeacherReply]:
        """Request structured JSON matching schema, retrying up to max_retries with error feedback."""
        current_prompt = prompt
        last_err: Exception | None = None
        last_reply: TeacherReply | None = None

        for attempt in range(max_retries + 1):
            reply = await self.complete(current_prompt, role=role, schema=schema)
            last_reply = reply
            try:
                parsed = parse_and_validate(reply.text, schema, pre_parsed=reply.parsed)
                reply.parsed = parsed.model_dump()
                return parsed, reply
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < max_retries:
                    current_prompt = build_repair_prompt(prompt, reply.text, exc, schema)

        raise ValueError(
            f"Teacher output failed schema {schema.__name__} after {max_retries + 1} attempts: "
            f"{last_err}; last_text={last_reply.text[:300] if last_reply else ''}"
        )
