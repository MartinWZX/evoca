"""Budget tracking for external teacher calls and token limits."""

from __future__ import annotations

from dataclasses import dataclass

from evoca.core.types import UsageStats


class BudgetExceeded(RuntimeError):
    """Raised when teacher call count or token budget is exhausted."""


@dataclass
class BudgetTracker:
    max_calls: int = 30
    max_tokens: int = 1_500_000
    calls_used: int = 0
    tokens_used: int = 0

    def check_available(self) -> None:
        if self.calls_used >= self.max_calls:
            raise BudgetExceeded(
                f"Teacher call budget exceeded: {self.calls_used}/{self.max_calls}"
            )
        if self.tokens_used >= self.max_tokens:
            raise BudgetExceeded(
                f"Teacher token budget exceeded: {self.tokens_used}/{self.max_tokens}"
            )

    def record(self, usage: UsageStats, cached: bool = False) -> None:
        if cached:
            return
        self.calls_used += 1
        tokens = usage.total_tokens or (
            usage.input_tokens + usage.output_tokens + usage.thinking_tokens
        )
        self.tokens_used += tokens

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls_used)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.tokens_used)
