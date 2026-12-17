"""The backend contract every LLM backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class LLMError(RuntimeError):
    """A call failed in a way the caller should handle (bad JSON, non-zero exit, timeout)."""


class BackendUnavailable(LLMError):
    """The backend can't run at all — missing binary, missing credential, misconfiguration.

    Separate from `LLMError` because this is a setup problem, not a per-call failure: no
    amount of retrying will fix it, and the run should say what to install or set.
    """


class UsageCapReached(LLMError):
    """The configured usage cap would be exceeded. Not a failure — a deliberate stop."""


@dataclass
class LLMResult:
    """One completed call, normalized across backends.

    `cost_usd` is not always a charge, which is why `cost_is_billed` exists. On
    `claude_cli` — the only backend — it is the CLI's own client-side estimate of what the
    same work *would* have cost on the API, reported for comparison while the subscription
    actually pays for it. Never present that figure to the user as money owed.
    """

    structured: Any | None
    text: str = ""
    cost_usd: float = 0.0
    cost_is_billed: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    model: str = ""
    duration_ms: int = 0
    num_turns: int = 0
    backend: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_creation_tokens
        )

    @property
    def has_structured_output(self) -> bool:
        return self.structured is not None


class LLMBackend(ABC):
    """A backend that turns (system prompt, user prompt, JSON schema) into an LLMResult."""

    name: str

    @abstractmethod
    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
        model: str | None = None,
        max_budget_usd: float | None = None,
    ) -> LLMResult:
        """Make one call and return its result. Raises `LLMError` on failure."""

    @abstractmethod
    def preflight(self) -> None:
        """Check the backend can run. Raises `BackendUnavailable` with what to fix."""

    def describe(self) -> str:
        """One line for the CLI and the digest footer."""
        return self.name
