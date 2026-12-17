"""Backend selection from `llm.backend` in settings.yaml."""

from __future__ import annotations

from ..config import Settings
from .base import BackendUnavailable, LLMBackend
from .claude_cli import ClaudeCliBackend

BACKENDS = ("claude_cli",)


def get_backend(settings: Settings, *, name: str | None = None) -> LLMBackend:
    """Build the configured backend. `name` overrides `llm.backend` (for `--backend`)."""
    chosen = name or settings.llm.backend
    if chosen == "claude_cli":
        cfg = settings.llm.claude_cli
        return ClaudeCliBackend(
            command=cfg.command,
            timeout_seconds=cfg.timeout_seconds,
            max_budget_usd_per_call=cfg.max_budget_usd_per_call,
            max_turns=cfg.max_turns,
            default_model=settings.models.screen,
            effort=cfg.effort or None,
            extra_args=list(cfg.extra_args),
            allow_api_key_env=cfg.allow_api_key_env,
        )
    raise BackendUnavailable(
        f"unknown llm.backend {chosen!r}; expected one of {', '.join(BACKENDS)}"
    )
