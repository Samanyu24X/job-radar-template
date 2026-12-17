"""LLM backend.

One backend, selected by `llm.backend` in settings.yaml:

`claude_cli` — shells out to the Claude Code CLI (`claude -p`), authenticated with a
               Claude subscription. No per-token billing; usage counts against the
               subscription's limits instead.

`get_backend` keeps the indirection so another backend can be added without touching
the callers, all of which consume the same `LLMResult`.
"""

from .base import BackendUnavailable, LLMBackend, LLMError, LLMResult, UsageCapReached
from .registry import get_backend

__all__ = [
    "BackendUnavailable",
    "LLMBackend",
    "LLMError",
    "LLMResult",
    "UsageCapReached",
    "get_backend",
]
