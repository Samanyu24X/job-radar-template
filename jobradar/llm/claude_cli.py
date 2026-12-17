"""Claude Code CLI backend — runs `claude -p`, paid for by a Claude subscription.

Every flag here was checked against the current CLI reference rather than recalled, because
getting one wrong fails in expensive or silent ways. What the docs establish:

* `--output-format json` returns a result envelope with `total_cost_usd` and a per-model
  cost breakdown. Those are **client-side estimates** and "can differ from your actual
  bill" — and on a subscription there is no per-call bill at all, so we log the figure as
  an estimate and never call it a charge.
* `--json-schema` gives schema-validated output in a **`structured_output`** field (not
  `result`). The docs are explicit that "if a run ends without valid structured output ...
  the response has no `structured_output` field", so its absence is a normal failure mode
  to check for, not an exception.
* `--system-prompt-file` *replaces* the default system prompt. `--append-system-prompt`
  would keep Claude Code's own (large, coding-oriented) prompt, which is pure overhead for
  a job-screening call.
* `--tools ""` is what actually removes the built-in tools. `--allowedTools` only
  pre-approves them — it does not restrict what exists. MCP tools are unaffected by
  `--tools`, so `--disallowed-tools "mcp__*"` and `--strict-mcp-config` (with no
  `--mcp-config`) close that off too.
* `--max-turns` must leave room for **two** turns, not one. With `--json-schema` the
  run takes an extra turn to emit the validated JSON (`num_turns: 2`, `stop_reason:
  tool_use`), so `--max-turns 1` trips the limit — and when it does, the CLI exits
  non-zero *while still printing a complete, successful envelope*. That made the failure
  intermittent: identical calls passed or failed depending on how much the model thought.
  With tools off there is no agentic loop to run away, so the turn cap is only a backstop.
* `--max-budget-usd` stops a run at an estimated-spend ceiling. Spend *can* pass the cap,
  so it is a runaway guard, not an accounting tool.

**Two things this module deliberately refuses to do.**

1. **It never passes `--bare`.** The docs are unambiguous: "bare mode doesn't use your
   subscription login", "In bare mode, Claude Code never reads OAuth credentials or the
   system keychain", and "Bare mode does not read `CLAUDE_CODE_OAUTH_TOKEN`". With
   `--bare` this pipeline would either fail to authenticate or fall through to an API key
   and start billing. The startup cost `--bare` saves is not worth that risk, and the
   flags above already strip the things that make startup slow.

2. **It fails loudly when `ANTHROPIC_API_KEY` is set.** The documented credential
   precedence puts `ANTHROPIC_API_KEY` (3rd) *above* `CLAUDE_CODE_OAUTH_TOKEN` (5th) and
   above subscription OAuth (7th), and "In non-interactive mode (`-p`), the key is always
   used when present" — no prompt, no warning. So a stray key in `.env` or the Actions
   environment would silently move every call onto metered API billing. That is exactly
   the failure this backend exists to prevent, so it is an error, not a warning.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .base import BackendUnavailable, LLMBackend, LLMError, LLMResult

logger = logging.getLogger(__name__)

#: Credential env vars that would outrank the subscription login and start API billing.
#: Precedence per the Claude Code authentication docs.
API_BILLING_ENV_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

#: Set by the CLI in bare mode; checked only so we can explain if someone forces it.
_BARE_ENV = "CLAUDE_CODE_SIMPLE"


class ClaudeCliBackend(LLMBackend):
    name = "claude_cli"

    def __init__(
        self,
        *,
        command: str = "claude",
        timeout_seconds: int = 600,
        max_budget_usd_per_call: float | None = 2.0,
        max_turns: int = 3,
        default_model: str | None = None,
        effort: str | None = None,
        extra_args: list[str] | None = None,
        allow_api_key_env: bool = False,
    ) -> None:
        self.command = command
        self.timeout_seconds = timeout_seconds
        self.max_budget_usd_per_call = max_budget_usd_per_call
        self.max_turns = max(2, max_turns)  # structured output needs a second turn
        self.default_model = default_model
        self.effort = effort
        self.extra_args = list(extra_args or [])
        #: Escape hatch for the (unusual) case of deliberately running the CLI against an
        #: API key. Off by default so the silent-billing switch can't happen by accident.
        self.allow_api_key_env = allow_api_key_env

    # ------------------------------------------------------------------ preflight

    def resolved_command(self) -> str | None:
        return shutil.which(self.command)

    def check_no_api_billing_env(self) -> None:
        """Refuse to run if a credential that would bill per token is in the environment."""
        if self.allow_api_key_env:
            return
        offenders = [v for v in API_BILLING_ENV_VARS if os.environ.get(v)]
        if not offenders:
            return
        names = " and ".join(offenders)
        raise BackendUnavailable(
            f"{names} is set, but llm.backend is 'claude_cli'.\n"
            f"\n"
            f"Claude Code's credential precedence puts {offenders[0]} above both\n"
            f"CLAUDE_CODE_OAUTH_TOKEN and your subscription login, and in -p mode it is\n"
            f"used whenever present — with no prompt. Every call would be billed to the\n"
            f"Anthropic API instead of your subscription.\n"
            f"\n"
            f"Fix one of these:\n"
            f"  • unset {offenders[0]} (check .env and your shell profile), or\n"
            f"  • set llm.claude_cli.allow_api_key_env: true to override deliberately."
        )

    def preflight(self) -> None:
        self.check_no_api_billing_env()

        path = self.resolved_command()
        if path is None:
            raise BackendUnavailable(
                f"the {self.command!r} CLI isn't on PATH.\n"
                f"\n"
                f"Install it with:  npm install -g @anthropic-ai/claude-code\n"
                f"then sign in with: claude auth login\n"
                f"\n"
                f"Running Claude Code inside an IDE doesn't put the binary on PATH — this\n"
                f"backend shells out to it, so it needs the standalone CLI both locally\n"
                f"and on the GitHub Actions runner."
            )

        if os.environ.get(_BARE_ENV):
            raise BackendUnavailable(
                f"{_BARE_ENV} is set, which means bare mode. Bare mode never reads OAuth "
                f"credentials or CLAUDE_CODE_OAUTH_TOKEN, so subscription auth won't work. "
                f"Unset it."
            )

        if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            # Not fatal: a local run uses the keychain/credentials file from `claude
            # auth login`. Only CI needs the token.
            logger.debug(
                "CLAUDE_CODE_OAUTH_TOKEN is not set; relying on a local `claude auth "
                "login` session. CI needs the token."
            )

    def describe(self) -> str:
        path = self.resolved_command() or f"{self.command} (not found)"
        auth = (
            "CLAUDE_CODE_OAUTH_TOKEN"
            if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
            else "local login"
        )
        return f"claude_cli via {path} (auth: {auth}, subscription — no per-call billing)"

    # ------------------------------------------------------------------ the call

    def build_args(
        self,
        *,
        system_prompt_file: Path,
        schema_file: Path | None,
        model: str | None,
        max_budget_usd: float | None,
    ) -> list[str]:
        """Assemble the argv. Separated out so tests can assert on it without running it."""
        args = [
            self.command,
            "-p",
            # Replace Claude Code's own system prompt with ours. `--append-system-prompt`
            # would leave its large coding prompt in place as dead weight on every call.
            "--system-prompt-file",
            str(system_prompt_file),
            "--output-format",
            "json",
            # Remove every built-in tool: this call should read the prompt and answer.
            # `--tools ""` restricts what exists; --allowedTools would only pre-approve.
            "--tools",
            "",
            # `--tools` doesn't cover MCP tools, so deny them explicitly, and load no MCP
            # config at all.
            "--disallowed-tools",
            "mcp__*",
            "--strict-mcp-config",
            # Room for the answer turn plus the structured-output turn. Tools are off,
            # so this is a backstop, not loop control.
            "--max-turns",
            str(self.max_turns),
            # Unattended: deny anything that would wait for a human instead of hanging.
            "--permission-mode",
            "dontAsk",
            "--permission-prompts",
            "none",
        ]
        if schema_file is not None:
            args += ["--json-schema", schema_file.read_text()]
        chosen_model = model or self.default_model
        if chosen_model:
            args += ["--model", chosen_model]
        if self.effort:
            args += ["--effort", self.effort]
        budget = max_budget_usd if max_budget_usd is not None else self.max_budget_usd_per_call
        if budget:
            # Runaway guard only: the docs note spend can pass the cap.
            args += ["--max-budget-usd", f"{budget:.2f}"]
        args += self.extra_args
        return args

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
        model: str | None = None,
        max_budget_usd: float | None = None,
    ) -> LLMResult:
        self.check_no_api_billing_env()
        if self.resolved_command() is None:
            self.preflight()  # raises with install instructions

        with tempfile.TemporaryDirectory(prefix="jobradar-llm-") as tmp:
            tmpdir = Path(tmp)
            sys_file = tmpdir / "system.txt"
            sys_file.write_text(system_prompt)
            schema_file = None
            if schema is not None:
                schema_file = tmpdir / "schema.json"
                schema_file.write_text(json.dumps(schema))

            args = self.build_args(
                system_prompt_file=sys_file,
                schema_file=schema_file,
                model=model,
                max_budget_usd=max_budget_usd,
            )

            # The batch goes in on stdin rather than argv: a 25-job batch is far past
            # comfortable argv limits. (Piped stdin is capped at 10MB.)
            env = dict(os.environ)
            env.setdefault("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")

            try:
                proc = subprocess.run(
                    args,
                    input=user_prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    env=env,
                    cwd=tmpdir,  # nothing project-local should be discoverable
                )
            except subprocess.TimeoutExpired as exc:
                raise LLMError(
                    f"claude -p timed out after {self.timeout_seconds}s"
                ) from exc
            except FileNotFoundError as exc:
                raise BackendUnavailable(f"{self.command!r} not found on PATH") from exc

        return self._parse(proc, model=model or self.default_model or "")

    # ------------------------------------------------------------------ parsing

    def _parse(self, proc: subprocess.CompletedProcess[str], *, model: str) -> LLMResult:
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()

        if not stdout:
            raise LLMError(
                f"claude -p produced no output (exit {proc.returncode}). "
                f"stderr: {stderr[:500] or '(empty)'}"
            )

        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise LLMError(
                f"claude -p returned output that isn't JSON (exit {proc.returncode}): "
                f"{stdout[:500]}"
            ) from exc

        if isinstance(payload, list):  # defensive: some versions wrap in a list
            payload = payload[-1] if payload else {}
        if not isinstance(payload, dict):
            raise LLMError(f"unexpected JSON shape from claude -p: {type(payload).__name__}")

        # `is_error` in the envelope is the authoritative signal. A non-zero exit on its
        # own is not: a run that stops at the turn limit still prints a complete,
        # successful envelope, and failing on the exit code alone threw away good results.
        structured = payload.get("structured_output")
        if payload.get("is_error"):
            raise LLMError(
                f"claude -p reported a failure (exit {proc.returncode}): "
                f"{str(payload.get('result') or payload.get('error') or stderr)[:500]}"
            )
        if proc.returncode != 0:
            if structured is None and not payload.get("result"):
                raise LLMError(
                    f"claude -p exited {proc.returncode} with no usable output. "
                    f"terminal_reason={payload.get('terminal_reason')!r}, "
                    f"stop_reason={payload.get('stop_reason')!r}. "
                    f"stderr: {stderr[:300] or '(empty)'}"
                )
            logger.warning(
                "claude -p exited %d but returned a usable result "
                "(terminal_reason=%r, num_turns=%s) — using it",
                proc.returncode, payload.get("terminal_reason"), payload.get("num_turns"),
            )

        usage = payload.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}

        # `structured_output` is absent when the model produced nothing schema-valid.
        # The caller decides whether that's fatal; we just report it honestly.
        return LLMResult(
            structured=structured,
            text=str(payload.get("result") or ""),
            # An estimate of equivalent API cost. The subscription pays for this call.
            cost_usd=float(payload.get("total_cost_usd") or 0.0),
            cost_is_billed=False,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
            cache_creation_tokens=int(usage.get("cache_creation_input_tokens") or 0),
            model=str(payload.get("model") or model),
            duration_ms=int(payload.get("duration_ms") or 0),
            num_turns=int(payload.get("num_turns") or 0),
            backend=self.name,
            raw=payload,
        )
