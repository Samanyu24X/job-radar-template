"""The LLM budget: a monthly dollar ceiling, with call caps behind it.

The primary instrument is `llm.usage.monthly_credit_usd` — the monthly spend limit from
claude.ai Settings → Usage. Cumulative `total_cost_usd` accumulates in state and is
measured against it, warning at 50% and stopping the LLM stages at 80% so the remainder is
left for manual re-runs.

Why 80% and not 100%: the docs call `total_cost_usd` "a client-side estimate, not
authoritative billing data", computed from a locally bundled price table, and say it "can
drift from what you are actually billed". A ceiling built on an estimate needs slack, and
there is no documented way to read a Pro/Max balance programmatically to true it up.

The call caps remain as a second line: they still work when `monthly_credit_usd` is unset
(0), and they catch a runaway loop that somehow produces cheap calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .config import Settings
from .state import State


@dataclass
class BudgetStatus:
    """Where the month stands, and whether another call is allowed."""

    #: Dollars
    used_usd: float = 0.0
    credit_usd: float = 0.0
    warn_usd: float = 0.0
    stop_usd: float = 0.0
    dollar_budget_active: bool = False

    #: Calls
    calls_used_month: int = 0
    calls_cap_month: int = 0
    calls_used_run: int = 0
    calls_cap_run: int = 0

    #: Verdicts
    should_warn: bool = False
    stop_reason: str | None = None

    @property
    def fraction_used(self) -> float:
        if not self.dollar_budget_active:
            return 0.0
        return self.used_usd / self.credit_usd if self.credit_usd else 0.0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.credit_usd - self.used_usd)

    @property
    def can_call(self) -> bool:
        return self.stop_reason is None

    def footer_line(self) -> str:
        """The usage line for the digest footer."""
        if self.dollar_budget_active:
            core = (
                f"LLM budget: ${self.used_usd:.2f} of ${self.credit_usd:.2f} this month "
                f"({self.fraction_used * 100:.0f}%), {self.calls_used_month} call(s)"
            )
        else:
            core = (
                f"LLM usage: {self.calls_used_month}/{self.calls_cap_month} call(s) this "
                f"month, ${self.used_usd:.2f} estimated "
                f"(set llm.usage.monthly_credit_usd for a dollar budget)"
            )
        if self.stop_reason:
            return f"{core} — STOPPED: {self.stop_reason}"
        if self.should_warn:
            return (
                f"{core} — past {self.warn_usd:.2f} warning threshold; LLM stages stop at "
                f"${self.stop_usd:.2f}"
            )
        return core

    def describe(self) -> str:
        lines = [
            f"  month so far......... ${self.used_usd:.4f} estimated, "
            f"{self.calls_used_month} call(s)",
        ]
        if self.dollar_budget_active:
            lines += [
                f"  monthly credit....... ${self.credit_usd:.2f}",
                f"  warn at {self.warn_usd:>12.2f}  ({self.warn_usd / self.credit_usd * 100:.0f}%)",
                f"  stop at {self.stop_usd:>12.2f}  "
                f"({self.stop_usd / self.credit_usd * 100:.0f}%)",
                f"  remaining............ ${self.remaining_usd:.2f}",
            ]
        else:
            lines.append(
                "  monthly credit....... not set (dollar budget inactive; call caps only)"
            )
        lines.append(
            f"  call caps............ {self.calls_cap_run}/run, {self.calls_cap_month}/month"
        )
        return "\n".join(lines)


def budget_status(
    settings: Settings,
    state: State,
    *,
    calls_this_run: int = 0,
    now: datetime | None = None,
) -> BudgetStatus:
    """Evaluate the budget. Call this before every LLM call."""
    usage = settings.llm.usage
    credit = usage.monthly_credit_usd
    active = credit > 0

    status = BudgetStatus(
        used_usd=state.llm_estimated_usd_this_month(now),
        credit_usd=credit,
        warn_usd=credit * usage.warn_at_fraction if active else 0.0,
        stop_usd=credit * usage.stop_at_fraction if active else 0.0,
        dollar_budget_active=active,
        calls_used_month=state.llm_calls_this_month(now),
        calls_cap_month=usage.max_calls_per_month,
        calls_used_run=calls_this_run,
        calls_cap_run=usage.max_calls_per_run,
    )

    # Primary: the dollar ceiling.
    if active:
        if status.used_usd >= status.stop_usd:
            status.stop_reason = (
                f"monthly LLM budget {usage.stop_at_fraction * 100:.0f}% threshold "
                f"reached (${status.used_usd:.2f} of ${credit:.2f}); the rest is reserved "
                f"for manual re-runs. Raise llm.usage.monthly_credit_usd or wait for the "
                f"month to roll over."
            )
            return status
        if status.used_usd >= status.warn_usd:
            status.should_warn = True

    # Secondary: call caps.
    if status.calls_used_run >= usage.max_calls_per_run:
        status.stop_reason = (
            f"per-run call cap reached ({usage.max_calls_per_run})"
        )
        return status
    if status.calls_used_month >= usage.max_calls_per_month:
        status.stop_reason = (
            f"monthly call cap reached ({usage.max_calls_per_month}); resets next month"
        )
        return status

    return status
