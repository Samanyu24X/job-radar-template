"""JSearch request budgeting.

The JSearch free tier is **200 requests per month**, so the real constraint is monthly, not
per-run — a naive 10 requests/day would blow the allowance in three weeks and then fail
silently for the rest of the month. Two caps apply, and every request counts against both:

  `max_requests_per_month` (default 180)  — a hard stop, with headroom for manual runs
  `max_requests_per_run`   (default 5)    — 5 x 31 = 155/month, inside the monthly cap

Within one run the per-run budget is divided, not added to:

  1. **Enrichment is reserved first** (`max_enrichment_per_run`, default 2). Enrichment
     happens late in a run — after screening, to fetch descriptions for the top title-only
     jobs — so its budget has to be set aside up front or the source queries will have
     spent it. Unused reserve is simply not spent.
  2. **Generic keyword queries** (`generic_queries_per_run`, default 2), rotated over
     `jsearch.queries` so all six get used across days rather than two forever.
  3. **Employer queries** get whatever remains (`employer_queries_per_run` as a ceiling),
     rotated least-recently-queried-first across the `ats: other` companies.

The rotation is the point: 22 companies at 2/day costs 2 requests instead of 22, and every
company comes up roughly every 11 days.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .config import JSearchSettings
from .state import State


class BudgetExhausted(RuntimeError):
    """Raised when a request is attempted with no budget left."""


@dataclass
class RunPlan:
    """What one run is allowed to spend, and on what."""

    generic_queries: list[str] = field(default_factory=list)
    employer_companies: list[str] = field(default_factory=list)
    enrichment_reserved: int = 0
    monthly_used: int = 0
    monthly_cap: int = 0
    run_cap: int = 0
    exhausted_reason: str | None = None

    @property
    def source_requests(self) -> int:
        return len(self.generic_queries) + len(self.employer_companies)

    @property
    def total_planned(self) -> int:
        return self.source_requests + self.enrichment_reserved

    @property
    def monthly_remaining(self) -> int:
        return max(0, self.monthly_cap - self.monthly_used)

    @property
    def is_exhausted(self) -> bool:
        return self.exhausted_reason is not None

    def summary(self) -> str:
        """One line for the digest footer and the CLI."""
        if self.is_exhausted:
            return f"JSearch: skipped — {self.exhausted_reason}"
        return (
            f"JSearch: {self.source_requests} source request(s) "
            f"({len(self.generic_queries)} generic, {len(self.employer_companies)} employer) "
            f"+ up to {self.enrichment_reserved} enrichment · "
            f"{self.monthly_used}/{self.monthly_cap} used this month"
        )


class JSearchBudget:
    """Plans and meters JSearch requests for one run.

    Every real request must go through `consume()`, which records it in state so the
    monthly counter survives across runs (the Actions workflow commits state back).
    """

    def __init__(
        self,
        settings: JSearchSettings,
        state: State,
        *,
        now: datetime | None = None,
    ) -> None:
        self.settings = settings
        self.state = state
        self.now = now
        self._spent_this_run = 0
        self._enrichment_reserved = 0
        self._enrichment_spent = 0

    # ------------------------------------------------------------------ planning

    def plan(self, generic_queries: list[str], employer_companies: list[str]) -> RunPlan:
        """Decide what this run may spend. Does not make any requests."""
        s = self.settings
        used = self.state.jsearch_used_this_month(self.now)
        monthly_remaining = self.state.jsearch_remaining_this_month(
            s.max_requests_per_month, self.now
        )

        plan = RunPlan(
            monthly_used=used,
            monthly_cap=s.max_requests_per_month,
            run_cap=s.max_requests_per_run,
        )

        if monthly_remaining <= 0:
            plan.exhausted_reason = (
                f"monthly cap reached ({used}/{s.max_requests_per_month}); "
                f"resets at the start of next month"
            )
            return plan

        run_budget = min(s.max_requests_per_run, monthly_remaining)

        # 1. Reserve enrichment first — it is spent late in the run, so if the source
        #    queries take the whole budget there is nothing left to enrich with.
        #    Never reserve so much that no source query can run.
        reserve = min(s.max_enrichment_per_run, max(0, run_budget - 1))
        plan.enrichment_reserved = reserve
        self._enrichment_reserved = reserve
        available = run_budget - reserve

        # 2. Generic keyword queries, rotated so all of `queries` get used over time.
        n_generic = min(s.generic_queries_per_run, available, len(generic_queries))
        plan.generic_queries = generic_queries[:n_generic]
        available -= n_generic

        # 3. Employer queries take what's left, up to their own ceiling.
        n_employer = min(s.employer_queries_per_run, available, len(employer_companies))
        plan.employer_companies = employer_companies[:n_employer]

        return plan

    # ------------------------------------------------------------------ metering

    @property
    def spent_this_run(self) -> int:
        return self._spent_this_run

    def remaining_this_run(self) -> int:
        run_budget = min(
            self.settings.max_requests_per_run,
            self.state.jsearch_remaining_this_month(
                self.settings.max_requests_per_month, self.now
            ),
        )
        return max(0, run_budget - self._spent_this_run)

    def enrichment_remaining(self) -> int:
        """How many enrichment lookups are still allowed.

        Bounded by the reserve, by the per-run budget and by the monthly cap — enrichment
        is part of the same allowance, never an addition to it.
        """
        return max(
            0,
            min(
                self._enrichment_reserved - self._enrichment_spent,
                self.remaining_this_run(),
            ),
        )

    def can_spend(self, count: int = 1) -> bool:
        return self.remaining_this_run() >= count

    def consume(self, count: int = 1, *, enrichment: bool = False) -> None:
        """Record `count` requests as spent. Call this for every request actually made.

        Counted even when the request fails, because a failed call still counts against
        the provider's quota.
        """
        if count <= 0:
            return
        if enrichment and self.enrichment_remaining() < count:
            raise BudgetExhausted(
                f"no enrichment budget left (reserved {self._enrichment_reserved}, "
                f"spent {self._enrichment_spent})"
            )
        if not enrichment and not self.can_spend(count):
            raise BudgetExhausted(
                f"JSearch run budget exhausted ({self._spent_this_run} spent, "
                f"{self.state.jsearch_used_this_month(self.now)} used this month)"
            )
        self._spent_this_run += count
        if enrichment:
            self._enrichment_spent += count
        self.state.add_jsearch_requests(count, self.now)


def rotate_generic_queries(
    queries: list[str], state: State, count: int, *, now: datetime | None = None
) -> list[str]:
    """Pick the next generic queries, least-recently-used first.

    Reuses the employer rotation ledger keyed by `query:<text>`, so the same
    oldest-first logic (and the same state file) covers both without a second mechanism.
    """
    if count <= 0 or not queries:
        return []
    keys = [f"query:{q}" for q in queries]
    chosen = state.employer_rotation(keys, count)
    return [key.removeprefix("query:") for key in chosen]


def mark_generic_queries_used(
    queries: list[str], state: State, *, now: datetime | None = None
) -> None:
    state.mark_employer_queried([f"query:{q}" for q in queries], now)
