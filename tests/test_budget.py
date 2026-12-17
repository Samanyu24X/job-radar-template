"""JSearch request budgeting.

The failure this guards against: the free tier is 200 requests/month, so overspending early
means JSearch silently stops working for the rest of the month. The caps must hold across
runs (via state), and enrichment must come out of the per-run budget rather than on top.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from jobradar.budget import (
    BudgetExhausted,
    JSearchBudget,
    mark_generic_queries_used,
    rotate_generic_queries,
)
from jobradar.config import JSearchSettings, Settings
from jobradar.state import State

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


def _settings(**over) -> JSearchSettings:
    base = {
        "queries": [f"q{i}" for i in range(6)],
        "max_requests_per_month": 180,
        "max_requests_per_run": 5,
        "generic_queries_per_run": 2,
        "employer_queries_per_run": 2,
        "max_enrichment_per_run": 2,
    }
    base.update(over)
    return JSearchSettings(**base)


def _state(tmp_path) -> State:
    return State.load(tmp_path / "state.json")


class TestRealSettings:
    def test_project_settings_fit_the_free_tier(self, settings):
        """5/run x 31 days must stay inside the monthly cap, which is under 200."""
        js = settings.jsearch
        assert js.max_requests_per_month == 180
        assert js.max_requests_per_month < 200
        assert js.max_requests_per_run * 31 <= js.max_requests_per_month
        assert js.max_enrichment_per_run < js.max_requests_per_run

    def test_incoherent_budget_is_rejected(self):
        """A budget that cannot survive a month should fail at startup, not in week three."""
        with pytest.raises(ValidationError) as exc:
            _settings(max_requests_per_run=10, max_requests_per_month=180)
        assert "31 days" in str(exc.value)

    def test_enrichment_cannot_eat_the_whole_run(self):
        with pytest.raises(ValidationError):
            _settings(max_requests_per_run=2, max_enrichment_per_run=2)

    def test_run_cap_above_monthly_cap_is_rejected(self):
        with pytest.raises(ValidationError):
            _settings(max_requests_per_run=50, max_requests_per_month=20)

    def test_old_ten_per_run_default_would_now_fail(self):
        """The value this task replaced: 10/day x 31 = 310 > 200. Must not be settable."""
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "jsearch": {"max_requests_per_run": 10, "max_requests_per_month": 180},
            })


class TestPlanAllocation:
    def test_enrichment_is_reserved_not_added(self, tmp_path):
        budget = JSearchBudget(_settings(), _state(tmp_path), now=NOW)
        plan = budget.plan(["q1", "q2", "q3"], ["A", "B", "C", "D"])
        assert plan.enrichment_reserved == 2
        assert plan.total_planned <= 5
        # 5 total = 2 reserved + 2 generic + 1 employer
        assert len(plan.generic_queries) == 2
        assert len(plan.employer_companies) == 1

    def test_generic_queries_capped_per_run(self, tmp_path):
        budget = JSearchBudget(_settings(), _state(tmp_path), now=NOW)
        plan = budget.plan([f"q{i}" for i in range(6)], [])
        assert len(plan.generic_queries) == 2  # not all six

    def test_employer_queries_capped_per_run(self, tmp_path):
        budget = JSearchBudget(
            _settings(generic_queries_per_run=0), _state(tmp_path), now=NOW
        )
        plan = budget.plan([], [f"C{i}" for i in range(22)])
        assert len(plan.employer_companies) == 2  # not all 22

    def test_run_total_never_exceeds_run_cap(self, tmp_path):
        budget = JSearchBudget(_settings(), _state(tmp_path), now=NOW)
        plan = budget.plan([f"q{i}" for i in range(6)], [f"C{i}" for i in range(22)])
        assert plan.total_planned <= plan.run_cap

    def test_at_least_one_source_query_survives_the_reserve(self, tmp_path):
        """A tiny run budget must still fetch something, not reserve itself to zero."""
        budget = JSearchBudget(
            _settings(max_requests_per_run=2, max_enrichment_per_run=1),
            _state(tmp_path), now=NOW,
        )
        plan = budget.plan(["q1"], ["A"])
        assert plan.source_requests >= 1


class TestMonthlyCap:
    def test_plan_shrinks_as_the_month_fills_up(self, tmp_path):
        state = _state(tmp_path)
        state.add_jsearch_requests(178, NOW)  # 2 left of 180
        budget = JSearchBudget(_settings(), state, now=NOW)
        plan = budget.plan(["q1", "q2"], ["A", "B"])
        assert plan.total_planned <= 2

    def test_hard_cap_stops_everything(self, tmp_path):
        state = _state(tmp_path)
        state.add_jsearch_requests(180, NOW)
        budget = JSearchBudget(_settings(), state, now=NOW)
        plan = budget.plan(["q1", "q2"], ["A", "B"])
        assert plan.is_exhausted
        assert plan.total_planned == 0
        assert "monthly cap reached" in plan.exhausted_reason
        assert not budget.can_spend(1)

    def test_summary_explains_the_stop(self, tmp_path):
        state = _state(tmp_path)
        state.add_jsearch_requests(180, NOW)
        plan = JSearchBudget(_settings(), state, now=NOW).plan(["q"], ["A"])
        assert "skipped" in plan.summary()

    def test_counter_persists_across_runs(self, tmp_path):
        path = tmp_path / "state.json"
        state = State.load(path)
        JSearchBudget(_settings(), state, now=NOW).consume(3)
        state.save()

        reloaded = State.load(path)
        assert reloaded.jsearch_used_this_month(NOW) == 3
        assert reloaded.jsearch_remaining_this_month(180, NOW) == 177

    def test_months_are_independent(self, tmp_path):
        state = _state(tmp_path)
        last_month = NOW - timedelta(days=35)
        state.add_jsearch_requests(180, last_month)
        assert state.jsearch_used_this_month(last_month) == 180
        assert state.jsearch_used_this_month(NOW) == 0
        assert not JSearchBudget(_settings(), state, now=NOW).plan(["q"], ["A"]).is_exhausted

    def test_a_month_of_daily_runs_stays_under_the_free_tier(self, tmp_path):
        """The scenario that matters: 31 consecutive full-budget runs."""
        state = _state(tmp_path)
        s = _settings()
        for day in range(31):
            when = NOW + timedelta(days=day)
            budget = JSearchBudget(s, state, now=when)
            plan = budget.plan([f"q{i}" for i in range(6)], [f"C{i}" for i in range(22)])
            for _ in range(plan.source_requests):
                budget.consume()
            for _ in range(plan.enrichment_reserved):
                if budget.enrichment_remaining():
                    budget.consume(enrichment=True)
        # Every request in November, including the spillover days, stays within the cap.
        used = max(state.jsearch_requests.values())
        assert used <= s.max_requests_per_month
        assert used < 200


class TestMetering:
    def test_consume_decrements_run_budget(self, tmp_path):
        budget = JSearchBudget(_settings(), _state(tmp_path), now=NOW)
        budget.plan(["q1"], ["A"])
        assert budget.remaining_this_run() == 5
        budget.consume(2)
        assert budget.spent_this_run == 2
        assert budget.remaining_this_run() == 3

    def test_overspending_raises(self, tmp_path):
        budget = JSearchBudget(_settings(), _state(tmp_path), now=NOW)
        budget.plan(["q1"], ["A"])
        budget.consume(5)
        with pytest.raises(BudgetExhausted):
            budget.consume(1)

    def test_enrichment_draws_on_the_reserve(self, tmp_path):
        budget = JSearchBudget(_settings(), _state(tmp_path), now=NOW)
        plan = budget.plan(["q1", "q2"], ["A"])
        for _ in range(plan.source_requests):
            budget.consume()
        assert budget.enrichment_remaining() == 2
        budget.consume(enrichment=True)
        assert budget.enrichment_remaining() == 1

    def test_enrichment_beyond_the_reserve_raises(self, tmp_path):
        budget = JSearchBudget(_settings(), _state(tmp_path), now=NOW)
        budget.plan(["q1"], ["A"])
        budget.consume(enrichment=True)
        budget.consume(enrichment=True)
        with pytest.raises(BudgetExhausted):
            budget.consume(enrichment=True)

    def test_enrichment_counts_against_the_monthly_total(self, tmp_path):
        """Enrichment is part of the allowance, not an extra."""
        state = _state(tmp_path)
        budget = JSearchBudget(_settings(), state, now=NOW)
        budget.plan(["q1"], ["A"])
        budget.consume(enrichment=True)
        assert state.jsearch_used_this_month(NOW) == 1

    def test_unused_reserve_is_simply_not_spent(self, tmp_path):
        state = _state(tmp_path)
        budget = JSearchBudget(_settings(), state, now=NOW)
        plan = budget.plan(["q1", "q2"], ["A"])
        for _ in range(plan.source_requests):
            budget.consume()
        assert state.jsearch_used_this_month(NOW) == 3  # not 5


class TestEmployerRotation:
    def test_never_queried_companies_come_first(self, tmp_path):
        state = _state(tmp_path)
        state.mark_employer_queried(["Google", "Apple"], NOW)
        picks = state.employer_rotation(["Google", "Apple", "NVIDIA"], 1)
        assert picks == ["NVIDIA"]

    def test_least_recently_queried_first(self, tmp_path):
        state = _state(tmp_path)
        state.mark_employer_queried(["Google"], NOW - timedelta(days=10))
        state.mark_employer_queried(["Apple"], NOW - timedelta(days=2))
        state.mark_employer_queried(["Meta"], NOW - timedelta(days=5))
        assert state.employer_rotation(["Google", "Apple", "Meta"], 2) == ["Google", "Meta"]

    def test_rotation_is_deterministic(self, tmp_path):
        state = _state(tmp_path)
        names = ["C", "A", "B"]
        assert state.employer_rotation(names, 2) == state.employer_rotation(names, 2)

    def test_rotation_covers_everyone_over_time(self, tmp_path):
        """22 companies at 2/run should all be covered in ~11 runs, none starved."""
        state = _state(tmp_path)
        companies = [f"C{i:02d}" for i in range(22)]
        seen: dict[str, int] = {}
        for run in range(11):
            when = NOW + timedelta(days=run)
            picks = state.employer_rotation(companies, 2)
            for p in picks:
                seen[p] = seen.get(p, 0) + 1
            state.mark_employer_queried(picks, when)
        assert len(seen) == 22
        assert set(seen.values()) == {1}

    def test_second_cycle_repeats_in_the_same_order(self, tmp_path):
        state = _state(tmp_path)
        companies = [f"C{i}" for i in range(4)]
        first_cycle = []
        for run in range(2):
            picks = state.employer_rotation(companies, 2)
            first_cycle += picks
            state.mark_employer_queried(picks, NOW + timedelta(days=run))
        second = state.employer_rotation(companies, 2)
        assert second == first_cycle[:2]

    def test_rotation_ledger_persists(self, tmp_path):
        path = tmp_path / "state.json"
        state = State.load(path)
        state.mark_employer_queried(["Google"], NOW)
        state.save()
        assert "Google" in State.load(path).employer_last_queried

    def test_lag_reports_the_slowest_company(self, tmp_path):
        state = _state(tmp_path)
        state.mark_employer_queried(["A"], NOW - timedelta(days=12))
        state.mark_employer_queried(["B"], NOW)
        assert round(state.employer_rotation_lag_days(["A", "B"], NOW)) == 12

    def test_lag_is_none_until_everyone_has_been_queried(self, tmp_path):
        state = _state(tmp_path)
        state.mark_employer_queried(["A"], NOW)
        assert state.employer_rotation_lag_days(["A", "B"], NOW) is None


class TestGenericQueryRotation:
    def test_generic_queries_rotate_too(self, tmp_path):
        """All six queries should get used across days, not the same two forever."""
        state = _state(tmp_path)
        queries = [f"q{i}" for i in range(6)]
        used: set[str] = set()
        for day in range(3):
            when = NOW + timedelta(days=day)
            picks = rotate_generic_queries(queries, state, 2, now=when)
            used.update(picks)
            mark_generic_queries_used(picks, state, now=when)
        assert used == set(queries)

    def test_generic_rotation_does_not_collide_with_employers(self, tmp_path):
        """Queries and company names share one ledger, so they must be namespaced."""
        state = _state(tmp_path)
        mark_generic_queries_used(["Google"], state, now=NOW)
        # A company literally named like a query text must still be un-queried.
        assert state.employer_rotation(["Google"], 1) == ["Google"]
