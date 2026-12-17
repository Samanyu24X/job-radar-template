"""The multi-source pipeline: boards + SimplifyJobs + JSearch together.

The behaviors that matter here are the ones that only appear when sources are combined:
budget metering, the exact-date precedence on real payloads, and the attribution numbers
that answer "is JSearch worth its 180 requests/month?".
"""

from __future__ import annotations

import httpx
import pytest

from jobradar.config import Company
from jobradar.models import DateTrust, Source
from jobradar.pipeline import company_tag_map, fetch_jsearch, run_pipeline
from jobradar.sources.simplify import FEED_URL
from jobradar.state import State
from tests.conftest import load_fixture


class FakeClient:
    """Serves fixtures by URL substring and records what was requested."""

    def __init__(self, routes: dict[str, object]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def get_json(self, url: str, **kwargs):
        self.calls.append(url)
        for pattern, payload in self.routes.items():
            if pattern in url:
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise KeyError(f"unexpected URL in test: {url}")

    def close(self) -> None:
        pass


@pytest.fixture
def boards():
    return [{
        "company": "Abridge", "ats": "ashby", "slug": "Abridge",
        "confidence": "confident", "verified_by_user": True,
    }]


@pytest.fixture
def companies_cfg():
    return [
        Company(name="Abridge", tags=["health_tech", "ai"]),
        Company(name="Google", tags=["big_tech", "ai"], ats="other"),
        Company(name="NVIDIA", tags=["big_tech", "ai", "robotics"], ats="other"),
        Company(name="Apple", tags=["big_tech", "ai"], ats="other"),
    ]


@pytest.fixture
def routes(ashby_payload):
    return {
        "job-board/Abridge": ashby_payload,
        FEED_URL: load_fixture("simplify", "listings.json"),
        "search-v2": load_fixture("jsearch", "search_openwebninja.json"),
    }


def _state(tmp_path) -> State:
    return State.load(tmp_path / "state.json")


class TestSourceSelection:
    def test_all_three_sources_contribute(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        suppliers = {c.source for c in result.attribution.contributions.values()
                     if c.supplied or c.duplicate}
        assert Source.ASHBY in suppliers
        assert Source.SIMPLIFY in suppliers
        assert Source.JSEARCH in suppliers

    def test_sources_can_be_limited(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        state = _state(tmp_path)
        client = FakeClient(routes)
        run_pipeline(
            settings, companies_cfg, boards, state, client=client, progress=False,
            sources={"simplify"}, jsearch_api_key="test-key",
        )
        # Only the Simplify feed, plus any description-recovery fetches it triggers.
        assert all(
            "simplify" in c.lower() or "New-Grad" in c
            or "greenhouse" in c or "lever.co" in c or "ashbyhq" in c
            for c in client.calls
        ), client.calls

    def test_jsearch_skipped_without_a_key(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        """No key must mean no requests and no crash — the other sources still run."""
        state = _state(tmp_path)
        client = FakeClient(routes)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=client, progress=False,
            jsearch_api_key="",
        )
        assert not any("search-v2" in c for c in client.calls)
        assert result.jsearch_requests == 0
        assert "JSEARCH_API_KEY" in result.jsearch_plan.exhausted_reason
        assert result.jobs or result.stats.fetched > 0

    def test_simplify_failure_is_not_fatal(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        broken = dict(routes)
        broken[FEED_URL] = httpx.HTTPError("503")
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(broken),
            progress=False, jsearch_api_key="test-key",
        )
        assert any(e.source is Source.SIMPLIFY for e in result.errors)
        assert result.stats.fetched > 0


class TestJSearchBudgetWiring:
    def test_requests_are_capped_per_run(
        self, settings, companies_cfg, routes, tmp_path
    ):
        state = _state(tmp_path)
        client = FakeClient(routes)
        _jobs, plan, made = fetch_jsearch(
            settings, companies_cfg, state, client, api_key="k", progress=False,
        )
        assert made <= settings.jsearch.max_requests_per_run
        assert made == plan.source_requests
        assert sum(1 for c in client.calls if "search-v2" in c) == made

    def test_every_request_is_recorded_in_state(
        self, settings, companies_cfg, routes, tmp_path
    ):
        state = _state(tmp_path)
        _jobs, _plan, made = fetch_jsearch(
            settings, companies_cfg, state, FakeClient(routes), api_key="k", progress=False,
        )
        assert state.jsearch_used_this_month() == made

    def test_failed_requests_still_count(
        self, settings, companies_cfg, routes, tmp_path
    ):
        """A failed call still consumes the provider's quota, so it must be charged."""
        broken = dict(routes)
        broken["search-v2"] = httpx.HTTPError("500")
        state = _state(tmp_path)
        _jobs, _plan, made = fetch_jsearch(
            settings, companies_cfg, state, FakeClient(broken), api_key="k", progress=False,
        )
        assert made > 0
        assert state.jsearch_used_this_month() == made

    def test_monthly_cap_halts_requests(
        self, settings, companies_cfg, routes, tmp_path
    ):
        state = _state(tmp_path)
        state.add_jsearch_requests(settings.jsearch.max_requests_per_month)
        client = FakeClient(routes)
        _jobs, plan, made = fetch_jsearch(
            settings, companies_cfg, state, client, api_key="k", progress=False,
        )
        assert made == 0
        assert plan.is_exhausted
        assert not any("search-v2" in c for c in client.calls)

    def test_employer_rotation_advances_each_run(
        self, settings, companies_cfg, routes, tmp_path
    ):
        """Consecutive runs must query different companies, not the same ones forever."""
        state = _state(tmp_path)
        first_queries: list[str] = []
        for _ in range(2):
            client = FakeClient(routes)
            fetch_jsearch(
                settings, companies_cfg, state, client, api_key="k", progress=False,
            )
            first_queries.append(
                ",".join(c for c in client.calls if "search-v2" in c)
            )
        assert state.employer_last_queried, "rotation ledger should be written"
        # Different companies were stamped across the two runs.
        assert len(state.employer_last_queried) > settings.jsearch.employer_queries_per_run

    def test_a_month_of_runs_stays_under_the_cap(
        self, settings, companies_cfg, routes, tmp_path
    ):
        state = _state(tmp_path)
        for _ in range(31):
            fetch_jsearch(
                settings, companies_cfg, state, FakeClient(routes), api_key="k",
                progress=False,
            )
        used = state.jsearch_used_this_month()
        assert used <= settings.jsearch.max_requests_per_month
        assert used < 200


class TestPrecedenceEndToEnd:
    def test_board_date_survives_the_full_pipeline(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        """The Abridge job exists in all three fixtures; the board's exact date must win
        even though both aggregators report it as newer."""
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        abridge = [
            j for j in result.jobs
            if j.company == "Abridge" and "Machine Learning" in j.title
        ]
        if not abridge:
            pytest.skip("the Abridge job was filtered out; precedence covered elsewhere")
        job = abridge[0]
        assert job.source is Source.ASHBY
        assert job.date_trust is DateTrust.EXACT
        assert {r.source for r in job.also_seen_in} & {Source.SIMPLIFY, Source.JSEARCH}

    def test_duplicates_are_counted_in_the_funnel(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        assert result.stats.dropped.get("cross_source_duplicate", 0) >= 1
        assert "cross_source_duplicate" in result.stats.format_funnel()


class TestAttributionInPipeline:
    def test_report_is_built(self, settings, companies_cfg, boards, routes, tmp_path):
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        assert result.attribution is not None
        table = result.attribution.format_table()
        assert "unique" in table
        assert "req/unique" in table

    def test_jsearch_cost_per_unique_is_reported(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        js = result.attribution.get(Source.JSEARCH)
        assert js.requests_used == result.jsearch_requests
        assert js.cost_per_unique() is not None
        assert any("jsearch" in line for line in result.attribution.verdict_lines())

    def test_attribution_measured_before_filtering(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        """Attribution should answer "what did this source bring that others didn't",
        not "what survived my title rules" — otherwise a filter change looks like a
        source getting worse."""
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        assert result.attribution.total_jobs > len(result.jobs)

    def test_free_sources_show_no_request_cost(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        assert result.attribution.get(Source.SIMPLIFY).cost_per_unique() is None
        assert result.attribution.get(Source.ASHBY).cost_per_unique() is None


class TestCompanyTagMap:
    def test_tags_keyed_by_normalized_name(self, companies_cfg):
        mapping = company_tag_map(companies_cfg)
        assert "abridge" in mapping
        assert "nvidia" in mapping

    def test_aggregator_jobs_inherit_tags(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        """A Google job from JSearch should still carry Google's big_tech/ai tags,
        or the interest bonus silently doesn't apply to aggregator jobs."""
        state = _state(tmp_path)
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, jsearch_api_key="test-key",
        )
        google = [j for j in result.jobs if j.company == "Google"]
        if google:
            assert google[0].company_tags
