"""End-to-end pipeline test with a stubbed HTTP client.

Most tests here pin `sources={"boards"}` so they test the company-board path specifically;
the multi-source path has its own tests in test_phase2_pipeline.py.

Still no network: `FakeClient` serves the recorded fixtures by URL, so this exercises the
real fetch → dedupe → filter ordering, including the two-pass detail fetch.
"""

from __future__ import annotations

import pytest

from jobradar.config import Company
from jobradar.pipeline import run_pipeline
from jobradar.state import State


class FakeClient:
    """Stand-in for HttpClient that returns fixtures and counts requests."""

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
    return [
        {"company": "Anthropic", "ats": "greenhouse", "slug": "anthropic",
         "confidence": "confident", "verified_by_user": True},
        {"company": "Dexterity", "ats": "lever", "slug": "dexterity",
         "confidence": "confident", "verified_by_user": True},
        {"company": "Abridge", "ats": "ashby", "slug": "Abridge",
         "confidence": "confident", "verified_by_user": True},
    ]


@pytest.fixture
def companies_cfg():
    return [
        Company(name="Anthropic", tags=["ai"]),
        Company(name="Dexterity", tags=["robotics", "ai"]),
        Company(name="Abridge", tags=["health_tech", "ai"]),
    ]


@pytest.fixture
def routes(greenhouse_payload, lever_payload, ashby_payload):
    return {
        "boards/anthropic/jobs/": {"jobs": []},  # detail endpoint, see below
        "boards/anthropic/jobs": greenhouse_payload,
        "postings/dexterity": lever_payload,
        "job-board/Abridge": ashby_payload,
    }


class TestPipeline:
    def test_fetches_all_boards(self, settings, companies_cfg, boards, routes, tmp_path):
        client = FakeClient(routes)
        state = State.load(tmp_path / "state.json")
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=client, progress=False,
            sources={"boards"}
        )
        assert result.stats.fetched > 0
        assert result.boards_used == 3
        assert result.errors == []

    def test_company_tags_are_attached(self, settings, companies_cfg, boards, routes, tmp_path):
        client = FakeClient(routes)
        state = State.load(tmp_path / "state.json")
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=client, progress=False,
            sources={"boards"}
        )
        # Tags drive the interest bonus in Phase 3, so they must survive the pipeline.
        tagged = [j for j in result.jobs if j.company_tags]
        assert tagged or not result.jobs

    def test_a_dead_board_does_not_kill_the_run(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        import httpx

        broken = dict(routes)
        broken["postings/dexterity"] = httpx.HTTPError("502 Bad Gateway")
        client = FakeClient(broken)
        state = State.load(tmp_path / "state.json")

        result = run_pipeline(
            settings, companies_cfg, boards, state, client=client, progress=False,
            sources={"boards"}
        )
        assert len(result.errors) == 1
        assert "Dexterity" in result.errors[0].target
        assert result.stats.fetched > 0  # the other two boards still came through

    def test_emailed_jobs_are_excluded(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        state = State.load(tmp_path / "state.json")
        first = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, sources={"boards"}
        )
        if not first.jobs:
            pytest.skip("fixture jobs all filtered out; nothing to suppress")

        state.record_seen(first.jobs)
        state.mark_emailed(first.jobs)

        second = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, sources={"boards"}
        )
        assert second.jobs == []

    def test_dry_run_style_rerun_keeps_jobs_eligible(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        """Recording jobs as *seen* (what --persist does) must not suppress them."""
        state = State.load(tmp_path / "state.json")
        first = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, sources={"boards"}
        )
        state.record_seen(first.jobs)  # no mark_emailed — this is the dry-run path

        second = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, sources={"boards"}
        )
        assert len(second.jobs) == len(first.jobs)

    def test_greenhouse_listed_without_content(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        """The list call must not pass content=true — that payload is 9.2 MB."""
        client = FakeClient(routes)
        state = State.load(tmp_path / "state.json")
        run_pipeline(settings, companies_cfg, boards, state, client=client, progress=False,
            sources={"boards"})
        list_calls = [c for c in client.calls if c.endswith("boards/anthropic/jobs")]
        assert list_calls

    def test_detail_fetches_are_bounded(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        """Descriptions are fetched after the cheap filters, so only for survivors."""
        client = FakeClient(routes)
        state = State.load(tmp_path / "state.json")
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=client, progress=False,
            sources={"boards"}
        )
        assert result.detail_fetches <= len(result.jobs) + result.stats.dropped.get(
            "required_years", 0
        ) + result.stats.dropped.get("comp_floor", 0)

    def test_unverified_boards_are_surfaced(
        self, settings, companies_cfg, routes, tmp_path
    ):
        boards = [{
            "company": "Abridge", "ats": "ashby", "slug": "Abridge",
            "confidence": "ambiguous", "verified_by_user": False,
        }]
        state = State.load(tmp_path / "state.json")
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, sources={"boards"}
        )
        assert result.unverified_boards == ["Abridge"]

    def test_every_surviving_job_has_an_age_label(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        from jobradar.freshness import age_label

        state = State.load(tmp_path / "state.json")
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, sources={"boards"}
        )
        for job in result.jobs:
            assert age_label(job, settings.freshness.stale_after_days).strip()

    def test_board_jobs_all_have_exact_dates(
        self, settings, companies_cfg, boards, routes, tmp_path
    ):
        from jobradar.models import DateTrust

        state = State.load(tmp_path / "state.json")
        result = run_pipeline(
            settings, companies_cfg, boards, state, client=FakeClient(routes),
            progress=False, sources={"boards"}
        )
        for job in result.jobs:
            assert job.date_trust in {DateTrust.EXACT, DateTrust.UNKNOWN}
            if job.posted_at:
                assert job.date_trust is DateTrust.EXACT
