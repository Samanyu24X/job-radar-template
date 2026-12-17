"""Phase 2 sources: SimplifyJobs and JSearch, plus cross-source precedence.

The Simplify fixture is real data trimmed from the live feed. The JSearch fixtures are
**doc-derived**, not recorded: the base URL and auth header sit behind an account login, so
no live call was possible. `jobradar jsearch-check --save-fixture` replaces them with a real
response once the key exists, and these tests should be re-run against it.
"""

from __future__ import annotations

import pytest

from jobradar.attribution import build_report
from jobradar.freshness import dedupe_by_fingerprint, dedupe_with_stats, humanize_age
from jobradar.models import CompanyTag, DateTrust, Source
from jobradar.sources.ashby import AshbySource
from jobradar.sources.jsearch import (
    JSearchContractError,
    JSearchSource,
    employer_query,
    find_jobs_array,
)
from jobradar.sources.simplify import SimplifySource, degrees_disqualify
from tests.conftest import load_fixture


@pytest.fixture
def simplify_payload():
    return load_fixture("simplify", "listings.json")


@pytest.fixture
def jsearch_payload():
    return load_fixture("jsearch", "search_openwebninja.json")


class TestSimplifyDegrees:
    def test_phd_only_is_dropped(self):
        assert degrees_disqualify(["PhD"]) is not None

    def test_bachelors_or_masters_is_kept(self):
        assert degrees_disqualify(["Bachelor's"]) is None
        assert degrees_disqualify(["Master's"]) is None
        assert degrees_disqualify(["Bachelor's", "Master's"]) is None

    def test_masters_plus_phd_is_kept(self):
        """64 live listings say Master's OR PhD — the candidate qualifies."""
        assert degrees_disqualify(["Master's", "PhD"]) is None

    def test_unknown_degrees_are_kept(self):
        """528 of 3,124 active listings have no degrees data — don't guess against them."""
        assert degrees_disqualify([]) is None
        assert degrees_disqualify(None) is None

    def test_reason_names_the_degrees(self):
        reason = degrees_disqualify(["PhD"])
        assert "PhD" in reason

    def test_case_insensitive(self):
        assert degrees_disqualify(["master's"]) is None
        assert degrees_disqualify(["bachelors"]) is None


class TestSimplifySource:
    def test_parses_real_feed(self, simplify_payload):
        jobs = SimplifySource.parse(simplify_payload)
        assert jobs
        for job in jobs:
            assert job.source is Source.SIMPLIFY
            assert job.company and job.title and job.url

    def test_inactive_listings_are_skipped(self, simplify_payload):
        inactive_ids = {
            str(e["id"]) for e in simplify_payload if e.get("active") is False
        }
        assert inactive_ids, "fixture should contain an inactive listing"
        parsed_ids = {j.source_id for j in SimplifySource.parse(simplify_payload)}
        assert not (parsed_ids & inactive_ids)

    def test_phd_only_listings_are_skipped(self, simplify_payload):
        phd_ids = {
            str(e["id"]) for e in simplify_payload
            if (e.get("degrees") or []) == ["PhD"]
        }
        assert phd_ids, "fixture should contain a PhD-only listing"
        parsed_ids = {j.source_id for j in SimplifySource.parse(simplify_payload)}
        assert not (parsed_ids & phd_ids)

    def test_everything_is_title_only(self, simplify_payload):
        """The feed has no description field at all — these can never be deep-analyzed
        on their own merits, only after enrichment."""
        for job in SimplifySource.parse(simplify_payload):
            assert job.description_text == ""
            assert job.description_missing

    def test_dates_are_fuzzy(self, simplify_payload):
        for job in SimplifySource.parse(simplify_payload):
            if job.posted_at:
                assert job.date_trust is DateTrust.FUZZY

    def test_takes_the_earlier_of_posted_and_updated(self):
        """A repost must not read as fresh: take the older timestamp."""
        payload = [{
            "id": "x1", "title": "Software Engineer", "company_name": "Acme",
            "active": True, "is_visible": True, "degrees": ["Bachelor's"],
            "locations": ["San Francisco, CA"],
            "url": "https://example.com/x1",
            "date_posted": 1769559847,     # older
            "date_updated": 1795939200,    # newer (re-scraped)
        }]
        job = SimplifySource.parse(payload)[0]
        assert job.posted_at_source == "date_posted"
        assert job.posted_at.year == 2026
        assert job.posted_at.month == 1  # the older date, not November

    def test_fuzzy_age_is_rendered_with_a_tilde(self, simplify_payload, now):
        jobs = [j for j in SimplifySource.parse(simplify_payload) if j.posted_at]
        assert jobs
        assert humanize_age(jobs[0], now=now).startswith("posted ~") or "first seen" in (
            humanize_age(jobs[0], now=now)
        )

    def test_company_tags_are_attached_by_normalized_name(self, simplify_payload):
        """A Simplify listing for a target company should still get its interest bonus."""
        tags = {"abridge": [CompanyTag.HEALTH_TECH, CompanyTag.AI]}
        jobs = SimplifySource.parse(simplify_payload, company_tags=tags)
        abridge = [j for j in jobs if j.company == "Abridge"]
        assert abridge
        assert CompanyTag.HEALTH_TECH in abridge[0].company_tags

    def test_multi_location_is_split(self, simplify_payload):
        jobs = SimplifySource.parse(simplify_payload)
        multi = [j for j in jobs if len(j.locations) > 1]
        assert multi, "fixture should contain a multi-location listing"

    def test_non_us_is_detected(self, simplify_payload):
        jobs = SimplifySource.parse(simplify_payload)
        assert any(j.is_us is False for j in jobs)

    def test_entries_missing_required_fields_are_skipped(self):
        assert SimplifySource.parse([{"id": "1"}, {"title": "x"}, {}]) == []

    def test_missing_url_is_skipped(self):
        """No link means nothing to apply to."""
        payload = [{
            "id": "x", "title": "Software Engineer", "company_name": "Acme",
            "active": True, "degrees": ["Bachelor's"], "locations": ["SF"], "url": "",
        }]
        assert SimplifySource.parse(payload) == []


class TestJSearchEnvelope:
    def test_finds_jobs_under_data(self, jsearch_payload):
        jobs, path = find_jobs_array(jsearch_payload)
        assert path == "data"
        assert len(jobs) == 7

    def test_finds_jobs_in_the_alternate_envelope(self):
        """The Apify mirror's example nests results under dataResults.jobs."""
        payload = load_fixture("jsearch", "search_alt_envelope.json")
        jobs, path = find_jobs_array(payload)
        assert path == "dataResults.jobs"
        assert len(jobs) == 1

    def test_handles_a_bare_array(self):
        jobs, path = find_jobs_array([{"job_id": "1", "job_title": "x"}])
        assert len(jobs) == 1
        assert "array" in path

    def test_unknown_envelope_raises_a_useful_error(self):
        """The envelope is the unverified part of the contract, so the error must name
        what was actually received rather than throwing a bare KeyError."""
        payload = load_fixture("jsearch", "error_bad_key.json")
        with pytest.raises(JSearchContractError) as exc:
            find_jobs_array(payload)
        message = str(exc.value)
        assert "message" in message and "status" in message  # the real keys
        assert "jsearch-check" in message  # tells you how to fix it

    def test_explicit_jobs_path_overrides_sniffing(self, jsearch_payload):
        jobs = JSearchSource.parse(jsearch_payload, jobs_path="data")
        assert len(jobs) == 7


class TestJSearchParsing:
    def test_parses_doc_shaped_payload(self, jsearch_payload):
        jobs = JSearchSource.parse(jsearch_payload)
        assert len(jobs) == 7
        job = jobs[0]
        assert job.source is Source.JSEARCH
        assert job.company == "Google"
        assert job.title == "Software Engineer, New Grad"
        assert job.location_raw == "Mountain View, CA"
        assert job.description_text

    def test_dates_are_fuzzy_not_exact(self, jsearch_payload):
        """An aggregator timestamp reflects indexing, not publication (SPEC §3.1)."""
        for job in JSearchSource.parse(jsearch_payload):
            if job.posted_at:
                assert job.date_trust is DateTrust.FUZZY
                assert job.posted_at_source in {
                    "job_posted_at_datetime_utc", "job_posted_at_timestamp",
                }

    def test_relative_date_string_is_never_parsed_into_a_date(self, jsearch_payload):
        """"recently" / "2 days ago" must not become a timestamp."""
        jobs = {j.source_id: j for j in JSearchSource.parse(jsearch_payload)}
        assert jobs["nodate1"].posted_at is None
        assert jobs["nodate1"].date_trust is DateTrust.UNKNOWN

    def test_annual_salary_is_parsed(self, jsearch_payload):
        jobs = {j.source_id: j for j in JSearchSource.parse(jsearch_payload)}
        job = jobs["salary1"]
        assert job.comp_min == 148_000
        assert job.comp_max == 218_000

    def test_hourly_salary_is_discarded(self, jsearch_payload):
        """$55-70/hour is not an annual base; keeping it would trip the comp floor."""
        jobs = {j.source_id: j for j in JSearchSource.parse(jsearch_payload)}
        job = jobs["hourly1"]
        assert job.comp_min is None
        assert job.comp_max is None

    def test_remote_without_location_still_resolves(self, jsearch_payload):
        jobs = {j.source_id: j for j in JSearchSource.parse(jsearch_payload)}
        job = jobs["remote1"]
        assert job.is_remote is True
        assert job.location_raw

    def test_non_us_is_detected(self, jsearch_payload):
        jobs = {j.source_id: j for j in JSearchSource.parse(jsearch_payload)}
        assert jobs["nonus1"].is_us is False

    def test_entries_without_identity_are_skipped(self):
        payload = {"data": [{"job_title": "No id"}, {"job_id": "x"}, {}]}
        assert JSearchSource.parse(payload) == []

    def test_fetch_requires_the_budget_path(self):
        """fetch() must not exist as an unmetered back door around the 180/month cap."""
        source = JSearchSource(provider=None, api_key="k")
        with pytest.raises(NotImplementedError) as exc:
            source.fetch()
        assert "budget" in str(exc.value)

    def test_employer_query_shape(self):
        assert employer_query("NVIDIA") == "NVIDIA new grad software engineer"


class TestCrossSourcePrecedenceWithRealPayloads:
    """The §3.1 rule on real data: the same job from a board and both aggregators."""

    def _all_three(self, ashby_payload, simplify_payload, jsearch_payload):
        board = AshbySource.parse(
            ashby_payload, slug="Abridge", company_name="Abridge",
        )
        simplify = SimplifySource.parse(simplify_payload)
        jsearch = JSearchSource.parse(jsearch_payload)
        return board, simplify, jsearch

    def test_the_three_records_share_a_fingerprint(
        self, ashby_payload, simplify_payload, jsearch_payload
    ):
        board, simplify, jsearch = self._all_three(
            ashby_payload, simplify_payload, jsearch_payload
        )
        target = board[0]  # Member of Technical Staff, Machine Learning
        sj = [j for j in simplify if j.source_id == "dupe-of-abridge-mts-ml"]
        js = [j for j in jsearch if j.source_id == "dupe-abridge"]
        assert sj and js
        assert sj[0].fingerprint == target.fingerprint
        assert js[0].fingerprint == target.fingerprint

    def test_board_record_wins_against_both_aggregators(
        self, ashby_payload, simplify_payload, jsearch_payload
    ):
        board, simplify, jsearch = self._all_three(
            ashby_payload, simplify_payload, jsearch_payload
        )
        target = board[0]
        sj = next(j for j in simplify if j.source_id == "dupe-of-abridge-mts-ml")
        js = next(j for j in jsearch if j.source_id == "dupe-abridge")

        # Aggregators first, so the board record has to win on merit, not on order.
        merged_all = dedupe_by_fingerprint([sj, js, target])
        merged = next(j for j in merged_all if j.fingerprint == target.fingerprint)

        assert merged.source is Source.ASHBY
        assert merged.date_trust is DateTrust.EXACT
        assert merged.posted_at == target.posted_at
        assert {ref.source for ref in merged.also_seen_in} == {
            Source.SIMPLIFY, Source.JSEARCH,
        }

    def test_merged_job_is_no_longer_title_only(
        self, ashby_payload, simplify_payload, jsearch_payload
    ):
        """A Simplify title-only job that also exists on a board inherits the description,
        which is exactly how it earns a deep-analysis slot without an enrichment call."""
        board, simplify, _ = self._all_three(
            ashby_payload, simplify_payload, jsearch_payload
        )
        target = board[0]
        sj = next(j for j in simplify if j.source_id == "dupe-of-abridge-mts-ml")
        assert sj.description_missing

        merged_all = dedupe_by_fingerprint([sj, target])
        merged = next(j for j in merged_all if j.fingerprint == target.fingerprint)
        assert not merged.description_missing


class TestAttribution:
    def test_unique_contribution_is_counted(
        self, ashby_payload, simplify_payload, jsearch_payload
    ):
        board = AshbySource.parse(ashby_payload, slug="Abridge", company_name="Abridge")
        simplify = SimplifySource.parse(simplify_payload)
        jsearch = JSearchSource.parse(jsearch_payload)

        raw = board + simplify + jsearch
        deduped, discarded = dedupe_with_stats(raw)
        report = build_report(
            deduped,
            top_n_jobs=deduped[:3],
            merged_duplicates=len(raw) - len(deduped),
            requests_by_source={Source.JSEARCH: 3},
            discarded_by_source=discarded,
        )

        ashby_c = report.get(Source.ASHBY)
        js_c = report.get(Source.JSEARCH)

        # The Abridge job came from all three: the board record won, so Ashby supplied it
        # but cannot claim it as unique, and JSearch logs it as a duplicate.
        assert js_c.duplicate >= 1
        assert ashby_c.supplied > ashby_c.unique, (
            "the shared Abridge job should count as supplied-but-not-unique for Ashby"
        )

        # JSearch's own jobs (Google, NVIDIA, Microsoft, Apple...) are unique to it.
        assert js_c.unique >= 4
        assert js_c.unique < js_c.supplied + js_c.duplicate

        # Every deduped job is attributed to exactly one supplier.
        assert sum(c.supplied for c in report.contributions.values()) == len(deduped)
        assert report.total_jobs == len(deduped)
        assert report.merged_duplicates == len(raw) - len(deduped)

    def test_a_source_that_only_duplicates_shows_zero_unique(self, job_factory):
        board = job_factory(source=Source.GREENHOUSE, source_id="gh1")
        dupe = job_factory(
            source=Source.JSEARCH, source_id="js1", date_trust=DateTrust.FUZZY,
        )
        deduped, discarded = dedupe_with_stats([board, dupe])
        report = build_report(
            deduped, requests_by_source={Source.JSEARCH: 5},
            discarded_by_source=discarded,
        )

        js = report.get(Source.JSEARCH)
        assert js.supplied == 0
        assert js.unique == 0
        assert js.duplicate == 1
        assert js.cost_per_unique() == float("inf")
        assert any("didn't already have" in line for line in report.verdict_lines())

    def test_requests_per_unique_job_is_reported(self, job_factory):
        own = [
            job_factory(source=Source.JSEARCH, source_id=f"js{i}", title=f"Role {i}",
                        date_trust=DateTrust.FUZZY)
            for i in range(4)
        ]
        report = build_report(
            dedupe_by_fingerprint(own), requests_by_source={Source.JSEARCH: 2}
        )
        js = report.get(Source.JSEARCH)
        assert js.unique == 4
        assert js.cost_per_unique() == 0.5

    def test_free_sources_report_no_cost(self, job_factory):
        jobs = dedupe_by_fingerprint([job_factory(source=Source.GREENHOUSE)])
        report = build_report(jobs)
        assert report.get(Source.GREENHOUSE).cost_per_unique() is None
        assert "free" in report.format_table()

    def test_unique_in_top_n_is_tracked(self, job_factory):
        a = job_factory(source=Source.JSEARCH, source_id="a", title="Role A",
                        date_trust=DateTrust.FUZZY)
        b = job_factory(source=Source.JSEARCH, source_id="b", title="Role B",
                        date_trust=DateTrust.FUZZY)
        deduped = dedupe_by_fingerprint([a, b])
        report = build_report(deduped, top_n_jobs=[deduped[0]])
        assert report.get(Source.JSEARCH).unique_in_top_n == 1

    def test_table_renders_every_source(self, job_factory):
        jobs = dedupe_by_fingerprint([
            job_factory(source=Source.GREENHOUSE, source_id="1", title="A"),
            job_factory(source=Source.SIMPLIFY, source_id="2", title="B",
                        date_trust=DateTrust.FUZZY),
        ])
        table = build_report(jobs).format_table()
        assert "greenhouse" in table
        assert "simplify" in table
        assert "unique" in table


class TestMergeAccounting:
    """The columns in the attribution table have to add up.

    On a real run, 513 records were merged away but only 19 showed in the per-source
    duplicate counts — because `also_seen_in` records cross-source sightings only, and a
    board duplicating its own posting leaves no trace there.
    """

    def test_same_source_duplicates_are_counted(self, job_factory):
        a = job_factory(source=Source.GREENHOUSE, source_id="1")
        b = job_factory(source=Source.GREENHOUSE, source_id="2")  # same fingerprint
        assert a.fingerprint == b.fingerprint

        deduped, discarded = dedupe_with_stats([a, b])
        assert len(deduped) == 1
        assert discarded[Source.GREENHOUSE] == 1

    def test_per_source_duplicates_sum_to_total_merged(self, job_factory):
        raw = [
            job_factory(source=Source.GREENHOUSE, source_id="1", title="A"),
            job_factory(source=Source.GREENHOUSE, source_id="2", title="A"),
            job_factory(source=Source.SIMPLIFY, source_id="3", title="A",
                        date_trust=DateTrust.FUZZY),
            job_factory(source=Source.ASHBY, source_id="4", title="B"),
            job_factory(source=Source.SIMPLIFY, source_id="5", title="C",
                        date_trust=DateTrust.FUZZY),
        ]
        deduped, discarded = dedupe_with_stats(raw)
        merged = len(raw) - len(deduped)
        report = build_report(
            deduped, merged_duplicates=merged, discarded_by_source=discarded
        )
        assert sum(c.duplicate for c in report.contributions.values()) == merged

    def test_discard_is_charged_to_the_losing_source(self, job_factory):
        """The board record wins, so the aggregator's copy is the discarded one."""
        board = job_factory(source=Source.GREENHOUSE, source_id="gh", days_old=30)
        aggregator = job_factory(
            source=Source.JSEARCH, source_id="js", days_old=0, date_trust=DateTrust.FUZZY,
        )
        _deduped, discarded = dedupe_with_stats([board, aggregator])
        assert discarded.get(Source.JSEARCH) == 1
        assert Source.GREENHOUSE not in discarded

    def test_no_duplicates_means_no_discards(self, job_factory):
        raw = [job_factory(source_id=str(i), title=f"Role {i}") for i in range(3)]
        deduped, discarded = dedupe_with_stats(raw)
        assert len(deduped) == 3
        assert discarded == {}
