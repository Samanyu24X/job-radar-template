"""Source parsers, tested against real captured API responses. No network."""

from __future__ import annotations

from jobradar.models import CompanyTag, DateTrust, Source
from jobradar.normalize import parse_iso_datetime
from jobradar.sources.ashby import AshbySource
from jobradar.sources.greenhouse import GreenhouseSource
from jobradar.sources.lever import LeverSource


class TestGreenhouse:
    def test_parses_real_payload(self, greenhouse_payload):
        jobs = GreenhouseSource.parse(
            greenhouse_payload, slug="anthropic", company_name="Anthropic",
            company_tags=[CompanyTag.AI],
        )
        assert len(jobs) == 5
        job = jobs[0]
        assert job.source is Source.GREENHOUSE
        assert job.company == "Anthropic"
        assert job.company_tags == [CompanyTag.AI]
        assert job.title
        assert job.url.startswith("https://")
        assert job.description_text
        assert job.board_slug == "anthropic"

    def test_uses_first_published_not_updated_at(self, greenhouse_payload):
        """`updated_at` moves on every edit; using it would fake freshness (SPEC §3.1)."""
        entry = dict(greenhouse_payload["jobs"][0])
        entry["first_published"] = "2026-10-01T00:00:00-04:00"
        entry["updated_at"] = "2026-11-19T00:00:00-04:00"

        jobs = GreenhouseSource.parse({"jobs": [entry]}, slug="anthropic")
        assert jobs[0].posted_at_source == "first_published"
        assert jobs[0].posted_at == parse_iso_datetime("2026-10-01T00:00:00-04:00")

    def test_falls_back_to_updated_at_when_no_first_published(self, greenhouse_payload):
        entry = dict(greenhouse_payload["jobs"][0])
        entry["first_published"] = None
        entry["updated_at"] = "2026-11-19T00:00:00-04:00"

        job = GreenhouseSource.parse({"jobs": [entry]}, slug="anthropic")[0]
        assert job.posted_at_source == "updated_at"
        assert job.date_trust is DateTrust.EXACT

    def test_board_dates_are_exact_trust(self, greenhouse_payload):
        jobs = GreenhouseSource.parse(greenhouse_payload, slug="anthropic")
        assert all(j.date_trust is DateTrust.EXACT for j in jobs)

    def test_ids_are_stable(self, greenhouse_payload):
        first = GreenhouseSource.parse(greenhouse_payload, slug="anthropic")
        second = GreenhouseSource.parse(greenhouse_payload, slug="anthropic")
        assert [j.id for j in first] == [j.id for j in second]

    def test_skips_entries_without_id_or_title(self):
        payload = {"jobs": [{"title": "No id"}, {"id": 5}, {}]}
        assert GreenhouseSource.parse(payload, slug="x") == []

    def test_multi_location_is_split(self):
        payload = {
            "jobs": [{
                "id": 1, "title": "Software Engineer",
                "location": {"name": "San Francisco, CA | Seattle, WA"},
                "first_published": "2026-11-19T00:00:00Z",
                "absolute_url": "https://example.com/1",
            }]
        }
        job = GreenhouseSource.parse(payload, slug="x")[0]
        assert job.locations == ["San Francisco, CA", "Seattle, WA"]
        assert job.is_us is True


class TestLever:
    def test_parses_real_payload(self, lever_payload):
        jobs = LeverSource.parse(
            lever_payload, slug="dexterity", company_name="Dexterity",
            company_tags=[CompanyTag.ROBOTICS],
        )
        assert len(jobs) == 5
        job = jobs[0]
        assert job.source is Source.LEVER
        assert job.company == "Dexterity"
        assert job.description_text
        assert job.apply_url and job.apply_url.endswith("/apply")

    def test_created_at_parsed_from_epoch_millis(self, lever_payload):
        """Lever's createdAt is in milliseconds — seconds would land in 1970."""
        jobs = LeverSource.parse(lever_payload, slug="dexterity")
        for job in jobs:
            assert job.posted_at is not None
            assert 2020 <= job.posted_at.year <= 2035
            assert job.date_trust is DateTrust.EXACT
            assert job.posted_at_source == "createdAt"

    def test_salary_range_is_used_when_present(self, lever_payload):
        jobs = LeverSource.parse(lever_payload, slug="dexterity")
        with_comp = [j for j in jobs if j.comp_min is not None]
        for job in with_comp:
            assert job.comp_min >= 30_000
            assert job.comp_max >= job.comp_min

    def test_all_locations_preferred_over_single(self):
        payload = [{
            "id": "abc", "text": "Software Engineer",
            "categories": {
                "location": "Redwood City, CA",
                "allLocations": ["Redwood City, CA", "Austin, TX"],
            },
            "createdAt": 1769559847245,
            "descriptionPlain": "Build things.",
            "hostedUrl": "https://jobs.lever.co/x/abc",
        }]
        job = LeverSource.parse(payload, slug="x")[0]
        assert job.locations == ["Redwood City, CA", "Austin, TX"]

    def test_missing_board_payload_yields_nothing(self):
        """A missing Lever board returns {"ok": false}, not a list."""
        assert LeverSource.parse({"ok": False, "error": "Document not found"}, slug="x") == []


class TestAshby:
    def test_parses_real_payload(self, ashby_payload):
        jobs = AshbySource.parse(
            ashby_payload, slug="Abridge", company_name="Abridge",
            company_tags=[CompanyTag.HEALTH_TECH, CompanyTag.AI],
        )
        assert len(jobs) == 5
        job = jobs[0]
        assert job.source is Source.ASHBY
        assert job.company == "Abridge"
        assert job.description_text
        assert job.date_trust is DateTrust.EXACT
        assert job.posted_at_source == "publishedAt"

    def test_drops_unlisted_postings(self, ashby_edge_payload):
        """`isListed: false` means unlisted/internal — it must never reach the digest."""
        jobs = AshbySource.parse(ashby_edge_payload, slug="Abridge")
        assert all(j.source_id != "unlisted-0001" for j in jobs)
        assert "Unlisted Internal Role" not in [j.title for j in jobs]

    def test_explicit_remote_flag_is_honored(self, ashby_edge_payload):
        jobs = {j.source_id: j for j in AshbySource.parse(ashby_edge_payload, slug="Abridge")}
        assert jobs["noremote-0002"].is_remote is True

    def test_missing_date_is_unknown_trust(self, ashby_edge_payload):
        jobs = {j.source_id: j for j in AshbySource.parse(ashby_edge_payload, slug="Abridge")}
        job = jobs["nodate-0003"]
        assert job.posted_at is None
        assert job.date_trust is DateTrust.UNKNOWN

    def test_non_us_detected_from_address(self, ashby_edge_payload):
        """`location` is often an office nickname; the address carries the real country."""
        jobs = {j.source_id: j for j in AshbySource.parse(ashby_edge_payload, slug="Abridge")}
        assert jobs["nonus-0004"].is_us is False

    def test_office_nickname_resolved_via_address(self, ashby_payload):
        """Abridge's board says "SF Office" — the address is what makes it US."""
        jobs = AshbySource.parse(ashby_payload, slug="Abridge")
        sf = [j for j in jobs if "SF" in j.location_raw or "San Francisco" in j.location_raw]
        assert sf, "fixture should contain an SF posting"
        assert all(j.is_us is not False for j in sf)

    def test_structured_compensation_parsed(self, ashby_payload):
        jobs = AshbySource.parse(ashby_payload, slug="Abridge")
        with_comp = [j for j in jobs if j.comp_min is not None]
        assert with_comp, "Abridge fixture should include compensation"
        for job in with_comp:
            assert 30_000 <= job.comp_min <= 1_500_000
            assert job.comp_max >= job.comp_min


class TestCrossSource:
    def test_same_job_from_two_sources_shares_a_fingerprint(self):
        gh = GreenhouseSource.parse(
            {"jobs": [{
                "id": 1, "title": "Software Engineer, New Grad",
                "location": {"name": "San Francisco, CA"},
                "first_published": "2026-11-19T00:00:00Z",
                "absolute_url": "https://example.com/1",
            }]},
            slug="acme", company_name="Acme Inc.",
        )[0]
        lv = LeverSource.parse(
            [{
                "id": "zzz", "text": "Software Engineer, New Grad",
                "categories": {"location": "San Francisco, CA"},
                "createdAt": 1769559847245,
                "descriptionPlain": "Build things.",
                "hostedUrl": "https://jobs.lever.co/acme/zzz",
            }],
            slug="acme", company_name="Acme",
        )[0]
        assert gh.fingerprint == lv.fingerprint
        assert gh.id != lv.id
