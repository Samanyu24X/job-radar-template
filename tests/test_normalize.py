"""HTML, date, compensation and location parsing."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from jobradar.models import make_fingerprint, normalize_company, normalize_title
from jobradar.normalize import (
    comp_from_structured,
    html_to_text,
    is_remote,
    is_us_location,
    matches_preferred_location,
    parse_comp,
    parse_epoch,
    parse_iso_datetime,
    split_locations,
)


class TestHtmlToText:
    def test_strips_tags_and_keeps_structure(self):
        html = "<p>We are hiring.</p><ul><li>Python</li><li>AWS</li></ul>"
        text = html_to_text(html)
        assert "We are hiring." in text
        assert "• Python" in text
        assert "<" not in text

    def test_unescapes_entities(self):
        assert "R&D" in html_to_text("<p>R&amp;D team</p>")
        assert "&amp;" not in html_to_text("<p>R&amp;amp;D</p>")

    def test_drops_scripts_and_styles(self):
        text = html_to_text("<p>Hi</p><script>alert('x')</script><style>p{}</style>")
        assert "alert" not in text
        assert "Hi" in text

    def test_handles_none_and_empty(self):
        assert html_to_text(None) == ""
        assert html_to_text("") == ""

    def test_collapses_excess_blank_lines(self):
        assert "\n\n\n" not in html_to_text("<p>a</p><br><br><br><br><p>b</p>")


class TestDates:
    def test_iso_with_offset(self):
        dt = parse_iso_datetime("2026-10-19T11:17:24-04:00")
        assert dt.year == 2026 and dt.tzinfo is not None

    def test_iso_with_z(self):
        assert parse_iso_datetime("2026-11-18T20:50:04.289Z").month == 11

    def test_naive_gets_utc(self):
        assert parse_iso_datetime("2026-11-18 10:00:00").tzinfo == timezone.utc

    def test_date_only(self):
        assert parse_iso_datetime("2026-11-18").day == 18

    def test_garbage_returns_none(self):
        for bad in [None, "", "not a date", "   "]:
            assert parse_iso_datetime(bad) is None

    def test_lever_millis(self):
        """1769559847245 ms is early 2026; read as seconds it would be the year 58000."""
        dt = parse_epoch(1769559847245, unit="ms")
        assert dt is not None and dt.year == 2026

    def test_seconds_epoch(self):
        dt = parse_epoch(1774505850, unit="s")
        assert dt is not None and dt.year == 2026

    def test_millis_passed_as_seconds_is_corrected(self):
        """Guard against a wrong unit silently producing an absurd date."""
        dt = parse_epoch(1769559847245, unit="s")
        assert dt is not None and 2020 <= dt.year <= 2035

    def test_invalid_epochs(self):
        for bad in [None, 0, -5, "abc", True]:
            assert parse_epoch(bad) is None


class TestComp:
    def test_simple_range(self):
        lo, hi, text = parse_comp("The salary range is $150,000 - $200,000 per year.")
        assert (lo, hi) == (150_000, 200_000)
        assert "150,000" in text

    def test_k_suffix(self):
        lo, hi, _ = parse_comp("Base: $150k – $200k")
        assert (lo, hi) == (150_000, 200_000)

    def test_hourly_is_ignored(self):
        """An hourly rate is not an annual salary — reporting it would trip the comp floor."""
        assert parse_comp("$50 per hour") == (None, None, None)

    @pytest.mark.parametrize("text", [
        "Pay: $61.00/hour",
        "Pay: $61.00 per hour",
        "The rate is $120.00 hourly",
        "$45.50/hr",
    ])
    def test_an_hourly_rate_with_cents_is_never_read_as_thousands(self, text):
        """Found in a real digest: "$61.00/hour" was reported as comp max $61,000.

        A bare figure under 1000 is treated as k-shorthand, because "$150 - $200k" writes
        the low end plain. Applied to cents it fabricated a salary: at $120.00/hour the
        job would have cleared comp_floor_usd and reached the screener looking full-time.
        Nobody writes $61,000 as "$61.00", so a fractional part rules k-shorthand out.
        """
        assert parse_comp(text) == (None, None, None)

    @pytest.mark.parametrize("text", [
        "Pay: $61/hour",
        "Rate: $120/hr",
        "Pay: $55 / hour",
        "Comp: $70/hours",
    ])
    def test_a_slash_hourly_rate_is_ignored(self, text):
        """`_HOURLY` began with a single \\b, which cannot match before "/", so the
        "/hour" and "/hr" forms never matched at all. "$120/hr" was read as $120,000 —
        above comp_floor_usd, so it reached the screener as a plausible salary rather
        than being dropped.
        """
        assert parse_comp(text) == (None, None, None)

    def test_k_shorthand_on_a_plain_low_end_still_works(self):
        """The case the sub-1000 scaling exists for — it must survive the fix above."""
        lo, hi, _ = parse_comp("Salary: $150 - $200k")
        assert (lo, hi) == (150_000, 200_000)

    def test_no_money_found(self):
        assert parse_comp("Competitive compensation and equity.") == (None, None, None)
        assert parse_comp(None) == (None, None, None)

    def test_implausible_amounts_ignored(self):
        assert parse_comp("A $5,000,000 Series B round") == (None, None, None)

    def test_lever_salary_range(self):
        lo, hi, _ = comp_from_structured({"min": 150000, "max": 200000, "currency": "USD"})
        assert (lo, hi) == (150_000, 200_000)

    def test_lever_hourly_range_ignored(self):
        assert comp_from_structured(
            {"min": 50, "max": 70, "interval": "per-hour"}
        ) == (None, None, None)

    def test_ashby_tiers(self):
        comp = {
            "compensationTiers": [{
                "tierSummary": "$150K – $200K",
                "components": [{
                    "compensationType": "Salary", "interval": "1 YEAR",
                    "minValue": 150000, "maxValue": 200000,
                }],
            }]
        }
        lo, hi, _ = comp_from_structured(comp)
        assert (lo, hi) == (150_000, 200_000)

    def test_ashby_real_fixture_shape(self, ashby_payload):
        found = [
            comp_from_structured(j.get("compensation"))
            for j in ashby_payload["jobs"]
            if j.get("compensation")
        ]
        parsed = [c for c in found if c[0] is not None]
        assert parsed, "the real Abridge payload should yield at least one salary"

    def test_empty_structured_comp(self):
        assert comp_from_structured(None) == (None, None, None)
        assert comp_from_structured({}) == (None, None, None)


class TestLocations:
    def test_pipe_separated(self):
        assert split_locations("San Francisco, CA | Seattle, WA") == [
            "San Francisco, CA", "Seattle, WA",
        ]

    def test_or_separated(self):
        assert "Mountain View, CA" in split_locations("Mountain View, CA or Remote")

    def test_city_state_comma_kept(self):
        assert split_locations("San Francisco, CA") == ["San Francisco, CA"]

    def test_empty(self):
        assert split_locations(None) == []
        assert split_locations("") == []

    def test_us_by_state_abbreviation(self):
        assert is_us_location("Mountain View, CA") is True
        assert is_us_location("Austin, TX") is True

    def test_us_by_explicit_mention(self):
        assert is_us_location("Remote - US") is True
        assert is_us_location("Remote (United States)") is True

    def test_non_us_cities(self):
        assert is_us_location("London, United Kingdom") is False
        assert is_us_location("Bengaluru, India") is False
        assert is_us_location("Toronto, Canada") is False

    def test_mixed_location_counts_as_us(self):
        assert is_us_location("Remote - US or London") is True

    def test_unknown_is_none_not_false(self):
        """None means "can't tell" and the job survives the filter — see filters.py."""
        assert is_us_location("SF Office") is None
        assert is_us_location("HQ") is None
        assert is_us_location("") is None

    def test_remote_detection(self):
        assert is_remote("Remote - US") is True
        assert is_remote("San Francisco, CA") is False
        assert is_remote("anywhere", explicit=True) is True

    def test_explicit_flag_beats_text(self):
        assert is_remote("SF Office", explicit=True) is True

    def test_workplace_type_remote(self):
        assert is_remote("San Francisco", workplace_type="Remote") is True

    def test_preferred_location_match(self):
        """The matcher itself, against a fixed list — not the configured one.

        Reading `settings` here would make this test a statement about one user's city
        preferences instead of about `matches_preferred_location`.
        """
        preferred = ["Mountain View", "San Francisco", "Bay Area"]
        assert matches_preferred_location("Mountain View, CA", preferred)
        assert matches_preferred_location("San Francisco, CA | Remote", preferred)
        assert not matches_preferred_location("Austin, TX", preferred)


class TestFingerprints:
    def test_company_suffixes_stripped(self):
        assert normalize_company("Figure AI, Inc.") == normalize_company("Figure")
        assert normalize_company("eGain Corporation") == normalize_company("eGain")

    def test_suffix_only_name_survives(self):
        """Don't let suffix-stripping erase a company literally named "AI"."""
        assert normalize_company("AI") != ""

    def test_title_noise_stripped(self):
        assert normalize_title("[2027] Software Engineer, Early Career (San Mateo)") == (
            normalize_title("Software Engineer, Early Career")
        )

    def test_req_ids_stripped(self):
        assert normalize_title("Software Engineer - REQ-26-1145") == (
            normalize_title("Software Engineer")
        )

    def test_fingerprint_matches_across_feeds(self):
        a = make_fingerprint("Acme Inc.", "Software Engineer, New Grad", "San Francisco, CA")
        b = make_fingerprint("Acme", "Software Engineer, New Grad", "San Francisco")
        assert a == b

    def test_different_roles_differ(self):
        a = make_fingerprint("Acme", "Software Engineer", "SF")
        b = make_fingerprint("Acme", "Data Engineer", "SF")
        assert a != b

    def test_fingerprint_is_deterministic(self):
        args = ("Acme", "Software Engineer", "SF")
        assert make_fingerprint(*args) == make_fingerprint(*args)


class TestJobModel:
    def test_naive_datetimes_get_timezone(self, job_factory):
        job = job_factory()
        job = job.model_copy(update={"posted_at": datetime(2026, 11, 1)})
        revalidated = type(job).model_validate(job.model_dump())
        assert revalidated.posted_at.tzinfo is not None

    def test_description_missing_threshold(self, job_factory):
        assert job_factory(description="").description_missing
        assert job_factory(description="short").description_missing
        assert not job_factory(description="x" * 500).description_missing

    def test_effective_date_falls_back(self, job_factory):
        job = job_factory(days_old=None)
        assert job.effective_date == job.first_seen_at
