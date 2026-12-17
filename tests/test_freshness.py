"""Freshness, date trust and cross-source precedence (SPEC §3.1).

The scenario these tests exist for: a job has been open on the company's board for a month,
an aggregator re-lists it today, and the aggregator's "posted today" must not win.
"""

from __future__ import annotations

from jobradar.freshness import (
    age_days,
    age_label,
    dedupe_by_fingerprint,
    freshness_tier,
    humanize_age,
    is_stale,
    merge_duplicate,
    pick_canonical,
    recency_sort_key,
    staleness_penalty,
    trust_for,
)
from jobradar.models import DateTrust, Source


class TestTrust:
    def test_boards_are_exact_aggregators_are_fuzzy(self):
        assert trust_for(Source.GREENHOUSE) is DateTrust.EXACT
        assert trust_for(Source.LEVER) is DateTrust.EXACT
        assert trust_for(Source.ASHBY) is DateTrust.EXACT
        assert trust_for(Source.JSEARCH) is DateTrust.FUZZY
        assert trust_for(Source.SIMPLIFY) is DateTrust.FUZZY

    def test_settings_override_builtin(self):
        assert trust_for(Source.JSEARCH, {"jsearch": "exact"}) is DateTrust.EXACT

    def test_real_settings_match_spec(self, settings):
        cfg = settings.freshness.date_trust
        assert trust_for(Source.GREENHOUSE, cfg) is DateTrust.EXACT
        assert trust_for(Source.SIMPLIFY, cfg) is DateTrust.FUZZY


class TestAge:
    def test_age_from_posted_at(self, job_factory, now):
        assert round(age_days(job_factory(days_old=4), now)) == 4

    def test_age_falls_back_to_first_seen_when_undated(self, job_factory, now):
        job = job_factory(days_old=None, first_seen_days_ago=3)
        assert round(age_days(job, now)) == 3

    def test_future_dates_clamp_to_zero(self, job_factory, now):
        assert age_days(job_factory(days_old=-5), now) == 0.0


class TestStaleness:
    def test_seven_day_boundary(self, job_factory, now):
        assert not is_stale(job_factory(days_old=7), 7, now)
        assert is_stale(job_factory(days_old=8), 7, now)

    def test_penalty_only_applies_when_stale(self, job_factory, now):
        assert staleness_penalty(job_factory(days_old=2), 7, 12.0, now) == 0.0
        assert staleness_penalty(job_factory(days_old=30), 7, 12.0, now) == 12.0

    def test_fresh_sorts_before_stale(self, job_factory, now):
        assert freshness_tier(job_factory(days_old=1), 7, now) == 0
        assert freshness_tier(job_factory(days_old=20), 7, now) == 1

    def test_stale_job_still_new_to_user_is_not_dropped(self, job_factory, now):
        """Staleness demotes, it does not exclude — the job is still new to the user."""
        job = job_factory(days_old=30, first_seen_days_ago=0)
        assert is_stale(job, 7, now)
        assert job.posted_at is not None  # still a real, showable posting


class TestWording:
    def test_exact_dates_read_plainly(self, job_factory, now):
        assert humanize_age(job_factory(days_old=0), now=now) == "posted today"
        assert humanize_age(job_factory(days_old=1), now=now) == "posted yesterday"
        assert humanize_age(job_factory(days_old=4), now=now) == "posted 4 days ago"

    def test_fuzzy_dates_are_marked_approximate(self, job_factory, now):
        job = job_factory(source=Source.SIMPLIFY, days_old=4, date_trust=DateTrust.FUZZY)
        assert humanize_age(job, now=now) == "posted ~4 days ago"

    def test_undated_jobs_say_first_seen(self, job_factory, now):
        job = job_factory(days_old=None, first_seen_days_ago=2)
        assert humanize_age(job, now=now) == "first seen 2 days ago"

    def test_stale_jobs_are_visibly_marked(self, job_factory, now):
        assert age_label(job_factory(days_old=20), 7, now).endswith("· stale")
        assert "stale" not in age_label(job_factory(days_old=2), 7, now)

    def test_every_job_gets_a_label(self, job_factory, now):
        """SPEC §6: every digest entry shows an age, with no exceptions."""
        cases = [
            job_factory(days_old=0),
            job_factory(days_old=99),
            job_factory(days_old=None),
            job_factory(days_old=3, date_trust=DateTrust.FUZZY),
        ]
        for job in cases:
            assert age_label(job, 7, now).strip()


class TestTiebreak:
    def test_newer_wins(self, job_factory, now):
        newer = job_factory(source_id="a", days_old=1)
        older = job_factory(source_id="b", days_old=5)
        assert sorted([older, newer], key=lambda j: recency_sort_key(j, now))[0] is newer

    def test_exact_beats_fuzzy_at_equal_age(self, job_factory, now):
        exact = job_factory(source_id="a", days_old=3, date_trust=DateTrust.EXACT)
        fuzzy = job_factory(source_id="b", days_old=3, date_trust=DateTrust.FUZZY)
        assert sorted([fuzzy, exact], key=lambda j: recency_sort_key(j, now))[0] is exact


class TestCrossSourcePrecedence:
    """The core §3.1 rule: an exact date always beats a fuzzy one."""

    def test_exact_wins_even_when_fuzzy_looks_newer(self, job_factory):
        """The repost case. Board says 30 days old, aggregator says today. Board wins."""
        board = job_factory(
            source=Source.GREENHOUSE, source_id="gh1", days_old=30,
            date_trust=DateTrust.EXACT,
        )
        aggregator = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", days_old=0,
            date_trust=DateTrust.FUZZY,
        )
        canonical, _ = pick_canonical(aggregator, board)
        assert canonical.source is Source.GREENHOUSE
        assert canonical.date_trust is DateTrust.EXACT

    def test_merge_keeps_board_date_and_records_other_sighting(self, job_factory):
        board = job_factory(
            source=Source.GREENHOUSE, source_id="gh1", days_old=30,
            date_trust=DateTrust.EXACT,
        )
        aggregator = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", days_old=0,
            date_trust=DateTrust.FUZZY, description="",
        )
        merged = merge_duplicate(board, aggregator)
        assert merged.source is Source.GREENHOUSE
        assert merged.posted_at == board.posted_at
        assert [ref.source for ref in merged.also_seen_in] == [Source.SIMPLIFY]

    def test_merge_order_does_not_matter(self, job_factory):
        board = job_factory(source=Source.GREENHOUSE, source_id="gh1", days_old=30)
        aggregator = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", days_old=0,
            date_trust=DateTrust.FUZZY,
        )
        a = merge_duplicate(board, aggregator)
        b = merge_duplicate(aggregator, board)
        assert a.source is b.source is Source.GREENHOUSE
        assert a.posted_at == b.posted_at

    def test_description_rescued_from_merged_record(self, job_factory):
        """A title-only record paired with a described one should end up described."""
        titled_only = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", days_old=1,
            date_trust=DateTrust.FUZZY, description="",
        )
        described = job_factory(
            source=Source.GREENHOUSE, source_id="gh1", days_old=1,
            description="Full description. " * 50,
        )
        merged = merge_duplicate(titled_only, described)
        assert not merged.description_missing

    def test_earliest_first_seen_survives_a_merge(self, job_factory):
        old = job_factory(source=Source.GREENHOUSE, source_id="a", first_seen_days_ago=10)
        new = job_factory(
            source=Source.SIMPLIFY, source_id="b", first_seen_days_ago=0,
            date_trust=DateTrust.FUZZY,
        )
        assert merge_duplicate(old, new).first_seen_at == old.first_seen_at

    def test_fuzzy_pair_prefers_earlier_date(self, job_factory):
        """With only fuzzy dates, assume the older one (settings: fuzzy_date_strategy)."""
        older = job_factory(
            source=Source.SIMPLIFY, source_id="a", days_old=10, date_trust=DateTrust.FUZZY,
        )
        newer = job_factory(
            source=Source.JSEARCH, source_id="b", days_old=0, date_trust=DateTrust.FUZZY,
        )
        canonical, _ = pick_canonical(newer, older)
        assert canonical.posted_at == older.posted_at

    def test_dedupe_collapses_and_keeps_count(self, job_factory):
        board = job_factory(source=Source.GREENHOUSE, source_id="gh1", days_old=30)
        dupe = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", days_old=0,
            date_trust=DateTrust.FUZZY,
        )
        unrelated = job_factory(source_id="gh2", title="Data Engineer", days_old=2)
        out = dedupe_by_fingerprint([board, dupe, unrelated])
        assert len(out) == 2
        merged = next(j for j in out if j.fingerprint == board.fingerprint)
        assert merged.date_trust is DateTrust.EXACT
