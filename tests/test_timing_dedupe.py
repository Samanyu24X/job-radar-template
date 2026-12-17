"""Code-computed timing, the location merge, and the split staleness thresholds.

All three exist because the first live batch exposed a specific failure:

* Haiku scored `timing` 5-7 for all 22 jobs — no signal on 10% of the score.
* Harvey's "Creative AI Engineer" appeared twice (SF and NY-remote) as two jobs.
* No new-grad roles reached the batch at all, because they are older than ordinary reqs
  and a single 7-day staleness threshold plus freshness-first sorting buried them.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pytest
from pydantic import ValidationError

from jobradar.config import CONFIG_DIR, Settings, load_settings
from jobradar.filters import screening_sort_key
from jobradar.freshness import dedupe_with_stats, merge_duplicate
from jobradar.models import DateTrust, Source, make_fingerprint
from jobradar.scoring import score_all, score_job, select_for_digest, stale_threshold_for
from jobradar.screen import ALL_SCORE_FIELDS, MODEL_SCORE_FIELDS, ScreenResult, screen_schema
from jobradar.timing import (
    explicit_start_year,
    is_new_grad_labeled,
    ramp_fraction,
    timing_verdict,
    wants_immediate_start,
)

# The three moments the ramp is defined by, derived from the configured
# `timing.available_from` and `ramp_weeks` rather than hardcoded. Changing your
# availability date in settings.yaml must not silently invert these assertions — the same
# reason TestScheduleGuard derives its moments from the configured send-hour floor.
_TIMING = load_settings(CONFIG_DIR).timing
AVAILABLE = datetime.combine(_TIMING.available_from, time(), tzinfo=timezone.utc)
#: Well before the ramp opens.
BEFORE_RAMP = AVAILABLE - timedelta(weeks=_TIMING.ramp_weeks + 6)
#: Roughly halfway up the ramp.
MID_RAMP = AVAILABLE - timedelta(weeks=_TIMING.ramp_weeks / 2)
#: Past the availability date entirely.
AFTER_AVAILABLE = AVAILABLE + timedelta(days=30)


def _screen(**over) -> ScreenResult:
    base = {
        "job_id": "x", "disqualified": False, "disqualify_reason": None,
        "scores": dict.fromkeys(MODEL_SCORE_FIELDS, 5),
        "recommended_resume": "swe", "flags": [], "one_line": "ok",
    }
    base.update(over)
    return ScreenResult(**base)


class TestModelNoLongerScoresTiming:
    def test_timing_absent_from_the_screen_schema(self):
        props = screen_schema(5, ["ai_ml", "swe"])["properties"]["results"]["items"]["properties"]
        assert "timing" not in props["scores"]["properties"]
        assert "timing" not in props["scores"]["required"]

    def test_timing_still_weighted(self, settings):
        assert "timing" in ALL_SCORE_FIELDS
        assert settings.scoring_weights.timing > 0

    def test_model_fields_are_the_other_six(self):
        assert set(MODEL_SCORE_FIELDS) == set(ALL_SCORE_FIELDS) - {"timing"}
        assert len(MODEL_SCORE_FIELDS) == 6

    def test_prompt_tells_the_model_not_to_score_timing(self, profile, settings):
        from jobradar.config import load_prompt
        from jobradar.screen import build_system_prompt

        prompt = build_system_prompt(profile, load_prompt("screen"), settings)
        assert "Do NOT score timing" in prompt
        assert "already_started" in prompt


class TestNewGradDetection:
    @pytest.mark.parametrize("title", [
        "Software Engineer, New Grad",
        "[2027] Software Engineer, Early Career",
        "Software Engineer - New Graduate",
        "University Grad - Software Engineer",
        "Entry-Level Software Engineer",
        "Software Engineer, Applied Emerging Talent (2027)",
        "Recent Graduate Software Engineer",
    ])
    def test_labeled_titles_are_detected(self, title, job_factory):
        assert is_new_grad_labeled(
            job_factory(title=title), availability_year=2027
        )

    @pytest.mark.parametrize("title", [
        "Software Engineer",
        "Senior Software Engineer",
        "Member of Technical Staff, Machine Learning",
        "Research Engineer, Finetuning",
    ])
    def test_unlabeled_titles_are_not(self, title, job_factory):
        assert not is_new_grad_labeled(
            job_factory(title=title), availability_year=2027
        )

    def test_a_past_class_year_does_not_count(self, job_factory):
        """[2025] is a role that already started, not a future class."""
        assert not is_new_grad_labeled(
            job_factory(title="[2025] Software Engineer"), availability_year=2027
        )

    def test_label_in_the_description_counts(self, job_factory):
        job = job_factory(
            title="Software Engineer",
            description="This is our new grad program for university graduates. " * 5,
        )
        assert is_new_grad_labeled(job, availability_year=2027)

    def test_a_far_off_year_deep_in_the_text_is_ignored(self, job_factory):
        """A bare year only counts in the title — descriptions mention dates constantly."""
        job = job_factory(
            title="Software Engineer",
            description="Founded in 2027 projections, revenue 2028 targets. " * 40,
        )
        assert not is_new_grad_labeled(job, availability_year=2027)


class TestStartDates:
    def test_explicit_future_start_is_found(self, job_factory):
        job = job_factory(description="This role starts in July 2027. " * 5)
        assert explicit_start_year(job) == 2027

    def test_cohort_phrasing_is_found(self, job_factory):
        assert explicit_start_year(
            job_factory(description="Join our cohort of 2027. " * 5)
        ) == 2027

    def test_no_start_date_returns_none(self, job_factory):
        assert explicit_start_year(job_factory(description="Build things. " * 40)) is None

    def test_immediate_language_is_detected(self, job_factory):
        for text in [
            "We need someone to start immediately. ",
            "This is an immediate opening. ",
            "Urgently hiring for this role. ",
        ]:
            assert wants_immediate_start(job_factory(description=text * 5))


class TestRamp:
    def test_zero_before_the_ramp(self):
        assert ramp_fraction(date(2026, 11, 21), date(2027, 4, 1), 10) == 0.0

    def test_one_at_availability(self):
        assert ramp_fraction(date(2027, 4, 1), date(2027, 4, 1), 10) == 1.0

    def test_one_after_availability(self):
        assert ramp_fraction(date(2027, 6, 1), date(2027, 4, 1), 10) == 1.0

    def test_halfway_through_the_ramp(self):
        """35 days before availability is half of a 70-day ramp."""
        assert ramp_fraction(
            date(2027, 2, 25), date(2027, 4, 1), 10
        ) == pytest.approx(0.5, abs=0.02)

    def test_monotonic(self):
        previous = -1.0
        for day in range(1, 29):
            value = ramp_fraction(date(2027, 1, day), date(2027, 4, 1), 10)
            assert value >= previous
            previous = value

    def test_zero_ramp_weeks_is_a_step(self):
        assert ramp_fraction(date(2027, 3, 31), date(2027, 4, 1), 0) == 0.0
        assert ramp_fraction(date(2027, 4, 1), date(2027, 4, 1), 0) == 1.0


class TestTimingVerdict:
    def test_labeled_role_scores_high_regardless_of_today(self, settings, job_factory):
        job = job_factory(title="Software Engineer, New Grad")
        for when in (BEFORE_RAMP, MID_RAMP, AFTER_AVAILABLE):
            verdict = timing_verdict(job, settings, now=when)
            assert verdict.score == settings.timing.labeled_score
            assert verdict.is_new_grad

    def test_unlabeled_role_is_low_today(self, settings, job_factory):
        """The whole point: an ordinary req now will be filled long before April 2027."""
        verdict = timing_verdict(
            job_factory(title="Software Engineer"), settings, now=BEFORE_RAMP,
        )
        assert verdict.score == settings.timing.unlabeled_floor
        assert "before the" in verdict.reason
        assert not verdict.is_new_grad

    def test_unlabeled_role_ramps_up(self, settings, job_factory):
        job = job_factory(title="Software Engineer")
        early = timing_verdict(job, settings, now=BEFORE_RAMP).score
        mid = timing_verdict(job, settings, now=MID_RAMP).score
        late = timing_verdict(job, settings, now=AFTER_AVAILABLE).score
        assert early < mid < late
        assert late == settings.timing.unlabeled_ceiling

    def test_explicit_2027_start_scores_as_labeled(self, settings, job_factory):
        job = job_factory(
            title="Software Engineer",
            description="This position starts in June 2027. " * 5,
        )
        verdict = timing_verdict(job, settings, now=BEFORE_RAMP)
        assert verdict.score == settings.timing.labeled_score
        assert "2027 start" in verdict.reason

    def test_explicit_past_start_scores_at_the_floor(self, settings, job_factory):
        job = job_factory(
            title="Software Engineer",
            description="This role starts in September 2026. " * 5,
        )
        verdict = timing_verdict(job, settings, now=BEFORE_RAMP)
        assert verdict.score == settings.timing.unlabeled_floor
        assert "before availability" in verdict.reason

    def test_every_verdict_explains_itself(self, settings, job_factory):
        for title in ("Software Engineer, New Grad", "Software Engineer"):
            verdict = timing_verdict(job_factory(title=title), settings, now=MID_RAMP)
            assert len(verdict.reason) > 20

    def test_ramp_is_configurable(self, settings, job_factory):
        wide = settings.model_copy(deep=True)
        object.__setattr__(wide.timing, "ramp_weeks", 52)
        job = job_factory(title="Software Engineer")
        assert (
            timing_verdict(job, wide, now=BEFORE_RAMP).score
            > timing_verdict(job, settings, now=BEFORE_RAMP).score
        )

    def test_availability_date_is_configurable(self, settings, job_factory):
        later = settings.model_copy(deep=True)
        object.__setattr__(later.timing, "available_from", date(2028, 4, 1))
        job = job_factory(title="Software Engineer")
        assert timing_verdict(job, later, now=MID_RAMP).score == (
            later.timing.unlabeled_floor
        )

    def test_bad_timing_config_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "timing": {"unlabeled_floor": 9, "unlabeled_ceiling": 3},
            })


class TestWeights:
    def test_weights_match_the_agreed_values(self, settings):
        w = settings.scoring_weights
        assert w.skills_experience == 35
        assert w.level_fit == 25
        assert w.domain_interest == 10
        assert w.timing == 10
        assert w.location == 20
        assert w.compensation == 0
        assert w.company_signal == 0
        assert w.total == 100

    def test_location_now_outweighs_domain(self, settings):
        """At 10 an out-of-region role lost only 5-7 points, so Houston outranked
        Sunnyvale while the model's own one-liner said "far from Bay Area"."""
        assert settings.scoring_weights.location > settings.scoring_weights.domain_interest

    def test_company_signal_no_longer_inflates_prestige(self, settings, job_factory):
        """It was near-constant 10/10 for big AI labs, lifting poor-fit roles."""
        high_signal = _screen(
            scores={**dict.fromkeys(MODEL_SCORE_FIELDS, 0), "company_signal": 10}
        )
        scored = score_job(
            job_factory(title="Software Engineer", days_old=1), high_signal, settings,
            now=BEFORE_RAMP,
        )
        assert scored.contributions["company_signal"] == 0.0

    def test_skills_and_level_now_dominate(self, settings):
        w = settings.scoring_weights
        assert w.skills_experience + w.level_fit == 60


class TestStaleThresholds:
    def test_new_grad_gets_the_longer_threshold(self, settings, job_factory):
        scored = score_job(
            job_factory(title="Software Engineer, New Grad", days_old=14),
            _screen(), settings, now=BEFORE_RAMP,
        )
        assert scored.stale_after_days == settings.freshness.stale_after_days_new_grad
        assert not scored.is_stale

    def test_ordinary_req_gets_the_short_one(self, settings, job_factory):
        scored = score_job(
            job_factory(title="Software Engineer", days_old=14),
            _screen(), settings, now=BEFORE_RAMP,
        )
        assert scored.stale_after_days == settings.freshness.stale_after_days_other
        assert scored.is_stale

    def test_a_three_week_old_new_grad_role_is_not_buried(self, settings, job_factory):
        """The exact case the single threshold got wrong."""
        scored = score_job(
            job_factory(title="[2027] Software Engineer, Early Career", days_old=20),
            _screen(), settings, now=BEFORE_RAMP,
        )
        assert not scored.is_stale
        assert scored.freshness_penalty == 0.0

    def test_threshold_helper_agrees(self, settings, job_factory):
        ng = score_job(
            job_factory(title="New Grad Software Engineer"), _screen(), settings,
            now=BEFORE_RAMP,
        )
        assert stale_threshold_for(ng, settings) == 120
        ordinary = score_job(
            job_factory(title="Software Engineer"), _screen(), settings, now=BEFORE_RAMP,
        )
        assert stale_threshold_for(ordinary, settings) == 7

    def test_the_real_new_grad_ages_are_not_stale(self, settings, job_factory):
        """The live batch ran 31-108 days old; at 21 days every one was buried."""
        for age in (31, 59, 68, 80, 95, 99, 108):
            scored = score_job(
                job_factory(title="SWE - New Grad (2027)", days_old=age,
                            now_=BEFORE_RAMP),
                _screen(), settings, now=BEFORE_RAMP,
            )
            assert not scored.is_stale, f"{age}d new-grad role should not be stale"

    def test_a_year_old_posting_is_still_stale(self, settings, job_factory):
        """Nuro's was 395 days old — the threshold still has to catch that."""
        scored = score_job(
            job_factory(title="SWE, AI Platform - New Grad", days_old=395,
                        now_=BEFORE_RAMP),
            _screen(), settings, now=BEFORE_RAMP,
        )
        assert scored.is_stale


class TestRanking:
    def _scored(self, settings, job_factory, title, **over):
        return score_job(
            job_factory(title=title, **over), _screen(), settings, now=BEFORE_RAMP,
        )

    def test_new_grad_roles_rank_first(self, settings, job_factory):
        """On score alone, prestige reqs outranked the roles the tool exists to find."""
        strong_senior = score_job(
            job_factory(source_id="a", title="Software Engineer", days_old=1),
            _screen(scores=dict.fromkeys(MODEL_SCORE_FIELDS, 9)),
            settings, now=BEFORE_RAMP,
        )
        weak_new_grad = score_job(
            job_factory(source_id="b", title="Software Engineer, New Grad", days_old=1),
            _screen(scores=dict.fromkeys(MODEL_SCORE_FIELDS, 4)),
            settings, now=BEFORE_RAMP,
        )
        ranked = score_all(
            [strong_senior.job, weak_new_grad.job],
            {
                strong_senior.job.id: strong_senior.screen,
                weak_new_grad.job.id: weak_new_grad.screen,
            },
            settings, now=BEFORE_RAMP,
        )
        assert ranked[0].job.source_id == "b"

    def test_disqualified_still_sort_last(self, settings, job_factory):
        dq = score_job(
            job_factory(source_id="dq", title="Software Engineer, New Grad"),
            _screen(disqualified=True, disqualify_reason="too_senior"),
            settings, now=BEFORE_RAMP,
        )
        ok = self._scored(settings, job_factory, "Software Engineer", source_id="ok")
        ranked = score_all(
            [dq.job, ok.job], {dq.job.id: dq.screen, ok.job.id: ok.screen},
            settings, now=BEFORE_RAMP,
        )
        assert ranked[-1].job.source_id == "dq"


class TestScreeningOrder:
    def test_new_grad_jobs_sort_before_fresher_ordinary_ones(self, settings, job_factory):
        """The first live batch had zero new-grad roles for exactly this reason."""
        fresh_ordinary = job_factory(
            source_id="a", title="Software Engineer", days_old=0,
        )
        older_new_grad = job_factory(
            source_id="b", title="Software Engineer, New Grad (2027)", days_old=12,
        )
        ordered = sorted(
            [fresh_ordinary, older_new_grad],
            key=lambda j: screening_sort_key(j, settings, BEFORE_RAMP),
        )
        assert [j.source_id for j in ordered] == ["b", "a"]

    def test_freshness_still_orders_within_a_group(self, settings, job_factory):
        older = job_factory(source_id="old", title="New Grad Engineer", days_old=10)
        newer = job_factory(source_id="new", title="New Grad Developer", days_old=1)
        ordered = sorted(
            [older, newer], key=lambda j: screening_sort_key(j, settings, BEFORE_RAMP),
        )
        assert [j.source_id for j in ordered] == ["new", "old"]

    def test_new_grad_roles_survive_a_tight_cap(self, settings, job_factory):
        """100 fresh ordinary reqs must not crowd out 3 new-grad roles."""
        from jobradar.filters import FilterStats, sort_and_cap

        ordinary = [
            job_factory(source_id=f"o{i}", title="Software Engineer", days_old=0)
            for i in range(100)
        ]
        new_grads = [
            job_factory(source_id=f"n{i}", title="SWE, New Grad 2027", days_old=15)
            for i in range(3)
        ]
        tight = settings.model_copy(deep=True)
        object.__setattr__(tight.run, "max_jobs_to_screen", 5)
        kept = sort_and_cap(
            ordinary + new_grads, tight, stats=FilterStats(), now=BEFORE_RAMP,
        )
        assert {j.source_id for j in kept} >= {"n0", "n1", "n2"}


class TestLocationMerge:
    def test_fingerprint_ignores_location(self):
        """One role in three cities is one job to apply to."""
        assert make_fingerprint("Harvey", "Creative AI Engineer", "San Francisco") == (
            make_fingerprint("Harvey", "Creative AI Engineer", "New York")
        )

    def test_different_titles_still_differ(self):
        assert make_fingerprint("Acme", "Software Engineer") != make_fingerprint(
            "Acme", "Data Engineer"
        )

    def test_different_companies_still_differ(self):
        assert make_fingerprint("Acme", "Software Engineer") != make_fingerprint(
            "Globex", "Software Engineer"
        )

    def test_merge_unions_locations(self, job_factory):
        sf = job_factory(source_id="a", location="San Francisco, CA")
        ny = job_factory(source_id="b", location="New York, NY")
        assert sf.fingerprint == ny.fingerprint
        merged = merge_duplicate(sf, ny)
        assert set(merged.locations) == {"San Francisco, CA", "New York, NY"}
        assert "San Francisco" in merged.location_summary
        assert "New York" in merged.location_summary

    def test_dedupe_collapses_the_harvey_case(self, job_factory):
        """The real duplicate from the live batch."""
        sf = job_factory(
            source_id="h1", company="Harvey", title="Creative AI Engineer",
            location="San Francisco, CA",
        )
        ny = job_factory(
            source_id="h2", company="Harvey", title="Creative AI Engineer",
            location="New York, NY", is_remote=True,
        )
        deduped, _ = dedupe_with_stats([sf, ny])
        assert len(deduped) == 1
        assert len(deduped[0].locations) == 2

    def test_remote_anywhere_means_remote(self, job_factory):
        onsite = job_factory(source_id="a", location="SF", is_remote=False)
        remote = job_factory(source_id="b", location="Remote - US", is_remote=True)
        assert merge_duplicate(onsite, remote).is_remote is True

    def test_us_anywhere_means_us(self, job_factory):
        unknown = job_factory(source_id="a", location="HQ", is_us=None)
        known = job_factory(source_id="b", location="Austin, TX", is_us=True)
        assert merge_duplicate(unknown, known).is_us is True

    def test_exact_date_still_wins_after_the_change(self, job_factory):
        """The location merge must not weaken §3.1 precedence."""
        board = job_factory(
            source=Source.GREENHOUSE, source_id="gh", days_old=30, location="SF",
        )
        aggregator = job_factory(
            source=Source.SIMPLIFY, source_id="sj", days_old=0,
            date_trust=DateTrust.FUZZY, location="San Francisco, CA",
        )
        merged = merge_duplicate(aggregator, board)
        assert merged.source is Source.GREENHOUSE
        assert merged.date_trust is DateTrust.EXACT


class TestDeepSlots:
    def test_deep_is_off_in_the_daily_run(self, settings):
        """The email is a finder now; analysis is on demand via `jobradar deep <id>`."""
        assert settings.run.top_n_deep == 0

    def test_select_for_digest_still_works_if_reenabled(self, settings, job_factory):
        items = []
        for i in range(8):
            job = job_factory(
                source_id=str(i), title=f"New Grad Engineer {i}", days_old=1,
            )
            items.append(
                score_job(
                    job, _screen(scores=dict.fromkeys(MODEL_SCORE_FIELDS, 9)),
                    settings, now=BEFORE_RAMP,
                )
            )
        reenabled = settings.model_copy(deep=True)
        object.__setattr__(reenabled.run, "top_n_deep", 3)
        deep, look = select_for_digest(items, reenabled, now=BEFORE_RAMP)
        assert len(deep) == 3
        assert look
