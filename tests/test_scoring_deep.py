"""Scoring, digest selection, the budget, and stage 2.

The screen fixture in `tests/fixtures/screen/live_batch.json` is the real output of a live
22-job Haiku batch, so the scoring tests run against judgments the model actually produced
rather than ones invented to suit the code.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from jobradar.config import Settings, load_prompt
from jobradar.deep import (
    BulletTweak,
    DeepResult,
    analyze_jobs,
    build_deep_system_prompt,
    build_deep_user_prompt,
    deep_schema,
    verify_bullet_tweaks,
)
from jobradar.llm import LLMError, LLMResult
from jobradar.llm_budget import budget_status
from jobradar.models import CompanyTag
from jobradar.scoring import (
    interest_bonus_for,
    score_all,
    score_job,
    select_for_digest,
)
from jobradar.screen import SCORE_FIELDS, ScreenResult
from jobradar.state import State

LIVE = Path(__file__).parent / "fixtures" / "screen" / "live_batch.json"


def _screen(**over) -> ScreenResult:
    base = {
        "job_id": "x",
        "disqualified": False,
        "disqualify_reason": None,
        "scores": dict.fromkeys(SCORE_FIELDS, 5),
        "recommended_resume": "swe",
        "flags": [],
        "one_line": "ok",
    }
    base.update(over)
    return ScreenResult(**base)


class TestWeighting:
    def test_all_tens_scores_one_hundred(self, settings, job_factory):
        """A new-grad-labeled title also scores 10 on code-computed timing."""
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 10))
        scored = score_job(
            job_factory(days_old=1, title="Software Engineer, New Grad"), screen, settings,
        )
        assert scored.timing.score == 10
        assert scored.score == 100

    def test_all_zeros_scores_only_the_timing_component(self, settings, job_factory):
        """Timing is no longer a model input, so zeroing the model's scores can't zero it.

        The factory's default title is new-grad labeled, so code gives it timing 10 —
        worth exactly the timing weight and nothing else.
        """
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 0))
        scored = score_job(
            job_factory(days_old=1, title="Software Engineer, New Grad"), screen, settings,
        )
        assert scored.score == pytest.approx(settings.scoring_weights.timing, abs=1)

    def test_a_truly_zero_job_scores_zero(self, settings, job_factory):
        """An unlabeled req long before the ramp gets the timing floor too."""
        from datetime import datetime, timezone

        early = datetime(2026, 6, 1, tzinfo=timezone.utc)
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 0))
        scored = score_job(
            job_factory(days_old=1, title="Software Engineer", now_=early),
            screen, settings, now=early,
        )
        floor_points = (
            settings.timing.unlabeled_floor / 10 * settings.scoring_weights.timing
        )
        assert scored.score == pytest.approx(floor_points, abs=1)

    def test_contributions_match_the_weights(self, settings, job_factory):
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 10))
        scored = score_job(
            job_factory(days_old=1, title="Software Engineer, New Grad"), screen, settings,
        )
        for name in SCORE_FIELDS:
            assert scored.contributions[name] == pytest.approx(
                float(getattr(settings.scoring_weights, name))
            )
        assert scored.contributions["timing"] == pytest.approx(
            settings.scoring_weights.timing
        )

    def test_skills_dominates_as_configured(self, settings, job_factory):
        """skills_experience is 30% — the largest single weight by design."""
        high_skills = _screen(
            scores={**dict.fromkeys(SCORE_FIELDS, 0), "skills_experience": 10}
        )
        high_signal = _screen(
            scores={**dict.fromkeys(SCORE_FIELDS, 0), "company_signal": 10}
        )
        job = job_factory(days_old=1)
        assert score_job(job, high_skills, settings).score > score_job(
            job, high_signal, settings
        ).score

    def test_model_is_never_asked_for_a_total(self):
        """The screen schema has no total field — code owns the weighting."""
        from jobradar.screen import screen_schema

        props = screen_schema(5, ["ai_ml", "swe"])["properties"]["results"]["items"]["properties"]
        assert "total" not in props
        assert "score" not in props
        assert set(props["scores"]["properties"]) == set(SCORE_FIELDS)


class TestInterestBonus:
    def test_ai_core_flag_lifts_domain(self, example_settings, job_factory):
        screen = _screen(
            scores={**dict.fromkeys(SCORE_FIELDS, 0), "domain_interest": 7},
            flags=["ai_core"],
        )
        scored = score_job(job_factory(days_old=1), screen, example_settings)
        assert scored.domain_interest_raw == 7
        assert scored.domain_interest_adjusted == pytest.approx(9.0)

    def test_company_tag_also_grants_the_bonus(self, example_settings, job_factory):
        """A robotics role at a tagged company gets the bonus with no flag from the model."""
        job = job_factory(days_old=1)
        job.company_tags = [CompanyTag.ROBOTICS]
        screen = _screen(scores={**dict.fromkeys(SCORE_FIELDS, 0), "domain_interest": 5})
        assert interest_bonus_for(job, screen, example_settings) == {"robotics": 2.0}

    def test_flag_grants_the_bonus_without_a_tag(self, example_settings, job_factory):
        """And a robotics role at an untagged company still gets it."""
        job = job_factory(days_old=1)
        assert job.company_tags == []
        screen = _screen(flags=["robotics"])
        assert "robotics" in interest_bonus_for(job, screen, example_settings)

    def test_bonus_is_capped_at_ten(self, example_settings, job_factory):
        job = job_factory(days_old=1)
        job.company_tags = [CompanyTag.ROBOTICS, CompanyTag.HEALTH_TECH]
        screen = _screen(
            scores={**dict.fromkeys(SCORE_FIELDS, 0), "domain_interest": 9},
            flags=["ai_core", "robotics", "health_tech"],
        )
        scored = score_job(job, screen, example_settings)
        assert scored.domain_interest_adjusted == 10.0

    def test_health_tech_is_a_tiebreaker_not_a_driver(self, example_settings):
        """The shipped example ranks its domains; a tiebreaker scores below a real one."""
        bonus = example_settings.interest_bonus
        assert bonus.points_for("health_tech") < bonus.points_for("ai_core")
        assert bonus.points_for("health_tech") < bonus.points_for("robotics")


class TestFreshnessPenalty:
    def test_stale_jobs_lose_points(self, settings, job_factory, now):
        """Uses an unlabeled title: a new-grad role gets the 120-day threshold instead."""
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 8))
        fresh = score_job(
            job_factory(source_id="a", title="Software Engineer", days_old=1),
            screen, settings, now=now,
        )
        stale = score_job(
            job_factory(source_id="b", title="Software Engineer", days_old=40),
            screen, settings, now=now,
        )
        assert stale.freshness_penalty == settings.freshness.stale_penalty
        assert fresh.score - stale.score == pytest.approx(
            settings.freshness.stale_penalty, abs=1
        )

    def test_penalty_cannot_push_below_zero(self, settings, job_factory, now):
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 0))
        scored = score_job(
            job_factory(title="Software Engineer", days_old=200), screen, settings, now=now,
        )
        assert scored.is_stale
        assert scored.score == 0

    def test_ties_break_toward_recency(self, settings, job_factory, now):
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 7))
        jobs = [
            job_factory(source_id="old", title="A", days_old=5),
            job_factory(source_id="new", title="B", days_old=1),
        ]
        ranked = score_all(jobs, {j.id: screen for j in jobs}, settings, now=now)
        assert ranked[0].job.source_id == "new"


class TestSelection:
    def _scored(self, settings, job_factory, now, **over):
        screen = _screen(scores=dict.fromkeys(SCORE_FIELDS, 9), **over.pop("screen", {}))
        return score_job(job_factory(**over), screen, settings, now=now)

    def test_disqualified_never_reaches_the_digest(self, settings, job_factory, now):
        item = self._scored(
            settings, job_factory, now,
            screen={"disqualified": True, "disqualify_reason": "too_senior"},
        )
        deep, look = select_for_digest([item], settings, now=now)
        assert deep == [] and look == []

    def test_below_threshold_is_excluded(self, settings, job_factory, now):
        weak = score_job(
            job_factory(days_old=1), _screen(scores=dict.fromkeys(SCORE_FIELDS, 2)),
            settings, now=now,
        )
        assert weak.weighted_total < settings.run.min_score_for_email
        deep, look = select_for_digest([weak], settings, now=now)
        assert deep == [] and look == []

    def test_deep_slots_are_capped(self, settings, job_factory, now):
        items = [
            self._scored(settings, job_factory, now, source_id=str(i), title=f"R{i}",
                         days_old=1)
            for i in range(10)
        ]
        deep, _look = select_for_digest(items, settings, now=now)
        assert len(deep) == settings.run.top_n_deep

    def test_stale_job_cannot_take_a_deep_slot(self, settings, job_factory, now):
        """SPEC §3.1: stale is demoted, not excluded — it may appear, not take a slot."""
        stale = self._scored(
            settings, job_factory, now, source_id="s", title="Software Engineer",
            days_old=40,
        )
        assert stale.is_stale
        deep, look = select_for_digest([stale], settings, now=now)
        assert deep == []
        assert [x.job.source_id for x in look] == ["s"]

    def test_title_only_job_cannot_take_a_deep_slot(self, settings, job_factory, now):
        """The user's rule: no resume tailoring against a title alone."""
        titled = self._scored(
            settings, job_factory, now, source_id="t", days_old=1, description="",
        )
        assert titled.job.description_missing
        deep, look = select_for_digest([titled], settings, now=now)
        assert deep == []
        assert [x.job.source_id for x in look] == ["t"]

    def test_a_described_fresh_job_does_take_a_slot(self, settings, job_factory, now):
        """select_for_digest is only used when top_n_deep is re-enabled."""
        reenabled = settings.model_copy(deep=True)
        object.__setattr__(reenabled.run, "top_n_deep", 3)
        ok = self._scored(reenabled, job_factory, now, source_id="ok", days_old=1)
        deep, _ = select_for_digest([ok], reenabled, now=now)
        assert [x.job.source_id for x in deep] == ["ok"]

    def test_stale_does_not_displace_fresh(self, settings, job_factory, now):
        """A high-scoring stale job must not crowd out a lower-scoring fresh one."""
        stale_high = score_job(
            job_factory(source_id="stale", title="A", days_old=40),
            _screen(scores=dict.fromkeys(SCORE_FIELDS, 10)), settings, now=now,
        )
        fresh_low = score_job(
            job_factory(source_id="fresh", title="B", days_old=1),
            _screen(scores=dict.fromkeys(SCORE_FIELDS, 8)), settings, now=now,
        )
        reenabled = settings.model_copy(deep=True)
        object.__setattr__(reenabled.run, "top_n_deep", 3)
        deep, look = select_for_digest(
            score_all(
                [stale_high.job, fresh_low.job],
                {stale_high.job.id: stale_high.screen, fresh_low.job.id: fresh_low.screen},
                reenabled, now=now,
            ),
            reenabled, now=now,
        )
        assert [x.job.source_id for x in deep] == ["fresh"]
        assert [x.job.source_id for x in look] == ["stale"]


class TestLiveBatch:
    """Scoring against the real 22-job Haiku output."""

    @pytest.fixture
    def live(self):
        if not LIVE.exists():
            pytest.skip("live screen fixture not recorded")
        return json.loads(LIVE.read_text())

    def test_fixture_has_22_results(self, live):
        assert len(live["screens"]) == 22

    def test_every_job_scores(self, live, settings):
        from jobradar.models import Job

        jobs = [Job.model_validate(j) for j in live["jobs"]]
        screens = {k: ScreenResult(**v) for k, v in live["screens"].items()}
        scored = score_all(jobs, screens, settings)
        assert len(scored) == 22
        assert all(0 <= s.score <= 100 for s in scored)

    def test_disqualified_sort_last(self, live, settings):
        from jobradar.models import Job

        jobs = [Job.model_validate(j) for j in live["jobs"]]
        screens = {k: ScreenResult(**v) for k, v in live["screens"].items()}
        scored = score_all(jobs, screens, settings)
        first_dq = next(
            (i for i, s in enumerate(scored) if s.disqualified), len(scored)
        )
        assert all(s.disqualified for s in scored[first_dq:])

    def test_model_found_real_disqualifications(self, live):
        """Sanity check on judgment: it did reject things, with reasons."""
        reasons = {
            v["disqualify_reason"] for v in live["screens"].values() if v["disqualified"]
        }
        assert reasons
        assert reasons <= {
            "unpaid_or_low_pay", "already_started", "internship", "non_engineering",
            "qa_only", "internal_tooling_no_ai", "too_senior", "phd_required", "other",
        }


class TestBudget:
    def _settings_with_credit(self, settings, credit: float) -> Settings:
        copy = settings.model_copy(deep=True)
        object.__setattr__(copy.llm.usage, "monthly_credit_usd", credit)
        return copy

    def test_dollar_budget_inactive_when_unset(self, settings, tmp_path):
        status = budget_status(settings, State.load(tmp_path / "s.json"))
        assert settings.llm.usage.monthly_credit_usd == 0.0
        assert status.dollar_budget_active is False
        assert status.can_call

    def test_warns_at_the_warn_fraction(self, settings, tmp_path):
        cfg = self._settings_with_credit(settings, 10.0)
        state = State.load(tmp_path / "s.json")
        state.record_llm_call(estimated_usd=5.1)
        status = budget_status(cfg, state)
        assert status.should_warn
        assert status.can_call
        assert "warning threshold" in status.footer_line()

    def test_stops_at_the_stop_fraction(self, settings, tmp_path):
        cfg = self._settings_with_credit(settings, 10.0)
        state = State.load(tmp_path / "s.json")
        state.record_llm_call(estimated_usd=8.1)
        status = budget_status(cfg, state)
        assert not status.can_call
        assert "80%" in status.stop_reason
        assert "manual re-runs" in status.stop_reason

    def test_headroom_is_left_for_manual_runs(self, settings, tmp_path):
        """Stopping at 80% is the point: 20% stays available."""
        cfg = self._settings_with_credit(settings, 10.0)
        state = State.load(tmp_path / "s.json")
        state.record_llm_call(estimated_usd=8.5)
        status = budget_status(cfg, state)
        assert status.remaining_usd == pytest.approx(1.5)

    def test_below_warn_is_quiet(self, settings, tmp_path):
        cfg = self._settings_with_credit(settings, 10.0)
        state = State.load(tmp_path / "s.json")
        state.record_llm_call(estimated_usd=1.0)
        status = budget_status(cfg, state)
        assert not status.should_warn and status.can_call

    def test_call_caps_still_apply_without_a_dollar_budget(self, settings, tmp_path):
        state = State.load(tmp_path / "s.json")
        for _ in range(settings.llm.usage.max_calls_per_month):
            state.record_llm_call()
        status = budget_status(settings, state)
        assert not status.can_call
        assert "monthly call cap" in status.stop_reason

    def test_per_run_cap_applies(self, settings, tmp_path):
        status = budget_status(
            settings, State.load(tmp_path / "s.json"),
            calls_this_run=settings.llm.usage.max_calls_per_run,
        )
        assert not status.can_call
        assert "per-run" in status.stop_reason

    def test_dollar_budget_takes_precedence_over_calls(self, settings, tmp_path):
        """Dollars are the primary instrument — it should be the reason given."""
        cfg = self._settings_with_credit(settings, 10.0)
        state = State.load(tmp_path / "s.json")
        state.record_llm_call(estimated_usd=9.0)
        status = budget_status(cfg, state, calls_this_run=999)
        assert "budget" in status.stop_reason

    def test_footer_mentions_the_percentage(self, settings, tmp_path):
        cfg = self._settings_with_credit(settings, 20.0)
        state = State.load(tmp_path / "s.json")
        state.record_llm_call(estimated_usd=4.0)
        assert "20%" in budget_status(cfg, state).footer_line()

    def test_month_rollover_resets_the_budget(self, settings, tmp_path):
        from datetime import datetime, timedelta, timezone

        cfg = self._settings_with_credit(settings, 10.0)
        state = State.load(tmp_path / "s.json")
        last_month = datetime(2026, 10, 15, tzinfo=timezone.utc)
        state.record_llm_call(estimated_usd=9.5, when=last_month)
        assert not budget_status(cfg, state, now=last_month).can_call
        assert budget_status(
            cfg, state, now=last_month + timedelta(days=40)
        ).can_call

    def test_bad_fractions_are_rejected(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "llm": {"usage": {"warn_at_fraction": 0.9, "stop_at_fraction": 0.5}},
            })

    def test_fraction_above_one_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "llm": {"usage": {"stop_at_fraction": 1.5}},
            })


class TestDeepSchema:
    def test_prose_fields_require_a_sentence(self):
        """"Real sentences, not keywords" enforced at the schema level."""
        props = deep_schema(["ai_ml", "swe"])["properties"]
        assert props["resume_reason"]["minLength"] >= 15
        for key in ("timing", "level", "comp", "location", "domain"):
            assert props["fit"]["properties"][key]["minLength"] >= 15
        assert props["cover_letter"]["properties"]["reason"]["minLength"] >= 15
        assert props["gotchas"]["items"]["minLength"] >= 15

    def test_notes_is_optional_and_nullable(self):
        schema = deep_schema(["ai_ml", "swe"])
        assert "notes" not in schema["required"]
        assert schema["properties"]["notes"]["type"] == ["string", "null"]

    def test_bullet_tweaks_capped_at_two(self):
        assert deep_schema(["ai_ml", "swe"])["properties"]["bullet_tweaks"]["maxItems"] == 2

    def test_tweaks_must_quote_the_original(self):
        """Required so a tweak can be checked rather than trusted."""
        item = deep_schema(["ai_ml", "swe"])["properties"]["bullet_tweaks"]["items"]
        assert "original" in item["required"]
        assert item["properties"]["original"]["minLength"] >= 20

    def test_cover_letter_verdict_is_an_enum(self):
        props = deep_schema(["ai_ml", "swe"])["properties"]
        verdicts = props["cover_letter"]["properties"]["verdict"]
        assert verdicts["enum"] == ["required", "recommended", "skip"]

    def test_zero_tweaks_is_valid(self):
        """prompts/deep.md: recommending no tweaks is often correct."""
        tweaks = deep_schema(["ai_ml", "swe"])["properties"]["bullet_tweaks"]
        assert tweaks.get("minItems") in (None, 0)


class TestTruthGuardrail:
    def _result(self, **over) -> DeepResult:
        base = {
            "job_id": "x", "fit_score_adjusted": 70, "headline": "h",
            "resume": "swe", "resume_reason": "because it fits the role well",
        }
        base.update(over)
        return DeepResult(**base)

    def test_verbatim_original_passes(self, profile):
        real = (
            "Added endpoints to an internal fleet-status service and wrote its integration tests."
        )
        result = self._result(bullet_tweaks=[
            BulletTweak(section="Contoso Robotics", original=real,
                        tweaked=real.rstrip(".") + ", covering the error paths.",
                        why="mirrors their language")
        ])
        assert verify_bullet_tweaks(result, profile) == []

    def test_invented_original_is_flagged(self, profile):
        """The mechanical half of the truth guardrail."""
        result = self._result(bullet_tweaks=[
            BulletTweak(
                section="Contoso Robotics",
                original="Led a team of twelve engineers across three continents",
                tweaked="Led a large distributed team",
                why="sounds impressive",
            )
        ])
        warnings = verify_bullet_tweaks(result, profile)
        assert len(warnings) == 1
        assert "does not appear verbatim" in warnings[0]

    def test_whitespace_differences_are_tolerated(self, profile):
        result = self._result(bullet_tweaks=[
            BulletTweak(
                section="Contoso Robotics",
                original="Added  endpoints to an internal fleet-status\n"
                         "service and wrote its integration tests.",
                tweaked="x" * 30, why="whitespace should not matter here",
            )
        ])
        assert verify_bullet_tweaks(result, profile) == []

    def test_checks_against_the_recommended_resume(self, profile):
        """An ai_ml-only bullet quoted for the swe resume should flag."""
        ai_only = (
            "Ran evaluation sweeps across model variants and wrote up the comparison for the team."
        )
        assert verify_bullet_tweaks(
            self._result(resume="ai_ml", bullet_tweaks=[
                BulletTweak(section="Northwind Analytics", original=ai_only,
                            tweaked="x" * 30, why="should pass on the ai_ml resume")
            ]), profile,
        ) == []
        assert verify_bullet_tweaks(
            self._result(resume="swe", bullet_tweaks=[
                BulletTweak(section="Northwind Analytics", original=ai_only,
                            tweaked="x" * 30, why="should flag on the swe resume")
            ]), profile,
        ) != []

    def test_no_tweaks_means_no_warnings(self, profile):
        assert verify_bullet_tweaks(self._result(), profile) == []


class TestDeepPrompts:
    def test_system_prompt_fills_the_template(self, profile):
        prompt = build_deep_system_prompt(profile, load_prompt("deep"))
        assert "{{profile.md}}" not in prompt
        assert "MS Computer Science" in prompt
        assert "Fleet Telemetry Dashboard" in prompt  # swe-only project

    def test_reference_example_is_included(self, profile):
        """The worked example is the calibration target — it must reach the model."""
        prompt = build_deep_system_prompt(profile, load_prompt("deep"))
        assert "Reference example" in prompt
        assert "judgment call" in prompt  # the restraint the example is there to teach
        assert "Cumulative GPA" in prompt

    def test_user_prompt_carries_the_screen_result(self, settings, job_factory, now):
        scored = score_job(
            job_factory(days_old=2), _screen(one_line="promising"), settings, now=now,
        )
        prompt = build_deep_user_prompt(scored)
        assert "<screen_result>" in prompt
        assert "promising" in prompt
        assert scored.job.id in prompt

    def test_description_limit_is_higher_than_screening(self, settings, job_factory, now):
        """Stage 2 needs the details stage 1 can afford to truncate."""
        scored = score_job(
            job_factory(days_old=1, description="y" * 30_000), _screen(), settings, now=now,
        )
        prompt = build_deep_user_prompt(scored)
        assert len(prompt) > 20_000


class FakeBackend:
    name = "fake"

    def __init__(self, results):
        self._results = list(results)
        self.calls: list[dict] = []

    def complete(self, *, system_prompt, user_prompt, schema=None, model=None,
                 max_budget_usd=None):
        self.calls.append({"model": model, "user": user_prompt})
        out = self._results.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def preflight(self):
        pass

    def describe(self):
        return self.name


def _deep_payload(job_id: str) -> dict:
    return {
        "job_id": job_id,
        "fit_score_adjusted": 72,
        "headline": "Strong backend fit with real ML exposure",
        "resume": "swe",
        "resume_reason": "The core of the role is backend services, not model building.",
        "bullet_tweaks": [],
        "skills_tweaks": [],
        "fit": {
            "timing": "No stated start date; confirm April 2027 availability works.",
            "level": "Asks for 1-3 years, which is the upper edge of your range.",
            "comp": "Base range is strong for an early-career offer in the Bay Area.",
            "location": "San Mateo is close to Mountain View and fits your preference.",
            "domain": "Applied ML in production, leaning infra rather than modeling.",
            "red_flags": ["On-call duties are real operational work you haven't done."],
        },
        "cover_letter": {
            "verdict": "skip",
            "reason": "A big-company portal with no real reader for a letter.",
        },
        "gotchas": ["Expect an availability date field; use April 2027."],
        "notes": None,
    }


def _llm(job_id: str, **over) -> LLMResult:
    defaults = {
        "structured": _deep_payload(job_id), "cost_usd": 0.0756, "cost_is_billed": False,
        "input_tokens": 100, "output_tokens": 2000, "cache_read_tokens": 21000,
        "duration_ms": 19000, "num_turns": 2, "backend": "fake",
    }
    defaults.update(over)
    return LLMResult(**defaults)


class TestAnalyzeJobs:
    def _one(self, settings, job_factory, now):
        return score_job(job_factory(days_old=1), _screen(), settings, now=now)

    def test_one_call_per_job(self, settings, profile, job_factory, now, tmp_path):
        """Deep analysis is deliberately not batched — see the module docstring."""
        items = [
            score_job(job_factory(source_id=str(i), title=f"R{i}", days_old=1),
                      _screen(), settings, now=now)
            for i in range(3)
        ]
        backend = FakeBackend([_llm(i.job.id) for i in items])
        run = analyze_jobs(
            items, settings=settings, profile=profile,
            prompt_template=load_prompt("deep"), backend=backend,
            state=State.load(tmp_path / "s.json"),
        )
        assert run.calls_made == 3
        assert len(run.results) == 3

    def test_uses_the_deep_model(self, settings, profile, job_factory, now, tmp_path):
        item = self._one(settings, job_factory, now)
        backend = FakeBackend([_llm(item.job.id)])
        analyze_jobs(
            [item], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"), backend=backend,
            state=State.load(tmp_path / "s.json"),
        )
        assert backend.calls[0]["model"] == settings.models.deep

    def test_usage_is_metered(self, settings, profile, job_factory, now, tmp_path):
        item = self._one(settings, job_factory, now)
        state = State.load(tmp_path / "s.json")
        run = analyze_jobs(
            [item], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"),
            backend=FakeBackend([_llm(item.job.id)]), state=state,
        )
        assert state.llm_calls_this_month() == 1
        assert state.llm_estimated_usd_this_month() == pytest.approx(0.0756)
        assert "not billed" in run.usage_line()

    def test_stage_one_calls_count_toward_the_run_cap(
        self, settings, profile, job_factory, now, tmp_path
    ):
        """Otherwise the per-run cap resets between stages and means nothing."""
        item = self._one(settings, job_factory, now)
        run = analyze_jobs(
            [item], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"), backend=FakeBackend([]),
            state=State.load(tmp_path / "s.json"),
            calls_already_made=settings.llm.usage.max_calls_per_run,
        )
        assert run.calls_made == 0
        assert "per-run" in run.stopped_early

    def test_budget_stop_halts_remaining_jobs(
        self, settings, profile, job_factory, now, tmp_path
    ):
        cfg = settings.model_copy(deep=True)
        object.__setattr__(cfg.llm.usage, "monthly_credit_usd", 1.0)
        state = State.load(tmp_path / "s.json")
        state.record_llm_call(estimated_usd=0.95)
        items = [
            score_job(job_factory(source_id=str(i), title=f"R{i}", days_old=1),
                      _screen(), cfg, now=now)
            for i in range(3)
        ]
        run = analyze_jobs(
            items, settings=cfg, profile=profile, prompt_template=load_prompt("deep"),
            backend=FakeBackend([]), state=state,
        )
        assert run.calls_made == 0
        assert "budget" in run.stopped_early

    def test_a_failure_is_retried_then_recorded(
        self, settings, profile, job_factory, now, tmp_path
    ):
        item = self._one(settings, job_factory, now)
        run = analyze_jobs(
            [item], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"),
            backend=FakeBackend([LLMError("x"), LLMError("y")]),
            state=State.load(tmp_path / "s.json"),
        )
        assert run.failed == [item.job.id]
        assert run.results == {}

    def test_truth_warnings_are_surfaced(
        self, settings, profile, job_factory, now, tmp_path
    ):
        item = self._one(settings, job_factory, now)
        payload = _deep_payload(item.job.id)
        payload["bullet_tweaks"] = [{
            "section": "VM 1",
            "original": "Invented a time machine for distributed systems work",
            "tweaked": "Invented a time machine, at production scale",
            "why": "this original is not in the resume at all",
        }]
        run = analyze_jobs(
            [item], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"),
            backend=FakeBackend([_llm(item.job.id, structured=payload)]),
            state=State.load(tmp_path / "s.json"),
        )
        assert item.job.id in run.truth_warnings

    def test_job_id_is_taken_from_our_own_record(
        self, settings, profile, job_factory, now, tmp_path
    ):
        """A wrong echoed id must not misattribute an analysis."""
        item = self._one(settings, job_factory, now)
        payload = _deep_payload("totally-wrong-id")
        run = analyze_jobs(
            [item], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"),
            backend=FakeBackend([_llm(item.job.id, structured=payload)]),
            state=State.load(tmp_path / "s.json"),
        )
        assert set(run.results) == {item.job.id}

    def test_missing_structured_output_is_retried(
        self, settings, profile, job_factory, now, tmp_path
    ):
        item = self._one(settings, job_factory, now)
        run = analyze_jobs(
            [item], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"),
            backend=FakeBackend([
                _llm(item.job.id, structured=None), _llm(item.job.id),
            ]),
            state=State.load(tmp_path / "s.json"),
        )
        assert len(run.results) == 1
        assert run.calls_made == 2

    def test_empty_input_makes_no_calls(self, settings, profile, tmp_path):
        backend = FakeBackend([])
        run = analyze_jobs(
            [], settings=settings, profile=profile,
            prompt_template=load_prompt("deep"), backend=backend,
            state=State.load(tmp_path / "s.json"),
        )
        assert run.calls_made == 0
        assert backend.calls == []
