"""The finder restructure: age ceiling, bonus cap, skills floor, and recovery.

Each of these exists because the first real digest got something wrong: it led with
prestige roles that were a poor skills fit, carried 100-day-old postings, and listed
title-only jobs beside ones that had actually been read.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from jobradar.config import Settings
from jobradar.models import CompanyTag, Source
from jobradar.recover import BoardRef, parse_board_url, recover_descriptions
from jobradar.scoring import interest_bonus_for, score_job, select_for_email
from jobradar.screen import MODEL_SCORE_FIELDS, ScreenResult

NOW = datetime(2026, 11, 22, 15, 0, tzinfo=timezone.utc)


def _screen(**over) -> ScreenResult:
    base = {
        "job_id": "x", "disqualified": False, "disqualify_reason": None,
        "scores": dict.fromkeys(MODEL_SCORE_FIELDS, 7),
        "recommended_resume": "swe", "flags": [], "one_line": "ok",
    }
    base.update(over)
    return ScreenResult(**base)


def _scored(settings, job_factory, **over):
    screen_kwargs = over.pop("screen", {})
    job = job_factory(now_=NOW, **over)
    return score_job(job, _screen(job_id=job.id, **screen_kwargs), settings, now=NOW)


class TestInterestBonusCap:
    def test_total_is_capped(self, example_settings, job_factory):
        """Uncapped this reached +5.5 and pinned domain_interest at 10."""
        job = job_factory()
        job.company_tags = [CompanyTag.ROBOTICS, CompanyTag.HEALTH_TECH]
        screen = _screen(flags=["ai_core", "robotics", "health_tech"])
        applied = interest_bonus_for(job, screen, example_settings)
        assert sum(applied.values()) == pytest.approx(example_settings.interest_bonus.max_total)

    def test_components_still_add_up_to_the_capped_total(self, example_settings, job_factory):
        job = job_factory()
        job.company_tags = [CompanyTag.ROBOTICS, CompanyTag.HEALTH_TECH]
        applied = interest_bonus_for(
            job, _screen(flags=["ai_core", "robotics", "health_tech"]), example_settings,
        )
        assert len(applied) == 3
        assert all(v > 0 for v in applied.values())

    def test_a_single_bonus_under_the_cap_is_untouched(self, example_settings, job_factory):
        applied = interest_bonus_for(
            job_factory(), _screen(flags=["health_tech"]), example_settings,
        )
        points = example_settings.interest_bonus.points_for("health_tech")
        assert applied == {"health_tech": points}

    def test_bonus_cannot_outweigh_skills(self, example_settings, job_factory):
        """The whole point: interest tilts a close call, it doesn't overrule skills."""
        weak_skills_high_interest = _scored(
            example_settings, job_factory, source_id="a", title="Robotics Engineer New Grad",
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 5),
                               "skills_experience": 1, "domain_interest": 9}},
        )
        weak_skills_high_interest.job.company_tags = [
            CompanyTag.ROBOTICS, CompanyTag.HEALTH_TECH,
        ]
        strong_skills = _scored(
            example_settings, job_factory, source_id="b", title="Software Engineer New Grad",
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 5),
                               "skills_experience": 9, "domain_interest": 4}},
        )
        assert strong_skills.score > weak_skills_high_interest.score


class TestTitleOnlySkillsCap:
    def test_skills_is_capped_for_title_only_jobs(self, settings, job_factory):
        scored = _scored(
            settings, job_factory, description="",
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 5),
                               "skills_experience": 9}},
        )
        assert scored.job.description_missing
        assert scored.raw_score("skills_experience") == settings.digest.title_only_skills_cap
        assert scored.skills_capped

    def test_described_jobs_are_untouched(self, settings, job_factory):
        scored = _scored(
            settings, job_factory,
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 5),
                               "skills_experience": 9}},
        )
        assert scored.raw_score("skills_experience") == 9
        assert not scored.skills_capped

    def test_a_low_title_only_score_is_not_raised(self, settings, job_factory):
        scored = _scored(
            settings, job_factory, description="",
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 5),
                               "skills_experience": 2}},
        )
        assert scored.raw_score("skills_experience") == 2


class TestAgeCeiling:
    def test_old_jobs_are_excluded_from_the_email(self, settings, job_factory):
        """A hard ceiling, not a penalty: a 100-day-old req isn't today's news."""
        old = _scored(
            settings, job_factory, source_id="old",
            title="Software Engineer New Grad", days_old=100,
            screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)},
        )
        selection = select_for_email([old], settings, now=NOW)
        assert selection.described == []
        assert selection.excluded_old == 1

    def test_the_ceiling_applies_to_new_grad_roles_too(self, settings, job_factory):
        """New-grad roles get a longer staleness threshold but not a longer email window."""
        ng = _scored(
            settings, job_factory, title="[2027] Software Engineer New Grad",
            days_old=60, screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)},
        )
        assert ng.is_new_grad
        assert not ng.is_stale  # 60 < stale_after_days_new_grad
        assert select_for_email([ng], settings, now=NOW).excluded_old == 1

    def test_jobs_inside_the_window_are_kept(self, settings, job_factory):
        fresh = _scored(
            settings, job_factory, title="Software Engineer New Grad", days_old=10,
            screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)},
        )
        assert len(select_for_email([fresh], settings, now=NOW).described) == 1

    def test_the_boundary_is_inclusive(self, settings, job_factory):
        at_limit = _scored(
            settings, job_factory, title="SWE New Grad",
            days_old=settings.digest.max_posting_age_days,
            screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)},
        )
        assert len(select_for_email([at_limit], settings, now=NOW).described) == 1

    def test_the_window_is_one_config_value(self, settings, job_factory):
        tight = settings.model_copy(deep=True)
        object.__setattr__(tight.digest, "max_posting_age_days", 7)
        job = _scored(
            tight, job_factory, title="SWE New Grad", days_old=10,
            screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)},
        )
        assert select_for_email([job], tight, now=NOW).excluded_old == 1


class TestReservedSlots:
    def _mk(self, settings, job_factory, skills, idx, days_old=2):
        return _scored(
            settings, job_factory, source_id=f"j{idx}", title=f"SWE New Grad {idx}",
            days_old=days_old,
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 9),
                               "skills_experience": skills}},
        )

    def test_head_requires_the_skills_floor(self, settings, job_factory):
        """Prestige roles with weak skills fit must not lead the email."""
        weak = [self._mk(settings, job_factory, 2, i) for i in range(8)]
        strong = [self._mk(settings, job_factory, 8, 100 + i) for i in range(3)]
        selection = select_for_email(weak + strong, settings, now=NOW)
        head = selection.described[: settings.digest.reserved_slots]
        for item in head[:3]:
            assert item.raw_score("skills_experience") >= settings.digest.min_skills_for_top

    def test_weak_jobs_still_appear_below(self, settings, job_factory):
        weak = [self._mk(settings, job_factory, 2, i) for i in range(6)]
        strong = [self._mk(settings, job_factory, 8, 100 + i) for i in range(2)]
        selection = select_for_email(weak + strong, settings, now=NOW)
        assert len(selection.described) > 2
        assert any(
            s.raw_score("skills_experience") < settings.digest.min_skills_for_top
            for s in selection.described
        )

    def test_top_n_is_respected(self, settings, job_factory):
        jobs = [self._mk(settings, job_factory, 8, i) for i in range(20)]
        selection = select_for_email(jobs, settings, now=NOW)
        assert len(selection.described) == settings.digest.top_n

    def test_title_only_never_enters_the_main_list(self, settings, job_factory):
        described = [self._mk(settings, job_factory, 8, 1)]
        bare = _scored(
            settings, job_factory, source_id="t", title="SWE New Grad",
            days_old=2, description="",
            screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)},
        )
        selection = select_for_email([*described, bare], settings, now=NOW)
        assert [s.job.source_id for s in selection.described] == ["j1"]
        assert [s.job.source_id for s in selection.title_only] == ["t"]

    def test_disqualified_are_excluded_and_counted(self, settings, job_factory):
        dq = _scored(
            settings, job_factory, title="SWE New Grad", days_old=1,
            screen={"disqualified": True, "disqualify_reason": "too_senior"},
        )
        selection = select_for_email([dq], settings, now=NOW)
        assert selection.described == []
        assert selection.excluded_disqualified == 1


class TestUrlParsing:
    @pytest.mark.parametrize("url,expected", [
        ("https://job-boards.greenhouse.io/acme/jobs/5092069007",
         BoardRef("greenhouse", "acme", "5092069007")),
        ("https://boards.greenhouse.io/acme/jobs/123",
         BoardRef("greenhouse", "acme", "123")),
        ("https://job-boards.eu.greenhouse.io/agency/jobs/4835696101",
         BoardRef("greenhouse", "agency", "4835696101")),
        ("https://jobs.lever.co/dexterity/abc-def",
         BoardRef("lever", "dexterity", "abc-def")),
        ("https://jobs.ashbyhq.com/realm/56d8b433-31ad",
         BoardRef("ashby", "realm", "56d8b433-31ad")),
    ])
    def test_board_urls_parse(self, url, expected):
        assert parse_board_url(url) == expected

    @pytest.mark.parametrize("url", [
        "https://amazon.jobs/en/jobs/123",
        "https://globalhr.wd5.myworkdayjobs.com/x/job/y",
        "https://apply.workable.com/acme/j/ABC/",
        "https://jobs.smartrecruiters.com/acme/123",
        "https://job-boards.greenhouse.io/acme/notjobs/5",
        "https://job-boards.greenhouse.io/acme",
        None,
        "",
        "not a url",
    ])
    def test_non_board_urls_return_none(self, url):
        assert parse_board_url(url) is None


class FakeClient:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get_json(self, url, **kwargs):
        self.calls.append(url)
        for pattern, payload in self.routes.items():
            if pattern in url:
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise KeyError(url)


class TestRecovery:
    def _bare(self, job_factory, url, **over):
        return job_factory(
            source=Source.SIMPLIFY, description="", url=url, apply_url=url, **over,
        )

    def test_greenhouse_description_is_recovered(self, job_factory):
        url = "https://job-boards.greenhouse.io/acme/jobs/123"
        job = self._bare(job_factory, url)
        assert job.description_missing
        client = FakeClient({
            "boards-api.greenhouse.io": {"content": "<p>" + "Real posting text. " * 40 + "</p>"},
        })
        jobs, report = recover_descriptions([job], client)
        assert report.recovered == 1
        assert not jobs[0].description_missing
        assert "Real posting text." in jobs[0].description_text

    def test_lever_description_is_recovered(self, job_factory):
        url = "https://jobs.lever.co/acme/abc"
        client = FakeClient({
            "api.lever.co": {"descriptionPlain": "Lever posting body. " * 40},
        })
        _jobs, report = recover_descriptions([self._bare(job_factory, url)], client)
        assert report.recovered == 1
        assert report.by_ats == {"lever": 1}

    def test_ashby_description_is_recovered(self, job_factory):
        url = "https://jobs.ashbyhq.com/acme/uuid-1"
        client = FakeClient({
            "posting-api/job-board/acme": {
                "jobs": [{"id": "uuid-1", "descriptionPlain": "Ashby body. " * 40}],
            },
        })
        _jobs, report = recover_descriptions([self._bare(job_factory, url)], client)
        assert report.recovered == 1

    def test_non_board_urls_are_not_attempted(self, job_factory):
        job = self._bare(job_factory, "https://amazon.jobs/en/jobs/1")
        client = FakeClient({})
        jobs, report = recover_descriptions([job], client)
        assert report.attempted == 0
        assert report.not_board_hosted == 1
        assert client.calls == []
        assert jobs[0].description_missing

    def test_a_failure_leaves_the_job_title_only(self, job_factory):
        import httpx

        url = "https://job-boards.greenhouse.io/acme/jobs/123"
        client = FakeClient({"boards-api.greenhouse.io": httpx.HTTPError("404")})
        jobs, report = recover_descriptions([self._bare(job_factory, url)], client)
        assert report.failed == 1
        assert jobs[0].description_missing

    def test_a_too_short_body_counts_as_a_failure(self, job_factory):
        url = "https://job-boards.greenhouse.io/acme/jobs/123"
        client = FakeClient({"boards-api.greenhouse.io": {"content": "<p>Hi</p>"}})
        jobs, report = recover_descriptions([self._bare(job_factory, url)], client)
        assert report.failed == 1
        assert jobs[0].description_missing

    def test_described_jobs_are_skipped(self, job_factory):
        job = job_factory(source=Source.SIMPLIFY, description="x" * 500)
        client = FakeClient({})
        _jobs, report = recover_descriptions([job], client)
        assert report.attempted == 0
        assert client.calls == []

    def test_board_sourced_jobs_are_not_touched(self, job_factory):
        """Only aggregator jobs need recovery; boards already gave us the text."""
        job = job_factory(source=Source.GREENHOUSE, description="")
        client = FakeClient({})
        _jobs, report = recover_descriptions([job], client)
        assert report.attempted == 0

    def test_recovered_comp_is_attached(self, job_factory):
        url = "https://jobs.lever.co/acme/abc"
        client = FakeClient({
            "api.lever.co": {
                "descriptionPlain": "Body. " * 50,
                "salaryRange": {"min": 150000, "max": 200000, "interval": "per-year-salary"},
            },
        })
        jobs, _report = recover_descriptions([self._bare(job_factory, url)], client)
        assert jobs[0].comp_min == 150_000

    def test_report_summarizes(self, job_factory):
        url = "https://job-boards.greenhouse.io/acme/jobs/1"
        client = FakeClient({
            "boards-api.greenhouse.io": {"content": "<p>" + "Text. " * 60 + "</p>"},
        })
        _jobs, report = recover_descriptions(
            [self._bare(job_factory, url),
             self._bare(job_factory, "https://amazon.jobs/x/jobs/1", source_id="2")],
            client,
        )
        summary = report.summary()
        assert "1/1 descriptions recovered" in summary
        assert "not board-hosted" in summary


class TestConfigValidation:
    def test_screen_version_is_set(self, settings):
        """Cached screen results are tagged with this, so it must be a positive integer.

        Bump it after changing prompts/screen.md or the interest-domain flags; every
        stored result then re-screens exactly once.
        """
        assert settings.llm.screen_version >= 1

    def test_digest_and_backlog_windows_exist(self, settings):
        assert settings.digest.max_posting_age_days == 14
        assert settings.backlog.max_posting_age_days == 30

    def test_backlog_window_is_wider_than_the_email(self, settings):
        assert settings.backlog.max_posting_age_days > settings.digest.max_posting_age_days

    def test_bad_bonus_cap_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "interest_bonus": {"max_total": "lots"},
            })


class TestDateUpgradeOnRecovery:
    """Recovery must take the board's exact date, not just its text.

    SPEC 3.1 says a board's exact date beats an aggregator's fuzzy one. Recovery was
    fetching the board record for its description and then leaving Simplify's fuzzy date
    in place — so the first regenerated digest said "posted ~8 days ago" about jobs whose
    exact publish date we were already holding.
    """

    def _bare(self, job_factory, url, **over):
        from jobradar.models import DateTrust

        return job_factory(
            source=Source.SIMPLIFY, description="", url=url, apply_url=url,
            date_trust=DateTrust.FUZZY, **over,
        )

    def test_greenhouse_date_replaces_the_fuzzy_one(self, job_factory):
        from jobradar.models import DateTrust

        job = self._bare(job_factory, "https://job-boards.greenhouse.io/acme/jobs/1")
        assert job.date_trust is DateTrust.FUZZY
        client = FakeClient({
            "boards-api.greenhouse.io": {
                "content": "<p>" + "Body text. " * 60 + "</p>",
                "first_published": "2026-11-20T10:00:00-08:00",
                "updated_at": "2026-11-21T10:00:00-08:00",
            },
        })
        jobs, report = recover_descriptions([job], client)
        assert report.dates_upgraded == 1
        assert jobs[0].date_trust is DateTrust.EXACT
        # first_published, not updated_at.
        assert jobs[0].posted_at_source == "first_published"
        assert jobs[0].posted_at.day == 20

    def test_lever_created_at_is_used(self, job_factory):
        from jobradar.models import DateTrust

        client = FakeClient({
            "api.lever.co": {
                "descriptionPlain": "Body. " * 60,
                "createdAt": 1795939200000,
            },
        })
        jobs, report = recover_descriptions(
            [self._bare(job_factory, "https://jobs.lever.co/acme/abc")], client,
        )
        assert jobs[0].date_trust is DateTrust.EXACT
        assert jobs[0].posted_at_source == "createdAt"
        assert report.dates_upgraded == 1

    def test_ashby_published_at_is_used(self, job_factory):
        from jobradar.models import DateTrust

        client = FakeClient({
            "posting-api/job-board/acme": {
                "jobs": [{
                    "id": "u1", "descriptionPlain": "Body. " * 60,
                    "publishedAt": "2026-11-18T20:50:04.289+00:00",
                }],
            },
        })
        jobs, _r = recover_descriptions(
            [self._bare(job_factory, "https://jobs.ashbyhq.com/acme/u1")], client,
        )
        assert jobs[0].date_trust is DateTrust.EXACT
        assert jobs[0].posted_at.day == 18

    def test_an_existing_exact_date_is_never_overwritten(self, job_factory):
        """Guard against regressing the §3.1 precedence in the other direction."""
        from jobradar.models import DateTrust

        job = job_factory(
            source=Source.SIMPLIFY, description="",
            url="https://job-boards.greenhouse.io/acme/jobs/1",
            apply_url="https://job-boards.greenhouse.io/acme/jobs/1",
            days_old=5, date_trust=DateTrust.EXACT,
        )
        original = job.posted_at
        client = FakeClient({
            "boards-api.greenhouse.io": {
                "content": "<p>" + "Body. " * 60 + "</p>",
                "first_published": "2020-01-01T00:00:00Z",
            },
        })
        jobs, report = recover_descriptions([job], client)
        assert jobs[0].posted_at == original
        assert report.dates_upgraded == 0

    def test_no_date_on_the_board_leaves_the_job_alone(self, job_factory):
        from jobradar.models import DateTrust

        client = FakeClient({
            "boards-api.greenhouse.io": {"content": "<p>" + "Body. " * 60 + "</p>"},
        })
        jobs, report = recover_descriptions(
            [self._bare(job_factory, "https://job-boards.greenhouse.io/acme/jobs/1")],
            client,
        )
        assert report.recovered == 1
        assert report.dates_upgraded == 0
        assert jobs[0].date_trust is DateTrust.FUZZY

    def test_unlisted_ashby_posting_is_not_recovered(self, job_factory):
        client = FakeClient({
            "posting-api/job-board/acme": {
                "jobs": [{
                    "id": "u1", "isListed": False,
                    "descriptionPlain": "Body. " * 60,
                }],
            },
        })
        jobs, report = recover_descriptions(
            [self._bare(job_factory, "https://jobs.ashbyhq.com/acme/u1")], client,
        )
        assert report.failed == 1
        assert jobs[0].description_missing

    def test_one_ashby_board_serves_several_postings(self, job_factory):
        """Siblings on one board must not each cost a request."""
        client = FakeClient({
            "posting-api/job-board/acme": {
                "jobs": [
                    {"id": "u1", "descriptionPlain": "First body. " * 60,
                     "publishedAt": "2026-11-18T00:00:00Z"},
                    {"id": "u2", "descriptionPlain": "Second body. " * 60,
                     "publishedAt": "2026-11-19T00:00:00Z"},
                ],
            },
        })
        jobs = [
            self._bare(job_factory, "https://jobs.ashbyhq.com/acme/u1", source_id="a"),
            self._bare(job_factory, "https://jobs.ashbyhq.com/acme/u2", source_id="b",
                       title="Another Role"),
        ]
        out, report = recover_descriptions(jobs, client)
        assert report.recovered == 2
        assert len([c for c in client.calls if "job-board/acme" in c]) == 1
        assert all(not j.description_missing for j in out)


class TestRegionHandling:
    """Location weight and the out-of-region slot cap.

    The previous digest had 6 of 10 entries outside the Bay Area, with the model's own
    one-liners saying "far from Bay Area" and "out of region" — the screening judgment
    was right and the scoring was ignoring it, because location was only 10% and
    "other US" scores 3-5 against 10, a difference of 5-7 points out of 100.
    """

    @pytest.fixture
    def settings(self, settings):
        """A Bay Area region, whatever the shipped settings.yaml happens to prefer.

        These tests cover `_BAY_ALIASES` in normalize.py — "SF", "South SF", "Bay Area" —
        which is region-specific code. Pinning the list here keeps that coverage alive
        when a fork retunes `filters.locations.preferred` to its own metro.
        """
        return settings.model_copy(deep=True, update={
            "filters": settings.filters.model_copy(deep=True, update={
                "locations": settings.filters.locations.model_copy(
                    update={"preferred": [
                        "San Francisco", "South San Francisco", "San Mateo",
                        "Palo Alto", "Mountain View", "Sunnyvale", "San Jose",
                        "Oakland", "Bay Area",
                    ]},
                ),
            }),
        })

    def _at(self, settings, job_factory, locations, **over):
        screen_kwargs = over.pop("screen", {})
        job = job_factory(
            location=" | ".join(locations), now_=NOW,
            title=over.pop("title", "Software Engineer New Grad"), **over,
        )
        job.locations = list(locations)
        return score_job(
            job, _screen(job_id=job.id, **screen_kwargs), settings, now=NOW,
        )

    def test_any_location_counts_as_bay_area(self, settings, job_factory):
        """"SF | NYC" is an SF option — you would take the SF seat."""
        assert not self._at(settings, job_factory, ["SF", "NYC"]).out_of_region

    def test_abbreviations_are_recognized(self, settings, job_factory):
        for locs in (["SF"], ["South SF"], ["Bay Area"], ["Mountain View, CA"]):
            assert not self._at(settings, job_factory, locs).out_of_region, locs

    def test_genuinely_out_of_region(self, settings, job_factory):
        for locs in (["NYC"], ["Houston, TX"], ["Needham, MA"], ["Washington, DC"]):
            assert self._at(settings, job_factory, locs).out_of_region, locs

    def test_remote_counts_as_in_region(self, settings, job_factory):
        scored = self._at(settings, job_factory, ["Remote in USA"], is_remote=True)
        assert not scored.out_of_region

    def test_a_mixed_list_passes_on_one_match(self, settings, job_factory):
        assert not self._at(
            settings, job_factory, ["Austin, TX", "San Jose, CA"]
        ).out_of_region

    def test_the_location_weight_now_decides(self, settings, job_factory):
        """The gap between a Bay Area and an out-of-region role, all else equal.

        Note the `location` *subscore* still comes from the model (10 for Bay Area, 3-5
        for other US, per prompts/screen.md) — `out_of_region` is a separate code-side
        flag used for the slot cap, not an input to the score. What changed is the
        weight: the same 6-point subscore gap is now worth 12 points, not 6.
        """
        bay = self._at(
            settings, job_factory, ["Mountain View, CA"], source_id="a",
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 7), "location": 10}},
        )
        away = self._at(
            settings, job_factory, ["Houston, TX"], source_id="b",
            screen={"scores": {**dict.fromkeys(MODEL_SCORE_FIELDS, 7), "location": 4}},
        )
        assert bay.score > away.score
        gap = bay.score - away.score
        assert gap == pytest.approx(12, abs=1), gap

        # At the old weight of 10 the same gap was only 6 points — not enough to sink a
        # 78 below a 61, which is how Houston outranked Sunnyvale.
        old = settings.model_copy(deep=True)
        object.__setattr__(old.scoring_weights, "location", 10.0)
        object.__setattr__(old.scoring_weights, "domain_interest", 20.0)
        bay_old = score_job(bay.job, bay.screen, old, now=NOW)
        away_old = score_job(away.job, away.screen, old, now=NOW)
        assert (bay_old.score - away_old.score) < gap

    def test_out_of_region_is_capped_in_the_email(self, settings, job_factory):
        away = [
            self._at(
                settings, job_factory, ["Houston, TX"], source_id=f"o{i}",
                title=f"SWE New Grad {i}",
                screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)},
            )
            for i in range(8)
        ]
        selection = select_for_email(away, settings, now=NOW)
        assert len(selection.described) == settings.digest.max_out_of_region
        assert selection.out_of_region_shown == settings.digest.max_out_of_region
        assert selection.excluded_out_of_region == 8 - settings.digest.max_out_of_region

    def test_local_jobs_fill_the_remaining_slots(self, settings, job_factory):
        away = [
            self._at(settings, job_factory, ["Houston, TX"], source_id=f"o{i}",
                     title=f"Away SWE New Grad {i}",
                     screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)})
            for i in range(6)
        ]
        local = [
            self._at(settings, job_factory, ["San Jose, CA"], source_id=f"l{i}",
                     title=f"Local SWE New Grad {i}",
                     screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 6)})
            for i in range(6)
        ]
        selection = select_for_email([*away, *local], settings, now=NOW)
        shown_away = sum(1 for s in selection.described if s.out_of_region)
        shown_local = sum(1 for s in selection.described if not s.out_of_region)
        # 3 out-of-region (the cap) plus every local job, even though the local jobs
        # score lower — the cap is a ceiling on away jobs, not a floor on score.
        assert shown_away == settings.digest.max_out_of_region
        assert shown_local == len(local)
        assert selection.excluded_out_of_region == len(away) - shown_away

    def test_the_cap_is_configurable(self, settings, job_factory):
        strict = settings.model_copy(deep=True)
        object.__setattr__(strict.digest, "max_out_of_region", 0)
        away = [
            self._at(strict, job_factory, ["NYC"], source_id=f"o{i}",
                     title=f"SWE New Grad {i}",
                     screen={"scores": dict.fromkeys(MODEL_SCORE_FIELDS, 9)})
            for i in range(3)
        ]
        assert select_for_email(away, strict, now=NOW).described == []


class TestReqIdDedupe:
    """Merging reposts of the same requisition at the same company.

    The title fingerprint missed these: Salesforce posted one role as "Software
    Engineering AMTS New Grad" (JR368047) and "Software Engineer New Grad"
    (JR368047-1), and both reached the digest.
    """

    def _sf(self, title, req, source_id):
        from jobradar.sources.simplify import SimplifySource

        return SimplifySource.parse([{
            "id": source_id, "title": title, "company_name": "Salesforce",
            "active": True, "is_visible": True, "degrees": ["Bachelor's"],
            "locations": ["San Francisco, CA"], "date_posted": 1795939200,
            "url": (
                "https://salesforce.wd12.myworkdayjobs.com/x/job/"
                f"California---San-Francisco/Role_{req}"
            ),
        }])[0]

    def test_the_real_salesforce_pair_merges(self):
        from jobradar.freshness import dedupe_with_stats

        a = self._sf("Software Engineering AMTS New Grad", "JR368047-1", "s1")
        b = self._sf("Software Engineer New Grad", "JR368047", "s2")
        assert a.fingerprint != b.fingerprint  # titles differ, so pass 1 misses them
        assert a.req_key == b.req_key
        out, discarded = dedupe_with_stats([a, b])
        assert len(out) == 1
        assert sum(discarded.values()) == 1

    def test_different_requisitions_stay_separate(self):
        from jobradar.freshness import dedupe_with_stats

        a = self._sf("Software Engineer New Grad", "JR368047", "s1")
        b = self._sf("Data Engineer New Grad", "JR999999", "s2")
        assert len(dedupe_with_stats([a, b])[0]) == 2

    def test_same_req_at_different_companies_stays_separate(self, job_factory):
        from jobradar.freshness import dedupe_with_stats
        from jobradar.models import req_fingerprint

        assert req_fingerprint("Acme", "JR1234") != req_fingerprint("Globex", "JR1234")
        a = job_factory(
            source_id="a", company="Acme", title="A",
            url="https://acme.wd5.myworkdayjobs.com/x/job/y/Role_JR123456",
        )
        b = job_factory(
            source_id="b", company="Globex", title="B",
            url="https://globex.wd5.myworkdayjobs.com/x/job/y/Role_JR123456",
        )
        assert len(dedupe_with_stats([a, b])[0]) == 2

    def test_jobs_without_a_req_id_pass_through(self, job_factory):
        from jobradar.freshness import dedupe_by_req_id

        jobs = [
            job_factory(source_id=str(i), title=f"Role {i}") for i in range(3)
        ]
        assert all(j.req_key is None for j in jobs)
        assert len(dedupe_by_req_id(jobs)) == 3

    def test_greenhouse_requisition_field_is_used(self):
        from jobradar.sources.greenhouse import GreenhouseSource

        jobs = GreenhouseSource.parse({"jobs": [{
            "id": 1, "title": "Software Engineer",
            "location": {"name": "San Francisco, CA"},
            "first_published": "2026-11-19T00:00:00Z",
            "absolute_url": "https://example.com/1",
            "requisition_id": "REQ-26-1145-01",
        }]}, slug="acme")
        assert jobs[0].req_id == "REQ-26-1145-01"

    def test_repost_suffix_stripping(self):
        from jobradar.models import strip_repost_suffix

        assert strip_repost_suffix("JR368047-1") == "JR368047"
        assert strip_repost_suffix("JR368047") == "JR368047"
        assert strip_repost_suffix("REQ-26-1145-01") == "REQ-26-1145"
        assert strip_repost_suffix(None) is None

    def test_stripping_never_empties_the_id(self):
        from jobradar.models import strip_repost_suffix

        # An all-digits id must not be stripped to nothing.
        assert strip_repost_suffix("12345") == "12345"

    def test_merge_order_does_not_matter(self):
        from jobradar.freshness import dedupe_with_stats

        a = self._sf("Software Engineering AMTS New Grad", "JR368047-1", "s1")
        b = self._sf("Software Engineer New Grad", "JR368047", "s2")
        assert len(dedupe_with_stats([a, b])[0]) == len(dedupe_with_stats([b, a])[0]) == 1


class TestBadgeRemoved:
    def test_no_graduation_cap_in_the_email(self, settings, job_factory):
        """Every job reaching the email is new-grad labeled, so the badge said nothing."""
        from jobradar.digest import render_digest

        job = job_factory(title="Software Engineer New Grad", days_old=2, now_=NOW)
        scored = score_job(job, _screen(job_id=job.id), settings, now=NOW)
        out = render_digest(
            settings=settings, described=[scored], footer_line="x", now=NOW,
        )
        assert "\U0001F393" not in out.text
        assert "127891" not in out.html  # the HTML entity form

    def test_out_of_region_is_marked_instead(self, settings, job_factory):
        from jobradar.digest import render_digest

        job = job_factory(
            title="Software Engineer New Grad", location="Houston, TX", days_old=2,
            now_=NOW,
        )
        job.locations = ["Houston, TX"]
        scored = score_job(job, _screen(job_id=job.id), settings, now=NOW)
        out = render_digest(
            settings=settings, described=[scored], footer_line="x", now=NOW,
        )
        assert "out of region" in out.text
        assert "out of region" in out.html


class TestHeavyTravel:
    """`heavy_travel` keeps a job out of the email without disqualifying it.

    Sieve's "Deployment Engineer" survived at the bottom of the last digest despite its
    own one-liner reading "75-85% global travel" — it's in SF, so it lost nothing on
    location. Travel that heavy is a different job shape, not a lower-scoring one.
    """

    def _travel(self, settings, job_factory, **over):
        flags = over.pop("flags", ["heavy_travel"])
        job = job_factory(title="Deployment Engineer New Grad", days_old=2, now_=NOW, **over)
        return score_job(
            job,
            _screen(job_id=job.id, flags=flags,
                    scores=dict.fromkeys(MODEL_SCORE_FIELDS, 9)),
            settings, now=NOW,
        )

    def test_flagged_jobs_are_kept_out_of_the_email(self, settings, job_factory):
        selection = select_for_email([self._travel(settings, job_factory)], settings, now=NOW)
        assert selection.described == []
        assert selection.title_only == []
        assert selection.excluded_flagged == 1

    def test_unflagged_jobs_are_unaffected(self, settings, job_factory):
        scored = self._travel(settings, job_factory, flags=["ai_core"])
        assert len(select_for_email([scored], settings, now=NOW).described) == 1

    def test_it_is_not_a_disqualification(self, settings, job_factory):
        """The job keeps its score, so it still reaches the backlog."""
        scored = self._travel(settings, job_factory)
        assert not scored.disqualified
        assert scored.weighted_total >= settings.run.min_score_for_email

    def test_flagged_jobs_still_reach_the_backlog(self, settings, job_factory, tmp_path):
        from dataclasses import asdict

        from jobradar.backlog import build_backlog
        from jobradar.screen import content_hash
        from jobradar.state import State

        scored = self._travel(settings, job_factory)
        state = State.load(tmp_path / "state.json")
        state.record_seen([scored.job])
        state.record_screen(
            scored.job.id, content_hash(scored.job), settings.llm.screen_version,
            asdict(scored.screen),
        )
        result = build_backlog(
            [scored.job], settings=settings, state=state, now=NOW,
        )
        assert len(result.entries) == 1

    def test_the_flag_is_in_the_schema_and_the_prompt(self):
        from jobradar.config import load_prompt
        from jobradar.screen import screen_schema

        enum = screen_schema(5, ["ai_ml", "swe"])["properties"]["results"]["items"][
            "properties"]["flags"]["items"]["enum"]
        assert "heavy_travel" in enum
        prompt = load_prompt("screen")
        assert "heavy_travel" in prompt
        assert "50%" in prompt


class TestNonEngineeringGuidance:
    """The prompt now judges duties, not titles.

    Perplexity's "Member of Technical Staff - AI Policy and Strategic Initiatives"
    reached #7 at $220-405k, with the model's own one-liner saying "mostly policy, legal
    and corporate-affairs work" — it described the problem and scored it anyway.
    """

    def test_the_prompt_names_the_disguised_cases(self):
        from jobradar.config import load_prompt

        prompt = load_prompt("screen").lower()
        for term in (
            "policy", "legal", "strategy", "corporate affairs", "sales",
            "member of technical staff",
        ):
            assert term in prompt, term
        assert "judge the responsibilities, not the title" in prompt

    def test_it_distinguishes_building_for_from_doing(self):
        """A role building software for legal is fine; a legal role with Python isn't."""
        from jobradar.config import load_prompt

        prompt = load_prompt("screen")
        assert "builds software" in prompt

    def test_timing_guidance_no_longer_asks_for_a_score(self):
        from jobradar.config import load_prompt

        prompt = load_prompt("screen")
        assert "do not score this" in prompt.lower()
        assert "already_started" in prompt

    def test_the_non_engineering_guidance_is_in_the_prompt(self, settings):
        """The guidance itself, rather than the version number that once shipped it."""
        from jobradar.config import load_prompt

        assert "non_engineering" in load_prompt("screen")
