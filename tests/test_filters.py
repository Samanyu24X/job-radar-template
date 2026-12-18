"""Code-level filters.

Heavy on the whole-word cases, because substring matching fails in ways that are invisible:
the digest just gets quietly worse and there is nothing to see.
"""

from __future__ import annotations

import pytest

from jobradar.filters import (
    PRE_DETAIL_CHECKS,
    FilterStats,
    apply_post_detail,
    apply_pre_detail,
    check_comp_floor,
    check_company_exclude,
    check_location,
    check_lookback,
    check_required_years,
    check_title,
    extract_required_years,
    matches_term,
    sort_and_cap,
)
from jobradar.models import DateTrust, Source


class TestWholeWordMatching:
    def test_intern_does_not_match_internal(self):
        assert not matches_term("Internal Tools Engineer", "intern")
        assert matches_term("Software Engineer Intern", "intern")

    def test_ml_does_not_match_html(self):
        assert not matches_term("HTML and CSS Developer", "ml")
        assert matches_term("ML Engineer", "ml")

    def test_lead_does_not_match_mislead(self):
        assert not matches_term("Avoid misleading metrics", "lead")
        assert matches_term("Lead Engineer", "lead")

    def test_ai_does_not_match_chair_or_said(self):
        assert not matches_term("Chair of Research", "ai")
        assert not matches_term("Maintainer", "ai")
        assert matches_term("AI Engineer", "ai")

    def test_matching_is_case_insensitive(self):
        assert matches_term("senior engineer", "Senior")
        assert matches_term("SENIOR ENGINEER", "senior")

    def test_terms_with_punctuation(self):
        assert matches_term("Sr. Software Engineer", "sr.")

    def test_multiword_terms(self):
        assert matches_term("Machine Learning Engineer", "machine learning")
        assert not matches_term("Machine Vision Engineer", "machine learning")


class TestTitleFilter:
    def test_includes_engineering_titles(self, settings, job_factory):
        assert check_title(job_factory(title="Software Engineer, New Grad"), settings) is None
        assert check_title(job_factory(title="Machine Learning Engineer"), settings) is None

    def test_excludes_seniority(self, settings, job_factory):
        for title in [
            "Senior Software Engineer", "Staff Engineer", "Principal Engineer",
            "Engineering Manager", "Director of Engineering", "Lead ML Engineer",
        ]:
            assert check_title(job_factory(title=title), settings) is not None, title

    def test_excludes_internships_and_qa(self, settings, job_factory):
        for title in [
            "Software Engineer Intern", "QA Engineer", "Test Engineer",
            "Solutions Engineer", "Support Engineer",
        ]:
            assert check_title(job_factory(title=title), settings) is not None, title

    def test_keeps_internal_tools_engineer(self, settings, job_factory):
        """"Internal" must survive the "intern" exclusion — that's the whole-word point.

        Whether an internal-tooling role is a fit is a judgment call for the LLM
        (profile.md disqualifies it only when there's no AI part), not for a title regex.
        """
        assert check_title(job_factory(title="Internal Tools Engineer"), settings) is None

    def test_rejects_non_engineering_titles(self, settings, job_factory):
        assert check_title(job_factory(title="Account Executive"), settings) is not None
        assert check_title(job_factory(title="Recruiter"), settings) is not None

    def test_excludes_non_engineering_disciplines(self, settings, job_factory):
        """Real titles from the live boards that were wasting screening budget."""
        for title in [
            "Software Security Architect, Operating Systems",
            "Applied AI Architect",
            "Analyst, Strategic Finance - AI & Data Systems",
            "AI GTM Specialist, Model Hub",
            "GTM Engineer - Data Platform",
            "Firmware Engineer, Robotics",
            "Mechanical Engineer - Ropes",
            "Mechanical Engineer II",
            "Electrical Engineer, PCBA Test Infrastructure, Robotics",
            "Hardware Engineer - Test Development",
            "Design Engineer (Brand Team)",
            "RTL Design Engineer, Networking / NoC",
            "Account Engineer",
            "Associate Field Engineer",
            "Software Engineer III, Simulation",
        ]:
            assert check_title(job_factory(title=title), settings) is not None, title

    def test_phrase_exclusions_spare_good_roles(self, settings, job_factory):
        """The reason those terms are phrases, not bare words.

        Each of these is a role worth seeing that a bare-word exclusion would have killed:
        bare `hardware` would drop a 2027 new-grad role, bare `design` an Anthropic ML
        role, bare `mechanical` an infra role, bare `field` a Waymo role.
        """
        for title in [
            "Hardware Integration Engineer - New Grad (2027)",
            "Hardware Integration Engineer, Build",
            "Research Engineer, Chip Design RL",
            "Physical Design and Verification Engineer",
            "Infrastructure Engineer, Mechanical Tooling",
            "Field Safety Engineer",
        ]:
            assert check_title(job_factory(title=title), settings) is None, title

    def test_deliberately_kept_categories(self, settings, job_factory):
        """Terms considered and rejected — don't "tidy" these into the exclude list."""
        for title in [
            "AI Research Scientist, New Grad – Agents & Reinforcement Learning",
            "Applied Scientist, Machine Learning",
            "Security Engineer / Research Engineer, RL Security",
            "Application Security Engineer",
            "Software Engineer - Partner Platform",
            "Associate Software Engineer",
            "Software Engineer II",
        ]:
            assert check_title(job_factory(title=title), settings) is None, title

    def test_member_of_technical_staff_survives_the_staff_rule(self, settings, job_factory):
        """The standard entry-to-mid IC title at AI labs.

        113 of these across Perplexity, Fireworks AI, Modal, Abridge and OpenEvidence were
        being dropped by the `staff` rule, which exists to catch "Staff Engineer".
        """
        for title in [
            "Member of Technical Staff, Machine Learning",
            "Member of Technical Staff, Machine Learning Platform",
            "Member of Technical Staff, Research Science",
            "Member of Technical Staff, Nexus",
            "Member of Technical Staff",
        ]:
            assert check_title(job_factory(title=title), settings) is None, title

    def test_genuine_staff_seniority_is_still_excluded(self, settings, job_factory):
        """586 real Staff-level titles must stay out — the exception must not leak."""
        for title in [
            "Staff Systems Engineer - Network",
            "Staff Engineer ERP Systems",
            "Staff Software Engineer, Simulation",
            "Staff Machine Learning Engineer",
        ]:
            assert check_title(job_factory(title=title), settings) is not None, title

    def test_exception_does_not_rescue_other_exclusions(self, settings, job_factory):
        """Stripping the phrase must leave the rest of the title testable."""
        for title in [
            "Senior Member of Technical Staff",
            "Member of Technical Staff, Intern",
            "Member of Technical Staff, QA",
        ]:
            assert check_title(job_factory(title=title), settings) is not None, title

    def test_exception_does_not_rescue_non_engineering_staff_titles(
        self, settings, job_factory
    ):
        """Only "Technical Staff" is excepted; Product/Design/Clinical stay out."""
        for title in [
            "Member of Product Staff, Core Product",
            "Member of Design Staff, Product Design",
            "Member of Clinical Staff, Life Sciences",
        ]:
            assert check_title(job_factory(title=title), settings) is not None, title

    def test_strip_exceptions_is_whole_word(self):
        from jobradar.filters import strip_exceptions

        assert "staff" not in strip_exceptions(
            "Member of Technical Staff, ML", ["member of technical staff"]
        ).lower()
        # An unrelated title is untouched.
        assert strip_exceptions("Staff Engineer", ["member of technical staff"]) == (
            "Staff Engineer"
        )

    def test_every_known_new_grad_title_survives(self, settings, job_factory):
        """The 14 new-grad/2027 roles found on the live boards must all pass."""
        for title in [
            "Deployed Engineer (Early Career- SF)",
            "Software Engineer, Applied Emerging Talent (2027)",
            "Cybersecurity Software Engineer - New Grad (2027)",
            "Forward Deployed Engineer - New Grad (2027)",
            "Build & Release Engineer - New Grad (2027)",
            "OTA/Cloud Validation Engineer - New Grad (2027)",
            "Hardware Integration Engineer - New Grad (2027)",
            "Research Engineer - New Grad (2027)",
            "Software Integration Engineer - New Grad (2027)",
            "Software Engineer - New Grad (2027)",
            "Embedded Software Engineer - New Grad (2027)",
            "[2027] Software Engineer, Early Career",
            "Software Engineer, AI Platform - New Grad",
            "AI Research Scientist, New Grad – Agents & Reinforcement Learning",
        ]:
            assert check_title(job_factory(title=title), settings) is None, title


class TestLocationFilter:
    def test_bay_area_passes(self, settings, job_factory):
        for loc in ["Mountain View, CA", "San Francisco, CA", "Palo Alto, CA", "Sunnyvale, CA"]:
            assert check_location(job_factory(location=loc), settings) is None, loc

    def test_non_us_is_dropped(self, settings, job_factory):
        job = job_factory(location="London, United Kingdom", is_us=False)
        assert check_location(job, settings) is not None

    def test_remote_us_passes(self, settings, job_factory):
        job = job_factory(location="Remote - US", is_remote=True)
        assert check_location(job, settings) is None

    def test_other_us_passes_when_enabled(self, settings, job_factory):
        assert check_location(job_factory(location="Austin, TX"), settings) is None

    def test_unknown_location_is_kept(self, settings, job_factory):
        """Conservative by design: an unrecognized location goes to the LLM, not the bin."""
        job = job_factory(location="HQ", is_us=None)
        assert check_location(job, settings) is None


class TestRequiredYears:
    def test_extracts_hard_minimum(self):
        assert extract_required_years("We require 5+ years of experience.") == 5
        assert extract_required_years("Minimum 3 years of industry experience") == 3
        assert extract_required_years("At least 4 years building backend systems") == 4

    def test_ranges_read_as_their_lower_bound(self):
        assert extract_required_years("3-5 years of experience required") == 3
        assert extract_required_years("We require 2–4 years of experience") == 2

    def test_preferred_years_are_not_requirements(self):
        assert extract_required_years("5+ years preferred") is None
        assert extract_required_years("3 years of Go is a nice to have") is None
        assert extract_required_years("8 years of experience is a plus") is None

    def test_degree_equivalence_is_not_a_bar(self):
        """"MS + 2 years" describes a level, not a bar for someone finishing an MS."""
        assert extract_required_years("BS with 4 years or MS with 2 years") is None

    def test_no_years_mentioned(self):
        assert extract_required_years("We want a great engineer.") is None
        assert extract_required_years("") is None

    def test_filter_drops_over_the_max(self, settings, job_factory):
        job = job_factory(description="This role requires 6+ years of experience. " * 5)
        assert check_required_years(job, settings) is not None

    def test_filter_keeps_at_the_max(self, settings, job_factory):
        job = job_factory(description="We require 2 years of experience. " * 5)
        assert check_required_years(job, settings) is None

    def test_ambiguous_description_passes_through(self, settings, job_factory):
        """Be conservative: if unsure, let it through to the LLM."""
        job = job_factory(description="Experience with distributed systems. " * 20)
        assert check_required_years(job, settings) is None


class TestCompFloor:
    def test_no_comp_listed_is_kept(self, settings, job_factory):
        assert check_comp_floor(job_factory(comp_min=None, comp_max=None), settings) is None

    def test_below_floor_is_dropped(self, settings, job_factory):
        job = job_factory(comp_min=60_000, comp_max=80_000)
        assert check_comp_floor(job, settings) is not None

    def test_above_floor_is_kept(self, settings, job_factory):
        job = job_factory(comp_min=150_000, comp_max=200_000)
        assert check_comp_floor(job, settings) is None


class TestLookback:
    def test_recent_posting_passes(self, settings, job_factory, now):
        assert check_lookback(job_factory(days_old=1), settings, now) is None

    def test_old_posting_first_seen_today_passes(self, settings, job_factory, now):
        """The key interaction: `lookback_days` is about when we noticed it, not when it
        was posted. An old posting new to us passes here and is demoted as stale later."""
        job = job_factory(days_old=30, first_seen_days_ago=0)
        assert check_lookback(job, settings, now) is None

    def test_old_posting_long_since_seen_is_dropped(self, settings, job_factory, now):
        job = job_factory(days_old=30, first_seen_days_ago=30)
        assert check_lookback(job, settings, now) is not None


class TestPipelineStages:
    def test_emailed_jobs_are_suppressed(self, settings, job_factory):
        job = job_factory()
        stats = FilterStats()
        kept = apply_pre_detail(
            [job], settings, emailed_ids={job.id}, stats=stats
        )
        assert kept == []
        assert stats.dropped["already_emailed"] == 1

    def test_suppression_works_across_sources(self, settings, job_factory):
        """Same job from another feed is still the same job."""
        board = job_factory(source=Source.GREENHOUSE, source_id="gh1")
        other = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", date_trust=DateTrust.FUZZY,
        )
        assert board.fingerprint == other.fingerprint
        kept = apply_pre_detail(
            [other], settings, emailed_fingerprints={board.fingerprint}
        )
        assert kept == []

    def test_seen_but_unemailed_jobs_stay_eligible(self, settings, job_factory, now):
        """A dry run records a job as seen; it must still be eligible tomorrow.

        `now` is pinned: without it this passed only while the real date stayed within
        `lookback_days` of the factory's base date, and silently started failing when it
        didn't.
        """
        job = job_factory()
        kept = apply_pre_detail([job], settings, emailed_ids=set(), now=now)
        assert kept == [job]

    def test_funnel_counts_each_stage(self, settings, job_factory, now):
        jobs = [
            job_factory(source_id="1", title="Software Engineer, New Grad"),
            job_factory(source_id="2", title="Senior Software Engineer"),
            job_factory(source_id="3", title="Software Engineer", location="Berlin, Germany",
                        is_us=False),
        ]
        stats = FilterStats()
        stats.fetched = len(jobs)
        kept = apply_pre_detail(jobs, settings, stats=stats, now=now)
        assert len(kept) == 1
        assert stats.dropped["title"] == 1
        assert stats.dropped["location"] == 1
        assert "fetched" in stats.format_funnel()

    def test_post_detail_filters_need_description(self, settings, job_factory):
        jobs = [
            job_factory(source_id="1", description="We require 9+ years of experience. " * 5),
            job_factory(source_id="2", comp_min=50_000, comp_max=70_000),
            job_factory(source_id="3"),
        ]
        stats = FilterStats()
        kept = apply_post_detail(jobs, settings, stats=stats)
        assert len(kept) == 1
        assert stats.dropped["required_years"] == 1
        assert stats.dropped["comp_floor"] == 1


class TestSortAndCap:
    def test_fresh_sorts_before_stale(self, settings, job_factory, now):
        stale = job_factory(source_id="old", days_old=30)
        fresh = job_factory(source_id="new", days_old=1)
        out = sort_and_cap([stale, fresh], settings, now=now)
        assert out[0].source_id == "new"

    def test_level_hints_sort_up_within_a_tier(self, settings, job_factory, now):
        plain = job_factory(
            source_id="plain", title="Software Engineer", days_old=2,
            description="Build services. " * 40,
        )
        hinted = job_factory(
            source_id="hinted", title="Software Engineer", days_old=2,
            description="This is a new grad role for early career engineers. " * 10,
        )
        out = sort_and_cap([plain, hinted], settings, now=now)
        assert out[0].source_id == "hinted"

    def test_cap_is_respected_and_counted(self, settings, job_factory, now):
        jobs = [job_factory(source_id=str(i), days_old=i % 5) for i in range(200)]
        stats = FilterStats()
        out = sort_and_cap(jobs, settings, stats=stats, now=now)
        assert len(out) == settings.run.max_jobs_to_screen
        assert stats.capped == 200 - settings.run.max_jobs_to_screen
        assert stats.kept == settings.run.max_jobs_to_screen

    def test_cap_spends_budget_on_fresh_jobs(self, settings, job_factory, now):
        """A tight budget should go to fresh jobs, not whichever came back first."""
        stale = [job_factory(source_id=f"s{i}", days_old=40) for i in range(200)]
        fresh = [job_factory(source_id=f"f{i}", days_old=1) for i in range(5)]
        out = sort_and_cap(stale + fresh, settings, now=now)
        assert all(j.source_id.startswith("f") for j in out[:5])


class TestCompanyExclude:
    """Dropping an employer outright, before any LLM call.

    The need came from a real first run: defence employers arrived through SimplifyJobs
    with ordinary titles like "Software Engineer New Grad", so every code filter passed
    them and only the screener could tell — at one call per posting.
    """

    @pytest.fixture
    def settings(self, settings):
        return settings.model_copy(deep=True, update={
            "filters": settings.filters.model_copy(
                update={"company_exclude": ["Anduril", "Shield AI"]}
            ),
        })

    def test_an_excluded_company_is_dropped(self, settings, job_factory):
        job = job_factory(company="Anduril")
        assert check_company_exclude(job, settings) is not None

    def test_the_match_is_whole_word_but_not_whole_name(self, settings, job_factory):
        """"Anduril" must catch "Anduril Industries" — people write the short name."""
        assert check_company_exclude(job_factory(company="Anduril Industries"), settings)
        assert check_company_exclude(job_factory(company="Shield AI, Inc."), settings)

    def test_a_substring_of_a_longer_word_is_not_a_match(self, settings, job_factory):
        """Whole-word, so an unrelated employer sharing a prefix survives."""
        assert check_company_exclude(job_factory(company="Andurilium Labs"), settings) is None

    def test_other_companies_survive(self, settings, job_factory):
        assert check_company_exclude(job_factory(company="Anthropic"), settings) is None

    def test_an_empty_list_drops_nothing(self, settings, job_factory):
        bare = settings.model_copy(deep=True, update={
            "filters": settings.filters.model_copy(update={"company_exclude": []}),
        })
        assert check_company_exclude(job_factory(company="Anduril"), bare) is None

    def test_the_reason_names_the_term_that_matched(self, settings, job_factory):
        reason = check_company_exclude(job_factory(company="Anduril Industries"), settings)
        assert "Anduril" in reason

    def test_it_runs_before_the_title_filter(self):
        """Ordering is the point: it must cost nothing, so it goes first in the chain."""
        stages = [name for name, _ in PRE_DETAIL_CHECKS]
        assert stages.index("company_exclude") < stages.index("title")
