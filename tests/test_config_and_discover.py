"""Config validation and the `discover` slug logic.

The config tests run against the project's real `config/` files on purpose: if a hand-edit
to settings.yaml or companies.yaml breaks validation, `pytest` should say so rather than the
7am cron run.
"""

from __future__ import annotations

import json
from typing import ClassVar

import pytest
from pydantic import ValidationError

from jobradar.config import Profile, Settings, load_profile, load_settings
from jobradar.sources.discover import (
    BoardMatch,
    Confidence,
    _names_match,
    format_report,
    load_boards,
    save_boards,
    slug_candidates,
)


class TestRealConfig:
    def test_settings_validate(self, settings):
        assert settings.run.lookback_days > 0
        # 0 is valid and is the current default: the email is a finder.
        assert settings.run.top_n_deep >= 0
        assert settings.models.screen and settings.models.deep
        assert settings.email.to and settings.email.from_

    def test_weights_sum_to_100(self, settings):
        """The weighted total is documented as 0–100, so the weights must actually sum to 100."""
        assert settings.scoring_weights.total == pytest.approx(100.0)

    def test_freshness_block_present(self, settings):
        f = settings.freshness
        assert f.stale_after_days == 7
        assert f.stale_penalty > 0
        assert f.show_age_on_every_entry is True
        assert f.tiebreak_by_recency is True
        assert f.prefer_exact_date_source is True

    def test_date_trust_covers_every_source(self, settings):
        from jobradar.models import Source

        for source in Source:
            assert str(source) in settings.freshness.date_trust, source

    def test_boards_are_exact_aggregators_fuzzy(self, settings):
        trust = settings.freshness.date_trust
        assert trust["greenhouse"] == trust["lever"] == trust["ashby"] == "exact"
        assert trust["jsearch"] == trust["simplify"] == "fuzzy"

    def test_companies_load(self, companies):
        assert len(companies) > 50
        assert any(c.tags for c in companies)

    def test_ats_other_companies_are_marked(self, companies):
        other = [c for c in companies if not c.uses_public_board]
        assert other, "some big companies should be marked `ats: other`"
        assert all(c.ats == "other" for c in other)

    def test_profile_and_resumes_load(self, profile):
        assert "MS Computer Science" in profile.profile_md
        assert profile.resume("ai_ml") != profile.resume("swe")
        assert "Northwind Analytics" in profile.resume("ai_ml")

    def test_unknown_resume_rejected(self, profile):
        with pytest.raises(ValueError):
            profile.resume("nope")

    def test_prompts_load(self):
        from jobradar.config import PROMPTS_DIR, load_prompt

        for name in ("screen", "deep"):
            assert load_prompt(name, PROMPTS_DIR).strip()

    def test_deep_prompt_has_notes_field(self):
        """The optional free-form `notes` field the user asked for."""
        from jobradar.config import PROMPTS_DIR, load_prompt

        assert '"notes"' in load_prompt("deep", PROMPTS_DIR)


class TestConfigValidation:
    def test_typo_in_key_is_rejected(self):
        """extra="forbid" so a mistyped setting fails loudly instead of being ignored."""
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "run": {"lookback_dayz": 3},
            })

    def test_bad_date_trust_value_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "freshness": {"date_trust": {"greenhouse": "probably"}},
            })

    def test_bad_fuzzy_strategy_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings.model_validate({
                "models": {"screen": "a", "deep": "b"},
                "email": {"to": "x@y.com", "from": "x@y.com"},
                "freshness": {"fuzzy_date_strategy": "whatever"},
            })

    def test_missing_config_dir_raises_clearly(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_settings(tmp_path / "nope")


class TestSlugCandidates:
    def test_explicit_slug_first(self):
        assert slug_candidates("Some Company", "known-slug")[0] == "known-slug"

    def test_compact_and_hyphenated(self):
        cands = slug_candidates("Physical Intelligence")
        assert "physicalintelligence" in cands
        assert "physical-intelligence" in cands

    def test_trailing_descriptor_trimmed(self):
        """"Figure AI" is really the Greenhouse board "figureai", but "figure" is tried too."""
        cands = slug_candidates("Figure AI")
        assert "figureai" in cands
        assert "figure" in cands

    def test_parenthetical_brand_tried(self):
        cands = slug_candidates("Anysphere (Cursor)")
        assert "anysphere" in cands
        assert "cursor" in cands

    def test_no_duplicates(self):
        cands = slug_candidates("Abridge")
        assert len(cands) == len(set(cands))

    def test_known_real_slugs_are_generated(self):
        """Slugs confirmed against the live APIs while building this."""
        assert "anthropic" in slug_candidates("Anthropic")
        assert "dexterity" in slug_candidates("Dexterity")
        assert "baseten" in slug_candidates("Baseten")
        assert "waymo" in slug_candidates("Waymo")
        assert "openevidence" in slug_candidates("OpenEvidence")


class TestConfidence:
    def test_full_name_slug_is_confident(self):
        assert _names_match("Anthropic", "", "anthropic")

    def test_board_company_name_match_is_confident(self):
        assert _names_match("Figure AI", "Figure AI, Inc.", "figureai")

    def test_truncated_slug_is_not_confident(self):
        """"applied" for "Applied Intuition" is the case that needs human eyes."""
        assert not _names_match("Applied Intuition", "", "applied")

    def test_wrong_board_name_is_not_confident(self):
        assert not _names_match("Skild AI", "Some Other Company", "skild")


class TestBoardsFile:
    def _match(self, **over):
        defaults = {
            "company": "Anthropic", "ats": "greenhouse", "slug": "anthropic",
            "job_count": 634, "confidence": Confidence.CONFIDENT,
        }
        defaults.update(over)
        return BoardMatch(**defaults)

    def test_save_and_load(self, tmp_path):
        path = tmp_path / "boards.json"
        save_boards([self._match()], path)
        boards = load_boards(path)
        assert len(boards) == 1
        assert boards[0]["slug"] == "anthropic"
        assert boards[0]["verified_by_user"] is False

    def test_verified_flag_survives_rediscovery(self, tmp_path):
        """Re-running discover must not undo a board you already reviewed."""
        path = tmp_path / "boards.json"
        save_boards([self._match(confidence=Confidence.AMBIGUOUS)], path)

        data = json.loads(path.read_text())
        data["boards"][0]["verified_by_user"] = True
        path.write_text(json.dumps(data))

        save_boards([self._match(confidence=Confidence.AMBIGUOUS)], path)
        assert load_boards(path)[0]["verified_by_user"] is True

    def test_not_found_companies_are_excluded_from_boards(self, tmp_path):
        path = tmp_path / "boards.json"
        save_boards(
            [self._match(), BoardMatch(company="Nope", confidence=Confidence.NOT_FOUND)],
            path,
        )
        assert [b["company"] for b in load_boards(path)] == ["Anthropic"]

    def test_file_is_sorted_and_diffable(self, tmp_path):
        path = tmp_path / "boards.json"
        save_boards(
            [self._match(company="Zebra"), self._match(company="Alpha")], path
        )
        names = [b["company"] for b in load_boards(path)]
        assert names == sorted(names)

    def test_missing_file_loads_empty(self, tmp_path):
        assert load_boards(tmp_path / "nope.json") == []

    def test_corrupt_file_loads_empty(self, tmp_path):
        path = tmp_path / "boards.json"
        path.write_text("not json")
        assert load_boards(path) == []


class TestReport:
    def test_report_separates_confident_from_ambiguous(self):
        matches = [
            BoardMatch(company="Anthropic", ats="greenhouse", slug="anthropic",
                       job_count=634, confidence=Confidence.CONFIDENT),
            BoardMatch(company="Applied Intuition", ats="ashby", slug="applied",
                       job_count=336, confidence=Confidence.AMBIGUOUS,
                       evidence=["System Designer — Sunnyvale"]),
            BoardMatch(company="Skild AI", confidence=Confidence.NOT_FOUND,
                       candidates_tried=["skildai", "skild"]),
        ]
        report = format_report(matches)
        assert "confident (1)" in report
        assert "ambiguous (1)" in report
        assert "NOT FOUND (1)" in report
        assert "System Designer — Sunnyvale" in report  # evidence shown for judging
        assert "skildai" in report  # what was tried, for a hand fix

    def test_ats_other_companies_are_reported_as_skipped(self):
        matches = [
            BoardMatch(company="Google", confidence=Confidence.NOT_FOUND,
                       note="ats: other — no public board; covered by JSearch"),
        ]
        report = format_report(matches)
        assert "SKIPPED" in report
        assert "Google" in report


class TestResumeMap:
    """Any number of resumes, with user-chosen keys, configured in settings.yaml."""

    @staticmethod
    def _settings(resumes):
        return Settings.model_validate({
            "models": {"screen": "a", "deep": "b"},
            "email": {"to": "x@y.com", "from": "x@y.com"},
            "resumes": resumes,
        })

    def test_the_shipped_config_has_resumes(self, settings):
        assert settings.resumes
        assert settings.resume_keys == [r.key for r in settings.resumes]

    def test_a_single_resume_is_valid(self):
        """Nobody should have to invent a second resume to make the config load."""
        s = self._settings([{"key": "main", "file": "main.md"}])
        assert s.resume_keys == ["main"]

    def test_no_resumes_is_rejected(self):
        with pytest.raises(ValidationError, match="at least one"):
            self._settings([])

    def test_duplicate_keys_are_rejected(self):
        with pytest.raises(ValidationError, match="duplicate resume keys"):
            self._settings([
                {"key": "a", "file": "a.md"}, {"key": "a", "file": "b.md"},
            ])

    def test_keys_must_be_schema_safe(self):
        """The key becomes a JSON enum value, so spaces and capitals are out."""
        with pytest.raises(ValidationError):
            self._settings([{"key": "My Resume", "file": "a.md"}])

    def test_label_defaults_to_the_key(self):
        s = self._settings([{"key": "backend", "file": "b.md"}])
        assert s.resumes[0].label == "backend"

    def test_arbitrary_keys_reach_the_schemas(self):
        """The whole point: the model's enum comes from config, not from a literal."""
        from jobradar.deep import deep_schema
        from jobradar.screen import screen_schema

        keys = ["research", "platform", "data"]
        props = screen_schema(5, keys)["properties"]["results"]["items"]["properties"]
        assert props["recommended_resume"]["enum"] == keys
        assert deep_schema(keys)["properties"]["resume"]["enum"] == keys


class TestProfileResumes:
    def _profile(self, **over):
        base = {
            "profile_md": "# Profile",
            "resumes": [
                {"key": "ml", "label": "ML", "when": "model work", "text": "ML resume"},
                {"key": "be", "label": "Backend", "when": "api work", "text": "BE resume"},
            ],
        }
        base.update(over)
        return Profile.model_validate(base)

    def test_lookup_by_key(self):
        assert self._profile().resume("ml") == "ML resume"

    def test_unknown_key_names_what_is_configured(self):
        with pytest.raises(ValueError, match=r"\['ml', 'be'\]"):
            self._profile().resume("swe")

    def test_default_is_the_first_configured(self):
        """A model response that omits the field falls back here, not to a literal."""
        assert self._profile().default_key == "ml"

    def test_render_block_carries_keys_labels_and_rules(self):
        block = self._profile().render_block()
        for expected in ("`ml`", "`be`", "ML", "Backend", "model work", "api work",
                         "ML resume", "BE resume"):
            assert expected in block

    def test_render_block_omits_an_empty_rule(self):
        block = self._profile(resumes=[
            {"key": "only", "label": "Only", "when": "", "text": "t"},
        ]).render_block()
        assert "Choose this one when" not in block

    def test_a_missing_resume_file_fails_at_load_with_its_name(self, tmp_path):
        (tmp_path / "profile.md").write_text("# p")
        (tmp_path / "resumes").mkdir()
        from jobradar.config import ResumeSettings

        with pytest.raises(FileNotFoundError, match=r"nope\.md"):
            load_profile(tmp_path, [ResumeSettings(key="x", file="nope.md")])


class TestCustomInterestDomains:
    """A domain the author never thought of must work end to end.

    This is the feature in one place: `interest_bonus.domains` is the vocabulary the
    screener is allowed to return, so adding `fintech` here is all it takes.
    """

    FINTECH: ClassVar[dict] = {
        "flag": "fintech",
        "points": 2.5,
        "description": "payments, lending, trading or banking infrastructure",
        "company_tags": ["finance"],
        "emoji": "💳",
    }

    def _settings(self, domains, **over):
        payload = {
            "models": {"screen": "a", "deep": "b"},
            "email": {"to": "x@y.com", "from": "x@y.com"},
            "resumes": [{"key": "main", "file": "main.md"}],
            "interest_bonus": {"domains": domains, **over},
        }
        return Settings.model_validate(payload)

    def test_a_new_domain_reaches_the_screen_schema(self):
        from jobradar.screen import screen_schema

        s = self._settings([self.FINTECH])
        props = screen_schema(5, s.resume_keys, s.interest_bonus.flags)
        enum = props["properties"]["results"]["items"]["properties"]["flags"]["items"]["enum"]
        assert "fintech" in enum
        assert "robotics" not in enum          # not configured, so not offered
        assert "heavy_travel" in enum          # operational flags always survive

    def test_the_description_reaches_the_prompt(self):
        """A bare flag name teaches a model nothing; the description is the point."""
        from jobradar.screen import render_domain_flags

        rendered = render_domain_flags(self._settings([self.FINTECH]))
        assert "`fintech`" in rendered
        assert "payments, lending, trading" in rendered

    def test_points_apply_from_a_model_flag(self):
        s = self._settings([self.FINTECH])
        assert s.interest_bonus.points_for("fintech") == 2.5

    def test_a_company_tag_can_trigger_the_domain(self):
        """For an employer whose postings never say what they do."""
        s = self._settings([self.FINTECH])
        assert s.interest_bonus.tag_triggers == {"finance": "fintech"}

    def test_an_operational_flag_name_is_rejected(self):
        with pytest.raises(ValidationError, match="collide"):
            self._settings([{"flag": "heavy_travel", "points": 1}])

    def test_duplicate_domains_are_rejected(self):
        with pytest.raises(ValidationError, match="duplicate interest domain"):
            self._settings([
                {"flag": "fintech", "points": 1}, {"flag": "fintech", "points": 2},
            ])

    def test_a_bad_flag_name_is_rejected(self):
        with pytest.raises(ValidationError):
            self._settings([{"flag": "Fin Tech", "points": 1}])

    def test_no_domains_at_all_is_valid(self):
        """Someone who only cares about skills and location should not have to invent one."""
        s = self._settings([])
        assert s.interest_bonus.flags == []
        assert s.interest_bonus.tag_triggers == {}


class TestTheFixturePersonaStaysInStep:
    """`conftest.FIXTURE_RESUMES` is a hand-maintained copy of the example persona.

    It exists so that renaming your own resumes cannot break the suite. The cost is that
    it can drift from `tests/fixtures/config/resumes/`, and nothing would notice until a
    collection-time FileNotFoundError in an unrelated test.

    Deliberately checks only the fixtures against each other. Asserting them against the
    shipped `config/settings.yaml` would put the coupling straight back.
    """

    def test_every_fixture_resume_file_exists(self):
        from tests.conftest import FIXTURE_RESUMES, PROFILE_DIR

        for resume in FIXTURE_RESUMES:
            path = PROFILE_DIR / "resumes" / resume.file
            assert path.is_file(), (
                f"FIXTURE_RESUMES names {resume.file!r}, which is not in {PROFILE_DIR}"
                f"/resumes/ — the `profile` fixture will fail at collection"
            )

    def test_every_fixture_resume_file_is_used(self):
        """The other direction: an orphan file means the list was edited and the dir wasn't."""
        from tests.conftest import FIXTURE_RESUMES, PROFILE_DIR

        on_disk = {p.name for p in (PROFILE_DIR / "resumes").glob("*.md")}
        named = {r.file for r in FIXTURE_RESUMES}
        assert on_disk == named, f"on disk but unused: {sorted(on_disk - named)}"

    def test_the_fixture_profile_loads(self):
        """The end state the two checks above exist to protect."""
        from tests.conftest import FIXTURE_RESUMES, PROFILE_DIR

        loaded = load_profile(PROFILE_DIR, FIXTURE_RESUMES)
        assert [r.key for r in loaded.resumes] == [r.key for r in FIXTURE_RESUMES]
        assert all(r.text.strip() for r in loaded.resumes)
