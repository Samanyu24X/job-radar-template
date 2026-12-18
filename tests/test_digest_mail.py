"""Digest rendering, the backlog report, the mailer, and the schedule guard.

No network: the mailer is exercised through `build_message` and a stubbed SMTP, never a
real connection.
"""

from __future__ import annotations

import ssl
from datetime import datetime, timedelta, timezone

import pytest

from jobradar.backlog import build_backlog
from jobradar.digest import (
    build_footer_line,
    build_subject,
    is_due,
    local_now,
    render_backlog,
    render_digest,
)
from jobradar.mailer import MailerError, build_message, send_email
from jobradar.models import Status
from jobradar.scoring import score_job
from jobradar.screen import MODEL_SCORE_FIELDS, ScreenResult, content_hash
from jobradar.state import State

NOW = datetime(2026, 11, 22, 15, 5, tzinfo=timezone.utc)  # 07:05 PST


def _screen(**over) -> ScreenResult:
    base = {
        "job_id": "x", "disqualified": False, "disqualify_reason": None,
        "scores": dict.fromkeys(MODEL_SCORE_FIELDS, 8),
        "recommended_resume": "swe", "flags": ["ai_core"],
        "one_line": "Looks like a strong early-career backend fit.",
    }
    base.update(over)
    return ScreenResult(**base)


@pytest.fixture
def scored_jobs(settings, job_factory):
    items = []
    for i in range(4):
        job = job_factory(
            source_id=str(i), title=f"Software Engineer, New Grad {i}", days_old=i + 1,
            comp_min=150_000, comp_max=200_000, now_=NOW,
        )
        items.append(score_job(job, _screen(job_id=job.id), settings, now=NOW))
    return items


class TestSubject:
    def test_includes_the_date_and_count(self, settings):
        subject = build_subject(settings, 3, now=NOW)
        assert "Job Radar" in subject
        assert "Nov 22" in subject
        assert "3" in subject

    def test_singular_for_one_match(self, settings):
        assert "1 new match" in build_subject(settings, 1, now=NOW)

    def test_zero_is_rendered(self, settings):
        assert "0" in build_subject(settings, 0, now=NOW)

    def test_uses_the_configured_timezone(self, settings):
        """07:05 UTC-8 must read as Nov 22, not Nov 23."""
        assert local_now(settings, NOW).date().isoformat() == "2026-11-22"


class TestFinderDigest:
    """The daily email is a finder: three lines per job, no analysis.

    Replaces the old deep-card format, which put a score table, bullet tweaks and a fit
    essay in the email. That belongs behind `jobradar show <id>` and `jobradar deep <id>`.
    """

    def _render(self, settings, described, title_only=None, **over):
        kwargs = {
            "settings": settings, "described": described,
            "title_only": title_only or [], "now": NOW,
            "footer_line": "9,584 fetched → 150 screened · jobradar show <id> for details",
        }
        kwargs.update(over)
        return render_digest(**kwargs)

    def test_three_lines_per_job(self, settings, scored_jobs):
        out = self._render(settings, scored_jobs[:3])
        for s in scored_jobs[:3]:
            assert s.job.company in out.text
            assert s.job.title in out.text
            assert str(s.score) in out.text
            assert s.screen.one_line in out.text

    def test_no_score_tables(self, settings, scored_jobs):
        """The breakdown moved to `jobradar show`."""
        out = self._render(settings, scored_jobs[:2])
        # The breakdown table's own column headers, not the CSS `font-weight`.
        assert "dimension" not in out.html
        assert "skills experience" not in out.html
        assert "staleness penalty" not in out.html

    def test_no_bullet_tweaks_or_fit_essays(self, settings, scored_jobs):
        out = self._render(settings, scored_jobs[:2])
        for absent in ("Bullet tweak", "red flag", "Cover letter", "Before you apply"):
            assert absent not in out.html, absent
            assert absent not in out.text, absent

    def test_comp_falls_back_to_na(self, settings, job_factory):
        job = job_factory(title="SWE New Grad", days_old=2, now_=NOW)
        scored = score_job(job, _screen(job_id=job.id), settings, now=NOW)
        assert scored.job.comp_text is None
        out = self._render(settings, [scored])
        assert "comp n/a" in out.text
        assert "comp n/a" in out.html

    def test_resume_is_shown_as_a_label(self, example_settings, job_factory):
        job = job_factory(title="ML Engineer New Grad", days_old=1, now_=NOW)
        scored = score_job(
            job, _screen(job_id=job.id, recommended_resume="ai_ml"), example_settings, now=NOW,
        )
        out = self._render(example_settings, [scored])
        assert "AI/ML" in out.text
        assert "AI/ML" in out.html

    def test_apply_link_on_every_entry(self, settings, scored_jobs):
        out = self._render(settings, scored_jobs[:3])
        for s in scored_jobs[:3]:
            link = s.job.apply_url or s.job.url
            assert link in out.html
            assert link in out.text
        assert out.html.count("[Apply]") == 3

    def test_every_entry_shows_an_age(self, settings, scored_jobs):
        out = self._render(settings, scored_jobs[:2], scored_jobs[2:])
        for text in (out.html, out.text):
            assert "posted yesterday" in text
            assert "posted 2 days ago" in text

    def test_footer_is_one_line(self, settings, scored_jobs):
        out = self._render(settings, scored_jobs[:1])
        assert "9,584 fetched" in out.html
        assert "jobradar show <id>" in out.text

    def test_title_only_section_is_separate_and_warned(self, settings, job_factory):
        described = [
            score_job(
                job_factory(source_id="d", title="SWE New Grad", days_old=1, now_=NOW),
                _screen(), settings, now=NOW,
            )
        ]
        bare = job_factory(
            source_id="t", title="SWE New Grad", days_old=1, description="", now_=NOW,
        )
        title_only = [score_job(bare, _screen(job_id=bare.id), settings, now=NOW)]
        out = self._render(settings, described, title_only)

        assert "check before applying" in out.html.lower()
        assert "check before applying" in out.text.lower()
        # The warning must come after the described jobs, not before.
        assert out.html.index(described[0].job.title) < out.html.index("check before applying")

    def test_zero_match_email_still_renders(self, settings):
        out = self._render(settings, [])
        assert out.is_empty
        assert "Nothing new today" in out.html
        assert "Nothing new today" in out.text
        assert "9,584 fetched" in out.html

    def test_zero_reason_is_shown(self, settings):
        out = self._render(settings, [], zero_reason="monthly LLM budget reached")
        assert "monthly LLM budget reached" in out.html

    def test_html_escapes_job_content(self, settings, job_factory):
        job = job_factory(title='SWE <script>alert("x")</script> New Grad', now_=NOW)
        scored = score_job(job, _screen(job_id=job.id), settings, now=NOW)
        out = self._render(settings, [scored])
        assert "<script>" not in out.html
        assert "&lt;script&gt;" in out.html

    def test_gmail_constraints(self, settings, scored_jobs):
        out = self._render(settings, scored_jobs[:2])
        assert "<style" not in out.html
        assert "display:flex" not in out.html
        assert "max-width:600px" in out.html

    def test_subject_counts_described_jobs(self, settings, scored_jobs):
        out = self._render(settings, scored_jobs[:3], scored_jobs[3:])
        assert "3" in out.subject

    def test_text_version_is_compact(self, settings, scored_jobs):
        """Four lines per job, not forty."""
        out = self._render(settings, scored_jobs[:4])
        lines = [line for line in out.text.splitlines() if line.strip()]
        assert len(lines) < 30, out.text


class TestFooterLine:
    def test_mentions_the_essentials(self):
        line = build_footer_line(
            stats={"fetched": 9584, "kept": 150}, screen_reused=143,
            excluded_old=61, recovered=12, budget_line="LLM: 4/550 calls",
        )
        assert "9,584 fetched" in line
        assert "143 from cache" in line
        assert "12 descriptions recovered" in line
        assert "61 too old" in line
        assert "4/550" in line

    def test_omits_what_did_not_happen(self):
        line = build_footer_line(stats={"fetched": 10, "kept": 5})
        assert "recovered" not in line
        assert "too old" not in line

    def test_is_a_single_line(self):
        line = build_footer_line(
            stats={"fetched": 1, "kept": 1}, screen_reused=1, excluded_old=1,
            recovered=1, budget_line="x", errors=[object()],
        )
        assert "\n" not in line


class TestBacklog:
    def _state_with_cache(self, tmp_path, jobs, settings, *, seen=()):
        from dataclasses import asdict

        state = State.load(tmp_path / "state.json")
        state.record_seen(jobs)
        for job in jobs:
            state.record_screen(
                job.id, content_hash(job), settings.llm.screen_version,
                asdict(_screen(job_id=job.id)),
            )
        for job in seen:
            state.mark_shown([job])
        return state

    def test_collects_unseen_scored_jobs(self, settings, job_factory, tmp_path):
        jobs = [
            job_factory(source_id=str(i), title=f"SWE New Grad {i}", days_old=2)
            for i in range(5)
        ]
        state = self._state_with_cache(tmp_path, jobs, settings)
        result = build_backlog(jobs, settings=settings, state=state, now=NOW)
        assert len(result.entries) == 5
        assert result.cache_size == 5

    def test_excludes_already_shown(self, settings, job_factory, tmp_path):
        """A worth-a-look entry you already read must not come back in the backlog."""
        jobs = [
            job_factory(source_id=str(i), title=f"SWE New Grad {i}", days_old=2)
            for i in range(4)
        ]
        state = self._state_with_cache(tmp_path, jobs, settings, seen=jobs[:2])
        result = build_backlog(jobs, settings=settings, state=state, now=NOW)
        assert len(result.entries) == 2
        assert result.skipped_seen == 2

    def test_excludes_below_the_floor(self, settings, job_factory, tmp_path):
        from dataclasses import asdict

        job = job_factory(title="SWE New Grad", days_old=2)
        state = State.load(tmp_path / "state.json")
        state.record_seen([job])
        state.record_screen(
            job.id, content_hash(job), settings.llm.screen_version,
            asdict(_screen(job_id=job.id, scores=dict.fromkeys(MODEL_SCORE_FIELDS, 1))),
        )
        result = build_backlog([job], settings=settings, state=state, now=NOW)
        assert result.entries == []
        assert result.skipped_low == 1

    def test_excludes_disqualified(self, settings, job_factory, tmp_path):
        from dataclasses import asdict

        job = job_factory(title="SWE New Grad", days_old=2)
        state = State.load(tmp_path / "state.json")
        state.record_seen([job])
        state.record_screen(
            job.id, content_hash(job), settings.llm.screen_version,
            asdict(_screen(
                job_id=job.id, disqualified=True, disqualify_reason="too_senior",
            )),
        )
        assert build_backlog([job], settings=settings, state=state, now=NOW).entries == []

    def test_unscreened_jobs_are_skipped_not_fatal(self, settings, job_factory, tmp_path):
        jobs = [job_factory(source_id=str(i), title=f"R{i}") for i in range(3)]
        state = State.load(tmp_path / "state.json")
        result = build_backlog(jobs, settings=settings, state=state, now=NOW)
        assert result.entries == []
        assert result.skipped_stale_cache == 3

    def test_makes_no_llm_calls(self, settings, job_factory, tmp_path, monkeypatch):
        """The whole point: a backlog render is free."""
        import jobradar.llm.claude_cli as cc

        def boom(*a, **k):
            raise AssertionError("backlog-report must not call the LLM")

        monkeypatch.setattr(cc.ClaudeCliBackend, "complete", boom)
        jobs = [job_factory(source_id=str(i), title=f"SWE New Grad {i}") for i in range(3)]
        state = self._state_with_cache(tmp_path, jobs, settings)
        assert build_backlog(jobs, settings=settings, state=state, now=NOW).entries

    def test_reflects_current_weights_without_rescreening(
        self, settings, job_factory, tmp_path
    ):
        """Code owns the weighting, so a weight change shows up with no new calls."""
        jobs = [job_factory(title="SWE New Grad", days_old=2)]
        state = self._state_with_cache(tmp_path, jobs, settings)
        before = build_backlog(jobs, settings=settings, state=state, now=NOW)

        tweaked = settings.model_copy(deep=True)
        object.__setattr__(tweaked.scoring_weights, "skills_experience", 5.0)
        after = build_backlog(jobs, settings=tweaked, state=state, now=NOW)
        assert before.entries[0].score != after.entries[0].score

    def test_renders_html(self, settings, job_factory, tmp_path):
        jobs = [
            job_factory(source_id=str(i), title=f"SWE New Grad {i}", days_old=2)
            for i in range(3)
        ]
        state = self._state_with_cache(tmp_path, jobs, settings)
        result = build_backlog(jobs, settings=settings, state=state, now=NOW)
        html = render_backlog(
            settings=settings, entries=result.entries, cache_size=result.cache_size,
            skipped_low=0, skipped_seen=0, marked_shown=False, now=NOW,
        )
        assert "backlog" in html.lower()
        assert "No LLM calls were made" in html
        assert "will still appear in the daily digest" in html
        for job in jobs:
            assert job.title in html

    def test_marked_shown_wording_changes(self, settings, job_factory, tmp_path):
        jobs = [job_factory(title="SWE New Grad", days_old=2)]
        state = self._state_with_cache(tmp_path, jobs, settings)
        result = build_backlog(jobs, settings=settings, state=state, now=NOW)
        html = render_backlog(
            settings=settings, entries=result.entries, cache_size=1,
            skipped_low=0, skipped_seen=0, marked_shown=True, now=NOW,
        )
        assert "won't repeat" in html

    def test_empty_backlog_renders(self, settings):
        html = render_backlog(
            settings=settings, entries=[], cache_size=0,
            skipped_low=0, skipped_seen=0, marked_shown=False, now=NOW,
        )
        assert "Nothing in the backlog" in html


class TestScheduleGuard:
    """One digest per local date, not before the local floor.

    Three earlier versions of this were wrong, each instructively:

    1. *A clock window* (within 90 minutes of `send_time_local`) cost a whole day's
       digest when GitHub's cron fired six hours late and the run skipped itself.
    2. *A fixed 20-hour gap* also dropped days: a late firing (13:00) followed by an
       early one (06:00) is only 17 hours, so the second was skipped on a different day.
    3. *The local date alone* let a cron that drifted past midnight send at 00:37, before
       any of that day's postings existed. Hence the floor.

    These tests take their moments from `earliest_send_hour_local` rather than hardcoding
    an hour, so moving the target time doesn't quietly invert what they assert.
    """

    @staticmethod
    def _at(settings, y, m, d, hour, minute=0):
        """A UTC moment that reads as `hour:minute` local on the given date."""
        import zoneinfo

        tz = zoneinfo.ZoneInfo(settings.run.timezone)
        return datetime(y, m, d, hour, minute, tzinfo=tz).astimezone(timezone.utc)

    @classmethod
    def _after_floor(cls, settings, y, m, d, *, plus=1):
        return cls._at(settings, y, m, d, settings.run.earliest_send_hour_local + plus)

    @staticmethod
    def _no_floor(settings):
        """A copy with the floor disabled, to isolate the elapsed-gap logic."""
        copy = settings.model_copy(deep=True)
        object.__setattr__(copy.run, "earliest_send_hour_local", 0)
        return copy

    def test_the_helper_agrees_with_the_code_under_test(self, settings):
        """If `_at` and `local_now` disagree, every assertion below is meaningless."""
        moment = self._at(settings, 2026, 12, 1, 12, 5)
        local = local_now(settings, moment)
        assert (local.hour, local.minute) == (12, 5)
        assert local.date().isoformat() == "2026-12-01"

    def test_due_when_nothing_was_ever_sent(self, settings, tmp_path):
        due, reason = is_due(settings, State.load(tmp_path / "s.json"), now=NOW)
        assert due
        assert "no digest has been sent yet" in reason

    def test_not_due_twice_on_the_same_local_date(self, settings, tmp_path):
        state = State.load(tmp_path / "s.json")
        moment = self._after_floor(settings, 2026, 11, 22)
        today = local_now(settings, moment).date().isoformat()
        state.record_digest_sent(today, when=moment - timedelta(hours=1))
        due, reason = is_due(settings, state, now=moment)
        assert not due
        assert "already been sent" in reason

    def test_due_again_after_the_minimum_gap(self, settings, tmp_path):
        state = State.load(tmp_path / "s.json")
        moment = self._after_floor(settings, 2026, 11, 22)
        state.record_digest_sent(
            "2026-11-21",
            when=moment - timedelta(hours=settings.run.min_hours_between_digests + 1),
        )
        assert is_due(settings, state, now=moment)[0]

    def test_a_late_cron_still_sends(self, settings, tmp_path):
        """The first failure this replaced: a delayed firing must not be skipped."""
        state = State.load(tmp_path / "s.json")
        state.record_digest_sent(
            "2026-11-21", when=self._at(settings, 2026, 11, 21, 12)
        )
        late = self._at(settings, 2026, 11, 22, 21, 30)  # 21:30 local, hours behind
        due, reason = is_due(settings, state, now=late)
        assert due, reason

    def test_only_the_first_eligible_firing_of_a_day_sends(self, settings, tmp_path):
        """Several cron entries, one digest: the rest skip."""
        state = State.load(tmp_path / "s.json")
        floor = settings.run.earliest_send_hour_local
        sent = 0
        for hour in (floor, floor + 1, floor + 3, floor + 5, 22, 23):
            moment = self._at(settings, 2026, 11, 23, hour, 30)
            due, _ = is_due(settings, state, now=moment)
            if due:
                sent += 1
                state.record_digest_sent(
                    local_now(settings, moment).date().isoformat(), when=moment,
                )
        assert sent == 1

    def test_it_sends_once_a_day_across_a_week(self, settings, tmp_path):
        """Including days where the firing lands at wildly different times."""
        state = State.load(tmp_path / "s.json")
        floor = settings.run.earliest_send_hour_local
        # Erratic, as GitHub's scheduler actually behaves — but all past the floor.
        offsets = [0, 6, 1, 8, 2, 0, 4]
        sends = 0
        for day, offset in enumerate(offsets):
            hour = min(floor + offset, 23)
            moment = self._at(settings, 2026, 11, 23, hour) + timedelta(days=day)
            due, _ = is_due(settings, state, now=moment)
            if due:
                sends += 1
                state.record_digest_sent(
                    local_now(settings, moment).date().isoformat(), when=moment,
                )
        assert sends == 7, "one digest per day even with erratic cron timing"

    # ------------------------------------------------ the midnight gap

    def test_a_near_midnight_send_does_not_double_up(self, settings, tmp_path):
        """A date-only check would have seen a new day and sent again 40 minutes later.

        The floor now also covers this, so the gap is exercised with the floor disabled.
        """
        relaxed = self._no_floor(settings)
        state = State.load(tmp_path / "s.json")
        late = self._at(settings, 2026, 11, 22, 23, 50)
        state.record_digest_sent(
            local_now(settings, late).date().isoformat(), when=late,
        )
        just_after = late + timedelta(minutes=40)  # 00:30 local — a new date
        assert not is_due(relaxed, state, now=just_after)[0]
        assert not is_due(settings, state, now=just_after)[0]

    def test_the_midnight_guard_is_configurable(self, settings, tmp_path):
        """A new local date 3h after the last send: allowed at a 2h guard, not at 6h."""
        base = self._no_floor(settings)
        tight = base.model_copy(deep=True)
        object.__setattr__(tight.run, "min_hours_between_digests", 2.0)
        state = State.load(tmp_path / "s.json")
        moment = self._at(settings, 2026, 11, 22, 2, 0)
        yesterday = (local_now(base, moment).date() - timedelta(days=1)).isoformat()
        state.record_digest_sent(yesterday, when=moment - timedelta(hours=3))
        assert is_due(tight, state, now=moment)[0]
        assert not is_due(base, state, now=moment)[0]

    def test_the_late_then_early_pair_still_sends(self, settings, tmp_path):
        """The gap must not drop a day when one firing is late and the next is early.

        13:00 local then 06:00 local the next day is 17 hours — a fixed 20-hour gap
        skipped that day, which is the bug this replaced. Checked with the floor
        disabled, since the floor refuses 06:00 for an unrelated reason.
        """
        relaxed = self._no_floor(settings)
        state = State.load(tmp_path / "s.json")
        late_yesterday = self._at(settings, 2026, 11, 22, 13)
        state.record_digest_sent(
            local_now(relaxed, late_yesterday).date().isoformat(), when=late_yesterday,
        )
        early_today = self._at(settings, 2026, 11, 23, 6)
        due, reason = is_due(relaxed, state, now=early_today)
        assert due, reason

    # ------------------------------------------------ the pre-dawn floor

    def test_a_cron_that_drifted_past_midnight_waits(self, settings, tmp_path):
        """The 2026-12-01 failure, exactly as it happened.

        The 21:47 UTC entry ran 10h50m late and executed at 00:37 PST on the next local
        date. The date check called it due, so the digest went out before any of that
        day's postings existed -- and that also made the local trigger a no-op. The
        previous send was 17.5h earlier, so `min_hours_between_digests` never applied.
        """
        state = State.load(tmp_path / "s.json")
        state.record_digest_sent(
            "2026-11-30", when=datetime(2026, 11, 30, 15, 9, tzinfo=timezone.utc)
        )
        drifted = datetime(2026, 12, 1, 8, 37, tzinfo=timezone.utc)  # 00:37 PST
        assert local_now(settings, drifted).hour == 0
        assert state.hours_since_digest(drifted) > settings.run.min_hours_between_digests

        due, reason = is_due(settings, state, now=drifted)
        assert not due
        assert "floor" in reason
        assert "before today's jobs are posted" in reason

    def test_the_target_hour_is_not_blocked_by_its_own_floor(self, settings, tmp_path):
        """The floor must sit below the time we actually want the digest to go out.

        If these ever cross, every run skips and no digest is sent at all — the one way
        this guard could fail silently rather than loudly.
        """
        target_hour = int(settings.run.send_time_local.split(":")[0])
        assert settings.run.earliest_send_hour_local <= target_hour, (
            "run.earliest_send_hour_local is later than run.send_time_local"
        )
        state = State.load(tmp_path / "s.json")
        state.record_digest_sent(
            "2026-11-30", when=self._at(settings, 2026, 11, 30, target_hour)
        )
        on_target = self._at(settings, 2026, 12, 1, target_hour, 5)
        assert is_due(settings, state, now=on_target)[0]

    def test_the_later_firing_after_a_drifted_one_still_sends(
        self, settings, tmp_path
    ):
        """Blocking the 00:37 firing must leave the day's digest available, not lost."""
        state = State.load(tmp_path / "s.json")
        state.record_digest_sent(
            "2026-11-30", when=datetime(2026, 11, 30, 15, 9, tzinfo=timezone.utc)
        )
        later = self._after_floor(settings, 2026, 12, 1)
        due, reason = is_due(settings, state, now=later)
        assert due, reason

    def test_the_floor_is_inclusive(self, settings, tmp_path):
        """The floor hour itself is allowed; it blocks what is strictly earlier."""
        floor = settings.run.earliest_send_hour_local
        state = State.load(tmp_path / "s.json")
        state.record_digest_sent(
            "2026-11-30", when=self._at(settings, 2026, 11, 30, floor)
        )
        at_floor = self._at(settings, 2026, 12, 1, floor, 0)
        assert local_now(settings, at_floor).hour == floor
        assert is_due(settings, state, now=at_floor)[0]

        one_minute_earlier = at_floor - timedelta(minutes=1)
        assert not is_due(settings, state, now=one_minute_earlier)[0]

    def test_the_floor_is_configurable(self, settings, tmp_path):
        """Setting it to 0 restores the date-only behavior, for anyone who wants it."""
        state = State.load(tmp_path / "s.json")
        state.record_digest_sent(
            "2026-11-30", when=datetime(2026, 11, 30, 15, 9, tzinfo=timezone.utc)
        )
        drifted = datetime(2026, 12, 1, 8, 37, tzinfo=timezone.utc)  # 00:37 PST
        assert is_due(self._no_floor(settings), state, now=drifted)[0]
        assert not is_due(settings, state, now=drifted)[0]

    def test_the_send_timestamp_survives_a_round_trip(self, tmp_path):
        path = tmp_path / "s.json"
        state = State.load(path)
        state.record_digest_sent("2026-11-22", when=NOW)
        state.save()
        reloaded = State.load(path)
        assert reloaded.last_digest_sent == "2026-11-22"
        assert reloaded.hours_since_digest(NOW + timedelta(hours=5)) == pytest.approx(5)

    def test_legacy_state_without_a_timestamp_is_due(self, tmp_path, settings):
        """State written before the timestamp existed must not block forever."""
        import json

        moment = self._after_floor(settings, 2026, 11, 22)
        path = tmp_path / "s.json"
        yesterday = (local_now(settings, moment).date() - timedelta(days=1)).isoformat()
        path.write_text(json.dumps({"jobs": [], "last_digest_sent": yesterday}))
        state = State.load(path)
        assert state.last_digest_sent_at is None
        # No timestamp means the midnight guard can't be evaluated; the date check alone
        # must still let the run proceed.
        assert is_due(settings, state, now=moment)[0]


class TestMailer:
    def test_message_is_multipart_alternative(self, settings):
        message = build_message(
            settings=settings, subject="s", html="<p>hi</p>", text="hi",
        )
        assert message.get_content_type() == "multipart/alternative"
        parts = [p.get_content_type() for p in message.iter_parts()]
        # Text first, HTML last: clients render the last part they understand.
        assert parts == ["text/plain", "text/html"]

    def test_addresses_come_from_settings(self, settings):
        message = build_message(settings=settings, subject="s", html="h", text="t")
        assert settings.email.to in message["To"]
        assert settings.email.from_ in message["From"]

    def test_recipient_can_be_overridden(self, settings):
        message = build_message(
            settings=settings, subject="s", html="h", text="t", to="other@example.com",
        )
        assert message["To"] == "other@example.com"

    def test_each_message_gets_its_own_id(self, settings):
        a = build_message(settings=settings, subject="s", html="h", text="t")
        b = build_message(settings=settings, subject="s", html="h", text="t")
        assert a["Message-ID"] != b["Message-ID"]

    def test_missing_address_is_an_actionable_error(self, settings, monkeypatch):
        monkeypatch.delenv("GMAIL_ADDRESS", raising=False)
        monkeypatch.setenv("GMAIL_APP_PASSWORD", "x" * 16)
        with pytest.raises(MailerError) as exc:
            send_email(settings=settings, subject="s", html="h", text="t")
        assert "GMAIL_ADDRESS" in str(exc.value)

    def test_missing_password_explains_app_passwords(self, settings, monkeypatch):
        monkeypatch.setenv("GMAIL_ADDRESS", "a@b.com")
        monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
        with pytest.raises(MailerError) as exc:
            send_email(settings=settings, subject="s", html="h", text="t")
        message = str(exc.value)
        assert "App Password" in message
        assert "2-Step Verification" in message

    def test_the_password_never_appears_in_an_error(self, settings, monkeypatch):
        """A traceback in Actions logs must not leak the credential."""
        import smtplib

        secret = "topsecretpassw"
        monkeypatch.setenv("GMAIL_ADDRESS", "a@b.com")
        monkeypatch.setenv("GMAIL_APP_PASSWORD", secret)

        class FakeSMTP:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def ehlo(self):
                pass

            def starttls(self, **k):
                pass

            def login(self, user, password):
                raise smtplib.SMTPAuthenticationError(535, b"bad creds")

        monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
        with pytest.raises(MailerError) as exc:
            send_email(settings=settings, subject="s", html="h", text="t")
        assert secret not in str(exc.value)
        assert "App Password" in str(exc.value)

    @pytest.mark.parametrize(
        ("error", "says", "does_not_say"),
        [
            (ssl.SSLCertVerificationError("certificate verify failed"),
             "certificate", "Check network access"),
            (ConnectionRefusedError("refused"), "Check network access", "certificate"),
        ],
    )
    def test_a_cert_failure_is_not_reported_as_a_network_one(
        self, settings, monkeypatch, error, says, does_not_say,
    ):
        """A missing CA bundle used to say 'check network access' on a working network."""
        import smtplib

        monkeypatch.setenv("GMAIL_ADDRESS", "a@b.com")
        monkeypatch.setenv("GMAIL_APP_PASSWORD", "x" * 16)

        class FakeSMTP:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def ehlo(self):
                pass

            def starttls(self, **k):
                raise error

        monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
        with pytest.raises(MailerError) as exc:
            send_email(settings=settings, subject="s", html="h", text="t")
        assert says in str(exc.value)
        assert does_not_say not in str(exc.value)

    def test_a_successful_send_reports_details(self, settings, monkeypatch):
        import smtplib

        monkeypatch.setenv("GMAIL_ADDRESS", "a@b.com")
        monkeypatch.setenv("GMAIL_APP_PASSWORD", "x" * 16)
        sent = {}

        class FakeSMTP:
            def __init__(self, host, port, timeout=None):
                sent["host"] = host
                sent["port"] = port

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def ehlo(self):
                pass

            def starttls(self, **k):
                sent["tls"] = True

            def login(self, user, password):
                sent["user"] = user

            def send_message(self, message):
                sent["subject"] = message["Subject"]

        monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
        result = send_email(settings=settings, subject="hello", html="h", text="t")
        assert sent["host"] == "smtp.gmail.com"
        assert sent["port"] == 587
        assert sent["tls"] is True
        assert sent["subject"] == "hello"
        assert result.bytes_sent > 0


class TestSendConsumesJobs:
    """The counterpart to "a dry run consumes nothing": a send must consume."""

    def test_deep_emailed_and_worth_shown(self, settings, job_factory, tmp_path):
        state = State.load(tmp_path / "state.json")
        deep = [job_factory(source_id="d1"), job_factory(source_id="d2")]
        worth = [job_factory(source_id="w1")]
        state.record_seen(deep + worth)
        state.mark_emailed(deep)
        state.mark_shown(worth)

        assert state.get(deep[0].id).status == Status.EMAILED
        assert state.get(worth[0].id).status == Status.SHOWN
        for job in deep + worth:
            assert not state.is_eligible(job)
