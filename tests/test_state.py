"""State and dedupe semantics (SPEC §7).

These tests carry the weight that a dry run used to: because `run` no longer writes state
by default, dedupe correctness is proven here rather than by running the pipeline twice.

The invariant under test: **a job is suppressed only once it has actually been emailed.**
If eligibility were "already seen", a single dry run would silently swallow a day of
postings — in state, so never shown again, but never mentioned in any email either.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from jobradar.models import Status
from jobradar.state import State


def _state(tmp_path):
    return State.load(tmp_path / "state.json")


class TestEligibility:
    def test_unseen_job_is_eligible(self, tmp_path, job_factory):
        assert _state(tmp_path).is_eligible(job_factory())

    def test_seen_but_not_emailed_stays_eligible(self, tmp_path, job_factory):
        """The dry-run case. Recorded as seen, never emailed, still eligible."""
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        assert state.get(job.id) is not None
        assert state.get(job.id).status == Status.NEW
        assert state.is_eligible(job)

    def test_emailed_job_is_suppressed(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        state.mark_emailed([job])
        assert not state.is_eligible(job)
        assert state.get(job.id).status == Status.EMAILED
        assert state.get(job.id).emailed_at is not None

    def test_applied_and_skipped_are_suppressed(self, tmp_path, job_factory):
        for status in (Status.APPLIED, Status.SKIPPED):
            state = _state(tmp_path)
            job = job_factory()
            state.record_seen([job])
            state.mark(job.id, status)
            assert not state.is_eligible(job), status

    def test_suppression_is_cross_source_via_fingerprint(self, tmp_path, job_factory):
        from jobradar.models import DateTrust, Source

        state = _state(tmp_path)
        board = job_factory(source=Source.GREENHOUSE, source_id="gh1")
        state.record_seen([board])
        state.mark_emailed([board])

        same_job_elsewhere = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", date_trust=DateTrust.FUZZY,
        )
        assert same_job_elsewhere.id != board.id
        assert same_job_elsewhere.fingerprint == board.fingerprint
        assert not state.is_eligible(same_job_elsewhere)

    def test_many_dry_runs_consume_nothing(self, tmp_path, job_factory):
        """Ten dry runs in a row must leave every job eligible."""
        state = _state(tmp_path)
        jobs = [job_factory(source_id=str(i)) for i in range(5)]
        for _ in range(10):
            state.record_seen(jobs)
        assert all(state.is_eligible(j) for j in jobs)
        assert state.emailed_ids == set()


class TestFirstSeen:
    def test_first_seen_is_not_overwritten(self, tmp_path, job_factory):
        """Moving first_seen_at forward would make an old job look new every day."""
        state = _state(tmp_path)
        job = job_factory(first_seen_days_ago=10)
        state.record_seen([job])
        original = state.get(job.id).first_seen_at

        state.record_seen([job_factory(first_seen_days_ago=0)])
        assert state.get(job.id).first_seen_at == original

    def test_last_seen_does_advance(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        first = state.get(job.id).last_seen_at
        state.jobs[job.id].last_seen_at = first - timedelta(days=2)
        state.record_seen([job])
        assert state.get(job.id).last_seen_at > first - timedelta(days=2)

    def test_sync_first_seen_backdates_jobs(self, tmp_path, job_factory):
        """A job known since Monday must not report "first seen today" on Friday."""
        state = _state(tmp_path)
        old = job_factory(first_seen_days_ago=6)
        state.record_seen([old])

        fresh_copy = job_factory(first_seen_days_ago=0)
        synced = state.sync_first_seen([fresh_copy])
        assert synced[0].first_seen_at == old.first_seen_at

    def test_sync_leaves_unknown_jobs_alone(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        assert state.sync_first_seen([job])[0].first_seen_at == job.first_seen_at


class TestPersistence:
    def test_round_trip(self, tmp_path, job_factory):
        path = tmp_path / "state.json"
        state = State.load(path)
        job = job_factory()
        state.record_seen([job])
        state.mark_emailed([job], scores={job.id: 72.5})
        state.add_spend(1.25)
        state.save()

        reloaded = State.load(path)
        assert len(reloaded.jobs) == 1
        record = reloaded.get(job.id)
        assert record.status == Status.EMAILED
        assert record.score == 72.5
        assert record.company == job.company
        assert reloaded.spend_this_month() == 1.25

    def test_file_is_diffable(self, tmp_path, job_factory):
        """The Actions workflow commits this file, so it must be stable and readable."""
        path = tmp_path / "state.json"
        state = State.load(path)
        state.record_seen([job_factory(source_id=str(i)) for i in range(3)])
        state.save()
        text = path.read_text()

        assert text.endswith("\n")
        assert '  "' in text  # indented
        parsed = json.loads(text)
        ids = [j["job_id"] for j in parsed["jobs"]]
        assert ids == sorted(ids)  # stable order between runs

    def test_corrupt_file_does_not_break_the_run(self, tmp_path):
        """A bad state file must not cost the morning digest."""
        path = tmp_path / "state.json"
        path.write_text("{ this is not json")
        state = State.load(path)
        assert state.jobs == {}

    def test_missing_file_is_fine(self, tmp_path):
        assert State.load(tmp_path / "nope.json").jobs == {}

    def test_save_is_atomic_no_tmp_left_behind(self, tmp_path, job_factory):
        path = tmp_path / "state.json"
        state = State.load(path)
        state.record_seen([job_factory()])
        state.save()
        assert path.exists()
        assert not list(tmp_path.glob("*.tmp"))


class TestLookup:
    def test_find_by_prefix(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        assert state.find(job.id[:8]).job_id == job.id

    def test_ambiguous_prefix_returns_nothing(self, tmp_path):
        state = _state(tmp_path)
        from jobradar.state import JobRecord

        state.jobs["abc123"] = JobRecord(job_id="abc123", fingerprint="f1")
        state.jobs["abc456"] = JobRecord(job_id="abc456", fingerprint="f2")
        assert state.find("abc") is None


class TestSpend:
    def test_spend_accumulates_per_month(self, tmp_path):
        state = _state(tmp_path)
        state.add_spend(1.0)
        state.add_spend(2.5)
        assert state.spend_this_month() == 3.5

    def test_budget_remaining(self, tmp_path):
        state = _state(tmp_path)
        state.add_spend(4.0)
        assert state.budget_remaining(15.0) == 11.0

    def test_budget_never_goes_negative(self, tmp_path):
        state = _state(tmp_path)
        state.add_spend(99.0)
        assert state.budget_remaining(15.0) == 0.0

    def test_months_are_separate(self, tmp_path):
        state = _state(tmp_path)
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        last_month = datetime(2026, 10, 20, tzinfo=timezone.utc)
        state.add_spend(5.0, now)
        state.add_spend(9.0, last_month)
        assert state.spend_this_month(now) == 5.0
        assert state.spend_this_month(last_month) == 9.0


class TestPrune:
    def test_prunes_old_records(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        state.jobs[job.id].last_seen_at = datetime.now(timezone.utc) - timedelta(days=120)
        assert state.prune(90) == 1
        assert state.jobs == {}

    def test_keeps_recent_records(self, tmp_path, job_factory):
        state = _state(tmp_path)
        state.record_seen([job_factory()])
        assert state.prune(90) == 0

    def test_applied_jobs_are_never_pruned(self, tmp_path, job_factory):
        """Applications are the record of what you actually did — keep them."""
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        state.mark(job.id, Status.APPLIED)
        state.jobs[job.id].last_seen_at = datetime.now(timezone.utc) - timedelta(days=400)
        assert state.prune(90) == 0
        assert job.id in state.jobs


class TestShownSuppression:
    """Worth-a-look entries count as shown.

    A one-liner you read is still a job you've seen; repeating it tomorrow is exactly
    what SPEC §1's "never show the same job twice" rules out. The status records *how*
    the job was presented — full card vs one-liner — but both suppress.
    """

    def test_shown_jobs_are_suppressed(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        state.mark_shown([job])
        assert state.get(job.id).status == Status.SHOWN
        assert not state.is_eligible(job)

    def test_shown_is_suppressed_cross_source(self, tmp_path, job_factory):
        from jobradar.models import DateTrust, Source

        state = _state(tmp_path)
        board = job_factory(source=Source.GREENHOUSE, source_id="gh1")
        state.record_seen([board])
        state.mark_shown([board])
        elsewhere = job_factory(
            source=Source.SIMPLIFY, source_id="sj1", date_trust=DateTrust.FUZZY,
        )
        assert not state.is_eligible(elsewhere)

    def test_shown_records_when(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.mark_shown([job])
        assert state.get(job.id).emailed_at is not None

    def test_shown_does_not_downgrade_an_emailed_job(self, tmp_path, job_factory):
        """A job that got a full card must not be rewritten as a one-liner."""
        state = _state(tmp_path)
        job = job_factory()
        state.mark_emailed([job])
        state.mark_shown([job])
        assert state.get(job.id).status == Status.EMAILED

    def test_mark_new_puts_a_job_back_in_circulation(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.mark_shown([job])
        assert not state.is_eligible(job)

        state.mark(job.id, Status.NEW)
        assert state.is_eligible(job)
        assert state.get(job.id).emailed_at is None

    def test_mark_new_works_on_an_emailed_job_too(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.mark_emailed([job])
        state.mark(job.id, Status.NEW)
        assert state.is_eligible(job)

    def test_shown_scores_are_recorded(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.mark_shown([job], scores={job.id: 58.0})
        assert state.get(job.id).score == 58.0


class TestScreenCache:
    """Cached stage-1 results.

    This is what makes steady-state usage small: a cold start screens everything, and
    after that only genuinely new or edited postings reach the model.
    """

    def _entry(self, state, job, *, version=1, **over):
        from jobradar.screen import content_hash

        result = {
            "job_id": job.id, "disqualified": False, "disqualify_reason": None,
            "scores": {}, "recommended_resume": "swe", "flags": [], "one_line": "ok",
        }
        result.update(over)
        state.record_screen(job.id, content_hash(job), version, result)
        return result

    def test_a_cached_result_is_returned(self, tmp_path, job_factory):
        from jobradar.screen import content_hash

        state = _state(tmp_path)
        job = job_factory()
        self._entry(state, job)
        assert state.cached_screen(job.id, content_hash(job), 1) is not None

    def test_an_unscreened_job_misses(self, tmp_path, job_factory):
        from jobradar.screen import content_hash

        state = _state(tmp_path)
        job = job_factory()
        assert state.cached_screen(job.id, content_hash(job), 1) is None

    def test_edited_description_invalidates(self, tmp_path, job_factory):
        """A re-posted job with different wording must be screened again."""
        from jobradar.screen import content_hash

        state = _state(tmp_path)
        job = job_factory(description="original text " * 40)
        self._entry(state, job)
        edited = job_factory(description="completely different text " * 40)
        assert state.cached_screen(job.id, content_hash(edited), 1) is None

    def test_changed_title_invalidates(self, tmp_path, job_factory):
        from jobradar.screen import content_hash

        state = _state(tmp_path)
        job = job_factory(title="Software Engineer, New Grad")
        self._entry(state, job)
        renamed = job_factory(title="Senior Software Engineer")
        assert state.cached_screen(job.id, content_hash(renamed), 1) is None

    def test_version_bump_invalidates_everything(self, tmp_path, job_factory):
        """Bumping screen_version after a prompt change re-screens once."""
        from jobradar.screen import content_hash

        state = _state(tmp_path)
        job = job_factory()
        self._entry(state, job, version=1)
        assert state.cached_screen(job.id, content_hash(job), 2) is None
        assert state.cached_screen(job.id, content_hash(job), 1) is not None

    def test_irrelevant_field_changes_do_not_invalidate(self, tmp_path, job_factory):
        """Comp and location are scored from Job fields, not read out of the text."""
        from jobradar.screen import content_hash

        state = _state(tmp_path)
        job = job_factory(description="same text " * 40, comp_min=None, comp_max=None)
        self._entry(state, job)
        with_comp = job_factory(
            description="same text " * 40, comp_min=150_000, comp_max=200_000,
        )
        assert state.cached_screen(job.id, content_hash(with_comp), 1) is not None

    def test_cache_survives_a_round_trip(self, tmp_path, job_factory):
        from jobradar.screen import content_hash

        path = tmp_path / "state.json"
        state = State.load(path)
        job = job_factory()
        self._entry(state, job)
        state.save()
        assert State.load(path).cached_screen(job.id, content_hash(job), 1) is not None

    def test_pruning_drops_orphans(self, tmp_path, job_factory):
        """The cache is keyed by job id, and ids leave state after 90 days."""
        state = _state(tmp_path)
        job = job_factory()
        self._entry(state, job)
        assert state.prune_screen_cache() == 1
        assert state.screen_cache == {}

    def test_pruning_keeps_entries_for_live_jobs(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        self._entry(state, job)
        assert state.prune_screen_cache() == 0

    def test_pruning_can_drop_old_versions(self, tmp_path, job_factory):
        state = _state(tmp_path)
        job = job_factory()
        state.record_seen([job])
        self._entry(state, job, version=1)
        assert state.prune_screen_cache(keep_versions={2}) == 1


class TestDryRunSavesWhatItClaims:
    """`jobradar run --dry-run` printed "Screen cache and usage counters saved" without
    ever calling `state.save()`, so every dry run re-screened everything and the monthly
    call counter undercounted.

    The unit tests missed it because they call `state.save()` themselves and assert on
    `State`; the defect was in `cli.py` deciding not to. This checks the branch that
    prints the claim actually performs it. There is no CLI harness in this suite, so the
    check is structural rather than behavioural — crude, but it is the assertion that
    would have failed.
    """

    CLAIM = "Screen cache and usage counters saved"

    def _run_command_source(self) -> str:
        import inspect

        from jobradar import cli

        return inspect.getsource(cli.run.callback)

    def test_the_claim_is_still_worded_as_expected(self):
        """If this fails, the test below is checking a branch that no longer exists."""
        assert self.CLAIM in self._run_command_source()

    def test_the_branch_that_claims_to_save_calls_save(self):
        import ast
        import textwrap

        tree = ast.parse(textwrap.dedent(self._run_command_source()))

        def mentions_claim(node) -> bool:
            return any(
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and self.CLAIM in n.value
                for n in ast.walk(node)
            )

        def calls_save(node) -> bool:
            return any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "save"
                for n in ast.walk(node)
            )

        # The smallest statement block that makes the claim must also do the saving.
        claiming_blocks = [
            body
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            for body in (node.body, node.orelse)
            if body and mentions_claim(ast.Module(body=body, type_ignores=[]))
            and not any(
                isinstance(inner, ast.If)
                and mentions_claim(inner)
                for inner in body
            )
        ]
        assert claiming_blocks, "no branch makes the claim — did the wording change?"
        for body in claiming_blocks:
            assert calls_save(ast.Module(body=body, type_ignores=[])), (
                "the branch printing "
                f"{self.CLAIM!r} does not call state.save() — the message would lie"
            )
