"""`jobradar` command line.

`discover` resolves company boards, `run` is the daily pipeline, and `show` / `state` /
`mark` inspect what has been seen. `--no-llm --dry-run` exercises everything up to the
first model call and needs no credentials at all.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import sys
import typing
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import click

from . import __version__
from .backlog import build_backlog
from .budget import JSearchBudget, rotate_generic_queries
from .config import (
    DATA_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    env,
    load_companies,
    load_dotenv_if_present,
    load_profile,
    load_prompt,
    load_settings,
)
from .deep import analyze_jobs
from .digest import (
    build_footer_line,
    is_due,
    local_now,
    render_backlog,
    render_digest,
)
from .freshness import age_label
from .llm import BackendUnavailable, LLMError, get_backend
from .llm_budget import budget_status
from .mailer import MailerError, send_email, send_test_email
from .models import Status
from .pipeline import run_pipeline
from .scoring import score_all, score_job, select_for_email
from .screen import (
    ScreenResult,
    _parse_batch,
    build_batch_prompt,
    build_system_prompt,
    content_hash,
    screen_jobs,
    screen_schema,
)
from .sources.base import HttpClient
from .sources.discover import discover_all, format_report, load_boards, save_boards
from .sources.jsearch import JSearchContractError, JSearchSource, find_jobs_array
from .state import State

BOARDS_PATH = DATA_DIR / "boards.json"
STATE_PATH = DATA_DIR / "state.json"


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


# `--json` is documented as machine-readable, so the payload has to be the ONLY thing on
# stdout. These commands also print progress, funnels and usage lines, which used to land
# on stdout either side of the payload and made `json.load` fail on the raw output.
#
# Rather than route ~50 `click.echo` calls by hand, this points `sys.stdout` at stderr for
# the duration of the command — `click.echo` resolves it per call — and keeps the real
# stream aside for the payload. Non-`--json` runs are untouched.
_PAYLOAD_OUT: typing.TextIO | None = None


@contextlib.contextmanager
def _payload_stdout_only(active: bool) -> Iterator[None]:
    global _PAYLOAD_OUT
    if not active:
        yield
        return
    real = sys.stdout
    sys.stdout, _PAYLOAD_OUT = sys.stderr, real
    try:
        yield
    finally:
        sys.stdout, _PAYLOAD_OUT = real, None


def _emit_payload(text: str) -> None:
    """Write machine-readable output to stdout, wherever stdout really is."""
    click.echo(text, file=_PAYLOAD_OUT)


def _json_aware(f):
    """Give a command with a `--json` flag a stdout reserved for its payload."""
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        with _payload_stdout_only(bool(kwargs.get("as_json"))):
            return f(*args, **kwargs)

    return wrapper


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="jobradar")
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
def main(verbose: bool) -> None:
    """Job Radar — daily new-grad SWE / AI-ML job digest."""
    _setup_logging(verbose)
    load_dotenv_if_present()


# ------------------------------------------------------------------ discover

@main.command()
@click.option(
    "--only", default=None,
    help="Probe one company by name (substring match), for a quick retry.",
)
@click.option("--quiet", is_flag=True, help="Hide per-company progress.")
def discover(only: str | None, quiet: bool) -> None:
    """Find each company's Greenhouse/Lever/Ashby board -> data/boards.json.

    Free: these are public endpoints, no API keys, rate-limited to 2 req/s.
    """
    companies = load_companies()
    if only:
        needle = only.lower()
        companies = [c for c in companies if needle in c.name.lower()]
        if not companies:
            raise click.ClickException(f"no company in companies.yaml matches {only!r}")

    targets = [c for c in companies if c.uses_public_board]
    click.echo(
        f"Probing {len(targets)} companies with public boards "
        f"({len(companies) - len(targets)} marked `ats: other`, skipped)…"
    )

    matches = discover_all(companies, progress=not quiet)
    click.echo(format_report(matches))

    if only:
        click.echo("(--only run: data/boards.json not rewritten)")
        return

    save_boards(matches, BOARDS_PATH)
    where = (
        BOARDS_PATH.relative_to(Path.cwd())
        if BOARDS_PATH.is_relative_to(Path.cwd())
        else BOARDS_PATH
    )
    click.echo(f"Wrote {where}")


# ------------------------------------------------------------------ run

@main.command()
@click.option("--no-llm", is_flag=True, help="Fetch, dedupe and filter only — no model calls.")
@click.option("--dry-run", is_flag=True, help="Don't send email; write output instead.")
@click.option(
    "--persist", is_flag=True,
    help="Write data/state.json. Off by default so a dry run can never consume a job.",
)
@click.option("--explain", is_flag=True, help="Print the filter funnel and drop reasons.")
@click.option("--limit", default=0, help="Only print the first N jobs.")
@click.option("--quiet", is_flag=True, help="Hide per-board progress.")
@click.option("--json", "as_json", is_flag=True, help="Emit the filtered jobs as JSON.")
@click.option(
    "--sources", default="boards,simplify,jsearch",
    help="Comma-separated subset of: boards, simplify, jsearch.",
)
@click.option(
    "--only-if-due", is_flag=True,
    help="Exit early unless it's the local send window and today's digest hasn't gone "
         "out. For the Actions schedule, which fires twice to cover PST and PDT.",
)
@_json_aware
def run(
    no_llm: bool,
    dry_run: bool,
    persist: bool,
    explain: bool,
    limit: int,
    quiet: bool,
    as_json: bool,
    sources: str,
    only_if_due: bool,
) -> None:
    """Fetch, filter and report today's jobs."""
    settings = load_settings()

    if only_if_due:
        due, reason = is_due(settings, State.load(STATE_PATH))
        click.echo(reason)
        if not due:
            return
    companies = load_companies()
    boards = load_boards(BOARDS_PATH)

    if not boards:
        raise click.ClickException(
            "data/boards.json is empty or missing — run `jobradar discover` first."
        )


    state = State.load(STATE_PATH)
    now = datetime.now(timezone.utc)

    chosen = {s.strip() for s in sources.split(",") if s.strip()}
    unknown = chosen - {"boards", "simplify", "jsearch"}
    if unknown:
        raise click.ClickException(
            f"unknown source(s): {', '.join(sorted(unknown))}. "
            f"Choose from: boards, simplify, jsearch."
        )

    if "jsearch" in chosen and not env("JSEARCH_API_KEY"):
        click.secho(
            "JSEARCH_API_KEY is not set — skipping JSearch. "
            "(Add it to .env; see .env.example.)",
            fg="yellow",
        )

    click.echo(f"Fetching from: {', '.join(sorted(chosen))}…")
    result = run_pipeline(
        settings, companies, boards, state, now=now, progress=not quiet,
        sources=chosen,
    )

    if as_json:
        _emit_payload(
            json.dumps(
                [json.loads(j.model_dump_json()) for j in result.jobs], indent=2
            )
        )
    else:
        _print_jobs(result.jobs, settings, now, limit)

    if result.recovery and result.recovery.attempted:
        click.echo(f"  {result.recovery.summary()}")

    click.echo("")
    click.echo("FUNNEL")
    click.echo(result.stats.format_funnel())
    click.echo(f"  description fetches{'.' * 10} {result.detail_fetches:>5}")

    if result.jsearch_plan is not None:
        click.echo("")
        click.echo(result.jsearch_plan.summary())

    if result.attribution is not None:
        click.echo("")
        click.echo(result.attribution.format_table())
        for line in result.attribution.verdict_lines():
            click.echo(f"  → {line}")

    if explain:
        _print_explain(result)

    if result.errors:
        click.echo("")
        click.secho(f"SOURCES THAT ERRORED ({len(result.errors)})", fg="yellow")
        for err in result.errors:
            click.echo(f"  {err.source}: {err.target} — {err.error}")

    if result.unverified_boards:
        click.echo("")
        click.secho(
            f"{len(result.unverified_boards)} board(s) matched on a guessed slug and are "
            f"still unverified:", fg="yellow",
        )
        click.echo("  " + ", ".join(result.unverified_boards))
        click.echo('  Confirm in data/boards.json, then set "verified_by_user": true.')

    # ---------------------------------------------------------------- LLM stages
    rendered = None
    screen_run = deep_run = None
    if not no_llm:
        profile = load_profile()
        backend = get_backend(settings)
        try:
            backend.preflight()
        except BackendUnavailable as exc:
            click.secho(f"\nBACKEND UNAVAILABLE\n\n{exc}", fg="red")
            raise SystemExit(1) from exc

        click.echo("")
        click.echo(f"screening with {backend.describe()}…")
        screen_run = screen_jobs(
            result.jobs, settings=settings, profile=profile,
            prompt_template=load_prompt("screen"), backend=backend, state=state,
            progress=not quiet,
        )
        click.echo(f"  {screen_run.usage_line()}")
        if screen_run.stopped_early:
            click.secho(f"  stopped early: {screen_run.stopped_early}", fg="yellow")

        scored = score_all(result.jobs, screen_run.results, settings)
        selection = select_for_email(scored, settings)
        click.echo(
            f"  {len(selection.described)} described, "
            f"{len(selection.title_only)} title-only, "
            f"{selection.excluded_old} too old (>{settings.digest.max_posting_age_days}d), "
            f"{selection.excluded_low} below score {settings.run.min_score_for_email}"
        )

        # Deep analysis is off in the daily run by default (run.top_n_deep: 0): the email
        # is a finder, and analysis is on demand via `jobradar deep <id>`.
        deep_run = None
        if settings.run.top_n_deep:
            deep_run = analyze_jobs(
                selection.described[: settings.run.top_n_deep],
                settings=settings, profile=profile,
                prompt_template=load_prompt("deep"), backend=backend, state=state,
                calls_already_made=screen_run.calls_made, progress=not quiet,
            )
            if deep_run.calls_made:
                click.echo(f"  {deep_run.usage_line()}")

        budget = budget_status(
            settings, state,
            calls_this_run=screen_run.calls_made + (
                deep_run.calls_made if deep_run else 0
            ),
        )
        # The attribution top-N column counted deep slots, which no longer exist. Point
        # it at what the email actually lists.
        if result.attribution is not None:
            shown = {s.job.id for s in selection.described}
            for contribution in result.attribution.contributions.values():
                contribution.in_top_n = 0
                contribution.unique_in_top_n = 0
            for item in selection.described:
                c = result.attribution.get(item.job.source)
                c.in_top_n += 1
                if not item.job.also_seen_in:
                    c.unique_in_top_n += 1
            result.attribution.total_top_n = len(shown)

        rendered = render_digest(
            settings=settings,
            described=selection.described,
            title_only=selection.title_only,
            footer_line=build_footer_line(
                stats={"fetched": result.stats.fetched, "kept": len(result.jobs)},
                screen_reused=screen_run.reused_from_cache,
                excluded_old=selection.excluded_old,
                recovered=result.recovery.recovered if result.recovery else 0,
                budget_line=budget.footer_line(),
                errors=result.errors,
            ),
            zero_reason=screen_run.stopped_early or "",
        )

        out_dir = OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "digest.html").write_text(rendered.html)
        (out_dir / "digest.txt").write_text(rendered.text)
        click.echo(f"\nWrote {out_dir / 'digest.html'} ({len(rendered.html):,} bytes)")
        click.echo(f"Subject: {rendered.subject}")

        # ------------------------------------------------------------ send
        if dry_run:
            click.echo("Dry run: not sending.")
        else:
            try:
                sent = send_email(
                    settings=settings, subject=rendered.subject,
                    html=rendered.html, text=rendered.text,
                )
            except MailerError as exc:
                click.secho(f"\nSEND FAILED\n\n{exc}", fg="red")
                state.save()
                raise SystemExit(1) from exc
            click.secho(f"\nSent to {sent.to} ({sent.bytes_sent:,} bytes)", fg="green")

            # Only an actual send consumes jobs (state.py). Deep-analyzed jobs are
            # `emailed`; worth-a-look one-liners are `shown`. Both suppress.
            # Everything listed in the email counts as seen: the described jobs and the
            # title-only ones alike. They are all suppressed from tomorrow's digest.
            state.mark_emailed(
                [s.job for s in selection.described],
                scores={s.job.id: s.weighted_total for s in selection.described},
            )
            state.mark_shown(
                [s.job for s in selection.title_only],
                scores={s.job.id: s.weighted_total for s in selection.title_only},
            )
            state.record_digest_sent(local_now(settings).date().isoformat())

            state.prune()
            state.save()
            click.echo(
                f"State updated: {len(selection.described)} emailed, "
                f"{len(selection.title_only)} shown."
            )
            return

    # State writes are opt-in, and a dry run never marks anything emailed.
    if persist:
        state.record_seen(result.jobs)
        pruned = state.prune()
        state.save()
        click.echo("")
        click.echo(
            f"State updated: {len(result.jobs)} job(s) recorded as seen "
            f"(status stays `new` — nothing was emailed)"
            + (f", {pruned} old record(s) pruned" if pruned else "")
        )
    elif no_llm:
        click.echo("")
        click.echo(
            "State NOT written (--no-llm without --persist). Nothing was consumed."
        )
    else:
        # The screen cache and the usage counters are worth keeping even from a dry run:
        # re-screening 150 jobs costs calls, and `max_calls_per_month` undercounts if a
        # dry run's calls vanish. Saving here marks nothing emailed or shown, so the
        # "a dry run never consumes a job" invariant holds — that is about `status`,
        # not about whether state was written at all.
        state.save()
        click.echo("")
        click.echo(
            "Screen cache and usage counters saved. No job was marked emailed or "
            "shown, so they all stay eligible."
        )

    if dry_run and no_llm:
        click.echo("Dry run with --no-llm: nothing rendered and nothing sent.")


def _print_jobs(jobs, settings, now, limit: int) -> None:
    if not jobs:
        click.echo("")
        click.secho("No jobs passed the filters.", fg="yellow")
        click.echo("Run with --explain to see where they dropped out.")
        return

    shown = jobs[:limit] if limit else jobs
    stale_days = settings.freshness.stale_after_days

    click.echo("")
    click.echo(f"{len(jobs)} JOB(S) PASSED FILTERS")
    click.echo("=" * 78)
    for i, job in enumerate(shown, 1):
        age = age_label(job, stale_days, now)
        click.echo("")
        click.secho(f"{i:>3}. {job.company} — {job.title}", bold=True)
        click.echo(f"     {job.location_raw or 'location unknown'}"
                   + ("  · remote" if job.is_remote else ""))
        click.echo(
            f"     {age}  ·  date: {job.date_trust}"
            f"{f' ({job.posted_at_source})' if job.posted_at_source else ''}"
            f"  ·  {job.source}"
        )
        if job.comp_text:
            click.echo(f"     comp: {job.comp_text}")
        if job.description_missing:
            click.secho("     title-only (no description)", fg="yellow")
        click.echo(f"     {job.url}")
        click.echo(f"     id: {job.id}")
    if limit and len(jobs) > limit:
        click.echo(f"\n… and {len(jobs) - limit} more (drop --limit to see all)")


def _print_explain(result) -> None:
    by_stage: dict[str, list] = {}
    for outcome in result.stats.outcomes:
        by_stage.setdefault(outcome.stage, []).append(outcome)

    click.echo("")
    click.echo("DROPPED JOBS BY STAGE")
    for stage, outcomes in by_stage.items():
        click.echo("")
        click.secho(f"  {stage} ({len(outcomes)})", bold=True)
        for o in outcomes[:12]:
            click.echo(f"    {o.company} — {o.title}")
            click.echo(f"      {o.reason}")
        if len(outcomes) > 12:
            click.echo(f"    … and {len(outcomes) - 12} more")


# ------------------------------------------------------------------ show / state

@main.command()
@click.argument("job_id")
@click.option("--state-only", is_flag=True, help="Just the state record, no fetching.")
def show(job_id: str, state_only: bool) -> None:
    """Show a job's score breakdown and state (id or unique prefix).

    This is where the score table lives now that the daily email is a finder. It needs
    the posting to re-score, so it refetches unless you pass --state-only.
    """
    settings = load_settings()
    state = State.load(STATE_PATH)
    record = state.find(job_id)

    if state_only:
        if record is None:
            raise click.ClickException(f"no job in state matching {job_id!r}")
        click.echo(json.dumps(record.to_dict(), indent=2, sort_keys=True))
        return

    companies = load_companies()
    boards = load_boards(BOARDS_PATH)
    click.echo("fetching jobs…")
    result = run_pipeline(settings, companies, boards, state, progress=False)
    matches = [j for j in result.jobs if j.id == job_id or j.id.startswith(job_id)]

    if not matches:
        if record is None:
            raise click.ClickException(f"no job matching {job_id!r}")
        click.secho(
            "Not in today's results (filtered out or no longer posted). "
            "State record only:", fg="yellow",
        )
        click.echo(json.dumps(record.to_dict(), indent=2, sort_keys=True))
        return
    if len(matches) > 1:
        raise click.ClickException(
            f"{job_id!r} matches {len(matches)} jobs — use a longer prefix."
        )

    job = matches[0]
    cached = state.cached_screen(
        job.id, content_hash(job), settings.llm.screen_version,
    )
    if cached is None:
        raise click.ClickException(
            "no cached screening result for this job yet — run `jobradar run --dry-run` "
            "first, or `jobradar deep <id>` to screen and analyze it now."
        )

    scored = score_job(job, ScreenResult.from_dict(cached), settings)
    click.echo("")
    click.secho(f"{job.company} — {job.title}", bold=True)
    click.echo(f"  {job.location_summary}{' (remote)' if job.is_remote else ''}")
    click.echo(f"  {job.comp_text or 'comp n/a'} · {age_label(job, scored.stale_after_days)}")
    click.echo(f"  {job.apply_url or job.url}")
    click.echo(f"  id {job.id} · source {job.source}"
               + (f" · also on {', '.join(str(r.source) for r in job.also_seen_in)}"
                  if job.also_seen_in else ""))

    click.echo("")
    click.secho(f"SCORE {scored.score}/100", bold=True)
    click.echo(f"  {'dimension':<20}{'raw':>6}{'weight':>8}{'points':>8}")
    click.echo("  " + "-" * 42)
    for name, raw, weight, points in scored.breakdown_rows():
        if not weight:
            continue
        note = ""
        if name == "timing":
            note = "  (code)"
        elif name == "domain_interest" and scored.bonuses_applied:
            note = f"  (+{sum(scored.bonuses_applied.values()):.1f} interest bonus)"
        click.echo(
            f"  {name.replace('_', ' '):<20}{raw:>6.1f}{weight:>8.0f}{points:>8.1f}{note}"
        )
    if scored.freshness_penalty:
        click.secho(
            f"  {'staleness penalty':<20}{'':>6}{'':>8}{-scored.freshness_penalty:>8.1f}",
            fg="yellow",
        )
    click.echo("  " + "-" * 42)
    click.echo(f"  {'TOTAL':<20}{'':>6}{'':>8}{scored.weighted_total:>8.1f}")

    if scored.skills_capped:
        click.secho(
            "\n  skills_experience was capped: this job has no description, so the "
            "model scored skills from the title alone.", fg="yellow",
        )

    click.echo("")
    click.echo(f"timing: {scored.timing.reason}" if scored.timing else "")
    click.echo(f"resume: {scored.screen.recommended_resume}")
    click.echo(f"screen: {scored.screen.one_line}")
    if scored.screen.flags:
        click.echo(f"flags:  {', '.join(scored.screen.flags)}")
    if scored.disqualified:
        click.secho(f"DISQUALIFIED: {scored.screen.disqualify_reason}", fg="red")

    if record is not None:
        click.echo("")
        click.echo(f"state:  status={record.status}"
                   f" first_seen={record.first_seen_at.date()}"
                   + (f" emailed={record.emailed_at.date()}" if record.emailed_at else ""))


@main.command("state")
def state_cmd() -> None:
    """Summarize data/state.json."""
    state = State.load(STATE_PATH)
    if not state.jobs:
        click.echo("State is empty. Run `jobradar run --no-llm --dry-run --persist` to populate.")
        return
    click.echo(f"{len(state.jobs)} job(s) in state ({STATE_PATH})")
    for status, count in state.counts_by_status().items():
        click.echo(f"  {status:<10} {count:>5}")
    click.echo(f"\nEligible (not yet emailed): {len(state.jobs) - len(state.emailed_ids)}")
    if state.monthly_spend:
        click.echo("\nEstimated spend by month:")
        for month, amount in sorted(state.monthly_spend.items()):
            click.echo(f"  {month}  ${amount:,.2f}")


@main.command()
def budget() -> None:
    """Show today's JSearch request plan and the monthly allowance.

    The free tier is 200 requests/month, so this is the number that matters. This command
    only reports the plan — it makes no requests itself.
    """
    settings = load_settings()
    companies = load_companies()
    state = State.load(STATE_PATH)
    js = settings.jsearch

    employer_pool = [c.name for c in companies if not c.uses_public_board]
    rotated_generic = rotate_generic_queries(
        js.queries, state, js.generic_queries_per_run
    )
    rotated_employers = state.employer_rotation(employer_pool, js.employer_queries_per_run)

    plan = JSearchBudget(js, state).plan(rotated_generic, rotated_employers)

    click.echo("JSEARCH BUDGET")
    click.echo(f"  monthly cap............. {js.max_requests_per_month}  (free tier is 200)")
    click.echo(f"  used this month......... {plan.monthly_used}")
    click.echo(f"  remaining this month.... {plan.monthly_remaining}")
    click.echo(f"  per-run cap............. {js.max_requests_per_run}"
               f"  ({js.max_requests_per_run * 31} worst-case over 31 days)")
    click.echo("")

    if plan.is_exhausted:
        click.secho(f"  STOPPED: {plan.exhausted_reason}", fg="red")
        return

    click.echo("TODAY'S PLAN")
    click.echo(f"  generic queries ({len(plan.generic_queries)})")
    for q in plan.generic_queries:
        click.echo(f"    · {q}")
    click.echo(f"  employer queries ({len(plan.employer_companies)}) "
               f"— least recently queried of {len(employer_pool)} `ats: other` companies")
    for name in plan.employer_companies:
        last = state.employer_last_queried.get(name)
        when = last.strftime("%Y-%m-%d") if last else "never"
        click.echo(f"    · {name}  (last queried: {when})")
    click.echo(f"  enrichment reserved..... {plan.enrichment_reserved}"
               f"  (description lookups for title-only jobs)")
    click.echo(f"  total this run.......... {plan.total_planned} / {plan.run_cap}")

    if employer_pool:
        # Use what the plan ACTUALLY allocated, not the configured ceiling — the
        # enrichment reserve and the monthly cap can both squeeze it.
        per_run = len(plan.employer_companies)
        click.echo("")
        if per_run:
            click.echo(
                f"  Rotation: {per_run}/run of {len(employer_pool)} companies "
                f"→ each comes up about every {len(employer_pool) / per_run:.0f} days."
            )
            if per_run < js.employer_queries_per_run:
                click.secho(
                    f"  Note: employer_queries_per_run is {js.employer_queries_per_run} but "
                    f"only {per_run} fit after the enrichment reserve and generic queries.",
                    fg="yellow",
                )
        else:
            click.secho(
                "  No employer queries fit in this run's budget — raise "
                "max_requests_per_run or lower generic_queries_per_run.",
                fg="yellow",
            )
        lag = state.employer_rotation_lag_days(employer_pool)
        if lag is not None:
            click.echo(f"  Slowest company last queried {lag:.0f} days ago.")
        else:
            click.echo("  Some companies have never been queried yet.")


@main.command("backlog-report")
@click.option(
    "--mark-shown", is_flag=True,
    help="Mark every rendered entry `shown`, so it won't repeat in the daily digest.",
)
@click.option("--min-score", default=None, type=float, help="Override the score floor.")
@click.option(
    "--out", "out_path", default="output/backlog.html", show_default=True,
    help="Where to write the HTML.",
)
@click.option("--quiet", is_flag=True, help="Hide per-board progress.")
def backlog_report(
    mark_shown: bool, min_score: float | None, out_path: str, quiet: bool
) -> None:
    """Render every cached-screened, unseen job above the score floor to one HTML page.

    Zero LLM calls: every score comes from the cached stage-1 results. Use this to work
    through a backlog in one sitting instead of waiting for the daily digest to trickle
    it out three at a time.
    """
    settings = load_settings()
    companies = load_companies()
    boards = load_boards(BOARDS_PATH)
    state = State.load(STATE_PATH)

    if not state.screen_cache:
        raise click.ClickException(
            "the screen cache is empty, so there is no backlog to render. Run "
            "`jobradar run --dry-run` once to screen today's jobs, then try again."
        )

    click.echo(f"fetching jobs (screen cache has {len(state.screen_cache)} entries)…")
    result = run_pipeline(settings, companies, boards, state, progress=not quiet)

    backlog = build_backlog(
        result.jobs, settings=settings, state=state, min_score=min_score,
    )
    click.echo(backlog.summary())

    html = render_backlog(
        settings=settings,
        entries=backlog.entries,
        cache_size=backlog.cache_size,
        skipped_low=backlog.skipped_low,
        skipped_seen=backlog.skipped_seen,
        skipped_old=backlog.skipped_old,
        marked_shown=mark_shown,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    click.echo(f"\nWrote {out}  ({len(html):,} bytes)")

    if backlog.entries:
        click.echo("")
        for item in backlog.entries:
            ng = " [new grad]" if item.is_new_grad else ""
            click.echo(
                f"  {item.score:>3}  {item.job.company[:22]:<22} "
                f"{item.job.title[:46]:<46}{ng}"
            )

    if mark_shown and backlog.entries:
        state.mark_shown(
            [item.job for item in backlog.entries],
            scores={item.job.id: item.weighted_total for item in backlog.entries},
        )
        state.save()
        click.secho(
            f"\nMarked {len(backlog.entries)} job(s) `shown` — they won't repeat in the "
            f"daily digest. Use `jobradar mark <id> new` to bring one back.",
            fg="yellow",
        )
    elif backlog.entries:
        click.echo(
            "\nNot marked shown (no --mark-shown), so these will still appear in the "
            "daily digest."
        )

    click.echo(f"\nOpen it with:  open {out}")


@main.command("send-test")
@click.option("--to", "to_addr", default=None, help="Override the recipient.")
def send_test(to_addr: str | None) -> None:
    """Send a test email, to prove Gmail SMTP works before a real run."""
    settings = load_settings()
    address = env("GMAIL_ADDRESS")
    click.echo(f"from........ {address or '(GMAIL_ADDRESS not set)'}")
    click.echo(f"to.......... {to_addr or settings.email.to}")
    click.echo(f"password.... {'set' if env('GMAIL_APP_PASSWORD') else 'NOT SET'}")
    click.echo("")
    try:
        sent = send_test_email(settings, to=to_addr)
    except MailerError as exc:
        click.secho(f"SEND FAILED\n\n{exc}", fg="red")
        raise SystemExit(1) from exc
    click.secho("Sent.", fg="green", bold=True)
    click.echo(f"  to.......... {sent.to}")
    click.echo(f"  subject..... {sent.subject}")
    click.echo(f"  size........ {sent.bytes_sent:,} bytes")
    click.echo("\nCheck your inbox (and spam, for a first send from a new sender).")


@main.command("deep")
@click.argument("job_id")
@click.option("--json", "as_json", is_flag=True, help="Emit the raw analysis JSON.")
@_json_aware
def deep_cmd(job_id: str, as_json: bool) -> None:
    """Deep-analyze one job on demand, by id or unique prefix.

    The daily run ships with `top_n_deep: 0` because deep analysis is the cost driver, so
    the email is a finder. This is how you get the full treatment for one entry that looks
    worth it, without turning it on for every job in every run.
    """
    settings = load_settings()
    companies = load_companies()
    boards = load_boards(BOARDS_PATH)
    profile = load_profile()
    state = State.load(STATE_PATH)

    backend = get_backend(settings)
    try:
        backend.preflight()
    except BackendUnavailable as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1) from exc

    click.echo("fetching jobs…")
    result = run_pipeline(settings, companies, boards, state, progress=False)
    matches = [j for j in result.jobs if j.id == job_id or j.id.startswith(job_id)]
    if not matches:
        raise click.ClickException(
            f"no job in today's results matches {job_id!r}. Run "
            f"`jobradar run --no-llm --dry-run` to see the current ids."
        )
    if len(matches) > 1:
        raise click.ClickException(
            f"{job_id!r} matches {len(matches)} jobs — use a longer prefix."
        )
    job = matches[0]
    click.echo(f"\n{job.company} — {job.title}")
    click.echo(f"{job.location_summary}")

    # Deep analysis needs a stage-1 result to build on, so screen this one job first.
    screen_run = screen_jobs(
        [job], settings=settings, profile=profile,
        prompt_template=load_prompt("screen"), backend=backend, state=state,
    )
    screened = screen_run.results.get(job.id)
    if screened is None:
        state.save()
        raise click.ClickException(
            f"screening failed for this job: {screen_run.stopped_early or 'no result'}"
        )

    scored = score_job(job, screened, settings)
    click.echo(f"score {scored.score}/100"
               + (" · DISQUALIFIED: " + str(screened.disqualify_reason)
                  if screened.disqualified else ""))

    deep_run = analyze_jobs(
        [scored], settings=settings, profile=profile,
        prompt_template=load_prompt("deep"), backend=backend, state=state,
        calls_already_made=screen_run.calls_made, progress=True,
    )
    state.save()

    analysis = deep_run.results.get(job.id)
    if analysis is None:
        raise click.ClickException(
            f"deep analysis failed: {deep_run.stopped_early or 'no result'}"
        )

    warnings = deep_run.truth_warnings.get(job.id, [])
    if as_json:
        from dataclasses import asdict

        _emit_payload(json.dumps(asdict(analysis), indent=2, default=str))
    else:
        _print_deep(job, scored, analysis, warnings)

    out = OUTPUT_DIR / "deep" / f"{job.id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_format_deep_markdown(job, scored, analysis, warnings))
    click.echo(f"\nSaved {out}")

    click.echo("")
    click.echo(screen_run.usage_line())
    click.echo(deep_run.usage_line())
    if deep_run.budget:
        click.echo(deep_run.budget.footer_line())


def _format_deep_markdown(job, scored, a, warnings: list[str]) -> str:
    """The concise on-demand analysis, as Markdown.

    Deliberately short: a resume pick in one sentence, at most two bullet tweaks, at most
    three red flags, and a one-line cover-letter verdict. The long-form version was a
    page of prose per job, which is not what gets read before an application.
    """
    lines = [
        f"# {job.company} — {job.title}",
        "",
        f"**Score** {scored.score}/100 · "
        f"**{job.location_summary}** · {job.comp_text or 'comp n/a'}",
        f"[Apply]({job.apply_url or job.url}) · `{job.id}`",
        "",
        f"**Resume: {a.resume}** — {a.resume_reason}",
        "",
    ]

    if a.bullet_tweaks:
        lines.append("## Bullet tweaks")
        for t in a.bullet_tweaks[:2]:
            lines += [
                f"**{t.section}**",
                "",
                f"- from: {t.original}",
                f"- to:   {t.tweaked}",
                f"- why:  {t.why}",
                "",
            ]
    else:
        lines += ["## Bullet tweaks", "", "None needed.", ""]

    red_flags = (a.fit.get("red_flags") or [])[:3]
    if red_flags:
        lines.append("## Red flags")
        lines += [f"- {f}" for f in red_flags]
        lines.append("")

    verdict = a.cover_letter.get("verdict", "?")
    lines += [
        f"**Cover letter: {verdict}** — {a.cover_letter.get('reason', '')}",
        "",
    ]
    if a.gotchas:
        lines.append("## Before you apply")
        lines += [f"- {g}" for g in a.gotchas[:3]]
        lines.append("")
    if a.notes:
        lines += [a.notes, ""]
    for w in warnings:
        lines += [f"> **Truth check:** {w}", ""]
    return "\n".join(lines)


def _print_deep(job, scored, a, warnings: list[str]) -> None:
    click.echo("")
    click.secho(f"{job.company} — {job.title}", bold=True)
    click.echo(
        f"  {scored.score}/100 · {job.location_summary} · "
        f"{job.comp_text or 'comp n/a'}"
    )
    click.echo("")
    click.secho(f"Resume: {a.resume}", bold=True)
    click.echo(f"  {a.resume_reason}")

    click.echo("")
    if a.bullet_tweaks:
        click.secho(f"Bullet tweaks ({len(a.bullet_tweaks[:2])})", bold=True)
        for t in a.bullet_tweaks[:2]:
            click.echo(f"  [{t.section}]")
            click.echo(f"    from: {t.original}")
            click.secho(f"    to:   {t.tweaked}", fg="green")
            click.echo(f"    why:  {t.why}")
    else:
        click.secho("Bullet tweaks", bold=True)
        click.echo("  None needed.")

    red_flags = (a.fit.get("red_flags") or [])[:3]
    if red_flags:
        click.echo("")
        click.secho("Red flags", bold=True)
        for f in red_flags:
            click.secho(f"  · {f}", fg="yellow")

    click.echo("")
    click.secho(
        f"Cover letter: {a.cover_letter.get('verdict', '?')}", bold=True,
    )
    click.echo(f"  {a.cover_letter.get('reason', '')}")

    if a.gotchas:
        click.echo("")
        click.secho("Before you apply", bold=True)
        for g in a.gotchas[:3]:
            click.echo(f"  · {g}")

    for w in warnings:
        click.echo("")
        click.secho(f"TRUTH CHECK: {w}", fg="red")


@main.command("llm-check")
@click.option("--jobs", "n_jobs", default=10, help="How many jobs to screen (one batch).")
@click.option(
    "--backend", "backend_name", default=None,
    help="Override llm.backend for this run. Only 'claude_cli' is implemented.",
)
@click.option("--dry-run", is_flag=True, help="Show the command and prompt; call nothing.")
@click.option("--show-prompt", is_flag=True, help="Print the full system prompt.")
@click.option(
    "--save", "save_path", default=None,
    help="Write the jobs + screen results to a JSON file for later inspection.",
)
def llm_check(
    n_jobs: int, backend_name: str | None, dry_run: bool, show_prompt: bool,
    save_path: str | None,
) -> None:
    """Screen ONE small batch of jobs and report the usage.

    The intended first live test: it makes a single LLM call, so you can see real usage
    numbers before committing to a full day's run.
    """
    settings = load_settings()
    companies = load_companies()
    boards = load_boards(BOARDS_PATH)
    profile = load_profile()
    state = State.load(STATE_PATH)

    backend = get_backend(settings, name=backend_name)
    click.echo(f"backend........ {backend.describe()}")

    # The guard that matters: a stray API key would silently move this to API billing.
    try:
        backend.preflight()
    except BackendUnavailable as exc:
        click.secho("\nBACKEND UNAVAILABLE\n", fg="red", bold=True)
        click.echo(str(exc))
        raise SystemExit(1) from exc
    click.secho("preflight...... ok", fg="green")

    usage = settings.llm.usage
    click.echo(f"month so far... {state.llm_calls_this_month()} call(s), "
               f"${state.llm_estimated_usd_this_month():.4f} estimated, "
               f"{state.llm_tokens_this_month():,} tokens")
    click.echo(f"caps........... {usage.max_calls_per_run}/run, "
               f"{usage.max_calls_per_month}/month, batch size {usage.screen_batch_size}")

    if not boards:
        raise click.ClickException("data/boards.json is missing — run `jobradar discover`.")

    click.echo("\nfetching jobs to screen…")
    result = run_pipeline(
        settings, companies, boards, state, progress=False, sources={"boards"},
    )
    jobs = result.jobs[:n_jobs]
    if not jobs:
        raise click.ClickException("no jobs passed the filters, so there is nothing to screen.")

    click.echo(f"screening {len(jobs)} job(s) in ONE call:")
    for job in jobs:
        click.echo(f"  · {job.company} — {job.title[:58]}")

    system_prompt = build_system_prompt(profile, load_prompt("screen"), settings)
    user_prompt = build_batch_prompt(jobs)
    schema = screen_schema(max(len(jobs), usage.screen_batch_size), profile.keys)

    click.echo("")
    click.echo(f"system prompt.. {len(system_prompt):,} chars (identical on every call, "
               f"so the prefix is cacheable)")
    click.echo(f"batch prompt... {len(user_prompt):,} chars for {len(jobs)} job(s)")
    if show_prompt:
        click.echo("\n--- SYSTEM PROMPT ---")
        click.echo(system_prompt)
        click.echo("--- END ---\n")

    if dry_run:
        if hasattr(backend, "build_args"):
            from pathlib import Path as _P
            args = backend.build_args(
                system_prompt_file=_P("<tmp>/system.txt"), schema_file=None,
                model=settings.models.screen, max_budget_usd=None,
            )
            click.echo("\nwould run (schema passed via --json-schema, batch via stdin):")
            click.echo("  " + " ".join(
                a if a else '""' for a in args
            ))
        click.echo("\nDry run: nothing called.")
        return

    click.echo("\ncalling…")
    try:
        llm_result = backend.complete(
            system_prompt=system_prompt, user_prompt=user_prompt,
            schema=schema, model=settings.models.screen,
        )
    except BackendUnavailable as exc:
        click.secho(f"\nBACKEND UNAVAILABLE: {exc}", fg="red")
        raise SystemExit(1) from exc
    except LLMError as exc:
        state.record_llm_call()
        state.save()
        click.secho(f"\nCALL FAILED: {exc}", fg="red")
        click.echo("(counted as one call against usage — it may still have been consumed.)")
        raise SystemExit(1) from exc

    state.record_llm_call(
        estimated_usd=llm_result.cost_usd, tokens=llm_result.total_tokens
    )
    state.save()

    click.secho("\nCALL SUCCEEDED", fg="green", bold=True)
    click.echo(f"  model................ {llm_result.model}")
    click.echo(f"  turns................ {llm_result.num_turns}")
    click.echo(f"  wall time............ {llm_result.duration_ms / 1000:.1f}s")
    click.echo(f"  input tokens......... {llm_result.input_tokens:,}")
    click.echo(f"  output tokens........ {llm_result.output_tokens:,}")
    click.echo(f"  cache read........... {llm_result.cache_read_tokens:,}")
    click.echo(f"  cache written........ {llm_result.cache_creation_tokens:,}")
    click.echo(f"  total tokens......... {llm_result.total_tokens:,}")
    billed = "REAL, billed" if llm_result.cost_is_billed else "estimate only, NOT billed"
    click.echo(f"  total_cost_usd....... ${llm_result.cost_usd:.4f}  ({billed})")

    if not llm_result.has_structured_output:
        click.secho(
            "\nNo structured_output field — the model returned nothing schema-valid.",
            fg="yellow",
        )
        click.echo(f"text result: {llm_result.text[:600]}")
        raise SystemExit(1)

    parsed = _parse_batch(llm_result, jobs)
    click.echo(f"\n  parsed............... {len(parsed)}/{len(jobs)} job(s)")
    missing = [j for j in jobs if j.id not in parsed]
    if missing:
        click.secho(f"  MISSING results for {len(missing)} job(s):", fg="yellow")
        for job in missing:
            click.echo(f"    · {job.company} — {job.title[:50]}")

    click.echo("\nSCREENING RESULTS")
    for job in jobs:
        sr = parsed.get(job.id)
        if sr is None:
            continue
        if sr.disqualified:
            click.echo(f"  ✗ {job.company} — {job.title[:46]}")
            click.echo(f"      disqualified: {sr.disqualify_reason}")
        else:
            total = sum(sr.scores.values())
            click.echo(f"  · {job.company} — {job.title[:46]}")
            click.echo(f"      raw score sum {total}/70 · resume: {sr.recommended_resume}"
                       f"{' · flags: ' + ','.join(sr.flags) if sr.flags else ''}")
        click.echo(f"      {sr.one_line}")

    if save_path:
        from dataclasses import asdict

        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "jobs": [json.loads(j.model_dump_json()) for j in jobs],
            "screens": {k: asdict(v) for k, v in parsed.items()},
            "usage": {
                "model": llm_result.model,
                "input_tokens": llm_result.input_tokens,
                "output_tokens": llm_result.output_tokens,
                "cache_read_tokens": llm_result.cache_read_tokens,
                "cache_creation_tokens": llm_result.cache_creation_tokens,
                "total_cost_usd": llm_result.cost_usd,
                "duration_ms": llm_result.duration_ms,
                "num_turns": llm_result.num_turns,
            },
        }, indent=1, default=str) + "\n")
        click.echo(f"\nSaved jobs + results to {out}")

    click.echo("")
    click.echo(f"month now...... {state.llm_calls_this_month()} call(s), "
               f"${state.llm_estimated_usd_this_month():.4f} estimated, "
               f"{state.llm_tokens_this_month():,} tokens")
    per_batch = usage.screen_batch_size
    click.echo(
        f"\nExtrapolation: at {per_batch} jobs/call, 150 screened jobs = "
        f"{-(-150 // per_batch)} call(s)/run."
    )


@main.command("jsearch-check")
@click.option("--query", default="new grad software engineer", help="Query to test with.")
@click.option("--raw", is_flag=True, help="Print the raw response envelope.")
@click.option(
    "--save-fixture", is_flag=True,
    help="Save the response to tests/fixtures/jsearch/ as a real recorded fixture.",
)
def jsearch_check(query: str, raw: bool, save_fixture: bool) -> None:
    """Verify the JSearch contract with exactly ONE request.

    The base URL, auth header and response envelope in settings.yaml could not be
    confirmed from public docs (OpenWeb Ninja's reference is behind a login and the
    RapidAPI page renders client-side), so this spends one of your 180 monthly requests to
    confirm them and tells you precisely what to fix if they're wrong.
    """
    settings = load_settings()
    state = State.load(STATE_PATH)
    js = settings.jsearch

    api_key = env("JSEARCH_API_KEY")
    if not api_key:
        raise click.ClickException(
            "JSEARCH_API_KEY is not set. Add it to .env (see .env.example)."
        )

    provider = js.providers.get(js.provider)
    if provider is None:
        raise click.ClickException(
            f"jsearch.provider is {js.provider!r} but settings.yaml defines only "
            f"{sorted(js.providers)}"
        )

    remaining = state.jsearch_remaining_this_month(js.max_requests_per_month)
    if remaining <= 0:
        raise click.ClickException(
            f"monthly JSearch cap reached ({js.max_requests_per_month}). "
            f"It resets at the start of next month."
        )

    url = f"{provider.base_url.rstrip('/')}/{provider.search_path.lstrip('/')}"
    click.echo(f"provider....... {js.provider}")
    click.echo(f"URL............ {url}")
    click.echo(f"auth header.... {provider.auth_header}: <your key>")
    for k, v in (provider.extra_headers or {}).items():
        click.echo(f"               {k}: {v}")
    click.echo(f"query.......... {query!r}")
    click.echo(f"budget......... 1 request; {remaining} left this month")
    click.echo("")

    headers = {provider.auth_header: api_key}
    headers.update(provider.extra_headers or {})
    params = {"query": query, "date_posted": js.date_posted, "country": js.country,
              "num_pages": 1}

    client = HttpClient()
    try:
        # Charge before sending: a failed request still counts against the quota.
        state.add_jsearch_requests(1)
        state.save()
        payload = client.get_json(url, params=params, headers=headers)
    except Exception as exc:
        click.secho(f"REQUEST FAILED: {type(exc).__name__}: {exc}", fg="red")
        click.echo("")
        click.echo("Most likely causes, in order:")
        click.echo("  1. base_url is wrong — check it in your provider dashboard")
        click.echo(f"  2. auth_header should be something other than "
                   f"{provider.auth_header!r}")
        click.echo(f"  3. search_path should be something other than "
                   f"{provider.search_path!r}")
        click.echo("Fix it under jsearch.providers in config/settings.yaml, then re-run.")
        click.echo("(The request was still counted against your monthly quota.)")
        raise SystemExit(1) from exc
    finally:
        client.close()

    click.secho("Request succeeded.", fg="green")

    if raw:
        click.echo("")
        click.echo(json.dumps(payload, indent=2)[:4000])

    if isinstance(payload, dict):
        click.echo(f"top-level keys: {sorted(payload.keys())}")

    try:
        jobs_raw, path = find_jobs_array(payload)
    except JSearchContractError as exc:
        click.secho(f"\nENVELOPE MISMATCH: {exc}", fg="red")
        raise SystemExit(1) from exc

    click.echo(f"jobs array at.. {path}  ({len(jobs_raw)} job(s))")
    parsed = JSearchSource.parse(payload, jobs_path=provider.jobs_path or None)
    click.echo(f"parsed ok...... {len(parsed)} job(s)")

    if jobs_raw:
        click.echo("")
        click.echo("first job's field names:")
        click.echo("  " + ", ".join(sorted(jobs_raw[0].keys())))

    if parsed:
        job = parsed[0]
        click.echo("")
        click.echo("first parsed job:")
        click.echo(f"  {job.company} — {job.title}")
        click.echo(f"  {job.location_raw or 'location unknown'}")
        click.echo(f"  posted_at={job.posted_at} (from {job.posted_at_source}), "
                   f"trust={job.date_trust}")
        click.echo(f"  comp={job.comp_text or 'not listed'}")
        click.echo(f"  description chars={len(job.description_text)}")
        missing = [
            name for name, ok in [
                ("posted_at", job.posted_at is not None),
                ("description", not job.description_missing),
                ("apply_url", bool(job.apply_url)),
            ] if not ok
        ]
        if missing:
            click.secho(f"  note: no {', '.join(missing)} on this record", fg="yellow")

    if save_fixture:
        out = (
            PROJECT_ROOT / "tests" / "fixtures" / "jsearch" / f"recorded_{js.provider}.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=1) + "\n")
        click.echo(f"\nSaved real response to {out}")
        click.secho(
            "Review it for anything personal before committing, then point the JSearch "
            "tests at it instead of the doc-derived fixtures.",
            fg="yellow",
        )

    if path == "data" and provider.jobs_path == "":
        click.echo("")
        click.echo('Confirmed. Set verified: true (and optionally jobs_path: "data") '
                   f'under jsearch.providers.{js.provider} in config/settings.yaml.')
    else:
        click.echo("")
        click.echo(f'Set jobs_path: "{path}" and verified: true under '
                   f'jsearch.providers.{js.provider} in config/settings.yaml.')


@main.command()
@click.argument("job_id")
@click.argument(
    "status",
    type=click.Choice([Status.APPLIED, Status.SKIPPED, Status.NEW, Status.SHOWN]),
)
def mark(job_id: str, status: str) -> None:
    """Mark a job applied, skipped, shown, or new.

    `new` is the un-suppress: a job that was emailed or shown as a worth-a-look one-liner
    is hidden from later digests, and marking it `new` puts it back in circulation.
    """
    state = State.load(STATE_PATH)
    previous = state.find(job_id)
    was = previous.status if previous else None
    record = state.mark(job_id, status)
    if record is None:
        raise click.ClickException(f"no job in state matching {job_id!r}")
    state.save()
    click.echo(f"{record.company} — {record.title}: {was} → {status}")
    if status == Status.NEW:
        click.echo("It is eligible for the next digest again.")


if __name__ == "__main__":
    sys.exit(main())
