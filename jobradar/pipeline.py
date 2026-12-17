"""The fetch → dedupe → filter pipeline: everything before the first model call.

`RunResult` carries the jobs, the funnel and any source errors, so the screening, scoring
and digest stages consume it without reaching back into the sources.

The order here is deliberate and is where the cost control lives: list boards cheaply,
dedupe, drop everything that can be dropped without a description, and only then fetch
descriptions for the handful that survive. On Anthropic's board alone that is the difference
between a 9.2 MB download and a few hundred KB.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from .attribution import AttributionReport, build_report
from .budget import JSearchBudget, RunPlan, mark_generic_queries_used, rotate_generic_queries
from .config import Company, Settings, env
from .filters import FilterStats, apply_post_detail, apply_pre_detail, sort_and_cap
from .freshness import dedupe_with_stats
from .models import Job, Source, SourceError, normalize_company
from .recover import RecoveryReport, recover_descriptions
from .sources.ashby import AshbySource
from .sources.base import HttpClient
from .sources.greenhouse import GreenhouseSource
from .sources.jsearch import JSearchSource, employer_query
from .sources.lever import LeverSource
from .sources.simplify import SimplifySource
from .state import State

logger = logging.getLogger(__name__)

_SOURCE_CLASSES = {
    "greenhouse": GreenhouseSource,
    "lever": LeverSource,
    "ashby": AshbySource,
}


@dataclass
class RunResult:
    jobs: list[Job] = field(default_factory=list)
    stats: FilterStats = field(default_factory=FilterStats)
    errors: list[SourceError] = field(default_factory=list)
    boards_used: int = 0
    unverified_boards: list[str] = field(default_factory=list)
    detail_fetches: int = 0
    attribution: AttributionReport | None = None
    jsearch_plan: RunPlan | None = None
    jsearch_requests: int = 0
    recovery: RecoveryReport | None = None


def company_tag_map(companies: list[Company]) -> dict[str, list[str]]:
    """Normalized company name -> tags, so aggregator jobs still get the interest bonus.

    Keyed on `normalize_company` because the feeds write names differently ("Figure AI,
    Inc." vs "Figure"), and an unmatched name would silently cost a robotics or health-tech
    bonus.
    """
    out: dict[str, list[str]] = {}
    for company in companies:
        tags = _tags_for(company)
        if tags:
            out[normalize_company(company.name)] = tags
    return out


def _tags_for(company: Company) -> list[str]:
    """Tags as written in companies.yaml, lowercased.

    Deliberately not validated against a fixed list: a fork can invent its own tag and
    point an interest domain at it from settings.yaml. A tag no domain references simply
    earns no bonus, which is harmless.
    """
    return [str(raw).strip().lower() for raw in company.tags if str(raw).strip()]


def fetch_boards(
    boards: list[dict],
    companies: list[Company],
    client: HttpClient,
    *,
    errors: list[SourceError] | None = None,
    progress: bool = False,
) -> list[Job]:
    """Fetch every resolved board from data/boards.json.

    A dead board is recorded and skipped, never fatal — one company changing ATS should not
    cost the whole morning's digest. The digest footer reports any source that errored.
    """
    errors = errors if errors is not None else []
    by_name = {c.name: c for c in companies}
    jobs: list[Job] = []

    for i, board in enumerate(boards, 1):
        ats = board.get("ats")
        slug = board.get("slug")
        name = board.get("company") or slug or ""
        source_cls = _SOURCE_CLASSES.get(str(ats))
        if not source_cls or not slug:
            continue

        company = by_name.get(name)
        tags = _tags_for(company) if company else []

        if progress:
            print(f"  [{i:>3}/{len(boards)}] {name:<28} ({ats})", flush=True)

        source = source_cls(
            slug, company_name=name or slug, company_tags=tags, client=client
        )
        try:
            # Greenhouse lists without descriptions; the detail pass fills them in later.
            fetched = (
                source.fetch(with_content=False)
                if isinstance(source, GreenhouseSource)
                else source.fetch()
            )
            jobs.extend(fetched)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            errors.append(
                SourceError(
                    source=Source(str(ats)), target=f"{name} ({slug})", error=str(exc)[:200]
                )
            )
            logger.warning("board %s (%s/%s) failed: %s", name, ats, slug, exc)

    return jobs


def hydrate_descriptions(
    jobs: list[Job],
    companies: list[Company],
    client: HttpClient,
    *,
    progress: bool = False,
) -> tuple[list[Job], int]:
    """Fetch full descriptions for the jobs that still lack one.

    Only Greenhouse needs this — Lever and Ashby return descriptions in the list call. Runs
    *after* the cheap filters, so this is a handful of requests rather than one per posting.
    """
    by_name = {c.name: c for c in companies}
    out: list[Job] = []
    count = 0

    for job in jobs:
        if job.source is not Source.GREENHOUSE or not job.description_missing:
            out.append(job)
            continue
        company = by_name.get(job.company)
        source = GreenhouseSource(
            job.board_slug or "",
            company_name=job.company,
            company_tags=_tags_for(company) if company else [],
            client=client,
        )
        if progress:
            print(f"  fetching description: {job.company} — {job.title}", flush=True)
        out.append(source.fetch_detail(job))
        count += 1

    return out, count


def fetch_simplify(
    companies: list[Company],
    client: HttpClient,
    *,
    errors: list[SourceError] | None = None,
    progress: bool = False,
) -> list[Job]:
    """Fetch the SimplifyJobs feed. Free, one request, no auth."""
    errors = errors if errors is not None else []
    if progress:
        print("  fetching SimplifyJobs feed…", flush=True)
    try:
        return SimplifySource(
            company_tags=company_tag_map(companies), client=client
        ).fetch()
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        errors.append(
            SourceError(
                source=Source.SIMPLIFY, target="New-Grad-Positions feed", error=str(exc)[:200]
            )
        )
        logger.warning("simplify feed failed: %s", exc)
        return []


def fetch_jsearch(
    settings: Settings,
    companies: list[Company],
    state: State,
    client: HttpClient,
    *,
    api_key: str | None = None,
    errors: list[SourceError] | None = None,
    progress: bool = False,
    now: datetime | None = None,
) -> tuple[list[Job], RunPlan, int]:
    """Run this run's planned JSearch queries, metering every request.

    Returns `(jobs, plan, requests_made)`. Each request is charged to the budget *before*
    it goes out, so a crash mid-run can't leave the monthly counter understated and
    overspend tomorrow.
    """
    errors = errors if errors is not None else []
    js = settings.jsearch
    budget = JSearchBudget(js, state, now=now)

    employer_pool = [c.name for c in companies if not c.uses_public_board]
    generic = rotate_generic_queries(js.queries, state, js.generic_queries_per_run, now=now)
    employers = state.employer_rotation(employer_pool, js.employer_queries_per_run)
    plan = budget.plan(generic, employers)

    if plan.is_exhausted:
        logger.info("jsearch skipped: %s", plan.exhausted_reason)
        return [], plan, 0

    if not api_key:
        plan.exhausted_reason = "JSEARCH_API_KEY is not set"
        return [], plan, 0

    provider = js.providers.get(js.provider)
    if provider is None:
        plan.exhausted_reason = f"no provider profile named {js.provider!r} in settings.yaml"
        return [], plan, 0

    source = JSearchSource(
        provider, api_key, company_tags=company_tag_map(companies), client=client
    )

    jobs: list[Job] = []
    made = 0
    queries = [(q, None) for q in plan.generic_queries] + [
        (employer_query(name), name) for name in plan.employer_companies
    ]

    for query, company_name in queries:
        if not budget.can_spend(1):
            break
        if progress:
            print(f"  jsearch: {query}", flush=True)
        # Charge first: a failed request still counts against the provider's quota.
        budget.consume(1)
        made += 1
        try:
            jobs.extend(
                source.search(
                    query, date_posted=js.date_posted, country=js.country
                )
            )
        except (httpx.HTTPError, ValueError, KeyError, RuntimeError) as exc:
            errors.append(
                SourceError(source=Source.JSEARCH, target=query, error=str(exc)[:200])
            )
            logger.warning("jsearch query %r failed: %s", query, exc)
        if company_name:
            state.mark_employer_queried([company_name], now)

    mark_generic_queries_used(plan.generic_queries, state, now=now)
    return jobs, plan, made


def run_pipeline(
    settings: Settings,
    companies: list[Company],
    boards: list[dict],
    state: State,
    *,
    client: HttpClient | None = None,
    now: datetime | None = None,
    progress: bool = False,
    sources: set[str] | None = None,
    jsearch_api_key: str | None = None,
) -> RunResult:
    """Fetch, dedupe and filter. No LLM calls, no email, no state writes.

    `sources` limits which sources run (any of "boards", "simplify", "jsearch"); the
    default runs all three. JSearch is skipped automatically when no key is available.
    """
    result = RunResult()
    own_client = client is None
    client = client or HttpClient()
    enabled = sources or {"boards", "simplify", "jsearch"}

    try:
        result.boards_used = len(boards)
        result.unverified_boards = [
            b.get("company", "?") for b in boards
            if b.get("confidence") == "ambiguous" and not b.get("verified_by_user")
        ]

        raw_jobs: list[Job] = []
        if "boards" in enabled:
            raw_jobs += fetch_boards(
                boards, companies, client, errors=result.errors, progress=progress
            )
        if "simplify" in enabled:
            raw_jobs += fetch_simplify(
                companies, client, errors=result.errors, progress=progress
            )
        if "jsearch" in enabled:
            key = jsearch_api_key if jsearch_api_key is not None else env("JSEARCH_API_KEY")
            js_jobs, result.jsearch_plan, result.jsearch_requests = fetch_jsearch(
                settings, companies, state, client,
                api_key=key, errors=result.errors, progress=progress, now=now,
            )
            raw_jobs += js_jobs

        result.stats.fetched = len(raw_jobs)

        # Cross-source dedupe before filtering, so a job present twice is filtered once and
        # keeps the record with the exact date (DESIGN.md §1).
        deduped, discarded_by_source = dedupe_with_stats(raw_jobs)
        merged_away = len(raw_jobs) - len(deduped)
        if merged_away:
            result.stats.dropped["cross_source_duplicate"] = merged_away

        # Carry forward the first_seen_at already on record, so a job known since Monday
        # isn't reported as "first seen today" on Friday.
        deduped = state.sync_first_seen(deduped)

        survivors = apply_pre_detail(
            deduped,
            settings,
            emailed_ids=state.emailed_ids,
            emailed_fingerprints=state.emailed_fingerprints,
            stats=result.stats,
            now=now,
        )

        survivors, result.detail_fetches = hydrate_descriptions(
            survivors, companies, client, progress=progress
        )

        # Many "title-only" aggregator jobs link straight at a Greenhouse, Lever or Ashby
        # board we can already read — 28% of the Simplify feed does. Following the link
        # turns a title-only guess into a real screen for free. Done here, after the
        # cheap filters, so it costs a handful of requests rather than hundreds.
        survivors, result.recovery = recover_descriptions(
            survivors, client, progress=progress
        )
        survivors = apply_post_detail(survivors, settings, stats=result.stats)
        result.jobs = sort_and_cap(survivors, settings, stats=result.stats, now=now)

        # Attribution is measured on the deduped set, before filtering, so it answers
        # "what did this source bring that nobody else had?" rather than "what survived
        # my filters?" — a metered source shouldn't look worthless because of a title rule.
        result.attribution = build_report(
            deduped,
            top_n_jobs=result.jobs[: settings.run.top_n_deep],
            merged_duplicates=merged_away,
            requests_by_source=(
                {Source.JSEARCH: result.jsearch_requests}
                if result.jsearch_requests else {}
            ),
            discarded_by_source=discarded_by_source,
        )
        return result
    finally:
        if own_client:
            client.close()
