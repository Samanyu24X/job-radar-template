"""Everything about posting dates lives here (DESIGN.md §1).

This module is deliberately the *only* place that reasons about how old a job is, which
date to believe, and how that is worded. The digest renders ages with `humanize_age`, and
scoring/sorting use `recency_sort_key` and `staleness_penalty`, so the email can never
claim a job is fresh while the scoring treats it as stale.

The rule that motivates all of it: a job reposted today on an aggregator looks brand new
even if it has been open a month, so an aggregator's date must never override a company
board's real one.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .models import EXACT_DATE_SOURCES, DateTrust, Job, Source, SourceRef

#: Sort rank for date trust — lower is better, so `exact` wins a tie.
_TRUST_RANK = {DateTrust.EXACT: 0, DateTrust.FUZZY: 1, DateTrust.UNKNOWN: 2}


def trust_for(source: Source | str, date_trust_config: dict[str, str] | None = None) -> DateTrust:
    """How much to believe this source's dates.

    Reads `freshness.date_trust` from settings when given, falling back to the built-in
    knowledge that the three ATS boards are exact and the aggregators are not.
    """
    key = str(source)
    if date_trust_config and key in date_trust_config:
        try:
            return DateTrust(date_trust_config[key])
        except ValueError:
            pass
    return DateTrust.EXACT if key in {str(s) for s in EXACT_DATE_SOURCES} else DateTrust.FUZZY


def age_days(job: Job, now: datetime | None = None) -> float:
    """Age in days from the posting date, or from first-seen when there is no posting date."""
    now = now or datetime.now(timezone.utc)
    delta = now - job.effective_date
    return max(0.0, delta.total_seconds() / 86400.0)


def is_stale(job: Job, stale_after_days: int, now: datetime | None = None) -> bool:
    """Older than the staleness threshold.

    Stale jobs are still shown — they are new *to the user* — but they are demoted and
    barred from the deep-analysis slots (DESIGN.md §1).
    """
    return age_days(job, now) > stale_after_days


def staleness_penalty(job: Job, stale_after_days: int, penalty: float,
                      now: datetime | None = None) -> float:
    """Points to subtract from the weighted total. Applied in code, never asked of the model."""
    return penalty if is_stale(job, stale_after_days, now) else 0.0


def freshness_tier(job: Job, stale_after_days: int, now: datetime | None = None) -> int:
    """0 = fresh, 1 = stale. The first key when sorting, so a tight screening budget
    is spent on fresh jobs before old ones."""
    return 1 if is_stale(job, stale_after_days, now) else 0


def recency_sort_key(job: Job, now: datetime | None = None) -> tuple[float, int]:
    """Tie-break key: newer first, then exact dates ahead of fuzzy ones.

    Use as the trailing element of a sort key; equal-scoring jobs then order by recency,
    and a job whose date we actually trust wins over one we don't.
    """
    return (age_days(job, now), _TRUST_RANK[job.date_trust])


def pick_canonical(primary: Job, duplicate: Job) -> tuple[Job, Job]:
    """Decide which of two records for the same job to keep.

    Returns `(canonical, merged_away)`. An exact date always beats a fuzzy or unknown one,
    regardless of which looks newer — that is the whole point of §3.1. Failing that, prefer
    the record that actually has a description, then the earlier posting date (an
    aggregator's "new" repost is usually the later one, and we would rather understate
    freshness than overstate it).
    """
    a_rank = _TRUST_RANK[primary.date_trust]
    b_rank = _TRUST_RANK[duplicate.date_trust]
    if a_rank != b_rank:
        return (primary, duplicate) if a_rank < b_rank else (duplicate, primary)

    a_has_desc = not primary.description_missing
    b_has_desc = not duplicate.description_missing
    if a_has_desc != b_has_desc:
        return (primary, duplicate) if a_has_desc else (duplicate, primary)

    if primary.posted_at and duplicate.posted_at and primary.posted_at != duplicate.posted_at:
        return (
            (primary, duplicate) if primary.posted_at < duplicate.posted_at
            else (duplicate, primary)
        )
    return (primary, duplicate)


def merge_duplicate(primary: Job, duplicate: Job) -> Job:
    """Merge two records of the same job into one canonical `Job`.

    The canonical record keeps its own date, url and description; the other sighting is
    recorded in `also_seen_in` so the digest can say where else it showed up. A fuzzy date
    is never written onto an exact one.
    """
    canonical, other = pick_canonical(primary, duplicate)
    canonical = canonical.model_copy(deep=True)

    # A description from the merged-away record is still better than none.
    if canonical.description_missing and not other.description_missing:
        canonical.description_text = other.description_text

    # Fill genuinely-missing scalar fields from the other sighting, but never dates.
    if canonical.comp_text is None and other.comp_text is not None:
        canonical.comp_text = other.comp_text
        canonical.comp_min = canonical.comp_min or other.comp_min
        canonical.comp_max = canonical.comp_max or other.comp_max
    if not canonical.company_tags and other.company_tags:
        canonical.company_tags = list(other.company_tags)
    if canonical.req_id is None and other.req_id is not None:
        canonical.req_id = other.req_id

    # Union the locations: the same role posted in several cities is one job with
    # several locations, not several jobs (see models.make_fingerprint).
    merged_locations = list(canonical.locations)
    for loc in other.locations:
        if loc not in merged_locations:
            merged_locations.append(loc)
    if merged_locations != canonical.locations:
        canonical.locations = merged_locations
        canonical.location_raw = " | ".join(merged_locations)
    # Remote anywhere means remote; US anywhere means US.
    canonical.is_remote = canonical.is_remote or other.is_remote
    if canonical.is_us is not True and other.is_us is True:
        canonical.is_us = True

    # Earliest first_seen_at wins: we have known about this job since then.
    canonical.first_seen_at = min(canonical.first_seen_at, other.first_seen_at)

    seen_sources = {ref.source for ref in canonical.also_seen_in} | {canonical.source}
    if other.source not in seen_sources:
        canonical.also_seen_in.append(
            SourceRef(
                source=other.source,
                url=other.url,
                posted_at=other.posted_at,
                date_trust=other.date_trust,
            )
        )
    for ref in other.also_seen_in:
        if ref.source not in seen_sources and ref.source != canonical.source:
            canonical.also_seen_in.append(ref)
            seen_sources.add(ref.source)

    return canonical


def dedupe_by_req_id(
    jobs: list[Job], discarded: dict[Source, int] | None = None
) -> list[Job]:
    """Second dedupe pass: merge reposts of the same requisition at the same company.

    The title fingerprint misses these because the titles differ slightly — Salesforce
    posted one role as "Software Engineering AMTS New Grad" (`JR368047`) and "Software
    Engineer New Grad" (`JR368047-1`), and both reached the digest. Matching on
    `(company, requisition with the repost suffix stripped)` catches them without
    loosening title normalization, which would risk merging genuinely different roles.

    Jobs with no usable requisition ID pass through untouched.
    """
    discarded = discarded if discarded is not None else {}
    by_req: dict[str, Job] = {}
    out: list[Job] = []
    # Index of where each kept job sits in `out`, so a merge updates in place and the
    # original ordering survives.
    position: dict[str, int] = {}

    for job in jobs:
        key = job.req_key
        if key is None:
            out.append(job)
            continue
        existing = by_req.get(key)
        if existing is None:
            by_req[key] = job
            position[key] = len(out)
            out.append(job)
            continue
        merged = merge_duplicate(existing, job)
        loser = job if merged.source_id == existing.source_id else existing
        discarded[loser.source] = discarded.get(loser.source, 0) + 1
        by_req[key] = merged
        out[position[key]] = merged

    return out


def dedupe_with_stats(jobs: list[Job]) -> tuple[list[Job], dict[Source, int]]:
    """Collapse duplicates and report how many records each source lost to a merge.

    Returns `(deduped, discarded_by_source)`. The second value exists because
    `also_seen_in` only records *cross-source* sightings: when a source duplicates a job
    against itself (the same posting listed twice on one board, or under two locations),
    the merge leaves no trace there. Without this, the per-source duplicate counts in the
    attribution table don't add up to the total merged — on a real run, 19 against 513.
    """
    by_fp: dict[str, Job] = {}
    discarded: dict[Source, int] = {}
    for job in jobs:
        existing = by_fp.get(job.fingerprint)
        if existing is None:
            by_fp[job.fingerprint] = job
            continue
        merged = merge_duplicate(existing, job)
        # Whichever record did not become canonical is the one that was discarded.
        loser = job if merged.source_id == existing.source_id else existing
        discarded[loser.source] = discarded.get(loser.source, 0) + 1
        by_fp[job.fingerprint] = merged

    # Then collapse reposts of the same requisition, which the title fingerprint misses.
    return dedupe_by_req_id(list(by_fp.values()), discarded), discarded


def dedupe_by_fingerprint(jobs: list[Job]) -> list[Job]:
    """Collapse cross-source duplicates, preferring exact-dated board records (DESIGN.md §1)."""
    deduped, _ = dedupe_with_stats(jobs)
    return deduped


def humanize_age(job: Job, stale_after_days: int | None = None,
                 now: datetime | None = None) -> str:
    """The posting age as it appears in the digest, on every entry.

    `exact`:   "posted today" / "posted yesterday" / "posted 4 days ago"
    `fuzzy`:   "posted ~4 days ago"  — the tilde is the signal not to trust it
    `unknown`: "first seen 2 days ago"
    """
    days = int(age_days(job, now))

    if job.date_trust is DateTrust.UNKNOWN or job.posted_at is None:
        if days == 0:
            return "first seen today"
        if days == 1:
            return "first seen yesterday"
        return f"first seen {days} days ago"

    approx = "~" if job.date_trust is DateTrust.FUZZY else ""
    if days == 0:
        return f"posted {approx}today" if approx else "posted today"
    if days == 1:
        return f"posted {approx}yesterday" if approx else "posted yesterday"
    return f"posted {approx}{days} days ago"


def age_label(job: Job, stale_after_days: int, now: datetime | None = None) -> str:
    """`humanize_age` plus a visible stale marker, for digest lines."""
    label = humanize_age(job, stale_after_days, now)
    return f"{label} · stale" if is_stale(job, stale_after_days, now) else label
