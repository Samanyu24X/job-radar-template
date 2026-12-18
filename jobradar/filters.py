"""Code-level filters, run before any LLM call.

Two principles shape everything here.

**Whole-word matching.** Substring matching is wrong in ways that quietly destroy results:
"intern" matches "internal", "ml" matches "html", "lead" matches "mislead", "ai" matches
"chair". Every term match goes through `matches_term`.

**Conservative when unsure.** A filter drop is final and invisible — the job never reaches
the LLM or the digest. So ambiguous cases pass through: an unparseable years-of-experience
line, an unrecognized location, a missing compensation figure. Spending a few cents of
screening on a maybe is better than silently discarding the right job.

Filters are split into two groups so the caller can apply the cheap ones before paying for
description fetches:

  `apply_pre_detail`  — title, location, lookback, already-emailed. Needs no description.
  `apply_post_detail` — required years, comp floor. Needs the description.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from .config import Settings
from .freshness import freshness_tier, recency_sort_key
from .models import FilterOutcome, Job
from .normalize import matches_preferred_location


@lru_cache(maxsize=512)
def _term_pattern(term: str) -> re.Pattern[str]:
    """Whole-word, case-insensitive pattern for a filter term.

    `(?<!\\w)` / `(?!\\w)` rather than `\\b` so terms that start or end with punctuation
    (like "sr.") still anchor correctly.
    """
    escaped = re.escape(term.strip())
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


def matches_term(text: str, term: str) -> bool:
    return bool(text) and bool(_term_pattern(term).search(text))


def matched_terms(text: str, terms: list[str]) -> list[str]:
    return [t for t in terms if matches_term(text, t)]


def matches_any(text: str, terms: list[str]) -> bool:
    return any(matches_term(text, t) for t in terms)


# ------------------------------------------------------------------ years of experience

#: Ranges first, so "3-5 years" reads as a 3-year minimum rather than two separate numbers.
_YEARS_RANGE = re.compile(
    r"(\d{1,2})\s*(?:-|–|—|\bto\b)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE
)
_YEARS_SINGLE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)

#: Phrases that mean the number nearby is NOT a hard requirement for this candidate.
_SOFT_CONTEXT = re.compile(
    r"\b(preferred|nice to have|plus|bonus|ideally|desirable|a plus|or equivalent|"
    r"equivalent experience|up to|less than|fewer than|at most|including internships?|"
    r"internship experience|research experience|academic|coursework|combined)\b",
    re.IGNORECASE,
)
#: Phrases that mean the number IS a requirement.
_HARD_CONTEXT = re.compile(
    r"\b(require[sd]?|must have|minimum|at least|min\.|minimum of|we require|you have|"
    r"you'll have|experience:)\b",
    re.IGNORECASE,
)
#: Degree-equivalence boilerplate: "MS + 2 years" is a *level* statement, not a bar for
#: someone who will hold an MS.
_DEGREE_NEARBY = re.compile(
    r"\b(bs|ba|ms|msc|m\.s\.|b\.s\.|phd|ph\.d\.|bachelor|master|doctorate|degree)\b",
    re.IGNORECASE,
)


def extract_required_years(description: str) -> int | None:
    """The minimum years of experience the posting actually requires, or None if unclear.

    Returns the *smallest* hard requirement found, because postings often list a low bar in
    the requirements and a higher one in a "preferred" block. Returning None (unclear) lets
    the job through to the LLM, following the project's "if unsure, let it through" stance.
    """
    if not description:
        return None

    candidates: list[int] = []
    for match in list(_YEARS_RANGE.finditer(description)) + list(
        _YEARS_SINGLE.finditer(description)
    ):
        start = max(0, match.start() - 140)
        end = min(len(description), match.end() + 90)
        window = description[start:end]

        if _SOFT_CONTEXT.search(window):
            continue
        if _DEGREE_NEARBY.search(window) and not _HARD_CONTEXT.search(window):
            continue

        try:
            years = int(match.group(1))
        except (ValueError, IndexError):
            continue
        if 0 < years <= 20:
            candidates.append(years)

    return min(candidates) if candidates else None


# ------------------------------------------------------------------ individual filters

def strip_exceptions(title: str, exceptions: list[str]) -> str:
    """Remove exception phrases from a title before testing exclusions.

    This exists for "Member of Technical Staff", the standard entry-to-mid IC title at AI
    labs — 113 of them across Perplexity, Fireworks AI, Modal, Abridge and OpenEvidence
    were being thrown out by the `staff` seniority rule, which is there to catch "Staff
    Engineer". Removing the phrase and *then* testing exclusions keeps both behaviors
    honest: "Member of Technical Staff, ML" survives, while "Senior Member of Technical
    Staff" and "Member of Technical Staff, Intern" are still correctly dropped, because
    `senior` and `intern` remain in what's left.
    """
    out = title
    for phrase in exceptions:
        out = _term_pattern(phrase).sub(" ", out)
    return out


def check_title(job: Job, settings: Settings) -> str | None:
    f = settings.filters
    if f.title_exclude_any:
        testable = strip_exceptions(job.title, f.title_exclude_exceptions)
        hits = matched_terms(testable, f.title_exclude_any)
        if hits:
            return f"title excluded by {hits[0]!r}"
    if f.title_include_any and not matches_any(job.title, f.title_include_any):
        return "title matches none of title_include_any"
    return None


def check_location(job: Job, settings: Settings) -> str | None:
    """Location policy: preferred + remote-US + other-US per flags, drop non-US."""
    loc = settings.filters.locations

    if job.is_us is False:
        return f"non-US location ({job.location_raw or 'unknown'})"

    if matches_preferred_location(job.location_raw, loc.preferred):
        return None

    if job.is_remote:
        if not loc.accept_remote_us:
            return "remote not accepted"
        return None

    # Unknown location (is_us None) is deliberately kept — see module docstring.
    if job.is_us is True and not loc.accept_other_us:
        return f"other-US location not accepted ({job.location_raw})"

    return None


def check_lookback(job: Job, settings: Settings, now: datetime | None = None) -> str | None:
    """Keep jobs posted OR first seen within the lookback window.

    Note this is a different question from staleness: `lookback_days` is about when we
    noticed a job, `freshness.stale_after_days` is about when it was posted. A job posted a
    month ago but first seen today passes here and is then demoted as stale.
    """
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=settings.run.lookback_days)
    if job.first_seen_at >= cutoff:
        return None
    if job.posted_at and job.posted_at >= cutoff:
        return None
    return f"outside {settings.run.lookback_days}-day lookback"


def check_required_years(job: Job, settings: Settings) -> str | None:
    years = extract_required_years(job.description_text)
    if years is not None and years > settings.filters.max_required_years:
        return f"requires {years}+ years (max {settings.filters.max_required_years})"
    return None


def check_comp_floor(job: Job, settings: Settings) -> str | None:
    """Drop only when comp is listed AND clearly below the floor. No comp listed = keep."""
    if job.comp_max is None:
        return None
    if job.comp_max < settings.filters.comp_floor_usd:
        return (
            f"comp max ${job.comp_max:,.0f} below floor "
            f"${settings.filters.comp_floor_usd:,.0f}"
        )
    return None


# ------------------------------------------------------------------ pipeline

class FilterStats:
    """The funnel printed by `--explain`.

    This is how you tell an over-tuned filter from a genuinely quiet day — without it, a
    filter bug looks exactly like "no new jobs today".
    """

    def __init__(self) -> None:
        self.fetched = 0
        self.dropped: dict[str, int] = {}
        self.outcomes: list[FilterOutcome] = []
        self.kept = 0
        self.capped = 0

    def drop(self, job: Job, stage: str, reason: str) -> None:
        self.dropped[stage] = self.dropped.get(stage, 0) + 1
        self.outcomes.append(
            FilterOutcome(
                job_id=job.id, company=job.company, title=job.title,
                stage=stage, reason=reason,
            )
        )

    def format_funnel(self) -> str:
        # True pipeline order, so the funnel reads as what actually happened: dedupe runs
        # before filtering, and the description-dependent filters run last.
        order = [
            "cross_source_duplicate", "already_emailed", "company_exclude", "title",
            "location", "lookback", "required_years", "comp_floor",
        ]
        lines = [f"  fetched{'.' * 22} {self.fetched:>5}"]
        running = self.fetched
        for stage in order:
            n = self.dropped.get(stage, 0)
            if n:
                running -= n
                label = f"  − {stage}"
                lines.append(f"{label}{'.' * max(1, 30 - len(label))} {n:>5}  → {running}")
        for stage, n in self.dropped.items():
            if stage not in order and n:
                running -= n
                label = f"  − {stage}"
                lines.append(f"{label}{'.' * max(1, 30 - len(label))} {n:>5}  → {running}")
        if self.capped:
            lines.append(f"  − over screen cap{'.' * 13} {self.capped:>5}  → {self.kept}")
        lines.append(f"  kept for screening{'.' * 11} {self.kept:>5}")
        return "\n".join(lines)


def check_company_exclude(job: Job, settings: Settings) -> str | None:
    """Drop an employer outright, before any LLM call.

    Aggregator feeds carry ordinary titles — "Software Engineer, New Grad" — from employers
    someone will not work for on principle. The title and location filters pass them, so
    without this the cheap screener has to recognise the company, at a call per posting.

    Matched whole-word against the company name, so "Anduril" also catches "Anduril
    Industries" without "Palantir" matching an unrelated "Palantir Foundry Consultant" at
    some other employer.
    """
    terms = settings.filters.company_exclude
    if not terms:
        return None
    hit = matched_terms(job.company, terms)
    if hit:
        return f"company excluded: {hit[0]}"
    return None


#: Filters that need no description — cheap, run before any detail fetch.
PRE_DETAIL_CHECKS = (
    ("company_exclude", check_company_exclude),
    ("title", check_title),
    ("location", check_location),
    ("lookback", check_lookback),
)
#: Filters that need the description — run after the detail fetch.
POST_DETAIL_CHECKS = (
    ("required_years", check_required_years),
    ("comp_floor", check_comp_floor),
)


def apply_pre_detail(
    jobs: list[Job],
    settings: Settings,
    *,
    emailed_ids: set[str] | None = None,
    emailed_fingerprints: set[str] | None = None,
    stats: FilterStats | None = None,
    now: datetime | None = None,
) -> list[Job]:
    """Title/location/lookback/already-emailed. Run this before fetching descriptions.

    Note the suppression set is *emailed*, not *seen*: a job we merely looked at in a dry
    run must stay eligible (see state.py).
    """
    stats = stats or FilterStats()
    emailed_ids = emailed_ids or set()
    emailed_fingerprints = emailed_fingerprints or set()
    kept: list[Job] = []

    for job in jobs:
        if job.id in emailed_ids or job.fingerprint in emailed_fingerprints:
            stats.drop(job, "already_emailed", "already sent in a previous digest")
            continue
        for stage, check in PRE_DETAIL_CHECKS:
            reason = (
                check(job, settings, now) if stage == "lookback"
                else check(job, settings)
            )
            if reason:
                stats.drop(job, stage, reason)
                break
        else:
            kept.append(job)
    return kept


def apply_post_detail(
    jobs: list[Job],
    settings: Settings,
    *,
    stats: FilterStats | None = None,
) -> list[Job]:
    """Required-years and comp-floor filters, which need the description."""
    stats = stats or FilterStats()
    kept: list[Job] = []
    for job in jobs:
        for stage, check in POST_DETAIL_CHECKS:
            reason = check(job, settings)
            if reason:
                stats.drop(job, stage, reason)
                break
        else:
            kept.append(job)
    return kept


def screening_sort_key(job: Job, settings: Settings, now: datetime | None = None):
    """Order jobs for the screening budget.

    **New-grad-labeled first, then freshest.** The first live batch was 22 of the newest
    postings and contained no new-grad roles at all — they exist, but they are older, so
    freshness-first sorting pushed every one of them past the screening cap. Since
    new-grad roles are the entire point of the pipeline, they now lead, and freshness
    orders within each group.

    Each group also uses its own staleness threshold: new-grad reqs stay open for weeks,
    ordinary ones don't.
    """
    from .timing import is_new_grad_labeled

    new_grad = is_new_grad_labeled(
        job, availability_year=settings.timing.available_from.year
    )
    threshold = (
        settings.freshness.stale_after_days_new_grad
        if new_grad
        else settings.freshness.stale_after_days_other
    )
    tier = freshness_tier(job, threshold, now)
    preferred = 0 if matches_preferred_location(
        job.location_raw, settings.filters.locations.preferred
    ) else 1
    return (
        0 if new_grad else 1,   # new-grad roles lead
        tier,                   # then fresh before stale, per-kind threshold
        preferred,
        *recency_sort_key(job, now),
    )


def sort_and_cap(
    jobs: list[Job],
    settings: Settings,
    *,
    stats: FilterStats | None = None,
    now: datetime | None = None,
) -> list[Job]:
    ordered = sorted(jobs, key=lambda j: screening_sort_key(j, settings, now))
    cap = settings.run.max_jobs_to_screen
    if stats is not None:
        stats.capped = max(0, len(ordered) - cap)
        stats.kept = min(len(ordered), cap)
    return ordered[:cap]
