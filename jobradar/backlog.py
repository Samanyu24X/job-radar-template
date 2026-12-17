"""The one-off backlog report.

New-grad season is a burst, not a trickle: the autumn reqs are already open, and a digest
that releases three a day would take weeks to work through a backlog that is live *now*.
This renders everything already screened and still unseen, in one page, with **zero LLM
calls** — every score comes from the cached stage-1 results.

It is deliberately separate from the digest. The digest is a daily email with a top N; this
is a worklist. The only state it can change is marking entries `shown`, and only when
explicitly asked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .config import Settings
from .models import SEEN_STATUSES, Job
from .scoring import ScoredJob, score_job, sort_scored
from .screen import ScreenResult, content_hash
from .state import State


@dataclass
class BacklogResult:
    entries: list[ScoredJob] = field(default_factory=list)
    cache_size: int = 0
    considered: int = 0
    skipped_low: int = 0
    skipped_seen: int = 0
    skipped_stale_cache: int = 0
    skipped_old: int = 0

    @property
    def new_grad_count(self) -> int:
        return sum(1 for s in self.entries if s.is_new_grad)

    def summary(self) -> str:
        return (
            f"{len(self.entries)} backlog entr{'y' if len(self.entries) == 1 else 'ies'} "
            f"from {self.cache_size} cached screen result(s): "
            f"{self.skipped_seen} already seen, {self.skipped_low} below the score "
            f"floor, {self.skipped_old} too old"
            + (
                f", {self.skipped_stale_cache} with stale cache entries"
                if self.skipped_stale_cache else ""
            )
        )


def build_backlog(
    jobs: list[Job],
    *,
    settings: Settings,
    state: State,
    now: datetime | None = None,
    min_score: float | None = None,
) -> BacklogResult:
    """Collect every cached-screened, unseen job at or above the score floor.

    Scores are recomputed from the cached subscores with the *current* weights, so a
    weight change is reflected without re-screening — that split is the whole reason code
    owns the weighting (see scoring.py).
    """
    floor = (
        min_score if min_score is not None else float(settings.run.min_score_for_email)
    )
    result = BacklogResult(cache_size=len(state.screen_cache))
    seen_ids = {
        r.job_id for r in state.jobs.values() if r.status in SEEN_STATUSES
    }
    seen_fingerprints = {
        r.fingerprint for r in state.jobs.values()
        if r.fingerprint and r.status in SEEN_STATUSES
    }

    scored: list[ScoredJob] = []
    for job in jobs:
        cached = state.cached_screen(job.id, content_hash(job), settings.llm.screen_version)
        if cached is None:
            # Either never screened or the cache entry no longer matches. Not an error:
            # the next real run will screen it.
            result.skipped_stale_cache += 1
            continue
        result.considered += 1

        if job.id in seen_ids or job.fingerprint in seen_fingerprints:
            result.skipped_seen += 1
            continue

        item = score_job(job, ScreenResult.from_dict(cached), settings, now=now)
        # A posting from last year isn't a lead, it's noise — excluded from the backlog
        # as well as the email, just with a longer window.
        if item.age_days > settings.backlog.max_posting_age_days:
            result.skipped_old += 1
            continue
        if item.disqualified or item.weighted_total < floor:
            result.skipped_low += 1
            continue
        scored.append(item)

    result.entries = sort_scored(scored, settings, now=now)
    return result
