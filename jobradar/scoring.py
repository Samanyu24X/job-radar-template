"""Weighted scoring.

The split is deliberate and worth preserving: **the model returns seven 0–10 subscores;
code turns them into the number.** The model never sees the weights and is never asked for
a total. That keeps the weighting auditable and tunable in YAML, and it means re-weighting
is free — no re-screening, no new LLM calls.

Three code-side adjustments the model is explicitly told not to apply itself:

1. **Interest bonus** (`interest_bonus`): robotics +2, health_tech +1.5, ai_core +2, added
   to `domain_interest` before weighting and capped at 10. Sourced from the company's
   tags in companies.yaml *and* the model's own flags, because a robotics role at an
   untagged company should still get the bonus.
2. **Freshness penalty** (`freshness.stale_penalty`): subtracted from the weighted total
   for anything older than `stale_after_days` (DESIGN.md §1).
3. **Disqualification**: excluded outright rather than scored to zero, so a disqualified
   job can never crowd a real match out of the digest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .config import Settings
from .freshness import age_days, is_stale, recency_sort_key, staleness_penalty
from .models import Job
from .normalize import any_location_matches
from .screen import ALL_SCORE_FIELDS, EMAIL_EXCLUDING_FLAGS, ScreenResult
from .timing import TimingVerdict, timing_verdict

#: Flags that earn an interest bonus, and the settings key each reads.


#: companies.yaml tags that imply the same bonus.



@dataclass
class ScoredJob:
    """A job with its final score and a full breakdown of how it got there."""

    job: Job
    screen: ScreenResult
    weighted_total: float = 0.0
    base_total: float = 0.0
    freshness_penalty: float = 0.0
    domain_interest_raw: int = 0
    domain_interest_adjusted: float = 0.0
    timing: TimingVerdict | None = None
    bonuses_applied: dict[str, float] = field(default_factory=dict)
    contributions: dict[str, float] = field(default_factory=dict)
    is_stale: bool = False
    skills_capped: bool = False
    #: Not in the Bay Area and not remote-US. Capped in the email (see select_for_email).
    out_of_region: bool = False
    stale_after_days: int = 0
    age_days: float = 0.0
    _weights: object | None = None

    @property
    def disqualified(self) -> bool:
        return self.screen.disqualified

    @property
    def score(self) -> int:
        """The 0–100 figure shown in the digest."""
        return round(self.weighted_total)

    @property
    def is_new_grad(self) -> bool:
        """Whether the posting labels itself new-grad / class-year. Drives the screening
        sort order and which staleness threshold applies."""
        return bool(self.timing and self.timing.is_new_grad)

    def raw_score(self, field: str) -> float:
        """The 0-10 input for a dimension, from the model or from code."""
        if field == "timing":
            return self.timing.score if self.timing else 0.0
        if field == "domain_interest":
            return self.domain_interest_adjusted
        return float(self.screen.scores.get(field, 0))

    def breakdown_rows(self) -> list[tuple[str, float, float, float]]:
        """`(field, raw_score, weight, contribution)` for the digest's score table."""
        return [
            (
                name,
                self.raw_score(name),
                float(getattr(self._weights, name)) if self._weights else 0.0,
                self.contributions.get(name, 0.0),
            )
            for name in ALL_SCORE_FIELDS
        ]


def interest_bonus_for(
    job: Job, screen: ScreenResult, settings: Settings
) -> dict[str, float]:
    """Which interest bonuses apply, and how much each is worth.

    Reads both the company's configured tags and the model's flags: a robotics startup
    that nobody tagged still deserves the robotics bonus if the posting is robotics work.

    The domains themselves come from `interest_bonus.domains` in settings.yaml, so this
    works for whatever fields the candidate actually cares about.
    """
    bonus_cfg = settings.interest_bonus
    domain_flags = set(bonus_cfg.flags)
    tag_triggers = bonus_cfg.tag_triggers
    applied: dict[str, float] = {}

    sources: set[str] = {flag for flag in screen.flags if flag in domain_flags}
    for tag in job.company_tags:
        mapped = tag_triggers.get(str(tag))
        if mapped:
            sources.add(mapped)

    for key in sorted(sources):
        value = bonus_cfg.points_for(key)
        if value:
            applied[key] = value

    # Cap the TOTAL, scaling each component so the breakdown still adds up to what was
    # applied. Uncapped, a role matching three domains collected +5.5 and pinned
    # domain_interest at 10 — enough for a role with skills 1-3 to outscore a real fit.
    cap = float(bonus_cfg.max_total or 0.0)
    total = sum(applied.values())
    if cap and total > cap:
        scale = cap / total
        applied = {k: round(v * scale, 6) for k, v in applied.items()}
    return applied


def score_job(
    job: Job,
    screen: ScreenResult,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> ScoredJob:
    """Turn seven subscores into a 0–100 total, with the breakdown preserved."""
    weights = settings.scoring_weights
    scored = ScoredJob(job=job, screen=screen)
    scored._weights = weights

    # Timing comes from code, not the model (see timing.py).
    scored.timing = timing_verdict(job, settings, now=now)

    # A title-only job has no description to judge skills against, so whatever the model
    # said about skills came from a job title. Cap it: these go in their own section and
    # must not compete with jobs that were actually read.
    if job.description_missing:
        cap = settings.digest.title_only_skills_cap
        capped = min(int(screen.scores.get("skills_experience", 0)), cap)
        if capped != screen.scores.get("skills_experience"):
            screen = screen.__class__(
                job_id=screen.job_id,
                disqualified=screen.disqualified,
                disqualify_reason=screen.disqualify_reason,
                scores={**screen.scores, "skills_experience": capped},
                recommended_resume=screen.recommended_resume,
                flags=screen.flags,
                one_line=screen.one_line,
            )
            scored.screen = screen
            scored.skills_capped = True

    raw_domain = int(screen.scores.get("domain_interest", 0))
    scored.domain_interest_raw = raw_domain
    scored.bonuses_applied = interest_bonus_for(job, screen, settings)
    # Capped at 10: the bonus can lift a mediocre domain score, not invent a perfect one.
    scored.domain_interest_adjusted = min(
        10.0, raw_domain + sum(scored.bonuses_applied.values())
    )

    total = 0.0
    for name in ALL_SCORE_FIELDS:
        weight = float(getattr(weights, name))
        # Each subscore is 0–10 and each weight is its share of 100.
        contribution = scored.raw_score(name) / 10.0 * weight
        scored.contributions[name] = contribution
        total += contribution

    scored.base_total = total

    # New-grad reqs stay open far longer, so they get their own staleness threshold —
    # one shared value marked three-week-old 2027 postings stale and buried them.
    threshold = stale_threshold_for(scored, settings)
    scored.stale_after_days = threshold
    scored.freshness_penalty = staleness_penalty(
        job, threshold, settings.freshness.stale_penalty, now
    )
    scored.weighted_total = max(0.0, min(100.0, total - scored.freshness_penalty))
    scored.is_stale = is_stale(job, threshold, now)
    scored.age_days = age_days(job, now)
    scored.out_of_region = is_out_of_region(job, settings)
    return scored


def is_out_of_region(job: Job, settings: Settings) -> bool:
    """Whether taking this job would mean leaving the Bay Area.

    Remote-US counts as in-region, and a job listed in several cities counts as in-region
    if **any** of them is Bay Area — "SF | NYC" is an SF option.
    """
    if job.is_remote:
        return False
    return not any_location_matches(
        job.locations, job.location_raw, settings.filters.locations.preferred
    )


def stale_threshold_for(scored: ScoredJob, settings: Settings) -> int:
    """Which staleness threshold applies to this job."""
    fresh = settings.freshness
    return (
        fresh.stale_after_days_new_grad
        if scored.is_new_grad
        else fresh.stale_after_days_other
    )


def score_all(
    jobs: list[Job],
    screens: dict[str, ScreenResult],
    settings: Settings,
    *,
    now: datetime | None = None,
) -> list[ScoredJob]:
    """Score every job that has a screening result, best first.

    Disqualified jobs are kept in the list (so `--explain` can show them) but sort last;
    the digest selection filters them out.
    """
    scored = [
        score_job(job, screens[job.id], settings, now=now)
        for job in jobs
        if job.id in screens
    ]
    return sort_scored(scored, settings, now=now)


def sort_scored(
    scored: list[ScoredJob], settings: Settings, *, now: datetime | None = None
) -> list[ScoredJob]:
    """Rank: qualified first, then score desc, then recency (DESIGN.md §1 tie-break)."""
    tiebreak = settings.freshness.tiebreak_by_recency

    def key(item: ScoredJob):
        return (
            1 if item.disqualified else 0,
            # New-grad-labeled roles rank ahead of everything else: they are the target
            # of the whole pipeline, and on score alone prestige reqs outranked them.
            0 if item.is_new_grad else 1,
            -item.weighted_total,
            *(recency_sort_key(item.job, now) if tiebreak else (0, 0)),
        )

    return sorted(scored, key=key)


@dataclass
class DigestSelection:
    """What the daily email lists.

    `described` are jobs with a real posting to judge; `title_only` had none and get their
    own section with a warning. `excluded_old` is reported in the footer so a thin email
    is explained rather than mysterious.
    """

    described: list[ScoredJob] = field(default_factory=list)
    title_only: list[ScoredJob] = field(default_factory=list)
    excluded_old: int = 0
    excluded_low: int = 0
    excluded_disqualified: int = 0
    excluded_out_of_region: int = 0
    out_of_region_shown: int = 0
    excluded_flagged: int = 0

    @property
    def total_shown(self) -> int:
        return len(self.described) + len(self.title_only)


def select_for_email(
    scored: list[ScoredJob], settings: Settings, *, now: datetime | None = None
) -> DigestSelection:
    """Pick what goes in the daily email.

    Three rules beyond the score floor:

    * **A hard posting-age ceiling** (`digest.max_posting_age_days`). Staleness penalties
      demote; this excludes. A 108-day-old req simply isn't today's news, however good it
      looks, and leaving it in made the email a backlog instead of a finder.
    * **The first `reserved_slots` entries must clear `min_skills_for_top`**, so the head
      of the email can't fill with high-prestige, low-fit roles. Weaker jobs still appear,
      just below them.
    * **Title-only jobs are listed separately**, never mixed in — there was no posting to
      read, so the score is a guess off a title.
    """
    cfg = settings.digest
    floor = settings.run.min_score_for_email
    selection = DigestSelection()

    eligible: list[ScoredJob] = []
    for item in scored:
        if item.disqualified:
            selection.excluded_disqualified += 1
            continue
        if item.age_days > cfg.max_posting_age_days:
            selection.excluded_old += 1
            continue
        if item.weighted_total < floor:
            selection.excluded_low += 1
            continue
        # Heavy travel is a preference, not a disqualification: the job stays in the
        # backlog, it just doesn't take one of the day's ten slots.
        if any(flag in item.screen.flags for flag in EMAIL_EXCLUDING_FLAGS):
            selection.excluded_flagged += 1
            continue
        eligible.append(item)

    described = [j for j in eligible if not j.job.description_missing]
    title_only = [j for j in eligible if j.job.description_missing]

    # Reserve the head of the list for jobs that clear the skills bar.
    strong = [j for j in described if j.raw_score("skills_experience") >= cfg.min_skills_for_top]
    weak = [j for j in described if j.raw_score("skills_experience") < cfg.min_skills_for_top]
    head = strong[: cfg.reserved_slots]
    tail = sort_scored([*strong[cfg.reserved_slots:], *weak], settings, now=now)
    ordered = [*head, *tail]

    # Cap out-of-region jobs. They are still real options, but an email of six roles that
    # need relocating isn't a day's shortlist — the overflow goes to the backlog.
    chosen: list[ScoredJob] = []
    out_of_region_used = 0
    for item in ordered:
        if len(chosen) >= cfg.top_n:
            break
        if item.out_of_region:
            if out_of_region_used >= cfg.max_out_of_region:
                selection.excluded_out_of_region += 1
                continue
            out_of_region_used += 1
        chosen.append(item)
    selection.described = chosen
    selection.out_of_region_shown = out_of_region_used

    if cfg.show_title_only:
        selection.title_only = title_only[: cfg.title_only_max]

    return selection


def select_for_digest(
    scored: list[ScoredJob], settings: Settings, *, now: datetime | None = None
) -> tuple[list[ScoredJob], list[ScoredJob]]:
    """Split into `(deep_analysis, worth_a_look)` per.

    Two rules beyond the score threshold, both from the project's own decisions:

    * **A stale job never takes a deep slot** (DESIGN.md §1). It can still appear under
      "worth a look" — it is new to the user — but it must not displace a fresh match.
    * **A title-only job never takes a deep slot on that basis alone.** Deep analysis
      means resume tailoring against a real posting; doing it from a title would be
      guesswork, and the truth guardrail is harder to hold. It reaches a deep slot only
      once it has a real description — from a company board, or from JSearch enrichment.
    """
    run = settings.run
    eligible = [
        s for s in scored
        if not s.disqualified and s.weighted_total >= run.min_score_for_email
    ]

    deep: list[ScoredJob] = []
    overflow: list[ScoredJob] = []
    for item in eligible:
        blocked = item.is_stale or item.job.description_missing
        if not blocked and len(deep) < run.top_n_deep:
            deep.append(item)
        else:
            overflow.append(item)

    worth_a_look = overflow[: run.worth_a_look_n]
    return deep, worth_a_look
