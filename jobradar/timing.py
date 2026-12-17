"""Timing fit, computed in code (not by the screening model).

Haiku scored `timing` 5–7 for all 22 jobs in the live batch — no differentiation at all,
on a dimension worth 10% of the score. That is not a prompt problem: timing fit is pure
arithmetic against a known availability date, and arithmetic is not what a language model
is for. So it moved here, where it is deterministic, explainable and free.

The model keeps exactly one timing job: disqualifying a posting that *explicitly* says it
needs someone immediately (`already_started`). That one needs reading comprehension.

**The rule.**

* A posting labeled for new grads, or for a class year at or after the availability year
  ("2027", "New Grad", "Early Career", "University Grad"), scores `labeled_score`. These
  hire on a cycle and expect a future start, so they fit regardless of today's date.
* A posting with an explicit start date on or after the availability date scores
  `labeled_score` too.
* Everything else is an ordinary req that wants someone soon. It scores `unlabeled_floor`
  until `ramp_weeks` before the availability date, then ramps linearly to
  `unlabeled_ceiling` as that date approaches, and holds at the ceiling afterwards.

Why ramp rather than a step: an unlabeled req posted today genuinely is a poor fit — it
will be filled long before April 2027 — but the same req posted in February 2027 is a
real option. A step function would flip the whole digest overnight; a ramp slides the
weighting across the window the user actually becomes hireable in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone

from .config import Settings
from .models import Job

#: Patterns that mark a posting as a new-grad / class-year req. Deliberately broader than
#: `filters.level_hints_boost`, which is a sort hint rather than a timing judgment.
_NEW_GRAD_PATTERNS = (
    r"new\s*grad(uate)?s?",
    r"recent\s+grad(uate)?s?",
    r"early\s+career",
    r"university\s+grad(uate)?s?",
    r"college\s+grad(uate)?s?",
    r"entry[\s-]level",
    r"campus\s+hire",
    r"graduate\s+(program|scheme|rotation)",
    r"emerging\s+talent",
)

#: "starting June 2027", "start date: 2027-07-01", "2027 start"
_START_DATE_PATTERNS = (
    r"start(?:ing|s)?\s+(?:in\s+)?(?:[a-z]+\s+)?(20\d{2})",
    r"start\s*date[:\s]+(?:[a-z]+\s+)?(20\d{2})",
    r"(20\d{2})\s+start",
    r"cohort\s+(?:of\s+)?(20\d{2})",
)

#: Phrases that mean "we need someone now" — the model also disqualifies on these, but
#: finding them here lets the code score honestly even if the model misses one.
_IMMEDIATE_PATTERNS = (
    r"immediate(?:ly)?\s+(?:start|opening|hire|availability)",
    r"start\s+immediately",
    r"asap",
    r"urgent(?:ly)?\s+(?:hiring|needed)",
)


@dataclass
class TimingVerdict:
    """A timing score with the reason, so the digest can explain it."""

    score: float
    reason: str
    labeled_new_grad: bool = False
    explicit_start_year: int | None = None
    wants_immediate: bool = False

    @property
    def is_new_grad(self) -> bool:
        return self.labeled_new_grad or self.explicit_start_year is not None


def _haystack(job: Job, description_limit: int = 8000) -> str:
    """Title plus the head of the description. Labels live near the top, and scanning a
    whole 30KB posting for "2027" invites false positives from unrelated dates."""
    return f"{job.title}\n{job.description_text[:description_limit]}"


def is_new_grad_labeled(job: Job, *, availability_year: int | None = None) -> bool:
    """Whether the posting labels itself for new grads or a usable class year."""
    text = _haystack(job)
    if any(re.search(p, text, re.IGNORECASE) for p in _NEW_GRAD_PATTERNS):
        return True
    if availability_year is not None:
        # A bare class year in the title, as in "[2027] Software Engineer".
        for match in re.finditer(r"\b(20\d{2})\b", job.title):
            if int(match.group(1)) >= availability_year:
                return True
    return False


def explicit_start_year(job: Job) -> int | None:
    """A stated start year, if the posting gives one."""
    text = _haystack(job)
    years: list[int] = []
    for pattern in _START_DATE_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            try:
                years.append(int(match.group(1)))
            except (ValueError, IndexError):
                continue
    return max(years) if years else None


def wants_immediate_start(job: Job) -> bool:
    text = _haystack(job)
    return any(re.search(p, text, re.IGNORECASE) for p in _IMMEDIATE_PATTERNS)


def ramp_fraction(
    now: date, available_from: date, ramp_weeks: int
) -> float:
    """How far into the ramp we are: 0.0 before it starts, 1.0 at or past availability."""
    if ramp_weeks <= 0:
        return 1.0 if now >= available_from else 0.0
    ramp_days = ramp_weeks * 7
    days_until = (available_from - now).days
    if days_until <= 0:
        return 1.0
    if days_until >= ramp_days:
        return 0.0
    return (ramp_days - days_until) / ramp_days


def timing_verdict(
    job: Job, settings: Settings, *, now: datetime | None = None
) -> TimingVerdict:
    """Score how well this posting's timing fits the candidate's availability."""
    cfg = settings.timing
    today = (now or datetime.now(timezone.utc)).date()
    available = cfg.available_from
    availability_year = available.year

    labeled = is_new_grad_labeled(job, availability_year=availability_year)
    start_year = explicit_start_year(job)
    immediate = wants_immediate_start(job)

    # An explicit start at or after the availability year is as good as a new-grad label.
    if labeled or (start_year is not None and start_year >= availability_year):
        if start_year is not None and start_year >= availability_year:
            reason = (
                f"posting states a {start_year} start, which fits availability from "
                f"{available.isoformat()}"
            )
        else:
            reason = (
                f"labeled for new grads / early career, so it hires on a cycle that fits "
                f"an {available.isoformat()} start"
            )
        return TimingVerdict(
            score=float(cfg.labeled_score),
            reason=reason,
            labeled_new_grad=labeled,
            explicit_start_year=start_year,
            wants_immediate=immediate,
        )

    # An explicit start *before* availability is a genuine mismatch.
    if start_year is not None and start_year < availability_year:
        return TimingVerdict(
            score=float(cfg.unlabeled_floor),
            reason=(
                f"posting states a {start_year} start, before availability on "
                f"{available.isoformat()}"
            ),
            explicit_start_year=start_year,
            wants_immediate=immediate,
        )

    # Ordinary req: ramp as the availability date approaches.
    fraction = ramp_fraction(today, available, cfg.ramp_weeks)
    floor = float(cfg.unlabeled_floor)
    ceiling = float(cfg.unlabeled_ceiling)
    score = floor + (ceiling - floor) * fraction

    if fraction <= 0:
        weeks_out = max(0, ((available - today).days - cfg.ramp_weeks * 7) // 7)
        reason = (
            f"unlabeled req with no stated start; still {weeks_out} week(s) before the "
            f"{cfg.ramp_weeks}-week ramp to {available.isoformat()} begins, so it will "
            f"likely be filled long before then"
        )
    elif fraction >= 1:
        reason = (
            f"unlabeled req, but availability ({available.isoformat()}) has arrived, so "
            f"an immediate-start req is now a fit"
        )
    else:
        days_until = (available - today).days
        reason = (
            f"unlabeled req with no stated start; {days_until} day(s) to "
            f"{available.isoformat()}, so {fraction * 100:.0f}% through the "
            f"{cfg.ramp_weeks}-week ramp"
        )

    return TimingVerdict(
        score=round(score, 2),
        reason=reason,
        explicit_start_year=start_year,
        wants_immediate=immediate,
    )
