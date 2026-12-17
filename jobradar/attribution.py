"""Per-source contribution accounting.

The question this answers: **is JSearch earning its request budget, or is it mostly
re-reporting jobs the company boards and SimplifyJobs already had?** Raw job counts can't
tell you — an aggregator that supplies 400 jobs is worthless if all 400 are duplicates.

So for each source we track, measured *after* cross-source dedupe:

  `supplied`   — jobs where this source was the canonical record
  `unique`     — of those, how many NO other source had (nothing in `also_seen_in`)
  `duplicate`  — jobs this source also had, but where another source's record won
  `in_top_n`   — how many of its unique jobs reached the top N

`unique` is the number that matters for a paid source. A source whose `unique` count sits
near zero over a couple of weeks is costing budget for nothing, and for JSearch that budget
is a hard 180 requests/month.

Dedupe merges duplicates before this runs, so the counts come from `Job.source` (which
source won) and `Job.also_seen_in` (who else had it). That means attribution costs nothing
extra — it reads what dedupe already recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import Job, Source


@dataclass
class SourceContribution:
    source: Source
    supplied: int = 0
    unique: int = 0
    duplicate: int = 0
    in_top_n: int = 0
    unique_in_top_n: int = 0

    @property
    def unique_share(self) -> float:
        """Share of this source's supplied jobs that no other source had."""
        return self.unique / self.supplied if self.supplied else 0.0

    @property
    def requests_used(self) -> int:
        return self._requests

    _requests: int = field(default=0, repr=False)

    def cost_per_unique(self) -> float | None:
        """API requests spent per unique job. None when the source costs no requests."""
        if not self._requests:
            return None
        return self._requests / self.unique if self.unique else float("inf")


@dataclass
class AttributionReport:
    contributions: dict[Source, SourceContribution] = field(default_factory=dict)
    total_jobs: int = 0
    total_top_n: int = 0
    merged_duplicates: int = 0

    def get(self, source: Source) -> SourceContribution:
        return self.contributions.setdefault(source, SourceContribution(source=source))

    def ordered(self) -> list[SourceContribution]:
        return sorted(
            self.contributions.values(), key=lambda c: (-c.unique, -c.supplied, c.source)
        )

    def format_table(self) -> str:
        """The block shown by `--explain` and in the digest footer."""
        lines = [
            "SOURCE CONTRIBUTION (after dedupe)",
            f"  {'source':<12}{'supplied':>9}{'unique':>8}{'dup':>6}"
            f"{'top N':>7}{'uniq%':>7}  {'req/unique':>10}",
        ]
        for c in self.ordered():
            cost = c.cost_per_unique()
            if cost is None:
                cost_text = "free"
            elif cost == float("inf"):
                cost_text = f"{c.requests_used} req, 0 uniq"
            else:
                cost_text = f"{cost:.1f}"
            lines.append(
                f"  {c.source!s:<12}{c.supplied:>9}{c.unique:>8}{c.duplicate:>6}"
                f"{c.unique_in_top_n:>7}{c.unique_share * 100:>6.0f}%  {cost_text:>10}"
            )
        lines.append(
            f"  {'TOTAL':<12}{self.total_jobs:>9}"
            f"{sum(c.unique for c in self.contributions.values()):>8}"
            f"{self.merged_duplicates:>6}{self.total_top_n:>7}"
        )
        return "\n".join(lines)

    def verdict_lines(self) -> list[str]:
        """Plain-language notes about whether a metered source is pulling its weight."""
        notes: list[str] = []
        for c in self.ordered():
            if not c.requests_used:
                continue
            if c.unique == 0:
                notes.append(
                    f"{c.source} used {c.requests_used} request(s) and supplied no jobs "
                    f"that another source didn't already have."
                )
            elif c.unique_share < 0.25:
                notes.append(
                    f"{c.source}: only {c.unique_share * 100:.0f}% of its jobs were "
                    f"unique ({c.unique} of {c.supplied}) — mostly duplicating other sources."
                )
            else:
                notes.append(
                    f"{c.source}: {c.unique} unique job(s) for {c.requests_used} "
                    f"request(s), {c.unique_in_top_n} of them in the top N."
                )
        return notes


def build_report(
    deduped_jobs: list[Job],
    *,
    top_n_jobs: list[Job] | None = None,
    merged_duplicates: int = 0,
    requests_by_source: dict[Source, int] | None = None,
    discarded_by_source: dict[Source, int] | None = None,
) -> AttributionReport:
    """Attribute deduped jobs to the sources that supplied them.

    `deduped_jobs` must be post-dedupe, so `also_seen_in` is populated: that list is what
    distinguishes a job only this source had from one several sources had.
    """
    report = AttributionReport(merged_duplicates=merged_duplicates)
    top_ids = {j.id for j in (top_n_jobs or [])}
    report.total_jobs = len(deduped_jobs)
    report.total_top_n = len(top_ids)

    for job in deduped_jobs:
        winner = report.get(job.source)
        winner.supplied += 1
        is_unique = not job.also_seen_in
        if is_unique:
            winner.unique += 1
        if job.id in top_ids:
            winner.in_top_n += 1
            if is_unique:
                winner.unique_in_top_n += 1
    # Records lost to a merge, including a source duplicating itself — `also_seen_in`
    # only shows cross-source sightings, so this is what makes the columns add up.
    for source, count in (discarded_by_source or {}).items():
        report.get(source).duplicate = count

    for source, count in (requests_by_source or {}).items():
        report.get(source)._requests = count

    return report
