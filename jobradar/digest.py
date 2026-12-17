"""Digest and backlog rendering.

Everything here is built for Gmail, which is a far more restrictive target than a browser:
tables instead of flex or grid, inline styles instead of a `<style>` block (Gmail strips
much of what lives in `<head>`), a 600px max width, and no web fonts. The result looks
plain because plain is what survives.

Two invariants the templates enforce rather than assume:

* **Every entry shows a posting age**, top cards and worth-a-look one-liners alike, taken
  from `freshness.age_label` so the email can never disagree with the scoring (DESIGN.md §1).
* **A zero-match run still sends an email**, with the run stats, so a silent morning means
  "the pipeline broke" rather than "nothing matched today".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import Settings
from .freshness import age_label
from .scoring import ScoredJob

TEMPLATE_DIR = Path(__file__).parent / "templates"


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


@dataclass
class RenderedDigest:
    subject: str
    html: str
    text: str
    deep_count: int = 0
    worth_a_look_count: int = 0

    @property
    def is_empty(self) -> bool:
        return self.deep_count == 0 and self.worth_a_look_count == 0


def local_now(settings: Settings, now: datetime | None = None) -> datetime:
    """Now in the configured timezone, for date labels in the subject and header."""
    moment = now or datetime.now(timezone.utc)
    try:
        return moment.astimezone(ZoneInfo(settings.run.timezone))
    except Exception:
        return moment


def is_due(
    settings: Settings, state: Any, *, now: datetime | None = None,
    window_minutes: int | None = None,
) -> tuple[bool, str]:
    """Whether a scheduled run should send today's digest.

    **One digest per local calendar day, whenever the run happens to execute.**

    Two earlier versions of this were wrong, each in an instructive way:

    1. *A clock window* (within 90 minutes of `send_time_local`) cost a whole day's
       digest, because GitHub Actions cron fired roughly six hours late and the run
       skipped itself. A late digest beats no digest.
    2. *A fixed elapsed-time gap* (20 hours) also dropped days: when one firing ran late
       (13:00 local) and the next ran early (06:00 local), only 17 hours had passed, so
       the second was skipped even though it was a different day.

    So the primary condition is the local date, which is what "one per day" actually
    means — bounded below by `earliest_send_hour_local`, because a cron that drifts past
    local midnight starts a new date and would otherwise send the day's digest before the
    day's postings exist. `min_hours_between_digests` stays as a small secondary guard
    for the one case the date check gets wrong: a send just before local midnight
    followed by a firing just after it, which is a new date but only minutes later.
    """
    del window_minutes  # kept for call compatibility
    moment = now or datetime.now(timezone.utc)
    local = local_now(settings, moment)
    today = local.date().isoformat()
    last_date = getattr(state, "last_digest_sent", None)

    if last_date is None:
        return True, (
            f"Due: no digest has been sent yet (local time "
            f"{local.strftime('%H:%M %Z')})."
        )

    if last_date == today:
        return False, (
            f"Skipping: today's digest ({today}) has already been sent. "
            f"Another cron firing handled it."
        )

    # Different day — but a drifted cron must not claim it before dawn. GitHub's
    # scheduler runs 6-11h behind on this repo, so an entry meant for yesterday
    # afternoon can land at 00:37 local, start a new calendar date, and send "today's"
    # digest before any of today's postings exist. Measured 2026-12-01: the 21:47 UTC
    # entry ran 10h50m late and did exactly that, which also made the 07:05 local
    # trigger a no-op. The point of the digest is to see roles soon after they are
    # posted, so an early firing waits for a later one rather than burning the day.
    earliest = settings.run.earliest_send_hour_local
    if local.hour < earliest:
        return False, (
            f"Skipping: it is a new local date ({today}) but only "
            f"{local.strftime('%H:%M %Z')} — before the {earliest:02d}:00 floor "
            f"(run.earliest_send_hour_local). A cron that drifted past midnight would "
            f"otherwise send today's digest before today's jobs are posted. A later "
            f"firing will send it."
        )

    # Guard the midnight edge too.
    elapsed = getattr(state, "hours_since_digest", None)
    hours = elapsed(moment) if callable(elapsed) else None
    min_gap = settings.run.min_hours_between_digests
    if hours is not None and hours < min_gap:
        return False, (
            f"Skipping: it is a new local date ({today}) but the last digest went out "
            f"only {hours:.1f}h ago, under the {min_gap}h guard — that was a send just "
            f"before midnight."
        )

    since = f"{hours:.1f}h since the last one" if hours is not None else "last sent " + last_date
    return True, (
        f"Due: new local date {today}, {since} (local time "
        f"{local.strftime('%H:%M %Z')}, target {settings.run.send_time_local})."
    )


def build_subject(
    settings: Settings, count: int, *, now: datetime | None = None, prefix: str = ""
) -> str:
    """`Job Radar — Fri Nov 20: 5 new matches`."""
    local = local_now(settings, now)
    date_str = local.strftime("%a %b %-d") if hasattr(local, "strftime") else ""
    try:
        date_str = local.strftime("%a %b %-d")
    except ValueError:  # platforms without %-d
        date_str = local.strftime("%a %b %d").replace(" 0", " ")
    subject = settings.email.subject_template.format(date=date_str, count=count)
    if count == 1:
        subject = subject.replace("matches", "match")
    return f"{prefix}{subject}"


def strip_deep_import() -> None:  # pragma: no cover - kept for import stability
    """No-op. Deep analysis no longer takes part in daily rendering."""


#: Emoji used in the plain-text tag suffix, mirroring the HTML.
#: Fallback emoji for the tags companies.yaml ships with, used when an interest domain
#: does not set its own `emoji:` in settings.yaml.
_TAG_EMOJI = {"robotics": "\U0001F916", "health_tech": "\U0001FA79", "ai": "\U0001F9E0"}


def badges_for(scored: ScoredJob, settings: Settings) -> list[dict[str, str]]:
    """The domain badges for one job: `[{"emoji": "🤖", "label": "robotics"}, ...]`.

    Drawn from both the model's domain flags and the company's tags, de-duplicated, in the
    order the domains are configured — so the digest shows exactly what earned the interest
    bonus. A domain with no emoji still gets a badge, by label.
    """
    domains = settings.interest_bonus.domains
    tag_triggers = settings.interest_bonus.tag_triggers

    hit: set[str] = {f for f in scored.screen.flags if f in settings.interest_bonus.flags}
    for tag in scored.job.company_tags:
        mapped = tag_triggers.get(str(tag))
        if mapped:
            hit.add(mapped)

    return [
        {
            "emoji": d.emoji or _TAG_EMOJI.get(d.flag, ""),
            "label": d.flag.replace("_", " "),
        }
        for d in domains if d.flag in hit
    ]


def tag_text_for(scored: ScoredJob, settings: Settings) -> str:
    """The trailing ` · out of region · 🤖 🧠` for the plain-text template.

    No new-grad badge: every job reaching the email is new-grad-labeled now that the
    SimplifyJobs new-grad feed dominates the sources, so the marker carried no
    information and only cost a column.
    """
    bits: list[str] = []
    if scored.out_of_region:
        bits.append("out of region")
    bits += [b["emoji"] or b["label"] for b in badges_for(scored, settings)]
    if scored.job.description_missing:
        bits.append("title-only")
    return (" · " + " ".join(bits)) if bits else ""


def build_footer_line(
    *,
    stats: dict[str, int] | None = None,
    screen_reused: int = 0,
    excluded_old: int = 0,
    recovered: int = 0,
    budget_line: str = "",
    errors: list[Any] | None = None,
) -> str:
    """One line of run stats. The old footer was six lines nobody read."""
    bits: list[str] = []
    st = stats or {}
    if st:
        bits.append(f"{st.get('fetched', 0):,} fetched → {st.get('kept', 0)} screened")
    if screen_reused:
        bits.append(f"{screen_reused} from cache")
    if recovered:
        bits.append(f"{recovered} descriptions recovered")
    if excluded_old:
        bits.append(f"{excluded_old} too old for the email")
    if budget_line:
        bits.append(budget_line)
    if errors:
        bits.append(f"{len(errors)} source error(s)")
    bits.append("jobradar show <id> for the score breakdown")
    return " · ".join(bits)


def render_digest(
    *,
    settings: Settings,
    described: list[ScoredJob],
    title_only: list[ScoredJob] | None = None,
    footer_line: str = "",
    zero_reason: str = "",
    now: datetime | None = None,
) -> RenderedDigest:
    """Render the daily finder email to HTML plus a plain-text alternative."""
    env = _env()
    local = local_now(settings, now)
    title_only = title_only or []

    # One age label per job, shared by both templates so HTML and text can never disagree.
    ages = {
        s.job.id: age_label(s.job, s.stale_after_days, now)
        for s in [*described, *title_only]
    }

    context: dict[str, Any] = {
        "subject": build_subject(settings, len(described), now=now),
        "date_label": local.strftime("%A, %B %d, %Y"),
        "described": described,
        "title_only": title_only,
        "ages": ages,
        "max_age": settings.digest.max_posting_age_days,
        "min_score": settings.run.min_score_for_email,
        "footer_line": footer_line,
        "zero_reason": zero_reason,
        "tag_text": lambda s: tag_text_for(s, settings),
        "badges": lambda s: badges_for(s, settings),
        "resume_labels": {r.key: r.label for r in settings.resumes},
    }

    return RenderedDigest(
        subject=context["subject"],
        html=env.get_template("digest.html").render(**context),
        text=env.get_template("digest.txt").render(**context),
        deep_count=len(described),
        worth_a_look_count=len(title_only),
    )


def render_backlog(
    *,
    settings: Settings,
    entries: list[ScoredJob],
    cache_size: int,
    skipped_low: int,
    skipped_seen: int,
    marked_shown: bool,
    skipped_old: int = 0,
    now: datetime | None = None,
) -> str:
    """Render the one-off backlog page.

    Deliberately not an email: a backlog is read at a desk alongside the job boards, so
    it is wider than 600px and carries every entry rather than a top N.
    """
    env = _env()
    local = local_now(settings, now)
    ages = {s.job.id: age_label(s.job, s.stale_after_days, now) for s in entries}

    return env.get_template("backlog.html").render(
        entries=entries,
        ages=ages,
        resume_labels={r.key: r.label for r in settings.resumes},
        badges=lambda s: badges_for(s, settings),
        min_score=settings.run.min_score_for_email,
        generated_at=local.strftime("%A, %B %d, %Y at %H:%M %Z"),
        cache_size=cache_size,
        skipped_low=skipped_low,
        skipped_seen=skipped_seen,
        marked_shown=marked_shown,
        skipped_old=skipped_old,
        max_age=settings.backlog.max_posting_age_days,
        new_grad_count=sum(1 for s in entries if s.is_new_grad),
    )
