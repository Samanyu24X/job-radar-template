"""Recovering descriptions for title-only jobs.

SimplifyJobs carries no description text — only a link to the employer's portal. But 792
of 2,850 of those links (28%) point straight at a Greenhouse, Lever or Ashby board we
already know how to read. So a large share of "title-only" jobs aren't really title-only;
we just hadn't followed the link.

This matters because a title-only job can't be screened properly: the model is judging
skills fit from a job title. Recovering the text turns a guess into a real screen, for
free — these are the same public board APIs the pipeline already uses, no key and no
JSearch budget.

Recovery runs *after* the cheap filters, so it only fetches for jobs that survived, which
keeps it to a handful of requests rather than 792.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlparse

import httpx

from .models import DateTrust, Job, Source
from .normalize import (
    comp_from_structured,
    html_to_text,
    parse_comp,
    parse_epoch,
    parse_iso_datetime,
)
from .sources.base import HttpClient

logger = logging.getLogger(__name__)

#: Greenhouse board hosts, including the EU and legacy variants seen in the live feed.
_GREENHOUSE_HOSTS = re.compile(
    r"^(job-boards(\.eu)?\.greenhouse\.io|boards(\.eu)?\.greenhouse\.io)$", re.I
)
_LEVER_HOST = re.compile(r"^jobs\.(eu\.)?lever\.co$", re.I)
_ASHBY_HOST = re.compile(r"^jobs\.ashbyhq\.com$", re.I)


@dataclass(frozen=True)
class BoardRef:
    """A board posting identified from an employer-portal URL."""

    ats: str
    slug: str
    source_id: str


def parse_board_url(url: str | None) -> BoardRef | None:
    """Pull `(ats, slug, id)` out of a board URL, or None if it isn't one.

    Handles the shapes the live Simplify feed actually contains:
      job-boards.greenhouse.io/{slug}/jobs/{id}
      boards.greenhouse.io/{slug}/jobs/{id}
      job-boards.eu.greenhouse.io/{slug}/jobs/{id}
      jobs.lever.co/{slug}/{id}
      jobs.ashbyhq.com/{slug}/{uuid}
    """
    if not url:
        return None
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").strip()
    parts = [p for p in (parsed.path or "").split("/") if p]
    if not host or len(parts) < 2:
        return None

    if _GREENHOUSE_HOSTS.match(host):
        # {slug}/jobs/{id}
        if len(parts) >= 3 and parts[1].lower() == "jobs" and parts[2].isdigit():
            return BoardRef("greenhouse", parts[0], parts[2])
        return None

    if _LEVER_HOST.match(host):
        # {slug}/{id} — ignore a trailing /apply
        if parts[1].lower() in {"apply", "thanks"}:
            return None
        return BoardRef("lever", parts[0], parts[1])

    if _ASHBY_HOST.match(host):
        if parts[1].lower() in {"application", "apply"}:
            return None
        return BoardRef("ashby", parts[0], parts[1])

    return None


@dataclass
class RecoveryReport:
    attempted: int = 0
    recovered: int = 0
    failed: int = 0
    not_board_hosted: int = 0
    by_ats: dict[str, int] = field(default_factory=dict)
    chars_added: int = 0
    #: Jobs whose fuzzy aggregator date was replaced by the board's exact one.
    dates_upgraded: int = 0

    def summary(self) -> str:
        if not self.attempted:
            return (
                f"title-only recovery: nothing to try "
                f"({self.not_board_hosted} not board-hosted)"
            )
        detail = ", ".join(f"{k} {v}" for k, v in sorted(self.by_ats.items()))
        return (
            f"title-only recovery: {self.recovered}/{self.attempted} descriptions "
            f"recovered ({detail or 'none'}), {self.dates_upgraded} fuzzy dates replaced "
            f"with exact ones, {self.failed} failed, "
            f"{self.not_board_hosted} not board-hosted"
        )


@dataclass
class Recovered:
    """What a board posting gave us."""

    description: str = ""
    comp_min: float | None = None
    comp_max: float | None = None
    comp_text: str | None = None
    #: The board's own publish timestamp. This is the whole reason to prefer a board
    #: record (DESIGN.md §1): recovering the text while leaving the aggregator's fuzzy date
    #: in place would throw away the exact date we just fetched.
    posted_at: datetime | None = None
    posted_at_source: str | None = None


def _fetch_description(ref: BoardRef, client: HttpClient) -> Recovered:
    """Fetch one posting's text, comp and **exact publish date**.

    Greenhouse and Lever both have a single-posting endpoint, so those cost one request
    each. Ashby has no public single-posting endpoint, so its board is fetched whole and
    the posting picked out — still one request, just a larger one.
    """
    if ref.ats == "greenhouse":
        payload = client.get_json(
            f"https://boards-api.greenhouse.io/v1/boards/{ref.slug}/jobs/{ref.source_id}"
        ) or {}
        description = html_to_text(payload.get("content"))
        lo, hi, text = parse_comp(description)
        # first_published, never updated_at — see sources/greenhouse.py.
        posted = parse_iso_datetime(payload.get("first_published"))
        field_name = "first_published" if posted else None
        if posted is None:
            posted = parse_iso_datetime(payload.get("updated_at"))
            field_name = "updated_at" if posted else None
        return Recovered(description, lo, hi, text, posted, field_name)

    if ref.ats == "lever":
        entry = client.get_json(
            f"https://api.lever.co/v0/postings/{ref.slug}/{ref.source_id}"
        )
        entry = entry if isinstance(entry, dict) else {}
        description = (entry.get("descriptionPlain") or "").strip() or html_to_text(
            entry.get("description")
        )
        extra = (entry.get("additionalPlain") or "").strip()
        if extra:
            description = f"{description}\n\n{extra}".strip()
        lo, hi, text = comp_from_structured(entry.get("salaryRange"))
        if lo is None:
            lo, hi, text = parse_comp(description)
        posted = parse_epoch(entry.get("createdAt"), unit="ms")
        return Recovered(
            description, lo, hi, text, posted, "createdAt" if posted else None,
        )

    if ref.ats == "ashby":
        payload = client.get_json(
            f"https://api.ashbyhq.com/posting-api/job-board/{ref.slug}",
            params={"includeCompensation": "true"},
        )
        return _from_ashby_board(payload, ref.source_id)

    return Recovered()


def _from_ashby_board(payload: dict | None, source_id: str) -> Recovered:
    """Pull one posting out of a whole Ashby board payload."""
    for entry in (payload or {}).get("jobs") or []:
        if str(entry.get("id")) != source_id:
            continue
        if entry.get("isListed") is False:
            return Recovered()
        description = (entry.get("descriptionPlain") or "").strip() or html_to_text(
            entry.get("descriptionHtml")
        )
        lo, hi, text = comp_from_structured(entry.get("compensation"))
        if lo is None:
            lo, hi, text = parse_comp(description)
        posted = parse_iso_datetime(entry.get("publishedAt"))
        return Recovered(
            description, lo, hi, text, posted, "publishedAt" if posted else None,
        )
    return Recovered()


def recover_descriptions(
    jobs: list[Job],
    client: HttpClient,
    *,
    sources: tuple[Source, ...] = (Source.SIMPLIFY, Source.JSEARCH),
    progress: bool = False,
) -> tuple[list[Job], RecoveryReport]:
    """Fill in descriptions for title-only jobs whose URL points at a known board.

    Returns updated jobs and a report. A failure is never fatal: the job keeps its
    title-only status and lands in that section of the digest instead.
    """
    report = RecoveryReport()
    out: list[Job] = []
    # One Ashby board can serve several postings; cache so a slug is fetched once.
    ashby_cache: dict[str, dict] = {}

    for job in jobs:
        if job.source not in sources or not job.description_missing:
            out.append(job)
            continue

        ref = parse_board_url(job.apply_url or job.url)
        if ref is None:
            report.not_board_hosted += 1
            out.append(job)
            continue

        report.attempted += 1
        if progress:
            print(
                f"  recovering {ref.ats}/{ref.slug}: {job.company} — {job.title[:44]}",
                flush=True,
            )
        try:
            if ref.ats == "ashby":
                if ref.slug not in ashby_cache:
                    ashby_cache[ref.slug] = client.get_json(
                        f"https://api.ashbyhq.com/posting-api/job-board/{ref.slug}",
                        params={"includeCompensation": "true"},
                    )
                found = _from_ashby_board(ashby_cache[ref.slug], ref.source_id)
            else:
                found = _fetch_description(ref, client)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            report.failed += 1
            logger.debug("recovery failed for %s (%s): %s", job.id, ref, exc)
            out.append(job)
            continue

        if not found.description or len(found.description.strip()) < 200:
            report.failed += 1
            out.append(job)
            continue

        updated = job.model_copy(deep=True)
        updated.description_text = found.description
        if updated.comp_min is None and found.comp_min is not None:
            updated.comp_min = found.comp_min
            updated.comp_max = found.comp_max
            updated.comp_text = found.comp_text

        # Take the board's exact date over the aggregator's fuzzy one. We already paid
        # for the request; leaving a fuzzy date in place would contradict the date-trust rule and
        # leave "posted ~8 days ago" on a job whose real publish date we now hold.
        if found.posted_at is not None and job.date_trust is not DateTrust.EXACT:
            updated.posted_at = found.posted_at
            updated.posted_at_source = found.posted_at_source
            updated.date_trust = DateTrust.EXACT
            report.dates_upgraded += 1

        report.recovered += 1
        report.chars_added += len(found.description)
        report.by_ats[ref.ats] = report.by_ats.get(ref.ats, 0) + 1
        out.append(updated)

    return out, report
