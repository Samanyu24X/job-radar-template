"""SimplifyJobs New-Grad-Positions.

    https://raw.githubusercontent.com/SimplifyJobs/New-Grad-Positions/dev/.github/scripts/listings.json

**Parse the structured feed, not the README table.** The repo publishes a JSON array that
the README is generated *from* — 18,623 entries (3,124 `active`) with `company_name`,
`title`, `locations`, `date_posted`, `date_updated`, `degrees`, `sponsorship`, `active`,
`is_visible`, `url` and `category`. Scraping the Markdown table would be strictly worse and
break on formatting changes. Note the default branch is `dev`, not `main`.

Two consequences shape this module:

**No descriptions.** The feed has no description field of any kind — only a link to the
employer's own portal (Workday, Eightfold, UltiPro, …). So every job from here is
*title-only*: it can be screened on title and company, it is tagged as such in the digest,
and it never takes a deep-analysis slot on that basis alone. The top couple get one JSearch
description lookup each (`jsearch.max_enrichment_per_run`) to earn their way in.

**Fuzzy dates.** `date_posted` is when *Simplify* first saw the posting, not when the
employer published it, and `date_updated` moves when their scraper re-sees it. A job
reposted today looks brand new after a month open. So these are `FUZZY` (DESIGN.md §1) and we
take the *earlier* of the two dates, per `freshness.fuzzy_date_strategy: earliest` —
understating freshness is the safe direction.
"""

from __future__ import annotations

from typing import Any

from ..models import (
    CompanyTag,
    DateTrust,
    Job,
    Source,
    extract_req_id,
    make_fingerprint,
    make_job_id,
    normalize_company,
)
from ..normalize import is_remote, is_us_location, parse_epoch, split_locations
from .base import HttpClient, JobSource

FEED_URL = (
    "https://raw.githubusercontent.com/SimplifyJobs/New-Grad-Positions"
    "/dev/.github/scripts/listings.json"
)

#: Degrees that mean this role is open to the candidate (finishing an MS).
QUALIFYING_DEGREES = frozenset({"bachelor's", "bachelors", "master's", "masters"})


def degrees_disqualify(degrees: list[str] | None) -> str | None:
    """Whether a listing's `degrees` rules the candidate out. Returns a reason or None.

    The rule (the user's): drop listings that require a degree level the candidate won't
    have, keep anything that includes Bachelor's or Master's. An **empty or missing**
    `degrees` list means the feed doesn't know — 528 of the 3,124 active listings — and is
    kept, consistent with the project's "when unsure, let it through" stance.
    """
    if not degrees:
        return None
    normalized = {str(d).strip().lower() for d in degrees}
    if normalized & QUALIFYING_DEGREES:
        return None
    listed = ", ".join(sorted(str(d) for d in degrees))
    return f"degrees require {listed} (no Bachelor's or Master's option)"


class SimplifySource(JobSource):
    source = Source.SIMPLIFY

    def __init__(
        self,
        *,
        company_tags: dict[str, list[CompanyTag]] | None = None,
        client: HttpClient | None = None,
    ) -> None:
        #: Tags from companies.yaml, keyed by normalized company name, so a Simplify
        #: listing for a target company still gets its robotics/health_tech bonus.
        self.company_tags = company_tags or {}
        self._client = client or HttpClient()

    @classmethod
    def parse(
        cls,
        payload: Any,
        *,
        company_tags: dict[str, list[CompanyTag]] | None = None,
        **_: Any,
    ) -> list[Job]:
        entries = payload if isinstance(payload, list) else (payload or {}).get("listings") or []
        tags = company_tags or {}
        jobs: list[Job] = []
        for entry in entries:
            job = cls._parse_one(entry, company_tags=tags)
            if job is not None:
                jobs.append(job)
        return jobs

    @classmethod
    def _parse_one(
        cls, entry: dict, *, company_tags: dict[str, list[CompanyTag]] | None = None
    ) -> Job | None:
        if not isinstance(entry, dict):
            return None

        # Closed or hidden listings must never reach the digest.
        if entry.get("active") is False or entry.get("is_visible") is False:
            return None

        source_id = str(entry.get("id") or "")
        title = (entry.get("title") or "").strip()
        company = (entry.get("company_name") or "").strip()
        if not source_id or not title or not company:
            return None

        # Degrees are a hard filter here rather than in filters.py because the field is
        # specific to this feed; the reason is recorded for `--explain` via the caller.
        if degrees_disqualify(entry.get("degrees")) is not None:
            return None

        raw_locations = entry.get("locations") or []
        locations = [str(x).strip() for x in raw_locations if str(x).strip()]
        location_raw = " | ".join(locations)

        # Take the EARLIER of posted/updated: a repost should not read as fresh.
        posted = parse_epoch(entry.get("date_posted"), unit="s")
        updated = parse_epoch(entry.get("date_updated"), unit="s")
        candidates = [d for d in (posted, updated) if d is not None]
        posted_at = min(candidates) if candidates else None
        if posted_at is None:
            posted_field = None
        elif posted is not None and posted_at == posted:
            posted_field = "date_posted"
        else:
            posted_field = "date_updated"

        tags = (company_tags or {}).get(normalize_company(company), [])

        url = (entry.get("url") or "").strip()
        if not url:
            return None

        return Job(
            id=make_job_id(Source.SIMPLIFY, source_id),
            source=Source.SIMPLIFY,
            source_id=source_id,
            fingerprint=make_fingerprint(company, title, locations[0] if locations else ""),
            company=company,
            company_tags=list(tags),
            title=title,
            location_raw=location_raw,
            locations=split_locations(location_raw) or locations,
            is_remote=is_remote(location_raw),
            is_us=is_us_location(location_raw),
            posted_at=posted_at,
            posted_at_source=posted_field,
            # Simplify's dates are when Simplify saw the job, not when it was published.
            date_trust=DateTrust.FUZZY if posted_at else DateTrust.UNKNOWN,
            url=url,
            apply_url=url,
            # Intentionally empty: the feed carries no description at all.
            description_text="",
            req_id=extract_req_id(url),
        )

    def fetch(self) -> list[Job]:
        """Fetch the whole feed (~13 MB) and parse it. One request, no auth."""
        payload = self._client.get_json(FEED_URL)
        return self.parse(payload, company_tags=self.company_tags)
