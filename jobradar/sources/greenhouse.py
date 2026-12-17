"""Greenhouse public job board API.

    https://boards-api.greenhouse.io/v1/boards/{slug}/jobs            (list, no descriptions)
    https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true  (list WITH descriptions)
    https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/{id}       (one job, with description)

Two things verified against the live API rather than assumed:

1. **`first_published` is the real posting date; `updated_at` is not.** They are often equal,
   but `updated_at` moves whenever anyone edits the posting, so using it would manufacture
   fake freshness — the exact failure DESIGN.md §1 exists to prevent. We read `first_published`
   and fall back to `updated_at` only when it is absent.

2. **`?content=true` is enormous.** Anthropic's board is 443 KB without descriptions and
   9.2 MB with them. So this client lists without content, lets the caller apply the filters
   that need no description, and only then fetches the survivors individually.
"""

from __future__ import annotations

from typing import Any

import httpx

from ..models import (
    CompanyTag,
    DateTrust,
    Job,
    Source,
    extract_req_id,
    make_fingerprint,
    make_job_id,
)
from ..normalize import (
    comp_from_structured,
    html_to_text,
    is_remote,
    is_us_location,
    parse_comp,
    parse_iso_datetime,
    split_locations,
)
from .base import HttpClient, JobSource

BASE_URL = "https://boards-api.greenhouse.io/v1/boards"


class GreenhouseSource(JobSource):
    source = Source.GREENHOUSE

    def __init__(
        self,
        slug: str,
        *,
        company_name: str | None = None,
        company_tags: list[CompanyTag] | None = None,
        client: HttpClient | None = None,
    ) -> None:
        self.slug = slug
        self.company_name = company_name or slug
        self.company_tags = company_tags or []
        self._client = client or HttpClient()

    # ------------------------------------------------------------------ parsing

    @classmethod
    def parse(
        cls,
        payload: Any,
        *,
        slug: str = "",
        company_name: str | None = None,
        company_tags: list[CompanyTag] | None = None,
        **_: Any,
    ) -> list[Job]:
        """Parse a `/jobs` response (with or without `content=true`)."""
        entries = payload.get("jobs", []) if isinstance(payload, dict) else (payload or [])
        jobs: list[Job] = []
        for entry in entries:
            job = cls._parse_one(
                entry, slug=slug, company_name=company_name, company_tags=company_tags
            )
            if job is not None:
                jobs.append(job)
        return jobs

    @classmethod
    def _parse_one(
        cls,
        entry: dict,
        *,
        slug: str = "",
        company_name: str | None = None,
        company_tags: list[CompanyTag] | None = None,
    ) -> Job | None:
        if not isinstance(entry, dict):
            return None
        source_id = str(entry.get("id") or entry.get("internal_job_id") or "")
        title = (entry.get("title") or "").strip()
        if not source_id or not title:
            return None

        company = (
            company_name
            or (entry.get("company_name") or "").strip()
            or slug
        )

        location_raw = ""
        loc = entry.get("location")
        if isinstance(loc, dict):
            location_raw = (loc.get("name") or "").strip()
        elif isinstance(loc, str):
            location_raw = loc.strip()
        if not location_raw:
            offices = entry.get("offices") or []
            names = [
                (o.get("name") or "").strip()
                for o in offices
                if isinstance(o, dict) and (o.get("name") or "").strip()
            ]
            location_raw = " | ".join(names)

        description = html_to_text(entry.get("content"))

        # `first_published` is the posting date — see the module docstring.
        posted_at = parse_iso_datetime(entry.get("first_published"))
        posted_field = "first_published"
        if posted_at is None:
            posted_at = parse_iso_datetime(entry.get("updated_at"))
            posted_field = "updated_at" if posted_at else None

        comp_min, comp_max, comp_text = comp_from_structured(entry.get("pay_input_ranges"))
        if comp_min is None and description:
            comp_min, comp_max, comp_text = parse_comp(description)

        location_type = ""
        for meta in entry.get("metadata") or []:
            if isinstance(meta, dict) and (meta.get("name") or "").lower() == "location type":
                location_type = str(meta.get("value") or "")

        remote = is_remote(
            f"{location_raw} {location_type}".strip(),
            workplace_type="Remote" if location_type.strip().lower() == "remote" else None,
        )

        url = (entry.get("absolute_url") or "").strip() or (
            f"https://job-boards.greenhouse.io/{slug}/jobs/{source_id}"
        )

        return Job(
            id=make_job_id(Source.GREENHOUSE, source_id),
            source=Source.GREENHOUSE,
            source_id=source_id,
            fingerprint=make_fingerprint(company, title, location_raw),
            company=company,
            company_tags=company_tags or [],
            title=title,
            location_raw=location_raw,
            locations=split_locations(location_raw),
            is_remote=remote,
            is_us=is_us_location(location_raw),
            posted_at=posted_at,
            posted_at_source=posted_field,
            date_trust=DateTrust.EXACT if posted_at else DateTrust.UNKNOWN,
            comp_min=comp_min,
            comp_max=comp_max,
            comp_text=comp_text,
            url=url,
            apply_url=f"{url}#app" if url else None,
            description_text=description,
            board_slug=slug,
            req_id=extract_req_id(entry.get("requisition_id"), url),
        )

    # ------------------------------------------------------------------ fetching

    def fetch(self, *, with_content: bool = False) -> list[Job]:
        """List the board. `with_content=False` keeps the payload ~20x smaller."""
        url = f"{BASE_URL}/{self.slug}/jobs"
        params = {"content": "true"} if with_content else None
        payload = self._client.get_json(url, params=params)
        return self.parse(
            payload,
            slug=self.slug,
            company_name=self.company_name,
            company_tags=self.company_tags,
        )

    def fetch_detail(self, job: Job) -> Job:
        """Fetch one job's full description and return an updated copy.

        On failure the original job is returned unchanged — a missing description costs
        screening accuracy, but losing the posting entirely costs more.
        """
        url = f"{BASE_URL}/{self.slug}/jobs/{job.source_id}"
        try:
            payload = self._client.get_json(url)
        except (httpx.HTTPError, ValueError):
            return job

        detailed = self._parse_one(
            payload,
            slug=self.slug,
            company_name=self.company_name,
            company_tags=self.company_tags,
        )
        if detailed is None or not detailed.description_text:
            return job

        updated = job.model_copy(deep=True)
        updated.description_text = detailed.description_text
        # The detail endpoint sometimes carries comp the list endpoint omits.
        if updated.comp_min is None and detailed.comp_min is not None:
            updated.comp_min = detailed.comp_min
            updated.comp_max = detailed.comp_max
            updated.comp_text = detailed.comp_text
        return updated

    @staticmethod
    def board_exists(client: HttpClient, slug: str) -> tuple[bool, int, list[dict]]:
        """Probe a slug for `discover`. Returns `(exists, job_count, sample_jobs)`."""
        try:
            payload = client.get_json(f"{BASE_URL}/{slug}/jobs")
        except (httpx.HTTPError, ValueError):
            return False, 0, []
        if not isinstance(payload, dict) or "jobs" not in payload:
            return False, 0, []
        jobs = payload.get("jobs") or []
        return True, len(jobs), jobs[:3]
