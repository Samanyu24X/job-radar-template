"""Lever public postings API.

    https://api.lever.co/v0/postings/{slug}?mode=json

Returns a flat JSON list of postings, each with the full description — one request per
company, no detail pass needed. Verified fields: `createdAt` (epoch **milliseconds**),
`descriptionPlain`, `salaryRange`, `workplaceType`, `categories.{location,allLocations,
commitment,team,department}`, `hostedUrl`, `applyUrl`.

`createdAt` is the posting's creation time from the company's own ATS, so these dates are
`exact` (DESIGN.md §1).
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
    parse_epoch,
    split_locations,
)
from .base import HttpClient, JobSource

BASE_URL = "https://api.lever.co/v0/postings"


class LeverSource(JobSource):
    source = Source.LEVER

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
        entries = payload if isinstance(payload, list) else (payload or {}).get("data") or []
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
        source_id = str(entry.get("id") or "")
        title = (entry.get("text") or "").strip()
        if not source_id or not title:
            return None

        company = company_name or slug
        categories = entry.get("categories") or {}
        if not isinstance(categories, dict):
            categories = {}

        all_locations = categories.get("allLocations")
        if isinstance(all_locations, list) and all_locations:
            locations = [str(x).strip() for x in all_locations if str(x).strip()]
        else:
            single = (categories.get("location") or "").strip()
            locations = [single] if single else []
        location_raw = " | ".join(locations)

        description = (
            (entry.get("descriptionPlain") or "").strip()
            or html_to_text(entry.get("description"))
        )
        extra = (
            (entry.get("additionalPlain") or "").strip()
            or html_to_text(entry.get("additional"))
        )
        if extra:
            description = f"{description}\n\n{extra}".strip()

        posted_at = parse_epoch(entry.get("createdAt"), unit="ms")

        comp_min, comp_max, comp_text = comp_from_structured(entry.get("salaryRange"))
        if comp_min is None:
            salary_text = (entry.get("salaryDescriptionPlain") or "").strip() or html_to_text(
                entry.get("salaryDescription")
            )
            comp_min, comp_max, comp_text = parse_comp(salary_text or description)

        workplace_type = (entry.get("workplaceType") or "").strip()

        url = (entry.get("hostedUrl") or "").strip() or (
            f"https://jobs.lever.co/{slug}/{source_id}"
        )

        return Job(
            id=make_job_id(Source.LEVER, source_id),
            source=Source.LEVER,
            source_id=source_id,
            fingerprint=make_fingerprint(company, title, location_raw),
            company=company,
            company_tags=company_tags or [],
            title=title,
            location_raw=location_raw,
            locations=split_locations(location_raw) or locations,
            is_remote=is_remote(location_raw, workplace_type=workplace_type),
            is_us=is_us_location(location_raw or entry.get("country") or ""),
            posted_at=posted_at,
            posted_at_source="createdAt",
            date_trust=DateTrust.EXACT if posted_at else DateTrust.UNKNOWN,
            comp_min=comp_min,
            comp_max=comp_max,
            comp_text=comp_text,
            url=url,
            apply_url=(entry.get("applyUrl") or "").strip() or f"{url}/apply",
            description_text=description,
            board_slug=slug,
            req_id=extract_req_id(url),
        )

    def fetch(self) -> list[Job]:
        payload = self._client.get_json(f"{BASE_URL}/{self.slug}", params={"mode": "json"})
        return self.parse(
            payload,
            slug=self.slug,
            company_name=self.company_name,
            company_tags=self.company_tags,
        )

    @staticmethod
    def board_exists(client: HttpClient, slug: str) -> tuple[bool, int, list[dict]]:
        """Probe a slug for `discover`. A missing board returns `{"ok": false}`, not a list."""
        try:
            payload = client.get_json(f"{BASE_URL}/{slug}", params={"mode": "json"})
        except (httpx.HTTPError, ValueError):
            return False, 0, []
        if not isinstance(payload, list):
            return False, 0, []
        return True, len(payload), payload[:3]
