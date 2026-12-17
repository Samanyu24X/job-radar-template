"""Ashby public job posting API.

    https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true

Returns `{"apiVersion": ..., "jobs": [...]}` with full descriptions in one request.
Verified fields: `publishedAt` (ISO), `descriptionPlain`, `descriptionHtml`, `compensation`,
`isRemote`, `isListed`, `location`, `secondaryLocations`, `address`, `employmentType`,
`jobUrl`, `applyUrl`.

Two quirks found by probing the live API:

1. **Slugs are case-sensitive.** `Abridge` works, `abridge` 404s; `Openevidence` works,
   `OpenEvidence` does not. `discover` therefore tries case variants.
2. **`isListed: false` postings exist** and are unlisted/internal — they are dropped here so
   they can never reach the digest.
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

BASE_URL = "https://api.ashbyhq.com/posting-api/job-board"


class AshbySource(JobSource):
    source = Source.ASHBY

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

        # Unlisted postings must never reach the digest.
        if entry.get("isListed") is False:
            return None

        source_id = str(entry.get("id") or "")
        title = (entry.get("title") or "").strip()
        if not source_id or not title:
            return None

        company = company_name or slug

        primary = (entry.get("location") or "").strip()
        secondary = entry.get("secondaryLocations") or []
        extra_locs: list[str] = []
        for loc in secondary if isinstance(secondary, list) else []:
            if isinstance(loc, dict):
                name = (loc.get("location") or loc.get("name") or "").strip()
            else:
                name = str(loc).strip()
            if name:
                extra_locs.append(name)

        # `location` is often an office nickname ("SF Office"); `address` carries the real
        # city/region, which the US and preferred-location filters need.
        address = entry.get("address") or {}
        address_bits: list[str] = []
        if isinstance(address, dict):
            postal = address.get("postalAddress") or {}
            if isinstance(postal, dict):
                region = postal.get("addressRegion")
                locality = postal.get("addressLocality")
                country = postal.get("addressCountry")
                address_bits = [
                    str(x).strip() for x in (locality, region, country) if str(x or "").strip()
                ]

        location_parts = [p for p in [primary, *extra_locs] if p]
        location_raw = " | ".join(location_parts)
        location_for_geo = ", ".join(address_bits) if address_bits else location_raw

        description = (
            (entry.get("descriptionPlain") or "").strip()
            or html_to_text(entry.get("descriptionHtml"))
        )

        posted_at = parse_iso_datetime(entry.get("publishedAt")) or parse_iso_datetime(
            entry.get("updatedAt")
        )
        posted_field = "publishedAt" if entry.get("publishedAt") else (
            "updatedAt" if posted_at else None
        )

        comp_min, comp_max, comp_text = comp_from_structured(entry.get("compensation"))
        if comp_min is None and description:
            comp_min, comp_max, comp_text = parse_comp(description)

        us = is_us_location(location_for_geo)
        if us is None and location_for_geo != location_raw:
            us = is_us_location(location_raw)

        url = (entry.get("jobUrl") or "").strip() or (
            f"https://jobs.ashbyhq.com/{slug}/{source_id}"
        )

        return Job(
            id=make_job_id(Source.ASHBY, source_id),
            source=Source.ASHBY,
            source_id=source_id,
            fingerprint=make_fingerprint(company, title, location_for_geo or location_raw),
            company=company,
            company_tags=company_tags or [],
            title=title,
            location_raw=location_raw or location_for_geo,
            locations=split_locations(location_raw) or [location_for_geo] if location_for_geo
            else [],
            is_remote=is_remote(
                f"{location_raw} {location_for_geo}",
                workplace_type=(entry.get("workplaceType") or "").strip() or None,
                explicit=entry.get("isRemote") if isinstance(entry.get("isRemote"), bool)
                else None,
            ),
            is_us=us,
            posted_at=posted_at,
            posted_at_source=posted_field,
            date_trust=DateTrust.EXACT if posted_at else DateTrust.UNKNOWN,
            comp_min=comp_min,
            comp_max=comp_max,
            comp_text=comp_text,
            url=url,
            apply_url=(entry.get("applyUrl") or "").strip() or f"{url}/application",
            description_text=description,
            board_slug=slug,
            req_id=extract_req_id(url),
        )

    def fetch(self) -> list[Job]:
        payload = self._client.get_json(
            f"{BASE_URL}/{self.slug}", params={"includeCompensation": "true"}
        )
        return self.parse(
            payload,
            slug=self.slug,
            company_name=self.company_name,
            company_tags=self.company_tags,
        )

    @staticmethod
    def board_exists(client: HttpClient, slug: str) -> tuple[bool, int, list[dict]]:
        """Probe a slug for `discover`. Remember: Ashby slugs are case-sensitive."""
        try:
            payload = client.get_json(f"{BASE_URL}/{slug}")
        except (httpx.HTTPError, ValueError):
            return False, 0, []
        if not isinstance(payload, dict) or "jobs" not in payload:
            return False, 0, []
        jobs = payload.get("jobs") or []
        return True, len(jobs), jobs[:3]
