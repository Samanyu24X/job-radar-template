"""JSearch (Google-for-Jobs aggregator) — covers big companies on Workday/custom portals.

**What is verified and what is not.** The parameters and the job-object field names below
come from the published JSearch documentation (the Apify-hosted mirror, which states it runs
the same API with the same endpoints, parameters and output as the RapidAPI and OpenWeb
Ninja versions). Verified: the search path `/search-v2`, cursor-based pagination (`cursor`
plus `num_pages`, *not* a `page` number), `work_from_home` rather than `remote_jobs_only`,
and the job fields used here.

Not verified: the base URL, the auth header name, and the exact response envelope.
OpenWeb Ninja's reference lives behind an account login and the RapidAPI page is
JavaScript-only, so none of the three are quotable from public docs. Rather than guess them
into code, they are **config values** (`jsearch.providers.*` in settings.yaml) and
`jobradar jsearch-check` confirms them against the live API using exactly one request.
`parse()` is also tolerant about where the job array sits and says what it actually found,
so a wrong guess fails with a useful message instead of a bare KeyError.

Dates here are `FUZZY` (DESIGN.md §1): aggregator timestamps reflect when the posting was
indexed or re-listed, so a month-old job that was reposted today looks new. A company board
record for the same job always wins the date.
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
from ..normalize import (
    html_to_text,
    is_us_location,
    parse_epoch,
    parse_iso_datetime,
    split_locations,
)
from .base import HttpClient, JobSource

#: Candidate locations for the jobs array in the response envelope, best guess first.
#: The published docs reference `data.cursor`, implying a top-level `data`; the Apify
#: mirror's own example nests results under `dataResults.jobs`.
_ENVELOPE_PATHS: tuple[tuple[str, ...], ...] = (
    ("data",),
    ("data", "jobs"),
    ("dataResults", "jobs"),
    ("jobs",),
    ("results",),
)

#: Fields that identify a dict as a JSearch job object, for envelope sniffing.
_JOB_MARKERS = ("job_id", "job_title", "employer_name")


class JSearchContractError(RuntimeError):
    """The response didn't look like JSearch. Carries what was actually received."""


def find_jobs_array(payload: Any) -> tuple[list[dict], str]:
    """Locate the jobs array in a response. Returns `(jobs, path_description)`.

    Tolerant on purpose: the envelope is the one part of the contract that could not be
    verified from public docs, so a mismatch should produce a message naming the keys that
    were actually present rather than an exception from the middle of a parser.
    """
    if isinstance(payload, list):
        return [j for j in payload if isinstance(j, dict)], "(top-level array)"

    if not isinstance(payload, dict):
        raise JSearchContractError(
            f"expected a JSON object or array, got {type(payload).__name__}"
        )

    for path in _ENVELOPE_PATHS:
        node: Any = payload
        for key in path:
            if not isinstance(node, dict) or key not in node:
                node = None
                break
            node = node[key]
        if isinstance(node, list):
            dicts = [j for j in node if isinstance(j, dict)]
            if not dicts or any(
                any(m in j for m in _JOB_MARKERS) for j in dicts
            ):
                return dicts, ".".join(path)

    # Last resort: any list of job-shaped dicts anywhere one level down.
    for key, value in payload.items():
        if (
            isinstance(value, list)
            and value
            and isinstance(value[0], dict)
            and any(m in value[0] for m in _JOB_MARKERS)
        ):
            return [j for j in value if isinstance(j, dict)], key

    raise JSearchContractError(
        "couldn't find a jobs array in the response. Top-level keys were: "
        f"{sorted(payload.keys())}. Set jsearch.providers.<name>.jobs_path in "
        "settings.yaml to the right path, or run `jobradar jsearch-check --raw` "
        "to inspect the envelope."
    )


class JSearchSource(JobSource):
    source = Source.JSEARCH

    def __init__(
        self,
        provider: Any,
        api_key: str,
        *,
        company_tags: dict[str, list[CompanyTag]] | None = None,
        client: HttpClient | None = None,
    ) -> None:
        self.provider = provider
        self.api_key = api_key
        self.company_tags = company_tags or {}
        self._client = client or HttpClient()

    # ------------------------------------------------------------------ parsing

    @classmethod
    def parse(
        cls,
        payload: Any,
        *,
        company_tags: dict[str, list[CompanyTag]] | None = None,
        jobs_path: str | None = None,
        **_: Any,
    ) -> list[Job]:
        if jobs_path:
            node: Any = payload
            for key in jobs_path.split("."):
                node = (node or {}).get(key) if isinstance(node, dict) else None
            entries = [j for j in (node or []) if isinstance(j, dict)]
        else:
            entries, _found = find_jobs_array(payload)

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

        source_id = str(entry.get("job_id") or "")
        title = (entry.get("job_title") or "").strip()
        company = (entry.get("employer_name") or "").strip()
        if not source_id or not title or not company:
            return None

        # Location: prefer the preformatted string, else assemble from the parts.
        location_raw = (entry.get("job_location") or "").strip()
        if not location_raw:
            parts = [
                str(entry.get(k) or "").strip()
                for k in ("job_city", "job_state", "job_country")
            ]
            location_raw = ", ".join(p for p in parts if p)

        is_remote = bool(entry.get("job_is_remote"))
        if is_remote and not location_raw:
            location_raw = "Remote"

        description = (entry.get("job_description") or "").strip()
        if "<" in description and ">" in description:
            description = html_to_text(description)

        # Three date fields are documented; prefer the machine-readable ones. The relative
        # string ("2 days ago") is only a fallback hint and is never parsed into a date.
        posted_at = parse_iso_datetime(entry.get("job_posted_at_datetime_utc"))
        posted_field = "job_posted_at_datetime_utc" if posted_at else None
        if posted_at is None:
            posted_at = parse_epoch(entry.get("job_posted_at_timestamp"), unit="s")
            posted_field = "job_posted_at_timestamp" if posted_at else None

        comp_min = _as_salary(entry.get("job_min_salary"))
        comp_max = _as_salary(entry.get("job_max_salary"))
        comp_text = None
        period = str(entry.get("job_salary_period") or "").upper()
        if period and period not in {"YEAR", "YEARLY", "ANNUM", ""}:
            # Hourly/monthly figures are not annual base salaries; the comp-floor filter
            # would misfire on them.
            comp_min = comp_max = None
        if comp_min or comp_max:
            lo = comp_min or comp_max
            hi = comp_max or comp_min
            comp_text = f"${lo:,.0f} – ${hi:,.0f}" if hi and lo and hi > lo else f"${lo:,.0f}"
        elif entry.get("job_salary"):
            comp_text = str(entry["job_salary"])

        apply_url = (entry.get("job_apply_link") or "").strip()
        url = apply_url or (entry.get("job_google_link") or "").strip()
        if not url:
            return None

        tags = (company_tags or {}).get(normalize_company(company), [])

        return Job(
            id=make_job_id(Source.JSEARCH, source_id),
            source=Source.JSEARCH,
            source_id=source_id,
            fingerprint=make_fingerprint(company, title, location_raw),
            company=company,
            company_tags=list(tags),
            title=title,
            location_raw=location_raw,
            locations=split_locations(location_raw),
            is_remote=is_remote,
            is_us=is_us_location(location_raw),
            posted_at=posted_at,
            posted_at_source=posted_field,
            # Aggregator dates reflect indexing/re-listing, not publication.
            date_trust=DateTrust.FUZZY if posted_at else DateTrust.UNKNOWN,
            comp_min=comp_min,
            comp_max=comp_max,
            comp_text=comp_text,
            url=url,
            apply_url=apply_url or None,
            description_text=description,
            req_id=extract_req_id(url, apply_url),
        )

    # ------------------------------------------------------------------ fetching

    def _request(self, params: dict[str, Any]) -> Any:
        p = self.provider
        headers = {p.auth_header: self.api_key}
        if p.extra_headers:
            headers.update(p.extra_headers)
        return self._client.get_json(
            f"{p.base_url.rstrip('/')}/{p.search_path.lstrip('/')}",
            params=params,
            headers=headers,
        )

    def search(
        self,
        query: str,
        *,
        date_posted: str = "week",
        country: str = "us",
        num_pages: int = 1,
    ) -> list[Job]:
        """One search request. The caller must have already charged the budget."""
        payload = self._request({
            "query": query,
            "date_posted": date_posted,
            "country": country,
            "num_pages": num_pages,
        })
        return self.parse(
            payload,
            company_tags=self.company_tags,
            jobs_path=self.provider.jobs_path or None,
        )

    def fetch(self) -> list[Job]:
        raise NotImplementedError(
            "JSearch requests are budgeted: build queries with jobradar.budget and call "
            "search() per planned request so each one is metered."
        )


def _as_salary(value: Any) -> float | None:
    """Coerce a salary field to an annual figure, ignoring implausible values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return amount if 30_000 <= amount <= 1_500_000 else None


def employer_query(company: str) -> str:
    """The employer query for an `ats: other` company."""
    return f"{company} new grad software engineer"
