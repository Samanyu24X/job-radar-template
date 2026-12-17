"""Shared test fixtures.

Everything here is offline. The fixture JSON files are real responses captured from the
live Greenhouse, Lever and Ashby APIs and trimmed, so the parsers are tested against the
shapes those APIs actually return rather than shapes we assumed.

No test in this suite makes a network call: sources are tested through their pure `parse()`
classmethods, and anything that would touch the network is not exercised.
"""

from __future__ import annotations

import json
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from jobradar.config import Settings, load_companies, load_profile, load_settings
from jobradar.models import (
    DateTrust,
    Job,
    Source,
    extract_req_id,
    make_fingerprint,
    make_job_id,
)

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG_DIR = Path(__file__).parent.parent / "config"
#: The profile and resumes the suite runs against. Deliberately NOT the real
#: `config/profile.md`: a fresh clone has no real profile, and the suite must pass
#: before anyone has run setup. It also means editing your own resume can never
#: break a test.
PROFILE_DIR = FIXTURES / "config"
#: A location the shipped settings.yaml counts as preferred, so tests that are not about
#: location semantics aren't quietly filtered out when someone retunes the city list.
#: Tests that ARE about location pass their own value.
PREFERRED_CITY = load_settings(CONFIG_DIR).filters.locations.preferred[0]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Make "no live network calls in pytest" (SPEC §9.1) enforced, not just intended.

    Any accidental real connection raises instead of silently making the suite slow,
    flaky and dependent on someone else's uptime.
    """

    def blocked(*args, **kwargs):
        raise AssertionError(
            "A test tried to open a network connection. Tests must use recorded "
            "fixtures — add one to tests/fixtures/ instead."
        )

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def load_fixture(*parts: str):
    with (FIXTURES.joinpath(*parts)).open() as f:
        return json.load(f)


@pytest.fixture
def greenhouse_payload():
    return load_fixture("greenhouse", "anthropic_jobs.json")


@pytest.fixture
def lever_payload():
    return load_fixture("lever", "dexterity_postings.json")


@pytest.fixture
def ashby_payload():
    return load_fixture("ashby", "abridge_board.json")


@pytest.fixture
def ashby_edge_payload():
    return load_fixture("ashby", "edge_cases.json")


@pytest.fixture
def settings() -> Settings:
    """The project's real settings.yaml — tests should fail if it stops validating."""
    return load_settings(CONFIG_DIR)


@pytest.fixture
def companies():
    return load_companies(CONFIG_DIR)


@pytest.fixture
def profile():
    return load_profile(PROFILE_DIR, load_settings(CONFIG_DIR).resumes)


@pytest.fixture
def now() -> datetime:
    return datetime(2026, 11, 20, 15, 0, tzinfo=timezone.utc)


def make_job(
    *,
    source: Source = Source.GREENHOUSE,
    source_id: str = "1",
    company: str = "Acme",
    title: str = "Software Engineer, New Grad",
    location: str = "",
    days_old: float | None = 1,
    date_trust: DateTrust | None = None,
    description: str = "x" * 500,
    comp_min: float | None = None,
    comp_max: float | None = None,
    is_remote: bool = False,
    is_us: bool | None = True,
    first_seen_days_ago: float = 0,
    url: str | None = None,
    apply_url: str | None = None,
    now_: datetime | None = None,
) -> Job:
    """Build a Job for tests, dated relative to a fixed `now`."""
    location = location or PREFERRED_CITY
    base = now_ or datetime(2026, 11, 20, 15, 0, tzinfo=timezone.utc)
    posted = base - timedelta(days=days_old) if days_old is not None else None
    if date_trust is None:
        date_trust = DateTrust.EXACT if posted else DateTrust.UNKNOWN
    return Job(
        id=make_job_id(source, source_id),
        source=source,
        source_id=source_id,
        fingerprint=make_fingerprint(company, title, location),
        company=company,
        title=title,
        location_raw=location,
        locations=[location] if location else [],
        is_remote=is_remote,
        is_us=is_us,
        posted_at=posted,
        posted_at_source="first_published" if posted else None,
        date_trust=date_trust,
        first_seen_at=base - timedelta(days=first_seen_days_ago),
        comp_min=comp_min,
        comp_max=comp_max,
        comp_text=f"${comp_min:,.0f} – ${comp_max:,.0f}" if comp_min and comp_max else None,
        url=url or f"https://example.com/jobs/{source_id}",
        apply_url=apply_url,
        req_id=extract_req_id(url, apply_url),
        description_text=description,
    )


@pytest.fixture
def job_factory():
    return make_job
