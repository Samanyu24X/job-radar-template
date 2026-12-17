"""Shared HTTP plumbing and the source interface.

The split that matters: every source has a pure `parse()` classmethod that turns a payload
into `Job`s with no I/O at all, and a `fetch()` that does the network call and hands the
payload to `parse()`. Tests only ever touch `parse()` on recorded fixtures, which is what
makes "no live network in pytest" (CLAUDE.md) structurally true rather than a convention
someone has to remember.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from ..models import Job, Source

logger = logging.getLogger(__name__)

USER_AGENT = "JobRadar/0.1 (personal job-search tool)"

#: Politeness cap for public board APIs (: "≤ 2 req/s, proper User-Agent").
MAX_REQUESTS_PER_SECOND = 2.0
_RETRY_STATUSES = {429, 500, 502, 503, 504}


class RateLimiter:
    """Simple blocking rate limiter shared across all board requests."""

    def __init__(self, max_per_second: float = MAX_REQUESTS_PER_SECOND) -> None:
        self._min_interval = 1.0 / max_per_second if max_per_second > 0 else 0.0
        self._last = 0.0

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last = time.monotonic()


class HttpClient:
    """A thin httpx wrapper with the project's User-Agent, rate limit and retries."""

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        max_per_second: float = MAX_REQUESTS_PER_SECOND,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self._limiter = RateLimiter(max_per_second)
        self._max_retries = max_retries
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )

    def get_json(self, url: str, **kwargs: Any) -> Any:
        """GET and parse JSON, retrying transient failures with backoff.

        Raises `httpx.HTTPStatusError` on a non-retryable status (404 included — callers
        use that to tell "no such board" from "board is broken").
        """
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            self._limiter.wait()
            try:
                response = self._client.get(url, **kwargs)
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt < self._max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                raise

            if response.status_code in _RETRY_STATUSES and attempt < self._max_retries - 1:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if (retry_after or "").isdigit() else 2**attempt
                logger.debug("%s -> %s, retrying in %.0fs", url, response.status_code, delay)
                time.sleep(delay)
                continue

            response.raise_for_status()
            return response.json()

        if last_exc:
            raise last_exc
        raise RuntimeError(f"failed to GET {url}")

    def head_ok(self, url: str) -> bool:
        self._limiter.wait()
        try:
            return self._client.head(url).status_code == 200
        except httpx.RequestError:
            return False

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class JobSource(ABC):
    """One job source for one target (a company board, a feed, a query)."""

    source: Source

    @classmethod
    @abstractmethod
    def parse(cls, payload: Any, **context: Any) -> list[Job]:
        """Pure: payload -> Jobs. No network, no clock-dependent behavior beyond `first_seen_at`."""

    @abstractmethod
    def fetch(self) -> list[Job]:
        """Perform the network call(s) and return normalized jobs."""
