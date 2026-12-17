"""Persistent state: which jobs have been seen, which were emailed, monthly spend.

**The central rule: a dry run must never consume a job.**

Digest eligibility is "not *emailed*", never "not *seen*". That distinction is what makes
the pipeline safe to re-run:

  - `first_seen_at` is recorded on any run, dry or not. It is what the unknown-date
    freshness fallback and the lookback window measure from, and recording it is harmless.
  - Only an actual send calls `mark_emailed`. A `--dry-run`, a crash, or a run that stops at
    the monthly spend cap leaves every job still eligible tomorrow.

If eligibility were "not seen", one dry run would silently swallow a day of postings — they
would be in state, so never shown again, but no email would ever have mentioned them.

The file is written with sorted keys and 2-space indent because the GitHub Actions workflow
commits it back after every run, and a diffable file makes those commits reviewable.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import SEEN_STATUSES, Job, Status

STATE_VERSION = 1
PRUNE_AFTER_DAYS = 90


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


@dataclass
class JobRecord:
    """One job's history. `status` drives eligibility; everything else is for reporting."""

    job_id: str
    fingerprint: str
    company: str = ""
    title: str = ""
    url: str = ""
    status: str = Status.NEW
    first_seen_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_seen_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    emailed_at: datetime | None = None
    score: float | None = None
    posted_at: datetime | None = None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "job_id": self.job_id,
            "fingerprint": self.fingerprint,
            "company": self.company,
            "title": self.title,
            "url": self.url,
            "status": str(self.status),
            "first_seen_at": _iso(self.first_seen_at),
            "last_seen_at": _iso(self.last_seen_at),
        }
        if self.emailed_at:
            d["emailed_at"] = _iso(self.emailed_at)
        if self.score is not None:
            d["score"] = self.score
        if self.posted_at:
            d["posted_at"] = _iso(self.posted_at)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> JobRecord:
        now = datetime.now(timezone.utc)
        return cls(
            job_id=d.get("job_id", ""),
            fingerprint=d.get("fingerprint", ""),
            company=d.get("company", ""),
            title=d.get("title", ""),
            url=d.get("url", ""),
            status=d.get("status", Status.NEW),
            first_seen_at=_parse_dt(d.get("first_seen_at")) or now,
            last_seen_at=_parse_dt(d.get("last_seen_at")) or now,
            emailed_at=_parse_dt(d.get("emailed_at")),
            score=d.get("score"),
            posted_at=_parse_dt(d.get("posted_at")),
        )


class State:
    """Load, query and save `data/state.json`."""

    def __init__(
        self,
        path: Path,
        jobs: dict[str, JobRecord] | None = None,
        spend: dict[str, float] | None = None,
        jsearch_requests: dict[str, int] | None = None,
        employer_last_queried: dict[str, datetime] | None = None,
        llm_calls: dict[str, int] | None = None,
        llm_estimated_usd: dict[str, float] | None = None,
        llm_tokens: dict[str, int] | None = None,
        screen_cache: dict[str, dict] | None = None,
        last_digest_sent: str | None = None,
        last_digest_sent_at: datetime | None = None,
    ) -> None:
        self.path = path
        self.jobs: dict[str, JobRecord] = jobs or {}
        self.monthly_spend: dict[str, float] = spend or {}
        #: JSearch requests used per month ("YYYY-MM" -> count). The free tier is a
        #: monthly allowance, so this — not the per-run cap — is the real constraint.
        self.jsearch_requests: dict[str, int] = jsearch_requests or {}
        #: When each `ats: other` company was last sent as an employer query. Drives the
        #: least-recently-queried rotation, so 22 companies cost ~2 requests/day instead
        #: of 22.
        self.employer_last_queried: dict[str, datetime] = employer_last_queried or {}
        #: LLM calls per month. This — not dollars — is the meaningful usage number on a
        #: Claude subscription, which meters request volume rather than tokens billed.
        self.llm_calls: dict[str, int] = llm_calls or {}
        #: The CLI's client-side estimate of equivalent API cost, per month. On the
        #: subscription backend NOTHING is billed from this; it is recorded so the real
        #: numbers can inform the cap and a future backend decision.
        self.llm_estimated_usd: dict[str, float] = llm_estimated_usd or {}
        #: Total tokens (in + out + cache) per month, for the same reason.
        self.llm_tokens: dict[str, int] = llm_tokens or {}
        #: Cached stage-1 results, keyed by job id. This is what makes steady-state
        #: usage small: a job already screened is not screened again, so after the
        #: cold start the only LLM work is genuinely new or edited postings.
        #: Each entry carries the content hash and screen_version that produced it, so a
        #: re-posted or re-worded job, or a prompt change, re-screens exactly once.
        #: Stored as plain dicts to keep this module free of a screen.py import.
        self.screen_cache: dict[str, dict] = screen_cache or {}
        #: Local date (YYYY-MM-DD) of the last digest actually sent. Human-readable; the
        #: timestamp below is what the due check actually uses.
        self.last_digest_sent: str | None = last_digest_sent
        #: When the last digest went out. The due check is "has it been long enough",
        #: not "is it the right hour" — GitHub Actions cron fires late routinely (ours
        #: ran ~6 hours late), and a time window turns a late cron into no digest at all.
        self.last_digest_sent_at: datetime | None = last_digest_sent_at

    # ------------------------------------------------------------- load / save

    @classmethod
    def load(cls, path: Path) -> State:
        """Load state, tolerating a missing or corrupt file.

        A corrupt state file must not stop the morning run: it is rebuilt empty, which at
        worst re-shows some jobs. Losing the run entirely would be worse.
        """
        if not path.exists():
            return cls(path)
        try:
            raw = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return cls(path)

        jobs = {
            rec.job_id: rec
            for rec in (JobRecord.from_dict(d) for d in raw.get("jobs", []))
            if rec.job_id
        }
        spend = {
            str(k): float(v)
            for k, v in (raw.get("monthly_spend") or {}).items()
            if isinstance(v, (int, float))
        }
        requests = {
            str(k): int(v)
            for k, v in (raw.get("jsearch_requests") or {}).items()
            if isinstance(v, (int, float))
        }
        last_queried: dict[str, datetime] = {}
        for name, value in (raw.get("employer_last_queried") or {}).items():
            parsed = _parse_dt(value)
            if parsed:
                last_queried[str(name)] = parsed
        llm_calls = {
            str(k): int(v) for k, v in (raw.get("llm_calls") or {}).items()
            if isinstance(v, (int, float))
        }
        llm_usd = {
            str(k): float(v) for k, v in (raw.get("llm_estimated_usd") or {}).items()
            if isinstance(v, (int, float))
        }
        llm_tokens = {
            str(k): int(v) for k, v in (raw.get("llm_tokens") or {}).items()
            if isinstance(v, (int, float))
        }
        screen_cache = {
            str(k): v for k, v in (raw.get("screen_cache") or {}).items()
            if isinstance(v, dict)
        }
        return cls(
            path, jobs, spend, requests, last_queried, llm_calls, llm_usd, llm_tokens,
            screen_cache, raw.get("last_digest_sent") or None,
            _parse_dt(raw.get("last_digest_sent_at")),
        )

    def save(self) -> None:
        """Atomically write state. Sorted + indented so Actions commit-backs diff cleanly."""
        payload = {
            "version": STATE_VERSION,
            "updated_at": _iso(datetime.now(timezone.utc)),
            "monthly_spend": dict(sorted(self.monthly_spend.items())),
            "jsearch_requests": dict(sorted(self.jsearch_requests.items())),
            "llm_calls": dict(sorted(self.llm_calls.items())),
            "llm_estimated_usd": {
                k: round(v, 4) for k, v in sorted(self.llm_estimated_usd.items())
            },
            "llm_tokens": dict(sorted(self.llm_tokens.items())),
            "screen_cache": dict(sorted(self.screen_cache.items())),
            "last_digest_sent": self.last_digest_sent,
            "last_digest_sent_at": (
                _iso(self.last_digest_sent_at) if self.last_digest_sent_at else None
            ),
            "employer_last_queried": {
                name: _iso(when)
                for name, when in sorted(self.employer_last_queried.items())
            },
            "jobs": [
                rec.to_dict()
                for rec in sorted(self.jobs.values(), key=lambda r: r.job_id)
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------- queries

    @property
    def emailed_ids(self) -> set[str]:
        """Job ids already presented to the user, or acted on. The suppression set.

        Includes SHOWN: a worth-a-look one-liner you read is still a job you've seen.
        """
        return {
            r.job_id for r in self.jobs.values() if r.status in SEEN_STATUSES
        }

    @property
    def emailed_fingerprints(self) -> set[str]:
        """Cross-source suppression: the same job from another feed is still the same job."""
        return {
            r.fingerprint for r in self.jobs.values()
            if r.fingerprint and r.status in SEEN_STATUSES
        }

    def is_eligible(self, job: Job) -> bool:
        """Eligible unless it has been emailed (or applied/skipped) before."""
        return (
            job.id not in self.emailed_ids
            and job.fingerprint not in self.emailed_fingerprints
        )

    def get(self, job_id: str) -> JobRecord | None:
        return self.jobs.get(job_id)

    def find(self, job_id_prefix: str) -> JobRecord | None:
        """Look up by full id or unique prefix, so you can paste a short id from the email."""
        if job_id_prefix in self.jobs:
            return self.jobs[job_id_prefix]
        hits = [r for jid, r in self.jobs.items() if jid.startswith(job_id_prefix)]
        return hits[0] if len(hits) == 1 else None

    # ------------------------------------------------------------- mutation

    def record_seen(self, jobs: list[Job]) -> None:
        """Record that these jobs exist. Safe on any run, dry or not.

        `first_seen_at` is never overwritten — it is the anchor for the lookback window and
        for the unknown-date freshness fallback, so moving it would make an old job look
        new every single day.
        """
        now = datetime.now(timezone.utc)
        for job in jobs:
            existing = self.jobs.get(job.id)
            if existing is None:
                self.jobs[job.id] = JobRecord(
                    job_id=job.id,
                    fingerprint=job.fingerprint,
                    company=job.company,
                    title=job.title,
                    url=job.url,
                    status=Status.NEW,
                    first_seen_at=job.first_seen_at or now,
                    last_seen_at=now,
                    posted_at=job.posted_at,
                )
            else:
                existing.last_seen_at = now
                existing.fingerprint = existing.fingerprint or job.fingerprint
                existing.url = existing.url or job.url
                if existing.posted_at is None:
                    existing.posted_at = job.posted_at

    def sync_first_seen(self, jobs: list[Job]) -> list[Job]:
        """Stamp jobs with the `first_seen_at` already on record.

        Without this, every run would treat a known-but-unemailed job as brand new, and the
        unknown-date freshness fallback would always say "first seen today".
        """
        out: list[Job] = []
        for job in jobs:
            record = self.jobs.get(job.id)
            if record is not None and record.first_seen_at < job.first_seen_at:
                job = job.model_copy(update={"first_seen_at": record.first_seen_at})
            out.append(job)
        return out

    def mark_emailed(self, jobs: list[Job], scores: dict[str, float] | None = None) -> None:
        """Mark jobs as sent. Call this ONLY after a digest actually goes out."""
        now = datetime.now(timezone.utc)
        scores = scores or {}
        for job in jobs:
            record = self.jobs.get(job.id)
            if record is None:
                self.record_seen([job])
                record = self.jobs[job.id]
            record.status = Status.EMAILED
            record.emailed_at = now
            if job.id in scores:
                record.score = scores[job.id]

    def mark_shown(self, jobs: list[Job], scores: dict[str, float] | None = None) -> None:
        """Mark jobs as shown as worth-a-look one-liners. Call only after a real send.

        Suppresses them from later digests just like EMAILED — the status records how the
        job was presented, not whether it counts as seen.
        """
        now = datetime.now(timezone.utc)
        scores = scores or {}
        for job in jobs:
            record = self.jobs.get(job.id)
            if record is None:
                self.record_seen([job])
                record = self.jobs[job.id]
            # Never downgrade a job that already had a full card.
            if record.status in {Status.EMAILED, Status.APPLIED}:
                continue
            record.status = Status.SHOWN
            record.emailed_at = now
            if job.id in scores:
                record.score = scores[job.id]

    def mark(self, job_id_prefix: str, status: str) -> JobRecord | None:
        record = self.find(job_id_prefix)
        if record is None:
            return None
        record.status = status
        if status == Status.NEW:
            # Back in circulation: clear the presentation stamp so it reads as unseen.
            record.emailed_at = None
        return record

    # ------------------------------------------------------------- spend

    @staticmethod
    def _month_key(when: datetime | None = None) -> str:
        return (when or datetime.now(timezone.utc)).strftime("%Y-%m")

    def spend_this_month(self, when: datetime | None = None) -> float:
        return self.monthly_spend.get(self._month_key(when), 0.0)

    def add_spend(self, amount_usd: float, when: datetime | None = None) -> float:
        key = self._month_key(when)
        self.monthly_spend[key] = round(self.monthly_spend.get(key, 0.0) + amount_usd, 6)
        return self.monthly_spend[key]

    def budget_remaining(self, max_monthly_usd: float, when: datetime | None = None) -> float:
        return max(0.0, max_monthly_usd - self.spend_this_month(when))

    # ------------------------------------------------------------- JSearch requests

    def jsearch_used_this_month(self, when: datetime | None = None) -> int:
        """JSearch requests already spent this calendar month."""
        return self.jsearch_requests.get(self._month_key(when), 0)

    def add_jsearch_requests(self, count: int = 1, when: datetime | None = None) -> int:
        """Record JSearch requests as spent. Call this when a request is actually made.

        Recorded even on a failed request, because a failed call still counts against the
        provider's quota.
        """
        if count <= 0:
            return self.jsearch_used_this_month(when)
        key = self._month_key(when)
        self.jsearch_requests[key] = self.jsearch_requests.get(key, 0) + count
        return self.jsearch_requests[key]

    def jsearch_remaining_this_month(
        self, max_per_month: int, when: datetime | None = None
    ) -> int:
        return max(0, max_per_month - self.jsearch_used_this_month(when))

    # ------------------------------------------------------------- LLM usage

    def llm_calls_this_month(self, when: datetime | None = None) -> int:
        return self.llm_calls.get(self._month_key(when), 0)

    def llm_estimated_usd_this_month(self, when: datetime | None = None) -> float:
        return self.llm_estimated_usd.get(self._month_key(when), 0.0)

    def llm_tokens_this_month(self, when: datetime | None = None) -> int:
        return self.llm_tokens.get(self._month_key(when), 0)

    def record_llm_call(
        self,
        *,
        estimated_usd: float = 0.0,
        tokens: int = 0,
        calls: int = 1,
        when: datetime | None = None,
    ) -> None:
        """Record one completed LLM call.

        Recorded even when the call failed after reaching the model, because a failed call
        still consumed subscription usage.
        """
        key = self._month_key(when)
        self.llm_calls[key] = self.llm_calls.get(key, 0) + max(0, calls)
        if estimated_usd:
            self.llm_estimated_usd[key] = round(
                self.llm_estimated_usd.get(key, 0.0) + estimated_usd, 6
            )
        if tokens:
            self.llm_tokens[key] = self.llm_tokens.get(key, 0) + max(0, tokens)

    def llm_calls_remaining_this_month(
        self, max_calls_per_month: int, when: datetime | None = None
    ) -> int:
        return max(0, max_calls_per_month - self.llm_calls_this_month(when))

    # ------------------------------------------------------------- digest schedule

    def digest_sent_today(self, local_date: str) -> bool:
        return self.last_digest_sent == local_date

    def record_digest_sent(
        self, local_date: str, when: datetime | None = None
    ) -> None:
        self.last_digest_sent = local_date
        self.last_digest_sent_at = when or datetime.now(timezone.utc)

    def hours_since_digest(self, now: datetime | None = None) -> float | None:
        """Hours since the last digest, or None if none was ever sent."""
        if self.last_digest_sent_at is None:
            return None
        delta = (now or datetime.now(timezone.utc)) - self.last_digest_sent_at
        return delta.total_seconds() / 3600.0

    # ------------------------------------------------------------- screen cache

    def cached_screen(
        self, job_id: str, content_hash: str, screen_version: int
    ) -> dict | None:
        """A reusable stage-1 result for this job, or None.

        A miss on either the content hash or the screen version is deliberate: the hash
        catches a posting that was edited or re-posted with different text, and the
        version catches a prompt or scoring change that makes every stored result stale.
        """
        entry = self.screen_cache.get(job_id)
        if not entry:
            return None
        if entry.get("content_hash") != content_hash:
            return None
        if int(entry.get("screen_version") or 0) != int(screen_version):
            return None
        result = entry.get("result")
        return result if isinstance(result, dict) else None

    def record_screen(
        self,
        job_id: str,
        content_hash: str,
        screen_version: int,
        result: dict,
        *,
        when: datetime | None = None,
    ) -> None:
        self.screen_cache[job_id] = {
            "content_hash": content_hash,
            "screen_version": int(screen_version),
            "screened_at": _iso(when or datetime.now(timezone.utc)),
            "result": result,
        }

    def prune_screen_cache(self, keep_versions: set[int] | None = None) -> int:
        """Drop cached screens for jobs no longer in state, and for old versions.

        Without this the cache grows forever: it is keyed by job id, and ids leave state
        after the 90-day prune.
        """
        stale = [
            jid for jid, entry in self.screen_cache.items()
            if jid not in self.jobs
            or (
                keep_versions is not None
                and int(entry.get("screen_version") or 0) not in keep_versions
            )
        ]
        for jid in stale:
            del self.screen_cache[jid]
        return len(stale)

    # ------------------------------------------------------------- employer rotation

    def employer_rotation(self, companies: list[str], count: int) -> list[str]:
        """The next `count` companies to send as employer queries, oldest first.

        Never-queried companies sort first (they have no timestamp), so a newly added
        company is picked up on the next run rather than waiting out the whole cycle.
        Ties break alphabetically to keep the order deterministic and testable.
        """
        if count <= 0 or not companies:
            return []
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        ordered = sorted(
            companies,
            key=lambda name: (self.employer_last_queried.get(name, epoch), name),
        )
        return ordered[:count]

    def mark_employer_queried(
        self, companies: list[str], when: datetime | None = None
    ) -> None:
        stamp = when or datetime.now(timezone.utc)
        for name in companies:
            self.employer_last_queried[name] = stamp

    def employer_rotation_lag_days(
        self, companies: list[str], when: datetime | None = None
    ) -> float | None:
        """How long ago the least-recently-queried company was queried.

        Reported in the digest footer: if this creeps up, the rotation is too slow for the
        number of `ats: other` companies and the per-run allocation needs raising.
        """
        if not companies:
            return None
        now = when or datetime.now(timezone.utc)
        stamps = [self.employer_last_queried.get(name) for name in companies]
        if any(s is None for s in stamps):
            return None
        oldest = min(s for s in stamps if s is not None)
        return (now - oldest).total_seconds() / 86400.0

    # ------------------------------------------------------------- maintenance

    def prune(self, older_than_days: int = PRUNE_AFTER_DAYS) -> int:
        """Drop records last seen more than N days ago."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        stale = [
            jid for jid, rec in self.jobs.items()
            if rec.last_seen_at < cutoff and rec.status != Status.APPLIED
        ]
        for jid in stale:
            del self.jobs[jid]
        self.prune_screen_cache()
        return len(stale)

    def counts_by_status(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for rec in self.jobs.values():
            out[str(rec.status)] = out.get(str(rec.status), 0) + 1
        return dict(sorted(out.items()))
