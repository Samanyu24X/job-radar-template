"""Stage 1 — batched screening.

**Batching is the whole cost story on a subscription.** One call per job would be ~150
calls per run; at `screen_batch_size: 22` the same 150 jobs take 7. That is the difference
between a pipeline that fits inside a subscription's rate limits and one that doesn't, so
the batch is the unit of work here, not the job.

Three things keep the per-call overhead minimal, all of them verified CLI behavior:

* The profile and both resumes go in a **replaced** system prompt, identical on every call
  in a run, so the prompt prefix is stable and cacheable. Claude Code's own system prompt
  is replaced rather than appended to — it is a large coding prompt and pure overhead here.
* Tools are **off**. The call reads the prompt and returns JSON; it has no business
  touching the filesystem.
* Output is constrained by a **JSON Schema**, so there is no "please return only JSON"
  negotiation and no markdown fence to strip.

Every call is metered against `llm.usage` before it goes out, and recorded afterwards.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from .config import RESERVED_FLAGS, Profile, Settings
from .llm import LLMBackend, LLMError, LLMResult, UsageCapReached
from .llm_budget import BudgetStatus, budget_status
from .models import Job
from .state import State

logger = logging.getLogger(__name__)

#: Flags the screening model may set. Mirrors prompts/screen.md.
#: Flags the screener always emits. Code keys off these, so they are not configurable.
#: `heavy_travel` (>= 50% travel) keeps a job out of the daily email (see
#: scoring.select_for_email) but stays reachable in the backlog — a preference, not a
#: hard no.
OPERATIONAL_FLAGS = list(RESERVED_FLAGS)


def screen_flags(domain_flags: Sequence[str]) -> list[str]:
    """The full flag enum: the candidate's configured interest domains, then the fixed ones.

    Domains come from `interest_bonus.domains` in settings.yaml, so someone who cares about
    fintech or climate gets a flag for it without editing code.
    """
    return [*domain_flags, *OPERATIONAL_FLAGS]

#: Flags that keep a job out of the daily email without disqualifying it outright.
EMAIL_EXCLUDING_FLAGS = ("heavy_travel",)

DISQUALIFY_REASONS = [
    "unpaid_or_low_pay", "already_started", "internship", "non_engineering", "qa_only",
    "internal_tooling_no_ai", "too_senior", "phd_required", "other",
]

#: Every weighted dimension, in digest display order.
ALL_SCORE_FIELDS = [
    "skills_experience", "level_fit", "domain_interest", "timing", "location",
    "compensation", "company_signal",
]

#: What the screening model is actually asked for. `timing` is absent on purpose: it is
#: computed in code (see timing.py), because the model returned 5-7 for every job in the
#: first live batch — no signal on a dimension worth 10% — and timing against a known
#: availability date is arithmetic, not language understanding.
MODEL_SCORE_FIELDS = [f for f in ALL_SCORE_FIELDS if f != "timing"]

#: Back-compat alias: the fields the model scores.
SCORE_FIELDS = MODEL_SCORE_FIELDS


def screen_schema(
    batch_size: int, resume_keys: Sequence[str], domain_flags: Sequence[str] = (),
) -> dict[str, Any]:
    """JSON Schema for one batch of screening results.

    `additionalProperties: false` plus `required` on every field means a malformed result
    fails at the CLI's validator rather than halfway through our own parsing.
    """
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["results"],
        "properties": {
            "results": {
                "type": "array",
                "minItems": 1,
                "maxItems": batch_size,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "job_id", "disqualified", "disqualify_reason", "scores",
                        "recommended_resume", "flags", "one_line",
                    ],
                    "properties": {
                        "job_id": {"type": "string"},
                        "disqualified": {"type": "boolean"},
                        "disqualify_reason": {
                            "type": ["string", "null"],
                            "enum": [*DISQUALIFY_REASONS, None],
                        },
                        "scores": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": MODEL_SCORE_FIELDS,
                            "properties": {
                                f: {"type": "integer", "minimum": 0, "maximum": 10}
                                for f in MODEL_SCORE_FIELDS
                            },
                        },
                        "recommended_resume": {
                            "type": "string", "enum": list(resume_keys),
                        },
                        "flags": {
                            "type": "array",
                            "items": {"type": "string", "enum": screen_flags(domain_flags)},
                        },
                        "one_line": {"type": "string", "maxLength": 240},
                    },
                },
            }
        },
    }


def render_domain_flags(settings: Settings) -> str:
    """The configured interest domains, as instructions for the model's `flags` array.

    A flag name alone doesn't teach a model what to look for, so each domain's
    `description` from settings.yaml is what actually makes a new one work.
    """
    domains = settings.interest_bonus.domains
    if not domains:
        return "(No domain-interest flags are configured.)"
    lines = []
    for d in domains:
        desc = d.description or "the candidate has flagged this as an interest"
        lines.append(f"- `{d.flag}` — {desc}")
    return "\n".join(lines)


def build_system_prompt(
    profile: Profile, prompt_template: str, settings: Settings,
) -> str:
    """Fill prompts/screen.md's system section with the profile and every resume.

    This text is byte-identical across every call in a run, which is what makes the prefix
    cacheable. Nothing per-job or per-run (no timestamps, no job ids) belongs in here.
    """
    filled = (
        prompt_template
        .replace("{{profile.md}}", profile.profile_md)
        .replace("{{resumes}}", profile.render_block())
        .replace("{{domain_flags}}", render_domain_flags(settings))
    )
    return (
        f"{filled}\n\n"
        "You will receive a batch of jobs. Return one result object per job, in the "
        "`results` array, with `job_id` copied exactly from the job's id attribute. "
        "Return a result for every job in the batch and no extras. Score honestly — "
        "a weak match should score low.\n\n"
        "Do NOT score timing: it is computed in code from the candidate's availability "
        "date. Your one timing responsibility is to set disqualified with "
        "disqualify_reason \"already_started\" when a posting explicitly states it needs "
        "someone immediately or that the role has already begun."
    )


def render_job(job: Job, *, description_limit: int = 6000) -> str:
    """One job as prompt text.

    The description is truncated because a 25-job batch of untruncated postings is mostly
    boilerplate (benefits, EEO statements) and the screening decision is made in the first
    few thousand characters. Truncation is marked so the model knows it is partial.
    """
    description = job.description_text.strip()
    if len(description) > description_limit:
        description = description[:description_limit] + "\n…[description truncated]"
    elif not description:
        description = "[no description available — screen on title and company only]"

    tags = ", ".join(str(t) for t in job.company_tags) or "none"
    comp = job.comp_text or "not listed"
    posted = job.posted_at.date().isoformat() if job.posted_at else "unknown"

    return (
        f'<job id="{job.id}">\n'
        f"Company: {job.company} (tags: {tags})\n"
        f"Title: {job.title}\n"
        f"Location: {job.location_raw or 'unknown'}"
        f"{' (remote)' if job.is_remote else ''}\n"
        f"Posted: {posted} (date confidence: {job.date_trust})\n"
        f"Compensation: {comp}\n"
        f"Description:\n{description}\n"
        f"</job>"
    )


def build_batch_prompt(jobs: list[Job]) -> str:
    rendered = "\n\n".join(render_job(job) for job in jobs)
    return (
        f"Screen these {len(jobs)} job postings. Return exactly {len(jobs)} result "
        f"objects, one per job, each with the job_id copied from its id attribute.\n\n"
        f"{rendered}"
    )


def content_hash(job: Job) -> str:
    """Fingerprint of the text the screening decision was made on.

    Title plus description, whitespace-normalized. A posting that is edited or re-posted
    with different wording hashes differently and gets re-screened; one that is merely
    re-fetched unchanged does not. Deliberately excludes comp, location and dates: those
    are scored from the `Job` fields, not read out of the description, so a location
    being added shouldn't throw away a good screen result.
    """
    basis = " ".join(f"{job.title}\n{job.description_text}".split())
    return hashlib.sha256(basis.encode()).hexdigest()[:16]


def chunk(jobs: list[Job], size: int) -> list[list[Job]]:
    if size < 1:
        size = 1
    return [jobs[i: i + size] for i in range(0, len(jobs), size)]


@dataclass
class ScreenResult:
    """One job's screening outcome."""

    job_id: str
    disqualified: bool
    disqualify_reason: str | None
    scores: dict[str, int]
    recommended_resume: str
    flags: list[str]
    one_line: str

    @classmethod
    def from_dict(cls, d: dict, *, default_resume: str = "") -> ScreenResult:
        return cls(
            job_id=str(d.get("job_id") or ""),
            disqualified=bool(d.get("disqualified")),
            disqualify_reason=d.get("disqualify_reason"),
            scores={
                k: int(d.get("scores", {}).get(k, 0)) for k in MODEL_SCORE_FIELDS
            },
            recommended_resume=str(d.get("recommended_resume") or default_resume),
            flags=[str(f) for f in (d.get("flags") or [])],
            one_line=str(d.get("one_line") or ""),
        )


@dataclass
class ScreenRun:
    """What a screening pass produced, plus what it cost in usage terms."""

    results: dict[str, ScreenResult] = field(default_factory=dict)
    calls_made: int = 0
    batches_failed: int = 0
    #: Jobs served from the cache rather than screened again. After the cold start this
    #: is most of them, and it is why steady-state usage is small.
    reused_from_cache: int = 0
    newly_screened: int = 0
    jobs_missing_results: list[str] = field(default_factory=list)
    estimated_usd: float = 0.0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    duration_ms: int = 0
    cost_is_billed: bool = False
    backend: str = ""
    stopped_early: str | None = None
    budget: BudgetStatus | None = None

    def usage_line(self) -> str:
        """The usage summary for the CLI and the digest footer."""
        billed = "billed" if self.cost_is_billed else "estimate only, not billed"
        cache = (
            f", {self.cache_read_tokens:,} cached" if self.cache_read_tokens else ""
        )
        if self.reused_from_cache and not self.calls_made:
            return (
                f"{self.backend}: 0 calls — all {self.reused_from_cache} job(s) reused "
                f"from the screen cache"
            )
        if self.reused_from_cache:
            cache = (
                f"{cache}, {self.reused_from_cache} job(s) reused from cache"
            )
        return (
            f"{self.backend}: {self.calls_made} call(s), {len(self.results)} job(s) "
            f"screened, {self.total_tokens:,} tokens{cache}, "
            f"${self.estimated_usd:.4f} ({billed}), {self.duration_ms / 1000:.1f}s"
        )

    def over_run_warning(self, settings: Settings) -> str | None:
        """Set when this single run's estimated cost looks anomalous."""
        threshold = settings.llm.usage.warn_estimated_usd_per_run
        if threshold and self.estimated_usd > threshold:
            return (
                f"this run's estimated LLM cost (${self.estimated_usd:.2f}) is above the "
                f"${threshold:.2f} per-run warning threshold"
            )
        return None


def screen_jobs(
    jobs: list[Job],
    *,
    settings: Settings,
    profile: Profile,
    prompt_template: str,
    backend: LLMBackend,
    state: State,
    now: datetime | None = None,
    progress: bool = False,
) -> ScreenRun:
    """Screen every job in batches, metering usage against `llm.usage`.

    Stops cleanly when a cap is reached, keeping whatever results it already has: a partial
    screen that produces a smaller digest beats no digest at all.
    """
    usage = settings.llm.usage
    version = settings.llm.screen_version
    run = ScreenRun(backend=backend.name)
    if not jobs:
        return run

    # Reuse first: a job already screened at this content hash and screen version needs
    # no LLM call at all. This is the difference between a cold start (every job screened)
    # and a steady-state day (only genuinely new or edited postings).
    to_screen: list[Job] = []
    for job in jobs:
        cached = state.cached_screen(job.id, content_hash(job), version)
        if cached is not None:
            run.results[job.id] = ScreenResult.from_dict(cached)
            run.reused_from_cache += 1
        else:
            to_screen.append(job)

    if not to_screen:
        run.budget = budget_status(settings, state, calls_this_run=0, now=now)
        return run

    batches = chunk(to_screen, usage.screen_batch_size)
    schema = screen_schema(usage.screen_batch_size, profile.keys)
    system_prompt = build_system_prompt(profile, prompt_template, settings)

    for index, batch in enumerate(batches, 1):
        # The dollar ceiling first, then the call caps. Checked before every call so a
        # long run stops partway rather than overshooting the budget by a whole batch.
        status = budget_status(settings, state, calls_this_run=run.calls_made, now=now)
        run.budget = status
        if not status.can_call:
            run.stopped_early = (
                f"{status.stop_reason} — {len(batches) - index + 1} batch(es) not screened"
            )
            break

        if progress:
            print(
                f"  screening batch {index}/{len(batches)} ({len(batch)} jobs)…",
                flush=True,
            )

        result = _call_with_retry(
            backend,
            system_prompt=system_prompt,
            user_prompt=build_batch_prompt(batch),
            schema=schema,
            model=settings.models.screen,
            retries=usage.max_retries_per_call,
            state=state,
            run=run,
            now=now,
        )
        if result is None:
            run.batches_failed += 1
            continue

        run.cost_is_billed = result.cost_is_billed
        parsed = _parse_batch(result, batch, default_resume=profile.default_key)
        run.results.update(parsed)
        run.newly_screened += len(parsed)
        # Cache each new result so tomorrow's run reuses it.
        for job in batch:
            screened = parsed.get(job.id)
            if screened is not None:
                state.record_screen(
                    job.id, content_hash(job), version, asdict(screened), when=now,
                )

    screened = set(run.results)
    run.jobs_missing_results = [j.id for j in jobs if j.id not in screened]
    # Re-read the budget so the footer reflects what this run actually spent.
    run.budget = budget_status(settings, state, calls_this_run=run.calls_made, now=now)
    return run


def _call_with_retry(
    backend: LLMBackend,
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    model: str,
    retries: int,
    state: State,
    run: ScreenRun,
    now: datetime | None,
) -> LLMResult | None:
    """One batch, with a bounded retry. Every attempt that reaches the model is metered."""
    attempts = max(1, retries + 1)
    for attempt in range(attempts):
        try:
            result = backend.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema=schema,
                model=model,
            )
        except UsageCapReached:
            raise
        except LLMError as exc:
            # A failed call may still have consumed usage, so count it.
            run.calls_made += 1
            state.record_llm_call(when=now)
            logger.warning("screen batch attempt %d/%d failed: %s", attempt + 1, attempts, exc)
            if attempt == attempts - 1:
                return None
            continue

        run.calls_made += 1
        run.estimated_usd += result.cost_usd
        run.total_tokens += result.total_tokens
        run.cache_read_tokens += result.cache_read_tokens
        run.duration_ms += result.duration_ms
        state.record_llm_call(
            estimated_usd=result.cost_usd, tokens=result.total_tokens, when=now
        )

        if not result.has_structured_output:
            # Documented behavior: no `structured_output` field when nothing schema-valid
            # came back. Retry once, then give up on this batch.
            logger.warning(
                "screen batch returned no structured output (attempt %d/%d)",
                attempt + 1, attempts,
            )
            if attempt == attempts - 1:
                return None
            continue

        return result
    return None


def _parse_batch(
    result: LLMResult, batch: list[Job], *, default_resume: str = "",
) -> dict[str, ScreenResult]:
    """Turn one batch's structured output into results, keyed by job id.

    Ignores ids the batch didn't contain: with 22 jobs in a prompt a model can occasionally
    echo a malformed id, and silently attaching that score to the wrong job would be worse
    than dropping it. The caller reports anything left unscored.
    """
    payload = result.structured
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return {}
    if not isinstance(payload, dict):
        return {}

    valid_ids = {job.id for job in batch}
    out: dict[str, ScreenResult] = {}
    for entry in payload.get("results") or []:
        if not isinstance(entry, dict):
            continue
        screened = ScreenResult.from_dict(entry, default_resume=default_resume)
        if screened.job_id in valid_ids:
            out[screened.job_id] = screened
        else:
            logger.debug("screen result for unknown job_id %r ignored", screened.job_id)
    return out
