"""Stage 2 — deep resume-tailoring analysis for the top N (prompts/deep.md).

Unlike stage 1 this is **one call per job**, not batched. Stage 1 is a triage pass where
22 jobs share a prompt; stage 2 is the output the user actually reads and acts on, and
asking for five independent resume-tailoring analyses in one response reliably flattens
them — the model starts reusing the same bullet tweak and the same verdict. The judgment
per job is the product here, so it gets its own call.

The schema mirrors `prompts/deep.md`, including the two additions the user asked for:
every `why` / `reason` / `red_flags` / `gotchas` entry is a sentence rather than a
keyword, so the rendered card keeps the reasoning (like the GPA paragraph in the reference
example); and `notes` is an optional free-form field for anything the schema has no place
for, rendered at the bottom of the card.

The truth guardrail lives in the prompt, not here — but `bullet_tweaks[].original` is
required precisely so a tweak can be checked against the real resume text rather than
taken on trust.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .config import Profile, Settings
from .llm import LLMBackend, LLMError
from .llm_budget import BudgetStatus, budget_status
from .scoring import ScoredJob
from .state import State

logger = logging.getLogger(__name__)

COVER_LETTER_VERDICTS = ["required", "recommended", "skip"]


def deep_schema(resume_keys: Sequence[str]) -> dict[str, Any]:
    """JSON Schema for one job's deep analysis.

    `minLength` on the prose fields is the schema-level half of "real sentences, not
    keywords": it makes a one-word `why` invalid rather than merely disappointing.
    """
    sentence = {"type": "string", "minLength": 15}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "job_id", "fit_score_adjusted", "headline", "resume", "resume_reason",
            "bullet_tweaks", "skills_tweaks", "fit", "cover_letter", "gotchas",
        ],
        "properties": {
            "job_id": {"type": "string"},
            "fit_score_adjusted": {"type": "integer", "minimum": 0, "maximum": 100},
            "headline": {"type": "string", "maxLength": 120},
            "resume": {"type": "string", "enum": list(resume_keys)},
            "resume_reason": sentence,
            "bullet_tweaks": {
                "type": "array",
                "maxItems": 2,  # prompts/deep.md: "Usually 0-2 bullets"
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["section", "original", "tweaked", "why"],
                    "properties": {
                        "section": {"type": "string"},
                        # Required so the tweak can be checked against the real resume
                        # rather than trusted.
                        "original": {"type": "string", "minLength": 20},
                        "tweaked": {"type": "string", "minLength": 20},
                        "why": sentence,
                    },
                },
            },
            "skills_tweaks": {"type": "array", "items": {"type": "string"}},
            "fit": {
                "type": "object",
                "additionalProperties": False,
                "required": ["timing", "level", "comp", "location", "domain", "red_flags"],
                "properties": {
                    "timing": sentence,
                    "level": sentence,
                    "comp": sentence,
                    "location": sentence,
                    "domain": sentence,
                    "red_flags": {"type": "array", "items": sentence},
                },
            },
            "cover_letter": {
                "type": "object",
                "additionalProperties": False,
                "required": ["verdict", "reason"],
                "properties": {
                    "verdict": {"type": "string", "enum": COVER_LETTER_VERDICTS},
                    "reason": sentence,
                },
            },
            "gotchas": {"type": "array", "items": sentence},
            "notes": {"type": ["string", "null"]},
        },
    }


def build_deep_system_prompt(profile: Profile, prompt_template: str) -> str:
    """Fill prompts/deep.md's system section. Stable across calls, so cacheable."""
    return (
        prompt_template
        .replace("{{profile.md}}", profile.profile_md)
        .replace("{{resumes}}", profile.render_block())
    )


def build_deep_user_prompt(scored: ScoredJob, *, description_limit: int = 24000) -> str:
    """One job plus its stage-1 result.

    The stage-1 JSON is passed through as `prompts/deep.md` specifies, so the deep pass can
    agree or disagree with the screen rather than starting cold. The description limit is
    far higher than stage 1's: this is the pass that has to catch the GPA field, the
    availability question and the cover-letter signals, and those live in the posting's
    details.
    """
    job = scored.job
    description = job.description_text.strip()
    if len(description) > description_limit:
        description = description[:description_limit] + "\n…[description truncated]"
    elif not description:
        description = "[no description available]"

    tags = ", ".join(str(t) for t in job.company_tags) or "none"
    posted = job.posted_at.date().isoformat() if job.posted_at else "unknown"
    screen_json = json.dumps(
        {
            "job_id": scored.screen.job_id,
            "disqualified": scored.screen.disqualified,
            "scores": scored.screen.scores,
            "recommended_resume": scored.screen.recommended_resume,
            "flags": scored.screen.flags,
            "one_line": scored.screen.one_line,
            "weighted_score": scored.score,
        },
        indent=1,
    )

    return (
        f'<job id="{job.id}">\n'
        f"Company: {job.company} (tags: {tags})\n"
        f"Title: {job.title}\n"
        f"Location: {job.location_raw or 'unknown'}"
        f"{' (remote)' if job.is_remote else ''}\n"
        f"Posted: {posted} ({int(scored.age_days)} days ago, "
        f"date confidence: {job.date_trust})\n"
        f"Compensation: {job.comp_text or 'not listed'}\n"
        f"Apply: {job.apply_url or job.url}\n"
        f"Description:\n{description}\n"
        f"</job>\n\n"
        f"<screen_result>\n{screen_json}\n</screen_result>\n\n"
        f"Return the deep analysis JSON for this one job. Copy job_id exactly."
    )


@dataclass
class BulletTweak:
    section: str
    original: str
    tweaked: str
    why: str


@dataclass
class DeepResult:
    """One job's deep analysis."""

    job_id: str
    fit_score_adjusted: int
    headline: str
    resume: str
    resume_reason: str
    bullet_tweaks: list[BulletTweak] = field(default_factory=list)
    skills_tweaks: list[str] = field(default_factory=list)
    fit: dict[str, Any] = field(default_factory=dict)
    cover_letter: dict[str, str] = field(default_factory=dict)
    gotchas: list[str] = field(default_factory=list)
    notes: str | None = None

    @classmethod
    def from_dict(cls, d: dict, *, default_resume: str = "") -> DeepResult:
        return cls(
            job_id=str(d.get("job_id") or ""),
            fit_score_adjusted=int(d.get("fit_score_adjusted") or 0),
            headline=str(d.get("headline") or ""),
            resume=str(d.get("resume") or default_resume),
            resume_reason=str(d.get("resume_reason") or ""),
            bullet_tweaks=[
                BulletTweak(
                    section=str(t.get("section") or ""),
                    original=str(t.get("original") or ""),
                    tweaked=str(t.get("tweaked") or ""),
                    why=str(t.get("why") or ""),
                )
                for t in (d.get("bullet_tweaks") or [])
                if isinstance(t, dict)
            ],
            skills_tweaks=[str(x) for x in (d.get("skills_tweaks") or [])],
            fit=dict(d.get("fit") or {}),
            cover_letter=dict(d.get("cover_letter") or {}),
            gotchas=[str(x) for x in (d.get("gotchas") or [])],
            notes=(d.get("notes") or None),
        )


def verify_bullet_tweaks(result: DeepResult, profile: Profile) -> list[str]:
    """Check each tweak's `original` against the real resume. Returns warnings.

    The truth guardrail is a prompt instruction, which means it can be missed. This is the
    cheap mechanical half: if the quoted "original" isn't in the resume the tool is
    recommending, the model has either paraphrased it or invented it, and the user should
    not paste a tweak built on that without looking.

    Matching is whitespace-normalized but otherwise literal — this is a tripwire, not a
    fuzzy matcher, and a false alarm here costs one glance.
    """
    warnings: list[str] = []
    try:
        resume_text = " ".join(profile.resume(result.resume).split()).lower()
    except ValueError:
        return [f"unknown resume {result.resume!r}"]

    for tweak in result.bullet_tweaks:
        original = " ".join(tweak.original.split()).lower().rstrip(".")
        if original and original not in resume_text:
            warnings.append(
                f"the quoted original for {tweak.section!r} does not appear verbatim in "
                f"the {result.resume} resume — check it before using the tweak"
            )
    return warnings


@dataclass
class DeepRun:
    results: dict[str, DeepResult] = field(default_factory=dict)
    calls_made: int = 0
    failed: list[str] = field(default_factory=list)
    estimated_usd: float = 0.0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    duration_ms: int = 0
    cost_is_billed: bool = False
    backend: str = ""
    stopped_early: str | None = None
    budget: BudgetStatus | None = None
    truth_warnings: dict[str, list[str]] = field(default_factory=dict)

    def usage_line(self) -> str:
        billed = "billed" if self.cost_is_billed else "estimate only, not billed"
        return (
            f"{self.backend} deep: {self.calls_made} call(s), {len(self.results)} "
            f"analyzed, {self.total_tokens:,} tokens, ${self.estimated_usd:.4f} "
            f"({billed}), {self.duration_ms / 1000:.1f}s"
        )


def analyze_jobs(
    scored_jobs: list[ScoredJob],
    *,
    settings: Settings,
    profile: Profile,
    prompt_template: str,
    backend: LLMBackend,
    state: State,
    calls_already_made: int = 0,
    now: datetime | None = None,
    progress: bool = False,
) -> DeepRun:
    """Deep-analyze each job, one call apiece, metered against the same budget.

    `calls_already_made` carries stage 1's count so the per-run cap covers the whole run
    rather than resetting between stages.
    """
    run = DeepRun(backend=backend.name)
    if not scored_jobs:
        return run

    system_prompt = build_deep_system_prompt(profile, prompt_template)
    schema = deep_schema(profile.keys)
    retries = settings.llm.usage.max_retries_per_call

    for index, scored in enumerate(scored_jobs, 1):
        status = budget_status(
            settings, state,
            calls_this_run=calls_already_made + run.calls_made,
            now=now,
        )
        run.budget = status
        if not status.can_call:
            run.stopped_early = (
                f"{status.stop_reason} — {len(scored_jobs) - index + 1} job(s) not "
                f"deep-analyzed"
            )
            break

        if progress:
            print(
                f"  deep {index}/{len(scored_jobs)}: {scored.job.company} — "
                f"{scored.job.title[:48]}",
                flush=True,
            )

        result = None
        for attempt in range(max(1, retries + 1)):
            try:
                llm_result = backend.complete(
                    system_prompt=system_prompt,
                    user_prompt=build_deep_user_prompt(scored),
                    schema=schema,
                    model=settings.models.deep,
                )
            except LLMError as exc:
                run.calls_made += 1
                state.record_llm_call(when=now)
                logger.warning("deep analysis failed for %s: %s", scored.job.id, exc)
                continue

            run.calls_made += 1
            run.estimated_usd += llm_result.cost_usd
            run.total_tokens += llm_result.total_tokens
            run.cache_read_tokens += llm_result.cache_read_tokens
            run.duration_ms += llm_result.duration_ms
            run.cost_is_billed = llm_result.cost_is_billed
            state.record_llm_call(
                estimated_usd=llm_result.cost_usd,
                tokens=llm_result.total_tokens,
                when=now,
            )

            if not llm_result.has_structured_output:
                logger.warning(
                    "deep analysis returned no structured output for %s (attempt %d)",
                    scored.job.id, attempt + 1,
                )
                continue

            payload = llm_result.structured
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    continue
            if not isinstance(payload, dict):
                continue

            result = DeepResult.from_dict(payload, default_resume=profile.default_key)
            # The model is asked to echo the id; trust our own either way.
            result.job_id = scored.job.id
            break

        if result is None:
            run.failed.append(scored.job.id)
            continue

        run.results[scored.job.id] = result
        warnings = verify_bullet_tweaks(result, profile)
        if warnings:
            run.truth_warnings[scored.job.id] = warnings

    run.budget = budget_status(
        settings, state, calls_this_run=calls_already_made + run.calls_made, now=now,
    )
    return run
