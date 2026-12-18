"""Config loading and validation.

Everything tunable lives in `config/` (: "I tune behavior by editing YAML/Markdown,
not code"). This module validates it all at startup so a YAML typo fails immediately, with
the offending key named, rather than at hour one of a 7am cron run.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

#: Flags the screener always emits, whatever domains are configured. Code keys off these
#: (see EMAIL_EXCLUDING_FLAGS in screen.py), so an interest domain may not reuse the name.
RESERVED_FLAGS = (
    "early_start", "late_start", "gpa_required", "cover_letter_required",
    "cover_letter_optional", "comp_not_listed", "relocation_needed",
    "description_missing", "heavy_travel",
)


class _Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RunSettings(_Base):
    timezone: str = "America/Los_Angeles"
    send_time_local: str = "12:00"
    #: Secondary guard only. "One digest per local date" is the real rule; this covers
    #: the single case the date check gets wrong — a send just before local midnight
    #: followed by a firing just after it. Keep it small: a large value drops days when
    #: one firing is late and the next is early.
    min_hours_between_digests: float = 6.0
    #: Don't send before this local hour. A cron that drifts past local midnight starts
    #: a new calendar date and would otherwise claim the day's digest at 00:37, before
    #: any of that day's postings exist. Observed 2026-12-01: the 21:47 UTC entry ran
    #: 10h50m late and did exactly that. It also stops an early firing pre-empting the
    #: midday send. Keep it at or below `send_time_local`'s hour, or nothing ever sends.
    #: `--force` bypasses this, as it does every guard.
    earliest_send_hour_local: int = 11
    lookback_days: int = 3
    max_jobs_to_screen: int = 150
    top_n_deep: int = 5
    worth_a_look_n: int = 5
    min_score_for_email: int = 55
    dry_run: bool = False


    @field_validator("earliest_send_hour_local")
    @classmethod
    def _check_hour(cls, v: int) -> int:
        if not 0 <= v <= 23:
            raise ValueError(
                f"run.earliest_send_hour_local must be an hour 0-23, got {v}"
            )
        return v


class ModelSettings(_Base):
    screen: str
    deep: str


class ClaudeCliSettings(_Base):
    """Settings for the Claude Code CLI backend.

    `allow_api_key_env` is the one dangerous knob: with it false (the default) the backend
    refuses to run while ANTHROPIC_API_KEY is set, because Claude Code's credential
    precedence would silently route every call to metered API billing instead of the
    subscription.
    """

    command: str = "claude"
    timeout_seconds: int = 600
    #: Passed as --max-budget-usd. A runaway guard only: spend can pass the cap.
    max_budget_usd_per_call: float = 2.0
    #: Must be >= 2: --json-schema spends an extra turn emitting the validated JSON, and
    #: at 1 the run trips the limit and exits non-zero despite succeeding.
    max_turns: int = 3
    effort: str = ""
    extra_args: list[str] = Field(default_factory=list)
    allow_api_key_env: bool = False

    @field_validator("max_turns")
    @classmethod
    def _check_max_turns(cls, v: int) -> int:
        if v < 2:
            raise ValueError(
                "llm.claude_cli.max_turns must be at least 2 — structured output uses a "
                "second turn, and at 1 the run exits non-zero even when it succeeds"
            )
        return v

    @field_validator("effort")
    @classmethod
    def _check_effort(cls, v: str) -> str:
        allowed = {"", "low", "medium", "high", "xhigh", "max"}
        if v not in allowed:
            raise ValueError(
                f"llm.claude_cli.effort must be one of {sorted(allowed - {''})} or empty"
            )
        return v


class UsageSettings(_Base):
    """The LLM budget: a monthly dollar ceiling, with call caps as a secondary guard.

    **The primary budget is `monthly_credit_usd`.** Set it from your own monthly spend
    limit, shown on claude.ai under Settings → Usage → Usage credits (the CLI's
    `/usage-credits` opens that page). Cumulative `total_cost_usd` is accumulated in state
    and measured against it: a warning in the digest footer at `warn_at_fraction`, and a
    hard stop on LLM stages at `stop_at_fraction`, which leaves the remainder for manual
    re-runs.

    Two caveats that the docs are explicit about, and which this design has to live with:

    * `total_cost_usd` is "a client-side estimate, not authoritative billing data",
      computed locally from a bundled price table. It can drift from what is actually
      charged. So treat the thresholds as approximate, which is why the stop is at 80%
      rather than 100%.
    * The docs do **not** state whether `-p` usage draws from the same rolling window as
      interactive sessions, and there is no documented way to query a Pro/Max balance
      programmatically. So this is a self-imposed ceiling measured against our own
      accumulated estimate — not a reading of your real remaining balance.

    `monthly_credit_usd: 0` means "unknown": the dollar budget is then inactive and only
    the call caps apply.
    """

    monthly_credit_usd: float = 0.0
    warn_at_fraction: float = 0.50
    stop_at_fraction: float = 0.80

    #: Secondary guard, in calls — still useful when the dollar figure is unset or drifts.
    max_calls_per_run: int = 16
    max_calls_per_month: int = 550
    #: Jobs per stage-1 screening call. Batching is the main lever on call count: one call
    #: per job would be ~150/run, which no cap would survive.
    screen_batch_size: int = 22
    #: Stop the run if a single batch fails this many times.
    max_retries_per_call: int = 1
    #: Warn (don't stop) when a single run's estimated cost passes this. Measured: a
    #: 150-job run is ~$0.14, so this fires only on something anomalous.
    warn_estimated_usd_per_run: float = 0.40

    @model_validator(mode="after")
    def _check_fractions(self) -> UsageSettings:
        for name in ("warn_at_fraction", "stop_at_fraction"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"llm.usage.{name} must be between 0 and 1, got {value}")
        if self.warn_at_fraction > self.stop_at_fraction:
            raise ValueError(
                f"llm.usage.warn_at_fraction ({self.warn_at_fraction}) must be <= "
                f"stop_at_fraction ({self.stop_at_fraction}) — otherwise the run stops "
                f"before it ever warns"
            )
        if self.monthly_credit_usd < 0:
            raise ValueError("llm.usage.monthly_credit_usd cannot be negative")
        return self


class LLMSettings(_Base):
    backend: str = "claude_cli"
    #: Bump to invalidate every cached screen result at once, after changing the screen
    #: prompt or anything else that would make stored results stale.
    screen_version: int = 1
    claude_cli: ClaudeCliSettings = Field(default_factory=ClaudeCliSettings)
    usage: UsageSettings = Field(default_factory=UsageSettings)

    @field_validator("backend")
    @classmethod
    def _check_backend(cls, v: str) -> str:
        if v != "claude_cli":
            raise ValueError(
                f"llm.backend must be 'claude_cli' (got {v!r}); it is the only backend"
            )
        return v


class FreshnessSettings(_Base):
    """Posting-age thresholds. See DESIGN.md §1.

    `stale_after_days` is about when a job was *posted*; `run.lookback_days` is about when we
    first *noticed* it. They are different windows on purpose."""

    #: Default staleness threshold, used when a job isn't new-grad-labeled.
    stale_after_days: int = 7
    #: New-grad reqs sit open far longer than ordinary ones — they hire on a cycle, so a
    #: three-week-old 2027 posting is still live while a three-week-old ordinary req is
    #: almost certainly filled. One threshold for both buried the new-grad roles.
    stale_after_days_new_grad: int = 21
    stale_after_days_other: int = 7
    stale_penalty: float = 12.0
    show_age_on_every_entry: bool = True
    tiebreak_by_recency: bool = True
    date_trust: dict[str, str] = Field(default_factory=dict)
    prefer_exact_date_source: bool = True
    fuzzy_date_strategy: str = "earliest"

    @field_validator("date_trust")
    @classmethod
    def _check_trust_values(cls, v: dict[str, str]) -> dict[str, str]:
        allowed = {"exact", "fuzzy", "unknown"}
        bad = {k: val for k, val in v.items() if val not in allowed}
        if bad:
            raise ValueError(
                f"freshness.date_trust has invalid values {bad}; allowed: {sorted(allowed)}"
            )
        return v

    @field_validator("fuzzy_date_strategy")
    @classmethod
    def _check_strategy(cls, v: str) -> str:
        if v not in {"earliest", "latest"}:
            raise ValueError("freshness.fuzzy_date_strategy must be 'earliest' or 'latest'")
        return v


class TimingSettings(_Base):
    """Timing fit, computed in code (see timing.py).

    Haiku scored `timing` 5-7 for every job in the live batch — no signal on a dimension
    worth 10%. Timing against a known availability date is arithmetic, so it moved into
    code. The model keeps only the `already_started` disqualification, which needs
    reading comprehension.
    """

    #: Earliest realistic full-time start (profile.md: coursework ends mid-March 2027).
    available_from: date = date(2027, 4, 1)
    #: Score for a posting labeled new-grad / early-career, or stating a start at or
    #: after `available_from`. These hire on a cycle, so today's date doesn't matter.
    labeled_score: float = 10.0
    #: Score for an ordinary req before the ramp begins — it will be filled long before
    #: the candidate is available.
    unlabeled_floor: float = 2.0
    #: Score an ordinary req reaches once availability arrives.
    unlabeled_ceiling: float = 8.0
    #: How long before `available_from` the ramp starts.
    ramp_weeks: int = 10

    @model_validator(mode="after")
    def _check_ramp(self) -> TimingSettings:
        if self.ramp_weeks < 0:
            raise ValueError("timing.ramp_weeks cannot be negative")
        if self.unlabeled_floor > self.unlabeled_ceiling:
            raise ValueError(
                f"timing.unlabeled_floor ({self.unlabeled_floor}) must be <= "
                f"unlabeled_ceiling ({self.unlabeled_ceiling})"
            )
        for name in ("labeled_score", "unlabeled_floor", "unlabeled_ceiling"):
            value = getattr(self, name)
            if not 0 <= value <= 10:
                raise ValueError(f"timing.{name} must be between 0 and 10, got {value}")
        return self


class LocationSettings(_Base):
    preferred: list[str] = Field(default_factory=list)
    accept_remote_us: bool = True
    accept_other_us: bool = True


class FilterSettings(_Base):
    title_include_any: list[str] = Field(default_factory=list)
    title_exclude_any: list[str] = Field(default_factory=list)
    #: Phrases removed from a title before exclusions are tested, so a phrase that
    #: happens to contain an excluded word isn't thrown out for it. See
    #: filters.strip_exceptions.
    title_exclude_exceptions: list[str] = Field(default_factory=list)
    #: Employers to drop before any LLM call, matched whole-word against the company name
    #: so "Anduril" also catches "Anduril Industries". A hard skip in profile.md only works
    #: if the screener sees the job, which costs a call per posting; this does not.
    company_exclude: list[str] = Field(default_factory=list)
    level_hints_boost: list[str] = Field(default_factory=list)
    max_required_years: int = 2
    comp_floor_usd: float = 100_000
    locations: LocationSettings = Field(default_factory=LocationSettings)


class ScoringWeights(_Base):
    skills_experience: float = 35
    level_fit: float = 25
    domain_interest: float = 10
    timing: float = 10
    location: float = 20
    compensation: float = 0
    company_signal: float = 0

    @property
    def total(self) -> float:
        return sum(
            getattr(self, f) for f in
            (
                "skills_experience", "level_fit", "domain_interest", "timing",
                "location", "compensation", "company_signal",
            )
        )


class InterestDomain(_Base):
    """One field of work the candidate cares about, worth extra points when it matches.

    `flag` is the name the screening model returns, so it becomes an enum value in the
    screen schema and must be a slug. `description` is what teaches the model to detect
    it — a bare flag name is not enough, so this is the field that makes a new domain
    actually work. `company_tags` optionally lets tags from companies.yaml trigger the
    same bonus, for a company whose postings don't say what they are.
    """

    flag: str
    points: float = 0.0
    description: str = ""
    company_tags: list[str] = Field(default_factory=list)
    #: Shown beside the job in the digest. Optional.
    emoji: str = ""

    @field_validator("flag")
    @classmethod
    def _check_flag(cls, v: str) -> str:
        if not re.fullmatch(r"[a-z0-9_]+", v):
            raise ValueError(
                f"interest domain flag {v!r} must be lowercase letters, digits and "
                "underscores only — it is used as a JSON enum value"
            )
        return v


class InterestBonus(_Base):
    """Domain-interest bonuses, added to the model's domain score before weighting.

    `max_total` is the important one: without it a role matching three domains collected
    +5.5 and pinned domain_interest at 10, which let a role with skills 1-3 outscore a
    genuine fit. An interest bonus should tilt a close call, not override the skills
    judgment, so the total is capped well below any single weight.
    """

    domains: list[InterestDomain] = Field(default_factory=list)
    max_total: float = 2.0

    @model_validator(mode="after")
    def _check_domains(self) -> InterestBonus:
        flags = [d.flag for d in self.domains]
        dupes = sorted({f for f in flags if flags.count(f) > 1})
        if dupes:
            raise ValueError(f"duplicate interest domain flags: {dupes}")
        clash = sorted(set(flags) & set(RESERVED_FLAGS))
        if clash:
            raise ValueError(
                f"interest domain flags {clash} collide with the screener's built-in "
                f"flags {sorted(RESERVED_FLAGS)} — pick different names"
            )
        return self

    @property
    def flags(self) -> list[str]:
        """The domain flag vocabulary, in configured order."""
        return [d.flag for d in self.domains]

    def points_for(self, flag: str) -> float:
        for d in self.domains:
            if d.flag == flag:
                return float(d.points)
        return 0.0

    @property
    def tag_triggers(self) -> dict[str, str]:
        """companies.yaml tag -> domain flag."""
        return {tag: d.flag for d in self.domains for tag in d.company_tags}

    @property
    def emoji(self) -> dict[str, str]:
        return {d.flag: d.emoji for d in self.domains if d.emoji}


class DigestSettings(_Base):
    """The daily email is a finder, not an analyst.

    It lists what to look at today with a one-line reason each; the analysis lives behind
    `jobradar deep <id>` and the score breakdown behind `jobradar show <id>`.
    """

    #: Hard ceiling on posting age for the daily email — new-grad roles included. Older
    #: jobs are not stale-penalized into the back of the list, they simply don't appear;
    #: `backlog-report` is where they live.
    max_posting_age_days: int = 14
    #: How many described jobs to list.
    top_n: int = 10
    #: The first `reserved_slots` entries must clear this skills score, so the head of the
    #: email can't fill up with high-prestige, low-fit roles.
    min_skills_for_top: int = 5
    reserved_slots: int = 5
    #: Title-only jobs (no description) get their own section and their skills score
    #: capped, since there is nothing to judge skills against.
    title_only_skills_cap: int = 5
    show_title_only: bool = True
    title_only_max: int = 8
    #: At most this many out-of-region jobs (not Bay Area, not remote-US) may take email
    #: slots. The rest go to the backlog only. Without a cap, a good out-of-region role
    #: outscores a decent local one often enough to fill the email with jobs that would
    #: need relocating for.
    max_out_of_region: int = 3


class BacklogSettings(_Base):
    #: Anything older than this is excluded from the backlog too — a 2025 posting is not
    #: a lead, it's noise.
    max_posting_age_days: int = 30


class JSearchProvider(_Base):
    """Where and how to call JSearch.

    These live in config rather than code because the parts that matter most could not be
    verified from public documentation: OpenWeb Ninja's API reference is behind an account
    login and the RapidAPI page renders client-side. `search_path` and the query parameters
    *are* documented; `base_url`, `auth_header` and the response envelope are best guesses
    until confirmed. `jobradar jsearch-check` confirms all of it with one live request.
    """

    base_url: str
    search_path: str = "/search-v2"
    auth_header: str = "x-api-key"
    extra_headers: dict[str, str] = Field(default_factory=dict)
    #: Dotted path to the jobs array, e.g. "data" or "dataResults.jobs". Empty = sniff it.
    jobs_path: str = ""
    #: Set true once `jsearch-check` has confirmed this profile against the live API.
    verified: bool = False


class JSearchSettings(_Base):
    """JSearch settings, including the request budget.

    The free tier is 200 requests per *month*, so the binding constraint is monthly, not
    per-run. `max_requests_per_month` is a hard stop; `max_requests_per_run` keeps any one
    day from eating the month. Every request counts against both, enrichment included.
    """

    provider: str = "openwebninja"
    providers: dict[str, JSearchProvider] = Field(default_factory=dict)
    queries: list[str] = Field(default_factory=list)
    location: str = "San Francisco Bay Area, CA"
    employer_queries_from_companies: bool = True
    date_posted: str = "week"
    country: str = "us"

    max_requests_per_month: int = 180
    max_requests_per_run: int = 5
    generic_queries_per_run: int = 2
    employer_queries_per_run: int = 2
    #: Description lookups for title-only (SimplifyJobs) jobs. Reserved out of
    #: max_requests_per_run rather than added to it.
    max_enrichment_per_run: int = 2

    @field_validator("max_requests_per_run")
    @classmethod
    def _run_cap_fits_month(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("jsearch.max_requests_per_run must be at least 1")
        return v

    @model_validator(mode="after")
    def _check_budget_is_coherent(self) -> JSearchSettings:
        if self.max_requests_per_run > self.max_requests_per_month:
            raise ValueError(
                f"jsearch.max_requests_per_run ({self.max_requests_per_run}) exceeds "
                f"max_requests_per_month ({self.max_requests_per_month})"
            )
        if self.max_enrichment_per_run >= self.max_requests_per_run:
            raise ValueError(
                f"jsearch.max_enrichment_per_run ({self.max_enrichment_per_run}) must be "
                f"less than max_requests_per_run ({self.max_requests_per_run}) — "
                f"enrichment is reserved out of the per-run budget, so it cannot consume "
                f"all of it and leave nothing to fetch jobs with"
            )
        if self.providers and self.provider not in self.providers:
            raise ValueError(
                f"jsearch.provider is {self.provider!r} but jsearch.providers has only "
                f"{sorted(self.providers)}"
            )
        if self.date_posted not in {"all", "today", "3days", "week", "month"}:
            raise ValueError(
                "jsearch.date_posted must be one of: all, today, 3days, week, month"
            )
        # 31 days is the worst case for a daily cron.
        if self.max_requests_per_run * 31 > self.max_requests_per_month:
            sustainable = max(1, self.max_requests_per_month // 31)
            raise ValueError(
                f"jsearch budget doesn't fit: {self.max_requests_per_run}/run x 31 days = "
                f"{self.max_requests_per_run * 31} > {self.max_requests_per_month}/month. "
                f"Lower max_requests_per_run to {sustainable} or raise the monthly cap."
            )
        return self


class EmailSettings(_Base):
    to: str
    from_: str = Field(alias="from")
    subject_template: str = "Job Radar — {date}: {count} new matches"

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class ResumeSettings(_Base):
    """One resume the candidate maintains.

    `key` is what the model returns in `recommended_resume`, so it becomes an enum value in
    the screen and deep JSON schemas. `when` is handed to the model as the rule for choosing
    this resume over the others; `label` is what the digest prints.

    Any number of resumes works, including one. Order matters only in that the first is the
    fallback when a model response omits the field.
    """

    key: str
    file: str
    label: str = ""
    when: str = ""

    @field_validator("key")
    @classmethod
    def _check_key(cls, v: str) -> str:
        if not re.fullmatch(r"[a-z0-9_]+", v):
            raise ValueError(
                f"resume key {v!r} must be lowercase letters, digits and underscores only "
                "— it is used as a JSON enum value and a filename stem"
            )
        return v

    @model_validator(mode="after")
    def _label_defaults_to_key(self) -> ResumeSettings:
        if not self.label:
            object.__setattr__(self, "label", self.key)
        return self


class Settings(_Base):
    run: RunSettings = Field(default_factory=RunSettings)
    models: ModelSettings
    llm: LLMSettings = Field(default_factory=LLMSettings)
    timing: TimingSettings = Field(default_factory=TimingSettings)
    freshness: FreshnessSettings = Field(default_factory=FreshnessSettings)
    filters: FilterSettings = Field(default_factory=FilterSettings)
    scoring_weights: ScoringWeights = Field(default_factory=ScoringWeights)
    interest_bonus: InterestBonus = Field(default_factory=InterestBonus)
    digest: DigestSettings = Field(default_factory=DigestSettings)
    backlog: BacklogSettings = Field(default_factory=BacklogSettings)
    jsearch: JSearchSettings = Field(default_factory=JSearchSettings)
    email: EmailSettings
    #: The candidate's resumes. At least one. See ResumeSettings.
    resumes: list[ResumeSettings] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_resumes(self) -> Settings:
        if not self.resumes:
            raise ValueError(
                "settings.yaml needs at least one entry under `resumes:` — the screener has "
                "to have something to recommend"
            )
        keys = [r.key for r in self.resumes]
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        if dupes:
            raise ValueError(f"duplicate resume keys in settings.yaml: {dupes}")
        return self

    @property
    def resume_keys(self) -> list[str]:
        """Enum values for `recommended_resume`, in configured order."""
        return [r.key for r in self.resumes]


class Company(_Base):
    name: str
    tags: list[str] = Field(default_factory=list)
    slug: str | None = None
    ats: str | None = None

    @field_validator("ats")
    @classmethod
    def _check_ats(cls, v: str | None) -> str | None:
        if v is not None and v not in {"greenhouse", "lever", "ashby", "other"}:
            raise ValueError(
                f"companies.yaml: ats must be greenhouse|lever|ashby|other, got {v!r}"
            )
        return v

    @property
    def uses_public_board(self) -> bool:
        """`ats: other` means no public board — covered via JSearch instead."""
        return self.ats != "other"


class LoadedResume(_Base):
    """One resume's configured metadata plus its Markdown text."""

    key: str
    label: str
    when: str
    text: str


class Profile(_Base):
    """The candidate's profile and resumes, as raw Markdown.

    Loaded as text, never parsed: these go verbatim into the cached LLM system prefix.
    The resume files are read-only by project rule.
    """

    profile_md: str
    resumes: list[LoadedResume]

    @property
    def keys(self) -> list[str]:
        return [r.key for r in self.resumes]

    @property
    def default_key(self) -> str:
        """Fallback when a model response omits `recommended_resume`."""
        return self.resumes[0].key

    def resume(self, which: str) -> str:
        for r in self.resumes:
            if r.key == which:
                return r.text
        raise ValueError(
            f"unknown resume {which!r}; configured resumes are {self.keys}"
        )

    def render_block(self) -> str:
        """The resumes as they appear in the cached system prefix.

        One place builds this so the screen and deep prompts can never disagree about how
        the resumes are labelled or ordered.
        """
        parts = []
        for r in self.resumes:
            head = f"### Resume `{r.key}` — {r.label}"
            if r.when:
                head += f"\nChoose this one when: {r.when}"
            parts.append(f"{head}\n\n{r.text.strip()}")
        return "\n\n".join(parts)


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing config file: {path}")
    with path.open() as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} should contain a YAML mapping at the top level")
    return data


def _read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"missing config file: {path}")
    return path.read_text()


def load_settings(config_dir: Path | None = None) -> Settings:
    cfg = config_dir or CONFIG_DIR
    return Settings.model_validate(_read_yaml(cfg / "settings.yaml"))


def load_companies(config_dir: Path | None = None) -> list[Company]:
    cfg = config_dir or CONFIG_DIR
    raw = _read_yaml(cfg / "companies.yaml")
    entries = raw.get("companies") or []
    companies = [Company.model_validate(e) for e in entries]

    dupes = {c.name for c in companies if sum(1 for o in companies if o.name == c.name) > 1}
    if dupes:
        raise ValueError(f"companies.yaml has duplicate names: {sorted(dupes)}")
    return companies


def load_profile(
    config_dir: Path | None = None,
    resumes: Sequence[ResumeSettings] | None = None,
) -> Profile:
    """Read `profile.md` plus every resume configured under `resumes:` in settings.yaml.

    `resumes` defaults to the shipped settings so callers that only want the profile do not
    have to load settings first. A missing resume file raises here, at startup, naming the
    file — not mid-run on the first LLM call.
    """
    cfg = config_dir or CONFIG_DIR
    entries = list(resumes) if resumes is not None else load_settings(cfg).resumes

    profile_path = cfg / "profile.md"
    if not profile_path.exists():
        raise FileNotFoundError(
            f"{profile_path} does not exist.\n\n"
            "This looks like a fresh clone. Either run the setup skill (see SETUP.md), or "
            "copy the templates by hand:\n"
            f"  cp {cfg / 'examples' / 'profile.md'} {profile_path}\n"
            f"  cp -R {cfg / 'examples' / 'resumes'} {cfg / 'resumes'}\n\n"
            "Then edit them. Both are gitignored, so your own details stay out of git."
        )

    out = []
    for r in entries:
        path = cfg / "resumes" / r.file
        if not path.exists():
            raise FileNotFoundError(
                f"{path} does not exist, but settings.yaml configures a resume with "
                f"key {r.key!r} and file {r.file!r}.\n"
                "Either add that file under config/resumes/, or remove the entry from the "
                "`resumes:` list in config/settings.yaml."
            )
        out.append(
            LoadedResume(key=r.key, label=r.label, when=r.when, text=path.read_text())
        )
    return Profile(profile_md=profile_path.read_text(), resumes=out)


def load_prompt(name: str, prompts_dir: Path | None = None) -> str:
    """Load a prompt template by name, e.g. 'screen' or 'deep'."""
    d = prompts_dir or PROMPTS_DIR
    return _read_text(d / f"{name}.md")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def env(name: str, default: str | None = None, *, required: bool = False) -> str | None:
    """Read a secret from the environment (loaded from .env locally, Actions secrets in CI).

    Never log the return value.
    """
    value = os.environ.get(name, default)
    if required and not value:
        raise RuntimeError(
            f"{name} is not set. Locally: add it to .env (see .env.example). "
            f"In GitHub Actions: add it as a repository secret."
        )
    return value


def load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)
