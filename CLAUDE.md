# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**Job Radar** — a self-hosted daily pipeline that collects new-grad / early-career SWE and
AI-ML job postings, filters and scores them against one person's profile and resumes using
the Claude Code CLI, and emails a ranked digest on a schedule. The user applies manually.

This is the **public template**. It ships with placeholder configuration: a fictional
candidate ("John Doe") in `config/examples/`, which a new user replaces with their own
via `SETUP.md`. Nothing here is tuned to a real person.

## Hard rules

- **No LinkedIn or Handshake. At all.** No scraping, no logins, no alert-email ingestion.
  Their terms forbid it and it risks the user's account. Do not add it, even as an option.
- **No reading the user's email.** Gmail is used *only* to send the digest over SMTP. No
  IMAP, no mailbox access.
- **No auto-applying and no form filling.** The pipeline surfaces jobs; the user applies.
- **Never edit the user's resumes** under `config/resumes/`. They are the source of truth.
  The deep stage may *propose* 0–2 reworded bullets as output; it never rewrites the files.
- **Truth guardrail on any drafted text.** Only re-emphasize or re-word things the candidate
  actually did. Never inflate scope, invent metrics, or add technologies that are not on the
  resumes. If a listing tempts over-claiming, say so instead. `verify_bullet_tweaks` enforces
  the mechanical half: a quoted "original" must appear verbatim in the recommended resume.
- **Never surface sensitive personal history** — health, immigration specifics beyond work
  authorization, family circumstances — in drafted text or the digest, even when it appears
  in the user's own profile.
- **Secrets stay out of git.** `.env` locally, GitHub Actions secrets in CI; never logged,
  never committed. Secrets: `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`, optionally
  `JSEARCH_API_KEY`.
- **A fork is public, but the user's config is not.** `config/profile.md` and
  `config/resumes/` are gitignored on purpose. Never commit them, and never move a real
  profile into `config/examples/`.
- **Behavior is config-driven.** Tunables belong in `config/settings.yaml`, not in code.
  Model IDs are read from config and never hardcoded.
- **Verify external APIs against current docs** rather than from memory: Greenhouse / Lever /
  Ashby public board endpoints, the JSearch provider, and the SimplifyJobs
  New-Grad-Positions repo format.

## One LLM backend: the Claude Code CLI

`llm.backend: claude_cli` is the only backend. It shells out to `claude -p` and is paid for
by the user's Claude subscription — there is no API key and no per-token billing. The
Anthropic API backend was removed deliberately: it was never exercised, and shipping an
untested billing path to strangers is worse than shipping one path that works.

`get_backend()` keeps the indirection so another backend can be added without touching
callers, but **do not re-add an API backend speculatively.** If someone wants one, it needs
a live smoke test and a verified price table before it ships.

`llm.claude_cli.allow_api_key_env` must stay `false`. With `ANTHROPIC_API_KEY` set, Claude
Code's credential precedence uses the key over the subscription in `-p` mode with no prompt,
so every call would be billed to the API. The backend refuses to start rather than allow it.

`cost_usd` from this backend is the CLI's **client-side estimate** of what the work would
have cost on the API. It is not a charge. Never present it to the user as money owed.

## Architecture

```
sources/ ──► normalize ──► dedupe (state) ──► hard filters ──► stage 1 screen (cheap model)
                                                                  │
                                          weighted score + interest bonus + freshness (code)
                                                                  │
                                                    top N ──► stage 2 deep (strong model)
                                                                  │
                                                  render HTML digest ──► email / file
```

Three load-bearing ideas:

1. **Cost discipline is structural.** Code filters run before any LLM call; a cheap model
   screens everything that survives; the strong model only sees the top N. The shared
   profile+resumes prefix is a byte-identical cached system block. Screen results are cached
   on content hash + `screen_version`, so a re-run re-screens nothing.
2. **Sources are exactly three** — Greenhouse/Lever/Ashby company boards (from
   `config/companies.yaml`, resolved by `jobradar discover` into `data/boards.json`), JSearch
   (optional; big companies on Workday/custom portals), and SimplifyJobs New-Grad-Positions.
   All normalize into one `Job` model with a stable id plus a cross-source fingerprint from
   normalized company+title+location.
3. **Freshness is first-class.** Every `Job` carries `posted_at`, `posted_at_source` and
   `date_trust`. Company boards give `exact` dates; JSearch and SimplifyJobs give `fuzzy`
   ones (a repost looks new). On a cross-source duplicate the board record is canonical and a
   fuzzy date must never overwrite an exact one, even when it is newer. Every digest entry
   shows "posted N days ago" (`~N days ago` when fuzzy), equal scores break toward the more
   recent posting, and anything older than `freshness.stale_after_days` is penalized and kept
   out of the deep-analysis slots even though it is new to the user.

Scoring is deliberately split: the model returns seven 0–10 subscores and flags; code applies
`scoring_weights`, the tag/flag `interest_bonus`, and the freshness adjustment. **Never ask
the model for the final number.** Timing is computed in code (`timing.py`); the model's only
timing job is the `already_started` disqualification.

## Everything the candidate cares about is config, including the vocabulary

Three things that look like code constants are read from `config/settings.yaml`:

- **Resumes** — `resumes:` is a list of `{key, file, label, when}`. `key` becomes an enum value
  in both JSON schemas, `when` is the rule the model uses to choose, `label` is what the digest
  prints. Any number works, including one. `Profile.render_block()` is the only place the
  resumes are rendered into a prompt, so the screen and deep prompts cannot disagree.
- **Interest domains** — `interest_bonus.domains` is a list of `{flag, points, description,
  company_tags, emoji}`. **The flags are the vocabulary the screener is allowed to return**:
  `screen_flags()` is `configured domains + RESERVED_FLAGS`, and `{{domain_flags}}` in
  `prompts/screen.md` is filled from each domain's `description`. Someone who cares about
  fintech adds it here and nothing else. A bare flag name teaches a model nothing, which is
  why `description` exists and why an empty one is worth flagging in review.
- **Company tags** — `Job.company_tags` is `list[str]`, not an enum. `CompanyTag` survives only
  as named constants for the four tags the shipped `companies.yaml` uses. A tag earns a bonus
  only if some domain lists it under `company_tags:`; an unreferenced tag is harmless.

`RESERVED_FLAGS` (in `config.py`, so `screen.py` can import it without a cycle) are the flags
code keys off — `heavy_travel` gates the daily email. Config validation **rejects an interest
domain that reuses one of those names**, because the collision would be silent otherwise.

Digest badges are built by `badges_for()` from the domains that actually fired, model flags and
company tags together. The templates loop over that list; they no longer branch per tag, which
also means one neutral badge style rather than a hand-picked colour each.

**Bump `llm.screen_version` after changing the domain list**, exactly as for a prompt edit — the
flag vocabulary is part of what the screener was asked for, so stored results predate it.

## Two invariants to preserve

**A dry run must never consume a job.** Digest eligibility is "not *emailed*", never "not
*seen*". `first_seen_at` is recorded on any run; only an actual send sets `status: emailed`.
If this inverts, one dry run silently swallows a day of postings — in state, so never shown
again, but never emailed either. Covered by `tests/test_state.py`.

**This does not mean a dry run writes nothing.** `run --dry-run` (with the LLM) *does* call
`state.save()`, on purpose: it keeps the screen cache and the usage counters, so a re-run
re-screens nothing and `max_calls_per_month` doesn't undercount calls that were really made.
The invariant is about `status`, not about whether the file was touched — and nothing on that
path marks a job `emailed` or `shown`. Do not "restore" the invariant by deleting that save:
it was missing once, the branch printed "Screen cache and usage counters saved" while saving
nothing, and `TestDryRunSavesWhatItClaims` exists to catch exactly that regression.
(`--no-llm` without `--persist` still writes nothing, and says so.)

**An exact date never loses to a fuzzy one.** All date reasoning lives in `freshness.py`; the
digest renders ages from `humanize_age`/`age_label` so the email can't disagree with the
scoring. Covered by `tests/test_freshness.py::TestCrossSourcePrecedence`.

## `--json` owns stdout

A command with a `--json` flag must put **only** the payload on stdout. `run --json` is
documented as machine-readable, and it used to print progress lines before the array and the
whole filter funnel after it, so `json.load` on raw stdout failed.

`@_json_aware` (in `cli.py`) points `sys.stdout` at stderr for the duration of such a command
and keeps the real stream aside for the payload, which `_emit_payload()` writes to. This works
because `click.echo` resolves stdout per call, so the ~50 existing echo calls needed no edits.
**A new command that takes `--json` must carry the decorator** — `tests/test_cli_json.py`
parametrizes over every command with the flag and fails if one doesn't.

## Tests

`uv run pytest` — 685 tests, no network. Sources are tested through pure `parse()`
classmethods against recorded fixtures; `conftest.py` raises on any real socket connection.

**The suite never reads the user's config.** `tests/fixtures/config/` holds a fictional
profile and two resumes, and the `profile` fixture loads from there. This is deliberate: a
fresh clone has no real profile, so the suite must pass before anyone runs setup — and
editing your own resume can never break a test. The `settings` and `companies` fixtures do
load the real shipped `config/`, because those files are committed and worth validating.

When changing `prompts/screen.md`, the interest-domain flags, or anything else fed into
screening, **bump `llm.screen_version`** in settings.yaml. Stored results are tagged with the
version that produced them, so a bump re-screens everything exactly once.

**No test may assert on a user-tunable config value.** This bit three times over: tests read the
real resumes, then the Bay Area city list, then the availability date, and each retune broke
tests that were not about the thing being retuned. The rules now are: the `profile` fixture
loads `tests/fixtures/config/`, tests about a matcher pass their own list rather than reading
`settings`, and anything time-relative derives its moments from the configured value
(`TestScheduleGuard` from the send-hour floor, the timing tests from `available_from`). The
`settings` and `companies` fixtures still load the real `config/` — that is deliberate, and
covers validation of the files the repo actually ships.

## The docs, and who they are for

- **`README.md`** — someone who just found the repo. What it does, what's configurable, how to start.
- **`SETUP.md`** — someone configuring it. Prerequisites, the `/setup` skill, the manual route.
- **`.claude/skills/setup/SKILL.md`** — you, when running `/setup`. Interview, write config, verify.
- **`DESIGN.md`** — the three decisions worth understanding before changing scoring or dates.
- **`SCHEDULING.md`** — the cron-drift findings. Read before touching the schedule.
- **`CLAUDE.md`** (this file) — the rules and the gotchas.

Keep them in their lanes: don't put design rationale in the README, and don't put setup steps
here.

## Scheduling

**The pipeline runs locally; Actions cannot run it as shipped.** `config/profile.md` and
`config/resumes/` are gitignored, so a fork's Actions checkout has no profile and
`load_profile()` raises before any screening. This is true of the crons *and* of a
`workflow_dispatch` fired from a laptop — dispatching only asks GitHub to run, and GitHub
has nothing to run against. `scripts/run-local.sh` + `com.jobradar.local.plist` are the
default; `trigger-digest.sh` + `com.jobradar.daily.plist` are the dispatch pair, kept for
forks that commit their config to a *private* repo.

This caught a real first user: they followed SCHEDULING.md, got `FileNotFoundError` in CI,
and ran locally instead. If you are tempted to recommend the Actions route, say what it
requires first. **Never suggest un-ignoring the config on a public fork.**

The cron timing findings below still stand, and `SCHEDULING.md` has the detail. In short:

GitHub's `schedule` event fires, but on a low-traffic repo it can run **6–11 hours late**,
and GitHub's own docs name the cause: "High load times include the start of every hour. To
decrease the chance of delay, schedule your workflow to run at a different time of the hour."
So cron entries sit on **odd minutes**, never `:00`/`:30`, and a missing run should not be
read as a drop until ~11 hours have passed.

Three guards keep a drifted cron from sending at a useless time, layered because each was
added after a real failure:

- **One digest per local date** (`last_digest_sent`).
- **`run.earliest_send_hour_local`** — a new local date is not enough; it must also be past
  this local hour. Without it, a cron meant for yesterday afternoon lands at 00:37 local,
  starts a new calendar date, and sends "today's" digest before any of today's jobs exist.
  It sits one hour under `run.send_time_local` and **must never rise above it** — then every
  run skips and no digest is ever sent, the one way this guard fails quietly rather than
  loudly. `test_the_target_hour_is_not_blocked_by_its_own_floor` asserts they don't cross.
- **`run.min_hours_between_digests`** — a secondary midnight-edge gap guard.

`--force` bypasses all of them. `TestScheduleGuard` derives its moments from the configured
floor rather than hardcoding an hour, so retuning the target doesn't silently invert the tests.

Two gotchas worth not rediscovering:

- **`scripts/trigger-digest.sh` passes `force=false` deliberately.** The workflow's `force`
  input *defaults to true*. A forcing scheduled trigger would double-send on any day a cron
  also fires.
- **`actions/checkout` pins `github.sha` as resolved when a run is queued, not when it
  starts.** The concurrency group serializes runs but does not refresh their checkout, so a
  queued run reads `data/state.json` from before the run ahead of it committed, sees
  `last_digest_sent` as yesterday, and sends a duplicate. The "Refresh state from origin"
  step takes just the data files from the branch tip to prevent this; don't remove it, and
  don't widen it to the whole tree — a run should execute the code it was dispatched with.
- On macOS, the LaunchAgent script **must be installed outside `~/Desktop`** (use
  `~/.local/bin`). TCC denies a LaunchAgent access to `~/Desktop` without Full Disk Access,
  and the job dies with a bare "Operation not permitted".

## Commands

`uv` manages a pinned Python 3.12 venv (`uv venv --python 3.12`,
`uv pip install -e ".[dev]"`).

```bash
uv run jobradar discover                 # resolve companies.yaml -> data/boards.json (free)
uv run jobradar run --no-llm --dry-run   # fetch, dedupe, filter; writes nothing, sends nothing
uv run jobradar run --no-llm --dry-run --explain   # + filter funnel and drop reasons
uv run jobradar run --no-llm --dry-run --persist   # record as seen (status stays `new`)
uv run jobradar llm-check --dry-run      # backend, auth status and the prompt; calls nothing
uv run jobradar llm-check                # ONE real batch — the first live test
uv run jobradar send-test                # prove Gmail SMTP works before a real run
uv run jobradar deep <id>                # deep-analyze one job on demand (2 calls)
uv run jobradar backlog-report           # every cached-screened unseen job; zero LLM calls
uv run jobradar state | show <id> | mark <id> applied|skipped

uv run pytest
uv run pytest tests/test_filters.py::TestWholeWordMatching -q
uv run ruff check jobradar tests
```

Stack: Python 3.12, `httpx`, `pydantic`, `pyyaml`, `jinja2`, `click`, `pytest`, `ruff`. No
`anthropic` SDK — the CLI backend shells out instead.

## Facts verified against the live APIs (don't re-derive from memory)

- Greenhouse: `first_published` is the posting date — **not** `updated_at`, which moves on
  every edit and would manufacture fake freshness. `?content=true` is ~20x larger (9.2 MB vs
  443 KB for one board), so the pipeline lists without content, filters, then fetches details.
- Lever: `createdAt` is epoch **milliseconds**; descriptions come in the list call.
- Ashby: slugs are **case-sensitive** (`Abridge` works, `abridge` 404s), `isListed: false`
  postings are unlisted and must be dropped, and `location` is often an office nickname while
  `address.postalAddress` has the real city/country.
- SimplifyJobs publishes a structured feed at `.github/scripts/listings.json` on branch
  `dev` (not `main`) — parse that, never the README table. ~18,600 entries, ~3,100 `active`,
  and **no description field of any kind**, so every job from it is title-only. Its
  `date_posted` is when Simplify saw the job and `date_updated` moves on re-scrape, so take
  the earlier of the two and mark it `fuzzy`.
- Simplify barely overlaps the company boards — on a real run only 19 of its 2,616 jobs were
  cross-source duplicates. It is genuine extra coverage, not redundancy.
- JSearch's documented contract: `GET /search-v2`, **cursor** pagination (`cursor` +
  `num_pages`, there is no `page` param), `work_from_home` not `remote_jobs_only`, and job
  fields `job_id` / `job_title` / `employer_name` / `job_posted_at_datetime_utc` /
  `job_posted_at_timestamp` / `job_posted_at` (a relative string — never parse it into a
  date). **Unverified:** base URL, auth header and response envelope. They live in
  `jsearch.providers.*` in settings.yaml; `jobradar jsearch-check` confirms them with one
  request. Do not "fix" them from memory.
- JSearch free tier is 200 requests/**month**, so the monthly cap is the real constraint.
  Every request is charged to state before it is sent (a failed call still counts against the
  provider's quota), and config validation rejects a per-run cap that cannot survive a
  31-day month.
- "Member of Technical Staff" is the normal entry-to-mid IC title at AI labs, and a naive
  `staff` seniority rule drops all of them. `filters.strip_exceptions` removes
  `title_exclude_exceptions` phrases before exclusions are tested, so those survive while
  genuine "Staff Engineer" titles stay dropped. Don't collapse that back into a plain
  term list.
- A guessed board slug can hit a *different* company (`ashby/cursor` is not Anysphere).
  That's why `discover` classifies confidence and flags ambiguous boards for review.

## Working agreement

- Tests use **recorded fixtures — no live network calls in `pytest`**.
- When a source's real response shape differs from what the code assumes, trust the live API
  and say what changed.
