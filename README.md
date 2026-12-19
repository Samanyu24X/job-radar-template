# Job Radar

A self-hosted daily pipeline that collects early-career software and ML job postings, scores
them against **your** profile and resumes using the Claude Code CLI, and emails you a ranked
digest. You apply manually — it never applies for anything, and it never touches your inbox.

It runs on a **Claude subscription**, not an API key: there is no per-token billing.

```
sources ──► normalize ──► dedupe ──► hard filters ──► cheap model screens
                                                            │
                               weighted score + interest bonus + freshness (in code)
                                                            │
                                            top N ──► strong model, deep analysis
                                                            │
                                            HTML digest ──► your inbox
```

## Getting started

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest            # passes on a fresh clone, before any config
cp .env.example .env     # Gmail app password, for sending the digest
```

Then, in this folder:

```
claude
/setup
```

The setup skill interviews you, writes your config, and runs the pipeline in dry-run mode so
you can see the results before anything is spent. See **[SETUP.md](SETUP.md)** for the
prerequisites and the manual route.

Read **[DESIGN.md](DESIGN.md)** before changing how scoring or dates work, and
**[SCHEDULING.md](SCHEDULING.md)** before relying on a daily schedule — GitHub's cron runs
*hours* late on small repos, which is the single most surprising thing in here.

## What you configure

Everything that makes this *yours* is in `config/`, never in code:

| File | What it holds |
|---|---|
| `config/profile.md` | Who you are, your timeline, what you want. Goes verbatim into the prompt. |
| `config/resumes/*.md` | Your resumes — any number, including one. |
| `config/settings.yaml` | Weights, filters, interest domains, locations, email, schedule. |
| `config/companies.yaml` | ~70 target companies to start from. Edit freely. |

Your profile and resumes are **gitignored**, so a public fork never carries them. Templates
for both live in `config/examples/`.

Three things that look like code constants are actually config:

- **Resumes** — `key`, `file`, `label` and `when` per resume. The `key` becomes an enum value
  the model returns; `when` is how it chooses between them.
- **Interest domains** — `interest_bonus.domains` *is* the flag vocabulary the screener is
  allowed to return. Add `fintech` or `climate` with a real `description` and the screener
  starts looking for it. Nothing else to change.
- **Scoring weights** — seven 0-10 subscores, weighted in code, summing to 100. The model is
  never asked for the final number.

## The daily email is a finder, not an analyst

Up to 10 jobs at three lines each, with a separate "title-only" section for postings that
arrived without a description. Deeper work is on demand: `jobradar deep <id>` for the full
resume-tailoring analysis, `jobradar show <id>` for the score breakdown, and
`jobradar backlog-report` to render everything screened-but-unseen in one page for free.

JSearch is optional and stays idle until `JSEARCH_API_KEY` exists. Its base URL, auth header
and response envelope could not be verified from public docs — run `jobradar jsearch-check`
to confirm them with a single request before relying on it.

## Usage

```bash
# Resolve each company in config/companies.yaml to its job board -> data/boards.json
# Free: public endpoints, no API keys, rate-limited to 2 req/s.
uv run jobradar discover
uv run jobradar discover --only "Figure"     # retry one company

# Fetch, dedupe and filter today's jobs. Writes nothing, sends nothing.
uv run jobradar run --no-llm --dry-run
uv run jobradar run --no-llm --dry-run --explain      # + the filter funnel and drop reasons
uv run jobradar run --no-llm --dry-run --limit 20     # just the top 20
uv run jobradar run --no-llm --dry-run --json         # machine-readable

# Record what's been seen (status stays `new` — nothing is consumed)
uv run jobradar run --no-llm --dry-run --persist

uv run jobradar run --no-llm --dry-run --sources boards,simplify   # skip metered sources

# The real thing: screen, analyse, render, send
uv run jobradar run                   # the daily pipeline (sends the email)
uv run jobradar run --dry-run         # render output/digest.html, send nothing
uv run jobradar run --only-if-due     # exit unless it's the local send window
uv run jobradar deep <job_id>         # on-demand deep analysis of one job
uv run jobradar backlog-report        # every unseen screened job -> output/backlog.html
uv run jobradar backlog-report --mark-shown   # ...and suppress them afterwards
uv run jobradar send-test             # prove Gmail SMTP works

uv run jobradar budget                # today's JSearch request plan + monthly allowance
uv run jobradar jsearch-check         # verify the JSearch contract with ONE request
uv run jobradar jsearch-check --raw --save-fixture   # + record a real fixture
uv run jobradar state                 # summarize data/state.json
uv run jobradar show <job_id>         # one job's history
uv run jobradar mark <job_id> applied # or: skipped
```

### A dry run never consumes a job

Digest eligibility is **"not emailed"**, not "not seen". `--persist` records jobs as seen with
status `new`; only an actual send marks them `emailed`. So a dry run, a crash, or a run that
stops at the budget cap leaves every job still eligible tomorrow. State writes are opt-in via
`--persist` on top of that.

### Freshness

Fresh postings win (see [DESIGN.md](DESIGN.md)). Company boards publish real posting dates (`exact`); JSearch
and SimplifyJobs publish relative or derived ones (`fuzzy`), so a job reposted today can look
brand new after a month open. On a cross-source duplicate the board record is canonical and a
fuzzy date never overwrites an exact one, even when it looks newer. Every digest entry shows
"posted N days ago" (`~N days ago` when fuzzy), ties break toward the newer posting, and
anything older than `freshness.stale_after_days` is penalized and barred from the
deep-analysis slots.

## Tests

```bash
uv run pytest                                     # whole suite
uv run pytest tests/test_filters.py -k whole_word  # one group
uv run pytest tests/test_filters.py::TestWholeWordMatching::test_intern_does_not_match_internal
```

Tests never touch the network: a `conftest.py` autouse fixture blocks socket connections, and
the source parsers are exercised through pure `parse()` classmethods against recorded
responses in `tests/fixtures/`.

### Sources

| Source | Cost | Dates | Descriptions |
|---|---|---|---|
| Greenhouse / Lever / Ashby boards | free | `exact` | yes |
| SimplifyJobs New-Grad-Positions | free | `fuzzy` | **none** — title-only |
| JSearch | metered (180/month) | `fuzzy` | yes |

SimplifyJobs is read from the structured feed the README is generated from
(`.github/scripts/listings.json` on branch `dev`), not by scraping the Markdown table. It
carries no descriptions at all, so those jobs are tagged **title-only**, are screened on
title and company alone, and never take a deep-analysis slot on that basis — they earn one
either by also appearing on a company board (which supplies the description for free) or
via a JSearch enrichment lookup. Its `degrees` field is a hard filter: PhD-only listings
are dropped, anything including Bachelor's or Master's is kept, and listings with no
degrees data are kept.

### Is a source earning its keep?

`--explain` and the digest footer report per-source contribution measured **after dedupe**:

```
  source       supplied  unique   dup  top N  uniq%  req/unique
  ashby            3214    3205   175      0   100%        free
  greenhouse       2906    2897   101      0   100%        free
  simplify         2616    2616   230      5   100%        free
  lever             334     333     7      0   100%        free
```

`unique` is the count no other source had — the number that matters for a metered source.
`req/unique` is API requests spent per unique job, so JSearch can be judged against its
180/month allowance rather than on raw volume. Attribution is measured before filtering, so
a filter change doesn't make a source look like it got worse.

### JSearch request budget

The JSearch free tier is **200 requests per month**, so the monthly allowance is the real
constraint, not the per-run one. `jobradar budget` shows where things stand.

- `max_requests_per_month: 180` is a hard stop, leaving headroom for manual runs.
- `max_requests_per_run: 5` — 5 x 31 days = 155, inside the monthly cap. Config validation
  rejects any combination that can't survive a 31-day month, so an unsustainable budget
  fails at startup rather than in week three.
- Enrichment (`max_enrichment_per_run: 2`) is **reserved out of** the per-run budget, not
  added to it. It is spent late in a run, after screening, so the reserve has to be set
  aside up front or the source queries would consume it. Unused reserve is not spent.
- That leaves 3 source requests: 1 generic keyword query and 2 employer queries.
- Employer queries **rotate** least-recently-queried-first across the 22 `ats: other`
  companies, so they cost 2 requests per run instead of 22 — each company comes up about
  every 11 days. Generic queries rotate the same way, cycling all six every 6 days.
- The monthly counter and the rotation ledger live in `data/state.json`, which the Actions
  workflow commits back, so the budget survives across runs.

## Running it daily

**Read [SCHEDULING.md](SCHEDULING.md) first.** The digest runs on **your machine**, not in
CI: `config/profile.md` and `config/resumes/` are gitignored, so an Actions checkout has
nothing to score you against and fails before screening. `scripts/run-local.sh` plus
`scripts/com.jobradar.local.plist` run it under launchd; a systemd timer or crontab works
the same way.

GitHub's scheduler is also 6-11 hours late on a low-traffic repo, so a cron here cannot
deliver at an hour you pick. The Actions route is still available, but only if you commit
your config to a *private* fork or inject it from secrets — SCHEDULING.md covers both.

`--only-if-due` is what makes multiple triggers safe: it proceeds only past
`run.earliest_send_hour_local`, and only if today's digest hasn't already gone out. So a
local trigger, a cron, and a manual run can all fire on the same day and exactly one sends.

The workflow installs the Claude Code CLI, runs the test suite before sending (a broken
parser shouldn't mail a wrong digest), refreshes `data/` from the branch tip before running,
and commits `data/state.json` back so the screen cache, usage counters and job statuses
survive between runs. It also **fails fast if an `ANTHROPIC_API_KEY` secret exists**, since
that would silently move every call onto metered API billing.

**On a fork, workflows are disabled until you turn them on.** Open the **Actions** tab and
confirm the prompt, or no cron and no `workflow_dispatch` will ever fire. Secrets go in
**Settings → Secrets and variables → Actions → New repository secret**; a fork does not
inherit the upstream repo's secrets.

Repository secrets (note that this route keeps a subscription credential in GitHub's secret
store — the local run keeps your Claude login on your own machine; see SCHEDULING.md):

| Secret | Needed for | Where it comes from |
|---|---|---|
| `CLAUDE_CODE_OAUTH_TOKEN` | the LLM stages | `claude setup-token` (one-year, subscription-backed) |
| `GMAIL_ADDRESS` | sending | your Gmail address |
| `GMAIL_APP_PASSWORD` | sending | [App Passwords](https://myaccount.google.com/apppasswords), 2-Step Verification required |
| `JSEARCH_API_KEY` | JSearch only | optional; the source is skipped when absent |

## The backlog report

`jobradar backlog-report` renders every cached-screened, unseen job at or above
`min_score_for_email` into `output/backlog.html` — **zero LLM calls**, because every score
comes from the cached stage-1 results. It exists because new-grad hiring is a burst: the
autumn reqs are open now, and a digest releasing three a day would take a month to work
through them. Entries are only suppressed from the daily digest if you pass
`--mark-shown`.

## Configuration

Behavior is config-driven — tune the YAML/Markdown, not the code.

| File | What it controls |
|---|---|
| `config/settings.yaml` | Models, run limits, filters, scoring weights, freshness, email |
| `config/companies.yaml` | Target companies, tags, board slugs, `ats: other` for JSearch-only |
| `config/profile.md` | Who I am, timeline, interests, hard skips, writing rules |
| `config/resumes/*.md` | One file per resume, wired up in `resumes:` — **never edited by this tool** |
| `prompts/*.md` | The LLM prompts and their JSON schemas |

`data/boards.json` and `data/state.json` are committed on purpose: the Actions workflow
commits them back after each run, so they are written sorted and indented to diff cleanly.

### Boards flagged for review

`discover` classifies each hit as `confident`, `ambiguous` or `not_found`, because a guessed
slug can land on a *different* company's board. Ambiguous boards are used but re-flagged every
run until you confirm them and set `"verified_by_user": true` in `data/boards.json`.
