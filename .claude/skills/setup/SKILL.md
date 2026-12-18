---
name: setup
description: Configure Job Radar for a new user — interview them, write config/profile.md, config/resumes/ and config/settings.yaml, pick target companies, then verify with a dry run. Use when someone has just cloned this repo, asks how to set it up, or asks to change who the pipeline is searching for.
---

# Job Radar setup

Your job is to turn a fresh clone into a configured pipeline. The person you're talking to
should end up with a working `jobradar run --no-llm --dry-run --explain` and an understanding
of what it printed.

Work **conversationally**. Ask a few questions at a time, not a wall of them. Write files as
you go and show what you wrote. Do not dump a finished config and ask them to check it.

## Before you start

Read `SETUP.md`, `config/examples/profile.md` and `config/settings.yaml`. The example profile
is the shape you're aiming for; the settings file's comments explain each knob.

Check the prerequisites and say plainly if one is missing:

```bash
claude --version          # the CLI this project shells out to
uv run pytest -q          # should pass before any config exists
```

A failing suite on a fresh clone is an install problem, not a config problem — fix that first.

## What to ask

Cover these. Follow up where an answer is vague, because vague answers here produce vague
rankings.

**Timeline.** When could they actually start full-time? For a student that's usually a few
weeks after coursework ends, not the graduation date. Get a date, not a season. → sets
`timing.available_from`.

**Location.** Which cities, in what order? Would they take remote? Would they move? Ask how
postings in their target market *write* the location — "Bay Area", "Greater Boston", "NYC" —
because matching is literal. → sets `filters.locations.preferred`, `accept_remote_us`,
`accept_other_us`.

**What they want to build.** Push past job titles to the actual work. "Backend" and "ML
infrastructure" rank very differently. Ask what they'd be disappointed *not* to work on. →
sets `interest_bonus.domains`.

**What to rule out.** Clearance requirements, unpaid roles, heavy travel, specific industries.
→ sets `filters.title_exclude_any` and the hard-skip section of `profile.md`.

**Resumes.** How many do they keep, and what distinguishes them? Ask them to paste each one,
or point you at a file. If they only have one, that is completely fine — configure one.

**Seniority.** Confirm the shipped `title_include_any` / `title_exclude_any` match what they
want. The defaults target new-grad and early-career.

## Writing the config

**`config/profile.md`** — their own words, organised like the example. This goes verbatim into
the cached prompt. Be specific about timing and location. Include a hard-skip list.

**`config/resumes/<file>.md`** — one file per resume, plain Markdown. Then wire them up:

```yaml
resumes:
  - key: ml
    file: ml.md
    label: "ML"
    when: "the role's core is ML, LLM or AI work"
```

Use keys that mean something to *them*. Keys must be lowercase slugs — they become JSON enum
values.

**`interest_bonus.domains`** — one entry per domain they named:

```yaml
- flag: climate
  points: 2
  description: "energy, grid, decarbonization or climate modeling work"
  emoji: "🌱"
```

**Write a real `description`.** It is what teaches the screener to detect the domain; a bare
flag name teaches it nothing. Scale: 2 = a real preference, 1 = a tiebreaker. Keep
`max_total` at 2-3 so interest can't overrule the skills judgment.

**`config/companies.yaml`** — suggest companies that fit what they described, and delete the
shipped ones that don't. Tag them, and point a domain's `company_tags` at a tag if their
postings don't advertise the domain.

Then confirm `email.to` / `email.from`, and tell them to put `GMAIL_ADDRESS` and
`GMAIL_APP_PASSWORD` in `.env` themselves. **Never ask them to paste a password to you.**

## Verify, in this order

```bash
uv run pytest -q                                  # config validates
uv run jobradar discover                          # free; resolves company -> job board
uv run jobradar run --no-llm --dry-run --explain  # no LLM calls, nothing sent
```

Read the funnel **with** them and say what it means:

- Large drops at `title` usually mean `title_include_any` is too narrow.
- Large drops at `location` mean the preferred list doesn't match how postings are written.
- Zero survivors is normal on a quiet day; zero survivors two days running is a filter problem.
- Every job should show a posting age, and board jobs should show `exact` trust.

Review the **ambiguous** boards from `discover` together. A guessed slug can land on a
different company entirely, so each one needs a human look.

Then tell them a second dry run reports the *same* jobs rather than zero — nothing was
emailed, so nothing was consumed.

Verify their Claude credentials before spending anything — this calls nothing:

```bash
uv run jobradar llm-check --dry-run
```

It reports the resolved backend and whether they are signed in. `claude --version` proves the
CLI is installed, not that it is authenticated. On an auth error, send them to
`claude auth login`.

If they configured email, prove it before spending anything:

```bash
uv run jobradar send-test        # one test message over Gmail SMTP
```

A bad App Password should surface here, not after a digest has been built.

Then, once the funnel looks right and they say go ahead, the first live call:

```bash
uv run jobradar llm-check        # one small batch, real usage numbers
```

## Rules

- **Never write `config/profile.md` or `config/resumes/` content they didn't give you.** Do not
  invent experience, metrics or technologies. If something is missing, ask.
- **Never edit a resume file after writing it** from their input. They are the source of truth.
- **Never commit `config/profile.md` or `config/resumes/`.** Both are gitignored; keep it that way.
- **Bump `llm.screen_version`** if you change `interest_bonus.domains` or `prompts/screen.md`
  after a run has already cached results.
- **Don't run `jobradar run` without `--no-llm --dry-run`** until they've seen the funnel and
  said to go ahead. The real run spends against their subscription.
- Point them at `SCHEDULING.md` for daily runs, and warn them that GitHub's cron is hours late
  on small repos. Don't let them rely on a bare cron for a specific hour.
