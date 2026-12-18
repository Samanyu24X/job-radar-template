# Setup

This project needs to know who you are before it can rank jobs for you: your timeline, where
you want to work, what you want to work on, and your resumes. That lives in two files you
write once.

**The fastest way is to let Claude Code do it with you.** Open this folder and run:

```
claude
```

then:

```
/setup
```

It will interview you, write `config/profile.md` and `config/settings.yaml`, suggest
companies, and run the pipeline in dry-run mode so you can see the results before anything
costs you a call. Skip to [Prerequisites](#prerequisites) first.

If you would rather do it by hand, [Manual setup](#manual-setup) is below.

## Prerequisites

1. **Python 3.12 and [uv](https://docs.astral.sh/uv/)**

   ```bash
   uv venv --python 3.12
   uv pip install -e ".[dev]"
   uv run pytest        # should pass before you configure anything
   ```

   The test suite runs against a fictional profile, so a green run on a fresh clone means the
   install is good.

2. **A Claude subscription and the Claude Code CLI on your PATH.** This project shells out to
   `claude -p`; there is no API key and no per-token billing. Check with `claude --version`.

3. **A Gmail account with an App Password**, if you want the digest emailed. Create one at
   <https://myaccount.google.com/apppasswords> (requires 2-Step Verification), then:

   ```bash
   cp .env.example .env
   # fill in GMAIL_ADDRESS and GMAIL_APP_PASSWORD
   ```

   Gmail is used **only to send**. Nothing here reads your mailbox.

4. **Optional: a JSearch (RapidAPI) key** to widen coverage to companies on Workday and custom
   portals. The free tier is 200 requests/month, which the budget logic respects. Leave
   `JSEARCH_API_KEY` blank to run on the three public board sources alone.

## Manual setup

```bash
cp config/examples/profile.md config/profile.md
cp -R config/examples/resumes config/resumes
```

Both are gitignored, so your details stay out of git even if you fork this publicly.

Then edit, in rough order of how much they matter:

### 1. `config/profile.md`

Free-form Markdown that goes verbatim into the model's prompt. The example shows the shape.
Be concrete about **when you can start** and **where you will work** — those drive two of the
five scoring weights. Be honest about what you have not done; inflating here produces
confidently wrong matches.

### 2. `config/resumes/` and the `resumes:` block in settings.yaml

```yaml
resumes:
  - key: ai_ml
    file: ai_ml.md
    label: "AI/ML"
    when: "the role's core is ML, LLM or AI work"
```

One resume is fine — delete the second entry. `key` is what the model returns, `file` is read
from `config/resumes/`, `when` is how it chooses between them, `label` is what the digest
prints.

### 3. `config/settings.yaml`

The values worth setting first:

| Key | What it does |
|---|---|
| `timing.available_from` | The earliest date you could actually start. Everything in `timing` is relative to it. |
| `filters.locations.preferred` | Cities you'd happily work in, as they appear in postings. Include the metro name too ("Bay Area"). |
| `interest_bonus.domains` | The fields you care about. **These flags are the vocabulary the screener looks for** — add your own. |
| `scoring_weights` | How the seven subscores combine. Must sum to 100. |
| `email.to` / `email.from` | Where the digest goes. |
| `run.send_time_local` | The hour you want it. Read `SCHEDULING.md` before relying on this. |

### 4. `config/companies.yaml`

Ships with ~70 AI, robotics, health-tech and big-tech companies as a starting point. Add your
own targets and delete what you don't care about, then:

```bash
uv run jobradar discover    # resolves each to its job board; free, no API keys
```

Review anything it marks **ambiguous** — a guessed slug can land on a different company
entirely.

## Check it before spending anything

```bash
uv run jobradar run --no-llm --dry-run --explain
```

No LLM calls, no email, nothing written. `--explain` prints the filter funnel, which is the
fastest way to tell an over-tight filter from a genuinely quiet day. Look for:

- the funnel counts look sane and nothing obviously good was dropped
- every job shows a posting age, and board jobs show `exact` trust
- a second run reports the **same** jobs, not zero — nothing was emailed, so nothing was
  consumed

### Check your Claude credentials — free

```bash
uv run jobradar llm-check --dry-run
```

Calls nothing. It prints which backend it resolved, **whether you are signed in** and on what
(`auth: local login, subscription — no per-call billing`), your month-to-date usage, the caps,
and the exact `claude -p` command it would run. `claude --version` only proves the CLI is
installed; this proves it is signed in. If it isn't, run `claude auth login`.

### Prove email works — free

```bash
uv run jobradar send-test
```

Sends one short test message to `email.to` over Gmail SMTP. Do this before the first real
run, so a bad App Password surfaces now rather than after you've spent calls building a
digest that can't be delivered.

### Then one real call, before a whole run

```bash
uv run jobradar llm-check        # screens ONE small batch and reports usage
```

Real token counts and a cost estimate for a single batch — the honest way to judge what a
full run costs before you make one.

### What the first run will and won't cover

`run.max_jobs_to_screen` (150 by default) caps how many survivors get screened, and it keeps
the **newest**. On a first run that is usually ~1,800 survivors, so recent aggregator
postings fill the cap and older roles at your target companies go unscreened. That is not a
misconfiguration and it evens out: later runs only see what is new, so the cap stops binding
after a few days.

To reach the older roles sooner, raise `run.max_jobs_to_screen` for a run or two — that is
the only thing that screens them, and it costs roughly one call per `batch_size` extra jobs.
(`jobradar backlog-report` won't help here: it re-renders jobs that were *already* screened,
so it can only show you what the cap already let through.)

### Then the real thing

```bash
uv run jobradar run              # screens, scores, renders, sends
```

## Daily runs

See **`SCHEDULING.md`**. The short version: trigger it from your own machine and treat
GitHub's cron as a backup, because GitHub's scheduler runs hours late on small repos.
