# Design notes

Three decisions that are easy to get wrong and expensive to discover late. Everything else
in this project is ordinary; these are the parts worth reading before you change anything.

## 1. Freshness is first-class

On the margin a fresh posting beats a stale one of equal score — a 1-day-old match is worth
more than an identical 10-day-old one, because the 10-day-old one already has 200
applicants. So dates are not metadata here, they are part of the ranking.

**Date trust, highest to lowest:**

| Trust | Sources | Why |
|---|---|---|
| `exact` | Greenhouse / Lever / Ashby | The board APIs return a real published timestamp for the posting itself. |
| `fuzzy` | JSearch, SimplifyJobs | Relative or derived dates — "3 days ago", or when an aggregator first saw it. A job reposted today looks brand new even if it has been open a month. |
| `unknown` | — | No date at all. Falls back to `first_seen_at`. |

The rules, all enforced in `freshness.py`:

- Every `Job` carries `posted_at`, `posted_at_source` and `date_trust`.
- **Cross-source dedupe prefers the exact date.** When the same job (same fingerprint)
  arrives from more than one source, the company-board record is canonical: its `posted_at`,
  `url`/`apply_url` and description win. The others merge in only as `also_seen_in` entries.
  **A fuzzy date never overwrites an exact one, even when the fuzzy date is newer.**
- With only fuzzy dates, take the *earliest* plausible date rather than the newest, and show
  it as approximate (`~N days ago`) so the reader knows not to trust it.
- Postings older than `freshness.stale_after_days` are lower priority **even though they are
  new to you**: a score penalty, pushed below fresh jobs when choosing the top N, and never
  allowed to displace a fresh job from a deep-analysis slot.

Why this is load-bearing: the aggregator sources are much larger than the board sources, and
their dates are the untrustworthy ones. Without the precedence rule, a Simplify re-scrape
would silently promote month-old postings above genuinely new ones every single day, and the
digest would look fine while being wrong.

`tests/test_freshness.py::TestCrossSourcePrecedence` covers it.

## 2. A dry run must never consume a job

Digest eligibility is **"not emailed"**, never "not seen".

- `first_seen_at` is recorded on any run, dry or not.
- Only an actual send sets `status: emailed`.
- So a dry run, a crash, or a run that hits the budget cap leaves every job still eligible
  tomorrow.

If this inverts, one dry run silently swallows a day of postings — they're in state, so
never shown again, but never emailed either. Nothing fails loudly; you just quietly stop
seeing jobs. `tests/test_state.py` covers it.

## 3. The model never returns the final score

The screening model returns seven 0–10 subscores and a set of flags. **Code** applies
`scoring_weights`, the `interest_bonus`, and the freshness adjustment.

This split exists because a single "rate this 0-100" number is unauditable and drifts
between runs. Subscores are comparable across jobs and across days, and the weighting is
something you can retune against real output without touching a prompt — which is how the
shipped weights were arrived at.

Two consequences worth keeping:

- **Timing is computed in code** (`timing.py`), from `timing.available_from`. The model is
  bad at date arithmetic and its only timing job is the `already_started` disqualification.
- **The interest bonus is capped** (`interest_bonus.max_total`). Uncapped, a role matching
  three domains collected +5.5 and pinned `domain_interest` at 10, which let a job with a
  skills score of 1-3 outrank a genuine fit. An interest bonus should tilt a close call,
  never overrule the skills judgment.

## Cost discipline is structural, not a setting

The order of operations is the budget:

```
code filters  ──►  cheap model screens survivors  ──►  strong model sees only the top N
```

Every filter that needs no description runs before any network detail fetch; every filter
runs before any LLM call. The shared profile+resumes prefix is byte-identical across every
call in a run, so it caches. Screen results are cached on content hash + `screen_version`,
so a re-run re-screens nothing.

If you add a stage, add it inside this order rather than alongside it.
