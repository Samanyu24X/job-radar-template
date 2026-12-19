# Scheduling

**Summary: run the pipeline on your own machine. GitHub's cron cannot do it as shipped.**

Two separate reasons, and the second is the hard one:

1. GitHub's scheduler runs **6-11 hours late** on a low-traffic repo, so a cron cannot
   deliver at an hour you choose. That is measured, not a style preference, and it took a
   week of run times to establish.
2. Your profile and resumes are gitignored, so **an Actions run has nothing to score you
   against** — it fails before screening. Making that route work takes a deliberate extra
   step, below.

## GitHub's cron is late, and it is late by hours

GitHub's own docs say it plainly:

> "High load times include the start of every hour. To decrease the chance of delay,
> schedule your workflow to run at a different time of the hour."

On a low-traffic personal repo, measured across eight days, scheduled runs landed **6 to 11
hours** after their nominal time. Every entry did eventually fire — nothing was dropped —
and the lateness shrank monotonically down the list of entries, like a queue draining.

Two practical consequences:

1. **Put cron entries on odd minutes**, never `:00` or `:30`.
2. **Do not read a missing run as a dropped run** until about 11 hours have passed. It is
   probably still queued.

The deeper consequence is that a cron entry cannot deliver at a time you choose. If you want
a digest at noon and you write `0 19 * * *`, you will get it somewhere between dinner and the
following morning.

## The failure this actually caused

A cron entry nominally at 21:47 UTC ran **10 hours 50 minutes late**. It crossed local
midnight, started a new calendar date, and sent "today's" digest at 00:37 local — *before any
of that day's jobs had been posted*. It then marked the day as sent, so the real midday run
had nothing left to do.

The digest arrived. It was just empty of everything that mattered.

## The three guards

Each was added after a real failure, and each has a regression test named after it.

1. **One digest per local date** — `last_digest_sent` in `data/state.json`.
2. **`run.earliest_send_hour_local`** — a new local date is not enough; it must also be past
   this local hour. This is what stops the 00:37 send above.
3. **`run.min_hours_between_digests`** — a secondary gap guard for the midnight edge.

`--force` bypasses all three.

### The floor and the target move together

`run.earliest_send_hour_local` sits **one hour below** `run.send_time_local`. Its second job
is stopping an early cron from pre-empting your intended send time.

**It must never rise above the target.** If it does, every run skips and no digest is ever
sent — the one way this guard fails quietly rather than loudly.
`test_the_target_hour_is_not_blocked_by_its_own_floor` asserts they don't cross, and
`TestScheduleGuard` derives all its test moments from the configured floor, so retuning the
target cannot silently invert the tests.

## The run happens on your machine, not in CI

**`config/profile.md` and `config/resumes/` are gitignored, so a fork's Actions checkout
does not contain them.** `load_profile()` raises `FileNotFoundError` before any screening.
That is true of the GitHub crons *and* of a `workflow_dispatch` fired from your laptop —
the dispatch only asks GitHub to run, and GitHub has no profile to run against.

So the default is to run the pipeline locally. Nothing needs a repository secret, an OAuth
token, or your profile leaving your machine.

## Setting up the local run (macOS)

`scripts/run-local.sh` runs the pipeline; `scripts/com.jobradar.local.plist` schedules it
through launchd. Both ship with placeholders you must edit.

```bash
# 1. Install the script OUTSIDE the repo — see the TCC warning below
mkdir -p ~/.local/bin
cp scripts/run-local.sh ~/.local/bin/jobradar-run.sh
chmod +x ~/.local/bin/jobradar-run.sh

# 2. Edit the plist: replace YOUR_USERNAME and set JOBRADAR_DIR to your checkout
cp scripts/com.jobradar.local.plist ~/Library/LaunchAgents/

# 3. Load it, then prove it works without waiting for noon
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.jobradar.local.plist
launchctl kickstart -k gui/$(id -u)/com.jobradar.local
tail -f ~/Library/Logs/jobradar-run.log
```

The script handles four things a scheduled run gets wrong on its own:

- **`PATH`.** launchd starts jobs with a minimal environment that has neither `uv` nor
  `claude`. The script sets a full `PATH` itself.
- **`ANTHROPIC_API_KEY`.** It unsets it. If your shell exports one, Claude Code would bill
  the API instead of your subscription — the backend refuses to start rather than allow it,
  so a scheduled run would simply fail.
- **The network.** A firing replayed on wake-from-sleep often starts before Wi-Fi
  associates. It waits for connectivity rather than reporting a quiet day.
- **Overlap.** An atomic lock keeps two firings from running at once, and clears itself if
  the previous run died, so a crash cannot wedge the schedule permanently.

Three things that will bite you:

- **Install the script outside `~/Desktop`, `~/Documents` and `~/Downloads`.** macOS TCC
  denies a LaunchAgent access to those without Full Disk Access, and the job dies with a
  bare "Operation not permitted" and no explanation. `~/.local/bin` is fine.
- **`launchctl kickstart` runs it for real.** Once the day's digest is out, a second firing
  is a ~1s no-op — that is `--only-if-due` doing its job, not a failure:
  `Skipping: today's digest (YYYY-MM-DD) has already been sent.`
- **launchd replays a firing missed while asleep**, coalescing several missed firings into
  one, on the next wake. A firing missed while the machine was powered off is simply lost.

Two firings a few hours apart is a good setup: the first is your intended send, the second
catches a day you opened the laptop late. The once-per-local-date guard makes the second
one free.

## If you want the Actions route anyway

It is a real option, but only if you accept one of these:

1. **Commit your config to a private fork.** Un-ignore `config/profile.md` and
   `config/resumes/`, and keep the repo private — your profile and resumes then live in
   GitHub. This is the only change that makes `daily.yml` work as shipped.
2. **Inject the config at run time** from repository secrets, written into `config/` before
   the run. Nothing in this repo does that for you.

Either way you also need the repository secrets in README's table
(`CLAUDE_CODE_OAUTH_TOKEN`, `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`), and Actions enabled on
the fork. **Do not un-ignore your config on a public fork.**

One more thing to weigh before you paste that token: **the dispatch route stores a
subscription credential in GitHub's secret store and runs the CLI on GitHub's runner.** The
local run keeps your Claude login on your own machine and sends nothing anywhere — it is the
only path where no credential of yours passes through a third party. Running Claude Code
headless on a schedule for your own use is fine; which service holds the token is a separate
decision, and worth making deliberately rather than by following the shortest set of steps.

`scripts/trigger-digest.sh` and `com.jobradar.daily.plist` are the dispatch-route pair, kept
for that case. They fire `workflow_dispatch` with `force=false` — load-bearing, because the
workflow's `force` input defaults to *true* and a forcing trigger would double-send on any
day a cron also fires.

## Aiming the cron backup

Since a cron entry arrives hours late, aim it at **when the delayed run would land**, not at
when you want the digest. An entry placed at the hour you actually want arrives overnight.

The floor is what actually protects your slot. The cron times are odds, not a promise.

## On Linux, or without a Mac

`scripts/run-local.sh` is bash and does nothing mac-specific except the log path, so a
systemd timer or an ordinary crontab entry on an always-on box works — point it at a
checkout that has your `config/`, and keep `--only-if-due` so repeat firings stay free.

An always-on machine is strictly better than a laptop here: the one gap in the launchd setup
is a firing missed while the Mac is powered off, and a box that never sleeps does not have
it.
