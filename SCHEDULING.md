# Scheduling

**Summary: trigger the run from your own machine. Treat GitHub's cron as a backup.**

That is not a style preference. It comes out of measuring this pipeline's actual run times
over a week, and it will save you the two weeks it took to work out.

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

## Setting up the local trigger (macOS)

`scripts/trigger-digest.sh` fires a `workflow_dispatch`, and
`scripts/com.jobradar.daily.plist` runs it on a schedule via launchd. Both ship with
placeholders you must edit.

```bash
# 1. Point the script at your repo
export JOBRADAR_REPO="yourname/your-repo"        # or edit REPO= in the script

# 2. Install it OUTSIDE ~/Desktop and ~/Documents — see the warning below
mkdir -p ~/.local/bin
cp scripts/trigger-digest.sh ~/.local/bin/jobradar-trigger.sh
chmod +x ~/.local/bin/jobradar-trigger.sh

# 3. Edit the plist: replace YOUR_USERNAME, set the times you want
cp scripts/com.jobradar.daily.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.jobradar.daily.plist
```

Three things that will bite you:

- **Install the script outside `~/Desktop`.** macOS TCC denies a LaunchAgent access to
  `~/Desktop` without Full Disk Access, and the job dies with a bare "Operation not
  permitted" and no explanation. `~/.local/bin` is fine.
- **The trigger passes `force=false` deliberately.** The workflow's `force` input *defaults
  to true*. A forcing scheduled trigger would double-send on any day a cron also fires.
- **launchd replays a firing missed while asleep**, coalescing several missed firings into
  one, on the next wake. A firing missed while the machine was powered off is simply lost —
  which is exactly what the cron backup is for.

Two firings a few hours apart is a good setup: the first is your intended send, the second
catches a day you opened the laptop late. The once-per-local-date guard makes the second one
free.

## Aiming the cron backup

Since a cron entry arrives hours late, aim it at **when the delayed run would land**, not at
when you want the digest. An entry placed at the hour you actually want arrives overnight.

The floor is what actually protects your slot. The cron times are odds, not a promise.

## On Linux, or without a Mac

Any scheduler that can make one authenticated HTTP call works — a systemd timer, a cron job
on an always-on box, or a second machine. The script only needs `gh` and a repo it can
dispatch.
