#!/bin/bash
# Trigger the daily digest workflow from this machine.
#
# Why this exists: GitHub's cron scheduler is unreliable for this repo. On 2026-11-24 all
# four of the morning cron slots were due and GitHub ran none of them -- no late run, no
# skipped run, no run record at all. The six cron entries in daily.yml are kept as a
# backup; this is the dependable path.
#
# Fires at 12:00 local (see the plist). `force=false` is load-bearing. The workflow_dispatch `force` input defaults to **true**,
# which bypasses the once-per-local-date guard. Forcing from a scheduled trigger would
# double-send on any day a GitHub cron also fires. With force=false the guard decides, so
# extra triggers are free: whichever gets there first sends, the rest skip in ~30s.
#
# Installed as a LaunchAgent -- see com.jobradar.daily.plist in this directory.

set -uo pipefail

GH=/opt/homebrew/bin/gh
REPO="${JOBRADAR_REPO:-YOUR_GITHUB_USER/YOUR_REPO}"
LOG="$HOME/Library/Logs/jobradar-trigger.log"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S %Z') $*" >> "$LOG"; }

if [[ ! -x "$GH" ]]; then
  log "FAILED: gh not found at $GH"
  exit 1
fi

# Network may not be up yet right after a wake-from-sleep. Retry a few times.
for attempt in 1 2 3 4 5; do
  if out=$("$GH" workflow run daily.yml --repo "$REPO" \
             -f dry_run=false -f force=false 2>&1); then
    log "triggered (attempt $attempt)"
    exit 0
  fi
  log "attempt $attempt failed: ${out//$'\n'/ }"
  sleep 30
done

log "FAILED: could not trigger after 5 attempts"
exit 1
