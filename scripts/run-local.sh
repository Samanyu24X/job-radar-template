#!/bin/bash
# Run the digest on THIS machine, on a schedule. This is the default daily trigger.
#
# Why local rather than GitHub Actions: `config/profile.md` and `config/resumes/` are
# gitignored, so a fork's checkout does not contain them and `load_profile()` raises before
# any screening. Running here uses the files you actually have. See SCHEDULING.md for the
# Actions route and what it costs to make it work.
#
# Install OUTSIDE the repo and outside ~/Desktop, ~/Documents and ~/Downloads: macOS TCC
# denies a LaunchAgent access to those without Full Disk Access, and the job dies with a
# bare "Operation not permitted".
#
#   mkdir -p ~/.local/bin
#   cp scripts/run-local.sh ~/.local/bin/jobradar-run.sh
#   chmod +x ~/.local/bin/jobradar-run.sh
#   # edit JOBRADAR_DIR below, or export it in the plist
#   cp scripts/com.jobradar.local.plist ~/Library/LaunchAgents/
#   launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.jobradar.local.plist
#
# Test it without waiting for the schedule:
#   launchctl kickstart -k gui/$(id -u)/com.jobradar.local
#   tail -f ~/Library/Logs/jobradar-run.log

set -uo pipefail

# --- settings ---------------------------------------------------------------------
# Where the repo lives. Export JOBRADAR_DIR in the plist to avoid editing this file.
JOBRADAR_DIR="${JOBRADAR_DIR:-$HOME/REPLACE_WITH/path/to/job-radar-template}"
LOG="$HOME/Library/Logs/jobradar-run.log"
LOCK="${TMPDIR:-/tmp}/jobradar-run.lock"
NET_HOST="https://raw.githubusercontent.com"
NET_TRIES=10          # ~5 min of retries; a wake-from-sleep run starts with no network
NET_SLEEP=30

# launchd starts jobs with a minimal PATH that has neither `uv` nor `claude`.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

# The backend refuses to start if this is set, because Claude Code would bill the API
# instead of the subscription. A login shell may export it; a scheduled run must not.
unset ANTHROPIC_API_KEY

log() { echo "$(date '+%Y-%m-%d %H:%M:%S %Z') $*" >> "$LOG"; }

# --- one run at a time ------------------------------------------------------------
# mkdir is atomic, so this is a real mutex. A crashed run would otherwise wedge the
# schedule forever, so a lock whose owner is gone is cleared rather than trusted.
if ! mkdir "$LOCK" 2>/dev/null; then
  if [[ -f "$LOCK/pid" ]] && kill -0 "$(cat "$LOCK/pid")" 2>/dev/null; then
    log "skip: run $(cat "$LOCK/pid") still going"
    exit 0
  fi
  log "clearing stale lock"
  rm -rf "$LOCK"
  mkdir "$LOCK" 2>/dev/null || { log "FAILED: could not take lock"; exit 1; }
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

log "start"

# --- preconditions ------------------------------------------------------------------
if [[ ! -d "$JOBRADAR_DIR" ]]; then
  log "FAILED: JOBRADAR_DIR does not exist: $JOBRADAR_DIR"
  exit 1
fi
cd "$JOBRADAR_DIR" || { log "FAILED: could not cd to $JOBRADAR_DIR"; exit 1; }

if ! command -v uv >/dev/null 2>&1; then
  log "FAILED: uv not on PATH ($PATH)"
  exit 1
fi
if [[ ! -f config/profile.md ]]; then
  log "FAILED: config/profile.md is missing — run /setup first"
  exit 1
fi

# --- wait for the network -------------------------------------------------------------
# A firing replayed on wake-from-sleep often starts before Wi-Fi associates. Without this
# the run fails every source and sends a digest that looks like a quiet day.
for attempt in $(seq 1 "$NET_TRIES"); do
  if curl -fsS --max-time 5 -o /dev/null "$NET_HOST" 2>/dev/null; then
    [[ "$attempt" -gt 1 ]] && log "network up after $attempt attempt(s)"
    break
  fi
  if [[ "$attempt" -eq "$NET_TRIES" ]]; then
    log "FAILED: no network after $NET_TRIES attempts"
    exit 1
  fi
  sleep "$NET_SLEEP"
done

# --- run --------------------------------------------------------------------------
# --only-if-due does the deciding: at most one digest per local date, and nothing before
# run.earliest_send_hour_local. So a second firing is a ~1s no-op once the day is sent,
# and extra firings are free.
out=$(uv run jobradar run --only-if-due --quiet 2>&1)
status=$?

printf '%s\n' "$out" >> "$LOG"
log "exit $status"
exit "$status"
