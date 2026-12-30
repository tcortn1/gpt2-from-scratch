#!/usr/bin/env bash
# Runs ON a Lambda instance (started by `./lambda.sh guard`). Terminates THIS instance through the
# Lambda API, so billing stops even when your Mac is asleep or offline, when one of these happens:
#   1. the hard deadline passes                                   (runaway run, forgotten instance)
#   2. the watched process was seen and is gone for IDLE_MIN min  (training finished or crashed)
#   3. the watched process never showed up within GRACE_MIN min   (setup failed, nothing started)
#   4. the watched file has not changed for STALE_MIN min while the process runs (hang, e.g. NCCL)
#
# Usage: instance_guard.sh <instance_id> <deadline_epoch> <process_regex> [idle_min] [grace_min] [stale_file] [stale_min]
# process_regex is passed bracketed, e.g. "[t]rain_gpt2.py", so it never matches this script's own command line.
set -u

ID="$1"
DEADLINE="$2"
PATTERN="$3"
IDLE_MIN="${4:-10}"
GRACE_MIN="${5:-30}"
STALE_FILE="${6:-}"
STALE_MIN="${7:-20}"
BASE="https://cloud.lambdalabs.com/api/v1"
KEY="$(<"$HOME/.lambda_guard_key")"

log() { echo "$(date -u +%FT%TZ) $*"; }

terminate() {
  log "TERMINATING $ID: $1"
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if curl -sS --fail -u "$KEY:" -X POST "$BASE/instance-operations/terminate" \
        -H "Content-Type: application/json" -d "{\"instance_ids\":[\"$ID\"]}"; then
      log "terminate request accepted"
      exit 0
    fi
    log "terminate request failed, retrying in 30s"
    sleep 30
  done
  log "giving up after 10 attempts"
  exit 1
}

start=$(date +%s)
last_seen=$start
seen=0
log "guard up: deadline $(date -u -d "@$DEADLINE" +%FT%TZ), watching '$PATTERN', idle ${IDLE_MIN}m, grace ${GRACE_MIN}m, stale ${STALE_FILE:-none} ${STALE_MIN}m"

while true; do
  now=$(date +%s)
  if pgrep -f "$PATTERN" >/dev/null; then
    seen=1
    last_seen=$now
  fi

  (( now >= DEADLINE )) && terminate "hard deadline reached"

  if (( seen )); then
    (( now - last_seen >= IDLE_MIN * 60 )) && terminate "process gone for ${IDLE_MIN} min (finished or crashed)"
    if [[ -n "$STALE_FILE" && -f "$STALE_FILE" ]] && (( now - last_seen < 120 )); then
      age=$(( now - $(stat -c %Y "$STALE_FILE") ))
      (( age >= STALE_MIN * 60 )) && terminate "$STALE_FILE not updated for ${STALE_MIN} min while the process runs (hang?)"
    fi
  else
    (( now - start >= GRACE_MIN * 60 )) && terminate "process never started within ${GRACE_MIN} min"
  fi

  sleep 60
done
