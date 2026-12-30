#!/usr/bin/env bash
# Minimal Lambda Cloud helper on top of the official Cloud API.
#
# API key: export LAMBDA_API_KEY=... or put it in ~/.config/lambda/api_key (chmod 600).
#
# Usage:
#   cloud/lambda.sh types                     # GPU types with capacity right now + price
#   cloud/lambda.sh keys                      # SSH key names registered at Lambda
#   cloud/lambda.sh up gpu_1x_a100 [region]   # launch, wait until active, print IP
#   cloud/lambda.sh up gpu_1x_a10 --fs data   # same, with persistent filesystem "data" attached
#                                         #   (region comes from the filesystem; mounted at /lambda/nfs/data)
#   cloud/lambda.sh up ... --max-hours 3      # cost guard 1: a watchdog on this Mac terminates the instance
#                                         #   after 3 hours (needs the Mac awake and online)
#   cloud/lambda.sh guard 3 train_gpt2.py /lambda/nfs/data/log/train.out
#                                         # cost guard 2, on the instance itself: terminates it after 3 hours,
#                                         #   10 min after train_gpt2.py stops, if it never starts within 30 min,
#                                         #   or if the file stops changing for 20 min (hang)
#   cloud/lambda.sh fs                        # list persistent filesystems (region, size used)
#   cloud/lambda.sh fs-create data us-east-1  # create one (storage is billed per GB per month)
#   cloud/lambda.sh ls                        # your running instances
#   cloud/lambda.sh ip                        # IP of the instance this script launched
#   cloud/lambda.sh push                      # rsync code + setup.sh to the instance
#   cloud/lambda.sh ssh                       # ssh in
#   cloud/lambda.sh pull <remote_path>        # copy a file/dir back (checkpoints, logs)
#   cloud/lambda.sh down                      # terminate (stops billing), also stops the Mac watchdog

set -euo pipefail

BASE="${LAMBDA_API_BASE:-https://cloud.lambdalabs.com/api/v1}"
SSH_KEY_NAME="${LAMBDA_SSH_KEY_NAME:-mac}"          # name of your key in the Lambda console
SSH_KEY_FILE="${LAMBDA_SSH_KEY_FILE:-$HOME/.ssh/id_ed25519}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."                                 # all relative paths below are from the repo root
STATE_FILE="$SCRIPT_DIR/.lambda_instance"           # holds the id of the launched instance
WATCHDOG_FILE="$SCRIPT_DIR/.lambda_watchdog"        # pid of the Mac-side watchdog
GUARD_KEY_FILE="$HOME/.config/lambda/guard_api_key" # optional separate API key copied to the instance by `guard`
PUSH_FILES=(train_gpt2.py fineweb.py gpt cloud/setup.sh)  # what `push` sends to the instance

if [[ -z "${LAMBDA_API_KEY:-}" && -f "$HOME/.config/lambda/api_key" ]]; then
  LAMBDA_API_KEY="$(<"$HOME/.config/lambda/api_key")"
fi
[[ -n "${LAMBDA_API_KEY:-}" ]] || { echo "Set LAMBDA_API_KEY or ~/.config/lambda/api_key" >&2; exit 1; }

api() {  # api METHOD PATH [JSON]
  local method="$1" path="$2" body="${3:-}"
  local args=(-sS --fail-with-body -u "$LAMBDA_API_KEY:" -X "$method" "$BASE$path")
  [[ -n "$body" ]] && args+=(-H "Content-Type: application/json" -d "$body")
  local out
  if ! out="$(curl "${args[@]}")"; then
    echo "API error on $method $path: $(jq -r '.error | "\(.code): \(.message) \(.suggestion // "")"' <<<"$out" 2>/dev/null || echo "$out")" >&2
    return 1
  fi
  printf '%s\n' "$out"
}

instance_id() {
  [[ -f "$STATE_FILE" ]] || { echo "No launched instance recorded ($STATE_FILE)" >&2; exit 1; }
  cat "$STATE_FILE"
}

instance_ip() {
  local id
  id="$(instance_id)"  # separate assignment so set -e stops here when no instance is recorded
  api GET "/instances/$id" | jq -r '.data.ip // empty'
}

ssh_opts=(-i "$SSH_KEY_FILE" -o StrictHostKeyChecking=accept-new)

terminate_id() {
  api POST /instance-operations/terminate "$(jq -n --arg i "$1" '{instance_ids:[$i]}')" \
    | jq -r '.data.terminated_instances[] | "terminated \(.id) (\(.status))"'
}

stop_watchdog() {
  if [[ -f "$WATCHDOG_FILE" ]]; then
    kill "$(cat "$WATCHDOG_FILE")" 2>/dev/null && echo "Stopped Mac watchdog."
    rm -f "$WATCHDOG_FILE"
  fi
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  types)
    api GET /instance-types | jq -r '
      .data[] | select(.regions_with_capacity_available | length > 0)
      | "\(.instance_type.name)\t$\(.instance_type.price_cents_per_hour / 100)/h\t\([.regions_with_capacity_available[].name] | join(","))"' \
      | sort | column -t -s $'\t'
    ;;

  keys)
    api GET /ssh-keys | jq -r '.data[].name'
    ;;

  up)
    type="" region="" fs="" max_hours=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --fs) fs="${2:?--fs needs a filesystem name}"; shift 2 ;;
        --max-hours) max_hours="${2:?--max-hours needs a number}"; shift 2 ;;
        *) if [[ -z "$type" ]]; then type="$1"; else region="$1"; fi; shift ;;
      esac
    done
    [[ -n "$type" ]] || { echo "usage: up <instance_type> [region] [--fs name] [--max-hours N]" >&2; exit 1; }
    if [[ -n "$fs" ]]; then
      fs_region="$(api GET /file-systems | jq -r --arg n "$fs" '.data[] | select(.name == $n) | .region.name')"
      [[ -n "$fs_region" ]] || { echo "Filesystem '$fs' not found. See 'cloud/lambda.sh fs'." >&2; exit 1; }
      if [[ -n "$region" && "$region" != "$fs_region" ]]; then
        echo "Filesystem '$fs' lives in $fs_region, not $region. An instance can only attach a filesystem in its own region." >&2; exit 1
      fi
      region="$fs_region"
      has_capacity="$(api GET /instance-types | jq -r --arg t "$type" --arg r "$region" \
        '[.data[$t].regions_with_capacity_available[]?.name] | index($r) != null')"
      [[ "$has_capacity" == "true" ]] || { echo "No $type capacity in $region (where '$fs' lives) right now." >&2; exit 1; }
    fi
    if [[ -f "$STATE_FILE" ]]; then
      echo "Instance $(cat "$STATE_FILE") already recorded. Run 'cloud/lambda.sh down' first." >&2; exit 1
    fi
    if [[ -z "$region" ]]; then
      region="$(api GET /instance-types | jq -r --arg t "$type" '.data[$t].regions_with_capacity_available[0].name // empty')"
      [[ -n "$region" ]] || { echo "No capacity for $type right now. Try 'cloud/lambda.sh types'." >&2; exit 1; }
    fi
    echo "Launching $type in $region${fs:+ with filesystem $fs} ..."
    body="$(jq -n --arg r "$region" --arg t "$type" --arg k "$SSH_KEY_NAME" --arg fs "$fs" \
      '{region_name:$r, instance_type_name:$t, ssh_key_names:[$k], quantity:1, name:"nanogpt"}
       + (if $fs == "" then {} else {file_system_names:[$fs]} end)')"
    id="$(api POST /instance-operations/launch "$body" | jq -r '.data.instance_ids[0]')"
    echo "$id" > "$STATE_FILE"
    echo "Instance $id launched. Billing has started."
    if [[ -n "$max_hours" ]]; then
      deadline=$(( $(date +%s) + $(awk -v h="$max_hours" 'BEGIN{printf "%d", h*3600}') ))
      cents="$(api GET /instance-types | jq -r --arg t "$type" '.data[$t].instance_type.price_cents_per_hour')"
      nohup caffeinate -i "$SCRIPT_DIR/lambda.sh" watchdog "$id" "$deadline" >"$SCRIPT_DIR/.lambda_watchdog.log" 2>&1 &
      echo $! > "$WATCHDOG_FILE"
      echo "Mac watchdog: terminates $id at $(date -r "$deadline" '+%H:%M %Z') (max ~\$$(awk -v c="$cents" -v h="$max_hours" 'BEGIN{printf "%.0f", c*h/100}'))."
    fi
    echo "Waiting for it to become active ..."
    while true; do
      read -r status ip < <(api GET "/instances/$id" | jq -r '"\(.data.status) \(.data.ip // "-")"')
      echo "  status=$status ip=$ip"
      [[ "$status" == "active" && "$ip" != "-" ]] && break
      [[ "$status" == "terminated" || "$status" == "unhealthy" ]] && { echo "Instance is $status" >&2; exit 1; }
      sleep 15
    done
    echo "Ready: ssh ubuntu@$ip   (or cloud/lambda.sh ssh)"
    ;;

  watchdog)  # internal, started by `up --max-hours`: wait until the deadline, then terminate
    id="${1:?}" deadline="${2:?}"
    while (( $(date +%s) < deadline )); do
      status="$(api GET "/instances/$id" 2>/dev/null | jq -r '.data.status // empty' || true)"
      [[ "$status" == "terminated" ]] && { echo "$id already terminated, watchdog done."; exit 0; }
      sleep 60
    done
    echo "$(date) deadline reached, terminating $id"
    for _ in 1 2 3 4 5; do terminate_id "$id" && break; sleep 30; done
    [[ "$(cat "$STATE_FILE" 2>/dev/null)" == "$id" ]] && rm -f "$STATE_FILE"
    rm -f "$WATCHDOG_FILE"
    ;;

  guard)
    hours="${1:?usage: guard <max_hours> [process] [stale_file] [stale_min]}"
    proc="${2:-train_gpt2.py}" stale_file="${3:-}" stale_min="${4:-20}"
    id="$(instance_id)"
    ip="$(instance_ip)"
    if [[ -f "$GUARD_KEY_FILE" ]]; then key_file="$GUARD_KEY_FILE"; else
      key_file="$HOME/.config/lambda/api_key"
      echo "Note: copying your main API key to the instance. A separate key in $GUARD_KEY_FILE is safer (revocable)." >&2
    fi
    deadline=$(( $(date +%s) + $(awk -v h="$hours" 'BEGIN{printf "%d", h*3600}') ))
    pattern="[${proc:0:1}]${proc:1}"  # bracketed so pgrep never matches the guard's own command line
    scp -q "${ssh_opts[@]}" cloud/instance_guard.sh "ubuntu@$ip:~/instance_guard.sh"
    scp -q "${ssh_opts[@]}" "$key_file" "ubuntu@$ip:~/.lambda_guard_key"
    ssh -n "${ssh_opts[@]}" "ubuntu@$ip" "chmod 600 ~/.lambda_guard_key && pkill -f '^bash /home/ubuntu/instance_guard.sh' ; \
      nohup bash ~/instance_guard.sh '$id' '$deadline' '$pattern' 10 30 '$stale_file' '$stale_min' > ~/guard.log 2>&1 < /dev/null & \
      sleep 1; cat ~/guard.log"
    echo "Instance guard running. Check it with: cloud/lambda.sh ssh 'cat ~/guard.log'"
    ;;

  fs)
    api GET /file-systems | jq -r '.data[] | "\(.name)\t\(.region.name)\t\(.mount_point // "-")\t\((.bytes_used // 0) / 1e9 | floor) GB used\tin_use=\(.is_in_use)"' \
      | column -t -s $'\t'
    ;;

  fs-create)
    name="${1:?usage: fs-create <name> <region>}"
    region="${2:?usage: fs-create <name> <region>}"
    api POST /filesystems "$(jq -n --arg n "$name" --arg r "$region" '{name:$n, region:$r}')" \
      | jq -r '.data | "created \(.name) in \(.region.name // "?"), mount point \(.mount_point // "?")"'
    ;;

  ls)
    api GET /instances | jq -r '.data[] | "\(.id)\t\(.instance_type.name)\t\(.status)\t\(.ip // "-")\t\(.region.name)"' \
      | column -t -s $'\t'
    ;;

  ip)
    instance_ip
    ;;

  push)
    ip="$(instance_ip)"
    rsync -avz --exclude __pycache__ -e "ssh ${ssh_opts[*]}" "${PUSH_FILES[@]}" "ubuntu@$ip:~/nanogpt/"
    echo "Pushed. Next: cloud/lambda.sh ssh, then: cd nanogpt && bash setup.sh"
    ;;

  ssh)
    exec ssh "${ssh_opts[@]}" "ubuntu@$(instance_ip)" "$@"
    ;;

  pull)
    remote="${1:?usage: pull <remote_path>}"
    [[ "$remote" == /* ]] || remote="~/nanogpt/$remote"  # absolute paths (e.g. /lambda/nfs/data/...) as-is
    rsync -avz -e "ssh ${ssh_opts[*]}" "ubuntu@$(instance_ip):$remote" ./lambda_out/
    ;;

  down)
    id="$(instance_id)"
    terminate_id "$id"
    rm -f "$STATE_FILE"
    stop_watchdog
    echo "Check 'cloud/lambda.sh ls' shows nothing running."
    ;;

  *)
    sed -n '2,27p' "$SCRIPT_DIR/lambda.sh"
    ;;
esac
