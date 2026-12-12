#!/usr/bin/env bash
# Auto-shutdown timer for a rented GPU machine (SPEC.md, "Storage and cost control").
#
#   scripts/gpu_session.sh run HOURS -- COMMAND...
#       Stop the machine after HOURS whatever happens, run COMMAND, then stop it GRACE_MIN
#       minutes (default 15) after COMMAND ends, leaving time to copy results off.
#   scripts/gpu_session.sh arm HOURS    Stop the machine after HOURS (interactive work).
#   scripts/gpu_session.sh status       Show when the machine will stop.
#   scripts/gpu_session.sh cancel       Disarm the timer.
#
# HOURS can be fractional (0.5 is 30 minutes). Arming again replaces the deadline.
# The timer runs detached and survives a dropped SSH connection; COMMAND does not, so start
# long jobs inside tmux.
#
# STOP_CMD is what stops the machine. Default: `runpodctl stop pod $RUNPOD_POD_ID` on a
# RunPod pod, otherwise `sudo shutdown -h now`. On some providers shutting down the OS does
# not stop billing: check yours and set STOP_CMD to its stop call if needed. Try it once
# per provider before a real run: GRACE_MIN=1 scripts/gpu_session.sh run 0.05 -- true
set -euo pipefail

GRACE_MIN="${GRACE_MIN:-15}"
POLL_SEC="${POLL_SEC:-10}"
STATE_DIR="${STATE_DIR:-$HOME/.gpu_session}"
if [[ -z "${STOP_CMD:-}" ]]; then
  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    STOP_CMD="runpodctl stop pod $RUNPOD_POD_ID"
  else
    STOP_CMD="sudo shutdown -h now"
  fi
fi
export GRACE_MIN POLL_SEC STATE_DIR STOP_CMD
DEADLINE="$STATE_DIR/deadline"
PIDFILE="$STATE_DIR/watchdog.pid"

usage() {
  sed -n '4,9p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

# seconds AMOUNT UNIT_SECONDS: a fractional amount of hours or minutes, as whole seconds.
seconds() {
  awk -v x="$1" -v unit="$2" \
    'BEGIN { if (x !~ /^[0-9]*\.?[0-9]+$/) exit 1; printf "%d\n", x * unit }' \
    || { echo "gpu_session: not a number: $1" >&2; return 2; }
}

watchdog_running() {
  [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null
}

# The watchdog polls the deadline file: past the deadline it stops the machine, and if the
# file is gone (cancel) it exits quietly. Re-arming only rewrites the file.
watchdog() {
  while deadline="$(cat "$DEADLINE" 2>/dev/null)"; do
    if (( $(date +%s) >= deadline )); then
      rm -f "$DEADLINE"
      echo "$(date) gpu_session: deadline reached, running: $STOP_CMD"
      eval "$STOP_CMD"
      exit 0
    fi
    sleep "$POLL_SEC"
  done
}

# arm SECONDS: stop the machine SECONDS from now.
arm() {
  mkdir -p "$STATE_DIR"
  echo $(( $(date +%s) + $1 )) >"$DEADLINE.tmp"
  mv "$DEADLINE.tmp" "$DEADLINE"
  if ! watchdog_running; then
    nohup bash "$0" _watchdog >>"$STATE_DIR/log" 2>&1 &
    echo $! >"$PIDFILE"
  fi
  echo "gpu_session: machine stops in $(( $1 / 60 )) min ($1 s) via: $STOP_CMD" >&2
}

status() {
  if [[ ! -f "$DEADLINE" ]]; then
    echo "gpu_session: no timer armed"
    return
  fi
  local left=$(( $(cat "$DEADLINE") - $(date +%s) ))
  echo "gpu_session: machine stops in $(( left / 60 )) min ($left s) via: $STOP_CMD"
  watchdog_running || echo "gpu_session: WARNING: the watchdog is not running; re-arm it"
}

case "${1:-}" in
  run)
    [[ $# -ge 4 && "$3" == "--" ]] || usage
    hours_s="$(seconds "$2" 3600)"
    grace_s="$(seconds "$GRACE_MIN" 60)"
    (( hours_s > 0 )) || { echo "gpu_session: HOURS must be above 0" >&2; exit 2; }
    shift 3
    arm "$hours_s"
    trap 'echo "gpu_session: interrupted" >&2' INT  # still re-arm the grace timer below
    set +e
    "$@"
    code=$?
    set -e
    echo "gpu_session: command exited with $code" >&2
    arm "$grace_s"
    echo "gpu_session: cancel with: $0 cancel" >&2
    exit "$code"
    ;;
  arm)
    [[ $# -eq 2 ]] || usage
    hours_s="$(seconds "$2" 3600)"
    (( hours_s > 0 )) || { echo "gpu_session: HOURS must be above 0" >&2; exit 2; }
    arm "$hours_s"
    ;;
  status) status ;;
  cancel)
    rm -f "$DEADLINE"
    echo "gpu_session: timer cancelled; the machine will not stop on its own" >&2
    ;;
  _watchdog) watchdog ;;
  *) usage ;;
esac
