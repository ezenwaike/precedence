#!/usr/bin/env bash
# The final eval, unattended: every condition in configs/compare.yaml on every test split,
# then the comparison, the figures and the lenient zero-shot reading. Run only once every
# checkpoint is frozen, from the repo root, inside tmux, after scripts/setup_gpu.sh, under
# the auto-shutdown timer, e.g.:
#   STOP_CMD=$PWD/scripts/stop_pod.sh GRACE_MIN=30 scripts/gpu_session.sh run 6 -- scripts/final_eval.sh
#
# The job list comes from eval/final_plan.py: trained runs at their chosen checkpoints, then
# the base model. Splits already scored are skipped, so after a failure it can be rerun.
# Each job writes logs/final_eval/<job>.log; status.txt records every start, end and exit
# code. A failed job never stops the rest; compare, plots and lenient run only if every
# eval passed. Then everything needed off the machine goes into one file, $BUNDLE.
# DRY_RUN=1 echoes the jobs instead of running them (DRY_FAIL=<job> makes that one fail).
set -uo pipefail
cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-configs/compare.yaml}"
LOGS="${LOGS:-logs/final_eval}"
# Outside every folder it packs: tar fails on a folder that changes while it reads it.
BUNDLE="${BUNDLE:-final_bundle.tar.gz}"
PYTHON="${PYTHON:-uv run python}"
STATUS="$LOGS/status.txt"
mkdir -p "$LOGS"

log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

# job NAME LIMIT COMMAND...: one job, logged and time-limited; returns its exit code.
# stdin is /dev/null so a job can't swallow the job list the loop below is reading.
job() {
  local name=$1 limit=$2 code
  shift 2
  log "start $name (limit $limit): $*"
  if [[ -n "${DRY_RUN:-}" ]]; then
    echo "[dry run] timeout $limit $*" >"$LOGS/$name.log"
    code=0
    [[ "$name" == "${DRY_FAIL:-}" ]] && code=1
  else
    timeout --signal=INT --kill-after=10m "$limit" "$@" >"$LOGS/$name.log" 2>&1 </dev/null
    code=$?
    (( code == 124 )) && log "timeout $name: stopped after $limit"
  fi
  log "end   $name: exit $code"
  return "$code"
}

if ! plan=$($PYTHON -m eval.final_plan --config "$CONFIG"); then
  log "final eval not started: no job list (see the error above)"
  exit 1
fi
n_jobs=$(grep -c . <<<"$plan")
log "final eval starting at commit $(git rev-parse --short HEAD): $n_jobs eval jobs"

failed=""  # names of failed jobs, space-separated (a plain string works in any bash)
while IFS=$'\t' read -r name cmd; do
  [[ -z "$name" ]] && continue
  # $cmd is left unquoted on purpose: it splits into make's arguments (no spaces inside any)
  # shellcheck disable=SC2086
  job "$name" 1h $cmd || failed+=" $name"
done <<<"$plan"

if [[ -n "$failed" ]]; then
  log "eval job(s) failed, so compare, plots and lenient were skipped:$failed"
  log "rerun this script to retry them; finished splits are skipped"
else
  job compare 30m make compare || failed+=" compare"
  job plots 30m make plots || failed+=" plots"
  job lenient 30m make lenient || failed+=" lenient"
fi

# One file to copy off the machine: every result and log, plus the training logs the
# figures read. Adapters stay behind.
if [[ -n "${DRY_RUN:-}" ]]; then
  log "[dry run] would bundle results, logs and training logs into $BUNDLE"
else
  tar czf "$BUNDLE" results logs runs/*/log_history.json runs/*/run.json \
    && log "bundled into $BUNDLE ($(du -h "$BUNDLE" | cut -f1))" \
    || { log "bundle failed"; failed+=" bundle"; }
fi

log "final eval finished: ${failed:+failed:}${failed:-every job passed}"
[[ -z "$failed" ]]
