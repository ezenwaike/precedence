#!/usr/bin/env bash
# Every GPU job of the training phase, unattended. Run from the repo root, inside tmux,
# after scripts/setup_gpu.sh, under the auto-shutdown timer, e.g.:
#   GRACE_MIN=2 scripts/gpu_session.sh run 30 -- scripts/run_all.sh
#
# On 1 GPU the jobs run one after another, most important first:
#   B0 and B1 on val (0.5B and 1.5B), GRPO smoke test (0.5B, 20 steps),
#   GRPO seed 1, SFT seed 1, GRPO seed 2, SFT seed 2
# On 4 or more GPUs they run in four parallel lanes instead (see `lanes`).
# BACKUP=1 adds a GRPO run at learning rate 2e-5, the spec's fallback.
# Every training run then has its checkpoint picked on val (make select).
#
# Never touches a test split. Each job writes logs/run_all/<job>.log; status.txt records
# every start, end and exit code, and summary.txt the val results at the end. A failed or
# timed-out job never stops the rest. DRY_RUN=1 echoes the jobs instead of running them
# (DRY_FAIL=<job> makes that one fail; GPUS=n picks the mode).
set -uo pipefail
cd "$(dirname "$0")/.."

LOGS="${LOGS:-logs/run_all}"
STATUS="$LOGS/status.txt"
SMOKE_DONE="$LOGS/.smoke_done"
SMOKE_WAIT_MIN="${SMOKE_WAIT_MIN:-45}"
POLL_SEC="${POLL_SEC:-10}"
mkdir -p "$LOGS"
rm -f "$SMOKE_DONE"

log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

# The longest each kind of job may run before it is stopped, so a hung job can't burn the
# whole budget. Generous: about twice the expected time.
time_limit() {
  case "$1" in
    eval-*) echo 1h ;;
    grpo_smoke-*) echo 1h ;;
    select-*) echo 3h ;;
    sft-*) echo 4h ;;
    grpo-*) echo 14h ;;
    *) echo 2h ;;
  esac
}

# job GPU NAME COMMAND...: one job on one GPU, logged and time-limited; returns its exit code.
job() {
  local gpu=$1 name=$2 code limit
  shift 2
  limit=$(time_limit "$name")
  log "start gpu$gpu $name (limit $limit): $*"
  if [[ -n "${DRY_RUN:-}" ]]; then
    echo "[dry run] CUDA_VISIBLE_DEVICES=$gpu timeout $limit $*" >"$LOGS/$name.log"
    sleep "${DRY_SLEEP:-1}"
    code=0
    [[ "$name" == "${DRY_FAIL:-}" ]] && code=1
  else
    CUDA_VISIBLE_DEVICES=$gpu timeout --signal=INT --kill-after=10m "$limit" "$@" \
      >"$LOGS/$name.log" 2>&1
    code=$?
    (( code == 124 )) && log "timeout gpu$gpu $name: stopped after $limit"
  fi
  log "end   gpu$gpu $name: exit $code"
  return "$code"
}

# train GPU NAME COMMAND...: a training job, then its checkpoint picked on val.
train() {
  local gpu=$1 name=$2
  shift 2
  job "$gpu" "$name" "$@" && job "$gpu" "select-$name" make select RUN_DIR="runs/$name"
}

evals() {
  local gpu=$1 model shots
  for model in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do
    for shots in 0 3; do
      job "$gpu" "eval-${model##*/}-${shots}shot" make eval MODEL="$model" SHOTS="$shots" SPLIT=val
    done
  done
}

smoke() { job "$1" grpo_smoke-seed1 make grpo CONFIG=configs/grpo_smoke.yaml; touch "$SMOKE_DONE"; }
grpo() { train "$1" "grpo-seed$2" make grpo TRAIN_SEED="$2"; }
sft() { train "$1" "sft-seed$2" make sft TRAIN_SEED="$2"; }
backup() {
  train "$1" grpo-lr2e-5-seed1 make grpo TRAIN_SEED=1 NAME=grpo-lr2e-5-seed1 \
    SET=trainer.learning_rate=2e-5
}

wait_for_smoke() {
  local deadline=$(( $(date +%s) + SMOKE_WAIT_MIN * 60 ))
  while [[ ! -f "$SMOKE_DONE" ]] && (( $(date +%s) < deadline )); do
    sleep "$POLL_SEC"
  done
}

sequential() {
  evals 0
  smoke 0
  grpo 0 1
  sft 0 1
  grpo 0 2
  sft 0 2
  if [[ -n "${BACKUP:-}" ]]; then backup 0; fi
}

lanes() {
  { smoke 0; grpo 0 1; } &
  { evals 1; sft 1 1; sft 1 2; } &
  { wait_for_smoke; grpo 2 2; } &
  if [[ -n "${BACKUP:-}" ]]; then { wait_for_smoke; backup 3; } & fi
  wait
}

summary() {
  uv run python - <<'EOF' | tee "$LOGS/summary.txt"
import json
from pathlib import Path

def acc(m):
    return f"{m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"

results = Path("results")
print("Val decision accuracy (95% CI)")
for path in sorted(results.glob("*/metrics.json")):
    val = json.loads(path.read_text()).get("val")
    if val:
        o = val["overall"]
        print(f"  {path.parent.name:<32} {acc(o['decision_accuracy'])}  "
              f"format-valid {o['format_valid_rate']['value']:.3f}")
for path in sorted(results.glob("*/selection.json")):
    s = json.loads(path.read_text())
    c = s["chosen"]
    print(f"  {s['run']:<32} {acc(c['decision_accuracy'])}  chosen {c['checkpoint']}")
if not any(results.glob("*/metrics.json")) and not any(results.glob("*/selection.json")):
    print("  no results yet")
EOF
}

if [[ -n "${DRY_RUN:-}" ]]; then
  n_gpus="${GPUS:-1}"
else
  n_gpus="${GPUS:-$(nvidia-smi -L | wc -l)}"
fi
mode=$([[ "$n_gpus" -ge 4 ]] && echo "4 parallel lanes" || echo "1 GPU, one job at a time")
log "run starting at commit $(git rev-parse --short HEAD) on $n_gpus GPU(s): $mode; test splits are not touched"
if (( n_gpus >= 4 )); then lanes; else sequential; fi
log "all jobs finished"
echo "jobs that succeeded: $(grep -c ': exit 0$' "$STATUS")" | tee -a "$STATUS"
grep ': exit ' "$STATUS" | grep -v ': exit 0$' | sed 's/^/FAILED: /' | tee -a "$STATUS"
summary
