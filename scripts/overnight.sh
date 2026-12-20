#!/usr/bin/env bash
# Every GPU job of the training phase, unattended, on one machine with 4 GPUs.
# Run from the repo root, inside tmux, after scripts/setup_gpu.sh:
#   scripts/gpu_session.sh arm 12 && scripts/overnight.sh
#
# One lane per GPU, all four in parallel:
#   GPU 0: GRPO smoke test (0.5B, 20 steps), then GRPO seed 1
#   GPU 1: B0 and B1 on val (0.5B and 1.5B), then SFT seeds 1 and 2
#   GPU 2: GRPO seed 2, once the smoke test has finished
#   GPU 3: backup GRPO at learning rate 2e-5 (the spec's fallback), once the smoke test is done
# Every training run then has its checkpoint picked on val (make select).
#
# Never touches a test split. Each job writes logs/overnight/<job>.log; status.txt records
# every start, end and exit code, and summary.txt the val results at the end. A failed job
# never stops the other lanes. DRY_RUN=1 echoes the jobs instead of running them
# (DRY_FAIL=<job> makes that one fail).
set -uo pipefail
cd "$(dirname "$0")/.."

LOGS="${LOGS:-logs/overnight}"
STATUS="$LOGS/status.txt"
SMOKE_DONE="$LOGS/.smoke_done"
SMOKE_WAIT_MIN="${SMOKE_WAIT_MIN:-45}"  # start the other GRPO runs anyway after this long
POLL_SEC="${POLL_SEC:-10}"
mkdir -p "$LOGS"
rm -f "$SMOKE_DONE"

log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

# job GPU NAME COMMAND...: one job on one GPU, logged; returns the job's exit code.
job() {
  local gpu=$1 name=$2 code
  shift 2
  log "start gpu$gpu $name: $*"
  if [[ -n "${DRY_RUN:-}" ]]; then
    echo "[dry run] CUDA_VISIBLE_DEVICES=$gpu $*" >"$LOGS/$name.log"
    sleep "${DRY_SLEEP:-1}"
    code=0
    [[ "$name" == "${DRY_FAIL:-}" ]] && code=1  # simulate one failing job
  else
    CUDA_VISIBLE_DEVICES=$gpu "$@" >"$LOGS/$name.log" 2>&1
    code=$?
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

wait_for_smoke() {
  local deadline=$(( $(date +%s) + SMOKE_WAIT_MIN * 60 ))
  while [[ ! -f "$SMOKE_DONE" ]] && (( $(date +%s) < deadline )); do
    sleep "$POLL_SEC"
  done
}

lane0() {
  job 0 grpo_smoke-seed1 make grpo CONFIG=configs/grpo_smoke.yaml
  touch "$SMOKE_DONE"
  train 0 grpo-seed1 make grpo TRAIN_SEED=1
}

lane1() {
  local model shots
  for model in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do
    for shots in 0 3; do
      job 1 "eval-${model##*/}-${shots}shot" make eval MODEL="$model" SHOTS="$shots" SPLIT=val
    done
  done
  train 1 sft-seed1 make sft TRAIN_SEED=1
  train 1 sft-seed2 make sft TRAIN_SEED=2
}

lane2() {
  wait_for_smoke
  train 2 grpo-seed2 make grpo TRAIN_SEED=2
}

lane3() {
  wait_for_smoke
  train 3 grpo-lr2e-5-seed1 make grpo TRAIN_SEED=1 NAME=grpo-lr2e-5-seed1 \
    SET=trainer.learning_rate=2e-5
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

if [[ -z "${DRY_RUN:-}" ]]; then
  n_gpus=$(nvidia-smi -L | wc -l)
  if (( n_gpus < 4 )); then
    echo "overnight: needs 4 GPUs, found $n_gpus" >&2
    exit 2
  fi
fi
log "overnight run starting at commit $(git rev-parse --short HEAD); test splits are not touched"
lane0 &
lane1 &
lane2 &
lane3 &
wait
log "all lanes finished"
grep -c ': exit 0$' "$STATUS" | xargs -I{} echo "jobs that succeeded: {}" | tee -a "$STATUS"
grep -v ': exit 0$' "$STATUS" | grep ': exit ' | sed 's/^/FAILED: /' | tee -a "$STATUS"
summary
