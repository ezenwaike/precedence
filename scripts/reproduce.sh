#!/usr/bin/env bash
# Reproduce Precedence from a fresh clone. Three levels; each one runs the checks before it.
#
#   scripts/reproduce.sh                     any machine, no GPU, about 3 minutes
#       Installs the pinned packages (uv.lock), runs lint and the tests, rebuilds the data
#       and checks it matches the committed dataset card (same checksums).
#
#   scripts/reproduce.sh --from-bundle FILE  any machine, no GPU, about 5 minutes
#       Unpacks the model outputs saved by the final eval (final_bundle.tar.gz, attached to
#       the v1.0 release), rescores every saved completion with this repo's parser and
#       the rebuilt data, then rebuilds the results table, the figures and the lenient
#       reading. Refuses any file but the published bundle (its SHA-256 is pinned below).
#       Fails if any figure's numbers differ from the committed ones.
#
#   scripts/reproduce.sh --gpu               Linux and one 80 GB GPU, about 6 hours
#       Trains and evaluates everything: scripts/setup_gpu.sh, scripts/run_all.sh (both
#       baselines on val, SFT and GRPO with 2 seeds each, a checkpoint picked on val), then
#       scripts/final_eval.sh (every test split, the table, the figures). Run it inside tmux.
#       GPU training is not bit-for-bit deterministic, so retrained numbers land close to
#       the reported ones rather than exactly on them.
#
# The failure table is not rebuilt: it counts labels checked by hand
# (results/failures/review.csv), which no script can redo.
set -euo pipefail
cd "$(dirname "$0")/.."

# SHA-256 of final_bundle.tar.gz as attached to the v1.0 release.
BUNDLE_SHA256=853ebdcd571c4745e508549b95c8ed1e7f81e48b74ae74bdff957d75726276be

usage() {
  echo "usage: scripts/reproduce.sh [--from-bundle FILE | --gpu]" >&2
  echo "       (no option: install, lint, tests and the data check only)" >&2
}

mode=checks bundle=""
case "${1:-}" in
  "") ;;
  --from-bundle)
    mode=bundle bundle="${2:-}"
    [[ -n "$bundle" ]] || { usage; exit 2; }
    [[ -f "$bundle" ]] || { echo "reproduce: no such file: $bundle" >&2; exit 1; }
    bundle="$(cd "$(dirname "$bundle")" && pwd)/$(basename "$bundle")"
    ;;
  --gpu) mode=gpu ;;
  -h | --help) usage; exit 0 ;;
  *) usage; exit 2 ;;
esac

say() { echo "reproduce: $*"; }

fail() { echo "reproduce: $*" >&2; exit 1; }

# A bundle may come from anywhere, so it is unpacked into a scratch folder and checked first:
# only plain files and folders with plain, visible names, and only saved results (.json and
# .jsonl under results/) and the two training logs of each run. Nothing else, so nothing that
# could replace code the script then runs. It is copied into place after the data check.
stage=""
if [[ "$mode" == bundle ]]; then
  compgen -G "results/*/metrics.json" >/dev/null \
    && fail "results/ already holds model outputs; unpack the bundle in a fresh clone"
  stage="$(mktemp -d)"
  trap 'rm -rf "$stage"' EXIT
  tar xzf "$bundle" -C "$stage" --exclude 'results/compare' --exclude 'results/figures' \
    --exclude 'results/failures' --exclude 'logs' --exclude '*.tar.gz' \
    || fail "could not unpack $bundle"
  odd="$(find "$stage" ! -type f ! -type d -print -quit)"
  [[ -z "$odd" ]] || fail "the bundle holds a link or special file: ${odd#"$stage"/}"
  while IFS= read -r path; do
    [[ "$path" =~ ^\./[A-Za-z0-9][A-Za-z0-9._/-]*$ && "$path" != *..* ]] \
      || fail "the bundle holds an unexpected name: $path"
    [[ "$path" != */.* ]] || fail "the bundle holds a hidden file or folder: $path"
    [[ -d "$stage/$path" ]] && continue
    case "$path" in
      ./results/*.json | ./results/*.jsonl | ./runs/*/log_history.json | ./runs/*/run.json) ;;
      *) fail "the bundle holds a file that is not a saved result or training log: $path" ;;
    esac
  done < <(cd "$stage" && find . -mindepth 1)
  [[ -d "$stage/results" ]] || fail "the bundle holds no results/ folder"
  # Last, it must be the published bundle, byte for byte, so the numbers rebuilt from it are
  # the reported ones.
  if command -v sha256sum >/dev/null; then
    sum="$(sha256sum "$bundle")"
  else
    sum="$(shasum -a 256 "$bundle")"
  fi
  [[ "${sum%% *}" == "$BUNDLE_SHA256" ]] \
    || fail "$bundle is not the published bundle (its SHA-256 differs); download it from the v1.0 release"
fi

command -v uv >/dev/null || { echo "reproduce: needs uv: https://docs.astral.sh/uv/" >&2; exit 1; }

say "installing the pinned packages"
uv sync --locked
say "lint and tests"
make lint
make test
say "rebuilding the data (seed 1234)"
make data SEED=1234
if ! git diff --quiet -- data/DATASET_CARD.md; then
  echo "reproduce: the rebuilt data differs from the committed dataset card" >&2
  git diff --stat -- data/DATASET_CARD.md >&2
  exit 1
fi
say "data matches the committed dataset card"

if [[ "$mode" == bundle ]]; then
  say "copying the checked bundle into place"
  # The tables and figures were left out of it: they are rebuilt below, and the committed
  # figures stay in place to compare against.
  for dir in results runs; do
    if [[ -d "$stage/$dir" ]]; then
      mkdir -p "$dir"
      cp -R "$stage/$dir/." "$dir/"
    fi
  done
  n=0
  while IFS= read -r rows; do
    run="${rows#results/}" && run="${run%/*}"
    split="$(basename "$rows" .jsonl)"
    [[ "$run" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*$ && "$run" != *..* && "$split" =~ ^test_[a-z_]+$ ]] \
      || fail "unexpected result path: $rows"
    uv run python -m eval.run_eval --config configs/eval.yaml --split "$split" --run "$run" \
      --rescore --final >/dev/null
    n=$((n + 1))
  done < <(find results -mindepth 2 -name 'test_*.jsonl' | sort)
  (( n > 0 )) || { echo "reproduce: the bundle holds no test results" >&2; exit 1; }
  say "rescored $n test result files"
  make compare plots lenient
  if ! git diff --quiet -- 'results/figures/*.csv'; then
    echo "reproduce: the rebuilt figure numbers differ from the committed ones" >&2
    git diff --stat -- 'results/figures/*.csv' >&2
    exit 1
  fi
  say "done: every figure's numbers match the committed ones (results/compare/RESULTS.md)"
elif [[ "$mode" == gpu ]]; then
  scripts/setup_gpu.sh
  scripts/run_all.sh
  scripts/final_eval.sh
  say "done: results/compare/RESULTS.md and results/figures/"
else
  say "done. For the reported numbers: --from-bundle FILE (no GPU) or --gpu (retrains)"
fi
