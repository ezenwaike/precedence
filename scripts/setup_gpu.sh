#!/usr/bin/env bash
# One-time setup on a fresh Linux GPU machine, run from a clone of this repo:
#   git clone <repo url> precedence && cd precedence && scripts/setup_gpu.sh
#
# Installs uv and the pinned GPU packages from uv.lock (the `gpu` extra), rebuilds the data
# and checks it is byte-identical to the committed dataset card, then checks the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
for tool in make tmux; do
  command -v "$tool" >/dev/null || echo "setup: note: $tool is missing (apt-get install -y $tool)" >&2
done

uv sync --extra gpu --locked

uv run python -m precedence.splits.build --config configs/data.yaml --seed 1234
if ! git diff --quiet -- data/DATASET_CARD.md; then
  echo "setup: the rebuilt data differs from the committed dataset card. Stop and investigate." >&2
  git diff --stat -- data/DATASET_CARD.md >&2
  exit 1
fi
echo "setup: data matches the committed dataset card (same checksums)"

uv run python - <<'EOF'
import peft, torch, transformers, trl, vllm

assert torch.cuda.is_available(), "torch can't see a GPU"
props = torch.cuda.get_device_properties(0)
print(f"setup: GPU {props.name}, {props.total_memory / 2**30:.0f} GiB, count {torch.cuda.device_count()}")
print(
    f"setup: torch {torch.__version__}, transformers {transformers.__version__}, "
    f"trl {trl.__version__}, vllm {vllm.__version__}, peft {peft.__version__}"
)
EOF
echo "setup: done. Quick check: make eval MODEL=Qwen/Qwen2.5-0.5B-Instruct LIMIT=20 RUN=check"
