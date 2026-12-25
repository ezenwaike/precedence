"""Pick a training run's checkpoint on val only (SPEC.md, "Seeds and selection").

    make select RUN_DIR=runs/grpo-seed1

Scores every saved checkpoint of the run on val with the eval script (greedy, the same
settings as every other condition), then picks the highest val decision accuracy. Ties go
to higher exact match, then to the earlier checkpoint. Writes results/<run>/selection.json
with the whole val curve and prints the final-eval commands for the chosen checkpoint.

Each checkpoint is scored in its own process, so GPU memory is freed between them.
Checkpoints already scored are skipped, so an interrupted selection can be rerun.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eval.run_eval import load_config

SPLIT = "val"  # selection never looks at a test split
TEST_SPLITS = ("test_id", "test_ood_combo", "test_ood_family", "test_ood_length")
Runner = Callable[[list[str]], None]


def checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """(step, folder) for every checkpoint-N, plus `final` if it is newer than all of them."""
    found = []
    for path in run_dir.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), path))
    found.sort()
    final = run_dir / "final"
    if final.is_dir():
        newest = found[-1][0] if found else None
        step = last_logged_step(run_dir)
        if step is None:  # no log: treat `final` as the newest
            step = (newest or 0) + 1
        if newest is None or step > newest:  # else it duplicates the last checkpoint
            found.append((step, final))
    if not found:
        raise SystemExit(f"{run_dir}: no checkpoints found")
    return found


def last_logged_step(run_dir: Path) -> int | None:
    history = run_dir / "log_history.json"
    if not history.exists():
        return None
    return max((entry.get("step", 0) for entry in json.loads(history.read_text())), default=0)


def base_model(run_dir: Path) -> str:
    return json.loads((run_dir / "run.json").read_text())["config"]["model"]


def run_subprocess(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def score(
    run_dir: Path,
    eval_config: str,
    limit: int | None = None,
    runner: Runner = run_subprocess,
) -> list[dict[str, Any]]:
    """Val metrics for every checkpoint of the run, scoring any that aren't scored yet."""
    results_dir = load_config(eval_config).results_dir
    model = base_model(run_dir)
    rows = []
    for step, path in checkpoints(run_dir):
        run_name = f"{run_dir.name}/{path.name}"
        metrics_path = results_dir / run_name / "metrics.json"
        if not (metrics_path.exists() and SPLIT in json.loads(metrics_path.read_text())):
            cmd = [sys.executable, "-m", "eval.run_eval", "--config", eval_config]
            cmd += ["--split", SPLIT, "--model", model, "--adapter", str(path)]
            cmd += ["--run", run_name] + (["--limit", str(limit)] if limit else [])
            runner(cmd)
        overall = json.loads(metrics_path.read_text())[SPLIT]["overall"]
        rows.append(
            {
                "checkpoint": path.name,
                "step": step,
                "adapter": str(path),
                "n": overall["n"],
                "decision_accuracy": overall["decision_accuracy"],
                "exact_match": overall["exact_match"],
                "format_valid_rate": overall["format_valid_rate"],
            }
        )
    return rows


def choose(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Highest val decision accuracy; ties to higher exact match, then the earlier step."""
    return max(
        rows,
        key=lambda r: (
            r["decision_accuracy"]["value"],
            r["exact_match"]["value"],
            -r["step"],
        ),
    )


def final_eval_commands(chosen: dict[str, Any], model: str, run_name: str) -> list[str]:
    return [
        f"make eval MODEL={model} ADAPTER={chosen['adapter']} SPLIT={split} FINAL=1 "
        f"RUN={run_name}/{chosen['checkpoint']}"
        for split in TEST_SPLITS
    ]


def main(argv: Sequence[str] | None = None, runner: Runner = run_subprocess) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Pick a run's checkpoint on val.")
    p.add_argument("--run-dir", required=True, help="training run folder, e.g. runs/grpo-seed1")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--limit", type=int, help="score only the first N val examples")
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    rows = score(run_dir, args.config, args.limit, runner)
    chosen = choose(rows)
    selection = {
        "run": run_dir.name,
        "model": base_model(run_dir),
        "rule": "highest val decision accuracy; ties: higher exact match, then earlier step",
        "split": SPLIT,
        "chosen": chosen,
        "checkpoints": rows,
    }
    out = load_config(args.config).results_dir / run_dir.name / "selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selection, indent=2) + "\n")

    lines = [f"{run_dir.name}: val decision accuracy by checkpoint"]
    for r in rows:
        m = r["decision_accuracy"]
        mark = "  <- chosen" if r is chosen else ""
        lines.append(
            f"  {r['checkpoint']:<16} {m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]{mark}"
        )
    lines.append(f"wrote {out}. Final eval, only once every run is frozen:")
    lines += ["  " + c for c in final_eval_commands(chosen, selection["model"], run_dir.name)]
    print("\n".join(lines), file=sys.stderr)
    return selection


if __name__ == "__main__":
    main()
