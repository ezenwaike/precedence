"""A second, labeled reading of base-model answers: the decision is taken from a JSON answer
even when the <answer> tags are missing.

    make lenient                      (after the final eval; runs in configs/compare.yaml)
    uv run python -m eval.lenient --splits val

Never an official score. Every condition is officially scored with the strict parser the
GRPO reward was trained against (precedence/reward/parse.py). Asked zero-shot, the base
model answers in a ```json block without the tags, so its strict score is 0 and says nothing
about whether it can apply a policy. This reading answers that question, which shows how much
of a trained model's gain is the answer format alone.

How an answer is read: the strict parse, when it succeeded. Otherwise every flat JSON object
in the completion with a "decision" key is collected; their decisions (case and spaces
forgiven, as in the strict parser) must all be APPROVE, DENY or ESCALATE and all agree.
Anything else (no JSON, a copied template like "APPROVE|DENY|ESCALATE", two different
answers) is unreadable and counts as wrong. Only the decision is scored.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from eval.compare import _rng, mean_ci
from precedence.reward.parse import DECISIONS

JSON_OBJECT = re.compile(r"\{[^{}]*\}")


def read_decision(row: Mapping[str, Any]) -> tuple[str | None, str]:
    """(decision or None, how it was read: strict, lenient or unreadable)."""
    if row["parsed"]["ok"]:
        return row["parsed"]["decision"], "strict"
    decisions = set()
    for blob in JSON_OBJECT.findall(row["completion"]):
        try:
            answer = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(answer, dict) and "decision" in answer:
            value = answer["decision"]
            decisions.add(value.strip().upper() if isinstance(value, str) else None)
    if len(decisions) == 1 and (decision := decisions.pop()) in DECISIONS:
        return decision, "lenient"
    return None, "unreadable"


def read_split(
    rows: Sequence[Mapping[str, Any]], resamples: int, ci: float, rng: np.random.Generator
) -> dict:
    reads = [read_decision(r) for r in rows]
    lenient = np.array(
        [float(d == r["gold"]["decision"]) for (d, _), r in zip(reads, rows, strict=True)]
    )
    strict = np.array([float(r["decision_correct"]) for r in rows])
    how = Counter(h for _, h in reads)
    return {
        "n": len(rows),
        "strict_accuracy": round(float(strict.mean()), 4),
        "lenient_accuracy": mean_ci(lenient, resamples, ci, rng),
        "read": {h: how.get(h, 0) for h in ("strict", "lenient", "unreadable")},
    }


def lenient(config: dict[str, Any], splits: Sequence[str] | None = None) -> dict[str, Any]:
    results_dir = Path(config["results_dir"])
    boot = config["bootstrap"]
    out: dict[str, Any] = {}
    for run in config["lenient_runs"]:
        out[run] = {}
        for split in splits or config["splits"]:
            path = results_dir / run / f"{split}.jsonl"
            if not path.exists():
                raise SystemExit(f"{path} is missing: score {run} on {split} first")
            with path.open() as f:
                rows = [json.loads(line) for line in f]
            rng = _rng(boot["seed"], f"lenient/{run}/{split}")
            out[run][split] = read_split(rows, boot["resamples"], boot["ci"], rng)
    return out


def markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Lenient reading of base-model answers",
        "",
        "Not an official score: the decision is taken from a JSON answer even without",
        "<answer> tags (eval/lenient.py). Official scores use the strict parser.",
        "",
        "| Run | Split | Strict | Lenient [95% CI] | Read strictly / leniently / unreadable |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run, by_split in summary.items():
        for split, s in by_split.items():
            m, r = s["lenient_accuracy"], s["read"]
            lines.append(
                f"| {run} | {split} | {s['strict_accuracy']:.3f} | "
                f"{m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}] | "
                f"{r['strict']} / {r['lenient']} / {r['unreadable']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Lenient reading of base-model answers.")
    p.add_argument("--config", default="configs/compare.yaml")
    p.add_argument("--splits", nargs="+", help="default: the config's test splits")
    args = p.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    summary = lenient(config, args.splits)
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if not args.splits else "_" + "_".join(args.splits)
    (out_dir / f"lenient{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = markdown(summary)
    (out_dir / f"LENIENT{suffix}.md").write_text(text)
    print(text, end="")
    return summary


if __name__ == "__main__":
    main()
