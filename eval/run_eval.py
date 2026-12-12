"""Score a model on one split (SPEC.md, "Evaluation"): `make eval MODEL=... SPLIT=...`.

Every condition goes through this one script, with greedy decoding, a 512-token limit and
the reward's own parser. It writes results/<run>/<split>.jsonl, one scored row per
example, and adds the split's metrics to results/<run>/metrics.json.

Only `generate_vllm` needs a GPU. Everything else runs, and is tested, on a laptop;
`--rescore` recomputes the scores and metrics from completions already saved.

Test splits are refused without --final, so they are scored once, after every checkpoint
is frozen.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from eval.metrics import CLASSES, score, summarize
from precedence.render.prompt import as_messages

Message = dict[str, str]
PACKAGES = ("vllm", "torch", "transformers", "peft", "trl", "numpy")


@dataclass(frozen=True)
class EvalConfig:
    data_dir: Path
    results_dir: Path
    temperature: float
    max_new_tokens: int
    seed: int
    vllm: dict[str, Any]
    chat_template_kwargs: dict[str, Any]
    few_shot_source: str
    few_shot_seed: int
    resamples: int
    ci: float
    bootstrap_seed: int
    raw: dict[str, Any]  # the file as loaded, recorded with every result


def load_config(path: str | Path) -> EvalConfig:
    raw = yaml.safe_load(Path(path).read_text())
    gen, few_shot, boot = raw["generation"], raw["few_shot"], raw["bootstrap"]
    config = EvalConfig(
        data_dir=Path(raw["data_dir"]),
        results_dir=Path(raw["results_dir"]),
        temperature=float(gen["temperature"]),
        max_new_tokens=int(gen["max_new_tokens"]),
        seed=int(gen["seed"]),
        vllm=dict(raw["vllm"]),
        chat_template_kwargs=dict(raw.get("chat_template_kwargs") or {}),
        few_shot_source=str(few_shot["source"]),
        few_shot_seed=int(few_shot["seed"]),
        resamples=int(boot["resamples"]),
        ci=float(boot["ci"]),
        bootstrap_seed=int(boot["seed"]),
        raw=raw,
    )
    if not config.few_shot_source.startswith("train"):
        raise ValueError("few-shot examples must come from a training split")
    if not 0 < config.ci < 1 or config.resamples < 1 or config.max_new_tokens < 1:
        raise ValueError("bootstrap.ci must be in (0, 1); resamples and max_new_tokens >= 1")
    return config


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_shots(records: Sequence[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """n solved examples for the few-shot prompt, one per decision in turn, in random order.

    The same n examples are used for every example in a run, so the run is reproducible
    and every model sees identical demonstrations.
    """
    if n <= 0:
        return []
    if any("completion" not in r for r in records):
        raise ValueError("few-shot examples need a gold `completion` (use train_sft)")
    rng = random.Random(f"precedence/eval/few-shot/{seed}")
    pools = {d: [r for r in records if r["gold"]["decision"] == d] for d in CLASSES}
    picked: list[dict[str, Any]] = []
    for i in range(n):
        decision = CLASSES[i % len(CLASSES)]
        taken = {r["id"] for r in picked}
        pool = [r for r in pools[decision] if r["id"] not in taken]
        if not pool:
            raise ValueError(f"not enough {decision} examples for {n} shots")
        picked.append(rng.choice(pool))
    rng.shuffle(picked)
    return picked


def build_messages(record: dict[str, Any], shots: Sequence[dict[str, Any]]) -> list[Message]:
    """The chat for one example: the training prompt, after any solved examples as turns."""
    system, user = as_messages(record["prompt"])
    turns: list[Message] = []
    for shot in shots:
        turns.append({"role": "user", "content": shot["prompt"]})
        turns.append({"role": "assistant", "content": shot["completion"]})
    return [system, *turns, user]


@dataclass(frozen=True)
class Generation:
    text: str
    n_tokens: int
    finish_reason: str  # "stop", or "length" when cut off at max_new_tokens


Generate = Callable[[list[list[Message]], str, str | None, EvalConfig], list[Generation]]


def generate_vllm(
    conversations: list[list[Message]], model: str, adapter: str | None, config: EvalConfig
) -> list[Generation]:
    """Greedy completions from vLLM, in input order. Needs a GPU and vllm installed."""
    try:
        from vllm import LLM, SamplingParams
    except ImportError as e:
        raise SystemExit("vllm is not installed: generation runs on the GPU machine") from e

    engine = {k: v for k, v in config.vllm.items() if k != "max_lora_rank"}
    lora_request = None
    if adapter:
        from vllm.lora.request import LoRARequest

        engine |= {"enable_lora": True, "max_lora_rank": config.vllm["max_lora_rank"]}
        lora_request = LoRARequest("adapter", 1, adapter)
    llm = LLM(model=model, seed=config.seed, **engine)
    params = SamplingParams(
        temperature=config.temperature, max_tokens=config.max_new_tokens, seed=config.seed
    )
    outputs = llm.chat(
        conversations,
        params,
        lora_request=lora_request,
        chat_template_kwargs=config.chat_template_kwargs or None,
    )
    return [
        Generation(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason)
        for o in outputs
    ]


def run_name(model: str | None, adapter: str | None, shots: int) -> str:
    """Default results folder name: the adapter's or model's name plus the shot count."""
    if not (adapter or model):
        raise ValueError("--model is required (or --run with --rescore)")
    base = Path(adapter).name if adapter else str(model).rstrip("/").split("/")[-1]
    return f"{base}-{shots}shot"


def git_commit() -> str | None:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{head}-dirty" if dirty else head


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        with contextlib.suppress(metadata.PackageNotFoundError):
            versions[name] = metadata.version(name)
    return versions


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, path)


def update_metrics(path: Path, split: str, entry: dict[str, Any]) -> None:
    """Add or replace one split's entry in metrics.json, keeping the other splits."""
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics[split] = entry
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(metrics, indent=2) + "\n")
    os.replace(tmp, path)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score a model on one Precedence split.")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--split", required=True)
    p.add_argument("--model", help="base model (Hugging Face ID or local path)")
    p.add_argument("--adapter", help="LoRA adapter folder to apply to the base model")
    p.add_argument("--few-shot", type=int, default=0, help="solved examples in the prompt")
    p.add_argument("--run", help="results folder name (default: model or adapter + shots)")
    p.add_argument("--limit", type=int, help="score only the first N examples (smoke tests)")
    p.add_argument("--rescore", action="store_true", help="rescore saved completions, no GPU")
    p.add_argument("--final", action="store_true", help="allow a test split (final eval only)")
    return p.parse_args(argv)


def run(argv: Sequence[str] | None = None, generate: Generate = generate_vllm) -> dict[str, Any]:
    """Score one split; returns the split's metrics.json entry."""
    args = parse_args(argv)
    if args.split.startswith("test") and not args.final:
        raise SystemExit(
            f"{args.split}: test splits are scored once, after every checkpoint is frozen. "
            "Pass --final for the final eval."
        )
    config = load_config(args.config)
    out_dir = config.results_dir / (args.run or run_name(args.model, args.adapter, args.few_shot))
    rows_path = out_dir / f"{args.split}.jsonl"
    data = read_jsonl(config.data_dir / f"{args.split}.jsonl")

    if args.rescore:
        saved = read_jsonl(rows_path)
        by_id = {r["id"]: r for r in data}
        records = [by_id[s["id"]] for s in saved]
        generations = [
            Generation(s["completion"], s["n_tokens"], s["finish_reason"]) for s in saved
        ]
        old = json.loads((out_dir / "metrics.json").read_text())[args.split]["run"]
        info = old | {"rescored_at": _now(), "git_commit_rescore": git_commit()}
    else:
        if not args.model:
            raise SystemExit("--model is required")
        records = data[: args.limit] if args.limit else data  # records are in random order
        shots = []
        if args.few_shot:
            source = read_jsonl(config.data_dir / f"{config.few_shot_source}.jsonl")
            shots = pick_shots(source, args.few_shot, config.few_shot_seed)
        conversations = [build_messages(r, shots) for r in records]
        generations = generate(conversations, args.model, args.adapter, config)
        if len(generations) != len(records):
            raise RuntimeError(f"{len(generations)} completions for {len(records)} examples")
        info = {
            "model": args.model,
            "adapter": args.adapter,
            "few_shot": args.few_shot,
            "few_shot_ids": [s["id"] for s in shots],
            "split": args.split,
            "limit": args.limit,
            "git_commit": git_commit(),
            "packages": package_versions(),
            "config": config.raw,
            "finished_at": _now(),
        }

    rows = [
        score(r, g.text, g.n_tokens, g.finish_reason)
        for r, g in zip(records, generations, strict=True)
    ]
    entry = {"run": info, **summarize(rows, config.resamples, config.ci, config.bootstrap_seed)}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows_path, rows)
    update_metrics(out_dir / "metrics.json", args.split, entry)
    _report(args.split, entry["overall"], rows_path)
    return entry


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _report(split: str, overall: dict[str, Any], rows_path: Path) -> None:
    lines = [f"{split}: {overall['n']} examples -> {rows_path}"]
    for name in ("decision_accuracy", "rule_accuracy", "exact_match", "format_valid_rate"):
        m = overall[name]
        lines.append(f"  {name:<20} {m['value']:.3f}  [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]")
    print("\n".join(lines), file=sys.stderr)


if __name__ == "__main__":
    run()
