"""Compare conditions on the test splits (SPEC.md, "Statistical rigor"): `make compare`.

Reads configs/compare.yaml and the per-example results of the final eval, and writes
results/compare/summary.json and results/compare/RESULTS.md with:

- decision accuracy per condition and split: each seed with a 95% CI, and the mean and
  standard deviation across seeds (the headline uses the mean)
- the OOD gap per condition: test-ID accuracy minus each OOD split's
- head-to-head pairs (e.g. GRPO vs SFT): a paired bootstrap on the same test items, and
  McNemar's exact test on decision correctness for each matched pair of seeds
- H2: how much smaller one condition's OOD gap is than the other's (paired bootstrap)
- H3: the slope of accuracy against rule count over test-ID and OOD-length

With several seeds, a condition's per-item correctness is averaged over its seeds before
the bootstrap, so the CIs reflect test-item sampling; seed spread is reported separately.
"""

from __future__ import annotations

import argparse
import json
import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class SplitResults:
    """One condition on one split: correctness per seed, aligned to sorted item IDs."""

    ids: tuple[str, ...]
    correct: np.ndarray  # (seeds, items), 1.0 when the decision was right
    k: np.ndarray  # (items,) rule count of each item

    @property
    def mean_items(self) -> np.ndarray:
        """Per-item correctness averaged over seeds."""
        return self.correct.mean(axis=0)


def run_folder(results_dir: Path, run: str, trained: bool) -> Path:
    """Where a run's test results are: the chosen checkpoint's folder for a trained run."""
    if not trained:
        return results_dir / run
    selection = results_dir / run / "selection.json"
    if not selection.exists():
        raise SystemExit(f"{selection} is missing: run `make select RUN_DIR=runs/{run}` first")
    return results_dir / run / json.loads(selection.read_text())["chosen"]["checkpoint"]


def load_split(folders: Sequence[Path], split: str) -> SplitResults:
    seeds = []
    for folder in folders:
        path = folder / f"{split}.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run the final eval for this split")
        with path.open() as f:
            rows = {r["id"]: r for r in map(json.loads, f)}
        seeds.append(rows)
    ids = tuple(sorted(seeds[0]))
    for rows, folder in zip(seeds, folders, strict=True):
        if tuple(sorted(rows)) != ids:
            raise SystemExit(f"{folder}/{split}.jsonl scored different items (was --limit used?)")
    correct = np.array([[float(rows[i]["decision_correct"]) for i in ids] for rows in seeds])
    k = np.array([seeds[0][i]["meta"]["k"] for i in ids])
    return SplitResults(ids, correct, k)


# --- statistics ----------------------------------------------------------------------------


def _rng(seed: int, label: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(label.encode())])


def _ci(samples: np.ndarray, ci: float) -> list[float]:
    tail = (1 - ci) / 2 * 100
    lo, hi = np.percentile(samples, [tail, 100 - tail])
    return [round(float(lo), 4), round(float(hi), 4)]


def _resample(rng: np.random.Generator, n: int, resamples: int) -> np.ndarray:
    return rng.integers(0, n, size=(resamples, n))


def mean_ci(x: np.ndarray, resamples: int, ci: float, rng: np.random.Generator) -> dict:
    boot = x[_resample(rng, len(x), resamples)].mean(axis=1)
    return {"value": round(float(x.mean()), 4), "ci": _ci(boot, ci)}


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired 0/1 correctness."""
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    p = min(1.0, 2 * tail / 2**n) if n else 1.0
    return {
        "only_first_right": only_a,
        "only_second_right": only_b,
        "p_value": p,
    }  # not rounded: small p-values matter


def slope(k: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Least-squares slope of x on k, for each row of x (or one 1-D x)."""
    kc = k - k.mean()
    return ((x - x.mean(axis=-1, keepdims=True)) * kc).sum(axis=-1) / (kc**2).sum()


def _seed_pairs(n_a: int, n_b: int) -> list[tuple[int, int]]:
    """Match seeds by index; a single run is matched with every seed of the other."""
    if n_a == 1 or n_b == 1:
        return [(i if n_a > 1 else 0, i if n_b > 1 else 0) for i in range(max(n_a, n_b))]
    return [(i, i) for i in range(min(n_a, n_b))]


# --- comparison ----------------------------------------------------------------------------


def compare(config: dict[str, Any]) -> dict[str, Any]:
    results_dir = Path(config["results_dir"])
    splits, id_split = config["splits"], config["id_split"]
    boot = config["bootstrap"]
    resamples, ci, seed = boot["resamples"], boot["ci"], boot["seed"]

    data: dict[str, dict[str, SplitResults]] = {}
    runs: dict[str, list[str]] = {}
    for name, cond in config["conditions"].items():
        folders = [run_folder(results_dir, r, cond.get("trained", False)) for r in cond["runs"]]
        runs[name] = [str(f) for f in folders]
        data[name] = {s: load_split(folders, s) for s in splits}
    for s in splits:
        if len({data[c][s].ids for c in data}) != 1:
            raise SystemExit(f"{s}: conditions were scored on different items")

    accuracy: dict[str, Any] = {}
    for c, by_split in data.items():
        accuracy[c] = {}
        for s, r in by_split.items():
            per_seed = [
                mean_ci(r.correct[i], resamples, ci, _rng(seed, f"acc/{c}/{s}/{i}"))
                for i in range(len(r.correct))
            ]
            values = [p["value"] for p in per_seed]
            accuracy[c][s] = {
                "mean": round(float(np.mean(values)), 4),
                "sd": round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else None,
                "pooled": mean_ci(r.mean_items, resamples, ci, _rng(seed, f"pool/{c}/{s}")),
                "per_seed": per_seed,
            }

    ood = [s for s in splits if s != id_split]
    gaps: dict[str, Any] = {}
    for c, by_split in data.items():
        x_id = by_split[id_split].mean_items
        gaps[c] = {}
        for s in ood:
            x_ood = by_split[s].mean_items
            rng = _rng(seed, f"gap/{c}/{s}")
            i_id, i_ood = (
                _resample(rng, len(x_id), resamples),
                _resample(rng, len(x_ood), resamples),
            )
            samples = x_id[i_id].mean(axis=1) - x_ood[i_ood].mean(axis=1)
            gaps[c][s] = {
                "value": round(float(x_id.mean() - x_ood.mean()), 4),
                "ci": _ci(samples, ci),
            }

    k_all = np.concatenate([data[next(iter(data))][s].k for s in config["length_splits"]])
    slopes: dict[str, Any] = {}
    item_x = {
        c: np.concatenate([data[c][s].mean_items for s in config["length_splits"]]) for c in data
    }
    rng = _rng(seed, "slope")
    idx = _resample(rng, len(k_all), resamples)
    for c, x in item_x.items():
        samples = np.array([slope(k_all[i], x[i]) for i in idx])
        slopes[c] = {"value": round(float(slope(k_all, x)), 4), "ci": _ci(samples, ci)}

    pairs = []
    for first, second in config["head_to_head"]:
        a, b = data[first], data[second]
        entry: dict[str, Any] = {"first": first, "second": second, "splits": {}}
        for s in splits:
            d = a[s].mean_items - b[s].mean_items
            rng = _rng(seed, f"h2h/{first}/{second}/{s}")
            samples = d[_resample(rng, len(d), resamples)].mean(axis=1)
            entry["splits"][s] = {
                "accuracy_difference": {"value": round(float(d.mean()), 4), "ci": _ci(samples, ci)},
                "mcnemar": [
                    {"seeds": [i, j], **mcnemar_exact(a[s].correct[i], b[s].correct[j])}
                    for i, j in _seed_pairs(len(a[s].correct), len(b[s].correct))
                ],
            }
        # H2: how much smaller `first`'s OOD drop is (positive = smaller drop than `second`).
        entry["gap_reduction"] = {}
        for s in ood:
            rng = _rng(seed, f"gapdiff/{first}/{second}/{s}")
            n_id, n_ood = len(a[id_split].ids), len(a[s].ids)
            i_id, i_ood = _resample(rng, n_id, resamples), _resample(rng, n_ood, resamples)

            def gap(r: dict[str, SplitResults], i_id: Any, i_ood: Any, s: str = s) -> Any:
                x_id, x_ood = r[id_split].mean_items, r[s].mean_items
                return x_id[i_id].mean(axis=-1) - x_ood[i_ood].mean(axis=-1)

            every = np.arange(n_id), np.arange(n_ood)
            point = gap(b, *every) - gap(a, *every)
            samples = gap(b, i_id, i_ood) - gap(a, i_id, i_ood)
            entry["gap_reduction"][s] = {"value": round(float(point), 4), "ci": _ci(samples, ci)}
        diff = np.array([slope(k_all[i], item_x[first][i] - item_x[second][i]) for i in idx])
        point = slope(k_all, item_x[first] - item_x[second])
        entry["slope_difference"] = {"value": round(float(point), 4), "ci": _ci(diff, ci)}
        pairs.append(entry)

    return {
        "runs": runs,
        "accuracy": accuracy,
        "ood_gap": gaps,
        "slope_vs_k": slopes,
        "head_to_head": pairs,
        "settings": {k: config[k] for k in ("splits", "id_split", "length_splits", "bootstrap")},
    }


# --- report --------------------------------------------------------------------------------


def _fmt(m: dict[str, Any]) -> str:
    return f"{m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"


def markdown(summary: dict[str, Any]) -> str:
    splits = summary["settings"]["splits"]
    id_split = summary["settings"]["id_split"]
    ood = [s for s in splits if s != id_split]
    acc = summary["accuracy"]
    lines = [
        "# Results",
        "",
        "Decision accuracy. Several seeds: mean ± sd across seeds. One run: value [95% CI].",
        "",
        "| Condition | " + " | ".join(splits) + " |",
        "| --- |" + " --- |" * len(splits),
    ]
    for c, by_split in acc.items():
        cells = []
        for s in splits:
            a = by_split[s]
            single = a["sd"] is None
            cells.append(_fmt(a["per_seed"][0]) if single else f"{a['mean']:.3f} ± {a['sd']:.3f}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"## OOD gap ({id_split} minus each OOD split; smaller is better)",
        "",
        "| Condition | " + " | ".join(ood) + " |",
        "| --- |" + " --- |" * len(ood),
    ]
    for c, by_split in summary["ood_gap"].items():
        lines.append(f"| {c} | " + " | ".join(_fmt(by_split[s]) for s in ood) + " |")
    lines += [
        "",
        "## Accuracy vs rule count (slope per extra rule, test-ID and OOD-length)",
        "",
        "| Condition | Slope |",
        "| --- | --- |",
        *[f"| {c} | {_fmt(m)} |" for c, m in summary["slope_vs_k"].items()],
    ]
    for pair in summary["head_to_head"]:
        f, s2 = pair["first"], pair["second"]
        lines += [
            "",
            f"## {f} vs {s2} (paired, same items)",
            "",
            f"| Split | Accuracy {f} minus {s2} | McNemar p (per seed pair) |",
            "| --- | --- | --- |",
        ]
        for s in splits:
            e = pair["splits"][s]
            ps = ", ".join(f"{m['p_value']:.3g}" for m in e["mcnemar"])
            lines.append(f"| {s} | {_fmt(e['accuracy_difference'])} | {ps} |")
        lines += [
            "",
            f"OOD gap reduction ({s2}'s gap minus {f}'s; positive means {f} drops less):",
            "",
            *[f"- {s}: {_fmt(m)}" for s, m in pair["gap_reduction"].items()],
            f"- Slope difference ({f} minus {s2}): {_fmt(pair['slope_difference'])}",
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Compare conditions on the test splits.")
    p.add_argument("--config", default="configs/compare.yaml")
    args = p.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    summary = compare(config)
    out = Path(config["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "RESULTS.md").write_text(markdown(summary))
    print(f"wrote {out}/summary.json and {out}/RESULTS.md")
    return summary


if __name__ == "__main__":
    main()
