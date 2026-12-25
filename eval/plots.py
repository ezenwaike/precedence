"""The write-up's four figures (SPEC.md, "Figures"): `make plots`, after `make compare`.

1. Headline: decision accuracy by condition and split, with 95% CI whiskers.
2. Length scaling: accuracy against rule count (2 to 12), trained range shaded.
3. Training dynamics: GRPO reward components and greedy val accuracy by step,
   mean across seeds with a min-max band.
4. Hacking monitor: completion length and the share of each predicted decision by step,
   one row per seed.

Each figure is saved as a PNG with a CSV of exactly the numbers drawn beside it, so every
value is readable without relying on color. Reads configs/compare.yaml.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from eval.compare import load_split, run_folder

# Validated categorical palette (dataviz skill reference, slots 1-4, light mode), in fixed
# order: a condition keeps its color in every figure.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, INK_2 = "#191919", "#666666"  # primary and secondary text
GRID, BASELINE, WASH = "#e7e7e7", "#c2c2c2", "#f2f2f2"
LINE_W, MARKER = 1.5, 6  # points: about 2 px lines and 8 px markers at screen size
DECISIONS = ("APPROVE", "DENY", "ESCALATE", "INVALID")
REWARDS = (("format", "format_reward"), ("decision", "decision_reward"), ("rule", "rule_reward"))

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.edgecolor": BASELINE,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
    }
)


def _style(ax: plt.Axes, percent: bool = True) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def _title(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.98, title, fontsize=11, fontweight="semibold", va="top")
    fig.text(0.01, 0.925, subtitle, fontsize=8.5, color=INK_2, va="top")


def _reference(ax: plt.Axes, y: float, label: str) -> None:
    """A named threshold: dashed, secondary ink, full width, name and number at the end."""
    ax.axhline(y, color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1.5)
    ax.annotate(
        label,
        (1.0, y),
        xycoords=ax.get_yaxis_transform(),
        xytext=(0, 3),
        textcoords="offset points",
        color=INK_2,
        fontsize=8,
        ha="right",
        va="bottom",
    )


def _end_labels(ax: plt.Axes, ends: list[tuple[float, float, str]], min_gap: float) -> None:
    """Name each line at its end, but only if the ends sit apart; else the legend does it."""
    ys = sorted(y for _, y, _ in ends)
    if len(ys) > 1 and min(b - a for a, b in itertools.pairwise(ys)) < min_gap:
        return
    for x, y, text in ends:
        ax.annotate(
            text,
            (x, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )


def _legend(ax: plt.Axes, n: int) -> None:
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=n,
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        borderaxespad=0.3,
    )


def _save(fig: plt.Figure, out: Path, name: str, header: list[str], rows: list[list]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    with (out / f"{name}.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    return out / f"{name}.png"


# --- figure 1 ------------------------------------------------------------------------------


def headline(summary: dict[str, Any], labels: dict[str, str], out: Path) -> Path:
    splits = summary["settings"]["splits"]
    conditions = list(summary["accuracy"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    width, step = 0.17, 0.2
    rows = []
    for j, c in enumerate(conditions):
        xs, vals, errs = [], [], [[], []]
        for i, s in enumerate(splits):
            a = summary["accuracy"][c][s]
            m = a["per_seed"][0] if a["sd"] is None else a["pooled"]
            xs.append(i + (j - (len(conditions) - 1) / 2) * step)
            vals.append(m["value"])
            errs[0].append(m["value"] - m["ci"][0])
            errs[1].append(m["ci"][1] - m["value"])
            rows.append([c, labels.get(c, c), s, m["value"], *m["ci"]])
        ax.bar(xs, vals, width, color=SERIES[j], label=labels.get(c, c), zorder=2)
        ax.errorbar(
            xs, vals, yerr=errs, fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2, zorder=3
        )
        if j == len(conditions) - 1:  # label the main condition's bars only
            for x, v, hi in zip(xs, vals, errs[1], strict=True):
                ax.text(x, v + hi + 0.015, f"{v:.0%}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(splits)), [s.replace("test_", "").replace("_", "-") for s in splits])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Decision accuracy")
    _style(ax)
    _legend(ax, len(conditions))
    main = labels.get(conditions[-1], conditions[-1])
    _title(
        fig,
        "Decision accuracy by condition and test split",
        f"Whiskers: 95% bootstrap CIs (seeds pooled per item). Values shown for {main}.",
    )
    fig.subplots_adjust(top=0.78)
    return _save(
        fig,
        out,
        "fig1_headline",
        ["condition", "label", "split", "accuracy", "ci_low", "ci_high"],
        rows,
    )


# --- figure 2 ------------------------------------------------------------------------------


def length_scaling(
    config: dict[str, Any], labels: dict[str, str], out: Path, trained: tuple[int, int] = (2, 8)
) -> Path:
    results_dir = Path(config["results_dir"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axvspan(trained[0] - 0.5, trained[1] + 0.5, color=WASH, zorder=0)
    ax.text(
        trained[0] - 0.4,
        1.02,
        f"trained range ({trained[0]}-{trained[1]} rules)",
        fontsize=8,
        color=INK_2,
        va="bottom",
    )
    rows, ends = [], []
    for j, (c, cond) in enumerate(config["conditions"].items()):
        folders = [run_folder(results_dir, r, cond.get("trained", False)) for r in cond["runs"]]
        parts = [load_split(folders, s) for s in config["length_splits"]]
        k = np.concatenate([p.k for p in parts])
        x = np.concatenate([p.mean_items for p in parts])
        ks = sorted(set(k.tolist()))
        acc = [float(x[k == v].mean()) for v in ks]
        rows += [
            [c, labels.get(c, c), v, a, int((k == v).sum())] for v, a in zip(ks, acc, strict=True)
        ]
        ax.plot(
            ks,
            acc,
            color=SERIES[j],
            linewidth=LINE_W,
            marker="o",
            markersize=MARKER,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label=labels.get(c, c),
            zorder=3,
        )
        ends.append((ks[-1], acc[-1], labels.get(c, c)))
    ax.set_xticks(range(2, 13))
    ax.set_xlim(1.5, 12.5)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Rules in the policy (k)")
    ax.set_ylabel("Decision accuracy")
    _style(ax)
    _legend(ax, len(config["conditions"]))
    _end_labels(ax, ends, min_gap=0.05)
    _title(
        fig,
        "Accuracy as policies get longer",
        "test-ID covers 2-8 rules, OOD-length 9-12. Several seeds are averaged per item.",
    )
    fig.subplots_adjust(top=0.78, right=0.86)
    return _save(
        fig, out, "fig2_length_scaling", ["condition", "label", "k", "accuracy", "n"], rows
    )


# --- figures 3 and 4: training logs --------------------------------------------------------


def _series(histories: list[list[dict]], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Steps logged in every seed, and the values (seeds x steps) of `key` at those steps."""
    per_seed = [{e["step"]: e[key] for e in h if key in e} for h in histories]
    steps = sorted(set.intersection(*(set(p) for p in per_seed)))
    return np.array(steps), np.array([[p[s] for s in steps] for p in per_seed])


def _band_line(ax: plt.Axes, steps, values, color: str, label: str | None) -> None:
    mean = values.mean(axis=0)
    ax.fill_between(
        steps,
        values.min(axis=0),
        values.max(axis=0),
        color=color,
        alpha=0.12,
        linewidth=0,
        zorder=1,
    )
    ax.plot(steps, mean, color=color, linewidth=LINE_W, label=label, zorder=2)


def _histories(config: dict[str, Any]) -> tuple[list[str], list[list[dict]]]:
    runs = config["conditions"][config["dynamics_condition"]]["runs"]
    paths = [Path(config["runs_dir"]) / r / "log_history.json" for r in runs]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    return runs, [json.loads(p.read_text()) for p in paths]


def dynamics(config: dict[str, Any], out: Path) -> Path:
    runs, histories = _histories(config)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    rows = []
    for j, (name, key) in enumerate(REWARDS):
        steps, values = _series(histories, f"rewards/{key}/mean")
        _band_line(left, steps, values, SERIES[j], name)
        rows += [["reward", name, s, *v] for s, v in zip(steps, values.T, strict=True)]
    left.set_title("Reward components (train)", fontsize=9, loc="left", color=INK)
    left.set_ylim(0, 1.05)
    left.set_xlabel("Step")
    _style(left)
    left.legend(frameon=False, fontsize=8, loc="lower right")

    results = Path(config["results_dir"])
    curves = []
    for r in runs:
        sel = json.loads((results / r / "selection.json").read_text())
        curves.append({c["step"]: c["decision_accuracy"]["value"] for c in sel["checkpoints"]})
    steps = np.array(sorted(set.intersection(*(set(c) for c in curves))))
    values = np.array([[c[s] for s in steps] for c in curves])
    _band_line(right, steps, values, SERIES[0], None)
    right.plot(
        steps,
        values.mean(axis=0),
        "o",
        color=SERIES[0],
        markersize=MARKER,
        markeredgecolor="white",
        markeredgewidth=1.2,
        zorder=3,
    )
    rows += [
        ["val_decision_accuracy", "greedy", s, *v] for s, v in zip(steps, values.T, strict=True)
    ]
    right.set_title(
        "Val decision accuracy (greedy, per checkpoint)", fontsize=9, loc="left", color=INK
    )
    right.set_ylim(0, 1.05)
    right.set_xlabel("Step")
    _style(right)
    _title(
        fig,
        "GRPO training dynamics",
        f"Mean of {len(runs)} seeds; the band spans the lowest and highest seed.",
    )
    fig.subplots_adjust(top=0.76, wspace=0.3)
    return _save(fig, out, "fig3_training_dynamics", ["panel", "series", "step", *runs], rows)


def monitor(config: dict[str, Any], out: Path, cap: int = 512, alert: float = 0.6) -> Path:
    """One row per seed, not a mean: a seed whose behavior drifts away from the others (for
    example, one that stops writing reasoning) would vanish into an average."""
    runs, histories = _histories(config)
    fig, axes = plt.subplots(
        len(runs), 2, figsize=(7.2, 2.5 * len(runs) + 0.9), sharex=True, squeeze=False
    )
    length_steps, lengths = _series(histories, "completions/mean_length")
    rows = [
        ["completion_tokens", "mean", s, *v] for s, v in zip(length_steps, lengths.T, strict=True)
    ]
    shares = {d: _series(histories, f"monitor/pred_share/{d}") for d in DECISIONS}
    for d, (steps, values) in shares.items():
        rows += [["pred_share", d, s, *v] for s, v in zip(steps, values.T, strict=True)]

    for i, run in enumerate(runs):
        left, right = axes[i]
        left.plot(length_steps, lengths[i], color=INK, linewidth=LINE_W, zorder=2)
        _reference(left, cap, f"limit {cap}")
        left.set_ylim(0, cap * 1.1)
        left.set_title(f"{run}: mean completion length (tokens)", fontsize=9, loc="left", color=INK)
        _style(left, percent=False)
        for j, (d, (steps, values)) in enumerate(shares.items()):
            right.plot(steps, values[i], color=SERIES[j], linewidth=LINE_W, label=d, zorder=2)
        _reference(right, alert, f"alert {alert:.0%}")
        right.set_ylim(0, 1.05)
        right.set_title(
            f"{run}: share of each predicted decision", fontsize=9, loc="left", color=INK
        )
        _style(right)
    axes[0][1].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Step")
    _title(
        fig,
        "Hacking monitor during GRPO",
        "One row per seed. Collapse would push one share past 60%.",
    )
    fig.subplots_adjust(top=1 - 1.0 / fig.get_figheight(), hspace=0.35, wspace=0.35)
    return _save(fig, out, "fig4_hacking_monitor", ["panel", "series", "step", *runs], rows)


def main(argv: Sequence[str] | None = None) -> list[Path]:
    p = argparse.ArgumentParser(description="Draw the write-up's figures.")
    p.add_argument("--config", default="configs/compare.yaml")
    args = p.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    labels = config.get("labels", {})
    out = Path(config["figures_dir"])
    summary = json.loads((Path(config["out_dir"]) / "summary.json").read_text())
    made = [headline(summary, labels, out), length_scaling(config, labels, out)]
    for draw in (dynamics, monitor):
        try:
            made.append(draw(config, out))
        except FileNotFoundError as e:
            print(f"skipped {draw.__name__}: missing {e}")
    print("wrote " + ", ".join(str(m) for m in made))
    return made


if __name__ == "__main__":
    main()
