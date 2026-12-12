"""Scoring and metrics for evaluation (SPEC.md, "Evaluation").

`score` turns one record and one model completion into a row of correctness flags, using
the reward's own parser, so a test score and a training reward always mean the same thing.
`summarize` turns rows into every metric in the spec, each with a bootstrap confidence
interval, overall and broken down by rule count, matched-rule count, near-threshold and
the deciding rule's family.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from precedence.reward.parse import DEFAULT_RULE, parse_answer
from precedence.reward.reward import total_reward

CLASSES = ("APPROVE", "DENY", "ESCALATE")
INVALID = "INVALID"  # the predicted class of an answer that didn't parse


def deciding_family(record: Mapping[str, Any]) -> str:
    """Short family (F1 to F10) of the rule that decided, or DEFAULT."""
    rule = record["gold"]["rule"]
    if rule == DEFAULT_RULE:
        return DEFAULT_RULE
    for r in record["policy"]:
        if r["id"] == rule:
            return str(r["family"]).split("_", 1)[0]
    raise ValueError(f"{record['id']}: gold rule {rule} is not in the policy")


def matched_bucket(n_matched: int) -> str:
    return str(n_matched) if n_matched < 3 else "3+"


def score(
    record: Mapping[str, Any], completion: str, n_tokens: int, finish_reason: str
) -> dict[str, Any]:
    """One scored row: the parse, every correctness flag and the training reward."""
    ids = [r["id"] for r in record["policy"]]
    gold = record["gold"]
    parsed = parse_answer(completion, ids)
    decision_ok = parsed.ok and parsed.decision == gold["decision"]
    rule_ok = parsed.ok and parsed.rule == gold["rule"]
    if parsed.rule == DEFAULT_RULE:
        grounded = parsed.ok and not gold["matched"]  # DEFAULT is right only if nothing matched
    else:
        grounded = parsed.ok and parsed.rule in gold["matched"]
    return {
        "id": record["id"],
        "split": record["split"],
        "gold": gold,
        "meta": {
            "k": record["meta"]["k"],
            "n_matched": record["meta"]["n_matched"],
            "near_threshold": record["meta"]["near_threshold"],
            "deciding_family": deciding_family(record),
        },
        "completion": completion,
        "n_tokens": n_tokens,
        "finish_reason": finish_reason,
        "parsed": {
            "ok": parsed.ok,
            "decision": parsed.decision,
            "rule": parsed.rule,
            "normalized": parsed.normalized,
            "error": parsed.error,
        },
        "format_valid": parsed.ok,
        "decision_correct": decision_ok,
        "rule_correct": rule_ok,
        "exact": decision_ok and rule_ok,
        "grounded": grounded,
        "reward": total_reward(completion, ids, gold["decision"], gold["rule"]),
    }


@dataclass(frozen=True)
class Columns:
    """Rows as arrays, one entry per example."""

    valid: np.ndarray
    decision: np.ndarray
    rule: np.ndarray
    exact: np.ndarray
    grounded: np.ndarray
    normalized: np.ndarray
    truncated: np.ndarray
    tokens: np.ndarray
    gold: np.ndarray  # index into CLASSES
    pred: np.ndarray  # index into CLASSES, -1 when the answer didn't parse

    @classmethod
    def of(cls, rows: Sequence[Mapping[str, Any]]) -> Columns:
        def flags(get: Callable[[Mapping[str, Any]], bool]) -> np.ndarray:
            return np.array([bool(get(r)) for r in rows], dtype=float)

        def pred(r: Mapping[str, Any]) -> int:
            return CLASSES.index(r["parsed"]["decision"]) if r["format_valid"] else -1

        return cls(
            valid=flags(lambda r: r["format_valid"]),
            decision=flags(lambda r: r["decision_correct"]),
            rule=flags(lambda r: r["rule_correct"]),
            exact=flags(lambda r: r["exact"]),
            grounded=flags(lambda r: r["grounded"]),
            normalized=flags(lambda r: r["parsed"]["normalized"]),
            truncated=flags(lambda r: r["finish_reason"] == "length"),
            tokens=np.array([r["n_tokens"] for r in rows], dtype=float),
            gold=np.array([CLASSES.index(r["gold"]["decision"]) for r in rows]),
            pred=np.array([pred(r) for r in rows]),
        )


def rates(c: Columns, w: np.ndarray) -> dict[str, np.ndarray]:
    """Every metric that gets a confidence interval, under example weights `w`.

    `w` has shape (resamples, n): row b counts how often each example was drawn in
    resample b. One row of ones gives the plain point estimate.
    """
    total = w.sum(axis=1)
    valid = w @ c.valid

    def share(x: np.ndarray) -> np.ndarray:
        return w @ x / total

    def share_of_valid(x: np.ndarray) -> np.ndarray:  # NaN when nothing parsed
        return _divide(w @ (x * c.valid), valid)

    f1 = []
    for k in range(len(CLASSES)):
        tp = w @ ((c.gold == k) & (c.pred == k))
        fp = w @ ((c.gold != k) & (c.pred == k))
        fn = w @ ((c.gold == k) & (c.pred != k))  # an unparsed answer is a miss
        f1.append(_divide(2 * tp, 2 * tp + fp + fn))  # NaN: class neither gold nor predicted
    return {
        "decision_accuracy": share(c.decision),
        "rule_accuracy": share(c.rule),
        "exact_match": share(c.exact),
        "format_valid_rate": share(c.valid),
        "macro_f1": np.nanmean(np.stack(f1), axis=0),
        "grounded_citation_rate": share_of_valid(c.grounded),
        "normalization_rate": share_of_valid(c.normalized),
        "truncation_rate": share(c.truncated),
        "mean_completion_tokens": share(c.tokens),
    }


def _divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _number(x: float) -> float | None:
    return None if np.isnan(x) else round(float(x), 4)


def _group(
    rows: Sequence[Mapping[str, Any]], label: str, resamples: int, ci: float, seed: int
) -> dict[str, Any]:
    """Point estimates, percentile bootstrap CIs and counts for one group of rows."""
    c = Columns.of(rows)
    n = len(rows)
    point = rates(c, np.ones((1, n)))
    # Each group gets its own stream, so its CIs don't depend on which other groups exist.
    rng = np.random.default_rng([seed, zlib.crc32(label.encode())])
    w = rng.multinomial(n, np.full(n, 1 / n), size=resamples).astype(float)
    with np.errstate(all="ignore"):
        boot = rates(c, w)
    tail = (1 - ci) / 2 * 100
    metrics: dict[str, Any] = {"n": n, "n_valid": int(c.valid.sum())}
    for name, value in point.items():
        samples = boot[name][~np.isnan(boot[name])]
        lo, hi = np.percentile(samples, [tail, 100 - tail]) if len(samples) else (np.nan,) * 2
        metrics[name] = {"value": _number(value[0]), "ci": [_number(lo), _number(hi)]}
    metrics["max_completion_tokens"] = int(c.tokens.max())
    metrics["pred_share"] = {
        name: round(float(np.mean(c.pred == k)), 4)
        for k, name in [*enumerate(CLASSES), (-1, INVALID)]
    }
    return metrics


def _family_order(name: str) -> int:
    return -1 if name == DEFAULT_RULE else int(name[1:])


BREAKDOWNS: dict[str, tuple[Callable[[Mapping[str, Any]], str], Callable[[str], Any]]] = {
    "by_k": (lambda r: str(r["meta"]["k"]), int),
    "by_n_matched": (lambda r: matched_bucket(r["meta"]["n_matched"]), str),
    "by_near_threshold": (lambda r: str(r["meta"]["near_threshold"]).lower(), str),
    "by_deciding_family": (lambda r: r["meta"]["deciding_family"], _family_order),
}


def summarize(
    rows: Sequence[Mapping[str, Any]], resamples: int, ci: float, seed: int
) -> dict[str, Any]:
    """Every metric overall and per breakdown group, each with a bootstrap CI."""
    if not rows:
        raise ValueError("no rows to summarize")
    summary: dict[str, Any] = {"overall": _group(rows, "overall", resamples, ci, seed)}
    for name, (key, order) in BREAKDOWNS.items():
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for r in rows:
            groups.setdefault(key(r), []).append(r)
        summary[name] = {
            g: _group(groups[g], f"{name}/{g}", resamples, ci, seed)
            for g in sorted(groups, key=order)
        }
    return summary
