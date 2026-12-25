"""Failure analysis (SPEC.md, "Failure analysis"): sample errors per condition from the OOD
splits, give each an automatic first-pass label, then check every label by hand.

    make failures          sample and label: results/failures/review.csv and review.md
    (fill `label` on every row of review.csv: a category, or "ok" to keep the first pass)
    make failure-table     counts per condition and category: FAILURES.md, failures.json

The first pass compares the answer with the engine's trace of every rule, in this order:

1. Format: the answer did not parse.
2. Reasoning-answer mismatch: the cited rule's action is not the stated decision (or DEFAULT
   cited with a decision other than APPROVE).
3. Priority error: the cited rule matched, but a higher-priority rule also matched.
4. The cited rule did not match: Arithmetic error if a false condition is F10's sum,
   Boundary error if a false number is within 10% of its threshold, Missed condition if the
   rule has other conditions that were true, otherwise Hallucinated fact (a single clearly
   false condition: the reasoning likely used a wrong value).
5. DEFAULT cited although a rule matched: Arithmetic or Boundary error if the deciding
   rule's condition is F10's sum or near its threshold, otherwise Other.

When the reasoning's last decision word differs from the answer, the reason says so. Labels
are a starting point only: the spec requires every one to be checked by hand.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from eval.compare import run_folder
from precedence.dsl.schema import FIELD_KIND, FieldKind, FieldName, Policy, Transaction
from precedence.engine.evaluate import ConditionTrace, RuleTrace, evaluate
from precedence.reward.parse import DEFAULT_RULE

CATEGORIES = (
    "Priority error",
    "Boundary error",
    "Arithmetic error",
    "Missed condition",
    "Hallucinated fact",
    "Reasoning-answer mismatch",
    "Format",
    "Other",
)
REVIEW_COLUMNS = ("n", "condition", "run", "split", "id", "auto_label", "auto_reason", "label")
NEAR = 0.10  # a number within 10% of its threshold, as near-threshold cases are built
DECISION_WORD = re.compile(r"\b(approve[sd]?|deny|denie[sd]|escalate[sd]?)\b", re.IGNORECASE)


# --- first pass ----------------------------------------------------------------------------


def to_models(record: Mapping[str, Any]) -> tuple[Policy, Transaction]:
    return Policy.model_validate({"rules": record["policy"]}), Transaction.model_validate(
        record["transaction"]
    )


def _is_number(ct: ConditionTrace) -> bool:
    return FIELD_KIND[ct.field] in (FieldKind.MONEY, FieldKind.INT)


def near(ct: ConditionTrace) -> bool:
    """A numeric condition whose value sits within 10% of a threshold (either side)."""
    if not _is_number(ct):
        return False
    thresholds = ct.value if isinstance(ct.value, list | tuple) else [ct.value]
    return any(abs(ct.actual - t) <= max(NEAR * abs(t), 1) for t in thresholds)


def _describe(ct: ConditionTrace) -> str:
    return f"{ct.field.value} {ct.op.value} {ct.value}: actual {ct.actual}"


def _why_false(rt: RuleTrace) -> tuple[str, str]:
    """Category and reason for a rule the model treated as matched that did not match."""
    false = [ct for ct in rt.conditions if not ct.result]
    shown = "; ".join(_describe(ct) for ct in false)
    if any(ct.field is FieldName.AMOUNT_PLUS_24H for ct in false):
        return "Arithmetic error", f"{rt.rule_id} did not match: the F10 sum ({shown})"
    if any(near(ct) for ct in false):
        return "Boundary error", f"{rt.rule_id} did not match, near its threshold ({shown})"
    if len(false) < len(rt.conditions):
        return "Missed condition", f"{rt.rule_id} had a false condition ({shown})"
    return "Hallucinated fact", f"{rt.rule_id} was clearly false ({shown}); check the values"


def _why_missed(rt: RuleTrace) -> tuple[str, str]:
    """Category and reason when the model said nothing matched but `rt` did."""
    shown = "; ".join(_describe(ct) for ct in rt.conditions)
    if any(ct.field is FieldName.AMOUNT_PLUS_24H for ct in rt.conditions):
        return "Arithmetic error", f"said no rule matched, but {rt.rule_id} did: F10 sum ({shown})"
    if any(near(ct) for ct in rt.conditions):
        return "Boundary error", f"said no rule matched, but {rt.rule_id} did ({shown})"
    return "Other", f"said no rule matched, but {rt.rule_id} did ({shown})"


def reasoning_decision(completion: str) -> str | None:
    """The last decision word before the answer block, normalized, if there is one."""
    words = DECISION_WORD.findall(completion.split("<answer>", 1)[0])
    if not words:
        return None
    w = words[-1].upper()
    return "DENY" if w.startswith("DEN") else "APPROVE" if w.startswith("APPROV") else "ESCALATE"


def first_pass(record: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, str]:
    """(category, reason) for one wrong answer."""
    parsed = row["parsed"]
    if not parsed["ok"]:
        return "Format", f"did not parse: {parsed.get('error')}"
    policy, txn = to_models(record)
    result = evaluate(policy, txn)
    traces = {rt.rule_id: rt for rt in result.trace}
    decision, cited = parsed["decision"], parsed["rule"]
    gold = record["gold"]

    action = "APPROVE" if cited == DEFAULT_RULE else traces[cited].action.value
    if action != decision:
        label, reason = (
            "Reasoning-answer mismatch",
            f"cited {cited} (action {action}) but answered {decision}",
        )
    elif cited in result.matched_ids:
        win, own = traces[gold["rule"]], traces[cited]
        label, reason = (
            "Priority error",
            f"{cited} matched (priority {own.priority}), but {win.rule_id} also matched "
            f"with higher priority {win.priority}",
        )
    elif cited != DEFAULT_RULE:
        label, reason = _why_false(traces[cited])
    elif result.matched_ids:
        label, reason = _why_missed(traces[gold["rule"]])
    else:  # pragma: no cover - DEFAULT with nothing matched is the right answer
        label, reason = "Other", "cited DEFAULT and nothing matched"

    said = reasoning_decision(row["completion"])
    if said is not None and said != decision:
        reason += f" | note: the reasoning's last decision word is {said}"
    return label, reason


# --- sampling and review files ---------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def sample(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Up to `per_condition` wrong answers per condition from the OOD splits, labeled."""
    fc = config["failures"]
    results_dir, data_dir = Path(config["results_dir"]), Path(fc["data_dir"])
    ood = [s for s in config["splits"] if s != config["id_split"]]
    records = {s: {r["id"]: r for r in _read_jsonl(data_dir / f"{s}.jsonl")} for s in ood}
    items: list[dict[str, Any]] = []
    for name, cond in config["conditions"].items():
        errors = []
        for run in cond["runs"]:
            folder = run_folder(results_dir, run, cond.get("trained", False))
            for split in ood:
                for row in _read_jsonl(folder / f"{split}.jsonl"):
                    if not row["decision_correct"]:
                        errors.append((folder.relative_to(results_dir).as_posix(), split, row))
        rng = np.random.default_rng([fc["seed"], zlib.crc32(name.encode())])
        picked = sorted(rng.choice(len(errors), min(fc["per_condition"], len(errors)), False))
        for i in picked:
            run, split, row = errors[i]
            label, reason = first_pass(records[split][row["id"]], row)
            items.append(
                {
                    "n": len(items) + 1,
                    "condition": name,
                    "run": run,
                    "split": split,
                    "id": row["id"],
                    "auto_label": label,
                    "auto_reason": reason,
                    "label": "",
                    "_record": records[split][row["id"]],
                    "_row": row,
                }
            )
    return items


def _rule_line(record: Mapping[str, Any], rule_id: str) -> str:
    if rule_id == DEFAULT_RULE:
        return "DEFAULT"
    r = next(r for r in record["policy"] if r["id"] == rule_id)
    return f'{rule_id} [priority {r["priority"]}] "{r["text"]}"'


def review_markdown(items: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Failure review",
        "",
        "One entry per row of review.csv, same numbers. Check each first-pass label against",
        "the answer, then fill `label` in review.csv: a category, or ok to keep the label.",
        "",
        "Categories: " + ", ".join(CATEGORIES) + ".",
    ]
    for it in items:
        rec, row = it["_record"], it["_row"]
        gold, parsed = rec["gold"], row["parsed"]
        answer = (
            f"{parsed['decision']} citing {_rule_line(rec, parsed['rule'])}"
            if parsed["ok"]
            else "did not parse"
        )
        lines += [
            "",
            f"## {it['n']}. {it['condition']} · {it['run']} · {it['split']} · {it['id']}",
            "",
            f"**First pass: {it['auto_label']}.** {it['auto_reason']}",
            "",
            f"- Right answer: {gold['decision']} by {_rule_line(rec, gold['rule'])}",
            f"- Matched rules: {', '.join(gold['matched']) or 'none'}",
            f"- Model's answer: {answer}",
            "",
            "```text",
            row["completion"].strip() or "(empty)",
            "```",
        ]
    return "\n".join(lines) + "\n"


def write_review(items: Sequence[Mapping[str, Any]], out_dir: Path, force: bool) -> None:
    csv_path = out_dir / "review.csv"
    if csv_path.exists() and not force:
        raise SystemExit(
            f"{csv_path} exists and may hold your hand-checked labels; pass --force to overwrite it"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(items)
    (out_dir / "review.md").write_text(review_markdown(items))


# --- the table, after the hand check ---------------------------------------------------------


def checked_labels(csv_path: Path) -> list[dict[str, str]]:
    """Rows with a final `label`: "ok" becomes the first-pass label. Stops if any is missing."""
    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_name = {c.lower(): c for c in CATEGORIES}
    unchecked, unknown = [], []
    for r in rows:
        raw = r["label"].strip()
        if not raw:
            unchecked.append(r["n"])
        elif raw.lower() == "ok":
            r["label"] = r["auto_label"]
        elif raw.lower() in by_name:
            r["label"] = by_name[raw.lower()]
        else:
            unknown.append(f"{r['n']} ({raw!r})")
    if unchecked:
        shown = ", ".join(unchecked[:10]) + (" ..." if len(unchecked) > 10 else "")
        raise SystemExit(f"{len(unchecked)} of {len(rows)} labels not checked yet: rows {shown}")
    if unknown:
        raise SystemExit(f"unknown labels: {', '.join(unknown)}. Use one of: {CATEGORIES}")
    return rows


def failure_table(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    counts = {c: Counter(r["label"] for r in rows if r["condition"] == c) for c in conditions}
    return {
        "conditions": conditions,
        "counts": {c: {k: counts[c].get(k, 0) for k in CATEGORIES} for c in conditions},
        "sampled": {c: sum(counts[c].values()) for c in conditions},
        "changed_by_hand": sum(r["label"] != r["auto_label"] for r in rows),
        "total": len(rows),
    }


def table_markdown(t: Mapping[str, Any]) -> str:
    cs = t["conditions"]
    lines = [
        "# Failure analysis",
        "",
        "Errors sampled from the OOD splits, one category each, every label checked by hand.",
        f"The hand check changed {t['changed_by_hand']} of {t['total']} first-pass labels.",
        "",
        "| Category | " + " | ".join(cs) + " |",
        "| --- |" + " --- |" * len(cs),
    ]
    for k in CATEGORIES:
        lines.append(f"| {k} | " + " | ".join(str(t["counts"][c][k]) for c in cs) + " |")
    lines.append("| **Sampled** | " + " | ".join(str(t["sampled"][c]) for c in cs) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Failure analysis on the OOD splits.")
    p.add_argument("--config", default="configs/compare.yaml")
    p.add_argument("--table", action="store_true", help="count the hand-checked labels")
    p.add_argument("--force", action="store_true", help="overwrite an existing review.csv")
    args = p.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(config["failures"]["out_dir"])
    if args.table:
        t = failure_table(checked_labels(out_dir / "review.csv"))
        (out_dir / "failures.json").write_text(json.dumps(t, indent=2) + "\n")
        text = table_markdown(t)
        (out_dir / "FAILURES.md").write_text(text)
        print(text, end="")
        return
    items = sample(config)
    write_review(items, out_dir, args.force)
    first = Counter((it["condition"], it["auto_label"]) for it in items)
    print(f"wrote {len(items)} errors to {out_dir}/review.csv and review.md. First pass:")
    for (c, label), n in sorted(first.items()):
        print(f"  {c:<4} {label:<26} {n}")


if __name__ == "__main__":
    main()
