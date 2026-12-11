"""Build every split from one config and one seed: `make data SEED=1234`.

How an example is made (SPEC.md, "Generator rules"):

1. Each split first gets a plan: one target "cell" per example, with exact shares. A cell
   fixes the decision (DEFAULT, APPROVE by a rule, DENY or ESCALATE), whether 2+ rules must
   match, whether a numeric field goes near a threshold, and, for the combo and family
   tests, whether the held-out rules must match.
2. For each cell: sample a policy the split allows, then a transaction. Planting makes the
   rules the cell needs match (the generator only nudges field values; the engine still
   decides). Keep the first (policy, transaction) the engine labels as the cell asks.
3. Add distractor fields, render the prompt, and write the record.

Every split has its own random stream (seeded from the seed and the split name), and all
splits share one duplicate check, so no (policy, transaction) pair appears twice anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from precedence.dsl.schema import Action, Family, Policy, Rule, Transaction
from precedence.engine.evaluate import DEFAULT_RULE_ID, Result, evaluate
from precedence.gen.cases import (
    PolicySpec,
    f9_draws,
    is_numeric,
    place_near,
    rules_of,
    sample_distractors,
    sample_fields,
    sample_policy,
    satisfy,
    to_transaction,
)
from precedence.render.prompt import render
from precedence.render.target import completion

SPLITS = (
    "train_sft",
    "train_grpo",
    "val",
    "test_id",
    "test_ood_combo",
    "test_ood_family",
    "test_ood_length",
)
KINDS = ("in_dist", "combo", "family", "length")
DEFAULT = "DEFAULT"  # the decision cell for "no rule matched"
F9 = Family.F9_TRUSTED_OVERRIDE

MAX_POLICIES = 1_000  # policies tried per example before giving up
TXNS_PER_POLICY = 20  # transactions tried per policy

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitSpec:
    name: str
    size: int
    prefix: str
    kind: str


@dataclass(frozen=True)
class Config:
    out_dir: Path
    splits: tuple[SplitSpec, ...]
    pairs: tuple[tuple[Family, Family], ...]
    held_out_family: Family
    k: tuple[int, int]
    k_length: tuple[int, int]
    max_per_family: int
    priorities: tuple[int, int]
    f9_outranks: float
    family_weights: Mapping[Family, float]
    decisions: Mapping[str, float]
    default: float
    min_conflict: float
    near_threshold: float
    boundary: float
    focus_matched: float
    f9_loses: float
    max_distractors: int


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    if set(raw["splits"]) != set(SPLITS):
        raise ValueError(f"splits must be exactly {SPLITS}, got {sorted(raw['splits'])}")
    # Always build in SPLITS order: the duplicate check runs across splits in this order.
    splits = tuple(
        SplitSpec(name=name, size=int(s["size"]), prefix=str(s["prefix"]), kind=str(s["kind"]))
        for name in SPLITS
        for s in [raw["splits"][name]]
    )
    policy, targets, held = raw["policy"], raw["targets"], raw["held_out"]
    config = Config(
        out_dir=Path(raw["out_dir"]),
        splits=splits,
        pairs=tuple((Family(a), Family(b)) for a, b in held["pairs"]),
        held_out_family=Family(held["family"]),
        k=tuple(policy["k"]),
        k_length=tuple(policy["k_length"]),
        max_per_family=int(policy["max_per_family"]),
        priorities=tuple(policy["priorities"]),
        f9_outranks=float(policy["f9_outranks"]),
        family_weights={Family(f): float(w) for f, w in policy["family_weights"].items()},
        decisions={str(d): float(s) for d, s in targets["decisions"].items()},
        default=float(targets["default"]),
        min_conflict=float(targets["min_conflict"]),
        near_threshold=float(targets["near_threshold"]),
        boundary=float(targets["boundary"]),
        focus_matched=float(targets["focus_matched"]),
        f9_loses=float(targets["f9_loses"]),
        max_distractors=int(targets["max_distractors"]),
    )
    _validate(config)
    return config


def _validate(config: Config) -> None:
    if tuple(s.name for s in config.splits) != SPLITS:
        raise ValueError(f"splits must be exactly {SPLITS}")
    if any(s.kind not in KINDS for s in config.splits):
        raise ValueError(f"split kinds must be among {KINDS}")
    if set(config.decisions) != {a.value for a in Action}:
        raise ValueError("decisions must give a share for APPROVE, DENY and ESCALATE")
    if abs(sum(config.decisions.values()) - 1) > 1e-9:
        raise ValueError("decision shares must add up to 1")
    if not 0 <= config.default <= config.decisions[Action.APPROVE]:
        raise ValueError("default must be between 0 and the APPROVE share")
    if set(config.family_weights) != set(Family):
        raise ValueError("family_weights needs a weight for every family")
    paired = [f for pair in config.pairs for f in pair]
    if len(set(paired)) != len(paired) or config.held_out_family in paired:
        raise ValueError("held-out pairs must not overlap each other or the held-out family")
    f9_draws(config.f9_outranks)


def policy_spec(config: Config, kind: str, pair: tuple[Family, Family] | None) -> PolicySpec:
    """What a policy may contain in a split of this kind (one change per held-out test)."""
    allowed = set(Family)
    if kind != "family":
        allowed.discard(config.held_out_family)
    return PolicySpec(
        k=config.k_length if kind == "length" else config.k,
        allowed=frozenset(allowed),
        forbidden_pairs=tuple(p for p in config.pairs if p != pair),
        max_per_family=config.max_per_family,
        priorities=config.priorities,
        family_weights=config.family_weights,
        f9_draws=f9_draws(config.f9_outranks),
    )


# --------------------------------------------------------------------------------------
# Plans and examples
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """The target for one example."""

    decision: str  # DEFAULT, or APPROVE / DENY / ESCALATE decided by a rule
    conflict: bool  # 2 or more rules must match
    near: bool  # put a numeric field near a threshold
    focus: bool  # combo: both held-out pair families match; family: an F8 rule matches
    f9_loses: bool  # an F9 rule matches but a higher-priority rule decides


def plan_cells(n: int, config: Config, kind: str, rng: random.Random) -> list[Cell]:
    """n cells with the configured shares, in random order."""
    n_default = round(n * config.default)
    n_approve = round(n * config.decisions[Action.APPROVE]) - n_default
    n_deny = round(n * config.decisions[Action.DENY])
    decisions = (
        [DEFAULT] * n_default
        + [Action.APPROVE.value] * n_approve
        + [Action.DENY.value] * n_deny
        + [Action.ESCALATE.value] * (n - n_default - n_approve - n_deny)
    )
    rng.shuffle(decisions)
    ruled = [i for i, d in enumerate(decisions) if d != DEFAULT]
    blocked = [i for i, d in enumerate(decisions) if d in (Action.DENY, Action.ESCALATE)]
    n_conflict = math.ceil(n * config.min_conflict)
    n_focus = round(n * config.focus_matched) if kind in ("combo", "family") else 0
    # APPROVE by a rule always means F9 decided; add matching-but-losing F9 rules in the ratio
    # f9_loses : (1 - f9_loses) to those wins.
    n_f9_loses = round(n_approve * config.f9_loses / (1 - config.f9_loses))
    if max(n_conflict, n_focus) > len(ruled) or n_f9_loses > len(blocked):
        raise ValueError("conflict, focus and f9_loses shares don't fit the decision shares")
    conflict = set(rng.sample(ruled, n_conflict))
    near = set(rng.sample(range(n), round(n * config.near_threshold)))
    focus = set(rng.sample(ruled, n_focus))
    f9_loses = set(rng.sample(blocked, n_f9_loses))
    return [
        Cell(d, i in conflict, i in near, i in focus, i in f9_loses)
        for i, d in enumerate(decisions)
    ]


@dataclass(frozen=True)
class Example:
    policy: Policy
    txn: Transaction
    result: Result
    near: bool


def _plant(
    policy: Policy,
    cell: Cell,
    kind: str,
    pair: tuple[Family, Family] | None,
    config: Config,
    rng: random.Random,
) -> list[Rule] | None:
    """The rules to make match for this cell, or None if the policy can't give the cell."""
    planted: list[Rule] = []
    if cell.decision == Action.APPROVE:
        planted.append(rng.choice(rules_of(policy, F9)))
    elif cell.decision != DEFAULT:
        options = [r for r in policy.rules if r.action == cell.decision]
        if not options:
            return None
        planted.append(rng.choice(options))
    if cell.focus:
        families = pair if kind == "combo" else (config.held_out_family,)
        planted += [rng.choice(rules_of(policy, f)) for f in families]
    if cell.f9_loses:
        planted.append(rng.choice(rules_of(policy, F9)))
    if cell.conflict:
        others = [r for r in policy.rules if r not in planted]
        planted += rng.sample(others, min(len(others), rng.randint(1, 2)))
    return list({r.id: r for r in planted}.values())


def _fits(
    cell: Cell,
    result: Result,
    policy: Policy,
    kind: str,
    pair: tuple[Family, Family] | None,
    config: Config,
) -> bool:
    if cell.decision == DEFAULT:
        if result.rule_id != DEFAULT_RULE_ID:
            return False
    elif result.rule_id == DEFAULT_RULE_ID or result.decision != cell.decision:
        return False
    if cell.conflict and len(result.matched_ids) < 2:
        return False
    matched = {r.family for r in policy.rules if r.id in result.matched_ids}
    if cell.focus:
        needed = set(pair) if kind == "combo" else {config.held_out_family}
        if not needed <= matched:
            return False
    return not (cell.f9_loses and F9 not in matched)  # it can't decide: the cell is DENY/ESC


def sample_example(cell: Cell, kind: str, config: Config, rng: random.Random) -> Example:
    """The first (policy, transaction) the engine labels as `cell` asks."""
    for _ in range(MAX_POLICIES):
        pair = rng.choice(config.pairs) if kind == "combo" else None
        spec = policy_spec(config, kind, pair)
        required = list(pair or ())
        if kind == "family":
            required.append(config.held_out_family)
        if (cell.decision == Action.APPROVE or cell.f9_loses) and F9 not in required:
            required.append(F9)
        k = rng.randint(max(spec.k[0], len(required)), spec.k[1])
        policy = sample_policy(spec, k, required, rng)
        numeric = [r for r in policy.rules if any(is_numeric(c) for c in r.when)]
        for _ in range(TXNS_PER_POLICY):
            planted = _plant(policy, cell, kind, pair, config, rng)
            if planted is None or (cell.near and not numeric):
                break
            fields = sample_fields(rng)
            for rule in planted:
                for condition in rule.when:
                    satisfy(condition, fields, rng)
            if cell.near:
                pool = [r for r in planted if r in numeric] or numeric
                rule = rng.choice(pool)
                target = rng.choice([c for c in rule.when if is_numeric(c)])
                for condition in rule.when:
                    if condition is not target:
                        satisfy(condition, fields, rng)
                place_near(target, fields, rng, config.boundary)
            txn = to_transaction(fields)
            result = evaluate(policy, txn)
            if _fits(cell, result, policy, kind, pair, config):
                return Example(policy, txn, result, cell.near)
    raise RuntimeError(f"no example found for {cell} in a {kind} split")


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------


def short_family(family: Family | str) -> str:
    return str(family).split("_", 1)[0]


def example_hash(policy: Policy, txn: Transaction) -> str:
    """Identity of a decision problem: the policy and the transaction's 12 real fields."""
    core = {k: v for k, v in txn.model_dump(mode="json").items() if k not in txn.distractors}
    blob = json.dumps(
        {"policy": [r.model_dump(mode="json") for r in policy.rules], "transaction": core},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def make_record(
    spec: SplitSpec, index: int, example: Example, rng: random.Random
) -> dict[str, Any]:
    policy, txn, result = example.policy, example.txn, example.result
    record: dict[str, Any] = {
        "id": f"{spec.prefix}-{index:06d}",
        "split": spec.name,
        "policy": [r.model_dump(mode="json") for r in policy.rules],
        "transaction": txn.model_dump(mode="json"),
        "prompt": render(policy, txn, rng),
        "gold": {
            "decision": result.decision.value,
            "rule": result.rule_id,
            "matched": list(result.matched_ids),
        },
        "meta": {
            "k": len(policy.rules),
            "n_matched": len(result.matched_ids),
            "families": [short_family(r.family) for r in policy.rules],
            "near_threshold": example.near,
            "n_distractors": len(txn.distractors),
        },
    }
    if spec.name == "train_sft":
        record["completion"] = completion(policy, txn, result)
    return record


def build_split(spec: SplitSpec, config: Config, seed: int, seen: set[str]) -> list[dict[str, Any]]:
    rng = random.Random(f"precedence/{seed}/{spec.name}")
    records = []
    for index, cell in enumerate(plan_cells(spec.size, config, spec.kind, rng)):
        for _ in range(100):
            example = sample_example(cell, spec.kind, config, rng)
            digest = example_hash(example.policy, example.txn)
            if digest not in seen:
                break
        else:
            raise RuntimeError(f"{spec.name}: kept drawing duplicates")
        seen.add(digest)
        distractors = sample_distractors(rng, config.max_distractors)
        txn = Transaction(**example.txn.model_dump(), **distractors)
        with_noise = Example(example.policy, txn, evaluate(example.policy, txn), example.near)
        if with_noise.result != example.result:  # distractors must never change a decision
            raise AssertionError(f"distractors changed the result in {spec.name}")
        records.append(make_record(spec, index, with_noise, rng))
    return records


def build(config: Config, seed: int, log: bool = False) -> dict[str, list[dict[str, Any]]]:
    seen: set[str] = set()
    splits = {}
    for spec in config.splits:
        start = time.perf_counter()
        splits[spec.name] = build_split(spec, config, seed, seen)
        if log:
            elapsed = time.perf_counter() - start
            print(f"{spec.name}: {spec.size} examples in {elapsed:.1f}s", file=sys.stderr)
    return splits


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------


def check(splits: Mapping[str, list[dict[str, Any]]], config: Config) -> None:
    """Re-derive every label and enforce each split's definition. Raises on any problem."""
    problems: list[str] = []
    seen: dict[str, str] = {}
    by_name = {s.name: s for s in config.splits}
    for name, records in splits.items():
        spec = by_name[name]
        k_lo, k_hi = config.k_length if spec.kind == "length" else config.k
        if len(records) != spec.size:
            problems.append(f"{name}: {len(records)} records, expected {spec.size}")
        for record in records:
            rid = record["id"]
            policy = Policy(rules=tuple(Rule(**r) for r in record["policy"]))
            txn = Transaction(**record["transaction"])
            result = evaluate(policy, txn)
            gold = {
                "decision": result.decision.value,
                "rule": result.rule_id,
                "matched": list(result.matched_ids),
            }
            if record["gold"] != gold:
                problems.append(f"{rid}: gold label disagrees with the engine")
            families = Counter(r.family for r in policy.rules)
            present = set(families)
            pairs_present = [p for p in config.pairs if set(p) <= present]
            has_held_family = config.held_out_family in present
            if not k_lo <= len(policy.rules) <= k_hi:
                problems.append(f"{rid}: {len(policy.rules)} rules, outside {k_lo}-{k_hi}")
            if max(families.values()) > config.max_per_family:
                problems.append(f"{rid}: more than {config.max_per_family} rules of a family")
            if spec.kind == "combo":
                if len(pairs_present) != 1 or has_held_family:
                    problems.append(f"{rid}: combo needs exactly one held-out pair and no F8")
            elif spec.kind == "family":
                if pairs_present or not has_held_family:
                    problems.append(f"{rid}: family test needs F8 and no held-out pair")
            elif pairs_present or has_held_family:
                problems.append(f"{rid}: held-out pair or family leaked into {name}")
            digest = example_hash(policy, txn)
            if digest in seen:
                problems.append(f"{rid}: duplicates {seen[digest]}")
            seen[digest] = rid
    if problems:
        shown = "\n  ".join(problems[:20])
        raise ValueError(f"{len(problems)} problems in the built data:\n  {shown}")


# --------------------------------------------------------------------------------------
# Output: JSONL files and DATASET_CARD.md
# --------------------------------------------------------------------------------------


def to_jsonl(records: Iterable[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def _split_rows(splits: Mapping[str, list[dict[str, Any]]], config: Config) -> list[str]:
    by_name = {s.name: s for s in config.splits}
    rows = [
        "| Split | Size | APPROVE | DENY | ESCALATE | DEFAULT | 0 / 1 / 2 / 3+ matched "
        "| Near threshold | Rules (k) | Distractors (mean) | Held-out rules matched "
        "| F9 decides when it matches |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for name, records in splits.items():
        n = len(records)
        decisions = Counter(r["gold"]["decision"] for r in records)
        default = sum(r["gold"]["rule"] == DEFAULT_RULE_ID for r in records)
        matched = Counter(min(r["meta"]["n_matched"], 3) for r in records)
        ks = [r["meta"]["k"] for r in records]
        focus = "-"
        kind = by_name[name].kind
        if kind in ("combo", "family"):
            hits = 0
            for r in records:
                fams = {
                    rule["family"] for rule in r["policy"] if rule["id"] in r["gold"]["matched"]
                }
                if kind == "family":
                    hits += config.held_out_family.value in fams
                else:
                    hits += any({a.value, b.value} <= fams for a, b in config.pairs)
            focus = _pct(hits, n)
        f9_matched = f9_decides = 0
        for r in records:
            fams = {x["family"] for x in r["policy"] if x["id"] in r["gold"]["matched"]}
            if F9.value in fams:
                f9_matched += 1
                winner = next(x for x in r["policy"] if x["id"] == r["gold"]["rule"])
                f9_decides += winner["family"] == F9.value
        rows.append(
            f"| {name} | {n:,} | {_pct(decisions['APPROVE'], n)} | {_pct(decisions['DENY'], n)} "
            f"| {_pct(decisions['ESCALATE'], n)} | {_pct(default, n)} "
            f"| {' / '.join(_pct(matched[i], n) for i in range(4))} "
            f"| {_pct(sum(r['meta']['near_threshold'] for r in records), n)} "
            f"| {min(ks)}-{max(ks)}, mean {statistics.mean(ks):.1f} "
            f"| {statistics.mean(r['meta']['n_distractors'] for r in records):.1f} | {focus} "
            f"| {_pct(f9_decides, f9_matched)} |"
        )
    return rows


def _family_rows(splits: Mapping[str, list[dict[str, Any]]]) -> list[str]:
    families = [short_family(f) for f in Family]
    rows = [
        "| Split | " + " | ".join(families) + " |",
        "| --- |" + " ---: |" * len(families),
    ]
    for name, records in splits.items():
        counts = Counter(f for r in records for f in r["meta"]["families"])
        total = sum(counts.values())
        rows.append(f"| {name} | " + " | ".join(_pct(counts[f], total) for f in families) + " |")
    return rows


def _field_rows(records: list[dict[str, Any]]) -> list[str]:
    rows = ["| Field | Distribution |", "| --- | --- |"]
    txns = [r["transaction"] for r in records]
    for field in Transaction.model_fields:
        values = [t[field] for t in txns]
        if isinstance(values[0], bool):
            summary = f"true {_pct(sum(values), len(values))}"
        elif isinstance(values[0], str):
            counts = Counter(values)
            summary = ", ".join(f"{v} {_pct(c, len(values))}" for v, c in sorted(counts.items()))
        else:
            q = statistics.quantiles(values, n=4)
            summary = (
                f"min {min(values):g}, quartiles {q[0]:g} / {q[1]:g} / {q[2]:g}, "
                f"max {max(values):g}"
            )
        rows.append(f"| `{field}` | {summary} |")
    return rows


def _length_rows(splits: Mapping[str, list[dict[str, Any]]]) -> list[str]:
    rows = [
        "| Split | Prompt chars (mean / max) | Completion chars (mean / max) |",
        "| --- | --- | --- |",
    ]
    for name, records in splits.items():
        prompts = [len(r["prompt"]) for r in records]
        completions = [len(r["completion"]) for r in records if "completion" in r]
        comp = f"{statistics.mean(completions):,.0f} / {max(completions):,}" if completions else "-"
        rows.append(f"| {name} | {statistics.mean(prompts):,.0f} / {max(prompts):,} | {comp} |")
    return rows


def dataset_card(
    splits: Mapping[str, list[dict[str, Any]]],
    config: Config,
    seed: int,
    config_path: str,
    checksums: Mapping[str, str],
) -> str:
    pairs = ", ".join(f"({short_family(a)}, {short_family(b)})" for a, b in config.pairs)
    held = short_family(config.held_out_family)
    lines = [
        "# Dataset card",
        "",
        "Synthetic data for Precedence. Every policy, rule and transaction is generated; no",
        "real data is used. Labels come from the deterministic rules engine.",
        "",
        f"- **Command:** `make data SEED={seed}`",
        f"- **Seed:** {seed}",
        f"- **Config:** `{config_path}`",
        "",
        "## Held-out definitions",
        "",
        "Each test changes exactly one thing compared with training.",
        "",
        "| Split | Rules (k) | Contains F8 | Contains a held-out pair | What is new |",
        "| --- | --- | --- | --- | --- |",
        f"| train_sft, train_grpo, val, test_id | {config.k[0]}-{config.k[1]} | no | no | - |",
        f"| test_ood_combo | {config.k[0]}-{config.k[1]} | no | exactly one | the pairing |",
        f"| test_ood_family | {config.k[0]}-{config.k[1]} | yes | no | family {held} |",
        f"| test_ood_length | {config.k_length[0]}-{config.k_length[1]} | no | no | the length |",
        "",
        f"Held-out pairs: {pairs}. Held-out family: {held}. A policy has at most "
        f"{config.max_per_family} rules of one family, and no two rules with identical "
        "conditions.",
        "",
        "## Per split",
        "",
        'Shares are of examples. DEFAULT is counted inside APPROVE. "Held-out rules matched" '
        "is the share where both families of the held-out pair match (combo) or an F8 rule "
        "matches (family).",
        "",
        *_split_rows(splits, config),
        "",
        "## Family share of rules",
        "",
        *_family_rows(splits),
        "",
        "## Field distributions (train_sft)",
        "",
        *_field_rows(splits["train_sft"]),
        "",
        "## Lengths",
        "",
        *_length_rows(splits),
        "",
        "## Generation settings",
        "",
        f"- Decision targets: {', '.join(f'{d} {s:.0%}' for d, s in config.decisions.items())}"
        f" (DEFAULT {config.default:.0%}); at least {config.min_conflict:.0%} with 2+ matched "
        "rules.",
        f"- Near threshold: {config.near_threshold:.0%} of examples get one numeric field within "
        f"10% of a rule's threshold; {config.boundary:.0%} of those land on the threshold or "
        "one unit away.",
        f"- F9 outranks each other rule with probability {config.f9_outranks:.0%}; among "
        f"examples where an F9 rule matches, at least {config.f9_loses:.0%} have a higher-"
        "priority rule decide.",
        f"- Distractor fields: 0 to {config.max_distractors} per transaction.",
        "",
        "## Checksums (SHA-256)",
        "",
        *[f"- `{name}`: `{digest}`" for name, digest in checksums.items()],
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build every Precedence data split.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", help="output folder (default: out_dir in the config)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    out = Path(args.out) if args.out else config.out_dir
    splits = build(config, args.seed, log=True)
    check(splits, config)

    out.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name, records in splits.items():
        blob = to_jsonl(records)
        (out / f"{name}.jsonl").write_bytes(blob)
        checksums[f"{name}.jsonl"] = hashlib.sha256(blob).hexdigest()
    card = dataset_card(splits, config, args.seed, args.config, checksums)
    (out / "DATASET_CARD.md").write_text(card)
    print(f"wrote {len(splits)} splits and DATASET_CARD.md to {out}/", file=sys.stderr)


if __name__ == "__main__":
    main()
