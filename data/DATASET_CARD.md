# Dataset card

Synthetic data for Precedence. Every policy, rule and transaction is generated; no
real data is used. Labels come from the deterministic rules engine.

- **Command:** `make data SEED=1234`
- **Seed:** 1234
- **Config:** `configs/data.yaml`

## Held-out definitions

Each test changes exactly one thing compared with training.

| Split | Rules (k) | Contains F8 | Contains a held-out pair | What is new |
| --- | --- | --- | --- | --- |
| train_sft, train_grpo, val, test_id | 2-8 | no | no | - |
| test_ood_combo | 2-8 | no | exactly one | the pairing |
| test_ood_family | 2-8 | yes | no | family F8 |
| test_ood_length | 9-12 | no | no | the length |

Held-out pairs: (F2, F9), (F3, F6), (F5, F10). Held-out family: F8. A policy has at most 3 rules of one family, and no two rules with identical conditions.

## Per split

Shares are of examples. DEFAULT is counted inside APPROVE. "Held-out rules matched" is the share where both families of the held-out pair match (combo) or an F8 rule matches (family).

| Split | Size | APPROVE | DENY | ESCALATE | DEFAULT | 0 / 1 / 2 / 3+ matched | Near threshold | Rules (k) | Distractors (mean) | Held-out rules matched | F9 decides when it matches |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| train_sft | 20,000 | 35.0% | 35.0% | 30.0% | 15.0% | 15.0% / 24.9% / 28.0% / 32.2% | 50.0% | 2-8, mean 5.2 | 2.0 | - | 72.6% |
| train_grpo | 8,000 | 35.0% | 35.0% | 30.0% | 15.0% | 15.0% / 25.6% / 27.2% / 32.1% | 50.0% | 2-8, mean 5.2 | 2.0 | - | 72.2% |
| val | 500 | 35.0% | 35.0% | 30.0% | 15.0% | 15.0% / 23.2% / 27.0% / 34.8% | 50.0% | 2-8, mean 5.3 | 2.0 | - | 74.6% |
| test_id | 1,000 | 35.0% | 35.0% | 30.0% | 15.0% | 15.0% / 23.8% / 28.1% / 33.1% | 50.0% | 2-8, mean 5.1 | 2.0 | - | 72.7% |
| test_ood_combo | 1,000 | 35.0% | 35.0% | 30.0% | 15.0% | 15.0% / 11.7% / 22.2% / 51.1% | 50.0% | 2-8, mean 5.3 | 2.1 | 56.7% | 59.5% |
| test_ood_family | 1,000 | 35.0% | 35.0% | 30.0% | 15.0% | 15.0% / 19.0% / 31.0% / 35.0% | 50.0% | 2-8, mean 5.1 | 2.0 | 65.7% | 71.7% |
| test_ood_length | 1,000 | 35.0% | 35.0% | 30.0% | 15.0% | 15.0% / 11.2% / 13.8% / 60.0% | 50.0% | 9-12, mean 10.5 | 2.1 | - | 70.9% |

## Family share of rules

| Split | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train_sft | 11.1% | 10.7% | 10.8% | 11.4% | 11.2% | 10.9% | 11.3% | 0.0% | 11.8% | 10.9% |
| train_grpo | 11.1% | 10.7% | 11.0% | 11.2% | 11.1% | 10.4% | 11.5% | 0.0% | 12.0% | 11.0% |
| val | 10.7% | 10.9% | 10.3% | 10.3% | 11.6% | 11.9% | 11.9% | 0.0% | 11.8% | 10.5% |
| test_id | 11.2% | 10.6% | 10.5% | 11.7% | 11.6% | 11.0% | 11.5% | 0.0% | 11.4% | 10.4% |
| test_ood_combo | 6.7% | 12.4% | 13.4% | 5.9% | 14.5% | 13.5% | 6.2% | 0.0% | 13.1% | 14.3% |
| test_ood_family | 7.5% | 7.0% | 7.7% | 7.1% | 8.2% | 8.0% | 7.6% | 28.8% | 10.1% | 8.1% |
| test_ood_length | 13.0% | 10.0% | 9.7% | 13.4% | 10.7% | 10.1% | 13.3% | 0.0% | 10.0% | 9.7% |

## Field distributions (train_sft)

| Field | Distribution |
| --- | --- |
| `amount_usd` | min 1, quartiles 73.4675 / 690.68 / 4131.47, max 19963.7 |
| `merchant_category` | crypto_exchange 10.2%, electronics 9.9%, fuel 9.7%, gaming 10.1%, gift_cards 9.9%, grocery 10.0%, jewelry 10.2%, pharmacy 10.0%, restaurants 9.8%, travel 10.2% |
| `channel` | in_store 43.9%, online 47.2%, phone 8.9% |
| `region` | REGION_A 53.0%, REGION_B 9.4%, REGION_C 9.3%, REGION_D 9.4%, REGION_E 9.3%, REGION_F 9.5% |
| `ip_distance_km` | min 0, quartiles 46 / 159 / 707.75, max 9998 |
| `account_age_days` | min 0, quartiles 7 / 65 / 617.75, max 3648 |
| `txn_count_24h` | min 0, quartiles 2 / 4 / 7, max 30 |
| `amount_24h_usd` | min 0, quartiles 457.26 / 5686.05 / 16897.2, max 50000 |
| `device_new` | true 29.9% |
| `prior_disputes_90d` | min 0, quartiles 0 / 0 / 1, max 5 |
| `customer_tier` | plus 14.6%, premium 34.1%, standard 51.3% |
| `hour_of_day` | min 0, quartiles 5 / 12 / 17, max 23 |

## Lengths

| Split | Prompt chars (mean / max) | Completion chars (mean / max) |
| --- | --- | --- |
| train_sft | 1,112 / 1,510 | 493 / 992 |
| train_grpo | 1,108 / 1,519 | - |
| val | 1,117 / 1,501 | - |
| test_id | 1,105 / 1,488 | - |
| test_ood_combo | 1,139 / 1,486 | - |
| test_ood_family | 1,160 / 1,580 | - |
| test_ood_length | 1,571 / 1,839 | - |

## Generation settings

- Decision targets: APPROVE 35%, DENY 35%, ESCALATE 30% (DEFAULT 15%); at least 30% with 2+ matched rules.
- Near threshold: 50% of examples get one numeric field within 10% of a rule's threshold; 25% of those land on the threshold or one unit away.
- F9 outranks each other rule with probability 75%; among examples where an F9 rule matches, at least 25% have a higher-priority rule decide.
- Distractor fields: 0 to 4 per transaction.

## Checksums (SHA-256)

- `train_sft.jsonl`: `d9bb170ed2ad541f3aaf9ef3b60f5462774bdf589d637defb7b428b9045eac36`
- `train_grpo.jsonl`: `45a51d5fa645837ce9caea7dac9a2ee9e67372ec9baf582abce1a8979d778424`
- `val.jsonl`: `289c6fc904879404f4ca6c9161623229d641aa57606ad43c09d6e02a2e411a0b`
- `test_id.jsonl`: `9e97845eb308d218d3d67ac5757fadf15035a752060648cb2943476a429c88f2`
- `test_ood_combo.jsonl`: `7e9bb3b727e744632d65301b08938566a9986eb7f0d1750396871b4d11013e00`
- `test_ood_family.jsonl`: `44e38c9e341c2c516a0eb4f7c070e3a1e11aba2c56a296d3e8e571ab61473072`
- `test_ood_length.jsonl`: `f5b871f24f1d0f80eddc6b12ae381cbc52b3f35c95013d846a4d4282ba218c5c`
