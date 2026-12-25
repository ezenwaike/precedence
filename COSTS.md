# GPU costs

Budget cap: $300. Billing alert set at $200. Log every session.

| Date | Provider | GPU | Hours | Rate ($/h) | Cost ($) | Running total ($) | What ran |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-20 | RunPod | 1× A100 SXM 80GB | 5.13 | 2.19 | 11.24 | 11.24 | Val baselines, 0.5B smoke run, GRPO & SFT (2 seeds each), checkpoint selection (4.5 h of jobs) |
| 2026-12-22 | RunPod | 1× A100 SXM 80GB | 1.22 | 2.19 | 2.66 | 13.90 | Final eval: 24 test-split runs, comparison tables, figures (0.8 h of jobs) |

Dates are UTC, as billed. Hours are billed cost ÷ rate, so they include pod setup and idle time,
not just the jobs.

Storage: a 100 GB network volume, billed separately. $1.53 from 2026-12-20 to 2026-12-25.

Total to 2026-12-25: $15.43 ($13.90 GPU + $1.53 storage).
