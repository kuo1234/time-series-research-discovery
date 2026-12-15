# Stage 11 — Time-Frequency Candidate Exploration

**Status: no positive validation evidence.** Under the frozen same-budget policy, none of the four label-free time-frequency candidates beats P4-ROUTE on the held-out source groups. The preregistered selection was CWT, but its validation event-recall difference is decisively negative. Do not proceed to the proposed CWT-image/frozen-ViT experiment on this evidence.

## Scope and audit

- Evaluated the 586 committed Stage 7 DEV series only: 286 raw-source groups split by the frozen SHA-256 ordering into 143 development groups (295 series) and 143 validation groups (291 series). The split IDs and hashes are in `split_manifest.json`.
- Rebuilt the single-event diagnostic cohort from the DEV manifest and raw SHA-256 grouping: 243 UCR, 161 TSB-SINGLE, 69 duplicate TSB signals removed, 335 deduplicated signals. The 52 series missed by all nine existing methods were excluded from development method selection and used only for post-hoc error analysis.
- `analyze_tf.py` computed the four preregistered feature streams and evaluated them with the frozen 240-point window, 60-point stride, 1%-of-windows budget, and 120-point greedy NMS policy in `PLAN.md`. No score fusion, candidate-pool union, or parameter search was used.
- Recomputed candidate recall from the committed point scores and raw DEV labels. All nine existing methods matched their submitted per-series 1% event-recall results on all 586 series (5,274 method-series checks); the 52 all-method misses were independently confirmed.
- Run was CPU-only, one worker, approximately 95 seconds. No GPU was used. EDB, CONFIRM, external test, and sealed data were not read.

## Frozen development selection

Selection used source-group-macro event-recall difference versus P4-ROUTE on development groups, excluding the 52 diagnostic cases. Highest value wins; exact ties use the frozen feature order. CWT was selected before reading validation metrics.

| Candidate | Development group-macro recall | Difference vs P4-ROUTE |
|---|---:|---:|
| P4-ROUTE | 0.6618 | — |
| CWT | 0.4688 | −0.1930 |
| Multiscale difference | 0.4479 | −0.2139 |
| STFT | 0.4224 | −0.2394 |
| Local energy | 0.3944 | −0.2674 |

The selector is intentionally applied as preregistered even though every development difference is negative; no development result was used to alter the frozen features or policy.

## Held-out validation

Primary view is all 291 validation series (5,759 events). “Added / lost / net” counts events hit by the time-frequency candidate but missed by P4-ROUTE, the reverse, and their difference. Coverage counts distinct covered points summed across series. “Independent event windows” are selected time-frequency windows that have no point overlap with any selected P4-ROUTE window and do overlap a labeled event.

| Method | Group-macro event recall | Δ vs P4-ROUTE | Added / lost / net events | Groups with added events | Normal alerts | Normal covered points | Total covered points | Independent windows / event windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P4-ROUTE | 0.6756 | — | 0 / 0 / 0 | 0 | 1,565 | 379,815 | 515,460 | 0 / 0 |
| CWT (selected) | 0.4323 | −0.2433 | 281 / 547 / −266 | 35 | 2,018 | 505,395 | 591,060 | 1,792 / 223 |
| STFT | 0.4509 | −0.2247 | 272 / 518 / −246 | 37 | 1,985 | 486,110 | 583,380 | 1,811 / 255 |
| Multiscale difference | 0.4424 | −0.2333 | 291 / 416 / −125 | 36 | 1,943 | 479,819 | 586,800 | 1,596 / 179 |
| Local energy | 0.3655 | −0.3101 | 253 / 585 / −332 | 30 | 2,058 | 462,261 | 555,060 | 1,668 / 216 |

For the secondary B0 reference, validation group-macro recall is 0.6153 (micro 0.1478), with 1,641 normal alerts, 376,600 normal covered points, and 504,000 total covered points. P4-ROUTE is higher on group-macro recall (0.6756), with slightly fewer normal alerts but somewhat greater coverage; all four time-frequency candidates are below both P4-ROUTE and B0 on group-macro recall.

For the preregistered primary candidate, CWT, the paired source-group bootstrap (10,000 replicates; seed `20261215`) gives Δ group-macro recall **−0.2433**, 95% CI **[−0.3086, −0.1809]**. Its total coverage is **1.147×** P4-ROUTE. It also has more normal alerts and more normal-point coverage. It meets the “added events in at least three groups” condition, but fails the recall, normal-alert, normal-coverage, and 1.10× total-coverage conditions.

Excluding the 52 diagnostic cases from validation does not change the conclusion: CWT Δ is −0.2635; STFT −0.2389; multiscale difference −0.2580; local energy −0.3328. All are below P4-ROUTE. Multiscale difference has the best micro event recall among the four on all validation events (0.1439), but its group-macro recall remains 0.2333 below P4-ROUTE.

On the full 586-series DEV pool, P4-ROUTE group-macro recall is 0.6554 versus CWT 0.4456, STFT 0.4392, multiscale difference 0.4413, and local energy 0.3766. This pooled result is descriptive; the held-out validation remains the decision basis.

## Post-hoc analysis of the 52 all-method misses

Event lengths range from 1 to 600 points (median 46.5): 29 are under 60 points, 13 are 60–239 points, and 10 are at least 240 points. Under the unchanged same-K policy, counts rescued relative to P4-ROUTE are: **STFT 17, multiscale difference 6, CWT 4, local energy 3**. These are separate, overlapping diagnostic counts and were not used to select features.

Mean within-series event rank percentile across these 52 cases is 0.781 for STFT, 0.559 for multiscale difference, 0.551 for local energy, and 0.488 for CWT (normal-background means are approximately 0.500). The higher STFT event ranks do not translate into a same-budget validation improvement.

For each existing expert, the event-overlapping window’s best pre-NMS rank was also checked against 2K/5K, with greedy NMS rerun at those expanded diagnostic budgets. No method hits any of the 52 at K. Counts below are **pre-NMS / post-NMS hits**; expanded budgets are diagnostics, not deployment-budget results.

| Existing method | 2K | 5K |
|---|---:|---:|
| B0 | 1 / 9 | 16 / 31 |
| P1 | 1 / 9 | 17 / 31 |
| P2 | 0 / 7 | 11 / 31 |
| APP | 0 / 2 | 3 / 9 |
| gate-only | 0 / 10 | 16 / 29 |
| P3-RANK | 0 / 7 | 9 / 27 |
| P3-PATH | 0 / 6 | 12 / 27 |
| P4-SERIES | 1 / 14 | 15 / 29 |
| P4-ROUTE | 0 / 9 | 12 / 34 |

## Decision and artifacts

The preregistered positive-evidence rule is **not met**. Do not start CWT image generation, frozen-ViT evaluation, or GPU work from this result. Any later GPU proposal requires a separate report and authorization.

- `PLAN.md` — frozen settings, split rule, metrics, and decision thresholds.
- `freeze_split.py` — deterministic source-group split manifest generator.
- `split_manifest.json` — fixed development/validation group and series IDs with hashes.
- `analysis.json` — machine-readable aggregate and per-series candidate results, 52-case diagnostics, input checks, and run metadata.
- `analyze_tf.py` — CPU analysis and audit implementation.
- `reconstruct_52.py`, `reconstructed_52.json`, `reconstructed_52.csv` — diagnostic cohort reconstruction.

The analysis JSON records SHA-256 hashes for the frozen plan, split, analysis script, raw-data receipt, submitted evaluation files, and point-score archives.
