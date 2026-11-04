# E-LAYER Stage B — evidence appendix (Reviewer review 5756080754 §4; CPU only, from committed files; verdict unchanged)

Source: `resultsB/elayer_B_per_series.csv` (commit `1bc1a6c`). No label, download, encode or GPU access.
The sealed verdict **`STAGE_B_HARM`** is unchanged. This appendix is a POSTHOC sensitivity analysis and not a
re-test.

## Data provenance and label semantics
- 44 labelled series: SMD 40 channels from 23 machines (17 machines contribute 2 channels), NAB realKnownCause 2,
  TSB-AD-U Stock 2.
- **SMD labels are a proxy.** OmniAnomaly's `interpretation_label` says which of the 38 dimensions *contributed* to a
  machine-level anomaly event. It differs from `test_label`, which gives machine-wide event ground truth. Here each
  channel's label is the union of the interpretation segments that name it. This is an exploratory univariate
  adaptation and **not equivalent to the standard SMD multivariate benchmark ground truth**.
- **Inclusion was not label-blind.** B0 v3 pre-filtered SMD channels by label *presence* (≥ 1 labelled point). Only
  the subsequent order was label-free (sha256 of the name). No series was chosen by B6 performance.
- Amendment status: the run is an **owner-authorised amended unread-source evaluation**. A2 added SMD after B0 v1/v2
  were data-insufficient, and it was sealed before download, rendering and scoring.

## Machine-level dependence (POSTHOC sensitivity)
The sealed bootstrap treated the 44 series as independent, which ignores correlation between channels of one
machine. Here each SMD machine is one cluster and each of the 4 other series is a singleton, giving 27 clusters
(10,000 resamples, seed 20261103).

| Weighting | Mean B6 − A0 | 95 % cluster-bootstrap CI |
|---|---|---|
| channel-weighted (same estimand as sealed) | −0.0501 | [−0.0890, −0.0132] |
| cluster-equal (each machine/series weight 1) | −0.0507 | [−0.0950, −0.0118] |

B6 is better than A0 on 5 of the 23 SMD machines. Source means: SMD −0.0518 (n 40), NAB-KC −0.0507 (n 2), Stock
−0.0154 (n 2). The direction is negative in each source, but the n = 2 groups are not individually significant.
Per-machine table: `elayer_B_smd_machine_summary.csv`; numbers: `elayer_B_cluster_sensitivity.json`.

## Scope reminders
- The SMD data here is the test split, scored transductively (memory from the same series).
- A0 0.435 vs DIFF 0.199 / MP 0.124 shows dataset-dependent ranking for this extraction and these
  wrappers/hyperparameters. It is not a general superiority or efficiency claim.
