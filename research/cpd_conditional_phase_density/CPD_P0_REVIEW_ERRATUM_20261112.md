# CPD P0 — Reviewer Arithmetic and Scope Erratum (2026-11-12)

> **Authoritative correction to `CPD_P0_EVALUATION.md` and PR #64 body**, based on Reviewer comment 6682468522 and the committed `results/cpd_per_scenario_results.csv` confirmation rows. No new experiments, new data, GPU, labels or parameter search. The original report and CSV remain preserved. Reviewer decision: `REPORT_REVISION_REQUIRED / NO_REAL_PHASE1`.

## P0: correct absolute AP and differences (confirmation five seeds)

| Scenario | window-kNN AP | CPD AP | CPD − kNN |
|---|---:|---:|---:|
| pure_phase | 0.2134 | 0.9624 | +0.7490 |
| multimodal_normal | 0.1117 | 0.3726 | +0.2609 |
| phase_drift **and** period_error | 0.9412 | 0.0270 | **−0.9142** |
| phase_independent | 0.0301 | 0.0317 | +0.0016 |
| sparse_correlated | 0.1505 | 0.8588 | +0.7083 |
| reference_contamination | 0.8169 | 0.8050 | −0.0119 |
| point_vs_contextual (combined AP) | 0.1218 | 0.9357 | +0.8139 |

All conflicting absolute values in the prior executive summary, tables and PR body are **superseded** by this table. In particular, the drift claim was wrongly reported as **0.984→0.070**; the correct comparison is **0.9412→0.0270**. The previously reported deltas are mostly consistent, but the absolute baseline table was not.

## P0: false-alarm claim must be withdrawn

The original `FPR_normal` measures the fraction above the 95th percentile **estimated using the test sequence's true-normal labels**. It is mechanically near 5% and is **not** an independently calibrated operational false-alarm rate. AP ranking collapse in the combined drift+period-error condition is observed; claims of demonstrated massive fixed-threshold false alarms are **NOT ASSESSED**.

## P1: isolate the claims to the tested synthetic implementation

- The synthetic `phase_drift` generator simultaneously changes normal trend and estimated period (1.05×), without drift-only and period-error-only controls. The 80/80 adverse parameter cells belong to this **fixed combined generator**, not a universal impossibility theorem.
- **Allowed conclusion:** `SYNTHETIC_DRIFT_PLUS_PERIOD_ERROR_FAILURE` and `P0_NO_GO_FOR_THIS_FIXED_CPD_IMPLEMENTATION`.
- **Disallowed conclusion:** “all phase methods inevitably fail”, or that the same mechanism is the established cause of #62 TELCO/SMD/NABU outcomes. The real-data causal explanation is `REAL_CAUSE_UNVERIFIED`.
- `hard_ppm` and `rand_matched` in the synthetic scorer use a global pool of phase-admissible patches, unlike PR #62's window-minimum-then-k-windows logic; therefore there is **no native PPM parity claim**. Artificial 16-D/statistical features are not frozen CLIP 2D 225-patch tokens.
- R O C O D (ROCOD) is attributed to **Jiongqian Liang and Srinivasan Parthasarathy (CIKM 2016)**, not Song et al. 2007. Its contextual local/global models are related prior art, **not proven mathematically equivalent** to the Von Mises conditional density ratio.
- The uncorrected KDE and CPD arms have different multipliers (0.05λ vs 0.1λ) and clipping, so their difference cannot identify the standalone effect of prior correction.
- The phase prior is estimated over a transductive patch population that includes query and excluded windows; explicitly not the same reference universe as window-kNN.
- Sparse-correlated AP improvement does not prove calibrated small-sample density or sufficient effective independent cycles.
- The point_vs_contextual row is a **combined AP**, and cannot be interpreted as a point-event localization improvement.
- Exploration vs confirmation refers to different random seeds within the same delivered commit, **not** a separate frozen/preregistered external confirmation.

**Disposition:** retain the negative result and its falsifiable scope; no real Phase 1, no broad novelty claim, no immediate rescue via parameter tuning. Original source artifacts remain auditable.
