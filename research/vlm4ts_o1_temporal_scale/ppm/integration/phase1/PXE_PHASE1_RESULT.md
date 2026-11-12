# PXE Phase I result: `PHASE_I_STOP_NO_UNIQUE_INTEGRATION_GAIN`

> **2026-11-12 REVIEW CORRECTION (authoritative):** [PXE_PHASE1_REVIEW_ADDENDUM_20261112.md](PXE_PHASE1_REVIEW_ADDENDUM_20261112.md) supersedes the incorrect amendment chronology and the ELB_SMD mixed-estimand CI. The sealed run/results below are historical and unchanged. Do not read the original SMD mean and machine-cluster CI as a matched pair.


- **Run.** kuo job 6a246496, using `phase1_replay.py` as amended (amendments 1–2; hash in `SHA256SUMS_PHASE1_AMENDMENT_2`).
  - Pre-registration commit: 0b3c1a8. Amendments: 09d4deb and e38c6e5. Both are execution fixes made before any contrast was computed.
  - Compute: 0 encodes, CPU only.
- **Authorisation.** Owner-authorised, not Reviewer-authorised (disclosed deviation).
- **Evidence status.** Labels are re-used, so all numbers here are **exploratory, label-exposed** evidence.
- **Gates.**
  - Parity: replayed kNN and PPM VUS match the committed per-series CSVs, max |Δ| = 5.0e-6. Pass.
  - On every non-phase-valid series, PPM = RAND = kNN. Pass.
  - n = 300 (288 Stage A + 12 TELCO); 258 of these are phase-valid.
- **Outputs.** `phase1_result.json` and `phase1_per_series.csv`. These contain VUS values only: no raw data, labels or scores.

## Stop rules: four fire (any one suffices)
- **(i)** PXE − kNN = −0.012 [−0.049, +0.027] in the sparse pool with TELCO (n = 40). The pool without TELCO is +0.006 (n = 28).
- **(iii)** PXE − kNN is below −0.02 in three groups:
  - NABU −0.067 [−0.124, −0.014];
  - ELB_SMD −0.047 [−0.102, −0.023];
  - TELCO −0.052 [−0.111, −0.006].
- **(ii)** did not fire: NEG_CARD is below kNN everywhere.

## Paired VUS-PR contrasts, phase-valid series (cluster bootstrap 95 % CI)
| set | n | PXE−kNN | H2′−kNN | PXE−PPM | FUSE−kNN | RANKAVG−kNN | NEG_CARD−kNN |
|---|---|---|---|---|---|---|---|
| A3 | 100 | +0.024 [+0.015, +0.034] | +0.042 [+0.028, +0.056] | −0.000 | +0.016 [+0.010, +0.021] | +0.017 | −0.020 |
| A4 | 100 | +0.029 [+0.007, +0.053] | +0.038 [+0.013, +0.064] | +0.003 | +0.017 [+0.008, +0.030] | +0.015 | −0.036 |
| NABDEV | 10 | +0.014 [−0.093, +0.136] | +0.002 | −0.034 | +0.038 [−0.013, +0.103] | +0.028 | −0.141 |
| NABU | 15 | **−0.067** [−0.124, −0.014] | −0.113 | −0.022 | −0.012 [−0.020, −0.005] | −0.011 | −0.138 |
| ELB_SMD | 21 | **−0.047** [−0.102, −0.023] | −0.044 | −0.041 | −0.001 [−0.018, +0.013] | +0.000 | −0.061 |
| TELCO | 12 | **−0.052** [−0.111, −0.006] | −0.053 | −0.036 | +0.006 [−0.011, +0.020] | +0.004 | −0.108 |
| sparse ≤ 3 cycles/window | 40 | −0.012 [−0.049, +0.027] | −0.038 | +0.004 | +0.006 | +0.006 | −0.140 |
| dense > 3 cycles/window | 218 | +0.015 [+0.002, +0.029] | +0.029 | −0.009 | +0.015 | +0.014 | −0.028 |
| all phase-valid | 258 | +0.011 [−0.001, +0.024] | +0.019 | −0.006 | +0.014 [+0.009, +0.020] | +0.013 | −0.045 |

## Interpretation
1. **The synthetic result does not transfer.** On synthetic contextual data PXE − kNN was +0.181. On real data PXE behaves like a noisier copy of PPM:
   - PXE − PPM is within ±0.04 in every group;
   - per-series PXE−kNN against PPM−kNN gives Spearman ρ = +0.53 (n = 258);
   - PXE−kNN is not related to admissible fraction (ρ = +0.07, p = 0.25).

   A score-level subtraction of **one** RAND draw does not remove PPM's restriction cost. RAND inflates *different* candidates than the phase mask, so the inflation does not cancel point by point, and the z-scored difference adds noise. This is threat C2, now observed rather than hypothesised.
2. **H2′ is worse where it matters.** It is the best arm on Yahoo, but its gains follow PPM's sign (ρ = +0.84 with PPM−kNN), and it loses −0.113 on NABU. Both difference-channel operators fail for the same reason: they do not neutralise the restriction cost on real data.
3. **Both controls behave as designed.** NEG_CARD and NEG_WINPHASE are below kNN in every group. Cardinality alone and window-level phase alone are harmful, which is consistent with the decomposition.
4. **Secondary observation (pre-registered arm, no decision rule attached; hypothesis-generating only).**
   - Plain z-fusion FUSE = rz(kNN) + rz(PPM) is the one combination that never falls below kNN − 0.02 in any group. Its worst group is NABU at −0.012.
   - It gains +0.016 and +0.017 on Yahoo and +0.014 pooled (RANKAVG is equivalent).
   - The gain is small, it is plain score averaging (prior art: ROCOD-style local and global ensembles), and it is measured on read labels.
   - The two groups where the gain is non-trivial are the families where PPM alone already wins (Yahoo).

## Decision
- **The integration line is stopped by its own pre-registered rule.**
  - Phase II (exact patch-level hypergeometric null) and Phase III (fresh source) are **not run**.
  - Recommendation: **H0, pure window-kNN (APk3_ovl)** as the method.
  - PPM is reported as a conditional/negative result, together with the phase-gain / restriction-cost decomposition and this Phase I falsification.
- **The one untested route** is the exact patch-level null, which would remove C2 by construction. Running it now would be a post-stop rescue; it should only happen with Reviewer re-authorisation and a fresh source for confirmation.
- **FUSE as a candidate for a separate fresh-source non-inferiority test.** If anything is carried forward, it is the FUSE observation. That would be a separate, newly pre-registered non-inferiority claim on a fresh source.
  - The 720 reserved SMD channels are **not** spent on it: the expected effect there is about 0 (ELB_SMD FUSE − kNN = −0.001), and the claim's novelty is low.
