# PXE Phase I — Reviewer Addendum (2026-11-12; append-only correction)

> **Scope:** documentation + read-only arithmetic from the committed `phase1_per_series.csv`; 0 new model/GPU/encode, 0 label read, no changes to sealed scripts, previous runs, or result CSV. Supersedes conflicting phrases in `PXE_PHASE1_RESULT.md` and PR #62 body. Reviewer feedback: PR #62 comment 6676960068.

## R1 — Correct amendment chronology

1. Pre-registration `0b3c1a8` preceded execution.
2. Amendment 1 `09d4deb` followed the first failed setup, **before** any contrast was computed.
3. Partial job `21055684` computed and archived contrasts for **288 Stage A series**, before Amendment 2. Preserve `run_21055684_noTELCO/phase1_result.json` and `phase1_per_series.csv`.
4. Amendment 2 `e38c6e5` restored the originally declared 12 TELCO jobs accidentally commented out in the command/job-list assembly. **It occurred after partial contrasts had been computed** and must not be called a pre-comparison amendment.
5. The final 300-series output (288 Stage A + 12 TELCO; 258 phase-valid) was then generated; its corresponding output remains unchanged. This was owner-authorised rather than Reviewer-preapproved, with label reuse, so **all results are exploratory**.

The old sentence “Both are execution fixes made before any contrast was computed” is **incorrect** and superseded here.

## R2 — ELB_SMD matched estimand and CI

Original `phase1_replay.py::boot` reports the **channel-equal** sample mean, but bootstraps **machine-equal** cluster means. These are different estimands; the originally displayed “−0.047 [−0.102, −0.023]” must NOT be quoted as one matched point-estimate/CI pair.

Using only committed rows with `group=ELB_SMD, phase_valid=True`, `delta=VUS|PXE - VUS|kNN`:

- 21 channels across **16 machine clusters**.
- **Channel-equal:** mean = **−0.0473033**; channel-level independent-bootstrap CI **NOT ASSESSED**. Do not append the machine-bootstrap CI to this mean.
- **Machine-equal:** compute each machine's mean delta, then average 16 machine means = **−0.0590966**.
- **Machine-cluster bootstrap for that SAME estimand:** resample 16 machine means with replacement (100,000 draws, xorshift32 seed 20261107). Percentile 95% CI = **[−0.1020241, −0.0237500]**. This is a docs-only new arithmetic check with a different RNG from the original NumPy run; not a sealed prospective estimate.
- Both point estimates are below −0.02, so the pre-existing Phase I STOP decision is unchanged. This is not a newly independent confirmation.

## Interpretation and claims correction

- The sparse-pool delta has a CI containing zero; no confirmed sparse-pool harm claim.
- `(PPM-kNN)=(PPM-RAND)+(RAND-kNN)` in VUS differences is telescoping arithmetic, **not** an identified causal decomposition; one RAND draw, nonlinear ranking metric, and reference-cardinality confounding persist.
- PXE/H2′ NO-GO is for the **specific tested score-level formulas** on already-read data, not all phase/context integration or an exact patch-level hypergeometric null (not run).
- `240/P` describes nominal cycles per window, not true per-query admissible reference coverage. Source/family and periodicity are confounded.
- The ordinary FUSE arm is exploratory baseline evidence only; no new model approval or method claim.

**Archival decision:** `PHASE_I_STOP_ACCEPTED_WITH_DOCUMENTATION_CORRECTIONS / PURE_KNN_RETAIN / NO_NEW_PXE_EXPERIMENT`. Keep the sealed preregistration, both amendments, partial run, full run and negative result intact.
