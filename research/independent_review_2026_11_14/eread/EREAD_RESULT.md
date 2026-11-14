# E-READ result — where local anomaly information is lost in ViT4TS

Date: 2026-11-14. Protocol `EREAD_PROTOCOL.md` (seal `bea3e36`), Amendment 1 (`2818d48`), freeze (`53ff7f3`), one-time
HOLD (`f69c9fa`), post-hoc addenda A (`bf306ec`) and B (`484c0b3`). All data previously exposed → exploratory; the HOLD
half is an internal hold-out, not a source-disjoint confirmation.

## 1. Run record

492 series / 24,057 windows, one hooked forward each; 10 token variants × 2 memories × 8 readouts + ORIG = 161 vectors per
series; 1,752.6 s on GB10, peak CUDA 5.22 GB. Gates: GA 0.0, GB 0.0, GC 2.4e-6, GD 5.6e-17, GE (every series) FIXED 4.8e-6,
OEWK 3.7e-8, ORIG 4.8e-6. Evaluator parity: DIFF exact on DEV and HOLD; recomputed arms within the amended benchmark-mean
tolerance (Amendment 1). DEV 245 and HOLD 243 labelled series.

## 2. Pre-registered verdicts (HOLD, VUS-PR, paired Δ vs incumbent `FINAL|OEWK|LMP|TOP25|MEAN`, 95 % CI)

| Arm | TARGET (A3+A4, n=100) | GUARD (9 benchmarks, n=143) | ALL11 | Verdict |
|---|---|---|---|---|
| `CAND_LOCAL` = `B6\|OEWK\|P\|TOP25\|MEAN` | **+0.1602 [0.136, 0.186]** | −0.0659 [−0.092, −0.040] | −0.0247 [−0.047, −0.003] | `LOCAL_GO_SCOPED` (also +0.170 vs FIXED, +0.220 vs ORIG, CIs > 0) |
| `DUAL_MAX` (robust-z max of local view and incumbent) | **+0.0949 [0.079, 0.114]** | −0.0096 [−0.018, −0.002] | **+0.0094 [0.002, 0.017]** | `DUAL_GO_EXPLORATORY` (all three gates) |

Absolute HOLD VUS-PR: ORIG 0.3125 / 0.4392 / 0.4161 (TARGET / GUARD / ALL11); FIXED 0.3630 / 0.4616 / 0.4437; incumbent
0.3726 / 0.5292 / 0.5008; CAND_LOCAL 0.5329 / 0.4634 / 0.4760; DUAL_MAX 0.4675 / 0.5196 / 0.5102; DIFF 0.8031 / 0.2489 /
0.3496; CHRONOS 0.8148 / 0.3384 / 0.4250.

Mechanism attribution (one-factor reversions of CAND_LOCAL, HOLD TARGET): feature B6→FINAL +0.0906 [0.067, 0.116];
scale P→LMP +0.0913 [0.071, 0.116]. Both factors are necessary and roughly additive.

Limits that travel with these verdicts:

* Point AP (secondary): CAND_LOCAL TARGET +0.0313 [0.020, 0.043], GUARD −0.0689; DUAL_MAX TARGET +0.0178 [0.010, 0.027],
  GUARD −0.0127 [−0.023, −0.003], ALL11 −0.0072 [−0.015, +0.001]. The two-view arm gains on the range-tolerant metric only.
* The local view closes 37.2 % of the incumbent→DIFF gap on HOLD TARGET (30.6 % on DEV); DIFF and CHRONOS stay far ahead.
* DUAL_MAX loses a little on GUARD (CI excludes 0): SMAP −0.022, NAB_Tweets −0.030, MSL −0.038 (n.s.).
* The fusion rule is the one already used in DX-2 of the previous round; it is not new in this repository (Addendum A).

## 3. Hypothesis ledger (HOLD; DEV in `EREAD_FREEZE.md` agrees in sign everywhere)

Δ VUS-PR vs incumbent for single changes (TARGET / GUARD):

| Change | TARGET | GUARD |
|---|---|---|
| Row max instead of top-25 % mean | −0.005 [−0.016, +0.005] | −0.002 [−0.013, +0.010] |
| Overlap min instead of mean | +0.004 [−0.010, +0.018] | −0.052 [−0.068, −0.038] |
| Patch scale only (drop L/M pooling) | +0.070 [0.054, 0.089] | −0.023 [−0.040, −0.007] |
| Penultimate layer | −0.001 [−0.011, +0.011] | −0.010 [−0.017, −0.002] |
| Identity attention, last block | −0.012 [−0.023, −0.000] | −0.001 [−0.010, +0.010] |
| Identity attention, last 3 blocks | −0.028 [−0.040, −0.014] | −0.004 [−0.017, +0.010] |
| Block 9 | +0.005 [−0.007, +0.017] | −0.005 [−0.013, +0.005] |
| Block 6 | +0.069 [0.052, 0.086] | −0.052 [−0.076, −0.028] |
| Block 3 | +0.053 [0.025, 0.079] | −0.161 [−0.205, −0.116] |
| No attention in any block (ID12) | +0.079 [0.053, 0.107] | −0.155 [−0.197, −0.114] |

* **H-READOUT (row / stitch operators): not supported.** Only the scale pooling matters.
* **H-LASTMIX: refuted.** Removing the last blocks' spatial mixing does not help; it slightly hurts on TARGET.
* **H-DEPTH: supported, non-monotone.** Block 6 is the useful depth; shallower or attention-free tokens collapse on GUARD.
* **H-RENDER: remains dominant.** 63 % of the gap to DIFF is untouched by any token/readout choice at 1 px per point.
* The incumbent is rank 1 of 160 grid arms on ALL11 in **both** halves (DEV 0.5504, HOLD 0.5008): no single-view change
  beats the current method overall.
* E-LAYER's LN confound is small: B6 − B6RAW (M0, production readout) TARGET +0.0105 [0.005, 0.016], GUARD −0.0006. Under
  E-LAYER's own contract (B6RAW, M0, LMP) the negative result reproduces (HOLD GUARD −0.057 [−0.082, −0.034], TARGET
  +0.010 n.s.); the same tokens with OEWK and patch scale give TARGET +0.160. The E-LAYER NO-GO was specific to
  memory rule × scale pooling, not to "shallow tokens".

![HOLD ledger](figures/eread_hold_ledger.png)

## 4. Post-hoc positioning (Addenda A and B; descriptive, not pre-registered)

HOLD, Δ vs incumbent (VUS-PR; point AP in parentheses), second view fused with the incumbent:

| Second view | TARGET | GUARD | ALL11 |
|---|---|---|---|
| Mid-layer view, z-max (pre-registered DUAL_MAX) | +0.095 (+0.018) | −0.010 (−0.013) | +0.009 (−0.007) |
| 4 px/pt view of DX-2, z-mean (`ZMEAN_T60_PONLY`) | +0.173 (+0.103) | −0.020 (+0.017) | +0.015 (**+0.033 [0.020, 0.046]**) |
| Both local views, z-mean | +0.189 (+0.100) | −0.024 (+0.012) | +0.015 (+0.028) |
| First difference (DIFF), z-mean | +0.386 (+0.372) | −0.128 (−0.131) | −0.034 (−0.039) |
| CHRONOS, z-mean | +0.450 (+0.406) | −0.156 (−0.115) | −0.046 (−0.020) |

* The trivial numeric hybrid wins TARGET by a wide margin and loses ALL11: it is a router problem, not a free gain.
* The dense-render second view is stronger than the mid-layer view, most clearly on point AP, in both halves
  (dense − depth, AP ALL11: HOLD +0.042 [0.029, 0.055], DEV +0.046 [0.033, 0.058]).
* The two local views are largely redundant: adding the mid-layer view to the dense view changes ALL11 by −0.0006
  (HOLD) / −0.0002 (DEV) VUS-PR and −0.005 / −0.006 AP; TARGET VUS-PR +0.016 [0.007, 0.025] / +0.020 [0.010, 0.030].
* Caveat: `ZMEAN_T60_PONLY` was the best of eight DX-2 variants computed with labels visible in the previous round. On HOLD
  the four T60 variants span ALL11 VUS-PR −0.000 to +0.015 and AP −0.006 to +0.033.

## 5. Files

`results/run/` gates, timings, score manifest · `results/dev/`, `results/hold/` per-series CSVs, tables, statistics ·
`results/addendum_A/`, `results/addendum_B/` post-hoc controls · `figures/eread_hold_ledger.png` ·
scripts `eread_score.py`, `eread_metrics.py` (amended), `eread_stats.py`, `addA_stats.py`, `addB_metrics.py`,
`addB_stats.py`. Score vectors (963 MB) and per-scale maps (550 MB) stay on kuo under `~/eread_20261114/run1/`.
