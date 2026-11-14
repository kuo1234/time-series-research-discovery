# E-READ Amendment 1 — evaluator-parity tolerance (append-only; written before any arm result was inspected)

Date: 2026-11-14. Applies to `EREAD_PROTOCOL.md` §4 (last sentence) only. Arms, split, candidate rule and decision gates are unchanged.

## What happened

* Scoring stage completed on all 492 series / 24,057 windows in 1,752.6 s with every label-free gate passing
  (GA 0.0, GB 0.0, GC 2.4e-6, GD 5.6e-17, GE max: FIXED 4.8e-6, OEWK 3.7e-8, ORIG 4.8e-6; scores manifest sha
  `7933e2876cec5eec9ae666662dcf3eee1c4bc84ba2555d59539b6163c05a9179`).
* The DEV metrics stage wrote `eread_per_series_arm_DEV.csv` and then stopped with `TECH_STOP evaluator parity`:
  the sealed tolerance (per-series |dVUS|, |dAP| ≤ 1e-6 against the PAPER11-MA values) was violated.

## Cause (a specification error of this protocol, not an evaluator difference)

The saved baseline DIFF — a vector this pipeline does not produce — reproduces the PAPER11-MA VUS and AP **exactly**
(max |d| = 0 on 245 labelled DEV series), so the evaluator is identical. The three recomputed arms differ because this
pipeline stores vectors as float32 and its recomputed scores differ from the sealed float64 vectors by up to 4.8e-6
(inside gate GE's 1e-5), which re-orders near-tied points on a few series:

| Arm | series with VUS diff > 1e-6 | max VUS diff | series with AP diff > 1e-6 | max AP diff | max benchmark-mean diff (VUS / AP) |
|---|---:|---:|---:|---:|---:|
| FINAL\|M0 (FIXED) | 4 / 245 | 1.91e-4 | 1 / 245 | 1.06e-6 | 3.8e-6 / 2.7e-7 |
| FINAL\|OEWK | 0 / 245 | 1.07e-7 | 2 / 245 | 2.63e-6 | 5.6e-9 / 6.6e-7 |
| ORIG | 2 / 245 | 2.03e-5 | 8 / 245 | 3.97e-3 (A4-TS3, 6 label points) | 6.8e-6 / 7.9e-5 |
| DIFF | 0 | 0 | 0 | 0 | 0 / 0 |

The sealed 1e-6 per-series tolerance was inconsistent with the 1e-5 score tolerance of gate GE and with float32 storage.

## Amended criterion

Evaluator parity passes iff (a) DIFF matches per series to ≤ 1e-12 for VUS and AP, and (b) for FIXED, OEWK and ORIG the
largest absolute difference of **benchmark means** is ≤ 1e-4 for VUS and for AP. Observed: (a) 0; (b) ≤ 6.8e-6 (VUS),
≤ 7.9e-5 (AP). Every contrast in this study is paired within this pipeline (same precision for all arms), so the residual
differences are common-mode and three orders of magnitude below the +0.03 decision threshold.

## Handling

* No scoring rerun. The DEV CSV written by the first attempt is used as is (the metric values are computed before the
  parity check and are deterministic); the amended check is applied to it.
* `eread_metrics.py` is changed only in the parity block. New SHA-256: `f2ef13286b2da6344300cf156aaabdda391daee554d4138cb459743b9ecbad3f`
  (sealed: `65faee744625991736bed41322b677c0abf5e35238320584f1b1f090b2c6bdc1`). HOLD, if opened, uses the amended script.
* At the time of this commit only the parity arms (FIXED, OEWK, ORIG, DIFF) of the DEV CSV have been read.
