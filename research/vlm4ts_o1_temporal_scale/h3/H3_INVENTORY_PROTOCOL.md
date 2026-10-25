# H3 existing-artifact feasibility inventory

Status: SEALED_BEFORE_RUN, 2026-10-25. Authority: owner requested investigation and tests on kuo in this chat. This inventory does not authorize a method pilot.

Run exactly one bounded inventory on kuo using the existing private `vlm4ts_phase_r` run. No encoder construction/forward, training, synthetic data, downloads, labels, new anomaly scores or performance metrics. No A4 or new NAB. Output only artifact metadata and window geometry; private arrays stay on kuo. Stop on missing/malformed required input. Preserve errors; no automatic rerun.

Scope: the five P0 A3 caches (TS2/4/5/13/23), existing coarse score and fine score paths, and the previously used 20 A3 + Art6 + AdEx5 availability manifest. Read only these known paths; no broad data search.

Checks:
1. Inventory exact files, byte sizes and cache SHA-256; CPU-map cache tensor shapes/dtypes. A3 P0 expects 237 windows, large/mid/patch keys. Check coarse/fine score finite values and dimensionality; no label file is read.
2. Use upstream score alignment and the sealed FC candidate/memory rules unchanged (K10, m12, seed20261024) on saved coarse scores. Compute candidate/memory overlap and maximum number of pairwise nonoverlapping windows in candidate-excluded and candidate+memory-excluded pools. These are geometric counts, not effective independent sample sizes or proof of normality.
3. Report rank resolution 1/(N+1) only as a hypothetical N-calibration-unit resolution. Distinguish memory construction units from held-out calibration units. Do not turn columns/patches into independent units.

Gate: artifact PASS only confirms availability and geometry. No claim about null validity, stationarity, contamination, false alarms, novelty or quality. A 1% empirical tail requires at least 99 independent calibration units before multiple testing. If current geometry cannot supply that, mark direct per-series window-rank H3 calibration at 1% structurally unsupported; alternatives require a separately specified protocol. Runtime cap 180 seconds; CPU threads <=4; added encodes=0.

Execution/result and SHA will be recorded separately after this file exists. No rerun of S1/S2 or method parameter search.
