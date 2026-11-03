# E-LAYER Stage B — amendment A1 (before rendering, before any metric; labels not inspected)

**B0 v1 outcome (recorded, unchanged):** kuo job `fc62adf0`, `b0v1_audit.json`: 12 candidates, of which 7 are
DUP_READ, 1 is NO_VARIATION and 4 are ELIGIBLE. Only 2 of the eligible series have a labelled anomaly, so the
outcome is **`STAGE_B_DATA_INSUFFICIENT`**.
- 5 of the 7 NAB realKnownCause series are content duplicates of read series (exact/affine 8-gram overlap ≥ 0.995).
  They are already in the TSB-AD-U evaluation set read by E-EXPAND.
- No TSB-AD-U candidate remained, because the sealed v1 script excluded `TSB-AD-U-Eva-Full.csv` as well as Eva and
  Tuning. The pre-registration text (§3) names only Eva-file and Tuning exclusion plus the content check.

**Amendment A1:** B0 v2 (`elayer_b0_audit_v2.py`) restores the pre-registered name-list rule: exclude TSB-AD-U Eva and
Tuning files. All other parts are unchanged: the read universe, the exact + affine 8-gram content test (threshold
0.3), candidate-candidate dedup and the ≥ 10 labelled-series rule.
- Disclosure: this amendment is made *because* v1 was insufficient. Before amending, only the per-series presence of
  a labelled point and the window counts were seen. No score, VUS value or label position was inspected.
- Files on Eva-Full but not on Eva were benchmark-evaluated by the TSB-AD authors, not read by this project. The
  content check guards against hidden duplicates of read series.

If B0 v2 still yields fewer than 10 eligible labelled series, Stage B stops as `STAGE_B_DATA_INSUFFICIENT`, and no
further source is added without an owner decision.
