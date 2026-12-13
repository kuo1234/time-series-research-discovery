# S4_CALIB artifact map

- `preregistration.md` — operating-point estimands, methods, point mappings, exclusions and bootstrap plan.
- `S4_CALIB_REPORT.md` — final Traditional Chinese report and registered-method decision; `report_zh-TW.md` mirrors its content.
- `calibrate_scores.py` — remote-only DEV-A calibration runner; cache-only and never calls the encoder.
- `audit_test_coverage.py` — deterministic audit of test points/events without a non-overlapping train reference; no scoring or encoding.
- `bootstrap_calibration.py` — remote-only group-macro summaries and paired 10,000-resample bootstrap.
- `run_pilot_remote.sh` — CPU/nice runner for the cache-eligible pilot on `kuo`.
- `run_remote.sh` — CPU/nice runner for `~/core2612/S4_CALIB/code/` on `kuo`.
- `run_coverage_audit_remote.sh` — CPU-only post-hoc support audit for the completed first pass.
- `repair_cache_misses.py` / `run_repair_remote.sh` — preserve first-pass outputs, rerun only the initially cache-missing series after the shared-cache fill, merge them, retain first-pass diagnostics, then refresh final coverage and bootstrap summaries.
- `e20_list.csv` — DEV-A manifest copied from S4_MAIN; no DEV-B entries.
- `dependencies/` — read-only S4_MAIN helper snapshots. `dependencies/lab.py` changes only the ledger agent label to `S4_CALIB`.
- `results/` — pilot and final merged per-series rows, eligibility/cache audit, score-window support audit, run metadata, grouped summaries and bootstrap CIs; `results/first_pass/` preserves the pre-repair full outputs and summaries.

The larger cache, per-view score grids and tokens remain on `kuo`; this artifact contains only scripts and compact tabular outputs. No model forward is permitted by `calibrate_scores.py`: it checks for the exact token cache key, skips misses, and records the skipped series.

After the full run, `results/` contains `full_per_series.csv`, `full_eligibility_audit.csv`, `full_score_coverage_*.csv`, and run metadata; `results/summary/` contains the common complete-case calibration ranking and paired method bootstrap, per-arm/per-stratum FAR tables, event-recall and false-episode summaries with group bootstrap CIs, PCW−RAW recall contrasts, cache/method coverage, conformal resolution diagnostics, and `bootstrap_run.json`.
