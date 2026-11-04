# E-LAYER Stage B — amendment A2: new external data (owner-authorised 2026-11-03)

The owner said "授權你先下在新的資料做完再進行review", authorising new external data and completion of Stage B before
review. This is an owner decision, not a Reviewer PASS. A2 is written and pushed **before** download, rendering,
scoring or any metric.

## Source
SMD (Server Machine Dataset), `NetManAIOps/OmniAnomaly` @ `7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4`.
- Series: the `ServerMachineDataset/test/<machine>.txt` split, 28 machines × 38 channels, each channel used as a
  univariate series. The index is used as the timestamp.
- Labels are channel-level: the union of `interpretation_label` segments (`start-end:ch,...`, 1-based channels,
  inclusive) that list the channel. Segments with an empty channel list are ignored.
- This project has never read SMD channels outside TSB-AD-U. TSB-AD-U's SMD files are part of the read universe, so
  any overlap is caught by the content test.

## Selection (fixed in `elayer_b0_audit_v3.py`, SHA-256 in `SHA256SUMS_B0v3`)
1. Pre-filter: the channel is non-constant on test and has ≥ 1 labelled point. Label presence is the only label
   information used, as in v1/v2.
2. Label-free order: ascending `sha256("<machine>_ch<j>")`.
3. Walk that order and apply the unchanged content test (exact + affine 8-grams vs the read universe, threshold 0.3,
   candidate-candidate dedup). Accept at most **2 eligible channels per machine** and **40 eligible SMD channels** in
   total. Later candidates are `NOT_SELECTED_QUOTA` and are not tested.
4. The B0 v2 eligible series (NAB ×4, Stock ×2) stay in the set, in the same order and with the same rules.

## Unchanged
- Primary contrast ΔVUS(B6 − A0) over all eligible labelled series, with the paired bootstrap and the
  `STAGE_B_CONFIRMED / HARM / INCONCLUSIVE` labels.
- The ≥ 10 labelled-series rule.
- Sealed scorer `elayer_b_score.py` and metrics `elayer_b_metrics.py` (`SHA256SUMS_B`, commit `6567792`).

## Changed
- **Forward cap for Stage B: 3,000 → 25,000.** SMD test channels have about 470 windows each. Stage A ran 3,000
  forwards in 39 s, so 25,000 stays far below the scorer's sealed 1,800 s wall cap.
- Per-source results (NAB, Stock, SMD) are reported descriptively next to the pooled primary contrast.
- Anomaly-free readout (descriptive): score peakedness p99/median of the aligned score, as implemented in the sealed
  metrics. This replaces the pre-registered "points above the series-wise 99th percentile", which is about 1 % by
  construction.
