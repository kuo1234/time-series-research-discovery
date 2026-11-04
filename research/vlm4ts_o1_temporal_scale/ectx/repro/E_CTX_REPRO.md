# E-CTX-0 repro supplement (Reviewer review 5754763953 §4) — CPU only, 0 encodes

- kuo job `96adc312`: `ectx_repro.py` imports the **sealed** `ectx_analyze.py` (SHA-256 checked against
  `run/SHA256SUMS` @ `f8ee9fe`) and replays it on the retained raw files `$RUN/ectx0_v1/{gen,score}`.
  No sealed artefact or committed result was modified.
- **`REPRODUCED_EXACT`**: E1 0.042116 [0.040720, 0.043566], E2 −0.000998 [−0.002127, +0.000145] and Ḡ are
  identical to `results/ectx_result.json` (max |Δ| = 0.0).
- `ectx_per_series_summary.csv` gives, for each of the 28 series: background, seed, G, E1, E2, τ (A0, p99),
  valid CFs, analysable k, median FG admissible near/far patches per CF.
- `repro_check.json` adds per-background means, leave-one-background-out (LOBO) and post-hoc fused-score checks.
  - E1 is > 0 and ≥ 0.10·G in **28/28** series. Per-background E1 means run from 0.028 (AR) to 0.049 (P30). LOBO E1
    stays in 0.041–0.044.
  - Per-background E2 means run from −0.0066 to +0.0032.
- POSTHOC / NOT_CONFIRMED (does not change E1/E2): baseline-subtracted fused time-score shift (Δt = t_CF − t_clean).

  | Type | argmax(Δt) in edited column | median Δt(d≥4)/Δt(d=0) |
  |---|---|---|
  | SPIKE | 0.355 | 0.63 |
  | LEVEL | 0.376 | 0.50 |
  | NOISE | 0.581 | 0.38 |
  | PHASE | 0.455 | 0.29 |
  | BENIGN | 0.265 | 0.13 |

  Even after baseline subtraction, a one-column edit raises the fused time score far from the edit by 29–63 % of
  the local rise for the anomaly types. This is single-window and not stitched, so it is not point-level
  localisation against ground truth.
- Row-origin attribution of the 0.25 row-quantile: **NOT_AVAILABLE_FROM_SAVED**. Only 1-D time scores were saved;
  re-encoding is not authorised.
- Wording correction requested by the Reviewer: the "CPU preflight" job `ef85031d` also ran a **4-image GPU
  smoke** (shapes only). It is a preflight GPU smoke, not counted in the 2,878 main forwards.

---

## 勘誤 E-a（2026-11-04，附加；原文未改）

上方「融合時間分數遠場上升為局部的 29–63%」與「0.25 row-quantile 的 row 來源」都是指本研究的下四分位數單窗讀出，不是上游 ViT4TS 的列讀出（每欄最高 60 個 row 的平均）。`REPRODUCED_EXACT` 與逐序列 CSV 不變。見 `research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。
