# experiments/r2_duet_g0 — Issue #1 (R2-1 / G0)

只做 CPU、不訓練的機制診斷：在 CausalRivers Bavaria（MixBench-TS 子集）上，比較 DUET-style 未訓練振幅 proxy、Welch MSC、lagged cross-correlation 與隨機分數對實體直接邊的排序能力。

- 結果與判讀：`g0_report.md`（狀態 `G0_NO_COMPELLING_SIGNAL`）
- 凍結的協定與判準：`config.json`（commit 39038c9，早於結果）
- 程式：`src/fetch_data.py` → `src/test_measures.py` → `src/run_g0.py`；`src/posthoc_averaging.py` 為事後探索，不參與判定
- 資料不入庫（`data/` 已 git-ignore），hash 記錄在 `results/data_manifest.json`
