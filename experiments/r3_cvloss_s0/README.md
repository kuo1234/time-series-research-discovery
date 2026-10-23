# experiments/r3_cvloss_s0 — Issue #3（Round 3 / CvLoss S0）

本實驗檢查 CvLoss 的均勻殘差耦合先驗，是否漏掉了真實、跨時段穩定、而且超出同步與共模的滯後或符號結構。只用 CPU；不訓練神經網路；不設計新 Loss。

- 結果與判讀：`s0_report.md`，狀態為 `S0_NO_ACTIONABLE_DEPENDENCE`。
- 凍結的協定與門檻：`config.json`（commit `7e76f59`，早於所有 S0 計算）。
- 程式：
  - `src/fetch_data.py`：資料與切分核查。
  - `src/s0a_audit.py`：官方 `fcv` 語義審核；執行時依 commit 抓取官方程式，不提交。
  - `src/s0b_residuals.py`：OOF Ridge 殘差診斷。
- 結果檔（`results/`）：
  - `data_checks.json`、`s0a_audit.json`、`s0b_summary.json`、`s0b_pairs_*.csv`、`decision.json`、`run_resources_*.json`；
  - `residuals_*.npz`：float32 殘差，包含訓練段 OOF 與驗證段，維度為 sample × horizon × variable。
- `data/` 與 `cache/` 已設為 git-ignore，資料與第三方程式碼都不入庫。
