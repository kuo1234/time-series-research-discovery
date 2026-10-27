# G1 confirm 協定（A3 確認集 80 條）：已封存，等待 owner 授權

**狀態：`G1_CONFIRM_SEALED_AWAITING_OWNER`（2026-10-24）。** 依據是 Reviewer 對 pilot 的驗收（6384470478）：pilot 的 `G1P_PROCEED_REQUEST` 通過，但只限篩選階段。本檔與 [run_g1_confirm.sh](run_g1_confirm.sh)、[g1_confirm_metrics.py](g1_confirm_metrics.py) 在**任何 confirm inference 之前**封存。這份文件**不授權**執行，要等 owner 另行授權。PR #21 維持 Draft，G2 仍未授權。

## 1. 集合（先驗證，再執行）

- **確認集**：A3Benchmark-TS1..100 扣掉封存的 20 條 pilot，共 **80 條**。腳本在載入時會驗證：恰好 80 條、不重複、與 pilot 不相交、聯集為 1..100。
  - 名單：TS 1, 3, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 30, 32, 33, 34, 35, 36, 37, 38, 40, 41, 43, 44, 45, 46, 48, 49, 51, 52, 54, 55, 56, 57, 58, 60, 62, 64, 65, 67, 68, 69, 70, 72, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100。
- **pilot 的 20 條完全不參與** confirm 的 CI 計算或判定。
- NAB guardrail（Art、AdEx）**不在**本次範圍。要等 80 條的結果出來後，另外決定是否以描述性指標執行；它不屬於 A3 的判定，也不得拖延 A3 的主判定。

## 2. 設定與輸入（沿用 Phase R 與 pilot v2，不做任何更動）

- **程式碼**：上游 `0be0fc5`，套 B1/B2/B6 修補，B3 從各自的模組目錄啟動。兩臂各用一個全新的 checkout，各自先通過 Phase R 的 preflight。
- **checkpoint**：SHA-256 必須等於 `f65b63da…706840`，否則判 TECH_FAIL。
- **資料指紋**：80 條序列的 CSV 與 `anomalies.csv`，其 SHA-256 必須等於 Phase R `data_manifest.json` 的紀錄；兩臂的輸入以 `diff -rq` 確認完全相同。
- **結果目錄**：`g1_confirm` 目錄必須不存在，也就是全新的 run；checkout 內的 `results` 必須為空。
- **臂 A**：w = 240、stride 60。重用 Phase R 的分數，條件是同一個環境、同一個 backend，且 parity 維持 `ARM_PARITY_FAIL` 並照實記錄。
  - **決定性檢查**：重跑確認集的前兩條 TS1、TS3（100 次編碼），條件為 max|Δscore| ≤ 1e-4 且三個 α 的 TP/FP/FN 完全相同。
  - **不通過時**，A 改為 80 條全部重跑（+4,000 次編碼）。
- **臂 B**：w = 28、stride 7、全寬拉伸。preprocess 與 evaluation 都明確傳入 `--window_size 28 --window_step_ratio 4`，vision_inference 傳入 `--window_step_ratio 4`。

## 3. 主要判定（事先固定）

- **主指標 M1**：全長的 point-level raw AUPRC，逐序列計算，取 80 條的 macro 平均。ΔM1ᵢ = M1_B,ᵢ − M1_A,ᵢ。
- **95% CI**：序列層級 paired bootstrap，2,000 次，`numpy.default_rng(20261024)`，對 macro ΔM1 取第 2.5／97.5 百分位。
- **判定**：
  - **`G1_CONFIRM_PASS`**：macro ΔM1 ≥ 0.05 **且** CI 下界 > 0。
  - **`G1_RANKING_INCONCLUSIVE`**：未達 PASS、CI 包含 0，且 pooled repo F1-max 為 B > A。
  - **`G1_NO_SIGNAL`**：其他情況，包括 CI 下界 > 0 但 macro ΔM1 < 0.05。
  - **`G1_TECH_FAIL`**：任何一條缺分數、A 的決定性檢查在全部重跑後仍失敗、超出預算、輸入或設定檢查失敗，或 B 的上游 global JSON 與重算計數不一致。
- **固定報告**（都不改判定）：
  - M1mask（共同 mask）、M2（EWMA）、M2mask，各自用同一套 bootstrap 算 CI；
  - 逐序列 AUPRC；
  - 每個 α 的 pooled TP/FP/FN、precision、recall、F1（repo 計數與 Orion unweighted）；
  - 各臂的實際窗口數與影像編碼數，以及 B/A 比。
  - **M2 較弱時不得事後更改主判定。**

## 4. 成本與上限

- **預估**：B 為 80 × 237 × 2 = 37,920 次編碼，加上決定性檢查 100 次。以 pilot 的速度估計約 52 分鐘。
- **上限**：43,000 次編碼，其中 4,000 次預留給 A 的 fallback；B 前處理後先做預算防護（編碼數 ≤ 39,000，否則停止）。牆鐘上限 2 小時。0 VLM、0 訓練。
- **backend**：kuo GB10，同一個 venv。

## 5. 主張的界線（Reviewer 6384470478）

- 即使 PASS，也只能說「**w28 整體設定**在 A3 確認集的排序指標高於 w240」。窗長、視覺拉伸、patch 統計、memory 參照分布與窗口數是一起變動的，**不能歸因於像素解析度這個單一因素**。
- **成本代價**：B 每條序列 237 窗，A 只有 25 窗，影像編碼約 **9.48 倍**。PASS 只支持品質增益，不支持效率或可部署性的主張。
- **G2 方向**：與便宜的 label-free 選窗方法（ACF 等）以及相同預算的 baseline 比較；優先研究不需要全面跑 w28 的選尺度方法。
- 固定 α 的 F1 改善要和 FP 的代價一起報告。pilot α = 0.1 時 TP 99 → 172、FP 25 → 157，增益偏向 recall。
