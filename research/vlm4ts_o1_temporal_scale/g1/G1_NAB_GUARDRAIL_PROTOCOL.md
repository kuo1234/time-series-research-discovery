# G1 NAB 描述性 guardrail 協定：已封存，等待 owner 授權

**狀態：`G1N_SEALED_AWAITING_OWNER`（2026-10-24）。** 依據 Reviewer 對 G1 confirm 的最終驗收（6385145648）：A3 的 `G1_CONFIRM_PASS` 成立，下一步先做有界的 NAB 描述性 guardrail。本檔與 [run_g1_nab.sh](run_g1_nab.sh)、[g1_nab_metrics.py](g1_nab_metrics.py) 在任何 forward 之前封存。本檔**不授權**下載或 GPU 執行，也不授權 G2。PR #21 維持 Draft。

## 1. 要回答的問題

在 Yahoo 點異常上很有利的 w28，換到**長事件**的情境（NAB Art、AdEx）時，會不會反而降低 raw AUPRC？答案會直接影響「動態選窗」是否有必要，也能提前找出必須避免的傷害。

## 2. 範圍與設定（與 A3 confirm 完全一致）

- **資料**：artificialWithAnomaly 6 條、realAdExchange 5 條，共 11 條，用 Phase R 的同一份資料。
  - 執行前核對 11 條 CSV 與 `anomalies.csv` 的 SHA-256，必須等於 Phase R manifest。
  - 事件數：Art 每條 1 個，共 6 個；AdEx 依序為 1、2、3、1、4 個，共 11 個。
- **臂 A**：w = 240，重用 Phase R 的分數。
- **臂 B**：w = 28、stride 7，拉伸到全寬 240 px。preprocess 與 evaluation 都明確傳入 `--window_size 28 --window_step_ratio 4`。
- **沿用**：程式碼為 `0be0fc5` 加 B1/B2/B6，B3 從各自的模組目錄啟動；兩臂各用全新的 checkout 並跑 Phase R preflight；checkpoint SHA 為 `f65b63da…`；backend 為 kuo GB10，同一個 venv。
- **parity**：這些序列長度（1538、1624、1643、4032）都已包含在 [座標 parity 預檢](results_parity/g1_mapping_parity.csv) 裡。B 為 PASS，只代表抽樣探針通過；A 維持 `ARM_PARITY_FAIL`。
- **不跑**：G1-C、G2、VLM、訓練。

## 3. 指標（與 A3 相同）

- **主要**：M1 = 全長的 raw point-level AUPRC。
- **並列報告**：M1mask（共同 mask，只由 T 決定：保留 t < min(covA−2, covB)）、M2 與 M2mask（EWMA）。
- **固定 α**：α ∈ {0.1, 0.01, 0.001} 的 pooled TP/FP/FN/precision/recall/F1，**repo 計數與 Orion unweighted 都報**（長事件會被拆段，兩者會不同，見 E1）；另報每個真實事件被幾段偵測覆蓋。
- **成本**：每臂的窗口數與編碼數。
- **統計**：每個資料集報逐序列值與 macro，另附序列層級 bootstrap CI（2,000 次，seed 20261024）。這個 CI **只作描述**：只有 6／5 條序列，不做顯著性或新穎性推論。

## 4. 事先固定的 guardrail

- **`G1N_GUARDRAIL_FAIL`**：任一資料集的 macro ΔM1(B−A) < −0.02。代表**不得宣稱固定改用短窗普遍適用**；A3 的 `G1_CONFIRM_PASS` 不受影響。
- **`G1N_GUARDRAIL_OK`**：兩個資料集都 ≥ −0.02。
- **`G1N_TECH_FAIL`**：任一條缺分數、B 的上游 global JSON 與重算計數不一致（逐資料集檢查）、輸入或設定檢查失敗、超出預算，或 A 的決定性抽查失敗。
- **無論結果如何，都不直接進入 G2 的 GPU 執行。**

## 5. 資源上限（依真實窗口數設定）

- **B**：Art 6 × 573 = 3,438 窗，AdEx 229 + 229 + 216 + 216 + 231 = 1,121 窗，共 4,559 窗 × 2 = **9,118 次編碼**。
- **A 決定性抽查**：`art_daily_flatmiddle`（64 窗）與 `exchange-2_cpc_results`（24 窗），× 2 = **176 次**。
- **合計 9,294 次。上限 10,000 次、1 小時**（以先前的速度估計約 13 分鐘）。B 前處理後先做預算防護。
- 若 A 全部重跑會超過上限，所以 **A 抽查失敗時直接判 `G1N_TECH_FAIL`，不做 fallback 重跑**。

## 6. 之後才會用到的方向（G2，本檔不申請）

- Reviewer 指出：w28 約為 9.48 倍成本。若只做 per-series「全短窗或全長窗」二選一，又要把影像編碼預算壓在 ≤ 2 倍以內，理論上允許跑短窗的序列比例不超過約 11.8%（假設 selector 成本為零）。
- 因此 G2 應優先研究 **training-free、label-free 的局部 coarse-to-fine 選窗或局部升解析度**，而不是全資料集全面縮窗。
- 比較對象：ACF、AutoPeriod、SuSS 等 heuristic，固定 28，固定 240，以及相同編碼預算的隨機策略。
- G2 的設計要另外預先註冊。
