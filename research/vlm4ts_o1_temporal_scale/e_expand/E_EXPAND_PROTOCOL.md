# E-EXPAND：原論文 cohort 補齊（P）＋ TSB-AD-U 外部擴充（X）（預先登記）

- 狀態：**PRE-REGISTERED**。本檔與 `e_expand/` 內所有腳本在下載任何 P／X 資料之前 commit 並 push，判定規則事後不改。
- 授權：owner 於 2026-10-28 回覆「都核准」，涵蓋 `baseline_audit/BASELINE_AUDIT_AND_DATA_EXPANSION.md` §4 的選項 1（P＋X；Z 保持未讀）。
- 依據：上述文件 §3（審查 6447988661 的任務）。
- 一次性：以 claim file `$RUN/e_expand.claim` 防止重跑。若在**評分前**發生技術失敗（下載、格式、渲染），先以 amendment 說明並 push，才能重跑。

## 1. 要回答的問題

- **R1（重現，P）**：釋出程式碼 0be0fc5 的 ORIG，是否在論文的 A1、A2、MSL、SMAP 上重現 Table 1 的 ViT4TS（0.614、0.892、0.543、0.726）？
  - 以 repo 計數 F1-max 判定，|Δ| ≤ 0.005 為 `REPRODUCED`；屬描述性判定。
- **R2（基線缺口，P）**：在論文自己的指標下，簡單與非視覺基線相對 ViT4TS 的位置（描述性）。
- **Q1（主要，X）**：是否存在一個**事先定義**的事件長度分層，使 ViT4TS FIXED 的 macro VUS-PR **逐一**高於**每一個**非視覺基線？
- **Q2（次要，X）**：在非視覺融合 N 之上加入 ViT4TS（V），是否帶來增量？只有 Q1 成立時才作為正式宣稱，否則只作描述。

## 2. 資料

| 集合 | 內容 | 來源 | 檢查 |
|---|---|---|---|
| P | Yahoo A1（67）、A2（100） | 官方 HF，pinned commit `02e73028…`；事件 = 異常旗標的連續區段 | 序列數不符 → `EX_DATA_MISMATCH`。事件數與點數對照論文 Table 4（A1 178／94,866，A2 200／142,100），不符只記為 flag |
| P | NASA MSL（27）、SMAP（53） | Orion 逐訊號 CSV（只有 `timestamp,value` 目標通道；論文使用 Orion）；標籤取自 Phase R 已存的 Orion anomalies.csv | 對照 Table 4（MSL 36／132,046，SMAP 67／562,800），不符只記為 flag |
| X | TSB-AD-U Eva 中 12 個 X 族、188 條序列 | thedatum.org `TSB-AD-U.zip`（記錄 SHA-256），file list `TSB-AD-U-Eva.csv`@`303dffb`（已隨腳本 commit） | 只解壓 X 成員，**Z 族的檔案從不開啟**。dropna 與 TSB-AD 相同。T < 480 排除。X 的 w240 窗口總數若超過 150,000，依長度由長到短剔除（只看長度，在計算任何標籤統計之前） |

- 分層（序列層級，只用標籤長度，事先固定）：
  - POINT：所有事件長度 ≤ 2；
  - SHORT：所有事件在 3–32；
  - LONG：所有事件 > 32；
  - MIXED：其他。
  - Q1 只檢驗 ALL，以及 n ≥ 10 條序列且 ≥ 2 個族的分層。

## 3. 方法（全部凍結）

- **視覺（Stage 1，w240）**：ORIG、FIXED、PONLY 用與 E-CONFIRM 相同的 harness（`ex_score.py`）；渲染用上游 `preprocess.py`，checkout 為新的 0be0fc5 加上 B1、B2、B6 patch。
  - FIXED_ZP（雙向 EWMA）只作描述。
- **非視覺**：輸入為逐序列 MinMax（與 TSB-AD 相同）；ARIMA 依 Orion 使用 [−1, 1]。

| 名稱 | 定義 |
|---|---|
| DIFF | \|x_t − x_{t−1}\| |
| ROLLMAD | \|x − 置中滾動中位數(w)\|，w = max(8, find_length) |
| STL | \|STL(period=find_length, robust).resid\|；週期無效時改用 \|線性去趨勢\| |
| MP、POLY、SubPCA、IForest | TSB-AD 1.5，`Optimal_Uni_algo_HP_dict` |
| ARIMA | 依 Orion `arima.json` 的結構：滾動窗口 250、AR(1) 加線性趨勢 `t`、一步預測。**以逐窗口的閉式條件最小平方近似 statsmodels MLE**（已宣告），單元測試誤差 < 1e-9 |
| CHRONOS | Chronos-Bolt-base 一步預測殘差平方，context 50（與 E-CONFIRM 相同） |
| TIMESFM | TimesFM-2.5-200M（timesfm 3.0.2，獨立 venv）一步預測殘差平方，context 96。**已宣告的偏差**：TSB-AD 使用 TimesFM 1.0 |

- TSFM 每個模型、每個群組的 wall 上限為 6 h。未跑完的序列記為 NOT_RUN，該模型在該群組退出 Q1，並列出。
- 融合（逐序列 rank 正規化到 [0, 1] 後取 max）：
  - N = max(r_CHRONOS, r_POLY)；
  - V = max(r_CHRONOS, r_POLY, r_FIXED)。
- 例外處理：任一基線在某序列發生例外，記為 FAILED；該基線若在某分層不完整，就不納入該分層的 Q1，並列出。

## 4. 指標

- AP（點標籤）。
- VUS-PR：TSB-AD `generate_curve('opt', 250)`，窗口為 find_length_rank。
- 論文式 F1-max（上游 causal EWMA ＋ α ∈ {0.1, 0.01, 0.001}；逐資料集加總計數），repo、附錄、Orion 三種計數並列。
- 推論單位為序列。X 用**族層級的 cluster bootstrap**（2,000 次，seed 20261028）；單側 p = (1 + #{bootstrap 平均 ≤ 0}) / (B + 1)。

## 5. 預登記判定

| ID | 規則 | 標籤 |
|---|---|---|
| **Q1** | 對每個受檢分層 S 與每個完整的非視覺基線 b，計算 d = VUS(FIXED) − VUS(b)；所有 (S, b) 一起做 Holm 校正（FWER 0.05）。某個 S 若對**所有** b 都拒絕虛無假設且 macro d > 0，即為通過 | 有任一 S 通過 → `Q1_VISION_SPECIFIC_FOUND: <S>`；否則 `Q1_NONE` |
| Q2 | d = VUS(V) − VUS(N)，計算於 X 全體 | macro > 0 且 CI 下界 > 0 → `Q2_VISION_INCREMENT`；CI 上界 < 0 → `Q2_VISION_HURTS`；其他 → `Q2_NO_INCREMENT`。Q1 為 NONE 時加註「只作描述」 |
| R1 | 每個 P 資料集上 ORIG repo F1-max 與 Table 1 的差 | \|Δ\| ≤ 0.005 → `REPRODUCED`；否則 `NOT_REPRODUCED`（描述性） |

### 事先承認的解讀

- `Q1_NONE` 代表在這些 X 資料、這些分層、這組基線下，沒有找到 Stage 1 凍結視覺特徵勝過所有非視覺方法的區域。後續研究問題應轉為「視覺特徵是否帶來增量資訊」；這**不是**對所有可能設定的否定。
- Q1 要求勝過所有 10 個基線，條件嚴格；這是刻意的設計，因為審查要求「勝過所有強的古典對照」。
- X 自此視為已讀；Z（85 條）仍未讀。

## 6. 技術 gate

- PARITY（A3 TS2、TS4 對 Phase R 的 max\|Δ\| ≤ 1e-4）與 provenance（model_utils blob、checkpoint SHA）都必須通過；失敗則為 `EX_TECH_FAIL`（exit 7）。
- 窗口總數 ≤ 170,000（P 約 14,700，加上 X ≤ 150,000）。
- 原始資料與逐點分數只存放在 kuo 的 `$RUN/e_expand`；repo 只提交彙總、逐序列指標與 manifest（只含 SHA）。

## 7. 冒煙測試（只用 dev 資料）

- 冒煙測試只用 A3 的 3 條序列（`EX_GROUPS=DEV`，`EX_LIMIT=3`），結果寫在 §8；冒煙之後如有修改腳本，會記錄在 §8。

## 8. 冒煙測試結果（只用 dev 資料；在 commit 本檔之前完成）

- kuo job `2cef176c`：只跑 A3 的 3 條序列，**沒有下載或讀取任何 P／X 資料**。
- 結果：
  - 8 個 CPU 基線都沒有失敗；
  - CHRONOS、TIMESFM 正常（TimesFM 每條 1,680 點的序列約 2.5 s，約 670 點/s）；
  - PARITY 通過，provenance 正確；
  - metrics 完整執行，ViT 值與 E-CONFIRM 相同（TS1 的 ORIG VUS-PR 為 0.378）。
- 冒煙前另做了 ARIMA 閉式解的單元測試：與逐窗口 lstsq 相比，最大誤差為 2.6e-15；在 T = 400,000 的 index 399,000 處為 5.7e-10。
- venv：`venv_timesfm` 是 system-site，timesfm 3.0.2、torch 2.13.0、transformers 5.13.0；`venv_chronos` 同 E-CONFIRM。
- 冒煙之後腳本沒有修改，以 `SHA256SUMS` 核對。
