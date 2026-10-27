# E-CONFIRM：ViT4TS baseline 修復的一次性確認，附同 split 基線（預先登記）

- 狀態：**PRE-REGISTERED**。本檔與 `e_confirm/` 內所有腳本在任何 confirm 資料下載、渲染或評分之前 commit 並 push。判定規則在讀取任何新結果之前固定，事後不改。
- 授權：owner 於 2026-10-27 對話中表示「都交給你做最好的決定，授權你自由跑任何 gpu and cpu」。依 PR #37 獨立審查的建議，本實驗只確認**單一主張 (A)**，即原論文 baseline 的修復。A4 與 NAB 未讀子集**只用這一次**，不作為調參集。
- 依據：E-ALIGN 探索性結果（Amendment 1 與 post-hoc）、PR #37 審查第 3、4、7、8 點、`VIT4TS_REDESIGN_PROPOSAL.md` R1a／R1b。
- 上游：`ZLHe0/VLM4TS@0be0fc5`，未修改。FIXED arm 與 E-ALIGN 相同，是對 `harmonic_aggregation` 的單一文字替換 `isin(idx+1)` → `isin(idx)`，並 assert 只發生一次。checkpoint SHA-256 為 `f65b63da…706840`。

## 1. 主張與假說

- **主張 (A)**：上游 `harmonic_aggregation` 的 0 基／1 基不一致（D1）是 baseline 缺陷。修正它可以在**未讀的**點異常資料上改善 raw 點級排序。
- 這是 baseline 修正，**不是**新方法，不宣稱新穎性。
- 在 A3 上，FIXED 沒有可調參數，dev 結果為 ΔM1 = +0.050（探索性）。

## 2. 資料（confirm，首次讀取）

| 集合 | 內容 | 來源 | 期望 |
|---|---|---|---|
| `A4` | Yahoo A4Benchmark TS1–100 | 官方 HF `YahooResearch/ydata-labeled-time-series-anomalies-v1_0`，commit `02e73028…`，Phase R B5 事件規則（`changepoint` 不算異常；`e_align_prepare_a4.py`，原樣重用） | 100 條、835 個事件；不符則為 `EC_DATA_MISMATCH`，停止 |
| `NABU` | NAB realAWSCloudwatch、realTraffic、realTweets | Orion 公開 bucket 的逐訊號 CSV；標籤取自 Phase R 已存的 Orion `anomalies.csv` | 17＋7＋10 = 34 條；不符則為 `EC_DATA_MISMATCH` |

- dev 集合（已讀，**只作描述**，不參與判定）：A3（100 條）與 NAB Art＋AdEx（11 條）。ViT 分數重用 E-ALIGN Stage 1 的檔案，不重新 encode。
- 所有原始資料、標籤與逐點分數只存放在 kuo 的 `$RUN/e_confirm`；repo 只提交彙總與逐序列指標。

## 3. 方法（一律凍結，無任何調參）

### ViT4TS arm

三個 arm 與 E-ALIGN Stage 1 完全相同，從同一次 encoder pass 的 token 計算：

- `ORIG`：上游原樣。
- `FIXED`：只做上述單一索引修正。
- `PONLY`：只用 Patch 分支。**只作描述**，因為它是在 A3 上事後看到才挑出的。

渲染沿用上游 `preprocess.py`（w240，step ratio 4）。checkout 為 0be0fc5 加上 Phase R 的 B1、B2、B6 中性 patch，和 Phase R 相同；memory、拼接與時間對齊也都相同。

### 平滑路徑

三條平滑路徑都套用在每個 ViT arm 的 raw 對齊分數上，span = max(1, int(0.01T))：

- `causal`：上游 EWMA。
- `ZP`：雙向 EWMA，即 0.5 ×（正向＋反向）。只適用離線場景，與 E-ALIGN post-hoc 相同。
- `LC`：延遲補償的單側 EWMA。把 causal 輸出提前 L = round((span−1)/2) 點，L 是 EWMA 的平均延遲；最後 L 點以 causal[T−1] 填補。審查第 4 點要求的機制分辨檢查，即是這條路徑。

### 同 split、同評估器的基線

所有基線都在相同序列、相同標籤、相同評估器上，由本實驗自行計算。輸入一律先做逐序列 MinMax（與 TSB-AD `main.py` 相同）。

| 名稱 | 定義 |
|---|---|
| `DIFF` | \|x_t − x_{t−1}\|，第一點補 0 |
| `MP` | TSB-AD 1.5 `run_MatrixProfile`，`Optimal_Uni_algo_HP_dict` 的預設值（periodicity=1） |
| `SubPCA` | TSB-AD `run_Sub_PCA`，periodicity=1，n_components=None |
| `POLY` | TSB-AD `run_POLY`，periodicity=1，power=4 |
| `CHRONOS` | Chronos-Bolt-base（`amazon/chronos-bolt-base`，`chronos-forecasting==2.0.0`，獨立 venv）的一步預測殘差平方，context = 50，前 50 點以第一個分數填補 |

`CHRONOS` 依 TSB-AD 的 Chronos wrapper 規格實作。**已宣告的偏差**：TSB-AD 原 wrapper 透過 AutoGluon 使用 Chronos-base，本實驗改用 chronos-forecasting 直接呼叫 Bolt-base，因為 AutoGluon 不在 kuo 上。TimesFM wrapper 需要 `timesfm`，本次**不執行**。

## 4. 指標

- `M1` = AP（點標籤，raw 分數）；`M2_<path>` = AP（點標籤，平滑後分數）。定義與 E-ALIGN、G1 相同，並重用 sealed `g1_pilot_metrics` helpers。
- `VUS-PR` 使用 TSB-AD 1.5 `generate_curve(labels, score, slidingWindow, 'opt', 250)`，其中 slidingWindow = `find_length_rank(value, rank=1)`。適用於所有方法的 raw 分數，以及 ORIG、FIXED 的三條平滑路徑。
- Orion unweighted F1 用固定 α ∈ {0.1, 0.01, 0.001}（上游 μ+zσ 規則）：
  - raw 方法走上游 causal 路徑。
  - ViT 的 ZP、LC 路徑以 smoothing=False 套在平滑後的序列上。
  - 只作描述。
- 推論：以序列為單位做 paired bootstrap（2,000 次，seed 20261027，95% percentile）。沒有任何標籤點的序列從 AP 與 VUS 中排除，並列出數量。

## 5. 預登記判定

| ID | 估計量（confirm 集合） | 規則 | 標籤 |
|---|---|---|---|
| **P（主要）** | A4 macro ΔM1 = M1(FIXED) − M1(ORIG) | Δ ≥ 0.02 且 CI 下界 > 0 | `REPAIR_CONFIRMED` |
| | | CI 下界 > 0 且 Δ < 0.02 | `REPAIR_SMALL_POSITIVE` |
| | | 其他 | `REPAIR_NOT_CONFIRMED` |
| S1 | NABU（34 條）macro ΔM1(FIXED − ORIG) | CI 下界 > −0.03 | `NAB_NONINFERIOR` |
| | | 其他 | `NAB_HARM_NOT_EXCLUDED` |
| S2 | A4 上 FIXED 的 D_mech = macro(M2_ZP − M2_LC) | CI 全落在 [−0.02, 0.02] | `TIMING_SUFFICIENT` |
| | | CI 下界 > 0 | `NONTIMING_COMPONENT` |
| | | CI 上界 < 0 | `LC_BETTER` |
| | | 其他 | `MECH_INCONCLUSIVE` |
| S3 | A4 與 NABU 各自的 max_baseline macro VUS-PR − FIXED raw macro VUS-PR | 兩者都 > 0.10 | `UTILITY_GAP_LARGE` |
| | | 兩者都 ≤ 0 | `VISION_COMPETITIVE` |
| | | 其他 | `UTILITY_MIXED` |

- S1–S3 不改變 P 的判定。
- S2 的預測（時間補償假說）：`TIMING_SUFFICIENT`，且 M2_LC(FIXED) > M2_causal(FIXED)。
- S3 的 max_baseline 是 5 個基線中事後取最大值，偏向基線；這一點已事先承認。
- S3 只關乎**效用**：結果為 `UTILITY_GAP_LARGE` 時，方法型路線 (B) 以 ViT4TS 為底座的優先序下降，但它不否定機制發現。

## 6. 技術 gate

- Parity：在 kuo 上對 A3 TS2、TS4 重新評分，ORIG 與 Phase R `_agg.npy` 的 max|Δ| 必須 ≤ 1e-4；provenance 檢查 model_utils git blob `1c2468d7…` 與 checkpoint SHA。失敗則為 `EC_TECH_FAIL`（exit 7），不解讀任何指標。
- 預算：confirm 集合的視窗數 ≤ 12,000（單次 encode）。超過則為 `EC_BUDGET_STOP`。
- 任一序列缺分數、或基線分數長度 ≠ T，則為 `EC_TECH_FAIL`。基線若發生例外，記為該方法×序列的 `FAILED`，該方法從 S3 中排除並列出；不因此重跑或改參數。

## 7. 解讀邊界（事先聲明）

- `REPAIR_CONFIRMED` 只表示「修正後的上游 baseline 在未讀點異常資料上的 raw 排序較好」，不表示 ViT4TS 勝過任何基線，也不是新方法。
- 結果無論如何，A4 與 NABU 自此都視為**已讀**。後續任何新方法都需要另一個未讀集合（候選：TSB-AD-U 中與本專案不重疊的子集）。
- 本實驗不測試 R2–R8。

## 8. 執行前的技術冒煙測試（只用 dev 資料；在 commit 本檔之前完成）

- kuo job `5b1fd914`，以 `EC_LIMIT=3` 只跑 A3 與 NABDEV 各 3 條，沒有讀取 A4 或 NABU。
- PARITY 通過：ORIG 對 Phase R 參考值的 max|Δ| = 8.4e-8 與 4.9e-8，provenance 正確。
- 4 個 CPU 基線與 CHRONOS 都沒有失敗；metrics 腳本完整執行。
- Chronos venv（`$RUN/venv_chronos`，system-site）：chronos-forecasting 2.0.0、transformers 4.57.6、torch 2.13.0+cu130。主 venv 不受影響（transformers 5.13.0、open_clip 3.2.0）。
- 冒煙結果只用來除錯，不屬於任何判定。冒煙之後腳本沒有修改；正式執行前以 `SHA256SUMS` 核對。
