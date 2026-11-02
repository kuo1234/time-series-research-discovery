# 原論文 baseline 稽核、既有結果對帳與資料擴充協定（2026-10-28）

- 任務來源：PR #37 comment 6447988661（資料擴充與 baseline 稽核）與 6447506342（E-CONFIRM 複審）。
- 範圍：只做文件與既有結果的唯讀計算。沒有 GPU，沒有新資料，也沒有讀取任何新標籤；封存的結果檔不動。
- 唯一的新計算：kuo job `5c3bc74f`，CPU，用 `ec_paper_f1.py` 從**已存**的 E-ALIGN／E-CONFIRM 分數重算論文式 F1。
  - 執行前後對 `$RUN/e_confirm/out` 全目錄做 SHA 比對，結果相同（`ARCHIVE_UNCHANGED`）。
  - 腳本 SHA-256 為 `a1c4b3f1…f610`。執行時是平面放置，與 `ec_sets.py`、`g1_pilot_metrics.py` 放在同一目錄。
- 措辭：只陳述可核對的事實，不推測作者意圖。

## 0. 對兩則審查的判斷（同意／不同意）

| 審查點 | 判斷 | 說明／處置 |
|---|---|---|
| 複審 1：主要判定「依規則確認」，CI 下界 0.011 < 0.02 | 同意 | 措辭改為「依預登記規則為正效應」，不宣稱母體 Δ ≥ 0.02（E_CONFIRM_RESULT 勘誤 C1） |
| 複審 1：NABU 非劣只針對 FIXED vs ORIG、margin −0.03 | 同意 | 勘誤 C1 |
| 複審 3：Chronos 是自製的 Bolt 一步預測 | 同意 | 下文一律寫「Chronos-Bolt 殘差（自實作）」，不寫成 TSB-AD 重現 |
| 複審 4：LC 不是精確的相位校正 | 同意 | EWMA 的群延遲隨頻率而變，(span−1)/2 只是脈衝響應的重心。改述為「在此 LC 控制下，單靠時間補償不足」（勘誤 C2） |
| 複審 5：CI 含 0 ≠ 打平 | 同意 | 改為「未證明 FIXED 劣於 POLY；優劣未定」（勘誤 C3） |
| 複審 6：R6 不是唯一路線，互補性未測 | 同意 | 我在上一輪對 owner 的說明中已列出「原始值＋POLY」對照與資料集層級的限制，但 RESULT 文件寫得太強（勘誤 C4） |
| 複審 7：A4／NABU 不能再用於選模 | 同意 | 見 §3 |
| 複審 8：PR 描述過時且自相矛盾 | 同意，做法調整 | 改寫為一段精簡的現況；舊文移入摺疊的「過時（歷史紀錄）」區塊，不刪除，以符合專案慣例 |
| 任務：原論文判定為 `SIMPLE_BASELINE_COVERAGE_GAP`，而非 `NO_CLASSICAL_BASELINES` | 同意，已核實 | §1.2 |
| 任務：論文指標是「unweighted contextual event F1-max」 | **部分不同意** | 論文附錄的 TP 公式、程式碼的計數、Orion 的 unweighted 計數是**三種不同規則**。Table 1 只能用程式碼的 pair-counting 重現（§1.3、§2）。「contextual event F1」這個說法掩蓋了這個差異 |
| 任務：依形態（point／level shift／pattern）分層 | **部分不同意** | TSB-AD-U 沒有逐事件的形態標註。可以可靠預先定義的只有**事件長度**分層；形態類型只在合成族（TODS）有，而它依雜湊落在保留集 Z（§3.2） |

## 1. 原論文對照帳

### 1.1 版本

| 版本 | 來源 | SHA-256 | Table 1 |
|---|---|---|---|
| arXiv v1 | arxiv.org/pdf/2506.06836v1（19 頁） | `787a1735…6140` | 沒有 TimesFM2 列；其餘數值與 v2 相同 |
| arXiv v2 | arxiv.org/pdf/2506.06836v2（18 頁；2025-11-25） | `71a88d51…9167` | 本稽核的基準 |
| AAAI-26 | doi 10.1609/aaai.v40i26.39319，pp. 21690–21698（9 頁） | `f71c1d8c…8446` | Table 1 數值與 v2 完全相同；**沒有附錄**，附錄內容只存在於 arXiv 版 |

### 1.2 比較了哪些方法（v2 p5 Setup、p10–11 附錄）

- 有比較的：
  - ARIMA、AER、TadGAN、LSTM-DT、LSTM-AE、VAE、Anomaly Transformer、UniTS、TimesFM／TimesFM2（Table 1）；
  - SigLLM-D／P、TAMA（Table 2）。
- 除 SigLLM 與 TAMA 之外，全部經由 Orion 執行（p11）。
- **沒有比較的**：|一階差分|、Matrix Profile／discord、Sub-PCA、POLY、Isolation Forest、Chronos。
  - Chronos 只出現在參考文獻（Ansari et al. 2024），沒有被評估。
- 判定：`SIMPLE_BASELINE_COVERAGE_GAP`。論文有統計基線 ARIMA，但缺少 TSB-AD 類的簡單強基線。沒有證據顯示是刻意排除。

### 1.3 指標與彙總（論文原文 vs 釋出的程式碼）

| 項目 | 論文 | 釋出的程式碼（0be0fc5） | 影響 |
|---|---|---|---|
| 後處理 | EWMA，再用 µ+z_α σ，α ∈ {0.1, 0.01, 0.001} | 相同：span = ⌊0.01T⌋，σ 的 ddof=0 | — |
| TP 定義 | 附錄 p11：TP = 與任一真實事件重疊的**偵測區間數** | `window_wise_metrics`：TP = Σ_偵測 與之重疊的真實事件數（pair-counting） | 只有程式碼規則能重現 Table 1。依附錄公式，A3 為 0.553，不是 0.614（§2） |
| 彙總 | 「F1-max」 | 每個資料集跨序列加總 TP/FP/FN，算出每個 α 的 F1，再取 3 個 α 的最大值 | 先前稽核已核對與附錄 Tables 13–15 有 0/132 處不符；HEAD 8ab8c16 的 `aggregate_results.py` 卻改成逐序列取 max 再平均 |
| µ±σ | 11 個資料集的 macro 平均 | — | 依表值重算：ViT4TS 0.6115±0.116（母體 SD，表上 0.612），VLM4TS 0.659±0.127 |
| A4 前處理 | 「依已知 change point 前後分別標準化」（p11） | 0be0fc5 與 HEAD 都**沒有**這一步 | §2：ORIG 在 A4 只重現 0.442，論文為 0.565 |
| 窗口／骨幹 | 正文 224×224、stride 56、ViT-B/16 | 240／60、ViT-B-16-plus-240 laion400m_e31 | Table 1 由程式碼設定重現（Phase R） |

## 2. 既有結果對帳（論文式 F1-max，唯讀重算）

- 設定：w240、Stage 1；後處理與論文相同（causal EWMA ＋ 三個 α）；逐資料集加總計數。
- 驗證：ORIG 的 repo 規則 F1-max 與 Phase R 已重現的 Table 1 值相同。A3 為 0.6141 vs 0.614，Art 0.5455 vs 0.545，AdEx 0.6154 vs 0.615 ✓。
- 新觀察：在 3 個先前未讀的 NAB 子集上，ORIG 也**精確**重現 Table 1（AWS 0.400、Traffic 0.615、Tweets 0.597）。**A4 不符**（0.442 vs 0.565），原因很可能是 §1.3 的 change-point 標準化，但尚未驗證。

repo 規則（＝論文 Table 1 的規則）F1-max：

| 方法 | Art | AWS | AdEx | Traf | Tweets | A3 | A4 | 7 組平均 |
|---|---|---|---|---|---|---|---|---|
| 論文 ViT4TS（Table 1） | 0.545 | 0.400 | 0.615 | 0.615 | 0.597 | 0.614 | 0.565 | — |
| 論文 VLM4TS（Stage 2） | 0.714 | 0.488 | 0.727 | 0.632 | 0.686 | 0.497 | 0.474 | — |
| 論文最佳已發表基線 | 0.387 ARIMA | 0.273 LSTM-DT | 0.518 AER | 0.479 UniTS | 0.237 VAE | 0.711 AER | 0.614 AER | — |
| ORIG（本次） | 0.546 | 0.400 | 0.615 | 0.615 | 0.597 | 0.614 | 0.442 | 0.547 |
| FIXED | 0.546 | 0.417 | 0.583 | **0.667** | 0.575 | 0.593 | 0.450 | 0.547 |
| PONLY | 0.714 | 0.383 | 0.615 | 0.571 | 0.554 | 0.615 | 0.465 | 0.560 |
| \|diff\| | 0.649 | 0.420 | 0.500 | 0.603 | 0.654 | 0.531 | 0.316 | 0.525 |
| Matrix Profile | **1.000** | 0.246 | 0.222 | 0.125 | 0.161 | 0.799 | **0.778** | 0.476 |
| Sub-PCA | 0.824 | **0.562** | 0.500 | 0.522 | 0.626 | 0.333 | 0.210 | 0.511 |
| POLY | 0.546 | 0.533 | 0.533 | 0.550 | **0.667** | 0.086 | 0.219 | 0.448 |
| Chronos-Bolt 殘差（自實作） | 0.424 | 0.430 | 0.550 | 0.613 | 0.596 | **0.947** | 0.611 | **0.596** |

逐資料集 macro VUS-PR（raw 分數；有標籤序列數 n = 6/16/5/7/10/100/100）：

| 方法 | Art | AWS | AdEx | Traf | Tweets | A3 | A4 |
|---|---|---|---|---|---|---|---|
| FIXED | 0.304 | 0.388 | **0.375** | **0.569** | **0.280** | 0.440 | 0.268 |
| 最佳簡單基線 | 0.720 MP | 0.465 POLY | 0.346 POLY | 0.538 POLY | 0.257 POLY | 0.903 \|diff\| | 0.739 Chronos |

結果檔：
- `results/paper_f1_max.csv`：三種計數規則；附錄規則與 Orion 規則的表也在這裡；
- `results/paper_f1_pooled_per_alpha.csv`；
- `results/paper_f1_per_series_counts.csv`。

### 不一致旗標（必讀）

1. **前處理不同**：ViT arm 用上游的 detrend＋全序列 min-max；簡單基線只做 MinMax；論文的 Orion 基線各自使用 Orion pipeline。三者都是「各方法自身的定義」，不是同一前處理。
2. **計數規則**：repo 規則會因碎片化而灌水（G1 已記錄）。Orion 規則下各方法的排序有變化，例如 Art：ORIG 從 0.546 變 0.444，Chronos 從 0.424 變 0.140。
3. **小樣本**：Art 只有 6 個事件，MP 的 1.000 不可靠；AdEx 有 11 個事件，Traffic 14 個。
4. **事後取最大**：「最佳簡單基線」是在 5 個方法中事後挑出的最大值，不是可部署的 selector。
5. **只有 Stage 1**：VLM4TS（Stage 2）沒有重跑。上表的 VLM4TS 列是論文數字，不能和本次結果視為同一實驗。
6. **NASA 與 A1／A2 未涵蓋**：11 組中目前只對帳了 7 組。
7. **資料已讀過**：A4 與 NABU 已在 E-CONFIRM 用過一次，本節對它們只屬**描述性**。

### 由對帳得到的事實（不外推）

- 在論文自己的指標與規則下，**未被比較的簡單基線**中的最佳者：
  - 在全部 7 組都超過論文報告的最佳已發表基線；
  - 在 5 組（Art、AWS、Tweets、A3、A4）超過 ViT4TS；
  - 在 4 組（Art、AWS、A3、A4）超過論文的 VLM4TS 數字。這項比較牽涉 Stage 2 與前處理差異，而且受旗標 4 的事後取最大影響。
- 以 7 組平均看，Chronos-Bolt 殘差 0.596 > ViT4TS ORIG 0.547。
- 視覺管線在這組資料上相對最好的地方是 NAB Traffic 與 Tweets：FIXED 的 macro VUS-PR 高於所有 5 個基線，Tweets 有 7/10 條序列如此。但在 repo F1 規則下，Tweets 的最佳方法是 POLY。這兩組都已讀過、樣本小，只能當作 §3 的**待檢驗假說**。

## 3. 資料擴充協定（提案；需 owner 單一核准，核准前不下載任何資料）

### 3.1 Cohort P：補齊原論文的 4 組（同時重現論文並延伸基線）

| 組 | 來源 | 預期（論文 Table 4） | 備註 |
|---|---|---|---|
| Yahoo A1、A2 | 官方 HF `YahooResearch/ydata-labeled-time-series-anomalies-v1_0`（同一 pinned commit） | A1：178 個事件（68 點／110 段）；A2：200 個（33／167） | 授權狀態沿用 A3／A4 的 HF gate（同一 dataset repo）；資料不 commit |
| NASA MSL、SMAP | Orion 公開 bucket（論文使用 Orion）；只用目標通道 | MSL 36 個段落型事件／132,046 點；SMAP 67／562,800 | 必須先核對 Orion 檔是否只含 value 通道、通道數，以及標籤語意（telemanom 區間） |

- 目的有兩個：
  - 對 11 組完成「論文數字 ↔ 釋出程式碼」的對帳（A4 已知不符）；
  - 在論文的 cohort 上補上簡單基線。
- 這 4 組在本專案中**從未讀過**。但它們是論文的開發與報告資料，不適合作為新方法的乾淨 holdout，只作「重現＋基線」用。

### 3.2 Cohort X／Z：TSB-AD-U 外部不相交子集

- 來源：TSB-AD@`303dffb`（Apache-2.0；但各資料族保留其原始授權，下載前逐族核對），`TSB-AD-U-Eva.csv`（350 條）。
- 排除與本專案或論文重疊的族：YAHOO、NAB、MSL、SMAP。
- 分割在讀取任何標籤**之前**決定，以族為單位，避免同源通道跨界。規則為 SHA-256(族名 + `|20261028`) 的奇偶：

| 集合 | 族（序列數） | 合計 |
|---|---|---|
| **X**（擴充評估） | CATSv2 1、IOPS 15、MGAB 8、OPPORTUNITY 27、Power 1、SED 2、SMD 33、SWaT 1、Stock 8、TAO 2、UCR 70、WSD 20 | 188 |
| **Z**（保留，未來任何新方法的唯一 confirm） | Daphnet 1、Exathlon 30、LTDB 8、MITDB 7、NEK 8、SVDB 18、TODS 13 | 85 |

- 分層只用事先定義、label-only 的事件長度：
  - 點型：長度 ≤ 2；
  - 短段：3–32；
  - 長段：> 32。
  - 分層在評分前由標籤長度計算，與分數無關。TSB-AD-U 沒有可靠的逐事件形態類型，因此不做形態分層。
- 相關性：以序列為推論單位；同族的序列依族做 cluster bootstrap，不把重疊窗口當作獨立樣本。

### 3.3 基線組合（凍結超參數，任何方法都不接觸標籤）

| 層級 | 方法 | 設定 |
|---|---|---|
| 核心 | \|Δx\| | 與 E-CONFIRM 相同 |
| 核心 | 滾動中位數／MAD 殘差 | 窗口 = max(8, find_length) 的置中滾動中位數 |
| 核心 | 季節殘差 | STL，週期 = find_length；沒有週期時退回線性去趨勢 |
| 核心 | Matrix Profile | TSB-AD `MatrixProfile`（stumpy；排除區 m/4，在 log 中記錄） |
| 核心 | POLY、Sub-PCA、IForest | TSB-AD 1.5 `Optimal_Uni_algo_HP_dict` |
| 核心 | ARIMA | Orion 的 ARIMA pipeline 預設值，與論文同源 |
| 預測 | Chronos-Bolt-base 殘差 | 與 E-CONFIRM 相同 |
| 預測 | TimesFM | 只在能於獨立 venv 安裝 `timesfm` 時執行；否則宣告未執行 |
| 視覺 | ViT4TS ORIG／FIXED／PONLY（Stage 1） | 與 E-CONFIRM 相同的 harness |

- Stage 2（VLM4TS）需要 GPT-4o API，屬於另一個研究，不在本擴充內，也不得與 ViT4TS 混稱。

### 3.4 指標與報告

- 同時報告：
  - 論文式 F1-max（repo、附錄、Orion 三種計數）；
  - 點 AP；
  - VUS-PR；
  - α=0.01 的 TP/FP。
- 每個資料集與每個長度分層都附逐序列的 paired Δ，以及計算成本（encode 次數、wall、CPU／GPU）。

### 3.5 預登記要回答的兩個問題

- **Q1（視覺特有機制是否存在）**：在 X 的任一**事先定義**分層上，ViT4TS（FIXED）的 macro VUS-PR 是否高於**每一個**核心基線（逐一 paired，Holm 校正），且 CI 下界 > 0？
  - 若沒有任何分層成立：論文主題轉為「凍結視覺特徵是否提供增量資訊」的評估研究，ViT4TS 保留為重現與機制研究。
- **Q2（序列內增量，僅在 Q1 有分層成立時才評估）**：在同一 X 上比較 rank-max 融合的兩組：
  - 非視覺組：(\|Δx\| 或 Chronos) ＋ POLY；
  - 視覺組：同一組非視覺專家 ＋ ViT4TS。
  - 前者是必須先勝過的對照。後者若沒有顯著更好，就不提出 R6。
- Z 不參與 Q1／Q2；只有在 X 上提出具體方法並預登記之後，才用一次。

### 3.6 成本與 gate

- 依論文 Table 4 的點數估算：A1／A2 約 3,400 個 w240 窗口；MSL／SMAP 約 11,300 個。X 的長度要下載後才知道，需設上限：confirm 窗口數 ≤ 60,000，否則對 UCR 長序列預先指定截斷規則，並另行宣告。
- 以 E-CONFIRM 實測約 10–30 encodes/s 估計，GPU 約 1–2 小時；CPU 基線另計。
- 技術 gate 沿用 E-CONFIRM：parity、provenance、資料筆數、基線失敗清單。

## 4. 需要 owner 決定（一次核准）

1. 核准 §3 的**單一**擴充：P ＋ X。Z 保持未讀。
2. 或只核准 P，先完成 11 組重現與基線對帳；X 留待之後。

我的建議是 1：P 回答「論文有沒有漏掉強基線」，X 回答「視覺特有機制是否存在」，兩者都需要。
