# G1 受控設計：在同一設定下只改時間窗（草案，未授權）

**狀態：`DESIGN_ONLY`（2026-10-24 更新）。** Phase R 已判為 `R_REPRODUCED`。依 Reviewer 6383609886 的要求，已完成座標 parity 預檢，並封存 A/B pilot 設計，見 [g1/G1_PILOT_PROTOCOL.md](g1/G1_PILOT_PROTOCOL.md)。**G1-C 改列 `EXPLORATORY_NOT_SCHEDULED`**（parity 診斷顯示 99.7% 以上的索引混入留白欄）；`G1_THRESHOLD_ONLY` 更名為 `G1_RANKING_INCONCLUSIVE`。下面以 ~~刪除線~~ 標示的文字已被取代。**v2（Reviewer 6383877073）**：正式確認集改為 pilot 以外的 80 條 A3；含 pilot 的 100 條與 NAB 結果只作 exploratory pooled 描述（見 [g1/G1_PILOT_PROTOCOL.md](g1/G1_PILOT_PROTOCOL.md) §4）。本檔回應 #20 Reviewer 的 P0-3 與 P0-4：時間窗與影像尺寸不能混用，「28 比較好」也不等於已證實是解析度造成的。

## 1. 基準設定

全部沿用 [phase_r_config.json](phase_r_config.json)（`0be0fc5`：ViT-B-16-plus-240 / `laion400m_e31`、240 px 影像、同一前處理、median memory、尺度融合、聚合、閾值與評估器）。**唯一改變的是時間窗如何映射到同一張 240×240 影像。** 論文文字的 224→28 屬於另一種設定，不進 G1，也不和 G1 數字並列比較。

## 2. 三臂矩陣

| 臂 | 每窗點數 | stride | 映射到 240 px 的方式 | 像素/點 | 用途 |
|---|---:|---:|---|---:|---|
| G1-A | 240 | 60 | 全寬 | 1.0 | 對照（= Phase R） |
| G1-B | 28 | 7 | 全寬拉伸 | ≈8.6 | 附錄式改變：只改窗長 |
| ~~G1-C~~ | 28 | 7 | 畫在左側 28 px，其餘留白 | 1.0 | ~~診斷：短窗但不拉伸~~ → `EXPLORATORY_NOT_SCHEDULED`：上游 stitch 會把 212 px 留白當成時間；需先有 mask-aware 映射並通過 parity |

- 三臂的 stride 都是窗長的 1/4，與原設計相同，所以窗口數會變。窗口數、memory 由幾個窗口組成、每窗事件密度都會與窗長一起變，必須逐項記錄，不能視為「只有解析度」改變。
- G1-C 用來把「短窗／事件密度」與「像素拉伸」分開：
  - 若 C−A ≈ B−A（差 < 0.02），效果主要來自短窗與事件密度；
  - 若 C−A ≤ 0 而 B−A > 0，則像素拉伸（解析度）有作用。
  - 已知混淆：留白區會改變 patch 統計與 memory。C 只作方向性診斷，不作主結論。
- 要記錄的機制量：每窗事件數分布、窗口數、memory 由幾個窗口組成、raw 與 EWMA 分數的分布（mean、std、分位數）、每個真實事件被幾段預測覆蓋。

## 3. 分數與指標（預先定義）

- **s_raw**：`align_anomaly_vector` 的輸出（EWMA 之前）。**s_ewma**：閾值所用的 EWMA，span = max(1, ⌊0.01T⌋)。
- **M1（主指標）**：point-level AUPRC。對每條序列用 `sklearn.metrics.average_precision_score`；點標籤 = 落在任一真實區間（含端點）為 1；分數用 s_raw。資料集值 = 各序列的平均（macro）。沒有異常點的序列排除，並報告排除數。
- **M2**：同 M1，但分數用 s_ewma。
- **M3（次要）**：VUS-PR，用 TSB-AD 的實作；版本與 `slidingWindow` 在封存時固定，所有臂相同。
- **M4**：每個 α 的固定閾值 F1，pooled，**同時**報 repo 計數與 Orion unweighted 公開入口計數。
- **M5**：F1-max（repo 計數），只用來和論文對照。

## 4. 統計

- 以**序列**為單位取配對差 Δᵢ = 臂B − 臂A（以及 C − A）。用序列層級 bootstrap（2,000 次，seed 20261024）求 95% CI；不把點或事件當獨立樣本。
- 每個資料集同時報 **macro**（序列平均）與 **event-weighted**（以每條序列的事件數加權）。不把 A3 的 939 個事件當成「11 個資料集普遍有效」的證據。
- 只有 6 / 5 條序列的資料集（NAB Art / AdEx）只報點估計與區間，不作顯著性主張。

## 5. 判定（事先固定）

- **`G1_RESOLUTION_SIGNAL`**：A3 的 ΔM1(B−A) ≥ 0.05，且 95% CI 下界 > 0。
- ~~**`G1_THRESHOLD_ONLY`**：A3 的 M4 F1 提升，但 ΔM1 的 CI 包含 0。代表收益在閾值，不在分數排序；O1 的解析度主張停止。~~
- **`G1_RANKING_INCONCLUSIVE`**（更名）：A3 的 M4 F1 提升，但 ΔM1 的 CI 包含 0。只能說明目前沒有足夠證據顯示分數排序有改善，不能斷言收益來自閾值（那需要另外的等效檢定或控制實驗）。O1 的解析度主張不成立。
- **`G1_NO_SIGNAL`**：以上皆非。
- **底線條件**（不改 A3 判定，但決定能否宣稱「普遍」）：NAB Art 或 AdEx 的 ΔM1(B−A) macro 點估計 < −0.02，記為 guardrail fail。此時後續只能研究「自動選尺度」(b)，不能直接全面改窗。

## 6. 成本（以 n = ⌊(T−w)/s⌋ + 1 估計，序列長度為估計值）

| 資料集 | 每序列窗口 A | 每序列窗口 B/C | B/A | 三臂 × 2 pass 的總編碼數 |
|---|---:|---:|---:|---:|
| YAHOOA3（T≈1680，100 條） | 25 | 237 | 9.5× | 99,800 |
| artificialWithAnomaly（T≈4032，6 條） | 64 | 573 | 9.0× | 14,520 |
| realAdExchange（T≈1593，5 條） | 23 | 224 | 9.7× | 4,710 |
| 合計 | | | | 約 119,000 |

G1 的所有臂（包括重跑的 G1-A）須在同一 backend 執行；可以和 Phase R 不同，但要先 push amendment。若要用快取避免 memory pass 重複編碼，需先證明與原流程數值一致（parity），否則照原流程編碼兩次。

## 7. 之後才會用到的預先定義（G2，本檔不申請）

- **must-beat 等效邊界**：機制 M 對 must-beat 集合中最強者在 A3 M1 macro 上的差 < 0.02，或其 95% CI 包含 0，即判 STOP。集合為：ACF（TSB-AD `find_length` 與 `find_length_rank` 前 3 名）、AutoPeriod、SuSS、MWF、全尺度 uniform／rank-mean 融合、隨機單一尺度。依據見 [o1_prior_art_window_scale.md](o1_prior_art_window_scale.md)。
- **相同預算的簡單策略**：固定 28；固定 ACF 窗；與機制相同影像編碼數的隨機或週期尺度選擇。
- **成本度量**：影像編碼數（主）與單一 backend 的牆鐘時間（輔），分開報告。只有在編碼數 ≤ 固定 240 的 2 倍時，才可提出「效率」主張。
- G2 只能凍結一種方案，(a) 金字塔或 (b) 選尺度，並寫清楚選擇準則的取得成本。若 (b) 的選擇訊號必須先跑完所有尺度，就不得宣稱效率優勢。
