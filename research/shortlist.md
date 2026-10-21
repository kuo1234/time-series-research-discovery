# 最值得研究的候選（Shortlist）

推薦順序：**C1 > C2 > C3（附條件）**。各題的 F 項（最小實驗）見 [experiment_proposals.md](experiment_proposals.md)。

---

## 候選 1：讓 zero-shot Chronos-2 不把「被補平的故障」當成真實觀測

暫定題目：*Failure-Aware Missingness: Restoring Native Masking for Zero-Shot Multivariate Forecasting under Sensor Availability Faults*

### A. 原始方法
- **Chronos-2: From Univariate to Universal Forecasting**，Ansari et al.，2025，Amazon 技術報告，arXiv 2510.15821。
- 程式碼：https://github.com/amazon-science/chronos-forecasting（Apache-2.0）；模型：Hugging Face `amazon/chronos-2`。
- 簡單說明：Chronos-2 是預訓練的預測模型，不需針對資料訓練即可預測。它先把每條序列標準化，切成 patch，每個值附帶「是否有觀測」的 mask。Transformer 一層看時間方向，一層在同一組序列之間交換資訊（group attention），最後直接輸出多步的分位數預測。多變量預測時，各變量被放在同一組。

### B. 具體問題
- **哪個機制可能有問題**：模型的輸入表示與資料管線的介面。
  - Chronos-2 能處理缺值：缺值不參與標準化統計，並經 mask 告知模型。
  - 但現場資料管線常把中斷或感測器卡住呈現為 forward-fill 的平線。此時 mask 全為「有觀測」，模型只能把平線當成真實動態。
  - 在多變量模式下，這段假平線還可能經 group attention 影響其他正常通道。
- **在什麼情況下容易出現**：所有通道都是預測目標的多變量任務，例如 ETTh1、Traffic，且故障屬可用性類（StuckSensor、MissingData）。
- **證據等級**：
  - Chronos-2 在這兩類故障下退化最大：`DOCUMENTED`。SensorFault-Bench 官方 artifact 顯示，Traffic 的 StuckSensor D=1.911（七個架構中最大），ETTh1 為 1.448；MissingData 分別為 1.509 與 1.278。
  - benchmark 以 forward-fill 表示這兩類故障，且未對 Chronos-2 做任何穩健化：`DOCUMENTED`（論文正文與附錄）。
  - 成因一，平線縮小標準差、扭曲尺度：`PLAUSIBLE`（由 Chronos-2 的標準化設計推得）。
  - 成因二，故障經 group attention 傳到正常通道：`PLAUSIBLE`，證據弱。退化在全通道目標的資料集較大，但 benchmark 作者也說明這個對比屬描述性，混有通道數與 horizon 等因素。
  - 以缺值遮罩取代 forward-fill 能大幅回收退化：`SPECULATIVE`。間接支持是 t0 report 顯示 Chronos-2 在真正的 NaN 缺值下退化最少。

### C. 改良構想（單一）
- **修改的機制**：推論前的輸入表示，模型權重與架構都不變。
  1. 以重複值連續段偵測器標出「長度 ≥ k 的完全相同值」，k 在乾淨的驗證資料上依「誤標比例 ≤ 1%」校準。
  2. 把標出的點改成 NaN。
  3. Chronos-2 因此把這些點排除在標準化統計之外，並以 mask 告知模型「此處無資訊」。
- **為何預期有效**：模型本來就為缺值訓練過。這個改動只是把被資料管線隱藏的缺值資訊還給模型，不增加參數，也不增加計算。
- **可能的代價**：
  1. 真實平台值（設定點固定、停機時功率為 0、量化感測器）會被誤標，模型因此失去真實資訊。
  2. benchmark 的輸入窗只有 96 步，MissingData 嚴重度最高可讓一半輸入中斷。遮罩後剩下的觀測可能太短，模型會退回較保守的預測。
  3. 只處理可用性故障。noise、drift、spike 等數值類故障不在範圍內，必須如實報告。
- **刻意不做**：不訓練新的偵測器，不改 attention，不 fine-tune。「把故障通道移出 group」只當作消融，用來區分成因，不列為主要貢獻。

### D. 實驗資源
- 推薦資料：ETTh1、Traffic 為主；Beijing Air Tiantan、Penmanshiel WT08 為副，用來檢查是否傷害單目標加共變數的情境。來源見 [datasets.md](datasets.md)。
- 原始方法與 baseline 實作：SensorFault-Bench（https://github.com/awindmann/SensorFault-Bench，Apache-2.0），其中 `models/chronos2.py` 是 Chronos-2 包裝，`data/perturbations.py` 是故障算子。
- 對照組：
  1. forward-fill（benchmark 預設）
  2. 線性內插被標出的段
  3. 單變量模式（每個通道自成一組）
  4. oracle 遮罩（使用真實的注入位置）
  5. 可選：benchmark 的 randomized smoothing
- 指標：沿用 benchmark 的 D、D_w、clean MSE（MSE_c）、最差情境故障期 MSE（MSE_w）。另加「正常通道 MSE」（跨通道傳播）、偵測器的 precision/recall，以及乾淨資料上的 MSE_c 變化（誤遮罩代價）。
- 預計計算資源：純推論。benchmark 的 compute ledger 記錄 Chronos-2 四個資料集的官方評估共 0.56 小時（4 runs）。最小實驗約需數個 GPU 小時；ETTh1 可在 CPU 上完成，Traffic 建議用 GPU 或抽樣測試窗。此為估計，未實測。

### E. 近期研究重疊
- 最接近的是 **GITCO**（arXiv 2606.05332）：它也在推論期抑制有害 context，但對象是一般的結構異常 patch，且只測 TimesFM 2.5 單變量；它需要 Gate/Router/Critic 三個元件，也不涉及可用性故障或跨通道傳播。
- SensorFault-Bench 本身明確把 Chronos-2 的穩健化與 forward-fill 以外的表示留在範圍外。
- 本輪搜尋深度下，未找到「重複值段偵測 → 缺值遮罩 → TSFM」的工作（只代表在本輪範圍內未發現）。詳見 [literature.md](literature.md)。

---

## 候選 2：讓 SPOT 的 risk 對應到真實的告警事件

暫定題目：*Declustered Streaming Peaks-over-Threshold for Serially Dependent Anomaly Scores*

### A. 原始方法
- **Anomaly Detection in Streams with Extreme Value Theory**，Siffer et al.，KDD 2017，doi 10.1145/3097983.3098144。
- 程式碼：官方 C 函式庫 https://github.com/asiffer/libspot（LGPL-3.0，含 Python binding）；作者原版 Python `spot.py` 收錄在 TranAD（https://github.com/imperial-qore/TranAD，`src/spot.py`，檔頭 GPLv3）與 OmniAnomaly repo。
- 簡單說明：只用前段資料校準，不需標籤。先選一個初始門檻 t，把超過 t 的部分（peak）擬合成廣義 Pareto 分佈，再由使用者給的 risk q 推出異常門檻 z_q。串流時：
  - 超過 z_q 的點判為異常，不更新；
  - 介於 t 與 z_q 之間的點加入 peak set 並重算 z_q。
  - DSPOT 先減去近期移動平均以處理漂移。

### B. 具體問題
- **哪個機制可能有問題**：peak set 的收錄規則與 q 的語意。
  - 實際的異常分數幾乎都由滑動視窗算出，高度自相關，超過 t 的點會成串出現，例如異常前後的爬升與回落段。
  - SPOT 把同一串中的每個點都當成獨立樣本放進 peak set。
- **在什麼情況下容易出現**：
  1. 分數視窗長、平滑度高的 detector；
  2. 有多個或長時間異常事件的序列；
  3. 使用 DSPOT 且漂移與異常交錯時。
- **證據等級**：
  - 作者把 risk 定位為控制 false positive 數量的主要參數：`DOCUMENTED`（論文）。
  - 作者在自己的 DSPOT 例子中提到，一段時間後上界看起來比預期高，但未分析原因：`DOCUMENTED`（現象），成因未說明。
  - 相依超越會使「每點超越率 q」與「告警事件率」相差一個與 extremal index 相關的因子，且未 declustering 時樣本數被高估：`PLAUSIBLE`（Ferro & Segers 2003；Süveges & Davison 2010）。
  - 門檻在事件後被抬高、導致後續事件漏報：`SPECULATIVE`，尚無量測。

### C. 改良構想（單一）
- **修改的機制**：peak set 的收錄規則，其餘（初始門檻、GPD 估計法、z_q 公式）不變。
  1. 用 runs declustering：相隔少於 r 個非超越點的超越屬於同一叢集。
  2. 叢集結束後，只把叢集**最大**超越量加入 peak set。
  3. 叢集中只要有點超過 z_q，整個叢集都不收錄，把 SPOT「異常不參與更新」的規則從點延伸到事件。
  4. 校準階段也做同樣的 declustering。
- **結果上的語意變化**：z_q 對應的是「每單位時間的超越叢集率」，也就是告警事件率，比較接近維運端的告警預算。
- **為何預期有效**：declustering 是 EVT 處理相依超越的標準作法。它讓 GPD 擬合的樣本接近獨立，也阻止一個事件的爬升段灌入大量相依樣本。
- **可能的代價**：
  1. 多一個 run 參數 r，建議由分數視窗長度或自相關衰減決定，並報告敏感度；
  2. peak 數變少，早期 GPD 估計變異變大；
  3. peak 要等叢集結束才收錄，更新會延遲；
  4. 對真實漂移的追蹤可能變慢。
- 需說明這**不是單純調 q**：比較時要在相同的實際誤報事件率下比較召回率，也就是看整條操作曲線，而不是固定 q。

### D. 實驗資源
- 推薦資料：TSB-AD-U、TSB-AD-M（檔名帶校準長度），以及 SMD。見 [datasets.md](datasets.md)。
- 原始方法實作：libspot，或 TranAD / OmniAnomaly 內的 `spot.py`。產生分數的 detector 用 TSB-AD 套件（`pip install TSB-AD`，`TSB_AD/models/` 下有 `PCA.py`、`KMeansAD.py`、`CNN.py`、`MatrixProfile.py` 等），並固定 detector，只換門檻法。
- 對照組：
  1. SPOT
  2. DSPOT
  3. 靜態 POT（校準後不更新）
  4. 校準段的經驗分位數門檻
  5. declustered SPOT（r=0 時等同 SPOT）
  6. 可選：FluxEV、SCS/MACS
- 指標：
  - 正常區間每 10⁴ 點的誤報事件數，並與目標比較；
  - 事件召回率，即至少有一次告警的標註事件比例；
  - 平均偵測延遲；
  - 第 k 個事件後的門檻與初始門檻之比；
  - 在相同誤報事件率下的召回率。
- 預計計算資源：純 CPU。detector 分數只需算一次，門檻法每條序列只需數秒到數分鐘。以 100–200 條序列估計不超過一天，未實測。

### E. 近期研究重疊
- FluxEV（加速與平滑）、Adaptive EVT（分窗 POT）、DCDSPOT（多層門檻）、SCS/MACS（confidence sequence）都沒有處理叢集相依。
- 本輪搜尋未找到把 declustering 或 extremal index 用在 SPOT 更新的 TSAD 論文（只代表在本輪範圍內未發現）。
- **主要風險**：Reviewer 可能認為新穎性只是「把統計標準技巧搬到 TSAD」。這題的貢獻必須靠兩件事支撐：在真實資料上量化問題的大小，以及事件層級預算的實用價值。

---

## 候選 3（附條件備選）：TSFM 預測殘差式 AD 的 context 遮罩

### A. 原始方法
- TSB-AD（Liu & Paparrizos, NeurIPS 2024 D&B）內建的 FM detector：`TSB_AD/models/Chronos.py`、`TimesFM.py`（https://github.com/TheDatumOrg/TSB-AD，Apache-2.0）。
- 失效案例的設定：Uray et al.，*Exploring Zero-Shot Foundation Models for Multivariate TSAD*，arXiv 2607.12454（TimesFM 逐特徵預測，以預測誤差加門檻判斷）。
- 簡單說明：用預訓練預測模型，以最近一段歷史預測下一步，誤差越大越可疑。

### B. 具體問題
- **機制**：context 隨時間滑動，異常值也會進入 context，模型因此在同一段異常中「學會」它。
- **情況**：持續型、集體型異常，例如 SWaT 的長時間攻擊。
- **證據**：Uray et al. 觀察到持續型異常內誤差偏低、F1 接近 0，並歸因於此：`DOCUMENTED`（作者的分析）。

### C. 改良構想
- **修改的機制**：context 管理。
  1. 分數超過校準門檻 τ 的點，在之後的 context 中以 NaN 呈現；需改用支援缺值的模型，例如 Chronos-2。
  2. 設遮罩上限 M 步，或連續 k 步低於 τ 後釋放。
- **代價**：
  1. 遇到良性的 regime change，遮罩會讓告警持續到 M 步。只靠歷史本來就無法區分「新常態」與「持續故障」，這是可識別性限制。
  2. 需換成支援 NaN 的 TSFM，與原始 TimesFM 設定不完全相同。

### D. 實驗資源
- 資料：SWaT（需申請）、TSB-AD-M 中的長異常序列。
- 對照組：
  1. 不遮罩
  2. 延遲 context（只用 d 步前的資料預測，即 horizon-lag）
  3. 相同比例的隨機遮罩
  4. 以真實標籤遮罩（上界）
- 指標：
  - VUS-PR（TSB-AD 標準）
  - 異常段內「分數 / 起點分數」的衰減曲線
  - 事件召回率
- 計算：TSFM 推論，建議用 GPU。

### E. 近期研究重疊（高）
- 重疊候選有 GITCO、Normality Constraint Learning（2610.06453）、Anlu（2610.06180）、TimeRCD（2509.21190）、IBM adaptive conformal（2604.20122）。
- **建議**：先讀 NCL 與 Anlu 全文；若其中已有 context 遮罩或排除，就淘汰 C3。
