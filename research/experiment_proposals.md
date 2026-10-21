# 最小可行實驗（F 項）

本文件只是**設計**，尚未執行。
每個實驗都要先回答兩個問題：

1. 原始方法確實有這個問題嗎？
2. 我們的單一改動有合理的改善機會嗎？

停止規則請在執行前凍結，不可事後調整。

---

## E1（對應 C1）：Chronos-2 × 可用性故障 × 缺值遮罩

### 假說
- H1-a（問題存在）：在 SensorFault-Bench 的 StuckSensor 與 MissingData 下，重跑 Chronos-2 能重現官方 artifact 的退化（ETTh1 1.448 / 1.278；Traffic 1.911 / 1.509），誤差在官方 bootstrap CI 內。
- H1-b（成因分解）：退化可分成兩部分，一是故障通道自身，二是經 group attention 傳到非故障通道。
- H1-c（改良空間）：oracle 遮罩（真實注入位置設為 NaN）能回收大部分退化。
- H1-d（可行性）：不使用標籤的重複值段偵測，能達到 oracle 收益的一半以上，且乾淨資料的 MSE_c 幾乎不受影響。

### 步驟（低成本優先）

| 步驟 | 做法 | 回答的問題 | 成本 |
|---|---|---|---|
| S0 | 安裝 SensorFault-Bench（`uv sync`），只跑 ETTh1，Chronos-2 用官方設定（輸入 96、預測 96、`cross_learning=False`），情境只開 StuckSensor、MissingData 加 clean | H1-a | CPU 可行 |
| S1 | 同一批故障樣本，改用單變量模式（每個通道一個 group），並把 MSE 拆成故障通道與非故障通道 | H1-b | 同 S0，乘 2 |
| S2 | oracle 遮罩：用 perturbation 算子回傳的真實故障位置設 NaN | H1-c | 同 S0 |
| S3 | 重複值段偵測：k 在乾淨驗證集上依「誤標比例 ≤ 1%」選定，再遮罩 | H1-d | 同 S0 |
| S4 | 對照：線性內插被標出的段 | 排除「其實只是內插比 ffill 好」 | 同 S0 |
| S5 | S0–S4 移到 Traffic，抽樣測試窗；Beijing / Penmanshiel 只跑 clean 與 S3，量測誤遮罩代價 | 外部效度 | Traffic 建議 GPU |

### 指標
- benchmark 原生指標：D（各情境）、D_w、MSE_c、MSE_w。
- 新增指標：
  - 非故障通道的 MSE 比值：故障時 / 乾淨時；
  - 偵測器在注入故障上的 precision 與 recall；
  - 乾淨資料上的誤標比例與 MSE_c 變化。
- 報告方式：ETTh1 與 Traffic 分開報告，不做跨資料集平均。

### 預先宣告的停止規則
- **STOP（問題不存在）**：S0 重現的 D 低於官方值的 CI 下界，或 StuckSensor 的 D 低於 1.15。
- **STOP（改良無空間）**：S2 oracle 回收的退化量（D−1 的減少比例）低於 30%。
- **REFRAME（傳播才是主因）**：S1 顯示非故障通道承擔一半以上的超額誤差。此時主要貢獻改為量化跨通道傳播，遮罩只作為一種緩解方法。
- **REFRAME（內插就夠）**：S4 線性內插與 S3 遮罩的差距落在 CI 內，表示貢獻只在「偵測」而非「遮罩」，需重新定位。
- **GO**：S3 在 ETTh1 與 Traffic 上都回收 oracle 收益的 50% 以上，且乾淨資料的 MSE_c 增加不超過 1%。

### 計算估計（未實測）
- benchmark 的 compute ledger 記錄 Chronos-2 四個資料集的官方評估共 0.56 小時（4 runs）。
- S0–S4 在 ETTh1 上約為官方評估的 5–6 倍，CPU 可完成；S5 的 Traffic 建議 1 張 GPU 跑數小時。
- 不需要任何訓練。

### 已知風險
- benchmark 的 stuck 是「完全相同值」。真實現場可能有量化噪聲或重新取樣，延伸時要改用容差判斷，但那會增加一個超參數。
- 結果可能只對 Chronos-2 成立。延伸到 TiRex、Moirai-2 前，要先核對它們是否支援缺值 mask。

---

## E2（對應 C2）：SPOT 的叢集相依與 declustered peak update

### 假說
- H2-a（問題存在）：在 TSB-AD 常見 detector 的分數上，正常段的 extremal index θ̂ 明顯小於 1（以 Ferro–Segers intervals estimator 估計），代表超越成串出現。
- H2-b（後果一）：SPOT 的實際誤報事件率與目標值偏離，偏離方向與幅度與 θ̂ 相關。
- H2-c（後果二）：經過標註事件後，SPOT 的 z_q 有可量測的上升，且上升幅度與事件長度或爬升段長度相關。
- H2-d（改良）：declustered SPOT 在相同的實際誤報事件率下，事件召回率高於 SPOT，且門檻在事件後較穩定。

### 步驟

| 步驟 | 做法 | 回答的問題 |
|---|---|---|
| S0 | 從 TSB-AD-U/M 選序列：校準段（檔名的 `tr_`）≥ 2000 點，測試段 ≥ 2 個標註事件。固定 2–3 個 detector（例如 `PCA.py`、`KMeansAD.py`、`CNN.py`），各算一次分數並存檔 | 準備 |
| S1 | 在校準段估 θ̂、lag-1 自相關、超越叢集長度分佈 | H2-a |
| S2 | 跑 SPOT、DSPOT（libspot 或 Siffer 原版 `spot.py`），記錄 z_q 軌跡，以及每個事件前後 ±W 內新增的 peak 數 | H2-b、H2-c |
| S3 | 跑 declustered SPOT（r ∈ {1, w/2, w}，w 為 detector 視窗長度），其他設定完全相同 | H2-d |
| S4 | 簡單對照：靜態 POT（校準後不再更新）、校準段經驗分位數 | 排除「更新本身就是問題，不更新就好」 |
| S5 | 對 SPOT 與 S3 各掃 q ∈ [10⁻⁵, 10⁻²]，畫「誤報事件率–事件召回」曲線 | 排除「只是 q 調得不同」 |

### 指標
- 正常區間每 10⁴ 點的誤報事件數，並與目標比較；
- 事件召回率；
- 平均偵測延遲；
- 第 k 個事件後的 z_q 與初始 z_q 之比；
- 在相同誤報事件率下的召回率差；
- 以序列為單位做 paired 比較，報告勝率與 bootstrap CI。

### 預先宣告的停止規則
- **STOP（問題不存在）**：S1 中超過 70% 的序列 θ̂ > 0.8，或 S2 中 z_q 在事件後的中位上升低於 2%。
- **STOP（更簡單的方法就夠）**：S4 的靜態 POT 在 S5 的操作曲線上不劣於 declustered SPOT。此時貢獻只剩「不要更新」，不足以成題。
- **REFRAME**：S5 顯示 SPOT 換一個 q 就能達到相同曲線。此時貢獻改為「q 到事件率的換算規則」（以 θ 校正），而非 peak 更新。
- **GO**：在 60% 以上的序列中，declustered SPOT 於相同誤報事件率下召回率較高，且對 r 的選擇不敏感（三個 r 值的結論一致）。

### 計算估計（未實測）
- 全部在 CPU 上完成。detector 分數只算一次，門檻法每條序列只需數秒到數分鐘。
- 以 100–200 條序列計，一台筆電一天內可完成。

### 已知風險
- TSB-AD 的部分序列校準段很短，或只有一個異常事件，可用序列數可能不足，需在 S0 先統計。
- 若問題幅度小，C2 的實務價值就只剩「事件層級的語意」。這部分仍有用，但能否撐起一篇碩論，需由 Reviewer 判斷。

---

## E3（對應 C3，附條件）：score-gated context 遮罩

**前置條件**：先讀 NCL（2610.06453）與 Anlu（2610.06180）的全文。若其中已含 context 遮罩或排除，本實驗取消。

### 假說
- H3-a：在 TSB-AD 的 FM detector（Chronos）上，持續型異常段內的分數隨時間衰減（重現 Uray et al. 的現象）。
- H3-b：score-gated NaN 遮罩能維持段內分數，且在長異常序列上提高 VUS-PR；短異常與點異常不受傷害。

### 步驟
1. 從 TSB-AD-M 篩出含長異常（≥ 200 點）的序列。
2. 用支援 NaN 的 Chronos-2 做逐通道預測殘差偵測，並量測段內分數衰減曲線，即「分數 / 起點分數」對段內時間。
3. 比較四種 context 處理：不遮罩、score-gated 遮罩（τ 取校準分位數，M ∈ {64, 256}）、延遲 context（horizon-lag）、相同比例的隨機遮罩；另以標籤遮罩作為上界。
4. 另找含良性 regime change 的序列（若 TSB-AD-M 中沒有，就如實報告此限制），量測遮罩造成的持續誤報。

### 停止規則
- **STOP**：H3-a 不成立，即衰減不明顯；或延遲 context 與 score-gated 遮罩的差距落在 CI 內。後者表示只是 horizon 超參數的效果。
- **STOP**：在良性 regime change 序列上，誤報時間超過 M 的 50%，且無法以規則降低。

### 計算估計
- TSFM 推論，建議 1 張 GPU；以 30–50 條序列計，數個 GPU 小時（未實測）。
