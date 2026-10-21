# 相關論文與最直接的研究重疊

只整理與保留候選直接相關的文獻。核對深度標記見 [../references/bibliography.md](../references/bibliography.md)。
本文件**不是** SOTA 排行表，也不比較使用不同技術路線的模型。

---

## C1：Chronos-2 在可用性故障下的輸入表示

### 原始方法
- **Chronos-2: From Univariate to Universal Forecasting**（Ansari et al., 2025, arXiv 2510.15821）`[FT][CODE]`
  - 程式碼：amazon-science/chronos-forecasting（Apache-2.0）。模型：主模型 120M 參數，論文另有 28M 小模型比較。
  - 與本題相關的設計，均出自技術報告第 3 節：
    1. 輸入先做 standardization 再接 `sinh⁻¹`。計算平均與標準差時**排除缺值**。
    2. 每個值另帶一個 mask meta feature，1 表示有觀測、0 表示缺值；缺值本身填 0。
    3. Transformer 交替使用 time attention 與 **group attention**。group attention 在同一個 group 內、同一個 patch index 上，於不同序列之間交換資訊，可代表多變量的各個變量。

### 問題證據
- **SensorFault-Bench**（Windmann et al., 2026, arXiv 2605.10822；程式碼 awindmann/SensorFault-Bench，Apache-2.0）`[FT][CODE]`
  - 摘要與結果節指出，Chronos-2 在「所有通道都是預測目標」的 ETTh1 與 Traffic 上，最差情境退化（D_w）是七個架構中最大的。
  - 官方 artifact `paper_artifact/R/data/backbone_scenario_heatmap_data.csv` 中 Chronos-2 的情境退化 D（越大越差，1.0 表示無退化）：

    | 資料集 | StuckSensor | MissingData | 其他六種情境的範圍 |
    |---|---|---|---|
    | ETTh1 | **1.448** | 1.278 | 1.019–1.181 |
    | Traffic | **1.911** | 1.509 | 1.016–1.317 |
    | Beijing Air Tiantan | 1.230 | 1.111 | 1.006–1.197 |
    | Penmanshiel WT08 | 1.095 | 1.030 | 0.995–1.160 |

    同一份檔案中，Traffic 的 StuckSensor 第二差是 PatchTST（1.615），GRU 為 1.105。
  - 附錄定義中，StuckSensor 在一部分連續通道上凍結一段時間（frozen 比例 0–1），MissingData 讓所有通道同步中斷（gap 比例 0–0.5）。**兩者都以 forward-fill 呈現。** 文中說明 forward-fill 是現場系統常見的作法，其他補值方式不在範圍內。
  - robustness-improvement 方法（PGD、Ensemble、randomized training/smoothing、ARL、RevIN、fault augmentation）只與 DLinear、GRU、ModernTCN、PatchTST、TSMixer 配對。SeasonalNaive 與 Chronos-2 只作為參考架構。
  - 官方 `models/chronos2.py` 以 `(batch, features, seq)` 的多變量 context 呼叫 `predict_quantiles`，且設 `cross_learning=False`。因此每個樣本的所有通道在同一個 group 內，故障通道可以經 group attention 影響其他通道。這一點由程式碼推論，尚未實驗確認。
- **t0 技術報告**（arXiv 2609.24559，2026-09）`[ABS]`：在 context 中注入 10%–75% 的散點或區塊缺值，並以「未觀測」交給模型時，Chronos-2 是三個受測模型中退化最少的。作者也提到 Chronos-2 一部分的優勢來自多序列聯合預測。這支持兩點：原生遮罩本身有效；跨序列資訊共享有作用。
- **能源 TSFM 消費級硬體 benchmark**（arXiv 2602.10848）`[ABS]`：缺值率 20% 以內時，受測模型準確度穩定。但它是以內插後的資料測試，屬於 C13 的證據。

### 最直接的重疊

| 論文 | 做了什麼 | 與 C1 的差異 | 核對深度 |
|---|---|---|---|
| **GITCO**（arXiv 2606.05332；程式碼 birla-ai-labs/gitco，未標授權） | 推論期以 Gate/Router/Critic 找出並抑制有害 patch（context poisoning），不更新參數。測於 TimesFM 2.5、53 個 GIFT-Eval 資料集，平均 MASE 改善約 1.95% | 對象是一般的「結構異常 patch」，單變量，需要學習 Router/Critic。C1 針對可用性故障（重複值）、多變量 group attention，用的是模型既有的 mask，不需學習元件 | `[ABS]` 摘要與引言 |
| SensorFault-Bench 本身 | 定義故障並評估訓練式穩健方法 | 明確未對 Chronos-2 做任何介入，也未比較 forward-fill 以外的表示 | `[FT][CODE]` |
| t0 report 的缺值實驗 | 量測 NaN 形式缺值的退化 | 沒有處理「缺值被偽裝成觀測值」，也沒有偵測步驟 | `[ABS]` |

結論：在本輪搜尋深度下，**沒有找到**「偵測 forward-fill 或 stuck 段 → 轉為缺值 → 交給 TSFM 原生 mask」的研究，也沒有找到 Chronos-2 跨通道故障傳播的量測。這只代表在本輪搜尋範圍內未發現，不等於確認沒有。

### 尚未讀到、建議 Reviewer 補查
- 資料品質領域常見 flatline detection，例如工業 historian 的 stuck-value 規則。本輪沒有查核它是否已被用於 TSFM 前處理。
- TiRex、Moirai-2、TimesFM 2.5 各自如何處理 NaN 尚未核對；這會決定延伸實驗的模型範圍。

---

## C2：SPOT / DSPOT 的 peak set 更新規則

### 原始方法
- **Anomaly Detection in Streams with Extreme Value Theory**（Siffer et al., KDD 2017, doi 10.1145/3097983.3098144）`[META][ABS]`
  - 機制：先用前 n 筆資料做 POT 校準，以初始門檻 t 取超越量，用 Grimshaw 法估 GPD，再由 risk `q` 算出異常門檻 z_q。串流中，超過 z_q 的點判為異常，**不參與更新**；介於 t 與 z_q 之間的點是 peak，把超越量加入 peak set 並重估 z_q；其餘為一般點。DSPOT 則對「減去近期移動平均後的值」做同樣的事。
  - 作者把方法定位為只需 risk 一個主要參數，由它控制 false positive 的數量。在 DSPOT 的例子圖中，作者自己也提到某段時間後上界看起來比預期高，但沒有分析原因。以上兩點取自作者公開 PDF 的文字片段。
- 參考實作：TranAD repo 的 `src/spot.py`，檔頭作者為 Alban Siffer、GPLv3；OmniAnomaly repo 也內附 `spot.py`。官方 C 函式庫為 asiffer/libspot（LGPL-3.0，含 Python binding）。原 `Amossys-team/SPOT` 網址目前回應 404。`[CODE]`

### 問題證據（理論層）
- **Ferro & Segers (2003)**, *Inference for clusters of extreme values*, JRSS-B, doi 10.1111/1467-9868.00401 `[META]`：以 extremal index θ 描述超越點成叢集的程度，並提出 intervals estimator。
- **Süveges & Davison (2010)**, *Model misspecification in peaks over threshold analysis*, AoAS, doi 10.1214/09-AOAS292 `[ABS]`：實務上的超越點幾乎都有相依性，常見的處理是 declustering，即只用叢集最大值擬合 GPD，但 run 參數的選擇會影響推論。
- 由此推得兩點，皆為 `PLAUSIBLE`：
  1. 每點超越率 q 與告警事件率之間差一個與 θ 相關的因子。
  2. SPOT 的 peak set 未做 declustering，相依的超越會被當成獨立樣本。
- 「門檻被事件抬高到影響偵測」目前沒有直接證據，為 `SPECULATIVE`。

### 最直接的重疊

| 論文 | 做了什麼 | 與 C2 的差異 | 核對深度 |
|---|---|---|---|
| FluxEV（WSDM 2021, doi 10.1145/3437963.3441823） | 兩段平滑加上 method-of-moments 估計，加速 SPOT | 改的是速度與平滑，不是 peak 收錄規則 | `[META]`，加上 AIOps survey 的描述 |
| Adaptive EVT thresholding（arXiv 2609.10017，航太遙測） | 分窗 POT 門檻 | 分窗重估，未做 declustering | `[ABS]` |
| SCS / MACS（arXiv 2508.06638） | 以 confidence sequence 做分段自適應門檻，主張可控制誤報率 | 不同技術路線，可作為對照組 | `[ABS]` |
| DCDSPOT（Applied Sciences 2022，航太遙測） | 多層門檻與雙準則 | 不處理叢集相依 | `[ABS]` |

結論：本輪搜尋**未找到**把 runs declustering 或 extremal index 套用到 SPOT peak 更新的 TSAD 論文。這只代表在本輪搜尋範圍內未發現。但 declustering 是 EVT 的教科書技巧，Reviewer 可能認為「新穎性在應用而非方法」。這項風險應在 proposal 中明說。

---

## C3（備選）：TSFM 預測殘差式 AD 的 context 管理

### 原始方法與問題證據
- **Exploring Zero-Shot Foundation Models for Multivariate TSAD**（Uray et al., arXiv 2607.12454）`[FT]`：以 TimesFM 對 SWaT 做兩種 zero-shot 設定，一是逐特徵預測加門檻，二是 embedding 加 Isolation Forest，兩者都不及既有 baseline。作者的歸因是模型會在同一個 sliding window 內適應異常動態，使持續型異常的預測誤差偏低，F1 接近 0。
- **TSB-AD**（NeurIPS 2024 D&B）內建 `Chronos.py`、`TimesFM.py`、`MOMENT.py`、`TSPulse.py`、`Time_RCD.py` 等 FM detector，可作為「原始方法」的官方實作。`[CODE]`

### 重疊（風險高）

| 論文 | 可能重疊之處 | 核對深度 |
|---|---|---|
| GITCO（2606.05332） | 推論期抑制 context 中的異常 patch（目標是預測，但機制相同） | `[ABS]` |
| Normality Constraint Learning（2610.06453，2026-10） | 處理 TSFM 泛化力太強、連異常也預測得好的問題，並調整 TSFM 做 TSAD | `[ABS]`，僅讀標題與摘要開頭 |
| Anlu（2610.06180） | 以 counterfactual 監督做 in-context TSAD | `[ABS]` |
| TimeRCD（2509.21190） | 以相對 context 差異做 zero-shot TSAD | `[ABS]` |
| Adaptive Conformal AD with TSFMs（IBM, 2604.20122） | 在 TSFM 預測上做事後自適應 conformal 偵測 | `[ABS]` |
| ChronosAD（2606.01300） | 以 TSFM embedding 加 BiLSTM/attention 做偵測 | `[FT]` 摘要 |

在投入 C3 前，必須先讀 NCL 與 Anlu 的全文。

---

## 背景文獻（支持 landscape 判斷，非重疊）
- TSB-AD（Liu & Paparrizos, NeurIPS 2024 D&B）：1070 條序列、40 個資料集、40 種演算法；主要指標為 VUS-PR。
- Inference windowing（arXiv 2606.09874）：在 TSB-AD 與 UCR 上，重疊視窗帶來一致改善，平均相對增益最高約 28%。
- Mostly Univariate（arXiv 2606.02670，MiLeTS@KDD 2026）：八個 MTSAD benchmark 中，沒有任何純跨通道的異常段。
- StrAD（arXiv 2609.39215）：在統一的串流設定下，static TSAD 方法優於 streaming 方法。
- TiRex-2（arXiv 2607.01204）：遞迴 TSFM，支援多變量與共變數，主張常數成本串流推論。
