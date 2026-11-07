# ViT4TS 下一階段研究方向：獨立評估與決策（docs-only）

> **性質：** 研究者自主評估＋嚴格自審；回應 owner 2026-11-07 的指示，以及 Reviewer PR #66 comments 6704090768、6704543487。
> **本輪只做了：** 讀 PR #66、Issue #60（24 則留言）、MM／PPM／CPD／E-* 的已提交文件與數字；4 次文獻搜尋。
> **沒有做：** 0 新實驗、0 新演算法實作、0 encode、0 標籤、0 kuo、0 合併。
> 數字皆取自已提交檔案（路徑附在各列）。所有真實資料都已讀過，只能生成假說。

## 0. 決策摘要

**選定的唯一方向：「memory 比較度量／token 幾何」（M-G）。** 不是廣義的「memory retrieval」。

| 方向 | 判斷 |
|---|---|
| Memory retrieval（**參考集與聚合**） | 已被系統性窮盡：overlap 排除、k1/k3/median、相位、cardinality 對照、router、密度。不再開新的參考選擇或聚合公式 |
| Memory **比較度量**（兩個 patch token 怎麼比） | 所有 ViT4TS memory 變體都沿用同一個 cosine-on-raw-A0，從未變動。這是 memory 線上**唯一未被觸碰的軸**。repo 全文搜尋 mahalanobis／whiten／covariance 在 ViT4TS 程式中 0 筆 |
| L/M 回投與 point readout | 不關閉：GIR 失敗只限它自己，BIL_MIN 有事後正向訊號。但它的收益集中在 |diff| 已經大幅領先的點異常族，論文價值較低，列為第二順位 backlog |
| CLIP 淺層／深層特徵 | 不優先：B6 在未讀 SMD 上是 HARM；A3 F 線已關閉（PH2 天花板＋target-conditioned anchor） |

**下一步只是一個 label-free 的可辨識性閘門（M-G0）。** 先確認「換度量會不會實質改變分數排序」：若不會，整條 M-G 直接 NO-GO，不用標籤。M-G0 通過後，才在已讀資料上做探索性的 M-G1。確認（M-G2）需要 owner 指定未讀的資料族，目前是 `CONFIRM_BLOCKED`。

**最強的反方論證：**
- 白化＋kNN 已有直接先例（Mahalanobis PatchCore，2605.27748）；
- ViT4TS 的 memory 就是受測序列本身，協方差被異常污染時，白化可能**壓低**異常方向（2609.03826 的 whitening ablation 正是這種情況）。

所以 M-G 的貢獻不能是 operator 新穎性，只能是：在 transductive、rendered-TS 的設定下，度量的作用與污染的代價是否可以辨識、可以重現。

## 1. 各方向已做過什麼（避免重複）

### 1.1 Memory：參考集與聚合（已窮盡）

| 實驗 | 結果 | 狀態 | 來源 |
|---|---|---|---|
| MM-1 合成 | phase-median vs M0 +0.061；N0 原始週期模板（0.59–0.75）勝過每個 ViT arm（≤ 0.34） | 探索 | `mm/mm1/MM1_RESULT.md` |
| MM-2 已讀真實 | NABU：AP_k1_ovl dM2 +0.083；A3/A4：所有 memory 變化 ≤ 0.004 | 探索 | `mm/mm2/` |
| MM-3／P3 | UCR OEWK−M0 **+0.2901** [0.2177, 0.3650]（`MEMORY_GAIN_CONFIRMED`，family 內序列分離）；WSD +0.0203（INCONCLUSIVE）。UCR 的增益來自 median → order statistic（排除重疊只 +0.0016）；WSD 的排除重疊 +0.044 | **唯一 sealed 確認** | `mm/p3_holdout_run/P3_RESULT.md` |
| MM-D／RXF | NAB 時間排除 +0.0142／+0.0263（cardinality-matched）；A3 無效 | 探索 | `mm/mmd/`、`mm/rxf/` |
| P1 合成 masking | k3 − k1 +0.0685（R ∈ {2,3}）；kNN arm 有約 60% 的最高分點落在稀有正常模式（median 約 45%） | 探索 | `mm/p1_masking_design/` |
| LFAS-1a（k1/k3 router） | −0.0030（`LFAS_SYNTH_NO_GAIN`）；oracle {k1,k3} 只 +0.0098 | 停止 | `ram/lfas1a/` |
| PPM（patch 相位） | 相位增量：A3 +0.024、A4 +0.025、NABU −0.020；TELCO PPM − OEWK −0.0164（n.s.） | 條件式陰性 | `ppm/` |
| PXE（score 層整合） | NABU −0.067、SMD −0.047、TELCO −0.052 | 停止 | `ppm/integration/phase1/` |
| CPD（相位密度） | drift 情境 ΔAP −0.914 | P0 NO-GO | `cpd_conditional_phase_density/` |
| **TELCO（外部、owner 提供）** | OEWK − A0 **+0.287**（12/12）；OEWK（ViT token）− RAW_APk3_ovl（原始值 window kNN）**+0.204**（11/1） | 外部探索、預註冊對照 | `ppm/telco/PPM_TELCO_RESULT.md` |

**已知：** OEWK 是真實、可外部重現的槓桿（UCR、NAB、TELCO）。在 TELCO 上，**同一個 window-kNN 用 ViT token 比用原始數值好 +0.204**，所以表徵本身很重要。參考集的進一步修飾（相位、router、密度、cardinality）都沒有增益。

### 1.2 讀出（部分已測）

| 實驗 | 結果 | 來源 |
|---|---|---|
| PONLY − FIXED | A3 +0.055、NABDEV −0.066；E-ENC SHORT +0.039、LONG −0.087 | `elayer/`、`e_enc/` |
| AUDIT-1（列讀出前景遮罩） | A3 上 `TECH_BLOCKED_MECHANISM`（E = 208） | `ram/upstream_audit/audit1/` |
| P0-C C2／Addendum 1–2 | 指定 oracle 下：FUSED FWHM 27–30、L-only 43–48；G1 量級可由讀出幾何產生（充分性，非因果） | `i65_point_bottleneck/p0c/` |
| RO-1 Gate 0（GIR） | `RO_PURE_NOT_IDENTIFIABLE`；BIL_MIN 事後 VUS +0.034／+0.078（不可接替） | `ro1_gate0/` |
| G1 w28 | A3 M1 +0.245；NAB guardrail FAIL（Art −0.098、AdEx −0.163） | `g1/` |

**未測：** 單獨隔離 L/M 回投；「偵測用融合、定位用 P」的解耦；BIL_MIN 的獨立命題。

### 1.3 Encoder（大部分已測）

| 實驗 | 結果 | 來源 |
|---|---|---|
| E-ENC | Z：FIXED − PIX +0.140；RVIT ≈ PIX（增益來自預訓練權重） | `e_enc/E_ENC_RESULT.md` |
| E-LAYER | A3 B6 +0.0297（探索）；未讀 SMD 上 B6 **−0.0501**（HARM）；B9／PONLY／LMIX ≤ A0 | `elayer/` |
| E-CTX-0 | E1 context drift +0.0421（0.18·Ḡ）；E2 patch FAR −0.0010（沒有有害外溢）；A0 的 drift 是長距離的，越深越大，C0 為 0 | `ectx/` |
| AUDIT-2 F／PH1／PH2 | A3 F 線關閉；slope 1.000 是 target-conditioned、已飽和的 estimand（Reviewer 6636242814） | `ram/upstream_audit/audit2/` |
| E-HYB（vision × \|diff\|） | 沒有 label-free 的非劣候選，只有 dataset-identity router 全贏 | `ehyb/` |

## 2. 尚未被解釋的核心問題（觀察 vs 歸因）

| # | 已觀察到的效果 | 尚未辨識的機制 |
|---|---|---|
| Q1 | OEWK 在 UCR／TELCO 約 +0.29，在 NAB +0.07–0.21，在 A3 +0.015，在 WSD 不確定 | 為什麼同一個聚合在不同 family 差這麼多：recurrence 數？normal 多模態？表徵？UCR 每條 1 個事件、WSD 中位 4 個，與 k1 > k3（UCR）、median 最佳（WSD ≥ 4 個事件）一致，但沒有被辨識 |
| Q2 | 在 TELCO 上，ViT token 比原始數值的 window kNN 好 +0.204 | token 空間裡哪些方向帶來這個優勢，哪些只是 nuisance；度量是否充分利用了它 |
| Q3 | 在 A3 的同一批 patch 上，監督 probe 0.955、M0 無監督距離 0.750 | **不同 estimand**（E5、Reviewer R3），不能當損失；只能說度量**可能**沒有用到 token 的全部結構 |
| Q4 | E-CTX：背景 token 會隨遠處編輯而漂移，越深越大 | 背景 token（rendered TS 約 84% 是白底）是否像 CLIP 文獻說的「global-info／anomaly tokens」，並主導 cosine 距離 |
| Q5 | 讀出時間擴散存在；BIL_MIN 有事後正向訊號 | 真實分數上的增量多大；與 L/M 偵測脈絡的交換關係 |

Q1–Q4 都指向同一個從未被變動的元件：**兩個 token 怎麼比**。Q5 屬於讀出線。

## 3. 方向評估

評分：高／中／低，依已提交證據與文獻。

| 方向 | 研究價值 | 新穎性 | 可行性 | 論文貢獻 | 主要風險 |
|---|---|---|---|---|---|
| **M-G：比較度量／token 幾何** | **高**：直接作用在已確認的主線 OEWK，所有 family 都適用，也包括 vision 有競爭力的 NAB／UCR／TELCO／SMD | 低（白化 kNN 有直接先例）；增量在 transductive 污染的辨識 | **高**：已有 145 條 A3/NAB token cache；label-free 閘門 0 標籤 | 主線 OEWK 的機制章（為什麼表徵勝過原始值）；可能有一個 known-method 增量 | 自我污染壓低異常方向；增益可能小；沒有未讀確認資料 |
| Memory 參考集／聚合（再一個公式） | 低：MM／RXF／P1／LFAS／PPM／PXE／CPD 已窮盡 | 低（MuSc、MP） | 高 | 低 | 重複 |
| L/M 回投、point readout | 中：只在點族 | 低（coarse-to-fine、guided upsampling） | 高（固定分數、0 encode） | 中：點族的機制章 | DIFF 在 A3 是 0.903，ViT4TS 不可能追上；VUS 的容忍度讓增益變小；BIL_MIN 是事後挑選 |
| CLIP 層 | 低 | 低（WinCLIP／APRIL-GAN／VisualAD 都用多層） | 中（需要 encode） | 低 | 已知家族反轉（B6 SMD HARM） |
| **其他 O1：背景 outlier token（SC-CLIP／test-time registers）** | 中 | 低（直接套用既有方法） | 中（需要 forward、修改 encoder） | 中 | E-CTX E2 沒有看到有害外溢，是反證 |
| 其他 O2：未讀確認資料 | **前提**：任何主張都需要 | — | owner 決定 | 必要 | 不是研究方向本身 |
| 其他 O3：MuSc IA30 聚合 | 低：LFAS oracle 只 +0.0098 | 低（MuSc 原式） | 中 | 低 | 空間小 |

**為什麼選 M-G 而不是 readout：**
- M-G 作用在論文主線、跨 family，而且有一個便宜的 label-free 閘門，可以在讀任何標籤之前決定能否辨識（記取 GIR 的教訓：先確認這個介入能不能被檢驗）。
- Readout 的收益集中在 |diff| 已遙遙領先的點族。

**為什麼不是 Reviewer 建議的廣義 memory retrieval：** 依 6704543487 第 3 點核對 RAM-0／LFAS／MM-D／RXF／MM-3 之後，參考集與聚合這兩軸已有充分的陰性或已確認結果，只剩度量未被辨識。

## 4. 對 M-G 的反方論證（是否已有簡單方法或論文達到相同結果）

1. **直接先例。** Mahalanobis PatchCore（arXiv 2605.27748）以正則化協方差白化 patch embedding，再做 PatchCore 式最近鄰，在白化空間中的 Euclidean NN 就是 Mahalanobis 檢索。Mahalanobis++ 顯示特徵正規化後的 Mahalanobis 在 OOD 偵測上勝過 kNN 與 cosine。PaDiM 早已使用逐位置的 Mahalanobis。**M-G 的 operator 沒有新穎性。**
2. **污染風險正是 ViT4TS 的處境。** 2609.03826 的 whitening ablation 顯示：在被污染的協方差上白化會壓低異常方向，關閉白化後偵測反而恢復。ViT4TS 是 transductive 的：memory 與協方差都來自受測序列本身，A3 有 64–70% 的窗口含事件。**預測 M-G 在 A3／WSD（高 recurrence）會失敗或有害。**
3. **影像 AD 的經驗是混合的。** PatchCore（L2 kNN）普遍勝過 PaDiM；度量變更不保證優於良好的 kNN。
4. **增益可能很小。** A0 token 已經經過 ln_post，memory 也做了 L2 normalize；cosine 已經去除了範數。如果 token 接近各向同性，白化幾乎是一個旋轉，排序不會變。M-G0 的閘門就是為了在讀標籤前排除這種情況。
5. **簡單基線。** 原始值的 window kNN（RAW_APk3_ovl）、MP、SubPCA、Chronos 都必須並列。TELCO 已顯示 ViT token 優於原始值 kNN，但在 A3 上 DIFF（0.903）遠勝任何 ViT arm。
6. **沒有未讀確認資料。** UCR／WSD／TELCO／A1–A4／NAB／SMD 都已讀過；SMD 保留池被 Reviewer 判為不足。M-G1 再好也只是探索。

這些反方論證不阻止 M-G0：它不讀標籤、不新增方法，只回答「度量這個軸是否存在可辨識的空間」。它們決定了 M-G1 的對照設計，以及論文主張的上限。

## 5. 研究假說

**H-G（主要）：** 在固定的 A0 token、固定的 OEWK 參考集與聚合、固定的 FIXED 讀出下，把 patch 比較從 raw cosine 換成 label-free 的 series 內 shrinkage 白化 cosine，會改變 OEWK 的分數排序。而且這個改變**在低 recurrence 的序列上傾向有利、在高 recurrence 的序列上傾向不利**（污染效應）。

**競爭解釋（設計上要能互相排除）：**
- **H-G1 通用 anisotropy：** 收益來自 CLIP 對 rendered-TS 影像的一般幾何，與序列無關。→ 用另一條序列的協方差（Wx）應該同樣有效。
- **H-G2 序列特定 nuisance：** 收益來自本序列的 normal 結構。→ W 應勝過 Wx。
- **H-G3 污染：** 協方差吸收重複事件後，異常方向被壓低。→ Δ 與每條序列的事件數負相關。
- **H-G4 背景 outlier token（Q4）：** 少數背景 token 主導距離。→ M-G0 的 outlier 比例集中在背景，並與 W 和 cosine 的排序差異相關（只作描述）。
- **H-G0（虛無）：** token 接近各向同性，白化只改變距離尺度，不改變排序。→ M-G0 閘門判 NOT_IDENTIFIABLE。

## 6. 最小實驗設計（只提案；本輪不執行）

### 6.1 M-G0：label-free 可辨識性與幾何稽核（0 標籤、0 encode）

**資料：** kuo `mmd_tokens_w240` 145 條（A3 100、NABDEV 11、NABU 34；sha 與 `mm/mmd/out/token_manifest.json` 相同）。前景遮罩重用 AUDIT-1 L0 已有的 label-free ink 量；或以上游逐位元重繪重建。

**臂（全部 label-free，其他一律固定為 OEWK = AP_k3_ovl、FIXED harmonic、上游讀出）：**
- `OEWK-cos`：baseline。必須重現 MM-D 已存的 AP_k3_ovl 分數，max|Δ| ≤ 1e−6，否則 `TECH_STOP`。
- `OEWK-W`：每條序列、每個尺度 s ∈ {L, M, P}，用該序列全部窗口與位置的 token 估 μ 與 Ledoit–Wolf 協方差 Σ̂（閉式解，無超參數）。z′ = Σ̂^{−1/2}(z − μ)，再 L2 normalize 並用 cosine。白化後再正規化，對應 Mahalanobis++ 的做法。
- `OEWK-C`：只做中心化 z − μ。用來分開「平均偏移」與「完整白化」。
- `OEWK-Wx`：μ、Σ̂ 改用同組另一條序列（依序列 id 排序後固定循環位移一位）。用來分開 H-G1 與 H-G2。

**量（事前固定）：**
- **i1：** 每條序列 OEWK-W 與 OEWK-cos 最終點分數的 Spearman ρ；前 1% 點的 Jaccard。OEWK-C、OEWK-Wx 同樣計算。
- **i2：** 幾何描述。隨機 token 對的平均 cosine（anisotropy）、前 1／前 10 個 PC 的變異比例、participation ratio。前景、背景 patch 分開。
- **i3：** outlier token 比例（到序列平均的距離 > 中位數 + 5 MAD），前景、背景分開；以及它與 i1 的相關（描述）。

**閘門 G-I（唯一判定）：**
- 三組中每一組的 per-series 中位 ρ(OEWK-W, OEWK-cos) 都 ≥ 0.98，**且**中位 top-1% Jaccard ≥ 0.80 → `MG_NOT_IDENTIFIABLE`。度量變更沒有實質改變排序，M-G 停止，不讀標籤。
- 否則 → `MG0_IDENTIFIABLE`，可以申請 M-G1。

### 6.2 M-G1：探索性標籤評估（已讀標籤；只在 G-I 通過後）

**主要估計量：** Δ = VUS-PR(OEWK-W) − VUS-PR(OEWK-cos)。主要母體為 **NAB 合併**（NABDEV＋NABU，n = 45）：這是 vision 有競爭力、OEWK 有效的已讀族。以序列為 cluster 做 bootstrap（10,000 次，95%）。**A3 為次要。**

| 標籤 | 條件 |
|---|---|
| `MG_METRIC_GAIN_EXPLORATORY` | Δ ≥ +0.02 且 CI 下界 > 0 |
| `MG_SMALL_GAIN` | CI 下界 > 0 且 Δ < +0.02 |
| `MG_NO_MATERIAL_EFFECT_FOR_THIS_METRIC` | CI ⊂ (−0.01, +0.01)；只限於受測的 LW 白化，不推論「度量不重要」 |
| `MG_HARM` | CI 上界 < 0 |
| `MG_INCONCLUSIVE` | 其他 |

**機制預測（事前寫下，描述性，不作 gate）：**
- (a) ρ_Spearman(Δ_series, 事件數) < 0（H-G3）；
- (b) Δ(OEWK-W − OEWK-Wx) 的方向（H-G1 vs H-G2）；
- (c) Δ(OEWK-C − OEWK-cos)；
- (d) M0-W − M0-cos：度量對 median memory 是否也有效；
- (e) A3 的 Δ：預測會較差（高 recurrence），**揭露而不否決**。

### 6.3 M-G2：確認（目前 `CONFIRM_BLOCKED`）

只在 M-G1 = `MG_METRIC_GAIN_EXPLORATORY` 時才規劃，而且需要 owner 指定的**未讀** family（不是 UCR、WSD、TELCO、A1–A4、NAB、SMD），在讀標籤前封存，主要估計量照抄 M-G1。在已讀的 UCR／WSD 上重做（需要約 82k 次 encode，政策允許）只能算探索性的序列複製，不能算確認。

## 7. 必要基線

- **ViT4TS 內部：** M0（上游）、OEWK-cos（主線）、OEWK-C、OEWK-Wx。
- **原始值：** DIFF、MP、POLY、SubPCA、Chronos（E-CONFIRM 已存向量）、RAW_APk3_ovl（PPM／TELCO 既有實作）。
- 所有 ViT 臂共用同一份 token、同一個參考集、同一個讀出；只有度量不同。

## 8. GO／NO-GO 總表

| 階段 | GO | NO-GO |
|---|---|---|
| M-G0 | `MG0_IDENTIFIABLE` → 申請 M-G1 | `MG_NOT_IDENTIFIABLE` → M-G 停止，改由 owner 在 readout backlog 與 O1 之間選擇 |
| M-G1 | `MG_METRIC_GAIN_EXPLORATORY` → 規劃 M-G2（需未讀資料） | 其他標籤 → 寫進論文機制章，作為範圍限定的陰性或混合結果 |
| M-G2 | 預註冊的 Δ 的 CI 下界 > 0 → 範圍限定的方法增量（known-method application） | 照實報告 |

## 9. 授權與不做的事

- **本文件不授權**任何執行。M-G0 需要 Reviewer 核對，以及 owner 授權 kuo token cache 的讀取。依 Reviewer 6704543487，Issue #60 的開放探索政策仍然有效，但本輪依 owner 指示只做審查。
- 不開新的 memory 參考選擇或聚合公式；不重跑 k1/k3；不把已讀資料當確認集；不合併 PR #66。

## 10. 自審

- [x] 沒有預設 memory：區分了「參考集／聚合」（已窮盡）與「度量」（未觸碰）。這是由 repo 搜尋與實驗清單得出，不是假設。
- [x] 沒有因 GIR 失敗而否定 readout：readout 保留為第二順位，並列出三個未測子問題。
- [x] 不把監督 probe 與無監督距離當同一 estimand（Q3 只作動機）。
- [x] 反方論證包含直接先例與污染失敗模式，並轉成可否證的預測（H-G3）與對照（Wx、C）。
- [x] 第一步是 label-free 閘門，可以在讀標籤前判 NO-GO（記取 GIR 的教訓）。
- [ ] Ledoit–Wolf 在 896 維、A3 每條約 5,625 個 token（25 窗 × 225）下的條件數尚未檢查；若病態，需在封存前以合成資料確認數值穩定。這是工程前置，不是調參。

## 11. 補充：與 `VIT4TS_REDESIGN_PROPOSAL.md`（main）的關係（append）

該提案的 R1–R8 中，沒有任何模組是比較度量，所以 M-G 不重複。另外兩個模組與本評估相關：

- **R4（局部性較好的 backbone，例如 DINOv2＋registers）** 與 O1（背景 outlier token）同源。M-G0 的 i3 可以先以 label-free 方式量測 outlier token 是否集中在背景，作為 R4／O1 的前置證據。i3 只作描述，不作 gate。
- **R5（寬畫布：解耦時間解析度與上下文）** 是 readout／尺度線上最強的競爭方向：
  - **支持它的新證據：** P0-C Addendum 1 顯示讀出寬度固定在像素上，所以提高 px／點而保留 240 點上下文，理論上能同時取得 w28 的定位與 w240 的脈絡。
  - **列為第二順位的理由：**
    1. 它需要更換 backbone（DINOv2）或內插 CLIP 位置嵌入，這兩者都會同時改變特徵，與 E-ENC、E-LAYER「換特徵就有 family 反轉」的教訓混淆；
    2. 需要大量新 encode，也需要先查新（R5 原文的要求）；
    3. 主要收益仍在 |diff| 領先的點族。
  - 若 M-G0 判 `MG_NOT_IDENTIFIABLE`，建議 owner 在「R5 查新＋最小合成可辨識性檢查」與 readout backlog 之間選擇。

## 12. 修訂指標（append，2026-11-07）

Reviewer 第四輪（6704708378、6704713728）接受 M-G 方向（`MG_DIRECTION_GO`），但要求修訂 M-G0。§6.1 的 M-G0 草稿與其 pooled-median 閘門**作廢**，由 [`MG0_PROTOCOL_v1.md`](MG0_PROTOCOL_v1.md) 取代。§0、§3、§4 中「已窮盡」、「repo 0 筆」與 2609.03826 的措辭，以該檔 §6 的收回與降級為準。
