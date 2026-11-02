# ViT4TS / VLM4TS 異常偵測：獨立技術與研究路線審查報告

> **2026-10-27 E-ALIGN 執行後的更正（原文保留於下，未改寫）**
> 1. Part 8 的 Stage 0 依預登記判為 `E_ALIGN_STOP_NEGLIGIBLE`（w240 raw 中位偏移 −2.0；預測的 [−12, −3] **未成立**）。偏移方向一致（83/100 條序列 <0；w28 為 −1），但量級小於本報告的合成模型。
> 2. 探索性 Stage 1（Amendment 1）：修正 D1 後，A3 w240 raw AP +0.050（90/100），w28 +0.183（20/20）。本報告預測 w28「改變 <0.02」**錯誤**。
> 3. **N1／Part 1 RC1 中「G1 增益混雜 bug、不能當時間尺度證據」屬過度推論。** bug 同時壓低了兩個尺度；修正後 w28 對 w240 的差距擴大（pilot20：0.217 → 0.388）。G1 的尺度效應是穩健的。
> 4. D2（因果 EWMA 抵銷 D1）在真實資料上得到探索性支持：單修 D1 時 M2 −0.032；D1 加 zero-phase 平滑時 M2 +0.052、α=.01 FP 28→21。
>
> **PR #37 審查後修訂（2026-10-27）**
> 5. 本報告中的「D2／抵銷」應讀為「**D1 × 因果平滑的交互作用**」。因果 EWMA 是有意的單側濾波；雙向平滑也會改變雜訊結構與峰寬，所以「延遲補償」這個機制沒有被唯一辨識。
> 6. 本報告引用的跨論文數字（TSB-AD VUS-PR、Wu & Keogh）只作量級參考。「ViT4TS 被非視覺方法壓制」必須等同 split、同指標的基線跑完才能成立，目前為 NOT_ASSESSED。
> 7. GX 的 rank 分析只保留「rank 不穩定」這個觀察。在 n=4 下，「matching 能恢復 rank」和「matching 不能恢復 rank」都不成立；FIXED 下的 GX 為 NOT_ASSESSED。
> 詳見 [../e_align/E_ALIGN_RESULT.md](../e_align/E_ALIGN_RESULT.md) 與 [../VIT4TS_REDESIGN_PROPOSAL.md](../VIT4TS_REDESIGN_PROPOSAL.md)。


- 審查日期：2026-10-27
- 審查錨點：`kuo1234/time-series-research-discovery@main = bf848e8ad3566e84909b9ac536e3156795ea7c23`（於 workspace 重新 clone，未動你的本機 checkout）；上游 `ZLHe0/VLM4TS@0be0fc57112debc488b646202884547465d4a0fa`（論文時期）。`harmonic_aggregation`／`make_mask` 已核對 HEAD `8ab8c16` 為同款。
- 審查性質：**桌面審查**。0 GPU、0 ViT 權重載入、0 image forward、0 pilot 重跑、0 訓練、0 讀取 Yahoo/NAB 原始序列或 GT、0 修改 repo／Issue／PR。你的需求清單「可以」一欄後半段（執行 GPU、載入權重、重跑 Pilot、讀 GT、訓練、修改結果）與文末「不要自動實作、訓練或執行新的 Pilot」相衝突，我採保守解讀，全部視為**不執行**。
- 允許且有執行的計算：(i) 以**未修改的上游原始碼**（ast 抽取）在 CPU 上對合成 token 做代數／幾何檢查；(ii) 從 repo 已提交的 label-free 衍生 JSON/CSV 重算數字。
- 本報告由主審查者撰寫，另有三個平行子審查（決策層回顧、時序側文獻、影像 AD 側文獻），其限制已逐條繼承到本報告（見附錄 B）。
- 證據標籤：**CONFIRMED / SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED / PLAUSIBLE / UNVERIFIED / CONTRADICTED**。

---

## Part 1 — Executive Verdict（一頁）

**真正卡在哪裡。** 整條 O1 線（G1→G2→H3–H5→S1/S2→GX）幾乎都在**決策與後處理層**花力氣：選哪個窗、要不要重查、如何採納 Fine 告警、怎麼平滑。但限制品質的因素主要在更底層，有三處。

1. **分數圖的時間定位能力**。token 格是 W/15 點，再加上一個**先前沒被當成問題的上游移植 bug**。
2. **記憶的表示方式**。memory 是單一合成的逐位置 median prototype。
3. **評估情境本身**。A3 是一階差分就能解的點尖峰資料；NAB 只有 11 條序列；決策層的實驗只用 5 條反覆探索過的 A3 序列。

**最可能的 3 個根本問題（依證據強度排序）**

1. **RC1 — 上游 `harmonic_aggregation` 的 off-by-one，使 Large/Mid 圖相對 Patch 圖早一個 patch。**
   - 成因：`make_mask` 用 0 基 ID（`arange(0,N)`），卻保留 `isin(idx+1)`。它是從 `zqhang/Accurate-WinCLIP-pytorch` 移植時引入的，原碼用 1 基 ID 搭配 `idx+1`。
   - 量級：w240 時一個 patch 等於 16 個時間點；w28 時約 1.8 點。
   - CPU 模擬（全流程、上游原碼）：w240 拼接後的峰位中位偏移為 −7 點，修正後為 0；w28 為 −1 點。
   - 這個機制**同時預測**三件事：G1 的 A3 增益主要是「定位」（容差診斷 0.13→0.46）；EWMA 對 w240 有利、對 w28 不利（G1：w240 AUPRC 0.065→0.081，w28 0.310→0.146）；H5 的 branch 分歧 d(t) 帶有決定性偏差。
   - 狀態：偏移的存在 **CONFIRMED**；它對真實分數的貢獻 **SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED**。
2. **RC2 — 表示層不適合點異常，且沒有和非視覺方法比過。**
   - w240 時 1 px/點的線寬遠小於 16 px 的 patch；CLIP 末層 token 的局部性弱；影像也沒做 CLIP 正規化。
   - 整個 O1 的 must-beat 清單**只有選窗器**（ACF、AutoPeriod…），**沒有任何非視覺偵測器**。
   - 文獻對照：Yahoo A3 有 98% 可用一行式解（Wu & Keogh TKDE 2021）。TSB-AD 的 YAHOO 子集上，凍結預測器 TimesFM 的 VUS-PR 為 0.813、Matrix Profile 0.435；VETime 重跑 ViT4TS 約 0.316（子集與設定不同，僅作量級參考）。
   - 狀態：**CONFIRMED**（流程缺口）。
3. **RC3 — 決策層的輸入是未校準的表示層量，而且統計檢定力不足。**
   - 83 個 verify 候選只有 1 個的增益勝過 `G_new`；`τ_raw` 在 Fine 分數上約等於中位數（0.65/1.01/1.11/1.02/0.96），不是 1% 尾端。
   - rank≥0.9 等於「25 個時點中的前 3 名」，所以每個 view 至多約 1 個 component 能過。
   - n=5 的 A3 被 H3/H4/H5 反覆使用。
   - 狀態：**CONFIRMED**（結構性）。

**是否一直在錯誤層級優化？** 大致是。唯一有穩定正證據的決策層成分，是 coarse→K10 選窗（覆蓋率 0.531，隨機 0.165）。H5 的可靠度閘門、S1 的告警算子、H4 的聚合，都是在拿表示層的缺陷當決策輸入，或在補償它。

**GX 的關鍵判定。** 「PAD query 配 FULL memory 分數大幅偏移、query 和 memory 同渲染後就縮小」這個結果，本質上是 **train/test 前處理不一致的操弄檢查（manipulation check）**，不是新研究問題。理由有三：上游的 query 與 memory 本來就永遠同渲染；影像 AD 的同一 resize/crop 是事實標準；「matched 之後排序仍不穩」的證據，在我重算後不成立（理由見 Part 3.4）。

**ViT4TS 是否仍值得當主線？** 不值得當「效能優化」主線。在兩個資料情境下，它都被簡單的非視覺方法壓制：點異常輸給 TSFM 殘差和差分，長事件輸給 Sub-PCA、POLY、Matrix Profile。它可以保留為「**受控機制研究**」的對象，但必須先通過 Part 8 的分辨實驗。

**Image AD 是否值得轉向？** **現在不值得。**
- GX 的現象可遷移性很弱，原因已在上面說明。
- 2026 年影像側的「reference 可靠度／對齊／污染」已高度擁擠。
- 能找到的缺口都很窄，而且很可能被 reference 端增強吸收。

**最推薦的下一個動作。** 只做一件事：**E-ALIGN（Part 8）**，用來分辨「G1 增益主要來自時間尺度」和「主要來自上游定位 bug 加上 token 量化」。
- Stage 0：用既有 Phase R 分數算 A3 事件的帶號峰位偏移。0 次 encode。
- Stage 1：單一索引修正後重跑 w240，約 3,000 次 forward，GB10 上約 7 分鐘。
- 結果將決定 O1 的前提是否成立，以及 G1 以後所有比較要不要重新建立基準。

---

## Part 2 — Source-Level Architecture Audit（原始 ViT4TS vs 我們的改動）

### 2.1 Raw TS → Final Prediction 逐段地圖（`0be0fc5`）

| # | 階段 | 輸入→輸出 | Source（file:line） | 理論假設 | 丟失資訊 | 放大雜訊 | scale/position/distribution 依賴 | 是否合理 |
|---|---|---|---|---|---|---|---|---|
| 1 | 去趨勢＋全域 min-max | x[0:T] → [0,1] | `preprocess.py:20-49`（`detrend` L38、min/max L41） | 線性趨勢是 nuisance；全序列共用 y 尺度 | 線性趨勢；**振幅解析度取決於全序列最大偏差（常是異常本身）** | 不放大 | **依賴異常幅度**（非因果、離線）：一個大尖峰會把正常變異壓到少數像素列 | 共用 y 尺度讓 query 與 memory 可比，**合理**；但它依賴異常，需揭露 |
| 2 | 切窗 | [0,1] 序列 → W=240、stride=W/4=60 | `preprocess.py:198-206`；`draw_image.py:175-` | 局部形狀足以判斷 | 尾端 <stride 點不進任何窗（之後線性外插） | — | 窗長決定 token 時間解析度 W/15 | stride=W/4 造成 4 重疊，見 #11 |
| 3 | 線圖渲染 | 窗 → 240×240 RGB PNG（白底、黑線 1pt、`ylim(0,1)`、外框 spine） | `draw_image.py:110-140`；CLI `markersize=0.1`（`preprocess.py:302`） | 線圖保留形狀 | w240 時 1 px/點，**單點尖峰約 1–2 px 寬，遠小於 16 px patch** | 抗鋸齒 | **畫布固定為正方形**：px/點 × 可見點數 = 240（解析度與上下文綁死） | 固定 y 是對的；正方形畫布是**可改的設計選擇**，不是物理限制 |
| 4 | 張量化 | PNG → `ToTensor()` [0,1] | `draw_image.py:152` | — | — | — | **沒有 CLIP mean/std 正規化**：對比只剩約 0.27 倍並帶常數偏移（子審查算術） | 偏離 CLIP 慣例；影響量未測 |
| 5 | 編碼 | 影像 → 225 個末層 patch token（896-d；open_clip ≥2.24 時已過 `ln_post`、未投影） | `clip_vision.py:98-`；`open_clip` 版本未釘 | 末層 patch token 具局部語意 | 文獻指出 CLIP 末層 token 的局部性弱、混入全域脈絡（SCLIP、ClearCLIP、Registers） | 白底大面積的低資訊 token 可能帶全域內容 | **位置嵌入＋全域注意力**：背景與絕對位置改變會影響所有 token | 換層／換 backbone 是已知做法 |
| 6 | Large/Mid | patch token → 3×3／2×2 **平均池化** token | `clip_vision.py:33-34,38-56` | 等同 WinCLIP 視窗嵌入 | **不等於** WinCLIP：WinCLIP 會對視窗子集重新前向；這裡 L/M 只是 P 的低通版 | — | — | 論文有聲明「pooling」，但與 WinCLIP 不等價這點未討論 |
| 7 | Memory | 同序列**所有窗（含 query 本身）**的 token → **逐位置、逐維 median** → 225/196/169 個合成 prototype | `model_utils.py:62-101`（median L101）；`vision_inference_subproc.py:44` | 多數窗正常（median 抗污染） | **把所有正常模態壓成一個合成向量**（不是任何真實 token），相位多樣性因此消失 | 少量樣本時 median 變異大（M12） | **轉導式**：用到未來資料；依賴窗內容「同 index 對齊」的假設（線圖在相位漂移下不成立） | twin-freak 抗性**有道理**；單一 prototype 是 WinCLIP+（全 patch 記憶）的**退化版** |
| 8 | Few-shot 比對 | query token × prototype → `0.5·min(1−cos)` | `model_utils.py:103-111` | 跨位置最近鄰提供平移不變性 | 只有 225 個位置可匹配 | — | 跨位置 min 是關鍵：論文 Table 3（Yahoo）aligned 0.514 < row-wise 0.565 < cross 0.671 | **合理，應保留** |
| 9 | L/M 還原到 patch 格 | 視窗分數 → 15×15，用 harmonic mean | `model_utils.py:43-59`（**`isin(idx+1)` L51**；0 基 board L26） | 覆蓋該 patch 的所有視窗做調和平均 | — | — | **L/M 圖整體早一個 patch；第 14 欄換列取下一列第 0 欄；(14,14) 為 0/0=NaN** | **移植 bug**（Part 2.2 D1） |
| 10 | 融合→像素 | (L+M+P)/3 → `nan_to_num` → bilinear 240² → 每欄前 25% 列取平均 | `vision_inference_subproc.py:77-84`；`model_utils.py:266-290` | 三分支等權；前 25% 列可抓到線所在的列 | 2D→1D；右下角 token 被強制為 0 | 前 25%（60 列，約 3.75 token 列）**混入空白列 token** | 對垂直位置敏感 | 算術融合可接受；**分支錯位**使融合峰變寬並偏移 |
| 11 | 拼接 | 每窗 240 px 向量 → 以 step=W/4 px 平均重疊 | `model_utils.py:293-335` | 4 重疊平均降噪 | — | — | stride 60 px 不是 16 的倍數 → 每個時點在 4 個窗中落在 4 種 patch 相位（0/4/8/12 px），**對稱的量化誤差會被平均掉**；但 L/M 的偏移方向一致，**不會**被平均掉 | **合理** |
| 12 | 像素→時間 | 長度 L 向量 → `linspace` 線性映射到 covered length，尾端線性外插 | `evaluation_utils.py:133-180` | 像素均勻代表時間 | 尾端外插 | 外插可能放大 | w28 時 px/pt 為 8.57 vs 窗內 8.85，誤差 ≤0.53 點（已知） | 可接受 |
| 13 | 門檻 | EWMA（**因果**，span=⌊0.01T⌋）→ μ+zσ（全序列）→ 連續區間 | `evaluation_utils.py:5-100`（ewm L52、`norm.ppf` L55） | 分數近似高斯、平穩 | **因果 EWMA 讓峰延後約 (span−1)/2 點**；單點峰高約剩 2/(span+1) | — | **span 綁在 T，不綁事件尺度**；高斯假設不成立 | 工程旋鈕 |
| 14 | 評估 | 偵測區間 vs 真值區間 → pooled TP/FP/FN，α∈{0.1,0.01,0.001} 取最大 F1 | `evaluation_utils.py:291-318`；`evaluation.py:150-170` | — | — | 長事件被切成多段時 TP 膨脹（已證實） | 不限 α 時 F1 對任何偵測器退化為 1（已證實） | 協定層問題（已記錄） |

**Temporal 與 spatial scale 是兩個不同概念（確認）。** w240/w28 是時間窗長度，屬於前處理。L/M/P 是同一次前向的空間池化，屬於 backbone 後處理。兩者在時間軸上的效果會交互，因為一個 patch 的時間寬度等於 W/15。所以 RC1 的偏移在 w240 和 w28 下的時間量級相差約 8.6 倍。

**原始 Memory 與 M12 不同（確認）。**
- 上游：用該序列**全部窗**（w240 時 A3 約 25 個，w28 約 237 個，含 query）取 median。
- M12：在候選聯集 ±3 之外，以固定 seed 抽 12 個窗後取 median。12 個樣本的 median 變異約為 237 個時的 20 倍（高斯量級估計，PLAUSIBLE）。
- G2-P0 顯示：在 5 條 A3 上，局部 raw AP 對這個差異不敏感；但逐窗 argmax 一致率只有 0.80–0.82。

**Source scoring 的 NaN／support 語義。** 官方路徑在**融合後**才做 `nan_to_num`，所以 (14,14) 的融合 token 被設為 0，L/M 最後一欄改取下一列的內容。GX 的「FULL 支援 25/28 點」、PAD_RIGHT 的「4/28」，都源自這個結構，不是 renderer 本身的性質。

### 2.2 找到的結構性缺陷（標示是否為新發現）

| ID | 缺陷 | 證據 | 先前是否注意到 | 標籤 |
|---|---|---|---|---|
| **D1** | **L/M 相對 P 早一個 patch，最後一欄換列，(14,14) 為 NaN** | 以上游原碼做 impulse 測試：P 峰在正確 patch 45/45；M 峰在 (0,−1) 41/45；L 峰在 (0,−1) 37/45；其餘都是換列情形。經 fusion→bilinear→top-25% 後，argmax 偏移中位 −15.5 px、重心偏移 −9.2 px（[harmonic_shift_check.py](checks/harmonic_shift_check.py)、[結果](checks/harmonic_shift_check.json)）。全流程（拼接＋時間映射）的合成模擬：w240 原碼峰位中位 −7 點（q10/q90 −10.1/−4.0，只有 8% 在 ±3 點內）；修正後中位 0，98% 在 ±3 點內；w28 原碼 −1 點，88% 在 ±1 點內（[stitch_offset_sim.py](checks/stitch_offset_sim.py)、[結果](checks/stitch_offset_sim.json)）。來源追溯：所有使用 `idx+1` 的公開 WinCLIP 重現都用 `arange(1,N+1)`；只有 VLM4TS 改成 0 基卻保留 `idx+1`（影像側子審查 §B.1）。 | **部分**：H5 文件只把它當 NaN support 處理，「Other locations use shifted matching」只提了一句，從未連到 G1 的解讀、d(t)、rank 閘門或 ±1 規則 | 偏移存在 CONFIRMED；對真實分數的量級 UNVERIFIED |
| **D2** | **因果 EWMA 的延遲與 D1 的提前在 w240 互相抵銷** | 同一模擬加上上游 `ewm(span)`：w240 原碼 raw 偏移 −7 → EWMA 後 0；修正版 raw 0 → EWMA 後 +6（[ewma_shift_sim.py](checks/ewma_shift_sim.py)、[結果](checks/ewma_shift_sim.json)）。這預測了 G1 的不對稱：w240 的 M2 > M1（0.081 vs 0.065），w28 的 M2 << M1（0.146 vs 0.310） | **新**：先前把「EWMA 吃掉 w28 增益」歸因於平滑抹峰 | SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED（另一解釋是：平滑對 w240 是降噪、對 w28 是抹峰，見 Part 9） |
| D3 | Memory 是單一合成 median prototype（含 query） | `model_utils.py:101`；與 WinCLIP+ 全 patch 記憶相比（子審查 §B）；論文 Table 5 的 all-pairs 版本 +0.040，但未釋出程式碼 | 已知存在；其後果（相位多樣性被壓縮）**未被檢驗** | PLAUSIBLE |
| D4 | L/M 是池化而非 WinCLIP 式重編碼，與 P 高度相關 | `clip_vision.py:38-56`；三個公開 WinCLIP 重現都做獨立前向 | 已知；但「d(t) 不是不確定性」未被納入 H5 | CONFIRMED（結構） |
| D5 | 沒有 CLIP 正規化；open_clip 版本未釘，token 在 v2.20 為 LN 前、v≥2.24 為 LN 後 | `draw_image.py:152`；open_clip `VisionTransformer.forward`（子審查） | 正規化已知；**版本差異是新發現**（Phase R 環境為 open_clip 3.2.0，即 LN 後） | CONFIRMED（存在）；影響 UNVERIFIED |
| D6 | 全域 min-max 依賴異常幅度 | `preprocess.py:41-45` | 先前只澄清「不是逐窗自動 y 縮放」，**沒有討論它依賴異常** | PLAUSIBLE（未測） |
| D7 | top-25% 列聚合混入空白列 token；在 PAD 下全畫布 median 被空白主導 | `model_utils.py:266-290`；GX 重算：PAD query 的 native 與 supported median 平均差 0.062（FULL 為 0.001） | **新**（對 GX 量測效度的影響） | CONFIRMED（GX 資料） |

**不需要修改、本身合理的設計**：跨位置 min 比對（平移容忍）；query 與 memory 同 renderer；全域固定 y；stride=W/4 的 4 相位重疊拼接；median 的 twin-freak 動機。這些都不該被當成研究目標。

**新穎性守則（遵照你的要求）**：修正 D1、補 D5 正規化、釘 open_clip 版本，都是 **baseline 修正**，不能當成方法貢獻。它們的價值在於：**決定過去的實驗結論，有多少其實來自移植偏差**。

---

## Part 3 — Full Experimental Retrospective

### 3.1 逐階段總表（以勘誤後的有效結論為準）

| 階段 | Hypothesis | Intervention | Baselines | Evidence（關鍵數字） | Failure / STOP | 實際學到的（與不能學到的） |
|---|---|---|---|---|---|---|
| **Phase R** | 論文時期 w240 設定可精確重現 | `0be0fc5`＋中性修補 B1/B2/B6 | 論文 Table 1 | A3 0.6141、Art 0.5455、AdEx 0.6154；9/9 格 ≤0.0005；改為每個真值只算一次後 Art 0.545→0.444、AdEx 0.615→0.583 | PASS | 基準可重現；repo 計數在長事件上會膨脹。**沒有重現**附錄 w28 的 0.906 |
| **G1**（80 條 A3 confirm） | w28 整體設定在 A3 排序上優於 w240 | 只改窗長（240→28；stride 60→7） | w240 | M1 raw 0.0650→0.3101（+0.2451，CI [0.223, 0.266]，77/80）；M2 EWMA +0.064；α=.1 時 FP 81→514；encode 9.48 倍 | PASS（只限 A3） | 「w28 整體優於 w240」成立。**本審查新增**：D1 的移植 bug 讓 w240 的定位誤差約 7–16 點，w28 只有約 1–2 點。因此 G1 的增益**混雜了 bug 修復效應**，不能解讀為「時間尺度」的證據 |
| **G1N**（NAB） | guardrail：w28 不傷 NAB | 同上 | w240 | Art −0.0984（0/6）、AdEx −0.1633（1/5）；segment-matched event AUC 也變差；repo F1 在 Art 上「看起來」+0.12，是碎片膨脹造成 | FAIL | NAB 的傷害是真的（事件層級），但只有 11 條序列、少量事件。成因見 3.3 |
| **G2-D0** | coarse 能指向該細看的窗 | CPU 反事實 | random/uniform/ACF | K10 覆蓋 0.531 vs random 0.165；NAB 上 random ≥ coarse-top-K；ACF 抓到的是週期（24/288） | REFRAME | coarse 是**真的**排序訊號，但 recall 上限約 53%；ACF ≠ 事件尺度 |
| **G2-P0** | 稀疏 memory 不破壞局部增益 | F/FmK/U/UX/H × 12/25 | F | 所有 arm 都 RETAIN；逐窗 argmax 一致 0.80–0.82 | VIABLE（5 條） | memory 子集對局部 raw AP 不敏感，**也可能代表 memory 本身資訊量很低**（缺少跨序列／平坦 memory 對照） |
| **G2-P1** | 用峰寬 gate 避免在長事件細看 | GATE | ALWAYS/RANDK/MAXFUSE | gate 從未觸發（最長高分段 97/169/37 < 240）；RANDK 也傷 NAB | GATE_FAIL | NAB 傷害不只發生在事件內部的窗；設計前沒先查量級 |
| **G2-FC** | focus+context 同時保留定位與上下文 | 非均勻時間軸 | C/PL | A3 top-1%：FC 0.126 vs PL 0.302；NAB ΔM1 −0.033 | STOP | 只否定了**這一種**幾何。**過度推論**：「解析度–上下文取捨只能靠非均勻軸跳出」不成立，改變畫布長寬比／解析度是另一條路（見 Part 7 C2） |
| **H3** | 1% 經驗尾端校準 | 0 實驗 | — | 可用窗 32–34 → rank 解析度約 0.03 | DESIGN_STOP | 純算術結論，對方法品質沒有資訊 |
| **H4** | 平均聚合保住定位 | P5 × 聚合器 | OWNER、S10 | MEAN−OWNER +0.0554（4/5，CI [−0.017, 0.115]）；**RANDOM_OWNER−OWNER +0.165**；P5 只觀測到 18/48 個事件，S10 為 28/48 | SCREEN_FAIL | **「AVERAGING_HELPS」被 RANDOM_OWNER 對照推翻（CONTRADICTED）**；用冗餘視角換掉候選是淨虧損 |
| **H5** | 8+2 的 coverage-vs-verify 加上採納閘門 | 23 arms，400 次付費呼叫 | 23 arms | verify 次數 0/1/0/0/0；J=108；pair=0；fine-added=3；parity 0 | NO_INCREMENT（label 前） | **不是品質失敗**（未測）。STOP 由結構決定：G_verify 在 83 個候選中只有 1 個勝過 G_new；τ_raw≈Fine 中位數；rank 閘門在結構上每個 view 最多約 1 個 component 能過；G3 的 pair 規則有 5/20 通過，所以「0 pair」是樣本量效應 |
| **S1** | 證據守恆／多尺度 SCAN 的告警算子 | C1/C2/C3 | REP/MAX/COARSE × E16/E7/RAW | 最佳同預算為 naive REP+E7（A3 F1 0.566 vs 0.523），但 NAB F1 0.545→0.370、FP 7→27 | NO_NOVEL_METHOD（只限 3 個算子） | 後處理層沒有找到「A3 全拿、NAB 不傷」的算子；E7 與 E16 的優劣隨 α 翻轉 |
| **S2** | label-blind 候選特徵能預測細看效益 | 5 規則 × 1024 子集 Shapley | random | ccon AUC 0.683，但規則−隨機只有 +0.002；勘誤後 exact pooled oracle：A3 +0.095、NAB +0.080（全部來自 AdEx：+1 TP／−2 FP） | NOT_IDENTIFIABLE（只限 5 規則） | headroom 只存在於 K10 動作空間內；agree/fcon/shift 需要先付 Fine 成本 |
| **GX P2** | renderer×memory 幾何的敏感度 | 3×3 G×M，198 次 forward | FULL/FULL | 不匹配時 MAD 0.08–0.14；匹配時 0.006–0.034；四 query 的 Spearman 見 3.4 | REFRAME | **本審查的判定**：matched/mismatched 是操弄檢查；排序不穩的證據不成立（3.4） |

### 3.2 歷史結論中的勘誤與過度推論（含本審查新增）

已由 repo 自行勘誤（以修正版為準）：D0 的「上界」實為 optimistic counterfactual；P0 成本為 1.88 倍（不是 1.44 倍）；reaudit 的 α 網格不是上界，且不限 α 時 F1 退化；S1 的「序列內沒有 label-free 可分訊號」屬過度推論；S2 的 `ORACLE_F1` 是 heuristic，NAB 的「沒有空間」已撤回，agree 的 p 值修正為 0.074；H5 首跑的 TECH_BLOCKED 是 finite 斷言過嚴。

**本審查新增的勘誤**

| # | 原敘述 | 問題 | 標籤 |
|---|---|---|---|
| N1 | G1：「最佳時間尺度與事件尺度相依」／「w28 在 A3 改善排序」作為 O1 的動機 | 沒有控制 D1：w240 的定位誤差一部分是 bug。G1 的增益不能歸因於時間尺度 | SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED |
| N2 | G1／S1：「EWMA 抹除 w28 的尖峰」 | D2 對 EWMA 在兩個尺度上的**方向相反**提供了單一機制解釋；原敘述只解釋了一半 | SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED |
| N3 | H5：d(t)＝三尺度不確定性 | d(t) 含 D1 的決定性偏移與 D4 的池化相關性（決策層子審查 toy：aligned 時 pair 通過率 0.71→0.99） | CONFIRMED（成分存在）；量級 UNVERIFIED |
| N4 | G2-FC 協定 §1.3：「focus+context 是唯一不在『px/點 × 點數 = 240』曲線上的做法」 | 這條曲線來自正方形 240 畫布的選擇，不是 ViT 的必然 | CONTRADICTED（作為必然限制） |
| N5 | GX：「matched memory 讓分數接近，但不保證排序」（TS4 Spearman 0） | 見 3.4：canonical 的 4 個 query 幾乎相等；PAD 的 native median 被空白欄主導；改用訊號支援的 median 後 TS4 為 0.6 | UNVERIFIED（量測效度不足） |
| N6 | GX 位置控制：「5/24 個比較中，位置效應 ≥ 幾何效應」 | 位置控制是把 PAD_LEFT/RIGHT query 配上 FULL 或 PAD_CENTER memory，**把位置和 query/memory 不匹配混在一起** | CONFIRMED（設計混雜） |
| N7 | O1 must-beat 清單 | 只有選窗器，沒有任何非視覺偵測器（MP、差分、TSFM、Sub-PCA） | CONFIRMED（流程缺口） |
| N8 | H4「AVERAGING_HELPS」 | 被 RANDOM_OWNER（+0.165）推翻 | CONTRADICTED |
| N9 | H5「驗證規則過嚴」（若被如此解讀） | G3 的 pair 通過率 5/20（Wilson CI 0.11–0.47） | CONTRADICTED（作為已證事實） |

### 3.3 Phase R／G1：短窗為什麼幫 A3、傷 NAB？

**已有證據支持的部分**
- **A3 的增益主要是定位**。事件 AUC≥0.99 的比例，w240 在 k=0/7/15/30/60 時為 0.129/0.293/0.461/0.676/0.809；w28 為 0.542/0.757/0.772/0.793/0.878（`g2/evidence_diag/a3_tolerance_output.txt`）。w240 的缺口集中在 15 點以內，k=60 時差距縮到 0.07。這與「w240 的 patch 寬 16 點，再加上 D1 早約 7–16 點」的量級一致。
- **NAB 的傷害是真的**（事件層級、只標中心點、各種膨脹寬度下都成立），而且**隨機選的細看窗也會傷**（RANDK）。所以它不是「選到長事件內部」單獨造成的。
- **只看週期不足以解釋**：A3 與 AdEx 的 ACF 週期都是 24，w28 覆蓋的週期比例相同，G1 的符號卻相反（決策層子審查）。

**待實驗的推測**
- (a) **memory 模態塌縮**（D3）：Art 的週期是 288，w28 窗只涵蓋約 10% 的週期；不同相位的窗在高度和斜率上差很多，逐位置 median 合成的 prototype 不像任何真實窗。正常時段因此在某些相位被系統性打高分。可以 label-free 檢驗：看 w28 分數和日相位的相關。
- (b) **上下文不足**：flat-middle、jump 這類異常需要長脈絡。FC 失敗與 RANDK 結果對「這是唯一原因」不利。
- (c) 在 w240，NAB 的寬標籤窗（Art 每條 403 個標記點）恰好和 w240 的寬分數峰相符（評估情境，已部分排除）。

**能否單獨歸因於某一因素？** 不能。G1 同時改變了窗長、px/點、窗數、memory 樣本數（25 vs 237）、每窗事件密度（1.55 vs 0.18），以及 D1 偏移在時間上的量級。

**比動態選窗更簡單的處理**
1. 先修 D1（成本 1 倍），看 w240 自己能收回多少（Part 8）。
2. A3 這類點尖峰，本來就是一階差分或 TSFM 殘差的領域（Wu & Keogh：A3 有 98% 可一行式解；TSB-AD YAHOO 上 TimesFM 0.813）。為這類資料替 ViT4TS 設計選窗策略，價值很低。

**模型是否根本不適合某些 morphology？** 是。
- w240 下**次 patch 級的單點尖峰**：1–2 px 寬的線，落在 16 px 的 patch 裡。
- **只有振幅不同的異常**：全域 min-max 下，正常變異被大異常壓縮。
- **需要長脈絡的上下文異常**：w28 下本就看不到。
- 這三類各有更合適的非視覺方法。

### 3.4 GX / Rendering × Memory：逐題回答

**重算（全部從 `PILOT_ATTEMPT01/result.json`）。** MAD 完全重現：PAD/FULL 為 0.14146、0.11304、0.08422；PAD/PAD 為 0.00678、0.01142、0.03389。之後的額外檢查（[重算表](checks/gx_rank_robustness_recompute.csv)、[噪聲虛無模擬](checks/gx_rank_noise_null.csv)）如下：
- canonical FULL/FULL 下 4 個 query 的 native median：TS2 介於 0.0452–0.0588（相鄰差中位 0.0025，最小 0.0007）；TS4 介於 0.0590–0.0666（相鄰差 0.0012–0.0025）；NAB 介於 0.064–0.161（相鄰差中位 0.024）。**Yahoo 的 4 個 query 幾乎同分**，任何大於約 0.003 的擾動都會重排它們。
- PAD query 的「whole-canvas native median」與「只在訊號支援上的 median」平均差 **0.062**（FULL 只有 0.001）。原因是 PAD 下 240 欄中有 212 欄是空白，排序量測其實大多在比較**空白背景 token**的分數。
- 改用訊號支援的 median 後：TS4 PAD/PAD 的 Spearman 從 0.0 變成 **0.6**；TS2 從 0.8 變成 0.4。結論隨量測方式改變，**不穩健**。

1. **這是不是 query 與 reference 來自不同特徵分布的自然結果？** 是。PAD query 的 token（大片空白加上被壓縮的線）在 FULL memory 裡找不到對應，最近鄰距離就整體上升。任何 NN 記憶法在前處理不一致時都會這樣。
2. **主要來自 ViT patch 位置／注意力嗎？** 部分是，屬 PLAUSIBLE。PAD 改變了絕對位置與背景面積；CLIP 末層 token 帶全域脈絡（SCLIP、ClearCLIP、Registers 的文獻證據）。但 GX 沒有保存 token 特徵，CKA 和 ROI drift 都是 NOT_ASSESSED。
3. **來自 normal memory 代表性不足嗎？** GX 沒有測：它固定了 12 個參考的來源 index，只改渲染方式。
4. **和逐位置 median／matching 有關嗎？** 有關。PAD 下大多數 token 位置是空白，median prototype 幾乎全是空白 token；跨位置 min 讓 query 的空白 token 很容易匹配，所以 PAD/PAD 的 native 分數偏低（TS2 0.022 vs FULL/FULL 0.050）。這是量測現象，不是可靠度的證據。
5. **改變 query 與 memory 的 renderer 後分數變接近，是否只是數學上的自然結果？** **是，近乎同義反覆。** 分數是「到同一表示空間 memory 的距離」。只要 query 和 memory 在同一表示中，正常內容就能匹配到，分數就回到同一量級。殘餘的 MAD（0.006–0.034）只說明不同渲染帶有不同資訊，不說明哪一種較可靠。
6. **如果用正常的 image resize/crop，還會有同樣問題嗎？** 只要 query 和 reference 經過同一轉換，就不會有這個不一致。這是 PatchCore（`mvtec.py` 的 L74–80 共用 `transform_img`）、WinCLIP 系、AnomalyDINO、MuSc、UniVAD 的事實標準（影像側子審查逐碼確認）。上游 ViT4TS 本身也從來沒有不匹配。**真正有意義的問題**是「在一致前處理下，哪種幾何的異常排序比較好」，這需要 GT，而 GX 沒有量。
7. **哪些是 ViT4TS 特有的？** 特有：單一 median prototype、L/M 池化加 D1 偏移、白底線圖、轉導式 memory、全域 min-max。所有凍結編碼器的記憶法都可能有：前處理一致性、位置嵌入與脈絡洩漏、正常模態覆蓋。

**你特別問的那一點：我們是否把一個本來就應該保持一致的 preprocessing 設定，誤認成新的研究問題？** **是。** 「reference memory 渲染一致性／可靠度」這個 reframe（Issue #35 的獨立審查 6436404866）把一個標準要求升格成了研究假說。GX 唯一非平凡、可研究的問題（固定前處理一致時，幾何如何影響偵測品質）根本沒有被量測。GX 的工程價值是真的（198 次 forward、parity 0），但研究結論應寫為：**「前處理不一致會大幅偏移分數（預期之內）；一致時的幾何效果未知」**。

### 3.5 G2／H3／H4／H5：最重要的幾個問題

以下由決策層子審查（[完整報告](O1_decision_layer_retrospective_audit.md)）重算，並經本審查交叉核對。

1. **8+2 的效用不可比（CONFIRMED）。** `G_new` 是一個 28 點新窗的完整 proposal mass。`G_verify` 是重疊子集（最多 21/28）乘上 d·e∈[0,1]，再經 `f>τ` 與有效性篩選。所以 verify 要勝出，需要 `W(k)/W(j)` 大約 12–25 倍。實測 83 個候選只有 1 個勝出；λ=2 時 4/10 個回合會翻轉，λ=5 時 7/10。**一次 verify 是效用縮放的必然結果，不是模型的訊號。**
2. **驗證規則過嚴？** 結構上偏嚴，但並非不可能通過。rank≥0.9 就是「25 個時點的前 3 名」，每個 view 至多約 1 個 component 能過，stable 只有 4/108。G3 的 10 次隨機 verify 有 5/20 個 component 通過，所以 B 的「0 pair」主要是**只嘗試了 1 次**。
3. **三分支差異代表不確定性嗎？** 不是。L/M 是 P 的平均池化（D4），而且有 D1 的固定偏移。d(t) 在「完全一致的訊號」上就已經 >0（toy 中 0.08–0.12；aligned 時為 0–0.04）。
4. **Fine view 缺時間上下文嗎？** 在「view 內相對 rank」的語義上是：28 點內沒有正常基準。但作為 NAB 傷害的唯一原因，被 FC、RANDK 和同週期反號的結果推翻。
5. **coarse 能選到關鍵 fine view 嗎？** 能排序（3.2 倍於隨機），但 K10 的 recall 上限約 0.53；NAB 上不比隨機好。H5 的兩個決策 slot 只影響排名最後的 2 個 anchor（G_new 0.013–0.053），可改動的質量只有約 3–10%，**檢定力很低**。
6. **M12 造成額外分布問題嗎？** 對局部 raw AP 沒有可見影響（P0）。但 `τ_raw` 與 rank 這類 view 內相對量，和小樣本 memory 的交互沒有測過。真正的問題是 D3（median prototype），不是 12 這個數字。
7. **是否把 representation／memory 層的問題放到 decision policy 層？** **H5 的可靠度閘門是**（d、e、rank、τ 都是未校準的表示層量）；**coarse→K10 不是**（它是整條線唯一穩定的正訊號）。

### 3.6 S1／S2：是否過早否決？

- **S1** 只否決了 3 個預登記算子，「score-to-alert 層無解」屬過度概括。但依 D2，這一層的效果很大一部分是**在補償 D1 和 EWMA 延遲**。在修正 D1 之前重開 S1，期望值很低。
- **S2** 只否決了 5 條規則。勘誤後的 oracle（A3 +0.095；NAB +0.080 = +1 TP／−2 FP）只證明 **K10 動作空間內有 headroom**，不代表可以達到。要注意這個 headroom（約 +0.1 F1）的量級，遠小於 ViT4TS 和簡單基線之間的差距（Part 5）。所以就算不理會「過早」與否，**重開選擇性細看路線的期望價值也很低**。
- 結論：兩者都**不是科學上的否證**，但**也不值得在 RC1/RC2 釐清前重開**。

---

## Part 4 — Root-Cause & Causal Evidence Map

### 4.1 根因假說 × 證據

| RC | 層級 | 假說 | 能解釋 | 與之衝突 | 程式碼是否支持 | 直接實驗證據 | 最小檢查 | 更簡單的替代解釋 | 標籤 |
|---|---|---|---|---|---|---|---|---|---|
| **RC1** | Aggregation | D1：L/M 早一個 patch，加上 W/15 的 token 解析度 | G1 A3 增益集中在 ≤15 點（容差診斷）；EWMA 在兩尺度方向相反（D2）；H5 d(t) 偏差；論文 Table 3「去掉 multi-scale」在 Yahoo 為 0.677 > 0.671 | k=60 時 w28 仍較好（0.878 vs 0.809），表示還有定位以外的偵測增益 | **是**（L51、L26） | 無（合成模擬只是假說生成） | Part 8 Stage 0／1 | 對稱 token 量化＋bilinear 模糊（但 4 相位拼接應會平均掉，見 #11） | 存在 CONFIRMED；貢獻 **SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED** |
| **RC2** | Representation／Benchmark | 線圖＋凍結 CLIP 末層 token 對點尖峰的表示天生不利，且沒有和非視覺方法比過 | w240 在 A3 的 M1 只有 0.065；選窗、驗證、告警層都只有小增益；TSB-AD YAHOO 上 TSFM 0.81 | 在 NAB 這類形狀異常上，視覺也許有利基（但已知 Sub-PCA/POLY 為 0.44–0.48，而 VETime 測到的 ViT4TS 約 0.26，provisional） | 是（L26-L111、draw_image） | 無同管線的原始值／像素對照 | 同管線替換編碼器（Part 7 C1） | — | 流程缺口 CONFIRMED；表示不利 PLAUSIBLE |
| **RC3** | Memory | D3：單一 median prototype，正常模態被壓縮 | NAB w28 的傷害（RANDK 也傷）；論文 Table 5 all-pairs +0.04；P0 對 memory 來源不敏感 | P0 在 A3 上 memory 子集不傷 | 是（L101） | 無 | label-free：w28 分數與日相位的相關；flat／shuffle／跨序列 memory 對照 | memory 根本不是瓶頸（分數主要反映 token 本身的「不尋常」） | **PLAUSIBLE** |
| **RC4** | Representation | CLIP 末層 token 局部性弱、沒做正規化、白底背景主導 | GX 不匹配時的大偏移；PAD 下空白欄主導；位置敏感 | 未在這個 checkpoint 上量測 | 部分（L152） | 無 | token 局部性探針（擾動一欄，看 token 變化擴散多遠）；中間層或 DINOv2 對照 | — | PLAUSIBLE |
| **RC5** | Scoring | EWMA span 綁在 T、高斯 μ+zσ、coarse τ 直接用於 fine | S1 span 翻轉；τ_raw≈中位數；raw→EWMA 增益流失 | — | 是 | 有（S1、H5 view_stats） | — | 一般性的校準問題，屬工程旋鈕 | **CONFIRMED** |
| **RC6** | Decision | H5 的閘門建立在未校準量上 | 1/83；4/108；只有 1 次 verify | G3 5/20 顯示規則可通過 | 是 | 有（action trace） | — | — | **CONFIRMED（結構）** |
| **RC7** | Evaluation | A3 很容易、NAB 的 n 太小、α=.01 計數極小、5 條 A3 被反覆探索、F1 退化 | guardrail 的結果取決於 1 個事件左右；S2 的 NAB oracle 只是 +1 TP | — | — | 有（各結果檔） | 改用 A4（未讀）與 TSB-AD 子集 | — | **CONFIRMED** |

**被推翻或不成立的假說**
- 「NAB 傷害的唯一原因是上下文不足」：CONTRADICTED（FC、RANDK、同週期反號）。
- 「H4 平均聚合是有效機制」：CONTRADICTED。
- 「pair 驗證規則不可能通過」：CONTRADICTED。
- 「memory 被異常污染」：CONTRADICTED（先前以標籤檢查：逐位置污染 2–12%，遠低於 median 的 50% 崩潰點）。
- 「w28 窗逐窗自動 y 縮放」：CONTRADICTED（程式碼）。
- 「matched memory 不保證排序」：UNVERIFIED（量測效度不足）。

### 4.2 你提的根本問題

**我們是否一直在補救凍結 ViT 對時序線圖的表示問題，而不是直接選擇更適合的模型或特徵表示？**

**答案：是，而且證據具體。**
1. G1 用 9.48 倍的 encode 換回「時間定位」。這個能力原始值天生就有，而且其中一部分可能只是 D1 bug 的代價。
2. G2→H5 全部是在設計「怎麼在 ≤2 倍預算下局部付得起 w28」，也就是**為表示層缺陷支付決策層成本**。
3. S1 在調 EWMA span，實質是在找和 D1/D2 偏移相抵的平滑量。
4. GX 在測渲染幾何，結果是一致性操弄檢查。
5. 整條線**沒有一次**和 Matrix Profile、差分、TSFM 殘差、Sub-PCA 比較過；而外部證據顯示，它們在 A3（點）與 NAB（長事件）兩個情境都明顯領先（Part 5）。

---

## Part 5 — Recent Literature & Novelty Audit（機制層級）

完整的引用表、閱讀深度與程式碼路徑見：[時序側子報告](vit4ts_ts_side_literature_audit.md)、[影像 AD 側子報告](image_ad_literature_audit.md)。以下只列影響判斷的機制要點；preprint 都另外標示。

### 5.1 時序側

| 方法（來源） | 機制要點 | 與 ViT4TS 的關係 | 已處理的限制 | 對我們的含意 |
|---|---|---|---|---|
| **VLM4TS/ViT4TS**（arXiv 2506.06836；AAAI 2026） | 見 Part 2；Table 3（Yahoo）：cross-patch 0.671、無 multi-scale 0.677；Table 5：all-pairs +0.040（未釋碼） | 本體 | — | 作者自己的消融已暗示 L/M 分支在 Yahoo 沒有幫助 |
| **Matrix Profile／DAMP／MMPAD**（stumpy；DAMP KDD 2022；MMPAD arXiv 2604.02445） | 原始值子序列的 1-NN 或 k-NN，加 exclusion zone；MMPAD 在 TSB-AD-U 的 VUS-PR 為 0.440 | **ViT4TS 是「在 CLIP 特徵上、對單一共識窗的 1-NN」**；all-pairs 的 median-over-j 對應 rank≈J/2 的順序統計量；MP 用 rank 1，MMPAD 用 k=5 | twin-freak（DAMP/MMPAD）；多長度（MERLIN/MADRID） | ViT4TS 沒有和 MP 比過；Orion 本身有 MP 的 YAHOO-A3 管線 |
| **TSB-AD**（NeurIPS 2024 D&B；`TheDatumOrg/TSB-AD@303dffb` 衍生表） | YAHOO（30 條）：TimesFM 0.813、Chronos 0.795、MP 0.435、Sub-PCA 0.137；NAB（23 條）：POLY 0.484、Sub-PCA 0.436、MP 0.317 | 情境決定對手：點異常 → TSFM 殘差；長事件 → 子空間／discord | — | **任何 ViT4TS 改良在 A3 上都必須和 TSFM 殘差、差分比；在 NAB 上必須和 Sub-PCA、POLY 比** |
| **Wu & Keogh**（TKDE 2021，arXiv 2009.13807） | Yahoo A1–A4 一行式可解比例 65.7/97.0/98.0/77.0%；另有標註錯誤、run-to-failure 偏差 | A3 本質上是一階差分尖峰 | — | 在 A3 上優化 ViT4TS 的學術價值很低 |
| **VETime**（arXiv 2602.16681，NeurIPS 2026，訓練式） | 1D＋2D、ACF 摺疊、合成資料預訓練；Table 2 中它重跑的 ViT4TS：YAHOO 31.63、NAB 25.78（VUS-PR，224/56 設定，**無程式碼，provisional**） | 直接競爭者（訓練式） | 點／上下文兩難（靠訓練） | 視覺在 YAHOO 只貢獻約 +4（TS encoder 單獨為 84.41） |
| **VisionTS／ViTST／TimesNet／KALEIDO** | 渲染與摺疊幾何；KALEIDO（2610.04786，預測）把 fold geometry 當作可混合的軸 | 渲染設計 | 正方形摺疊；穩健性證據都來自微調 | **凍結編碼器＋零樣本 TSAD 的幾何敏感度，幾乎沒人研究（除了 GX）** |
| **VisAnomReasoner／MLLM4TS／TAMA／VisualTimeAnomaly** | 提示式或 SFT 的 VLM | Stage 2 方向 | — | 高度飽和；VisualTimeAnomaly 結論：MLLM 擅長粗粒度，點異常則是傳統方法較好 |

### 5.2 影像 AD 側

| 方法 | 前處理（ref vs query） | 記憶／匹配 | 處理幾何失配的方式 | 含意 |
|---|---|---|---|---|
| PatchCore（CVPR 2022；`patchcore-inspection@fcaa92f` `mvtec.py` L74-80） | **同一** Resize→CenterCrop→Normalize | 全 patch＋coreset，kNN | 局部鄰域聚合 | 同前處理是標準做法 |
| WinCLIP+（CVPR 2023）／Accurate-WinCLIP（`zqhang@eef4f8c`） | 同一 `preprocess`（含 mean/std） | **全 patch**記憶；視窗是**重新前向** | — | **ViT4TS 是它的退化移植版**（median、池化、沒有正規化、off-by-one） |
| AnomalyDINO（WACV 2025；`dammsi@b9d1c26`） | 同一 `prepare_image`；**只對 reference 做旋轉增強** | DINOv2 patch kNN，取前 1% 平均 | reference 增強 | 最強的簡單基線（MVTec 1-shot 96.6） |
| MuSc（ICLR 2024）／ReMem（CVPR 2026 Findings，只讀摘要） | 同一 | **轉導式**：用其他測試影像互評 | — | ViT4TS 的 all-pairs 結構上就是 MuSc 的 MSM（MuSc 取最小 30% 區間平均，ViT4TS 取 median），且**沒有引用 MuSc** |
| RegAD／GraphCore | 同 resize＋配準／旋轉不變 | — | 配準、不變特徵 | 幾何失配已有成熟解法 |
| RAD（ICML 2026，PMLR v306 zhang26ck） | 同一 | 先用 CLS 檢索相容 reference，再在 ℓ∞ 半徑 ρ 內做 patch 匹配 | 空間容忍 ρ（依資料集調整） | 「全域檢索＋空間條件」是任何影像側新提案最接近的競爭者 |
| 2610.18295（preprint） | **只對 test 端 zoom-out** | normal-reference 方法 | 不和 normal 比較 | 和 GX 最接近的證據：AUROC 下降 9.7–34.1 點 |

**飽和與開放**
- 時序側飽和：選窗（距離側）、VLM 驗證層、多變量視覺表示、點異常（被 TSFM 主導）。
- 時序側開放：凍結編碼器的渲染幾何敏感度；ViT4TS 和非視覺方法的受控比較（**沒有任何已發表的比較**）。
- 影像側飽和：patch-kNN＋coreset、換更強的編碼器、旋轉增強、轉導式零樣本、記憶污染。
- 影像側開放（窄）：FOV／zoom 不對稱失配的標準化評測；k≤4 無標籤 reference 選擇（預期偏負，和 S2 同方向）。

---

## Part 6 — Time-Series AD vs Image AD

### 6.1 問題分類

| GX／O1 觀察 | A：TS 渲染特有 | B：凍結 backbone 的一般表示限制 | C：記憶匹配的通用可靠度 | D：真正的影像 AD 失敗模式 |
|---|---|---|---|---|
| PAD query × FULL memory 的大偏移 | ✓（空白畫布、1 px/點） | 部分（token 脈絡洩漏） | ✓（**前處理不一致，標準做法已避免**） | ✗ |
| matched 後的殘餘 MAD | ✓（不同幾何帶有不同資訊量） | — | — | ✗ |
| D1 off-by-one | ✗（屬 WinCLIP 移植實作；用這份程式碼做影像也會中） | — | — | ✗（實作 bug） |
| median prototype（D3） | ✓（相位漂移使「同 index 對齊」不成立；MVTec 的物件大致對齊） | — | ✓（但 WinCLIP+／PatchCore 的全 patch 記憶已解決） | ✗ |
| 末層 CLIP token 局部性（D5/RC4） | — | ✓ | — | 已被 AnomalyCLIP／APRIL-GAN（中間層）、DINO 系處理 |
| 位置／背景敏感 | ✓（白底占大多數） | ✓ | — | 部分（2610.18295 zoom；2610.11489 O2I） |

**判定**：GX 的主要現象落在 **A＋C（標準做法已解決）**；能遷移到 B 的部分，已有成熟對策；D 類（真正影像 AD 的失敗）在 GX 中**沒有證據**。

- **真實影像是否有同一種 mismatch？** 只有在故意讓 query 的 FOV／zoom 和 reference 不同時才有（2610.18295）。標準基準的幾何變異小（VisA、MVTec），所以同前處理的慣例可行。
- **PatchCore／AnomalyDINO 是否早已處理？** 是：同前處理、reference 增強、鄰域容忍。
- **只保持幾何一致，有沒有新穎性？** **沒有。**
- **換成 DINOv2 會自然減輕嗎？** **沒有直接證據**。只有局部性優於 CLIP 的間接證據；反證是 AnomalyDINO 仍需旋轉增強、RAD 仍需調 ρ。
- **影像 AD 的 localization 是否更適合驗證這個問題？** 有像素級 GT、受控的 crop/zoom，作為「評測協定」確實較適合。但作為「新 scorer」的論文來源，期望值低。

### 6.2 路線比較

| 路線 | 問題證據 | 新穎性可能 | 計算成本 | 基線競爭 | 建議 |
|---|---|---|---|---|---|
| 繼續 ViT4TS（決策／後處理層） | 弱：H5/S1/S2/G2 均無增量，且多為結構性原因 | 低 | 低 | 極強（TSFM 0.81 YAHOO；Sub-PCA/POLY NAB） | **停止** |
| 改 ViT4TS 的 representation／memory | 中：RC1（D1/D2）、D3、RC4 | 低到中（多數改法是已知的公開做法） | 低（數千次 forward） | 極強 | **有條件**：先做 Part 8；只當「受控機制研究」 |
| 轉向原生 Image AD | 弱：GX 不構成遷移證據 | 低（2026 年擁擠）；只有 D1-FOV、D3-ref selection 等窄題 | 中（MVTec／VisA，單卡） | 極強（AnomalyDINO 96.6、MuSc 97.8） | **現在不轉** |
| **其他：凍結視覺 TSAD 的受控分解／評估研究** | 強：多個缺口（同管線對照缺失、移植 bug、EWMA 抵銷、GX 量測效度） | 中（分析型；同類比較未見發表） | 低（CPU 基線＋少量 forward） | 不需打敗 SOTA，需要乾淨的對照 | **推薦**（Part 7 C1） |
| 其他：從最強的簡單基線出發找限制（例如 TSFM 殘差在長事件上弱、MP 在長或多重異常上弱） | 文獻明確（TSB-AD 分組結果） | 待查 | 低到中 | — | 若 owner 要「方法論文」，比 ViT4TS 更合理的起點（本次未深審，UNVERIFIED） |

---

## Part 7 — Top Research Opportunities（依證據、新穎性、可完成性、價值排序；最多 3 個）

> 誠實前提：我**找不到**一個「只改 ViT4TS 一個機制，就能在公開資料上同時打過簡單基線」且能過新穎性審查的題目。真正的瓶頸不是「研究空間不足」，而是 **ViT4TS 的表示在兩個主要情境下的上限，都低於非視覺方法**。所以排第一的是分析型題目；方法型題目只保留一個，作為 kill-test。

### C1（推薦）

**題目**：凍結視覺編碼器在零樣本 TSAD 中到底貢獻了什麼？——ViT4TS 的同管線受控分解（*What Does the Frozen Vision Encoder Contribute to Zero-Shot TSAD? A Same-Pipeline Controlled Decomposition of ViT4TS*）

1. **既有方法與來源**：ViT4TS（VLM4TS，arXiv 2506.06836／AAAI 2026；`ZLHe0/VLM4TS@0be0fc5`）。
2. **原方法如何運作**：Part 2。
3. **缺陷**：
   - 已確認：D1、D4、D5；論文與後續工作都沒有同管線的非學習特徵對照；沒有和 MP 比較。
   - 待驗證：D3、RC4；CLIP 特徵是否真的優於原始像素或原始值。
4. **具體改動（只動一個機制，即「特徵提取器」）**：窗、stride、memory、比對、聚合、拼接、門檻全部不變，只把 CLIP token 換成 (a) 原始像素 patch（同一張渲染圖的 16×16 灰階向量）、(b) 原始值片段（z-norm），並且以 D1 修正版為主基線。附屬 arm：memory 換成 exclusion-zone 的 k-NN 實例記憶（MP 式），作為 D3 的分辨。
5. **為什麼可能有效（作為研究）**：它直接回答「視覺特徵的價值是否存在」。若 CLIP 不勝過原始像素或原始值，ViT4TS 的增益就應歸給 NN-on-windows 這個框架，而不是視覺。
6. **和近期研究的真正差異**：時序側子審查沒有找到任何已發表的同管線對照，也沒有 ViT4TS 和 MP 在 A3/NAB 上的比較；VETime／MLLM4TS 是訓練式框架。
7. **最強、最簡單的反對基線**：MMPAD（k-NN MP）、TimesFM／Chronos 殘差、`|diff|` 穩健 z、Sub-PCA、POLY（TSB-AD 的超參）。
8. **最小可否證實驗**：A3（或 A4）、NAB Art/AdEx、TSB-AD 的 YAHOO/NAB 子集；主指標為點級 AUPRC 與 VUS-PR（raw 和 EWMA 分開報）。
   - H_C1：在至少一個情境下，CLIP 特徵比原始像素或原始值好 ≥0.05 VUS-PR。
   - 如果所有情境都不成立，結論就是「視覺特徵沒有貢獻」，本身也是可發表的負結果。
9. **公開資料**：Yahoo S5（官方 HF；A4 是保留 confirm 集，需要 owner 同意）、NAB（Orion）、TSB-AD-U（YAHOO 衍生檔需先確認授權）。
10. **算力**：非視覺基線全在 CPU，每條序列秒級；CLIP arm 重用 Phase R，加上修正版約 3,000 次 forward；像素／原始值 arm 用 CPU。總計 GPU 少於 30 分鐘。
11. **放棄條件**：若出現同等規模的已發表受控分解（重新查新），或 CLIP 在所有情境都大勝且勝過 MP/TSFM。後者會讓 C1 失去「負結果」的價值，轉向 C2。
12. **風險**：
    - 新穎性：中（分析型論文的接受門檻較高；需寫成「frozen vision TSAD 的機制審計」，而不是「ViT4TS 不好」）。
    - 可完成性：高。

### C2（方法型 kill-test；只在 Part 8 顯示「修正 D1 後，w240 和 w28 仍有大差距」時才做）

**題目**：以長寬比保持的寬畫布渲染，解耦時間解析度與上下文（*Decoupling Temporal Resolution from Context in Frozen-ViT TSAD via Aspect-Ratio-Preserving Rendering*）

1. **既有方法**：ViT4TS（同上），以及 VisionTS 類的正方形渲染慣例。
2. **原方法**：240 點的窗畫在 240×240 上，每個 token 涵蓋 16 點；縮成 28 點窗可以提高解析度，但會失去上下文（論文自稱 *resolution–context dilemma*，靠 Stage-2 VLM 解決）。
3. **缺陷**：
   - 已確認：G1 在 A3 上 +0.245、在 NAB 上為負，兩者只能二選一。
   - 待驗證：在修正 D1 之後，解析度是否仍是瓶頸。
4. **具體改動（只動渲染幾何／tokenization 這一個機制）**：把 W=240 點畫在 240×(k·240) 的寬畫布上（k=4 時每點 4 px，共 60 個 token 欄）。CLIP 的位置嵌入做 2D 插值，或改用原生支援可變解析度的 DINOv2（作為第二 backbone 對照）。memory 用完全相同的渲染。
5. **為什麼可能有效**：token 只涵蓋 W/(15k) 點，注意力卻仍看得到整段 W。這同時保留了 w28 的定位能力和 w240 的上下文。
6. **真正的差異**：
   - VisionTS 和 VETime 把序列摺疊成正方形；KALEIDO 做多種摺疊的混合（預測任務）；ViTST 用網格。
   - 本次檢索沒有找到凍結零樣本 TSAD 用長寬比渲染（UNVERIFIED，需要專門查新；視覺側 NaViT／FlexiViT 類的可變解析度 ViT 是相鄰先例）。
7. **最強、最簡單的反對基線**：修正版 w28（同等或更低成本）；以及 C1 的非視覺基線。
8. **最小可否證實驗**：A3 pilot20＋NAB 11 條。
   - H_C2：寬畫布 w240（k=4）收回修正版 w28 在 A3 上 ≥50% 的 ΔM1，而且 NAB 的 ΔM1 ≥ −0.02。
9. **資料**：同 C1。
10. **算力**：k=4 時每張圖 900 個 token，注意力成本約為 4–16 倍；每條序列 25 張，約 2–6 小時 GB10，可接受。
11. **放棄條件**：
    - A3 收回 <30%；或 NAB 的傷害和 w28 相當（代表傷害來自解析度本身，而非失去上下文）；或位置嵌入插值的 OOD 使 FULL/FULL 基線本身崩壞。
    - 即使成功，若 A3/NAB 上仍遠低於 TSFM/Sub-PCA，也只能寫成「機制改善」，不能宣稱實用。
12. **風險**：新穎性中低（可能被視為工程技巧）；可完成性中（CLIP 位置嵌入插值有風險）。

### C3（不建議獨立成題，併入 C1 當 arm）

**題目**：ViT4TS memory：從 median prototype 改為 exclusion-zone k-NN 實例記憶（*Feature-Space Matrix Profile Memory for ViT4TS*）。它等於 MP 的 k-NN／exclusion zone 加上 PatchCore 的實例記憶，**新穎性低**；只作為 D3 的分辨實驗保留。

---

## Part 8 — Smallest Next Experiment（只推薦一個；不執行）

**E-ALIGN：上游定位 bug 對 G1 增益的貢獻分解**

**精確的研究假說**
- **H_A**：上游 `harmonic_aggregation` 的 `idx+1`／0 基 board 錯位（D1），是 w240 在 Yahoo 點異常上點級排序差的**重要原因**。只改一個索引（`isin(idx)`），在 1 倍成本下就能收回 G1 的 w240→w28 raw AUPRC 差距（0.2451）的 ≥20%，而 NAB 的變化 |ΔM1| < 0.02。
- **H_0**：D1 的實際影響可忽略（例如被 CLIP 的全域混合淹沒），w240 的缺陷來自 token 解析度、上下文或其他因素。

**Stage 0（0 次 encode；CPU；需要 A3 標籤——Phase R/G1 已經用過，但仍需 owner 授權）**
- 方法：在既有 Phase R w240 的 raw 分數（`_agg.npy` 經 `align_anomaly_vector`）上，對 939 個 A3 事件各取 ±40 點內 argmax 的**帶號偏移**；另外對 EWMA 分數、G1 w28 的分數各算一次。
- H_A 的預先預測：w240 raw 的中位偏移落在 [−12, −3] 點；w240 EWMA 落在 |·| ≤3；w28 raw 落在 [−3, 0]。
- H_0 的預測：w240 raw 的中位偏移 |·| ≤2。
- **判定**：若 w240 raw 的 |中位偏移| ≤2，立即 `E_ALIGN_STOP_NEGLIGIBLE`，不進 Stage 1。

**Stage 1（只在 Stage 0 支持 H_A 時執行）**
- **最小測試集**：Yahoo A3 全部 100 條（修正是無參數的，不需要調任何旋鈕，所以重用探索集的風險很低）＋NAB Art 6 條、AdEx 5 條。**複製集**：Yahoo A4 100 條（從未讀過；需要 owner 確認可以使用）。
- **原始方法與對照（三個 arm 來自同一份 token 快取，額外 forward 為 0）**
  - `ORIG`：上游原樣。必須與 Phase R 的 `_agg.npy` 一致到 ≤1e-4，否則 TECH_FAIL。
  - `FIXED`：只把 L51 改成 `isin(idx, mask_patch)`。
  - `P_ONLY`：只用 Patch 分支（對應論文「去掉 multi-scale」的消融），用來分辨「偏移」和「L/M 平滑本身」。
  - 可選：G1 pilot20 的 w28 `ORIG/FIXED`（4,740 次 forward），預期 FIXED 改變 <0.02。
- **控制變因**：checkpoint SHA、renderer bytes、全窗 median memory、拼接、時間映射、EWMA、門檻、評估器全部相同；open_clip 版本固定。
- **指標**：
  - 主指標：M1 raw AUPRC（macro，series-level paired bootstrap）。
  - 次指標：M2 EWMA AUPRC；容差 k=0/7/15 的 AUC≥0.99 比例；帶號偏移分布；固定 α 下的 F1 與 FP（Orion unweighted 計數）。
  - 衍生量：「收回比例」=（FIXED−ORIG）／（G1 w28 − ORIG）。
- **預期可觀察差異（H_A 成立時）**：ΔM1(FIXED−ORIG) ≥ +0.05；k=0 比例明顯上升；EWMA 偏移變成正值約 +6（D2 預測）；`P_ONLY` 介於 ORIG 和 FIXED 之間，或接近 FIXED。
- **判定（預先固定）**
  - `ARTIFACT_MATERIAL`：A3 的 ΔM1 ≥ 0.05 且 CI 下界 > 0，並且 A4 複製得到 ΔM1 ≥ 0.03、CI > 0。後續 O1 的比較全部以 FIXED 重新建立基準；G1 的「時間尺度」敘述要降級。
  - `ARTIFACT_MINOR`：0.02 ≤ ΔM1 < 0.05。
  - `ARTIFACT_NEGLIGIBLE`（失敗條件）：ΔM1 < 0.02 或 CI 含 0。RC1 降級，G1 的解讀維持原樣，C2 的動機上升。
  - NAB 只描述、不設 gate；預期 |ΔM1| < 0.02。若 NAB 的變化 ≥0.05，代表偏移也影響長事件，需要另外分析。
- **成本**：A3 100×25 + Art 6×64 + AdEx 116 = **3,000 次單 pass forward**（Phase R 為 6,000 次 encode／800 秒，約 0.13 秒/次）→ GB10 **約 7 分鐘**；harmonic 的 Python 迴圈在 CPU 上數分鐘。可選的 w28 arm 再加約 10 分鐘。
- **需要的新實作**：極少。一行索引修改（以 arm 形式存在，不改上游）；重用 G2-P0 harness 的 token 快取與 parity 檢查；Stage 0 是約 50 行的 CPU 腳本。
- **不需要**：新的 gate、seal 流程文件、新資料下載（A4 除外，需授權）。

---

## Part 9 — Red-Team Review（攻擊我自己的推薦）

1. **更簡單的解釋**
   - CLIP 末層 token 的全域混合，可能讓「單一 token 被擾動」的合成模型完全不適用：真實尖峰會擾動整張圖的 token，L/M 的一個 patch 偏移在融合後可能只占很小比例。決策層子審查的 toy 在 L/M 對比被池化稀釋（1/9、1/4）時，融合峰位移是 **0 點**，而我在對比相等時得到 −15.5 px。**真實量級取決於分支對比度，目前不可辨識**，這正是 Stage 0 存在的理由。
   - D2 的 EWMA 不對稱也有替代解釋：w240 的 raw 分數噪聲大，平滑是降噪；w28 的峰很尖，平滑就抹峰。兩者都預測同一方向的 M2−M1，**只有帶號偏移能區分**。
2. **哪些已知方法可直接取代**：TSFM 殘差和差分基線在 A3 上本就遠勝；Sub-PCA/POLY 在 NAB 上本就遠勝。**就算 E-ALIGN 成功，ViT4TS 仍會落後**，所以 E-ALIGN 的價值是**診斷**，不是效能。
3. **我的「創新」是否只是 baseline 修正？** 是。E-ALIGN 明確**不是**方法貢獻；C1 是分析型貢獻；只有 C2 是方法，而且新穎性中低。
4. **即使改善，是否完全沒有論文價值？** E-ALIGN 本身沒有；但它決定 C1 的敘事（「已發表的 ViT4TS 有移植 bug，而且視覺特徵的價值未被控制」），也決定是否值得做 C2。若 C1 的結果是「CLIP 不勝過原始像素或原始值」，屬於負結果型貢獻，發表管道有限（workshop、TMLR、reproducibility track）。
5. **重用 A3 的風險**：A3 已被大量探索。修正是無參數的，降低了「挑結果」的風險，但 confirm 必須在 A4 上做。
6. **什麼新證據最可能讓我改變推薦**
   - Stage 0 的中位偏移 ≈0 → RC1 降級，主推薦改為 C1 的 RC3 分辨 arm（memory 對照）。
   - C1 顯示 CLIP 在形狀型異常（NAB/TSB-AD 序列異常子集）上大幅優於原始像素或原始值，**而且**接近 Sub-PCA/MP → 視覺有利基，C2 與 memory 方法型題目的價值上升。
   - 若在影像側做 D1-FOV 的小實驗（Lit-ImageAD §C-d），發現 ViT 類方法在 query 端 zoom/crop 失配下的退化，**無法**被 reference 端 zoom bank 或 query 端 TTA 收回 ≥80% → Image AD 的研究空間存在，轉向評估才有依據。
   - 若 owner 的實際目標是「工業影像」而非 TSAD，Part 6 的判定不變（GX 不是理由），但路線選擇應從影像側的真實痛點出發，而不是從 GX 出發。

---

## 附錄 A：本審查產出的檔案

| 檔案 | 內容 |
|---|---|
| [harmonic_shift_check.py](checks/harmonic_shift_check.py)／[json](checks/harmonic_shift_check.json) | D1 impulse 測試（上游原碼 ast 抽取、合成 token、CPU） |
| [stitch_offset_sim.py](checks/stitch_offset_sim.py)／[json](checks/stitch_offset_sim.json) | 全流程（拼接＋時間映射）帶號偏移：原碼 vs 修正 |
| [ewma_shift_sim.py](checks/ewma_shift_sim.py)／[json](checks/ewma_shift_sim.json) | D2：因果 EWMA 與 D1 的抵銷 |
| [gx_rank_robustness_recompute.csv](checks/gx_rank_robustness_recompute.csv) | GX 的 MAD 重現、native vs supported 排序、canonical gap |
| [gx_rank_noise_null.csv](checks/gx_rank_noise_null.csv) | 4 個 query 的排序在 i.i.d. 擾動下的虛無分布 |
| [決策層子報告](O1_decision_layer_retrospective_audit.md) | G2/H3/H4/H5/S1/S2 逐段回顧、H5 (a)–(g)、勘誤 |
| [時序側文獻子報告](vit4ts_ts_side_literature_audit.md) | 33 筆參考、MP 對照、TSB-AD 衍生重算、基線清單 |
| [影像 AD 側文獻子報告](image_ad_literature_audit.md) | 30 筆參考、WinCLIP 血統與 off-by-one 來源、(a)–(d) |

## 附錄 B：本審查的限制（繼承子審查的申報）

- 所有合成模擬都是**假說生成**，不是真實分數的測量；D1/D2 的真實量級 UNVERIFIED。
- 決策層子審查：未全讀 `h4_cpu_harness.py`、H4/H5 協定、harness 與測試；Issue #20 的 63 則留言只完整讀了約 12 則；沒有外部查新。
- 時序側子審查：VUS／TSB-UAD 原文被沙盒擋住（vldb.org），未申請；MADRID/GDFlex 只有摘要；VETime 的 ViT4TS 數字無法重現（無程式碼，設定不同）；TSB-AD YAHOO 子集與 A3 的對應未驗證；只對已提交的衍生 CSV 做 CPU 彙總。
- 影像側子審查：多數論文只讀局部段落（alphaXiv 抽取文字）；ReMem、TIP 2026 只讀摘要；`openaccess.thecvf.com` 被擋，未申請；部分會議場合憑 README 判斷；2026-06 之後的條目都是未經同儕審查的 preprint。
- 本審查沒有讀 Issue #20 的全部留言，也沒有在 kuo 上檢查私有快取；任何需要標籤或私有分數的判斷都標為待驗證。
