# ViT4TS-R：以實驗與文獻為依據的架構修正與「縫合式」重設計提案

- 日期：2026-10-27。性質：**設計提案，尚未實作或驗證**（除 R1 有 E-ALIGN 的探索性證據）。

> **2026-10-27 審查後修訂**（PR #37 獨立審查）：
> - R1a、R1b、R1c 改為**分開控制的 arm**，不再是一個必經的修正版 baseline；
> - 「兩個互相抵銷的錯誤」改為「定位 bug × 因果平滑的交互作用」；
> - 跨論文數字只作量級參考，同 split 的基線才是放棄條件的依據；
> - R5 補上 OOD 與成本風險，必須先完成查新。
>
> 原文保留在 git 歷史；逐點回覆見 [e_align/E_ALIGN_REVIEW_RESPONSE.md](e_align/E_ALIGN_REVIEW_RESPONSE.md)。
- 依據：
  - 獨立審查報告：[audit_2026-10-27/ViT4TS_Independent_Research_Audit.md](audit_2026-10-27/ViT4TS_Independent_Research_Audit.md)
  - E-ALIGN 結果：[e_align/E_ALIGN_RESULT.md](e_align/E_ALIGN_RESULT.md)
  - 三份子審查：決策層回顧、時序側文獻、影像 AD 側文獻
- owner 已表示接受「縫合不同論文的優勢來改進原論文」。本提案據此設計，但先講清楚兩點：

**誠實前提**
1. 以下模組**單獨看都不是新方法**（都是已發表的做法或 bug 修正）。若要成為論文，貢獻只能來自 (a) 在這個系統上的受控分析與發現（例如 E-ALIGN 的「定位 bug × 因果平滑交互作用」），或 (b) 少數未被做過的組合，其中最可能的是 R5，但仍需查新。
2. 縫合後的系統，必須在**未讀資料**上和最強的簡單基線比較：Matrix Profile 類（MMPAD）、凍結 TSFM 殘差（TimesFM／Chronos）、Sub-PCA、POLY、一階差分穩健 z。在 Yahoo 點異常上，文獻顯示 TSFM 殘差的 VUS-PR 約 0.8（TSB-AD 子集，僅作量級參考），而修正後的 ViT4TS 遠未達到。**如果縫合版仍輸給這些基線，方法線就該關閉，只保留分析論文。**

## 1. 現行 Stage 1 的問題與證據等級

| ID | 問題 | 證據 | 等級 |
|---|---|---|---|
| D1 | `harmonic_aggregation` 的 `isin(idx+1)` 對上 0 基 board，使 L/M 早一個 patch，第 14 欄換列，(14,14) 為 NaN | 程式碼；E-ALIGN：A3 w240 raw AP +0.050（90/100）、w28 +0.183（20/20） | **CONFIRMED**（存在）；效果為探索性 |
| D2 | 因果 EWMA（有意的單側濾波，非 bug）與 D1 有交互作用；單修 D1 會讓告警變差，機制未唯一辨識 | E-ALIGN：FIXED＋causal 的 M2 −0.032；FIXED＋ZP +0.052、α=.01 FP 28→21 | 探索性、強 |
| D3 | memory 是同序列所有窗（含 query）的逐位置、逐維 median，等於單一合成 prototype | 程式碼；論文 Table 5 的 all-pairs 版 +0.040（未釋碼） | PLAUSIBLE |
| D4 | L/M 是 Patch 的平均池化，而非 WinCLIP 式重編碼；三分支等權算術平均 | 程式碼；E-ALIGN：PONLY 在 A3 最好、在 NAB 最差（−0.070） | 探索性 |
| D5 | 沒有 CLIP mean/std 正規化；open_clip 未釘版（`ln_post` 語義隨版本改變） | 程式碼 | 存在 CONFIRMED；影響未測 |
| D6 | CLIP 末層 patch token 的局部性弱；白底背景主導；位置／背景敏感 | 文獻（SCLIP 2312.01597、ClearCLIP 2407.12442、Registers 2309.16588）；GX | PLAUSIBLE |
| D7 | 正方形 240 畫布使「px/點 × 可見點數 = 240」，解析度與上下文綁死 | G1；E-ALIGN：修正後尺度差距擴大（pilot20：0.217→0.388） | **SUPPORTED** |
| D8 | 線圖對點尖峰、振幅型異常的表示天生不利；沒有原始值通道 | Wu & Keogh TKDE 2021（A3 有 98% 可一行式解）；TSB-AD（TimesFM 0.813、MP 0.435） | CONFIRMED（文獻） |
| D9 | 門檻是全序列高斯 μ+zσ；EWMA span 綁在 T；α 取 max 會退化 | 程式碼；S1；reaudit | CONFIRMED |

## 2. 重設計總圖

```text
raw series ──┬───────────────────────────────────────────────────────────────┐
             │  (R6) raw-value expert: MMPAD-style k-NN discord / TSFM residual │
             │       → per-series rank-normalised score s_raw                  │
             v                                                                 │
  global detrend + min-max (unchanged, offline)                                │
             v                                                                 │
  (R5) rendering: long context, high temporal resolution                       │
       [wide-aspect canvas, e.g. 240 pts → 224×(k·224) px, k∈{1,4,8}]           │
             v                                                                 │
  (R4) frozen backbone with good patch locality                                │
       [DINOv2-B/14(+reg) native variable resolution | CLIP mid-layers 6/12/18]│
       + (R1c) correct input normalisation, pinned library version             │
             v                                                                 │
  (R3) instance memory over OTHER windows with temporal exclusion zone,        │
       rank-k nearest-neighbour statistic (twin-freak robust)                  │
             v                                                                 │
  (R2) branch roles: Patch map localises; neighbourhood (L/M, index-fixed R1a) │
       map supplies extent → label-free max of per-series standardised maps    │
             v                                                                 │
  stitch (unchanged 4-phase overlap) → align (unchanged)                       │
             v                                                                 │
  (R1b) zero-phase smoothing  ──►  (R7) robust threshold (median/MAD or SPOT)  │
             v                                                                 │
  vision score s_vis ─────────────── (R6 fusion) ◄─────────────────────────────┘
             v
  alerts + evaluation (R8: VUS-PR, raw & smoothed AP, fixed-α Orion-unweighted F1)
```

## 3. 模組逐項

### R1 Baseline hygiene（**沒有新穎性**；三個子項是**分開控制的 arm**，不合併成一個必經 baseline）

- 只有 R1a 屬於 baseline 修正。
- R1b 改變任務假設（離線、使用未來資料）。
- R1c 改變預訓練輸入分布。

- **R1a**：`harmonic_aggregation` 改用 `isin(idx, …)`，對應 0 基 board。來源：公開 WinCLIP 重現的 1 基約定（`zqhang/Accurate-WinCLIP-pytorch@eef4f8c`）。
- **R1b**（評分／任務假設的替代方案，只適用離線場景；ORIG 與 FIXED 都要同時報告 causal 與雙向兩版）：用雙向 EWMA（同 span，序列兩端只是近似 zero-phase）取代因果 EWMA；raw 排序評估則不平滑。證據：E-ALIGN post-hoc（A3 w240 M2 0.082→0.134；w28 0.129→0.270）。
- **R1c**：補上 CLIP mean/std 正規化，並釘死 `open_clip_torch` 版本。尚未測試；預期改變特徵，方向未知。
- **否證條件**（每個 arm 各自評估）：A4 上（未讀，預登記）R1 對上 ORIG 的平滑後 AP 增益 <0.02，或 α=.01 時 FP 增加 >20% → R1b 不採用，改用 raw＋其他平滑。

### R2 分支角色化融合（取代等權算術平均）

- **現況**：fused = (L+M+P)/3。E-ALIGN 顯示 P 最利於點定位，L/M 有助長事件。
- **改動**：s = max( z(P), z(LM_fixed) )，其中 z 為逐序列穩健標準化（median/MAD），完全 label-free。另有兩個對照：
  - (i) Patch-only；
  - (ii) 上游的 mean。
- **來源**：WinCLIP（多尺度融合）；PatchCore（局部鄰域聚合）；多尺度 max-fusion 是常見做法。屬工程選擇，**新穎性低**。
- **否證條件**：在 NAB dev 上不優於 FIXED-mean，或在 A3 上不優於 PONLY → 退回較簡單的一方。

### R3 實例記憶＋時間排除區＋rank-k（取代單一 median prototype）

- **現況**：memory = median_j(token_j)，含 query 本身。
- **改動**：對 query 窗 i，memory = 所有滿足 |start_j − start_i| ≥ W 的窗 j 的全部 patch token（排除時間重疊，避免 trivial match）。分數 = 第 k 小的跨位置最近鄰距離（k=5，依 MMPAD），或 MuSc 式「最低 30% 區間平均」。可加 coreset 控制成本。
- **來源**：
  - PatchCore（CVPR 2022，實例記憶＋coreset）
  - MMPAD（arXiv 2604.02445：k-NN＋exclusion zone，TSB-AD-U VUS-PR 0.440）
  - DAMP（KDD 2022：twin-freak、exclusion zone）
  - MuSc（ICLR 2024：互評與區間統計）
  - VLM4TS 論文 Table 5（all-pairs +0.040）
- **為什麼可能有效**：保留正常模態的多樣性（相位、水平），避免 rare-but-normal 的窗被合成 prototype 判為異常（NAB w28 的傷害候選原因 RC3）。
- **成本**：w240 每條 25 窗，兩兩比對很便宜；w28 每條 237 窗，約 237²×225² 次 cos，GPU matmul 可行。
- **新穎性**：低。等同「在 CLIP 特徵上做 MP 式 k-NN」。可作為分析論文中的對照，不作主貢獻。
- **否證條件**：dev 上對 R1 的 Δ < 0.02，且 NAB 未改善 → 不採用。

### R4 局部性更好的凍結 backbone 或中間層

- **改動**：
  - (a) CLIP 改取中間層 token（APRIL-GAN 用 6/12/18/24；MuSc 用 [5, 11, 17, 23]）；
  - (b) 改用 DINOv2-B/14 的 registers 版（AnomalyDINO WACV 2025、RAD ICML 2026 都用 DINO 系），可原生支援可變解析度，也是 R5 的前提。
- **證據**：只有局部性文獻（D6）；在折線圖上**未驗證**。AnomalyDINO 仍需旋轉增強，可見 DINOv2 也不是不變特徵。
- **否證條件**：在固定 R1–R3 下，A3 和 NAB 的 dev 都沒有改善 ≥ 0.02 → 保留 CLIP。

### R5 解耦時間解析度與上下文（**可能**具方法新穎性，但**未驗證，新穎性也不明確**；實作前必須查新）

- **風險**：可變 token grid 加上位置嵌入內插（k>1）超出 CLIP 的預訓練分布，attention 成本也不小。
- **對照**：在相同 source／memory 預算下，必須同時跑 R1a FIXED 與 PONLY。
- **查新**：找最接近的「resolution-robust TSAD」先前工作。
- R3（instance NN）與 R6（數值混合）是重要的對照，不是新穎元件。

- **改動**：同一個 W=240 點的窗，畫在寬畫布上（例如 224×(k·224)，k=4 時每點約 3.7 px），用 R4b 的可變解析度 backbone 編碼，memory 用相同渲染。每個 token 只涵蓋約 W/(16k) 點，注意力仍看得到整段 W。
- **動機**：E-ALIGN 顯示修正後 w28 對 w240 的優勢擴大（pilot20：+0.39）。G1 顯示 w28 傷 NAB。R5 的目的是同時拿到兩者的優點。
- **已知相鄰**：
  - VisionTS（ICML 2025）、VETime（2602.16681）把序列摺疊成正方形；
  - KALEIDO（2610.04786）在預測任務上混合多種摺疊；
  - ViTST 用網格排列；
  - 視覺側有 NaViT／FlexiViT 類的可變解析度 ViT。
  - 在凍結零樣本 TSAD 中用長寬比渲染，**未找到先例**（未窮盡，需專門查新）。
- **成本**：k=4 時每張約 1,000–2,000 個 token。每條序列的總 token 數與 w28 相近（25 張×約 2k vs 237 張×256），所以成本並不比 w28 低，優點是同時保有上下文。
- **否證條件**：在 A3 dev 上收回修正版 w28 增益 <30%，或 NAB 的傷害與 w28 相當（表示傷害來自解析度本身）→ 放棄 R5。

### R6 原始值專家通道（混合；**新穎性低，但對效能影響最大**）

- **改動**：加入一個 training-free 的原始值偵測器作為第二專家，以逐序列 rank 正規化後取 max（或平均）與 s_vis 融合。候選：MMPAD／stumpy MP（m 由 ACF 決定），或 TimesFM／Chronos 殘差。
- **來源**：
  - TSB-AD（NeurIPS 2024 D&B）的分組結果：點異常 TSFM 最強，序列異常 Sub-PCA／POLY 最強；
  - VETime（訓練式 1D＋2D 融合）顯示兩種模態互補；
  - VisualTimeAnomaly（2502.17812）：MLLM 擅長粗粒度，傳統方法擅長點級。
- **定位**：這是「強基線混合」。論文中應作為必報的對照列，而不是主張的新方法。
- **否證條件**：混合版不優於 R6 原始值專家單獨使用 → 視覺通道沒有增量。這本身就是 C1 分析題的核心結論。

### R7 告警與門檻

- **改動**：μ+zσ 改為 median/MAD（上游已有此選項，只是預設關閉），或 SPOT／EVT；α 固定為 {0.1, 0.01, 0.001}，不用標籤挑選；平滑只用 R1b。
- **新穎性**：無（工程）。
- **否證條件**：dev 上的 α=.01 Orion F1 沒有改善 → 保留 μ+zσ。

### R8 評估協定（一律採用）

- 主指標：VUS-PR 與點級 AP，raw 和平滑分開報告。
- 告警：固定 α 的 Orion unweighted F1，附 TP/FP；repo 的 pair 計數只作對照。
- **資料切分**：
  - dev：A3＋NAB Art/AdEx（已被大量探索）。
  - confirm：A4（100 條，未讀）＋NAB AWS／Traf／Tweets（未讀）＋TSB-AD-U 的 eval 子集（YAHOO 衍生檔需先確認授權）。
- 每個模組依 §4 的階梯逐級加入，**只在 dev 上決定去留**；confirm 只對最終管線做一次。

## 4. Ablation 階梯與預算

| 層級 | 內容 | 決策規則（dev，預登記） | 預估成本（GB10） |
|---|---|---|---|
| L0 | 上游 ORIG | — | 既有 |
| L1 | ＋R1a；R1b、R1c 各自為獨立 arm | 平滑後 AP Δ ≥ 0.02 且 NAB ≥ −0.02 | 重用 token，<10 分鐘 |
| L2 | ＋R2 | 同上 | CPU 數分鐘 |
| L3 | ＋R3 | 同上 | GPU <30 分鐘 |
| L4 | ＋R4（a 或 b） | 同上 | 約 1 GPU 小時 |
| L5 | ＋R5（k∈{1, 4}） | 收回修正版 w28 增益 ≥30%，且 NAB ≥ −0.02 | 2–6 GPU 小時 |
| H | 最佳 Lk＋R6 | 必須勝過 R6 單獨使用，否則判「視覺無增量」 | CPU＋少量 GPU |
| 基線 | MMPAD／stumpy、TimesFM／Chronos、Sub-PCA、POLY、\|diff\| 穩健 z | 與 L0–H 同資料同評估器 | CPU |

## 5. 可能的論文框架與放棄條件

1. **分析型（高可完成性、中等新穎性）**：「一個已發表的視覺 TSAD 管線中，座標 bug 與因果平滑的交互作用，以及凍結視覺編碼器到底貢獻了什麼」。內容為 E-ALIGN＋R6 的「視覺是否有增量」＋GX 的前處理一致性結論，必須在 confirm 資料上重現。
2. **方法型（中低可完成性）**：R5（＋R4b）的「長寬比渲染解耦解析度與上下文」，以 R1–R3 修正後的系統作為底座。
3. **放棄條件**：confirm 上，最佳縫合版（H）在 A4 上落後 TimesFM／MMPAD 超過 0.1 VUS-PR，**且**在 NAB 上不如 Sub-PCA／POLY → 方法線關閉，只保留框架 1。基線必須在同一 split、用同一評估器自行重跑，不引用文獻數字。這個條件只關乎方法的**效用**，不否定機制研究。

## 6. 立即可做的最小下一步（需 owner 授權）

1. 先選定單一主張：(A) baseline 修復（R1a vs L0，causal 與雙向平滑都報告），或 (B) 新方法。之後預登記，並在 **A4＋NAB 未讀子集**上執行**一次性**確認比較（A4 不得作為調參集），同時跑 §4 的基線列（CPU）。GPU 成本：A4 約 2,500 次 encode（約 6 分鐘）；NAB 三個子集依長度估計少於 30 分鐘。
2. 若 L1 確認成立，再依 §4 在 dev 上爬梯；R5 必須先完成查新。
