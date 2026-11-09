# PAPER11-SCALE-P0 協定 v1：原論文 11 組的 L／M／P 融合機制消融（封存；未執行）

> **依據：** Reviewer 第十三輪（PR #68 comment 6736211803）：`SCALE_ABLATION_NEXT_DOCS_ONLY / NEW_GPU_OR_GT_NOT_AUTHORIZED`。
> **本輪做了：** 協定、cache audit、runner、label-free 與合成標籤 smoke、seal。
> **本輪沒有做：** 0 CLIP encode、0 標籤讀取、0 正式跑分。
> **正式執行：** 需要 owner 另行明確授權。內容是從凍結 token 計算三個尺度的分數 map（新的 GPU scorer，但不是新的 encode），之後開啟已讀標籤。
> **證據等級上限：** `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`，屬機制消融，不是方法確認。多尺度消融本身也不是新方法。

## 0. 唯一問題

**融合時，細尺度 P 的短事件訊號是否被 L／M 平均稀釋？L／M 是否對長事件提供獨立的貢獻？**

## 1. Cache audit（label-free）

| 項目 | 結果 |
|---|---|
| 已封存的 OEWK 分數（Paper11-C 492 條、MA-P0 492 條） | 只存**融合後**的 stitched 向量，**沒有** L／M／P 的融合前分數 |
| 已存的 PONLY | 只有 **M0 memory** 下的 P-only 向量（E-ALIGN／E-CONFIRM／E-EXPAND 的 ViT npz，492 條都有），沒有 OEWK 下的版本；L-only、M-only 都沒有 |
| frozen token | 492／492 的 sha 已在 MA-P0 Gate 0 核對（mmd 145 條、Paper11 347 條） |
| 結論 | 必須從 frozen token 重算三個尺度的 OEWK patch 分數：每條序列每個尺度一次 `pairdist` 加 k3 排除重疊。**0 CLIP encode，但這是新的 GPU 計分，需要另行授權** |

## 2. 固定契約

- **資料：** 原論文 11 組、492 條序列、488 條有標籤；manifest、去重與 k fallback 規則與 Paper11-C、MA-P0 相同。
- **凍結項：**
  - CLIP `ViT-B-16-plus-240`、w240／s60、raw `ln_post` token；
  - **memory 固定為 OEWK**（cosine、k3、|i − j| > 3、k_eff = min(3, |V_i|)）；
  - 不使用 C，不改 encoder、renderer、參考集或 memory。
- **只改融合階段：** 四個臂都從同一組三尺度 OEWK patch 分數出發。

| 臂 | 定義 |
|---|---|
| **FULL** | `mm_score.fuse` 原樣：(harmonic_fast(L) + harmonic_fast(M) + P)/3 → nan_to_num → bilinear 240 → stitch(4, 0.25) |
| **P_ONLY** | 只用 P 的 15×15 patch map，經相同的 nan_to_num、bilinear、stitch |
| **L_ONLY** | 只用 harmonic_fast(L)（FIXED harmonic 回投到 patch），同上 |
| **M_ONLY** | 只用 harmonic_fast(M)，同上 |

- **為何單一尺度不除以 3：** stitch 是逐欄取前 25% 的平均，再對重疊窗口取平均，具**正齊次性**。常數倍不會改變任何排序型指標。這也與 E-ALIGN 的 PONLY 定義相同。
- **振幅差異只在融合內起作用。** 三個尺度的原始振幅不同，只會影響 FULL 中各項的相對權重。每條序列逐窗口記錄 mean(L 項)/mean(P 項) 與 mean(M 項)/mean(P 項)，取中位數，作為 label-free 描述。
- **另存：** 融合前的三尺度 OEWK patch 分數（`sc_L`、`sc_M`、`sc_P`）。日後若要固定比較 LM、LP、MP，可以直接使用。**本輪不計算這三個組合**，也不在看完結果後挑分支。

## 3. 閘門

**score 階段（label-free；claim 檔 `$RUN/p11sc_score.claim`）：**
- **S0：** 每個 token 的 sha 對其 manifest；Paper11-C score manifest 的 sha 固定。
- **S1：** **每一條**序列的 FULL 都必須與 Paper11-C 的 OEWK stitched 向量相同（≤ 1e-6；smoke 實測為 0.0）。不符即 TECH_STOP，不讀 GT。
- **S2（驗證單一尺度路徑）：** 在 2 條 A3、1 條 NAB、2 條 A4 上，以相同的單一尺度 fuse 計算 M0 memory 的 P-only，與已存 PONLY 比對；並計算 M0 的 FULL，與已存 FIXED 比對。容差 ≤ 1e-5。

**metrics 階段（score 階段完成並重驗 sha 後才開啟標籤）：** evaluator parity 任一失敗即 TECH_STOP。
- ORIG、FIXED 與 FULL（= OEWK）對 Paper11-C 逐序列：488 條，≤ 1e-12；
- PONLY_M0 對 E-EXPAND P：≤ 1e-5（該 csv 為 5 位小數）；
- ORIG F1-max 對 E-EXPAND：完全相同；
- FULL − FIXED 與 FIXED − ORIG 的 P1 平均與 CI，和 Paper11-C 的 dOEWK、dFIX 比對：≤ 1e-12。

## 4. 統計與事前假說

**指標：** 主要為 VUS-PR；次要為 M1、M2、pooled F1-max（no-event 序列計入 FP；屬事後選閾值）。CI 用組內配對 bootstrap，B = 10,000，seed 20261109。

**主要 contrast（P1：11 組等權；Holm 家族為這三個）：**
- SP = P_ONLY − FULL
- SL = L_ONLY − FULL
- SM = M_ONLY − FULL

**匯總與敏感度：**
- 來源等權、序列加權、只含真實資料；
- 新補 247 條、重用 245 條、Paper11 S1 五組（本次已納入 runner，不再漏算）；
- NAB 五組、Yahoo 四組、NASA 兩組；
- 去重、去除 k fallback 的 2 條。

**機制分層（描述性；不作 router）：**
- 分層依 E-EXPAND `stratum`：以已讀 GT 的事件長度，把每條序列分為 POINT（全部 ≤ 2）、SHORT（3–32）、LONG（> 32）、MIXED。
- 每層報告 SP、SL、SM 的序列加權平均，CI 以 benchmark 分層 bootstrap 計算。
- 至少 3 條序列才計算 CI。

**事前假說 H-DIL（融合稀釋）：**
- **預測：** POINT 與 SHORT 層的 SP 在 M1 上 > 0；LONG 層的 SP 在 VUS 上 < 0，即 L／M 對長事件有貢獻。
- **判定：**
  - `DIL_CONSISTENT`：三項預測的 CI 都排除 0 且方向正確；
  - `DIL_PARTIAL`：只有部分成立；
  - `DIL_NOT_SUPPORTED`：其他情況。

**歷史對照（描述）：**
- 同時報告 M0 memory 下已存 PONLY − FIXED 的同一組統計，用來看 OEWK 是否改變了已知的 trade-off。
- 已知的 trade-off：A3 上 PONLY − FIXED 為 VUS +0.055，NAB 為負。

**禁止事項：**
- 不得以 A3、A4 等資料集名稱或任何 label-informed 規則選擇尺度；
- 不得以四臂取各組 oracle winner；
- 不得為了勝出而更換 metric 或 normalization。

## 5. 與既有結果的關係（避免換名重跑）

- **E-ALIGN／E-CONFIRM／E-LAYER 的 PONLY（M0 memory）：** 點異常上有局部優勢（A3 M1 0.117 → 0.134；A4 raw AP +0.020），長事件上一致變差（NABU −0.054）。本輪的新內容只有兩點：
  - memory 改為 OEWK；
  - 加入 L-only、M-only，並以固定的事件長度分層檢驗稀釋假說。
- **G1（w28）：** A3 點異常大增，但 NAB 有害。這是窗口尺度，不是融合。
- **P07：** cross-scale 尖峰 S − L 非劣性失敗。
- **E-HYB：** 與原始值偵測器融合，`NO_NONINFERIOR_CANDIDATE`。
- **H4／H5：** 預算化的多視角方法，NEGATIVE。

**後續門檻：**
- 只有在 H-DIL 為 `DIL_CONSISTENT`，**並且**能提出一個無標籤、固定的處理機制時，才討論新的 adaptive fusion 或 point readout，而且必須另立協定，並對照上述負面結果。
- 否則，多尺度線以本消融收尾。

## 6. 成本估計

- 0 encode。
- 492 條的 Σn² ≈ 2.79M。每條序列每個尺度一次 pairdist，估計 kuo GPU 約 10–15 分鐘。
- 融合前分數約 0.1 GB；metrics 為 CPU，約 10 分鐘。
- 以上都是估計，不是承諾。

## 7. smoke（已執行）

- **scorer**（0 encode，快取 token）：
  - S1：5 條序列的 FULL 與 Paper11 OEWK max\|Δ\| = **0.0**；
  - S2：M0 P-only 對已存 PONLY ≤ 1.56e-7；M0 FULL 對 FIXED ≤ 1.16e-7。
- **metrics**（合成標籤、mock 分數，不開標籤檔）：完整程式路徑跑通，包括分層。parity 在合成標籤下預期不通過，只驗證程式路徑。結果在 `smoke/`。
