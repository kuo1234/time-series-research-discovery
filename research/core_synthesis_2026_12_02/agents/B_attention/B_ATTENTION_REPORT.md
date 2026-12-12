# B｜CLIP token／self-attention／query-context 污染研究報告

## 摘要

- 本輪只讀 #97 P1 與 #103 I1 的既有 DEV 快取；**0 新 CLIP encode、0 訓練、未讀取 CONFIRM**。
- 240×240 輸入經非重疊 16×16 patch embedding 得 225 個 patch token；12 層 ViT 的最終 patch token 再進入 L/M/P 多尺度記憶評分與時序 stitch。
- 固定 renderer 的事件移除對照中，含強事件的 view 不只改變事件 patch：H1/H2/H3 的 token 方向及 P/OEWK 分數都變化，且距離越遠效應越小；6/6 DEV base 同方向。
- H1 弱事件共存條件下，事件移除前後 token 的平均角差約 **27.35°**、P/OEWK query 分數增量 **0.0504**，最近 patch/view 配對約 **70.4%** 改變；token norm 平均反而略降約 **1.26%**。
- 位移含中度共模／低秩成分，但不是單一平移：活動背景位移的共模能量約 23%、前 8 個 singular directions 約解釋 62%。移除 view mean 或 PCA 方向仍未改善強弱共存排序，且多數弱事件局部指標退步。
- **已支持的機制**：強事件會改變同一 240 點視窗內遠離事件 patch 的最終 token／query score。架構上跨 patch 的訊息通道是 self-attention；但本輪沒有對這 6 個 base 做層／head identity-attention 介入。
- 既有 E-READ 已測 identity attention：只移除最後 1 或 3 個 block 未救回目標組，反而輕微傷害；不宜把「最後層手術」當預設解法。
- 獨立判斷：保留「視窗 query-context 污染」作為分析主軸；暫不推薦廣泛 CLIP 手術或新訓練。若要聲稱 attention 的因果及尋找修正，下一步應做預先登記的 identity-attention factorial，而非再掃描後處理器。

## 1. 範圍、資料與執行界線

### 1.1 本輪讀取的資料

- **P1**：6 個已曝光 DEV base × 24 條件 = 144 組 global `P` token cache；candidate controls 從既有 `scoring_final` score store 讀取。P1 快取由先前授權研究建立，原始 global+tile cache 約 12.193 GB。P1 樣本、cache 欄位及 encoder 資源記錄見 `research/i96_r1_temporal_refinement_2026_11_27/reviews/p1/PROTOCOL.md:5-10`、`RESULTS.md:7-13`。
- **I1**：同一批 6 base 的 108 組強事件／強弱共存配對；`c` 與 `c̃` 使用相同 `Own.fit(x_c)` 去趨勢線與 min/max renderer，`c̃` 只移除強事件。I1 的歷史 encode 已按封存協議完成，本輪只讀 `global_` token cache。介入契約及配對規則見 `research/i102_temporal_evidence_attribution_2026_12_01/PROTOCOL_I1.md:5-15`。
- I1 規定 `c` 的 render hash 與 P1 全部相同，smoke token parity max |Δ| ≤ 1e-4；I1 共 2,289 張既有 global encode，詳見 `research/i102_temporal_evidence_attribution_2026_12_01/README.md:102-108`。本輪沒有增加這個數字。
- 所有 token 幾何與候選評估均為 **DEV、已曝光、探索性**；CONFIRM 維持封存。全程 CPU，六執行緒上限，沒有 adapter／backbone 訓練。

### 1.2 程式與 parity

主要程式：

- `analyze_attention.py`：讀取 P1/I1 cache、LOBO normal-only PCA、token／query 幾何、training-free 變換、P1 及既有 I1 `OVL_MIN` 對照 LOBO 評估。
- `summarize_attention.py`：按 base 序列等權彙總，計算 base-bootstrap 區間並附上輸入輸出 SHA-256。
- `results_summary.json`：只保留摘要與雜湊；較大的 per-condition/per-base 表及 token/score 中間檔留在遠端 `~/core2612/B_attention/`。

基線重放 parity：首個 P1 `N0` 的 CPU `score_grid` 對 sealed `BASE_P` max |Δ| = **3.87×10⁻⁸**（`results_summary.json:candidate_parity`）；沒有用近似不等價的 scorer 解讀幾何。P1 cache manifest SHA-256 為 `a0e82d49d77facd161212d991522d4cb5f83fa4b324900f8d46aec9fe46dfa18`；I1 ledger SHA-256 為 `f2d4965c7e5a7263608a15f9fe99bb1994acc5367b4f7ac3697190b49af5c67e`。

## 2. 架構與 token 幾何的因果位置

### 2.1 從序列到最終 token

ViT4TS 將 240×240 灰階圖複製成三通道，使用 frozen OpenCLIP ViT-B/16-plus-240。每個 16×16 區塊經非重疊 patch embedding 形成 15×15 網格（225 個 patch token），加上 CLS 與位置嵌入；模型寬度 896，輸出第 12 個 block 後經 `ln_post` 的 patch token。`i96_core.py:54-61,88-106` 記錄本輪 encoder contract；上游 OpenCLIP `ResidualAttentionBlock.forward` 是 `x + attention(ln_1(x))`，再加逐 token MLP residual，見遠端 `open_clip/transformer.py:238-300`（環境 open_clip 3.2.0）。VLM4TS 上游 checkout HEAD：`392c92b5dc121e4cf1bc1441ae30af9afc2e5549`。

在 encoder 中，16×16 patch convolution 不跨 patch；LayerNorm 與 MLP 亦逐 token 運算。因此，**同一輸入圖上某 patch 的像素未改、但該位置最終 token 因遠處 patch 改變而不同，跨位置的資訊傳遞路徑是 Transformer self-attention**。這是架構層級的路徑歸因，不等於已識別特定層、head 或注意力權重。

### 2.2 下游 L/M/P 與 query-context 的區分

輸出 token 形成 patch-scale `P`，並由既有 `multi_scale_aggregation` 聚合為較粗的 `M`／`L` token；各尺度與正常 memory 做相似度／OEWK，再平均尺度分數、bilinear 放大、top-25% rows 讀出、重疊 view 平均 stitch。相容實作見 `vendor_i94/i94_pipeline.py:343-359,380-403`；P-only score grid 的細節見 `i96_core.py:157-206`。

故需區分：

1. **Token context**：在 CLIP 輸出 patch tokens 內，事件內容是否改變其他 patch token。
2. **L/M pooling 與 memory/readout**：後續多尺度聚合及異常分數怎樣放大、抑制或傳遞 token 差異。
3. **Stitch**：重疊視窗如何把一個 view 的分數傳到同一序列多個時間點。

本輪第 1 項直接比對 token cache，另以 P/OEWK 固定 `c̃` memory 作分數診斷，不經 L/M pooling。既有 I1 的 full LMP factorial 對第 2 項已有 query/reference 分解；但兩者都不是本輪新增的 self-attention 層介入。

## 3. 固定 renderer 事件移除：token 變化及距離衰減

### 3.1 計算方式

對每個 `S` 或 `WS` 條件，令 `q₀` 為 I1 的固定-renderer、去強事件 token `c̃`，`q₁` 為相同 renderer、含強事件的 P1 token `c`。以同一 `q₀` counterfactual reference tokens，分別計算 P/OEWK(q₀) 與 P/OEWK(q₁)，報兩者 score 差；不把 q/r 一起換掉。區域依強事件精確標籤、patch 欄中心距離切為 event support、H1 (8–60)、H2 (60–120)、H3 (120–240)、FAR (>240)；排除弱事件 ±8 guard。token 分析程式及 mask 實作見 `analyze_attention.py:85-110,118-136,139-237`。

下表為 **WS（含弱事件）**；每條件先平均視窗／token，再等權平均 base，CI 是 20,000 次 base bootstrap（seed 20261202）。`P/OEWK Δ` 是原始 cosine/2 score 差，不是 N0-IQR；`nearest-pair switch` 是最高相似度 reference view+patch 的索引是否改變，並非 OEWK 第 3 個 view 的選取率。

| 區域 | token ‖Δ‖ | 角位移 | 相對 token norm 改變 | P/OEWK query Δ | nearest-pair switch | Δ 在正常 token PCA 前 16 維能量 |
|---|---:|---:|---:|---:|---:|---:|
| 強事件 patch support | 24.70 [24.05, 25.14] | 52.70° [51.22, 53.66] | −0.77% [−0.92, −0.59] | +0.1286 [+0.1232, +0.1329] | 97.0% [96.0, 97.8] | 22.7% [20.3, 25.2] |
| H1 | 13.05 [12.64, 13.38] | 27.35° [26.52, 28.01] | −1.26% [−1.35, −1.14] | +0.0504 [+0.0484, +0.0523] | 70.4% [68.6, 73.1] | 11.2% [10.0, 12.5] |
| H2 | 7.58 [7.34, 7.78] | 15.74° [15.25, 16.13] | −0.63% [−0.69, −0.57] | +0.0224 [+0.0217, +0.0230] | 48.0% [46.5, 49.7] | 6.1% [5.4, 6.8] |
| H3 | 3.92 [3.66, 4.21] | 8.10° [7.57, 8.71] | −0.17% [−0.20, −0.14] | +0.0103 [+0.0096, +0.0111] | 24.8% [23.4, 26.3] | 2.9% [2.5, 3.2] |
| FAR | 0.00 | ≈0° | 0% | 0.0000 | 0% | 0% |

方括號為 95% percentile CI；base 單位 n=6，H1–H3 與 event support 六個 base 全為正方向。FAR 在這個 patch-view 距離定義下沒有事件像素進入該視窗，因此 token／score 差為零；這不是全序列遠背景的 renderer 壓縮測量。

強事件單獨組 S 的形狀相同：H1 ‖Δ‖=12.47、角位移 26.10°、P/OEWK Δ=+0.0483、nearest-pair switch 68.2%，皆為 6/6 base 同方向。這表示弱事件是否同時存在，不是同視窗強事件引起 token 位移的必要條件。

**幾何讀法**：

- 位移幅度與角位移隨事件距離遞減；這不是只在 event-support patch 上的事件本身訊號，而是事件存在時其他 patch token 也變了。
- 位移主要是方向而非長度變化：H1 token norm 平均只下降約 1.26%；僅約 0.47% H1 token norm 高於同 base N0 token norm 的 99th percentile。正常 token 中位 norm 約 27.6、P99 約 29.6。
- H1 約 70% 的最近 reference-pair 身分變化，顯示 query-token 移動足以改變 kNN 幾何；此量只作診斷，不代表每個 k=3 排名都變。
- 以其他五個 base 的 N0 tokens fit PCA 後，H1 位移平均僅 11.2% 落在前 16 個 normal-token PCs；這些方向並非簡單「沿正常主要變異軸平移」。

### 3.2 共模／低秩檢查

為避免「事件不在該 view」造成的零位移 token 稀釋共模統計，背景方向／秩統計只保留非零事件位移 token（‖Δ‖>1e-6），排除 event support 及弱 guard。WS 的 base 等權摘要：

- 共模能量比 `‖mean(Δ)‖² / mean(‖Δᵢ‖²)` = **23.4%** [22.6, 24.2]；正規化位移平均 pair cosine = **27.5%** [26.6, 28.4]。
- 未中心化 displacement matrix 的第一 singular value energy share = **26.1%** [25.2, 27.1]；前 8 個 singular values share = **61.7%** [60.6, 63.2]。
- 背景平均位移方向與 event-support 平均位移方向的 cosine = **0.216** [0.206, 0.229]；因此背景 context 只有部分與事件自身方向共線。

這是有中度共模／低秩組織，但不能約化為單一 view offset；此外 PCA 是跨背景 patch 位移，且未中心化矩陣的 rank 指標會同時反映共模與方向相關。`VIEW_CENTER`、`VIEWPC8` 的失敗表示無差別移除該結構會傷到正常與事件表徵；它不否定「有一部分 context 位移共用方向」的描述性事實。

## 4. Training-free token 修正與 LOBO 評估

### 4.1 候選與公平比較

對 P1 的 144 組 global tokens 逐一套用下列四個 training-free 變換，直接進行 P-only OEWK，使用同一個 i94 evaluator。`PATCH_PC16` 的 16 維 patch PCA、`VIEWPC8` 的 8 維 view-mean PCA，只用 LOBO 其餘五個 base 的 N0 token 擬合；normal threshold 亦只用其餘五個 base 的 N0/N1 校準。控制含 sealed P1 `BASE_P`、`TILE_P`、`ZFUSE_P`、`SHARED_VIEW`，以及既有 I1 phase-2 `OVL_MIN`（每個時間點取 covering views 的最小 LMP 分數，I102 `tea_eval.py:5-9,25-29`）。`OVL_MIN` 是不同 readout 的已存分數，不是 P-only token scorer；由既有 score vectors 以同一 LOBO evaluator 重放，並要求與 I102 封存 eval parity ≤1e-6。四候選均為事後探索；DEV 已曝光，不做 confirmatory claim。

| 名稱 | 變換 |
|---|---|
| `VIEW_CENTER` | 每一個 240 點 view 的 225 個 patch token 減該 view token mean |
| `VIEW_CENTER_HALF` | 減去 0.5×view mean |
| `PATCH_PC16` | 減去其他五 base 的正常 patch-token PCA 前 16 維投影 |
| `VIEWPC8` | 減去其他五 base 的正常 view-mean PCA 前 8 維投影 |

LOBO 每 base 先對同類條件取平均；paired CI 以 base 為單位、2,000 次 percentile bootstrap（seed 20261202），無時間點 iid 假設。下表是 WS 差值「候選−BASE_P」；point FAR、recall/coverage 必須連同操作點讀，不可與純排序 AP/VUS 互換。

| 候選 | Δ VUS-PR | Δ weak-local AP | Δ weak recall @ nominal 1% | Δ strong coverage @ nominal 1% |
|---|---:|---:|---:|---:|
| VIEW_CENTER | −0.0781 [−0.1121, −0.0530], 0/6 正 | −0.3656 [−0.4078, −0.3139], 0/6 正 | −0.3889 [−0.5000, −0.2222], 0/6 正 | +0.0195 [+0.0013, +0.0499] |
| VIEW_CENTER_HALF | −0.0222 [−0.0420, −0.0096], 0/6 正 | −0.0731 [−0.1272, −0.0304], 0/6 正 | −0.1250 [−0.1944, −0.0556], 0/6 正 | −0.0435 [−0.0744, −0.0152] |
| PATCH_PC16 | −0.0121 [−0.0292, +0.0001], 2/6 正 | −0.0568 [−0.0928, −0.0249], 0/6 正 | −0.1250 [−0.2222, −0.0556], 0/6 正 | +0.0034 [−0.0276, +0.0322] |
| VIEWPC8 | −0.0052 [−0.0097, −0.0010], 1/6 正 | +0.0029 [−0.0055, +0.0139], 3/6 正 | 0.0000 [0, 0], 0/6 正 | −0.0031 [−0.0179, +0.0072] |

最接近 BASE_P 的 `VIEWPC8` 也沒有改善 WS VUS，弱事件 recall 原封不動；而同一 LOBO 中 P1 `ZFUSE_P` 與 `SHARED_VIEW` 的 WS VUS 約為 0.681／0.703，弱-local AP 約 0.892／0.894，均明顯高於 `VIEWPC8` 的 0.607／0.813。`VIEWPC8` 對 ZFUSE_P 的 VUS 差為 −0.0741 [−0.0844, −0.0637]。另與 I1 已有的 `OVL_MIN` 讀出控制配對比較，其差異見同目錄摘要 JSON 的 `candidate_paired.WS.VIEWPC8`；它是讀出基準而非同類 token 變換。

新增的既有 `OVL_MIN` 對照以 144/144 組件重放；和 I102 phase-2 封存評估的所有共通數值欄 parity 最大差 **1.11×10⁻¹⁶**。其 WS VUS-PR 為 **0.666**、weak-local AP **0.748**。相對 `OVL_MIN` 的候選−控制差：

| 候選 | Δ VUS-PR | Δ weak-local AP |
|---|---:|---:|
| VIEW_CENTER | −0.1314 [−0.1651, −0.0865] | −0.3033 [−0.3507, −0.2629] |
| VIEW_CENTER_HALF | −0.0755 [−0.1068, −0.0379] | −0.0108 [−0.0983, +0.0619] |
| PATCH_PC16 | −0.0653 [−0.0951, −0.0284] | +0.0055 [−0.0629, +0.0651] |
| VIEWPC8 | −0.0585 [−0.0917, −0.0246] | +0.0651 [+0.0075, +0.1269] |

所有四個候選的 VUS 都低於 `OVL_MIN`（每列 CI 均低於零）；`VIEWPC8` 雖在弱局部 AP 高約 0.065，但仍以總排序 VUS 交換掉約 0.059，且相對 `BASE_P` 未提升弱事件 recall。這些 paired 數字使用各方法自身 LOBO N0/N1 閾值；nominal 1% 閾值在 held-out base 的實際 FAR 不保證相同，故操作點差異不能視為完全相同 FAR 下的優勝。

分層不改變決策：W-only 的 `VIEW_CENTER_HALF` ΔVUS +0.0023 [−0.0046, +0.0092]，不確定；S-only 的 `PATCH_PC16` ΔVUS +0.0128 [+0.0042, +0.0230]，但 WS weak-local AP 退步。這只是族群取捨，不構成單一安全修正。

**判斷**：停止這四個固定後處理器作為候選。不可由此推論所有 token debiasing 不可能；但本輪結果不支持將「view 共模」或「normal PCA 主成分」直接當作污染方向並投影掉。

## 5. 與既有 attention identity intervention 的關係

E-READ 先前已在同一 frozen ViT-B/16-plus 系統中，將最後 K 個 block 的 self-attention 改成只看自身 token，保留 `v_proj/out_proj`、residual 及 MLP；測 K=1/3/6/12。協議與操作定義見 `research/independent_review_2026_11_14/eread/EREAD_PROTOCOL.md:36-57`。在 Yahoo A3+A4 HOLD，`ID1` 對現行 FINAL/OEWK/LMP VUS-PR 為 −0.012 [−0.023, −0.000]，`ID3` 為 −0.028 [−0.040, −0.014]；GUARD 也沒有可靠增益。E-READ 判 H-LASTMIX（最後 blocks mixing 是失敗主因）不受支持；更淺 B6/P-only 對特定目標組有提升，但 guard 損失，詳見 `EREAD_RESULT.md:14-63`。

該研究不是 I1 的同一合成強弱共存條件，也不是來源獨立確認；但它是重要反例：**看到 context 污染，不代表將最後幾層 attention 變 identity 就會提高 detector 效能**。可能是較早層已寫入 context，也可能是 global context 對長事件／其他資料族有用；須以同一配對輸入和固定 scorer 驗證。

## 6. 已驗證事實、推論與尚未驗證假說

### 已驗證事實（本輪／既有封存結果）

1. 本輪 P1 baseline P-score replay 對照誤差 3.87e-8；token features 只讀快取，0 encode／0 training。
2. I1 固定-renderer `c`/`c̃` 對照中，強事件 support 與同 view H1–H3 的 final patch tokens 幾何不同；P/OEWK query-only 分數差依距離遞減，且六個 DEV base 同方向（本報 §3）。
3. 既有 I1 full LMP/OEWK 分解，在 H1 原 halo +5.03 N0-IQR = renderer −1.34 + query +6.41 + reference +0.08 + interaction −0.12；query 項 6/6 base 同號。H2/H3 query 分別 +3.25/+1.05。來源 `tsrd-i102/.../README.md:112-130`。
4. 既有 E-READ 中，末段 identity-attention 未提高目標組效能；對該 benchmark 的 H-LASTMIX 版本不受支持。來源 `EREAD_RESULT.md:36-63`。
5. 四個 training-free 變換沒有在 WS 同時提升排序與弱事件操作點；PCA 投影在 W/S 局部切片的差異也沒有形成 WS 安全增量（本報 §4）。

### 合理推論

1. I1 在固定 renderer 下改動的是強事件像素及其局部連線；超出 patch support 的 final tokens 仍改變。ViT patch embedding、LN、MLP 不跨 patch，因此跨 patch 位移由 CLIP self-attention 傳遞。這支持「attention-mediated query-context contamination」，而非僅由 L/M pooling 造成。
2. H1 token norm 變化小、角度變化大，且最近 patch/view 配對常改變；污染更像 cosine 空間方向擾動及 memory neighbor churn，而不是單純大範數 outlier。
3. P-only query 分數已呈 H1–H3 距離梯度，故下游 L/M pooling 不是此 token 位移的必要成因；L/M、top-row readout 與 stitch 可能調整其最終幅度與空間傳遞。

### 尚未驗證假說

1. 哪些 block／head 首次寫入或放大強事件 context；identity attention 是否能在 I1 同樣條件下定量減少 H1 query term。
2. 在削弱 attention mixing 後，弱局部對比是否回升，同時保留 strong coverage、長事件／頻率排序與 benign FAR。
3. 簡單 local/global attention gate、有限視窗或 attention-map correction 是否優於現行 `TILE_P`／`ZFUSE_P` 等已知控制。無本輪證據支持這些方法可安全部署。

## 7. 下一步：預先登記的直接 self-attention 介入提案（本輪未執行）

### 假說與設計

**假說**：若同一輸入中強事件以 CLIP self-attention 將局部內容寫入遠 patch，則從同一 residual stream 重跑最後 K 個 block、將 attention 權重限制為 identity，應降低固定-renderer query term。主要因果證據要求 ID3 同時減少跨位置 token Δ 與 P-only Q；再檢查 LMP Q 是否同方向改變，以及 L/M readout 是否額外放大／壓低該效應，不能只根據 LMP halo 歸因 attention。

- 對象只用現有 6 DEV base、108 個 `S/WS` 強事件條件及其 I1 強事件移除 partner，不碰 CONFIRM。
- 變體：normal FINAL、ID1、ID3、ID6、ID12。每 block identity 介入定義與 E-READ 相同：`a_i = out_proj(v_proj(ln_1(x)_i))`，其後 residual＋MLP 保留。
- 一次標準 forward 記錄中間 residual stream；由同一 activation fork 產生多個 ID-K token，避免每個 K 重新跑 patch embedding / 全模型。每個介入模式都對 `c` 與 `c̃` 對稱處理。
- 固定 I1 的 renderer、窗位、標籤、reference eligibility、memory、top-row / stitch evaluator；計算四格 `s(c,c)`、`s(c,c̃)`、`s(c̃,c)`、`s(c̃,c̃)`，重做 `REND/Q/R/I`。並行報 P-only 與 LMP，P1 `TILE_P/ZFUSE_P` 作為非 attention 強控制。
- 主終點：每 base 的 H1 query term Q（N0-IQR）；H2/H3 為距離梯度次終點；weak-local AP/局部對比、strong coverage、normal/benign FAR 與 false episodes 為安全指標。

### 預先登記的 gate

1. **技術停止**：正常路徑 final token 對 P1/I1 cache max |Δ| ≤ 1e-4、min cosine ≥ 0.9999；identity branch 對 diagonal-only MHA 的輸出差 ≤ 1e-3（沿用 E-READ gate）；P/OEWK、LMP replay 對既有分數容差 ≤ 1e-5。任何一項失敗即不解讀。
2. **機制支持**：以 ID3 為主要介入，H1 的 base-paired `1 − Q_ID3/Q_FINAL` 中位數 ≥50%，至少 5/6 base 減少，base-bootstrap 95% CI 下界 >0；H2/H3 不得反向增加。ID1/6 看劑量趨勢，ID12 僅作全局 mixing 極端診斷。
3. **候選效能另判**：即使機制 gate 通過，也不等於方法通過。若要進候選階段，weak-local AP 的 paired CI 不可低於 −0.02，且 strong coverage、benign FAR、false episodes 須滿足另行凍結的 non-inferiority margin；與 ZFUSE_P/TILE_P 同操作點公平比較。否則只報機制，不提部署。
4. 六個 base 是已曝光 DEV pilot；bootstrap 只表達 base 內部不確定性，不視為獨立確認。若要論文強主張，後續需 owner 授權的不同來源確認；不以重複 DEV sweep 代替。

### Encode 與運算預算（未授權、不得在本輪啟動）

- 需要對 `108 × 2` 組 `c/c̃`、每組 21 windows 產生 hook activations，共 **4,536 張** 240×240 CLIP 輸入。每張只需一個標準 encoder forward；ID1/3/6/12 從該 forward activation 分支重算指定尾段，不是四倍 image encode。
- 粗略時間以既有 E-READ GB10 記錄 24,057 images / 1,752.6 s = 0.073 s/image 外推，4,536 張約 **331 s（5.5 分鐘核心 forward）**。考量 identity branch、render、讀寫與 parity，預留 **0.25 GPU-hour（15 分鐘）**；若 smoke 實測超出則停止並重估。
- E-READ 峰值 CUDA memory 為 5.22 GB；本 pilot 預留 8 GB。若把 5 種 token 變體全留 float32，約 18.3 GB；建議逐 base/條件 streaming，只保存分數與必要 activation，score vectors 輸出遠小於 token cache。沒有必要重存全量 token。
- 以上是未來提案估值，不是本輪消耗；本輪實際新增 encode 數為 **0**。

## 8. 對方向的獨立判斷

1. **應保留的論文核心**：分解時間支援、CLIP token-context、全序列 renderer 壓縮、L/M/P readout、normal memory 與 threshold transfer 的不同作用。I1 + 本輪 token geometry 使「context 在 query token 層、且可改變 kNN」比單純 halo 曲線更具體。
2. **不建議重啟的方向**：無目標的 CLIP adapter/backbone 訓練、掃描 attention head、增加多種中心化/投影強度、或只追求 weak hit 的局部規則。已測四個 token 後處理器沒有越過強 P1 控制；E-READ 又顯示末段 attention identity 不是普遍救援。
3. **值得一次性做的確認型機制 pilot**：若 owner 願意為 4,536 images 授權新 encode，採 §7 identity-attention factorial，只做預定 K 值與固定 scorer；若技術 gate 或 H1 query reduction gate 未通過，就停止，不再擴大 sweep。
4. **前景評估**：attention 是很好的「可否證機制問題」，目前不是可交付的 detector 改良。技術上的新穎性也需與影像 anomaly detection 的 identity/self-self attention、last-block surgery 先例區隔；本研究可主張的是 ViT4TS 時序視窗 halo 的機制與公平評估，不宜把 attention surgery 本身宣稱為新方法。

## 9. 重現與檔案

遠端已完成命令（CPU-only，六執行緒，nice）：

```bash
source ~/vlm4ts_phase_r/venv/bin/activate
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 \
  python ~/core2612/B_attention/analyze_attention.py
python ~/core2612/B_attention/summarize_attention.py
```

本地交付檔：

- `analyze_attention.py`
- `summarize_attention.py`
- `results_summary.json`（摘要／base 配對統計／輸出 hashes；約 217 KB）
- `B_ATTENTION_REPORT.md`

遠端大檔與逐條結果保留在 `~/core2612/B_attention/`，包括 `geometry_by_region.csv`、`geometry_by_view.csv`、`candidate_eval_conditions.csv.gz`、base 配對表及 candidate score store；未複製大型 token/score store 到 repository。

關鍵雜湊：

- `results_summary.json` SHA-256：`8241f774eff7be19a36f5fed26ae2c7f48bc0d8275c9931da9a45d291a21890c`
- `geometry_by_region.csv`：`f0056a584c0a36e836b4f91838004ebe47ab5b09e0cfe641f8132aaa5fa28e5a`（本輪重跑值相同；摘要亦保存所有來源輸出雜湊）
- P1 cache manifest、I1 ledger、I1 phase-2 `OVL_MIN` score store、所有分析 CSV 的完整 SHA-256 請見 `results_summary.json:source_output_sha256`。

### 主要參考檔

- `research/core_synthesis_2026_12_02/AGENT_BRIEF.md:41-48`：唯讀、CONFIRM 封存、0 encode/訓練、base 單位與證據分級規則。
- `research/i96_r1_temporal_refinement_2026_11_27/code/i96_core.py:3-15,54-61,88-106,157-206`：token shape、encoder contract、OEWK、readout/stitch。
- `research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94/i94_pipeline.py:343-359,380-403`：L/M/P 融合與 scoring。
- `research/i96_r1_temporal_refinement_2026_11_27/reviews/p1/PROTOCOL.md:5-26`、`RESULTS.md:3-13,17-27`：DEV P1 cache、LOBO、操作點與既有對照。
- `research/i102_temporal_evidence_attribution_2026_12_01/PROTOCOL_I1.md:5-37`、`README.md:45-76,100-141`：renderer-held counterfactual、query/reference 分解及其限制。
- `research/independent_review_2026_11_14/eread/EREAD_PROTOCOL.md:36-57,65-90`、`EREAD_RESULT.md:14-63`：既有 identity-attention 介入與結果。
