# CLIP → Score 失效定位稽核（設計，DOCS-ONLY／READ-ONLY）

> 回應 Issue #60 Reviewer comment 6627431855（`CLIP_UPSTREAM_DIAGNOSTIC_REVIEW_GO_DOCS_ONLY / RUN_NOT_AUTHORIZED`）。
> 本文件只做了：已提交程式的原始碼核對、上游 VLM4TS 原始碼與 open_clip 3.2.0 原始碼的唯讀核對、純代數推導。**0 encode、0 GPU、0 新標籤、0 token cache 掃描、0 下載資料。** 分支 `research/ram-design-review`，不開 Draft PR，不改 `main`。
> 上游釘選：`ZLHe0/VLM4TS@0be0fc57112debc488b646202884547465d4a0fa`（`clip_vision.py` sha256 4bdedd3c…，`model_utils.py` 1a71411c…）；`open_clip_torch==3.2.0`（kuo 環境版本）；我方 scorer `mm/mm1/mm_score.py`（main 7647869）。
> **結論先寫：`NO_IDENTIFIABLE_UPSTREAM_FAILURE_YET`。** 現有證據不足以把任何失敗歸因到 CLIP encoder。本輪找到兩個會影響後續推論的文件事實錯誤（§1.3），以及一條可以 0 encode 辨識的歸因路徑（§3、§4）。

## 1. Source-level dataflow

### 1.1 逐步對照（上游 0be0fc5；我方改動以 **粗體** 標出）

| # | 步驟 | 檔案：函式（行） | 形狀與內容 |
|---|---|---|---|
| 1 | 前處理 | `preprocessing/preprocess.py: preprocess_time_series`（L20–47） | 對**整條序列** `scipy.signal.detrend`，再做全序列 min–max 到 [0,1]（常數序列 → 0） |
| 2 | 切窗 | `preprocess.py: process_dataset`（L194–206；CLI 預設 `window_size=240`、`window_step_ratio=4`） | w = 240 點，step = 60 點（75% 重疊） |
| 3 | 繪圖 | `preprocessing/draw_image.py: draw_image`（L10–152） | 240×240 px、dpi 100；黑色實線 linewidth 1，加 `*` marker（size 2）；`ylim(0,1)`、無邊界（`subplots_adjust(0..1)`、`margins(0,0)`）；`ToTensor` → [3,240,240]，值域 [0,1]。**沒有 CLIP mean／std 正規化** |
| 4 | 載入 | `preprocessing/vision_ts_dataset.py`（L40、L68–69） | `np.load(<id>_line_img.npy)` → `[n,3,240,240]` float |
| 5 | Encoder | `models/clip_vision.py: CLIP_AD`（L79–88）；`encode_image`（L127） | open_clip `ViT-B-16-plus-240`，`pretrained='laion400m_e31'`，12 層、width 896、patch 16 → 15×15 = 225 patch。`_, patch_tokens = model.encode_image(x)`：open_clip 3.2.0 `VisionTransformer.forward` → `_pool`（transformer.py L800–823）：**最後一層輸出經 `ln_post` 後去掉 CLS**（`pool_type='tok'`、`final_ln_after_pool=False`），**不乘 `proj`**，D = 896 |
| 6 | 多尺度 | `clip_vision.py: multi_scale_aggregation`（L8–57）；`model_utils.py: patch_scale.make_mask`（L20–28） | L：3×3 patch 平均（kernel 48 px，stride 16 px）→ 13×13 = 169 個 token；M：2×2（32 px）→ 14×14 = 196 個。在**已經過全窗 attention 的 token** 上做平均（不是 WinCLIP 的輸入遮罩） |
| 7 | 記憶 | `model_utils.py: build_memory`（L138–193）＋`few_shot`（L101） | M0：同一條序列的**全部窗口（含 query 本身）**逐座標 `torch.median` → 一個合成窗；L2 normalize |
| 7′ | **我方 AP arms** | `mm_score.py: pairdist`（L56–60）、`ostat`（L62–68） | **d_ijp = 0.5·min_r(1 − cos(z_ip, z_jr))**，r 遍歷參考窗 j 的全部 patch；跨 j ∈ V_i 取第 k 小（k = min(k, \|V_i\|)）或下中位數；`_ovl`：V_i = {j : \|i − j\| > 3} |
| 8 | Patch 距離 | `few_shot`（L105–112，`row_wise=False`） | M = 0.5·min over **全部 225（或 169／196）個記憶 patch** 的 (1 − cos)：**位置不變**的 1-NN |
| 9 | L/M 回投 | `model_utils.py: harmonic_aggregation`（L43–58） | 每個 patch 取「所有包含它的 L（或 M）pooled token 分數」的**調和平均**。上游 `isin(idx+1)` 對 0-based board 錯位一格；**我方 FIXED 改為 `isin(idx)`**（`mm_score.py` L24–28；E-CONFIRM A4 +0.0210 已確認） |
| 10 | 融合 | `vision_inference_subproc.py`（L69–77）；我方 `mm_score.py: fuse`（L70–77） | (L + M + P)/3，`nan_to_num`；15×15 |
| 11 | 上採樣 | 同上（L84） | `F.interpolate(..., (240,240), mode='bilinear')`（`align_corners` 預設 False） |
| 12 | 列 → 時間 | `model_utils.py: aggregate_anomaly_map`（L266–291） | 每一 pixel column 取**最高 k = ⌈0.25·240⌉ = 60 個 row 值的平均**（降冪排序取前 k）。**這不是 0.25 分位數**（見 §1.3 E-a） |
| 13 | 縫合 | `stitch_anomaly_maps`（L293–340） | step = 240/4 = 60 px；重疊位置取平均（每個內部時間點平均 4 個窗） |
| 14 | 對齊 | `evaluation/evaluation_utils.py: align_anomaly_vector`（L133–） | 內插到窗口覆蓋長度，再補齊／截斷到 T（w240 時 1 px = 1 點） |

### 1.2 本輪由代數推出的事實（未經實驗）

1. **列讀出由前景還是背景主導。** 雙線性上採樣讓每個 patch row 大約對應 16 個 pixel row，所以「最高 60 個 pixel row 的平均」約等於「該 column 中最高約 3.75 個 patch row 的平均」（相鄰 patch row 之間有線性過渡）。設某 column 有 f 個 patch row 的分數明顯高（a），其餘為背景值（b < a）：
   - f ≥ 4 → column 分數 ≈ a（前景主導）；
   - f < 4 → column 分數 ≈ [f·a + (3.75 − f)·b] / 3.75，背景以 (3.75 − f)/3.75 的權重稀釋。
   
   線在平坦段通常只佔 1–2 個 patch row（線寬 1 px＋marker），所以**小振幅、位於平坦段的異常最容易被背景稀釋**；大尖峰跨越多個 row，不受影響。這是一個可檢驗的預測，不是已觀察的結果。
2. **背景值 b 不是常數。** 純白 patch 的像素完全相同，它們的 token 差異只來自 position embedding 與 attention context（E-CTX E1：遠處 pixel-identical patch 的 token 漂移 0.18·Ḡ）。由於步驟 8 是位置不變的 1-NN，空白 query patch 幾乎總能找到距離很小的空白參考 patch，因此 b 通常小，但會隨 context 漂移。
3. **調和平均偏向低值。** 步驟 9 中，只要有一個包含該 patch 的 L／M pooled token 距離很小，調和平均就會被拉低；距離恰為 0 時 `1/0 → inf`，該 patch 的 L（或 M）分數變成 0。L／M 因此會**壓低**位於前景與背景交界的 patch。
4. **M0 的記憶含 query 自己與重疊窗口。** 一次異常會出現在 4 個重疊窗口中（step 60、w 240）。median 對此穩健，但 kNN 類（我方 AP）必須排除重疊窗口（P2 契約）。
5. **輸入沒有 CLIP 正規化。** CLIP 訓練時使用 mean／std 正規化，上游直接送入 [0,1] 影像。這是 encoder 輸入分佈的偏移，我方 FIXED 與所有 arm 都保留了它（與論文時期程式一致）。它的影響從未被測過。

### 1.3 本輪發現的文件事實錯誤（影響推論，建議日後以勘誤附加；本輪不改 `main`）

| # | 錯誤 | 證據 | 影響 |
|---|---|---|---|
| **E-a** | 多份文件（E-CTX 結果 §3、E-CTX run record、`E_LAYER_PREREG.md` §1、E-CTX repro、Reviewer 6627431855 §3-1）把上游的列讀出寫成「0.25 row quantile」 | 上游 `aggregate_anomaly_map` 是**最高 25% row 的平均**；我方主線 scorer（E-ALIGN、E-CONFIRM、MM、P3、E-LAYER 的 `ms.fuse`）都呼叫它，所以主線結果**不受影響**。但 E-CTX 的 `ectx_score.py: fused_time`（L42–53）實作的是 `torch.quantile(mp, 0.25, dim=1)`，也就是**下四分位數**，不是上游讀出 | E-CTX 結果 §3 的描述性數字（遠場 Δt、argmax 落在編輯 column 的 22–42%）以及「6.7/15 列前景 → 由空白 patch 決定」的事後假說，描述的是**一個上游沒有使用的讀出**。下四分位數會刻意挑低值（背景）列，所以「由背景主導」在那個讀出下幾乎是必然。E1、E2 的主要判定（token drift、patch FAR）不受影響 |
| **E-b** | 文件沿用論文說法「使用 penultimate feature map」 | open_clip 3.2.0 的 `encode_image(..., output_tokens=True)` 回傳的是**最後一個 block 經 `ln_post` 後**的 patch token，未投影（width 896）；E-LAYER 的 B6／B9 hook 的是 `resblocks[5]`／`[8]` 的輸出（未經 `ln_post`） | 「CLIP 用了哪一層」的敘述要以程式為準；A0 與 B6／B9 之間還差了一個 `ln_post`，這是 E-LAYER 比較中未被分離的差異 |

## 2. 互斥／競爭假說

| 假說 | 現有支持 | 現有反證 | 尚缺、最小可辨識訊號 |
|---|---|---|---|
| **H-F1** render 幾何／patch 佔有率 | G1：w28 vs w240 在 A3 ΔM1 +0.2451（每點 8.57 px）；geom_check：乾淨窗口前景 patch 中位數 96/225；§1.2-1 的稀釋代數 | G1 在 NAB 失敗（Art −0.098、AdEx −0.163）；GX 改變分數量級但沒有偵測改善；G2-FC foveated 為 `NEGATIVE_STOP`；E-ENC CLIP − PIX +0.140（同一渲染下特徵很重要） | 每個 column 的前景 patch row 數 f_j（由渲染影像算，label-free）與 column 分數對比的關係；漏報是否集中在 f_j < 4 |
| **H-F2** encoder attention／context 稀釋 | E-CTX E1 Δ_feat 0.0421 [0.0407, 0.0436]；drift 隨深度增加；B6 較局部 | E-CTX E2 patch FAR 無有害增加；E-LAYER B6 在 unread 上 −0.0501（更局部反而更差）；E-CTX §3 的時間分數證據來自非上游讀出（E-a） | 在真實資料上，非事件 column 的最高 25% row 中有多少來自背景 patch（f = 0）；它們的分數是否隨遠處內容改變 |
| **H-F3** embedding 分不開相似正常／重複異常／不同 regime | P1：kNN 的前 q 名約 60% 落在稀有正常段；H1a masking；LFAS：沒有異常的 CLEAN 序列 S1′ 最高 | E-ENC：CLIP 勝 PIX／RVIT；SMD 上 A0 0.426 ≫ DIFF 0.165 | 異常 query patch 的最近參考是「同事件的另一次出現」還是正常 patch；正常 query 的最近參考是否跨 regime |
| **H-F4** 參考距離／聚合遮蔽 | MM-3 UCR OEWK − M0 +0.2901；RXF 排除重疊 +0.0263（NAB）；k1／k3 反轉；WSD median 最好 | LFAS-1a：k 選擇沒有增益；UCR 的增益主要來自 median → order statistic，排除重疊只有 +0.0016 | 每個異常 query 的參考距離排序中，同事件窗口出現在第幾名；第 1 名與第 k 名的距離差 |
| **H-F5** 時間回投／融合壓掉定位 | 上游 idx+1 錯位（FIXED 已確認）；PONLY（只用 P、不用 L/M）在 A3 0.495 > A0 0.440；i38：raw AP 上升但事件命中 −13；§1.2-1、§1.2-3 的稀釋代數 | PONLY 在 NAB 0.270 < 0.336；E-ALIGN Stage 0 的峰值偏移可忽略 | L／M／P 各自對事件 column 與非事件 column 的最高 25% row 的貢獻；argmax 相對事件的位置；4 窗平均前後的對比 |

**不預設 CLIP 是 root cause。** 目前唯一直接量到 encoder 內部的是 E-CTX（合成），而它的時間分數部分用了非上游讀出（E-a）。H-F1、H-F4、H-F5 都有獨立於 encoder 的代數或實驗支持。

## 3. Feature-to-score attribution ledger（設計；未執行）

**原則：** 先建立並雜湊 label-free 的 ledger，之後才接上標籤做診斷。

| ledger 欄位 | 粒度 | 定義 | 需要什麼 |
|---|---|---|---|
| `fg_frac` | 窗口 × patch | 該 16×16 patch 中非白像素比例（renderer 精確） | 已渲染影像 `<id>_line_img.npy` |
| `f_col` | 窗口 × patch column | `fg_frac > 0` 的 patch row 數 | 同上 |
| `s_L, s_M, s_P`（harmonic 前／後） | 窗口 × patch | 步驟 8–9 的各尺度分數 | patch token |
| `nn_win, nn_patch, d1, dk3, dmed` | 窗口 × patch（P 尺度） | 第 1 近參考窗口與 patch 的 ID、第 1／3 近與中位數距離（`_ovl`） | patch token（n²·225² 的距離計算） |
| `top_rows` | 窗口 × pixel column | 進入最高 60 row 的 row 所屬 patch row 及其 `fg_frac` | 15×15 融合圖 |
| `stitch_parts` | 時間點 | 4 個重疊窗口各自的 column 值 | 每窗 240 維向量 |
| （之後才接）事件標記 | 時間點 | 已讀標籤 | 已讀資料 |

**快取來源與「0 encode」的真實範圍：**

| 資料 | 現有快取（依已提交 manifest） | 本 ledger 能否 0 encode |
|---|---|---|
| A3 100、NABDEV 11、NABU 34 | `mmd_tokens_w240`：A0（最後層＋ln_post）P 尺度 token，fp32；sha256 逐檔在 `mm/mmd/out/token_manifest.json`（145 條） | **可以**（L／M 可由 P 重算）。距離計算是 GPU 級矩陣運算（NAB 最多約 224 窗：224²·225² 次 896 維內積），0 encode 但不是 0 計算。渲染影像在 kuo 的上游 results 目錄，**其 provenance／雜湊尚未核對**，核對失敗就停 |
| P1 合成 435 | 只有 7 個 arm 的逐點分數 | 不行：需要重新 encode 42,195 次 |
| P3 UCR／WSD 161 | 只有逐點分數 | 不行：需要 82,297 次 |
| E-LAYER Stage B（SMD 等 46 條） | 只有 A0／B6／B9／PONLY 的縫合向量 | 不行 |
| E-CTX 合成 28 條 | 每表示法的 patch 分數、drift（D_cf 等）、下四分位數時間分數 | 部分可以（patch 層級）；沒有 2-D map，也沒有上游讀出 |
| G2-P0 快取（5 條 A3） | 私有、未提交 | 不使用 |

## 4. 最小可否證對照

**AUDIT-1（建議的下一步；需要 Reviewer 與 owner 授權）：** 在 A3 100、NABDEV 11、NABU 34 上，用 `mmd_tokens_w240`（先逐檔核對 sha256）與已渲染影像建立 §3 的 ledger。0 encode；GPU 只做矩陣運算；不載入 CLIP。

- **Fail-closed：** token sha256 不符、渲染影像缺漏或 provenance 無法核對、窗口數不一致、M0 由 token 重算的縫合向量與已存 FIXED 分數差 > 1e−6 → `TECH_BLOCKED`，列出缺口後停止。
- **事前固定的三個歸因量**（先算 label-free 部分，再接已讀標籤）：
  - **A（特徵層／context）：** 非事件 column 的最高 60 row 中，來自 `fg_frac = 0` patch 的比例。
  - **B（參考匹配）：** 在有 ≥ 2 個事件的序列中，異常 query patch 的第 1 近參考窗口落在另一個事件上的比例（遮蔽份額）。
  - **C（列／時間讀出）：** 事件 column 中 `f_col < 4` 的比例；以及把列讀出限制在前景 row 時，事件對非事件的 column 對比改變多少（只是計算，不是新方法的評估）。
- **決策規則（草案，待 Reviewer 定案）：** 三者中只有超過事前門檻（建議以 ≥ 30% 的事件 column 或 FP column 為「實質」）的那一層，才可提出**一個**單一介入；三者都未達門檻 → `NO_IDENTIFIABLE_UPSTREAM_FAILURE`，停止上游路線。
- **限制：** A3／NAB 是大量探索過的已讀資料，ledger 只能作診斷。之後任何介入都需要另一份協定，以及未讀資料；目前沒有乾淨資料，所以確認仍是 `CONFIRM_BLOCKED`。

**未來單一介入實驗的契約**（AUDIT-1 之後才寫協定）：只能有一個介入；對照必須包含原始 A0（FIXED）與 OEWK；必須包含稀有正常模式與重複異常的反例；報告 point／event 指標、定位品質（argmax 與事件的距離）與成本。

## 5. 研究價值與候選（不是再換一層或再換一個 k）

| 層 | 候選（只在 AUDIT-1 指出該層時才考慮） | 現有簡單 baseline 是否已涵蓋 | 先例 |
|---|---|---|---|
| C 讀出 | **前景感知列讀出**：最高 k row 的平均只在 `fg_frac > 0` 的 row 上取（k = min(3.75, f_col) 個 patch row），用 renderer 精確計算，不需估計遮罩 | 否（DIFF／MP／POLY 沒有影像讀出） | ReMem DPFE、AnomalyDINO 的前景遮罩（需歸屬） |
| B 匹配 | 在參考匹配中排除「與 query 互為最近鄰的其他事件窗口」（只在 B 份額高時才有意義） | 否；但與 RAM-A（ReMem／SoftPatch）直接碰撞 | ReMem、SoftPatch |
| A 特徵 | 只有在 A 份額高、且能排除 C 的情況下，才考慮 CLIP 輸入正規化（§1.2-5）或前景限定的 token 讀出 | 否 | WinCLIP 輸入遮罩等（需歸屬） |

在 AUDIT-1 之前，我的判定是 `NO_IDENTIFIABLE_UPSTREAM_FAILURE_YET`：
- 主線結果都用上游的「最高 25% 平均」讀出，沒有實作錯誤。
- E-CTX 的時間分數描述需要勘誤（E-a）。
- 目前最具體、也最便宜可辨識的機制是 §1.2-1 的「前景 row 少於 4 時的背景稀釋」，屬於 C 層，不是 CLIP 本身。

## 6. 自審

- [x] 每個步驟都有檔名、函式與行號；上游與我方改動分開標示（FIXED、AP arms）。
- [x] 已核對「0.25 row quantile」：上游是最高 25% 的平均；E-CTX 的 `fused_time` 用了下四分位數 → 勘誤 E-a。
- [x] encoder 輸出層以 open_clip 3.2.0 原始碼為準（最後層＋ln_post，不是 penultimate）→ 勘誤 E-b。
- [x] 五個假說各自列出支持、反證與最小可辨識訊號；沒有預設 CLIP 是 root cause。
- [x] 「0 encode」的範圍逐資料列出；只有 A3／NAB 可以，且需要 GPU 矩陣運算與渲染影像 provenance 核對。
- [x] 沒有執行任何計算、沒有讀 token 或新標籤、沒有改 `main`、沒有開 Draft PR。
- [ ] 尚未做：渲染影像 provenance 的檔案層級核對（屬 AUDIT-1 的前置步驟，需授權）。
