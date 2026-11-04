# AUDIT-2 協定草稿 d0 — A3 上的特徵可分性（F）與單一 operator 敏感度（M／R）

> **狀態：DOCS-ONLY 草稿，未封存，未授權執行。** 回應 Issue #60 Reviewer 6631245197（`AUDIT_2_LADDER_DESIGN_GO_WITH_CORRECTIONS / RUN_NOT_AUTHORIZED / NO_NEW_DRAFT_PR`）。本輪沒有執行任何 job、沒有 encode、沒有讀新標籤，也沒有跑 oracle-clean。以下的可行性數字只來自已提交的 CSV（`elayer_A_per_series.csv` 的 `events` 欄與配對差）。
> 執行需要：(1) Reviewer 對 d0／d1 的 GO；(2) owner 另外明確授權。

## 0. 這份 d0 改掉了 triage v1 的什麼（P0-1～P0-5）

| Reviewer | triage v1 §5 的問題 | d0 的處理 |
|---|---|---|
| P0-1 | NABU 數字錯誤；把方法落差 0.463 當成可分層的「資訊損失」；因果用語 | triage 已改為 v2；本協定**不做損失分解**，只問兩個可辨識的問題（§1） |
| P0-2 | S1 = token 上的 1-NN 距離，混合了特徵、參考建構、距離與 NN 選擇 | **F 與 M 分開**：F 用無記憶的 patch 分離度（§3）；M 在同一特徵、同一距離、同一 scoring 下只換參考政策（§4 V1） |
| P0-3 | patch column、pixel column、時間點各自的 AUROC 不可比 | M／R 家族**只用一個 primary estimand**：最終對齊時間點的 VUS-PR（§4）。F 家族有自己的 estimand，不與 VUS 比較、不相減 |
| P0-4 | 階梯一次換多個環節 | 每個對比只替換**一個** operator，其他全部與 FIXED 相同（§4 表） |
| P0-5 | 治理、成本、oracle 隔離沒寫 | §5 L0／L1 分離；oracle 臂只在 L1；§6 成本上限；§7 NO-GO |

## 1. 兩個問題（都只在已讀的 A3 上作診斷）

- **Q-F：** 在不經任何記憶或距離的情況下，A0 token（最後一層＋`ln_post`，D = 896）能否把「落在事件時間上的 ink patch」與「其他 ink patch」線性分開？這個分離度與**同一批 patch 的像素向量**（PIX）相比如何？
- **Q-V：** 在同一批 token 與 FIXED 管線下，**只換一個 operator**（參考政策、列讀出、縫合），最終時間點的 VUS-PR 是否改變超過 δ？

**這份協定不回答：**
- A0 與 DIFF 之間 0.463 的落差「分配」到哪幾層。兩者是不同方法，不能分解。
- CLIP／encoder 是否是根因。要回答這個需要 encoder 層級的配對介入（新 encode），不在本協定內。
- 任何方法增量。A3 已讀，所有結果都標 `A3_READ` 與 exploratory。

**與一般 baseline／ablation 的差別（自問）：**
- Q-V 本質上是 operator ablation，只能說「在 A3 上最終分數對哪個 operator 敏感」。
- Q-F 是 rendered time series 上 CLIP 與像素的配對可分性比較，搜尋中沒有看到先例（非窮盡）。
- 若 Reviewer 認為 Q-V 只是一般 ablation，**建議刪減成 Q-F＋V1**；若連 Q-F 也不足以構成獨立問題，則 `AUDIT_2_DESIGN_STOP`，回到 MM-3 寫作（§9）。

## 2. 資料與輸入

| 項 | 內容 |
|---|---|
| 主要 | Yahoo A3 100 條（已讀；每條 n = 25 窗口；事件數中位 9.5，範圍 1–16，來自已提交 CSV） |
| 描述 | NABDEV 11（只描述，不判定）。**不使用 NABU、UCR、WSD、SMD** |
| Token | `mmd_tokens_w240/A3/*.pt`、`NABDEV/*.pt`；逐檔 sha = 已提交 `mm/mmd/out/token_manifest.json`（AUDIT-1 P1 已驗證 145／145） |
| 影像 | `$RUN/VLM4TS/results/<ds>/<f>/<f>_line_img.npy`；L0 重新以上游 `preprocess.py`（刪除 anomalies.csv）重繪並逐位元比對（AUDIT-1 P2 的程序；當時 A3 100／100 相同） |
| Parity 參照 | `ec_sets.vit_score_path` 的 `FIXED` 與 `PONLY` 向量（E-ALIGN／E-CONFIRM） |
| DIFF（只作參考） | E-CONFIRM `ec_baselines.py`：對逐序列 MinMax 縮放的原始值取 `|x_t − x_{t−1}|`（首點 0），長度 T，**不平滑**；VUS 與 ViT 臂用同一個 `generate_curve(…, win, 'opt', 250)` 與 `win = find_length_rank(value, 1)`。DIFF 不是 ViT4TS 管線的 oracle 上界，只列出作參考 |
| 標籤 | 只在 L1 讀；沿用 E-CONFIRM 的 `gp.labels`（events 以 `json.loads` 解析） |

## 3. F 家族（Q-F）：無記憶的 patch 分離度

### 3.1 單位與 label-to-patch mapping

- **候選 patch（label-free，L0 決定）：** 每個窗口的 15×15 patch 中，`fg_frac > 0` 的 ink patch（AUDIT-1 的 `ink`／`fg_frac`，16×16 區塊）。
- **時間映射（事前固定）：** 窗口 w 的 pixel column c 對應原始時間 t = 60w + round(c·239/240)。這是 matplotlib 在 `margins(0,0)` 下把 x ∈ [0, 239] 映到 240 px 的線性關係，誤差 ±1 點。patch column j 的時間支援 = {60w + round(c·239/240) : c ∈ [16j, 16j+16)}。
- **事件 patch（L1）：** ink patch 所在 patch column 的時間支援與任一 GT 事件區間相交。非 ink patch 一律不進 F 分析。
- **重複觀測：** 同一時間點出現在最多 4 個重疊窗口中。F 不 stitch，而是以**序列為 cluster** 做 bootstrap，並另外報告「每個（序列、時間點）只取一個窗口（最早的）」的去重版本。

### 3.2 表示法（配對）

| 臂 | 輸入 | 前處理 |
|---|---|---|
| F-CLIP | A0 token [225, 896]（ink patch 列） | L0：在固定 seed 抽樣的 50,000 個 ink patch 上擬合 PCA → 64 維（label-free）；z-score 在每個訓練 fold 內擬合 |
| F-PIX | 同一 patch 的像素 [16·16·3 = 768]，值域 [0, 1]（`ToTensor` 輸出） | 同上：PCA 64 維；z-score 在訓練 fold 內 |

兩臂的候選 patch、patch 支援（16×16）、維度（64）、正規化、分類器、fold 完全相同。唯一差別是表示法。

### 3.3 分類器與 estimand

- **分類器：** L2 logistic regression（C = 1.0，`class_weight='balanced'`，lbfgs，max_iter 1000）。
- **Fold：** 5-fold，依**序列**分組（排序後序列序號 mod 5，label-free），out-of-fold 分數。
- **Estimand：** 合併 out-of-fold AUROC；Δ_F = AUROC(F-CLIP) − AUROC(F-PIX)。序列 cluster bootstrap，`default_rng(20261104).integers(0, n, (10000, n))`，95% percentile CI。
- **分層描述：** 依 `fg_frac` 三分位 × patch row 三段的分層 AUROC，回應 render 幾何混淆。
- **負對照（必過）：** 在每條序列內，把事件旗標在 ink patch 間以固定 seed 隨機置換（保持數量）後重跑。兩臂 AUROC 的 95% CI 都必須包含 0.5，否則 `F_LEAK_STOP`（fold 或映射有洩漏），F 家族不報告。
- **報告方式：** 只描述 Δ_F 與 CI，**沒有門檻、沒有「encoder 根因」判定**（P0-2：不以 CLIP ≈ PIX 的任意界限作根因檢定）。

**可以說：** 在 A3（已讀）上，A0 token 對事件 ink patch 的線性可分性，比同一批 patch 的配對像素向量高／低 Δ_F。

**不可以說：**
- encoder 造成或沒有造成 ViT4TS 在 A3 的落差；
- 監督式 probe 的可分性等於 ViT4TS 無監督 scoring 可達的效果。

## 4. V 家族（Q-V）：單一 operator 替換，共用 primary estimand

### 4.1 管線契約（每一步的輸入／輸出）

| 步 | operator | 輸入 → 輸出 | FIXED 的設定 |
|---|---|---|---|
| a | 特徵 | 影像 → token P [n, 225, 896]（快取） | A0 |
| b | 多尺度 | P → L [n, 169, 896]、M [n, 196, 896] | 上游 `multi_scale_aggregation` |
| c | **參考** | 每尺度一個參考集合 | M0：全部 n 窗（含 query）逐座標 median |
| d | 距離 | → [n, 169]／[n, 196]／[n, 225] | 0.5·min(1 − cos) |
| e | 回投＋融合 | → [n, 15, 15] | FIXED harmonic `isin(idx)`；(L + M + P)/3；`nan_to_num` |
| f | 上採樣 | → [n, 240, 240] | bilinear，`align_corners=False` |
| g | **列讀出** | → [n, 240] | 每欄最高 60 row 的平均 |
| h | **縫合** | → 長度 (n − 1)·60 + 240 | step 60，重疊處取平均（向量層級，已證明與上游逐位元相同） |
| i | 對齊 | → 長度 T | `align_anomaly_vector(v, T, 240, 60, n)` |

### 4.2 臂與對比（每個對比只改一格）

| 臂 | 與 FIXED 的唯一差別 | 角色 |
|---|---|---|
| A_FIX | — | 基準；L0 parity：對已存 FIXED max\|Δ\| ≤ 1e−6 |
| A_P | e：只用 P（不做 L／M 回投與融合） | **正對照**：L0 parity 對已存 PONLY ≤ 1e−6；L1 必須重現 E-LAYER A 的 A3 VUS 差 +0.0551（容差 1e−4，因為 parity 容許 1e−6 的分數差），否則 `PIPELINE_STOP` |
| A_OC | c：**oracle-clean 參考**（見 4.3；用 GT，只在 L1 建立） | V1：參考政策的上界診斷 |
| A_R16 | g：每欄最高 **16** row 的平均（約 1 個 patch row；理由見審計 v0 §1.2-1 的代數） | V2：列讀出敏感度 |
| A_SMAX | h：重疊處取**最大值**而非平均 | V3：縫合敏感度 |

- 所有臂輸出長度 T 的時間向量，用同一個 VUS-PR。VUS-PR 只依每條序列內的分數排序，所以各臂之間的分數尺度差異不影響比較，不需另做 rank normalization。
- 比較順序事前固定為 V1、V2、V3。三者都報告（不做序列式 gating）。

### 4.3 oracle-clean 參考（V1）的事前規則

- **整窗乾淨（不採用）：** 已提交 CSV 顯示 A3 每條序列中位 9.5 個事件，每個事件最多出現在 4 個重疊窗口。只有 23／100 條（事件數 ≤ 5）能保證至少 5 個完全乾淨的窗口，所以預期整窗規則會 `NOT_EVALUABLE`。
- **採用 patch-column 乾淨的 median：** 對每個 token 位置（P 的 patch，或 L／M 的 pooled token），median 只取「該 token 所覆蓋的 patch column，其時間支援不含任何 GT 事件」的窗口；其餘步驟與 M0 相同。
- **可評估性：** 若某條序列有任何 token 位置的合格窗口 < 3，該序列 V1 `NOT_EVALUABLE`。若 A3 中 `NOT_EVALUABLE` > 20 條，V1 整體標 `NOT_EVALUABLE`，不得改規則或挑序列。
- **隔離：** A_OC 只在 L1、在 L0 雜湊之後建立；它不是可部署臂，結論只能稱「上界診斷」。

### 4.4 統計與判定

- Δ_V = 序列平均 [VUS(arm) − VUS(A_FIX)]，A3 n ≤ 100。
- 序列 cluster paired bootstrap（共用索引矩陣，同 §3.3）。三個對比做 Bonferroni，報告 **98.33%** percentile CI。
- δ = 0.02 VUS-PR（沿用 E-LAYER／E-HYB 的非劣界；事前固定）。
- **精度可行性：** 用已提交的 A3 PONLY − FIXED 配對差 SD 0.0428 推算，n = 100 時 98.33% CI 半寬約 2.39 × 0.0428 / 10 ≈ 0.010 < δ。若 SD 接近 E-CONFIRM 的 ORIG − FIXED（0.0808），半寬約 0.019，仍略小於 δ。

| 標籤（每個對比；互斥、窮盡） | 條件 |
|---|---|
| `OP_SENSITIVE_GAIN` | Δ ≥ δ 且 CI 下界 > 0 |
| `OP_SENSITIVE_HARM` | Δ ≤ −δ 且 CI 上界 < 0 |
| `OP_NOT_SENSITIVE` | CI ⊂ (−δ, δ) |
| `OP_INCONCLUSIVE` | 其他 |
| `NOT_EVALUABLE` | 只適用 V1（§4.3） |

**全域：** V1～V3 都是 `OP_NOT_SENSITIVE`／`OP_INCONCLUSIVE` → `AUDIT2_NO_SENSITIVE_OPERATOR`。

**補充指標（只描述）：** AP；固定 α = 0.01 的事件命中與 FP（E-CONFIRM 的 Orion-unweighted 計數）；argmax 與事件的時間距離；NABDEV 的同一估計量；每臂對 point 與 event 指標方向不一致的序列數（反例）。

**可以說：** 在 A3（已讀）、固定 A0 token 與 FIXED 其他步驟時，最終 VUS-PR 對 operator X 敏感（或不敏感），幅度 Δ_V。

**不可以說：**
- 「資訊在 X 這一步流失」；
- 換成 X′ 是方法改進（需要新資料確認）；
- A_OC 的增益可在部署時取得。

## 5. 治理：L0／L1 分離

| 階段 | 內容 | 標籤 |
|---|---|---|
| L0（label-free） | 封存檢查；token sha；影像重繪逐位元比對；A_FIX、A_P、A_R16、A_SMAX 的時間向量與 parity；ink patch 清單、PCA 模型、F-CLIP／F-PIX 的 64 維特徵；所有輸出 sha 寫入 manifest | 不讀 |
| 提交 | L0 manifest sha 先提交到 repo | — |
| L1a | 讀 GT → 事件 patch 旗標、patch-column 乾淨窗口清單 → 建 A_OC → 所有臂的 VUS／AP／事件計數 | 讀（已讀資料） |
| L1b | F 家族 probe（含負對照） | 讀 |

- 標籤不進入 L0 的任何 scoring、參考選擇、PCA 或 patch 選擇。
- A_OC 與可部署臂存在不同輸出檔，manifest 分開。
- L1 只能讀 L0 已雜湊的輸出，不得修改。

## 6. 成本與上限（0 encode ≠ 0 計算）

| 項 | 估計 | 上限 |
|---|---|---|
| encode／CLIP 權重 | 0／不載入 | 0 |
| 重算 M0 融合圖、四個讀出臂（A3＋NABDEV 111 條） | AUDIT-1 L0 在 145 條上做同類重算＋5 種讀出，Python 部分 107 s（CPU，8 threads；不含重繪） | — |
| A_OC（L1） | 每條每尺度最多 225 個位置 × 25 窗的 median，CPU | — |
| pairwise 距離矩陣 | **不需要**（不重算 OEWK） | 0 |
| F 特徵 | A3：100 × 25 × 225 = 562,500 個 patch 中的 ink 子集；PCA 64 維 float32 約 144 MB／表示法 | — |
| F probe | 2 表示法 × 5 fold × (原始＋負對照) = 20 次 logistic regression | — |
| 合計 | CPU only，單一 job | wall ≤ 30 分；RSS ≤ 16 GB；輸出 ≤ 1 GB |

## 7. 停止與 NO-GO

| 代碼 | 條件 |
|---|---|
| `TECH_BLOCKED_DATA` | token sha 不符；窗口數不一致 |
| `TECH_BLOCKED_PROVENANCE` | A3 影像重繪不是逐位元相同 |
| `PIPELINE_STOP` | A_FIX 或 A_P 的 parity > 1e−6；或 A_P 未重現 +0.0551（±1e−4） |
| `INSUFFICIENT_DATA` | A3 可用序列 < 90（排除只能由 L0 決定，上限 10） |
| `NOT_EVALUABLE`（V1） | §4.3 |
| `F_LEAK_STOP` | F 負對照 CI 不含 0.5 |
| `TIME_SUPPORT_UNPROVEN` | §3.1 的時間映射在合成 fixture 上無法以 ±1 點重現（封存前測） |
| `AUDIT2_NO_SENSITIVE_OPERATOR` | §4.4 |
| `OPERATOR_ATTRIBUTION_CONFOUNDED` | 任一對比被發現改了不只一格（封存前由 fixture 逐步比對中間張量） |

不重試、不換資料、不改門檻。

## 8. 封存前還要做的事（本輪不做）

1. 程式：重用 `audit1_core.py`（ink、fg_frac、縫合、bootstrap），新增 A_OC、A_R16、A_SMAX 與 F 家族。
2. 合成 fixtures：
   - 每個臂與 A_FIX 的中間張量只在指定那一格不同；
   - §3.1 的時間映射與 matplotlib render 的對應；
   - patch-column 乾淨 median 的可評估性規則；
   - F 負對照在無資訊資料上的 AUROC ≈ 0.5；
   - 在合成資料上做端到端 smoke。
3. 列出所有輸入 sha、軟體版本與 L1 程式 sha，封存後才申請執行。

## 9. 自審與替代方案

| 風險 | 說明 |
|---|---|
| A3 已讀 | 所有結論為 exploratory；即使出現 `OP_SENSITIVE_GAIN`，也沒有乾淨資料可確認（SMD 保留池不足以做 source-disjoint 確認） |
| Q-V 是一般 ablation | 最終只能指出「敏感的 operator」，不能指出損失位置；V2 的 k = 16 是單一事前選擇，不掃描 |
| F 是監督式 probe | 回答的是「token 是否含可線性讀出的事件資訊」，不是無監督 scorer 的表現；PCA 64 維可能壓掉部分資訊，兩臂相同 |
| 時間映射 ±1 點 | 尖峰型事件很短，邊界 patch 可能誤標；用去重版本與分層報告揭露 |
| 多重比較 | V 家族 Bonferroni；F 家族只描述 |
| oracle 用 GT | 僅上界；patch-column 乾淨規則本身也是設計選擇 |

**替代：** `AUDIT_2_DESIGN_STOP`——若 Reviewer 判定 Q-F 與 Q-V 都不足以構成與一般 baseline 不同、可辨識的問題，停止 AUDIT-2，回到 MM-3 論文寫作，上游部分只寫成限制章節。

**我的判斷：**
- Q-F 是本協定裡唯一可能產生新資訊的部分：它直接檢查 A0 token 在 A3 尖峰型事件上是否可分，並以配對像素向量排除 render 混淆。
- Q-V 價值較低，但成本很小，而且 A_P 正對照可以檢驗管線重建。
- 若要更精簡，我建議保留 Q-F＋V1，刪掉 V2、V3。
