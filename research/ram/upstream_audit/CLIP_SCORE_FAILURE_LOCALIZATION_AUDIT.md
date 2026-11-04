# CLIP → Score 失效定位稽核 v1（設計；DOCS-ONLY／READ-ONLY；AUDIT-1 尚未封存）

> **狀態：** 設計修訂 v1，回應 Issue #60 Reviewer comment 6627817022（`UPSTREAM_AUDIT_DESIGN_ACCEPTED_WITH_MAJOR_REVISIONS / AUDIT_1_NOT_READY_TO_SEAL / RUN_NOT_AUTHORIZED`；gate `ERRATA_DOCS_GO / AUDIT_1_REVISE_BEFORE_SEAL / NO_EXECUTION`）。
> **本輪只做了：** 原始碼核對、代數推導，以及讀取已提交的 metadata（`mm/mmd/out/info.json`、`token_manifest.json`、`e_confirm/results/ec_per_series.csv` 的 `T`／`events` 欄）。**0 encode、0 GPU、0 新標籤、0 token cache 讀取、0 render。** 沒有封存 AUDIT-1 runner。
> v0 逐字保留在 [`CLIP_SCORE_FAILURE_LOCALIZATION_AUDIT_v0.md`](CLIP_SCORE_FAILURE_LOCALIZATION_AUDIT_v0.md)。事實勘誤 E-a／E-b 已另以 append-only 方式提交在 docs-only PR **#61**（branch `docs/errata-ea-eb`，94172ce），本文件不再重複，只引用。
> **總判定不變：`NO_IDENTIFIABLE_UPSTREAM_FAILURE_YET`。** 本文件把「已核對的程式事實」與「尚未驗證的 CLIP／row／memory 因果假說」分開寫。

> **v2 註記（2026-11-04，回應 Reviewer 6628063231）：** 本文件主體保留 v1（逐字副本見 [`_v1.md`](CLIP_SCORE_FAILURE_LOCALIZATION_AUDIT_v1.md)）。AUDIT-1 已縮小為**單一 C 層 operator-level 反事實**，見 [`AUDIT_1_PROTOCOL_DRAFT.md`](AUDIT_1_PROTOCOL_DRAFT.md)；A、B 降為延後、只能得到關聯性結論的項目。逐項處置見文末 §11。勘誤 PR #61 已獲 `ERRATA_MERGE_GO`。

## 0. 本版改了什麼（摘要；逐項見 §9）

1. Ledger 拆成兩層：L0 完全不看 GT；L0 雜湊之後，才由 L1 接上已讀標籤做關聯分析（P0-A）。
2. 刪除「3.75 個獨立 patch row」與「f < 4 會稀釋」的事實語氣，改為精確的 240×240 雙線性映射與 top-60 contributor 定義；f < 4 只作待驗 proxy（P0-B）。
3. A／B／C 各自寫出 estimand、分母、失敗反例、matched negative control 與可／不可識別的結論；明寫三者不互斥；取消共同的 30% 門檻，改用「該層的反事實差異能否解釋事件／非事件對比」（P0-C）。
4. 封存前的 cache／provenance／parity 清單、批次與成本上限、`TECH_BLOCKED`／`NOT_IDENTIFIABLE` 規則（P0-D）。
5. 候選讀出必須對照的 baseline；CLIP mean／std 不得與 row 讀出在同一次介入中混測（P1）。

## 1. Source-level dataflow（程式事實；v0 §1.1 原表，行號已核對）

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
| 12 | 列 → 時間 | `model_utils.py: aggregate_anomaly_map`（L266–291） | 每一 pixel column 取**最高 k = ⌈0.25·240⌉ = 60 個 row 值的平均**（降冪排序取前 k）。**這不是 0.25 分位數**（見 PR #61 勘誤 E-a） |
| 13 | 縫合 | `stitch_anomaly_maps`（L293–340） | step = 240/4 = 60 px；重疊位置取平均（每個內部時間點平均 4 個窗） |
| 14 | 對齊 | `evaluation/evaluation_utils.py: align_anomaly_vector`（L133–） | 內插到窗口覆蓋長度，再補齊／截斷到 T（w240 時 1 px = 1 點） |

勘誤 E-a（列讀出名稱）與 E-b（encoder 取層與 `ln_post`）見 PR #61。

## 2. 精確的 top-60 計算與 contributor 定義（P0-B）

**2.1 上采樣（逐像素精確）。** `F.interpolate(x, size=(240,240), mode='bilinear')`，`align_corners=False`。
- 輸出 row y ∈ {0, …, 239} 對應的來源座標是 u(y) = max(0, (y + 0.5)·15/240 − 0.5) = max(0, (y + 0.5)/16 − 0.5)。
- i0 = ⌊u⌋，i1 = min(i0 + 1, 14)，權重 w = u − i0；column x 同理（j0、j1、v）。
- 像素值 = Σ 四個角的權重 × 15×15 融合圖的值。
- 結果：邊界 8 px（y ≤ 7 或 y ≥ 232）只取單一 patch row；其餘每個像素都是相鄰兩個 patch row 的線性組合。**不存在「60 個 pixel row = 3.75 個獨立 patch row」的對應**；v0 的 3.75 只是 toy 近似，已刪除其事實語氣。

**2.2 Top-60 contributor。**
- 對每個 pixel column x，上游以 `np.sort(col)[::-1][:60]` 取平均（L289–290）。分數本身與平手如何打破無關（平手值相同）。
- Ledger 的 contributor 集合以 stable 排序固定：依（值降冪，y 升冪）取前 60 個 row。並記錄邊界平手數，也就是等於第 60 名值的 row 數。
- 每個入選像素 (y, x) 依 2.1 的四個雙線性權重，把貢獻分配到 ≤ 4 個 patch (i, j)。column 分數 = Σ_patch（權重和 × 該 patch 融合值）/ 60，可以精確重建，用作 ledger 的自檢。

**2.3 前景的定義（連續量為主，二值只作敏感度）。**
- patch (i, j) 覆蓋像素 rows 16i–16i+15、cols 16j–16j+15（conv1 stride 16、無 padding）。
- `ink(y, x)` = 1 − min_c img[c, y, x]，值域 [0, 1]，黑線為 1、白底為 0，反鋸齒灰階在中間。
- `fg_frac(i, j)` = patch 內 ink 的平均（連續量）。二值門檻敏感度取 {ink > 0, ≥ 1/255, ≥ 0.1, ≥ 0.5}。
- **空白像素 row：** 在 pixel column x 所屬的 16 px 寬 patch column 帶內，第 y 列所有像素 ink = 0。報告 top-60 中空白像素 row 的比例。
- `f_col(j)` = fg_frac 超過門檻的 patch row 數。**這只是待驗 proxy**，不代表 column 分數一定被稀釋。

## 3. 兩層 ledger（P0-A）

### 3.1 L0：label-free ledger（先算、先雜湊；過程中不讀任何標籤或事件位置）

| 欄位 | 粒度 | 來源 |
|---|---|---|
| `fg_frac`、`ink_rows_blank` | 窗口 × patch | 渲染影像（§2.3） |
| `s_L_raw, s_M_raw`（harmonic 前）、`s_L, s_M, s_P`（harmonic 後） | 窗口 × patch | 由 P token 重算 L／M（上游 `multi_scale_aggregation`）＋ M0 記憶（上游 median） |
| `fused`（15×15）、`top60_rows`、`top60_patch_weights`、`boundary_ties` | 窗口 × pixel column | §2.2 |
| `col_val`、`stitch_parts`（4 個重疊窗口各自的 column 值） | 時間點 | 上游 stitch |
| `nn1_win, nn1_patch, d1, d2, d3, dmed`（`_ovl`；P 尺度） | 窗口 × patch | 我方 `pairdist`／`ostat` 的同一定義，另存 argmin |
| `bg_drift`：fg_frac = 0 的 query patch 到 M0 記憶中最近 fg_frac = 0 patch 的距離 | 窗口 × patch | 同上 |

L0 寫完即計算 sha256 並推送 commit；之後不得改 L0 的任何欄位定義。

### 3.2 L1：label-joined 分析（只在 L0 雜湊後；只用已讀標籤；只作診斷）

- 事件 column／非事件 column、事件 patch、「另一個事件」的窗口集合，全部只能在 L1 由已讀 GT 定義。**它們不是部署時可觀測的量**，也不得回頭影響 reference 選擇、mask 或任何介入。
- 每個事件 column 配一個 **matched 非事件 column**：同一序列、該 column 與任何事件窗口的時間距離 > 240 點、`f_col` 相同（不足時取最接近者），配對規則以 L0 欄位決定並事先固定。

## 4. 三個診斷量（P0-C；三者不互斥）

一次漏報可能同時牽涉讀出、匹配與特徵三層，所以**不以佔比選層**。每一層的判準都是：該層的反事實或可觀測差異，能否解釋事件 vs matched 非事件的 column 分數對比（或定位錯誤）；並且它的 negative control 沒有出現同等的差異。

| | A：特徵／context（H-F2） | B：參考匹配遮蔽（H-F3、H-F4） | C：列／時間讀出（H-F1、H-F5） |
|---|---|---|---|
| **Estimand** | 非事件 column 中，「高分 column（該序列非事件 column 分數前 10%）」與「其他非事件 column」之間，top-60 來自背景 patch（fg_frac = 0）的權重差，以及其 `bg_drift` 差 | 在合格序列的事件 fg patch 上，k1 最近參考落在另一事件窗口集合的比例，且這件事對分數有效應：該 patch 的 d3 − d1 > δ（δ 由 L0 中非事件 patch 的 d3 − d1 中位數決定），而且該 column 的 k3 − k1 對比上升 | 事件 vs matched 非事件的 column 對比，在官方 top-60 與三個反事實讀出之間的差：(i) row max；(ii) top-k（k = 16、32 pixel rows）；(iii) 前景限定 top-60（只取 fg_frac > 0 的 row，權重依 §2.2） |
| **分母** | 每條序列的非事件 column（A3、NAB 分開） | 至少 2 個**獨立**事件（窗口相距 > 3）的序列中的事件 fg patch | 事件 column（與 matched 非事件 column 配對） |
| **失敗反例** | 高分與其他非事件 column 的背景權重相同 → 背景入選 top-60 只是常態，不是 context harm | 最近參考雖在另一事件上，但 d3 − d1 ≤ δ，或 k3 不改變對比 → 有命中但沒有遮蔽效應 | 反事實讀出讓事件與非事件 column 同步上升，對比不變 → 幾何上 f_col 小，但不構成稀釋 |
| **Matched negative control** | 同序列中、與任何事件相距 > 240 點的「全正常窗口」：計算相同的高分 vs 其他差 | 把「另一事件窗口集合」換成同數量、同樣不重疊的隨機正常窗口集合（RXF 式、固定 seed），計算相同的比例與效應 | 同一反事實套到兩個非事件 column 的配對（非事件 vs 非事件）；其對比改變應為 0 |
| **可識別的結論** | 「在 A3／NAB（已讀）上，背景 contributor 與 FP 型高分 column 相關」 | 「在合格序列中，k1 遮蔽對事件對比有可量的效應」 | 「官方 top-60 讀出相對某反事實讀出，降低了事件對比」 |
| **不可結論** | CLIP attention 是 root cause（沒有 C0 或無 attention 對照） | 部署時可觀測；對 UCR／WSD 成立 | 前景限定讀出是更好的方法（它也可能刪掉有益的背景 context 證據） |

- **統計：** 以序列為 cluster 的 paired bootstrap（2,000 次，95%），A3 與 NAB 分開報告。
- **「已識別」的判準：** 預測方向的 CI 排除 0，且 negative control 的 CI 包含 0。
- **結果的寫法：** 可能同時識別多層，也可能沒有任何一層被識別（`NO_IDENTIFIABLE_UPSTREAM_FAILURE`）。之後由 Reviewer 比較，決定**一個**單一介入。

## 5. 封存前清單（P0-D；任何一項不過 → `TECH_BLOCKED`，停止並列出缺口，不換資料、不重算替代）

1. **Token：** kuo `mmd_tokens_w240/{A3,NABDEV,NABU}/*.pt` 共 145 檔，逐檔 sha256 = 已提交 `mm/mmd/out/token_manifest.json`（145 條：A3 100、NABDEV 11、NABU 34）；形狀 [n, 225, 896]，n = `mm/mmd/out/info.json` 的 windows。
2. **影像 provenance：** 影像來源是 `$RUN/VLM4TS/results/<ds>/<f>/<f>_line_img.npy`，窗口數必須等於 token 的 n。
   - repo 中沒有已提交的影像雜湊，所以以上游 `preprocess.py` 與 `draw_image.py`（0be0fc5，kuo 的 matplotlib 3.10.7／Pillow 12.0.0）在 CPU 上重新渲染，必須與快取影像**逐位元相同**；不同 → `TECH_BLOCKED`。
   - 這一步是 CPU render，不是 encode，需要在授權範圍內明列。
3. **M0 parity：** 由 token 經上游 L／M pooling、M0 median 記憶、FIXED harmonic、(L+M+P)/3、雙線性、top-60、stitch、`align_anomaly_vector` 重建的時間向量，必須等於已存的 FIXED 分數（A3／NAB 取 E-ALIGN／E-CONFIRM 的 FIXED raw），max |Δ| ≤ 1e−6。
4. **Ledger 自檢：** 由 §2.2 contributor 權重重建的 column 值，與上游 `aggregate_anomaly_map` 的值差 ≤ 1e−9；平手與 NaN（`nan_to_num` 前）的數量要報告。
5. **時間軸：** 窗口 i 覆蓋原始點 [60i, 60i + 240)；`align_anomaly_vector` 的覆蓋長度與 T 的關係逐序列記錄；L1 才讀標籤，並記錄標籤檔的 sha256。
6. **B 的可識別性：** 已提交的 `ec_per_series.csv` 顯示事件數 ≥ 2 的序列有 A3 96/100、NABDEV 3/11、NABU 25/34。但「窗口相距 > 3 的獨立事件」需要事件位置，只能在 L1 判定；A3 每條只有 25 個窗口，實際合格數可能遠少於 96。
   - **事前規則：** 某 group 合格序列 < 20 → 該 group 的 B = `NOT_IDENTIFIABLE`。不改門檻、不換資料。NABDEV 事件數 ≥ 2 的只有 3 條，必然 `NOT_IDENTIFIABLE`。

## 6. 成本與批次上限（P0-D）

| 項 | 數字（來自已提交的 `mm/mmd/out/info.json`） |
|---|---|
| 窗口數 n | A3 全部 25；NABDEV 22–64；NABU 15–262 |
| 三尺度 pairwise 次數 | Σ n(n − 1)(225² + 169² + 196²) = 9.908×10¹⁰（與 info.json 的 `pairwise_all_scales` 逐序列一致） |
| MMD 實測（同樣的 pairwise，7 個 arm） | GPU 合計 407.1 s；單序列最長 17.5 s；峰值 2,077 MB |

- **批次：** 逐 query 窗口 i、逐尺度計算 z_i [N, D] @ Z_flatᵀ [D, n·N] → [N, n, N]，取 min／argmin／order statistic 後只保留 [N, n] 的距離與前 3 名 ID。**禁止**形成 [n, N, n, N] 張量。
  - 單一 query 的最大中間張量（n = 262、P 尺度）：225 × 262 × 225 × 4 B ≈ 53 MB。
- **Ledger 儲存：** 每個 patch 只存 nn1 窗口／patch ID、d1、d2、d3、dmed；最大序列約 262 × 225 × 262 個距離值（≈ 62 MB fp32）若全存會過大，所以只存統計量，不存完整距離矩陣。
- **上限（提案）：** 單一 job；GPU wall ≤ 30 分鐘、峰值 VRAM ≤ 8 GB、CPU RSS ≤ 32 GB、輸出 ≤ 2 GB。超過任何一項就停止，不自動重試，也不擴大範圍。
- **不載入 CLIP、不 encode。** CPU re-render 只用於 §5-2 的 provenance 核對。

## 7. 候選讀出必須對照的 baseline（P1；只在 C 被識別後才寫介入協定）

- 前景感知讀出**不是**已證實的改進。之後若提出，必須對照：
  - 官方 top-60；
  - row max、top-k（k = 16、32）；
  - 純前景遮罩（不加權）；
  - 原始 FIXED（A0）與 OEWK；
  - 簡單 baseline DIFF、MP、POLY。
- 必須回答：前景限定是否刪掉了 L／M 擴散到背景的**有益** context 證據（A3 上 PONLY 較好、NAB 上 L／M 較好的先例）。
- 先例碰撞：ReMem DPFE（前景 PCA 遮罩）、AnomalyDINO 的 zero-shot masking；介入協定前要再查影像 AD 的 readout／mask 先例。
- **CLIP mean／std 正規化**是可研究的輸入契約差異，但不是已確認有害的分佈偏移；**不得**與列讀出在同一次介入中混測。

## 8. 範圍與限制

- A3、NABDEV、NABU 都是大量探索過的已讀資料。AUDIT-1 只能作診斷，任何介入的確認都需要新的協定與未讀資料（目前沒有，`CONFIRM_BLOCKED`）。
- AUDIT-1 沒有「無 attention」的對照，所以即使 A 被識別，也不能結論 CLIP attention 是 root cause。

## 9. Change Log（Reviewer 6627817022 → v1）

| Reviewer 項目 | v1 處置 | 位置 |
|---|---|---|
| §1 E-a／E-b 勘誤 | 已在獨立 docs-only PR #61 以 append-only 方式提交（0 行刪除）；本文件只引用 | 頁首、§1 |
| P0-A 標籤隔離 | L0 label-free（先雜湊）／L1 label-joined 兩層；事件、非事件、另一事件只在 L1 定義，明寫不可部署觀測 | §3 |
| P0-B 3.75／f < 4 只是 toy | 精確雙線性座標與權重、stable top-60 contributor、邊界平手、連續 fg_frac＋門檻敏感度、空白像素 row 比例；f < 4 改為待驗 proxy | §2 |
| P0-C A／B／C 不足以定責 | 每項寫 estimand、分母、失敗反例、matched negative control、可／不可結論；三者不互斥；取消 30% 門檻，改用解釋對比＋negative control 的判準 | §4 |
| P0-D 成本／parity／provenance | token sha、影像逐位元 re-render、M0 parity ≤ 1e−6、ledger 自檢、時間軸、B 的合格數規則；批次設計與上限，以 MMD 實測數字為依據 | §5、§6 |
| P1 baseline／novelty、CLIP 正規化不混測 | 對照清單與先例碰撞；正規化另案 | §7 |

## 10. 自審

- [x] L0 的欄位都不需要標籤；所有事件相關量只出現在 L1。
- [x] top-60 的計算可以逐像素重建，平手不影響分數，只影響 contributor 歸屬（已記錄）。
- [x] 沒有把 f < 4、背景入選或最近參考落在另一事件寫成已證實的失效。
- [x] A／B／C 各有 negative control；判準不是佔比。
- [x] 成本數字取自已提交的 MMD info.json；沒有讀任何 token、影像或新標籤。
- [x] 事件數 ≥ 2 的計數取自已提交的 `ec_per_series.csv`（歷史已讀資料的 metadata）；獨立性留待 L1。
- [x] 沒有封存 runner、沒有任何計算、沒有開新的實驗 PR。執行仍需 Reviewer 判定 GO 與 owner 授權。

## 11. v2 修訂（Reviewer 6628063231 → v2）

| 項 | 處置 | 位置 |
|---|---|---|
| C1 control 不顯著 ≠ 無影響 | 主判定改用直接配對 contrast Δ_spec = VUS(s_fg) − VUS(s_pl)＋CI；事前固定最小實質效果 δ = 0.01；等價只以「CI 完全落在 ±δ 內」判定；CI 太寬一律 `C_INCONCLUSIVE` | 協定 §4 |
| C2 A 只是關聯 | A 移出 AUDIT-1；日後只能標 `CONTEXT_ASSOCIATION_ONLY`；對照與 treatment 必須不重疊；不使用 `ENCODER_CAUSE_*` 標籤 | 協定 §8 |
| C3 B 的污染與遮蔽分開 | B 移出 AUDIT-1；日後需要無歧義 mapping、matched contrast、正負對照；否則只能標 `MATCHING_ASSOCIATION_ONLY` | 協定 §8 |
| C4 C 的多重候選與挑選偏差 | **唯一主要對照**：R_fg vs R_off；row max／top-16／top-32 從主判定中刪除；遮罩只來自影像；主要指標是整條序列的 VUS-PR，所以不需要依標籤配對 column；cluster 為序列；point（VUS-PR、AP）與 event（固定 α F1，描述）分開 | 協定 §1、§3、§4 |
| C5 工程 | 雙線性公式對末端索引 clamp（i0、i1 ≤ 14），並以 `F.interpolate` 本身逐元素比對（float64，max \|d\| 6.7e−16）；四角權重和在角落、邊界與內部皆為 1；contributor 重建等於逐字複製的上游 `aggregate_anomaly_map`（max \|d\| ≤ 5.6e−16）；正式 runner 直接呼叫 `F.interpolate`；`TECH_BLOCKED_ENV` 與 `TECH_BLOCKED_PROVENANCE`、`TECH_BLOCKED_DATA` 分開；L0 記錄所有 sha256、序列與窗口索引、軟體版本，L1 不得修改 L0 | `fixtures/`（17/17 PASS，純合成）；協定 §3、§5 |
