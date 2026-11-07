# RO-1 協定 v2 — 讀出反事實（RO-PURE 主要；RO-INK 次要、探索）

> **狀態：`PROTOCOL_DRAFT / NOT_SEALED / NOT_AUTHORIZED`。** 本檔只是協定，沒有任何程式、執行或資料存取。
> 取代 `I65_DIAGNOSIS.md` §9 的 v1（v1 原文保留、作廢）。回應 Reviewer PR #66 comment 6702468004 的 C、D 兩節；claim 勘誤見 [`I65_REVISION_1.md`](I65_REVISION_1.md)。

## 1. 問題（收窄後）

**只問一件事：** 在 FIXED 管線**已經產生**的 15×15 融合 patch 分數圖不變的條件下，融合**之後**的時間重建（patch→pixel 上採樣、pixel column 讀出、跨窗 stitch）是否把這些分數中已有的局部化資訊攤平，以致 A3 的點層級指標下降？

**不問：**
- token 是否帶有超出斜率的資訊；
- memory 或 metric 是否是瓶頸；
- L/M harmonic 回投的貢獻（見 Revision 1 D1：RO-PURE 不碰它，這部分維持 `NOT_ASSESSED`）。

## 2. 固定不動的東西

固定項目：
- token（`mmd_tokens_w240`）與 M0 median memory；
- L/M/P 三尺度與 FIXED harmonic（`isin(idx)`）、(L+M+P)/3；
- 窗口 w = 240、step = 60、`align_anomaly_vector`；
- 評估器（TSB-AD `metrics.py` sha256 `13957d15…094d`；win = `find_length_rank(value, 1)`；`generate_curve(..., 'opt', 250)[7]`，與 `ec_metrics.py` 相同）。

**不使用** 輸入影像、任何標籤或事件位置、kNN／OEWK、PONLY 的 L/M 移除。

## 3. 主要臂：RO-PURE = GIR（grid-intersection readout）

記 F_i 為窗口 i 的 FIXED 融合圖（15×15）。

| 步驟 | FIXED（上游） | GIR |
|---|---|---|
| patch→pixel | `F.interpolate(..., 'bilinear')` 15→240 | `F.interpolate(..., 'nearest')`，整數倍 16，等於逐 patch 複製成 16×16 區塊 |
| pixel column 讀出 | 每 column 取 top-60 列平均（上游 `aggregate_anomaly_map`） | 相同 |
| 跨窗 stitch | 覆蓋時間點 t 的各窗口 column 值**取平均** | 覆蓋 t 的各窗口 column 值**取最小值** |

**純讀出的性質（不使用影像、不用 GT）：**
- 對常數分數圖，GIR 與 FIXED 輸出相同。
- 每個時間點的輸出落在 [min_i, max_i] 之間，min／max 取自覆蓋該點的各窗口 column 值，所以不會產生高於任何窗口的分數。
- 序列兩端被覆蓋次數少於 4 的點，取現有窗口的最小值，與上游以 count 平均的處理對應。

**為什麼它可能更窄（代數，只對 P 尺度成立）：**
- step = 60 ≡ 12（mod 16），所以覆蓋同一時間點的 4 個窗口，把該點放在 patch 內的位置 p、p+4、p+8、p+12（mod 16）。
- 單一 patch 的 P 響應在 nearest 下是 16 點的盒子；4 個盒子的交集寬度為 16 − 12 = 4 點。
- 融合圖含有 L/M 的寬響應，所以實際的窄化會小於這個值，由 Gate 0 實測。

**描述性分解（不作判定）：** NN_MEAN（nearest＋平均 stitch）、BIL_MIN（bilinear＋最小值 stitch）。

## 4. 次要臂：RO-INK（探索；標記為「讀出改變＋原始影像旁資訊」）

**定義：** g_i(c) = (1 + v_i(c)) / max_{|c′−c|≤16}(1 + v_i(c′))，其中 v_i(c) 是窗口 i 影像第 c 欄 ink > 0.2 的像素數（去掉 2-px 外框）。把 g 乘在 FIXED 的 column 值上，再照常平均 stitch。γ = 1、鄰域 16 px 事前固定。

**對照（用來否證捷徑）：**

| 對照 | 定義 | 回答的問題 |
|---|---|---|
| INK_PERM | 在每個窗口內，把 **g_i(c) 的值本身**以固定 seed（20261107）跨 column 置換，再相乘 | 乘數的分佈（壓低量的直方圖）與 RO-INK **完全相同**，只有位置錯。回應 Reviewer：v1 的 R_SHUF 置換的是 v，經過局部最大分母之後壓低分佈不同 |
| SLOPE_G | 同一公式，把 v_i(c) 換成 240·\|Δx̃_t\|，t 為 c 對應的時間點，x̃ 為上游前處理後的序列 | 不用影像、只用原始斜率；RO-INK ≈ SLOPE_G 代表它主要是斜率捷徑 |
| DIFF | 已提交的 \|diff\| 分數（不同方法，不是 oracle） | 參考 |

**只作描述：**
- RO-INK − INK_PERM > 0 → 位置對齊的 ink 線索有作用；
- RO-INK − SLOPE_G ≈ 0 → 與斜率注入無法區分。
- RO-INK 的任何結果都**不得**用來追認「純讀出是瓶頸」或「ViT 已含有被攤平的點訊號」。

## 5. 主要判定（唯一 gate）

**估計量：** Δ_P = VUS-PR(GIR) − VUS-PR(FIXED)，A3 100 條。以序列為 cluster 做配對 bootstrap（10,000 次，seed 20261107），取 95% percentile CI。最小實質效果 δ = 0.01，實質增益門檻 +0.02。

| 標籤 | 條件 | 可以說 | 不可以說 |
|---|---|---|---|
| `RO_PURE_GAIN` | CI 下界 > 0 且點估計 ≥ +0.02 | 在固定的 FIXED 分數下，融合後的時間重建（平均 stitch＋bilinear）攤平了跨窗相位中已有的局部化資訊，並降低 A3 點指標 | 讀出是唯一瓶頸；方法已確認；對其他資料族成立 |
| `RO_PURE_SMALL_GAIN` | CI 下界 > 0 且點估計 < +0.02 | 有方向一致但小的效果 | 實質改善 |
| `RO_PURE_NO_MATERIAL_EFFECT_FOR_THIS_OPERATOR` | CI ⊂ (−0.01, +0.01) | **受測的 GIR** 沒有產生實質改變 | 讀出不是瓶頸（L/M 回投未測；其他 operator 未測） |
| `RO_PURE_HARM` | CI 上界 < 0 | GIR 在 A3 有害 | — |
| `RO_PURE_INCONCLUSIVE` | 其他 | — | — |
| `RO_PURE_NOT_IDENTIFIABLE` | Gate 0 未通過 | 在本設定下這個反事實太弱，無法檢驗 | 任何關於讀出的結論 |

**次要（描述，無判定）：**
- 零容忍逐點 AP 的同一對比；
- NN_MEAN、BIL_MIN 的分解；
- NABDEV 11、NABU 34 的 Δ VUS（揭露傷害，不作否決）；
- PONLY（已知值，不是讀出臂）與 DIFF 作為參考；
- RO-INK 與其對照（§4）。

## 6. Gates 與前置檢查（任一不過即停止，不換資料、不改 operator）

**Gate 0（本地 CPU、純合成、執行前需授權）**
- 重用 P0-C Addendum 1／2 的同一個 specified-oracle 設定（s = 0.01、K = 10、24 條、seed 20261107）。
- 三項要求：
  1. FIXED 必須逐值重現 Addendum 2 的 FUSED 結果（max |Δ VUS| ≤ 1e−9）；
  2. GIR 的 FUSED_MEAN／FUSED_OR oracle 響應 FWHM 中位數，至少比 FIXED 小 30%；
  3. GIR 的 oracle VUS 至少比 FIXED 高 +0.03。
- 2 或 3 不成立 → `RO_PURE_NOT_IDENTIFIABLE`，**不進入真實資料**。
- Gate 0 只決定這個 operator 能不能被檢驗，不是對真實效果的預測。

**Gate 1（kuo，L0、不讀標籤）**
- token 145 檔的 sha 與 `main:research/vlm4ts_o1_temporal_scale/mm/mmd/out/token_manifest.json` 相同；
- 由 token 重建 FIXED，與已存的 FIXED（`ec_sets.vit_score_path(...)['FIXED']`，窗口空間 stitched vector）比較，max |Δ| ≤ 1e−6；
- 僅 RO-INK 需要：影像以上游 `preprocess.py`／`draw_image.py` 重繪，逐位元等於快取（AUDIT-1 P2 程序；刪除 anomalies.csv 後重繪）；
- 全部臂的分數寫完後先 sha256、先推送 commit，之後才接上標籤。

**Gate 2（L1）**
- 只讀已讀過的標籤：A3／NABDEV 來自 `$RUN/VLM4TS/data/raw`，NABU 來自 `$RUN/e_confirm/data/raw`；
- 記錄標籤檔 sha256；VUS 的 win 與 `ec_metrics.py` 相同。

## 7. 資料、快取與成本

| 項 | 來源 | 狀態 |
|---|---|---|
| token | kuo `mmd_tokens_w240/{A3,NABDEV,NABU}`（5.2 GB，145 檔） | 已存在；需授權讀取 |
| FIXED parity | E-ALIGN／E-CONFIRM 已存分數 | 已存在 |
| 影像（僅 RO-INK） | 重繪 | 不需新下載 |
| 標籤 | 已讀 | `A3_READ`、`NAB_READ` |

- **計算：** 0 encode、0 GPU。M0 由 token 重建（AUDIT-1 L0 實測 145 條 107 s）；7 個讀出臂 × 145 條，讀出與 VUS 都是 CPU。
- **上限：** 單一 job，wall ≤ 45 分，RSS ≤ 16 GB，輸出 ≤ 500 MB；一次性 claim file，不自動重試，不擴大範圍。
- **範圍：** exploratory、`CONFIRM_BLOCKED`。A3／NAB 已反覆讀過，任何結果都不是方法確認，不是 novelty 主張；GIR／RO-INK 都不併入主線 scorer。

## 8. 之後（只列可能性，不自動開始）

- `RO_PURE_GAIN`：先寫在論文的機制分析章節。若要變成方法，需要新的未讀資料，並另立協定與 owner 決定。
- `RO_PURE_NO_MATERIAL_EFFECT_FOR_THIS_OPERATOR`／`INCONCLUSIVE`：讀出路線只剩 L/M 回投這一段未測。下一個候選是 memory／metric probe（M-1，另立協定）。
- 不論結果如何，RO-INK 只作附錄的描述。

## 9. 需要的授權（本檔不授權任何一項）

1. Reviewer 核對本協定（v2）；
2. Gate 0 的本地 CPU 合成執行；
3. owner 明確授權：kuo 存取、token cache 讀取、已讀 A3／NAB 標籤的再次使用。

## 10. 自審

- [x] 主要臂不使用影像、標籤或 memory 變更；L/M/P 分數固定。
- [x] 唯一主要 gate；其他都是描述。
- [x] `NO_MATERIAL_EFFECT` 標籤只限受測 operator。
- [x] RO-INK 的 placebo 置換乘數本身，壓低分佈完全相同；另有斜率對照。
- [x] 已讀資料的 exploratory 範圍寫明；沒有新資料、沒有 GPU。
- [ ] 尚未有程式；封存前需提交 runner、合成 fixtures 與 SHA。
