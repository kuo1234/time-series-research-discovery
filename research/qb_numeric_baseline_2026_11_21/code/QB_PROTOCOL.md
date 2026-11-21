# Q-B 協定：ViT4TS 表徵的獨立價值 — 數值子序列基線稽核（事前封存）

- 日期：2026-11-21。依據：Owner 任務書「Q-B — ViT4TS Independent Representation Value: Numeric Subsequence Baseline Audit」（對話中貼上）。
- 本檔與 `code/` 在**用任何 DEV 異常標籤計算新臂表現之前**推送，SHA256 見 `code/SEAL.sha256`。
- 性質：**探索性**。資料是已曝光的 E-READ DEV，任何結果都不得稱為 Confirm。
- 預算：kuo CPU，0 次 CLIP 前向，0 次 GPU，0 次訓練。不讀 HOLD，不開新來源標籤，不改任何既有封存檔。

## 1. 問題

在相同的異常偵測與記憶比較條件下，Frozen CLIP 的視覺表徵（OEWK）是否比簡單數值子序列有獨立的偵測價值？

兩條比較線**分開判定**，不得合併成同一結論：

- **A. Protocol-matched**：時間支持、查詢時點、參考資格、kNN 定義、投影、縫合與對齊都和 OEWK 相同，只換表徵。用來估計表徵本身的增量。
- **B. Native numeric**：數值方法用自己合理的固定契約（matrix-profile 式），不套用 ViT4TS 的窗口限制。用來比較實際偵測能力。

## 2. 資料

- E-READ DEV 半邊（`eread_split.csv`，hash-rank 分割）中的非 Yahoo 族群：NAB_Art 3、NAB_AdEx 3、NAB_AWS 9、NAB_Traffic 4、NAB_Tweets 5、MSL 14、SMAP 27，共 **65 條**。
- 依 CLP-1 已曝光的 `labeled` 欄位，其中 64 條有事件。
- 曝光狀態：這些序列的標籤已在 E-READ（PR #77）與 CLP-1（PR #81）使用過。
- HOLD 的 243 條完全不讀，連數值都不讀。Yahoo A1–A4 不在本輪範圍。
- 非 Yahoo 的事件數少（見 `pxd1` 計數），事件層級的結論在事前就聲明為**功效受限**。

## 3. Gate 0：公平性稽核（不讀標籤；結果見 `gate0/`）

### 3.1 OEWK 的實際契約（從 `mm_score.py` / `eread_score.py` 讀出）

1. **窗口**：W = 240、S = 60，n = ⌊(T−240)/60⌋+1。
2. **查詢單位**：每個 P 尺度 token 涵蓋 16 個時間點 × 16 個像素列，每窗 15×15 個；INC 另含 L/M 池化尺度。
3. **參考資格**：同一序列中 |i−j| > 3 的窗口，過去與未來都算（transductive）。
4. **距離**：對每個參考窗口取「該窗口內所有 225 個位置的最小 0.5(1−cos)」。
5. **kNN**：在合格窗口上取第 k = min(3, |V_i|) 小（`kthvalue`）。
6. **讀出**：雙線性 15→240，每欄取前 60 列平均（TOP25），窗口重疊處取平均（MEAN），最後經 upstream `align_anomaly_vector`。
7. **渲染**：upstream `standardization=True`，即整條序列 `scipy.detrend` 加全域 min-max，y 軸固定在 (0, 1)，所以影像保留了**全域振幅**。

### 3.2 Line A 的對齊方式

- **輸入**：與渲染器相同的標準化值。
- **子序列放置**：查詢與參考都放在同一套窗口內的位移網格 `offsets(m)` 上：

| m | 每窗位置 | 位移 | 對應 |
|---|---|---|---|
| 16 | 15 | 0, 16, …, 224 | 與 token 欄完全相同 |
| 60 | 13 | 0, 15, …, 180 | 步長 ≤ token 步長，完整覆蓋 |
| 240 | 1 | 0 | 整個窗口 |

- **規則**：參考資格、每參考窗口取最小值、第 3 小，都與 OEWK 相同。
- **投影**：在子序列中心之間做線性內插，邊緣夾住。m = 16 時，這與視覺的 15→240 雙線性內插**完全相同**（單元測試 max|Δ| = 1.1e-16）。之後是重疊平均縫合與 upstream 對齊。
- **距離**：RAW 用 ‖a−b‖/√m。ZN 先逐子序列 z-normalize，std < 1e-7 視為常數並設為 0 向量；這與 stumpy `STUMPY_STDDEV_THRESHOLD` 的常數慣例一致。

### 3.3 稽核結果（65 條，全部不讀標籤）

| 檢查 | 結果 |
|---|---|
| T1：用同一份投影、縫合程式碼，從 E-READ 存的 `FINAL\|OEWK\|P` float16 token 圖重建 FP 向量 | max\|Δ\| 3.9e-5，相對 2.5e-4（float16 量化），長度 65/65 相符 → 投影、縫合、對齊與視覺等價 |
| Line A 時間重疊 | 三個 m 的「查詢與任何合格參考的最小起點間距 − m」都 ≥ 0 → 沒有任何重疊或 trivial match |
| 最少合格參考窗口 | 8（NAB_Traffic）；各族群中位 n_win 24–261 |
| 向量長度與有限性 | 12 臂 × 65 條全部通過 |
| 匹配預算（每序列中位數，距離計算次數） | 視覺 P 尺度 7.1e8；A16 3.2e6；A60 2.4e6；A240 1.4e4；B16/B60/B240 約 5.2–5.6e7 |
| CPU 時間（65 條總和，單執行緒，ZN） | A：2.2 / 1.9 / 0.2 s；B：274（m=16，含 numba 編譯）/ 7.1 / 7.9 s |

### 3.4 為什麼不是「硬套 |i−j|>3 後稱為公平」

- 在 Line A，|i−j|>3 是 OEWK 本身的規則，視覺與數值**同時**受它約束。稽核也證明它對三個 m 都恰好排除所有時間重疊，所以它是匹配的排除，不是只懲罰數值方法的限制。
- Line B 完全拿掉這個限制：stride 1、全序列、只用 stumpy 預設的 ceil(m/4) 排除區。
- m = 240 在 Line A 就是窗口級 kNN。它的時間解析度只有窗口與縫合平均，事前就預期定位差；這是 m 的性質，不是不對等。

### 3.5 無法匹配、屬於表徵本身的差異（事前聲明，不算技術不對等）

1. 視覺 token 多一個值軸：每參考窗口在 225 個位置中取最小，含垂直位移；數值只有 15 / 13 / 1 個時間位置。
2. 最後一層 token 經過全窗口自注意力，帶有窗口脈絡。
3. INC 還有 L/M/P 三尺度融合與 TOP25 列讀出。

所以 Line A 的主要配對用 **FP（只用 P 尺度）對 A16**；INC 對 Line A 臂只是描述性比較。

### 3.6 已知風險：常數子序列（不讀標籤）

| 族群 | 完全常數的 16 點子序列比例 |
|---|---|
| SMAP | 44.9% |
| MSL | 25.1% |
| NAB_Art | 28.1% |
| NAB_AWS | 5.0% |
| 其他 | < 2% |

在 ZN 下，所有常數段都等同 0 向量。如果異常是「平移到另一個常數水準」，ZN 一定看不到。這是 z-normalization 的固有性質，會在 §6.3 以振幅分層檢驗，不視為技術不對等。

## 4. 臂

### 4.1 視覺（E-READ 封存分數，不重算）

- `INC = FINAL|OEWK|LMP|TOP25|MEAN`（現行 OEWK）
- `FP = FINAL|OEWK|P|TOP25|MEAN`
- `FIXED = FINAL|M0|LMP|TOP25|MEAN`

### 4.2 事前指定的數值臂（6 個設定 × 2 條線）

- Line A：`A{16,60,240}_{RAW,ZN}`，定義見 §3.2。
- Line B：`B{16,60,240}_{RAW,ZN}`，matrix-profile 式 k = 1 最近鄰距離：
  - 對象：全序列 stride-1 子序列，transductive；
  - 輸入：逐序列 MinMax，與既有 TSB-AD 基線相同；
  - 距離：ZN 用 `stumpy.stump`，RAW 用 `stumpy.aamp`；
  - 排除區：ceil(m/4)；
  - 投影：TSB-AD `MatrixProfile` 的置中規則。

### 4.3 既有合法對照（描述性，不參與判定）

- `RAW_APk3_ovl`：PPM TELCO `telco_confirm.py@2cfeeb6` 的 `raw_arm(kind=None)`，邏輯不改，移植到 torch-CPU。
  - 它用 16/32/48 三尺度調和融合。
  - **k 聚合是前 3 小的平均**（TELCO `kagg`），不是 Paper-11 OEWK 的第 3 小。
- `MP`：TSB-AD MatrixProfile，m = 主週期，z-norm，k = 1。
- `DIFF`、`SubPCA`、`POLY`、`CHRONOS`：既有基線檔。

## 5. 指標與統計

### 5.1 指標

1. **主要指標 VUS-PR**：沿用封存公式，`generate_curve(lab, s, win, 'opt', 250)[7]`，win = `find_length_rank(value, 1)`。
2. **Point AP**。
3. **事件層級**：
   - AP8：標籤擴張 ±8 點後的 AP；
   - EVT：逐事件 AUC 的序列平均。逐事件 AUC = P(正常點分數 < 事件內最大分數)，平手算 0.5；正常點指 ±8 擴張後的非事件點。
4. **定位**：LOCERR_e。在 [s−240, e+240] 內取最大分數的位置，它到事件的距離；落在事件內則為 0。
5. **成本**：每臂 CPU 秒數與距離計算次數。

視覺成本只能引用 E-READ 的 `wall_s` 1752.6 s。那是 GB10 上 24,057 窗、含多層 hook 的總時間，只算上界參考。

### 5.2 匯總與信賴區間

- **匯總**：7 個 benchmark 等權，取各 benchmark 內逐序列配對差的平均。
- **CI**：benchmark 內分層 bootstrap，B = 10,000，seed 9201；不在任何保留種子清單內。

### 5.3 主要對比與多重性

- Line A：`FP − A16_RAW`、`FP − A16_ZN`，Bonferroni 2，雙尾 97.5% CI。
- Line B：`INC − B{m}_{z}` 六個，Bonferroni 6，雙尾 99.17% CI。
- 另報 Holm 調整後的 bootstrap p 值，僅供參考。

### 5.4 單一對比分類

δ = 0.02 VUS-PR。這沿用專案 E-CONFIRM S2 的 ±0.02 實質等價帶。

| 條件（以 vision − numeric 的調整後 CI） | 分類 |
|---|---|
| UB < δ | `NUMERIC_NONINFERIOR` |
| LB > 0，且不屬上一列 | `VISION_SUPERIOR` |
| 其他 | `INCONCLUSIVE` |

### 5.5 各線判定

- **LINE_A**：
  - 兩個對比都是 `VISION_SUPERIOR` → `VISION_INCREMENT`；
  - 否則，至少一個 `NUMERIC_NONINFERIOR` → `NUMERIC_NONINFERIOR`；
  - 否則 → `INCONCLUSIVE`。
- **LINE_B**：
  - 六個都是 `VISION_SUPERIOR` → `VISION_SUPERIOR`；
  - 否則，至少一個 `NUMERIC_NONINFERIOR` → `NUMERIC_NONINFERIOR`；
  - 否則 → `INCONCLUSIVE`。

### 5.6 最終判定（唯一一個，依序套用）

1. 任一技術條件（§7）成立 → `TECHNICAL_COMPARISON_BLOCKED`。
2. LINE_A = `VISION_INCREMENT` 且 LINE_B = `VISION_SUPERIOR` → `VISION_SCOPED_VALUE_SUPPORTED`。範圍僅限本 DEV 非 Yahoo 族群。
3. LINE_B = `NUMERIC_NONINFERIOR` 且 LINE_A ≠ `VISION_INCREMENT` → `NUMERIC_NONINFERIOR_SUPPORTED`。
4. 其他，包括兩線方向相反 → `INCONCLUSIVE`。

兩線的子判定會分開列出，不合併解讀。

## 6. 描述性分析（事前指定，不參與判定）

1. **全對比表**：所有指標下的 INC−各數值臂、FP−Line A 臂、INC−既有基線、MP−Line B 臂、ZN−RAW，95% CI。
2. **穩定性**：
   - 逐 benchmark 估計與 95% CI；
   - leave-one-benchmark-out；
   - 以 benchmark 為群集的 bootstrap（7 群，處理同來源相關序列造成的 CI 過度樂觀）；
   - NAB 與 NASA 分開等權；
   - 逐序列合併平均；
   - δ = 0.01 / 0.03 敏感度。
3. **機制分層**（事件層級 EVT-AUC_e，以序列為群集 bootstrap）：
   - 長度：≤16、17–60、61–240、>240 點；
   - 振幅：事件內 max |x − med(ctx)| / (1.4826·MAD(ctx))，ctx 為事件前後各 240 點中的非標籤點；≥ 3 為 AMP，否則為 SHAPE，ctx 不足 10 點為 NA；
   - 每層報 INC − 各臂，以及 ZN − RAW（檢驗 z-normalization 是否抹除振幅異常）。
4. **隱藏退步旗標**：某層事件數 ≥ 10、|Δ| ≥ 0.05，且 95% CI 排除 0，方向又與該對比總體 VUS 方向相反。
5. **m 對定位的影響**：各臂 LOCERR 中位數與落入事件內的比例，並依長度分層。
6. **事後最佳數值臂**：在同一批 DEV 上選出，標示 `POST_HOC_SELECTION_BIAS`，不能當作確認。

## 7. 停止規則

1. **技術停止**（`TECH_STOP`，exit 7；寫入結果，判定 `TECHNICAL_COMPARISON_BLOCKED`）：
   - INC / FP / FIXED 對 E-READ DEV CSV，或 DIFF / CHRONOS 對 CLP-1 DEV CSV，evaluator parity > 1e-9；
   - 任一數值向量非有限或長度錯；
   - Line A 出現重疊；
   - 任一序列分數缺失（不得丟掉序列繼續）。
2. **單次執行**：`qb_run.sh` 建立 claim 檔，不得重跑。結果無法判斷就直接提交 `INCONCLUSIVE`，不追加實驗、不調 m、k 或 δ。
3. **事後修正**：只能以 Amendment 形式揭露，且不得改變已封存的判定規則。

## 8. 執行

在 kuo 上執行 `bash code/qb_run.sh`，依序跑 score → metrics → stats。輸出在 `~/qb_20261121/run1/`。

## 9. 封存檔案

`code/`：
- `qb_common.py`、`qb_score.py`、`qb_metrics.py`、`qb_stats.py`、`qb_gate0.py`、`qb_run.sh`
- `p11_common.py`（PAPER11-C 原檔）
- `eread_split.csv`、`p11_series_manifest.csv`
- `clp1_per_series_arm_DEV.csv`（parity 參考）
- 本協定的副本

`gate0/`：
- `qb_gate0.json`
- `qb_gate0_per_series.csv`
- `qb_gate0_constant_subseq.csv`
