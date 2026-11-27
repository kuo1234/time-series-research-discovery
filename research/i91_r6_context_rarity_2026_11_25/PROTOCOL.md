# Issue #91 R6 — 管線情境下的正常分數分布診斷（§7.1 重現 + §7.3 第 1 步）

**狀態：PROTOCOL_SEALED_BEFORE_NEW_STATISTICS**（本檔在任何新統計量計算之前提交；結果另以後續 commit 追加，不修改本檔）

- 依據：[Issue #91](https://github.com/kuo1234/time-series-research-discovery/issues/91) §7.1、§7.2、§7.3 第 1 步。
- 授權：Owner 於 2026-11-25 在對話中選定「R6 低成本診斷」，交付方式為「從 main 開新分支＋新 Draft PR」。**不是** Round 6，不修改 #87/#89/#90、main 或任何 sealed artifact。
- 範圍外：§7.3 第 2 步以後的工作，包括擬合 pooled/phase/coverage/joint 條件模型、替換 τ(c)、conditional rank transform、任何 AP/VUS 排序評估。
- 成本：本機 CPU、0 encode、0 GPU。**不讀任何含事件的分數檔，也不讀任何 label 或事件區間。**

## 0. 已知的先前讀取（揭露）

1. §7.1 的數字由 Claude 在 Round 5 勘誤後的工作階段算出，並口頭回報（prior session cell 76）。那次的程式碼已逐字保存為本目錄的 `prior_cell76_replay.py`（只加了載入用的前置碼），本研究在 Part A 原樣重播。
2. 本研究讀的 66 條正常序列全部已曝光：Round 5 用它們擬合 rank table 與 τ_E，也拿來估 FAR。本研究**只做描述**，不產生任何確認性結論。
3. 撰寫本協議前只檢查過資料結構（shape、key、角色計數、sha256），沒有計算任何新的分布統計量。

## 1. 凍結輸入

來源：PR #90 分支 HEAD `ddcb0b86bdf66a4333fb833f1aa230ea57d80c20`，目錄 `research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/`。

| 檔案 | sha256 |
|---|---|
| `round5_scale_view_plugin.py`（runner） | `0955f428c96ff4175cfdc5eb9f66a0b41a8352ffac4efa1c41ccb8600a10a7da` |
| `rank_calibration_tables.npz` | `36aa8641ad46946b792cbc8ca0a22667a46a53d0010689b08536293f7811c8d6` |
| `series_manifest.json` | `8973e93c9442364fe34ec264213269c759f3457efb7b58d05a11752bbcbaafe5` |
| `timestamp_mapping_manifest.json` | `df4eed4ac788473dac9c124177ca21629ce2a4036525bb233d25aec7709d2859` |
| `raw_scores/*_normal.npz` 共 66 個，依檔名排序後串接 | `58c7780f536072c72162858be0c1040d4b368d694e4ea84852ca60cc7175d84c` |

各檔的 sha256 由腳本寫入結果的 `INPUT_MANIFEST.csv`。

**正常序列（統計單位 = base seed = 一條序列）：**

| split | role / condition | seeds | n |
|---|---|---|---|
| FIT | `rank_fit` / normal | 202612052001–2018 | 18 |
| HO-G | `gate_calibration` / normal | 202612053001–3018 | 18 |
| HO-T | `test` / **normal only** | 202612054001–4030 | 30 |

三個 split 是獨立的 base seed。生成器依 seed 序號輪替（near_resonant_ar2 / two_frequency_chirp / regime_switch_oscillator），每個 split 內三種各佔 1/3。生成器身分只用於診斷分層，不作為任何情境特徵。

**分數 channel（runner 定義，不改動）：**

- **pre-stitch**：`point_scores[v, j, s]`，其中 v = view 0–8（起點 60v），j = 視窗內欄位 0–239，s ∈ {P, M, L, LMP}（LMP = 該 view 的原始 LMP 融合分數）。
- **post-stitch**：`LMP_RAW(t) = stitch_vectors(point_scores[:, :, 3])`，也就是覆蓋 t 的各 view 的 LMP 平均，t = 0–719。P/M/L 的 stitched 版本只作補充。

## 2. 情境（皆為管線已知幾何，§7.2 第一類）

| 代號 | 層級 | 定義 | 水準 |
|---|---|---|---|
| PH | pre | local patch phase = j mod 16 | 16 |
| PC | pre | P-patch 欄 = j // 16 | 15 |
| WE | pre | 視窗邊緣距離帶 = min(j, 239−j) 落在 [0,16)、[16,60)、[60,120) | 3 |
| VS | pre | view slot = v mod 4 | 4 |
| CV | post | 覆蓋數 m(t) = 覆蓋 t 的 view 數 | 1–4 |
| CS | post | 4-view 區（t∈[180,540)）的 phase coset = t mod 4 | 4 |

**已知共線（結果中以表格逐一驗證）：** j = 16·PC + PH，所以 PH 與 PC 在單一 view 內是完整析因。WE 由 (PC, PH) 唯一決定。CV 是序列邊緣距離的分段函數：m=1 ⇔ t<60 或 t≥660，而這些點同時是 view 0 的 j<60 或 view 8 的 j≥180，也就是視窗邊緣欄位。CS 由 60 ≡ 12 (mod 16) 推得：4 個 view 的 local phase 構成 coset {r, r+4, r+8, r+12}。

## 3. Part A — §7.1 原數字重現與定義補齊

A1. 原樣重播 `prior_cell76_replay.py`，以 4 位小數比對 §7.1 原數字。不相符即標 `REPLAY_MISMATCH`，並追查原因。

A2. 把原數字的定義寫成表：分數 channel、分層單位、split、n、IQR 定義（pooled 16 phase 的 Q75−Q25，numpy 預設線性插值）、KS 參照集。已知兩個問題要一併記錄：

- 原 KS 是各 phase 對「含自身」的 pooled 分布做比較，所以偏小。
- 原覆蓋數 q99 取自 **HO-T 的正常序列**而非校準 split，把所有 seed、所有時間點合併計算，沒有不確定性估計。

A3. 補不確定性：用 series cluster bootstrap 為原兩個統計量算 95% CI，即 P 尺度的 (max−min) q99 across phases / IQR，以及覆蓋數 m=1 與 m=4 的 q99。另外以 leave-one-phase-out 參照重算 KS，並在三個 split 分別重算一次。

## 4. Part B — §7.3 第 1 步：同序列內條件分布描述

### B1. 指標

1. **held-out 尾端超越率 e(c)**：門檻 θ_s 是 FIT split 在 scale s 上全部 pre-stitch 值（所有 v、j）的 pooled q99；post-stitch 的 θ 則取 FIT 的 LMP_RAW 全部 t 的 q99。e(c) = HO 集合在情境水準 c 內超過 θ 的比例。HO 為 HO-G ∪ HO-T，兩個 split 也分開報。名目值是 1%。
2. **序列內超越率 w(c)**：每條序列以自己全部 pre-stitch 值（或全部 t）的 q95 為門檻，w_i(c) = 該序列在 c 內超過門檻的比例，再對序列平均。名目值是 5%。這個指標去除了序列間的尺度差異，直接回答「同序列內」的問題。
3. **分位數**：各水準的 q50、q99，以 pooled IQR 為單位。
4. **異質性摘要**：Het(c-family) = 各水準 e(c) 的變異係數（SD/mean），另附 max/min 比。

### B2. 對照

- **PH 的同基數對照（絕對相位）**：AP = t mod 16，t = 60v + j，在同樣的 pre-stitch 觀測上計算。單一 view 內 AP 只是 PH 的平移重標，跨 view 時兩者不同，因為 60v mod 16 ∈ {0, 12, 8, 4}。若效應來自 patch 網格，PH 的異質性應明顯大於 AP；若來自資料內容的週期性，兩者應相近。
- **CV 的三方拆解**：
  - (a) 平均效應：在 4-view 內部區 t∈[180,540)，對 4 個覆蓋 view 的所有 k-子集（k = 1..4，共 C(4,k) 個）取 LMP 平均，得 k-view 偽覆蓋分數。
  - (b) 視窗邊緣位置：內部區單 view 值（k=1）分成 j∈[0,60)∪[180,240) 與 j∈[60,180) 兩組。
  - (c) 序列邊緣：m=1 區的值，與 (b) 中欄位範圍相同的內部單 view 值比較。
  - 判讀：若 m=1 對 m=4 的差異 ≈ k=1 對 k=4 的差異，且 (c) 的比值 CI 含 1，就判為平均效應即可解釋。

### B3. 不確定性

統計單位是序列（base seed）。採 series cluster bootstrap：每個 split 內有放回地重抽序列，B = 2000，RNG seed 202611250001。不報 p 值：相鄰點與重疊 view 之間高度相關，點層級檢定不成立。

### B4. 預先寫定的判讀標籤（描述性，不作為確認）

**PH（每個 scale 分開判）：**

- `PH_PIPELINE_TAIL_SHIFT`：同時滿足下列三項。
  1. PH 的 Het（HO 合併）bootstrap 95% CI 下界高於 AP 對照 Het 的點估計。
  2. HO-G 與 HO-T 兩個 split 的 16-phase e(c) 輪廓 Spearman ρ ≥ 0.5。
  3. max/min ≥ 1.5。
- `PH_NOT_DISTINGUISHABLE`：其他情況。

**CV（LMP_RAW）：**

- `CV_AVERAGING_EXPLAINED`：同時滿足下列兩項。
  1. e(m=1)/e(m=4) 的 CI 與 e(k=1)/e(k=4) 的 CI 重疊。
  2. (c) 的序列邊緣比值 95% CI 含 1。
- `CV_EDGE_BEYOND_AVERAGING`：(c) 的比值 CI 不含 1。
- `CV_UNRESOLVED`：其他情況。

**R6 第 1 步總判：**

- `R6_STEP1_SIGNAL_PRESENT`：至少一個情境族得到 `PH_PIPELINE_TAIL_SHIFT` 或 `CV_EDGE_BEYOND_AVERAGING`。這只代表第 2 步值得由 Owner 考慮。
- `R6_STEP1_SIGNAL_WEAK`：其他情況。

不論總判為何，都**不能**據此推論 AP/VUS 會改善。正常分布偏移 ≠ 有用的排序訊號（Issue #91 §7.3 第 5 點）；Round 5 的 LMP_CAL−LMP_RAW = −0.0585 是反例。

## 5. 產出

結果放在本目錄 `result/`：`R6_STEP1_RESULT.md`（zh-TW）、`r6_step1_diag.py`、`INPUT_MANIFEST.csv`、`partA_replay.json`、`stratum_tables.csv`、`het_summary.csv`、`collinearity.csv`、`coverage_decomposition.csv`、圖檔。若腳本在協議封存後才定稿，結果檔要記錄腳本 sha256，並揭露開發期間的試跑。
