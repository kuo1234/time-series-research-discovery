# I100 R6-B｜Normalization-induced Calibration Shift：執行契約

Issue #100。起點 main `3d2465b5a29fb2c9bcb9ffd7695a2b8e8cece188`。本文件在計算任何以標籤定義的目標（背景 q99、FAR、recall）之前提交。性質：**已曝光 DEV 上的探索性識別研究**，0 新 CLIP encode、0 GPU 模型實驗、0 訓練；不讀任何 CONFIRM seed（#94 `202612020001–10` 維持封存）。

## 1. 資料與完整性

| 代號 | 來源（唯讀） | 內容 | 用途 |
|---|---|---|---|
| SA | #96 Stage A，`kuo:~/i96_r1/stageA`（main `3d2465b` 程式 `stageA_run.py`） | DEV 30 base × 53 條件（N0/N1/BEN_LVL/BEN_AMP、W×4、S×9 = {SPIKE4_a5, BUMP64_a3, SHIFT128_a3}×{SAME, NEAR, FAR}、WS×36）× 10 臂，OWN 正規化 | 主要：機制描述、代理識別、門檻 pilot |
| DV | #95 phase 2，`kuo:~/i94_resume_547f3e9.vZVC7Q/{vit_dev_baselines,vit_dev_candidates,numeric_core}`（PR #95 固定 `7affc7d`） | 同一 30 base × 28 條件（強事件 BUMP64_a3／SHIFT128_a3 × SAME／NEAR）；OWN、D1_SAFE、TRIM、RS_SOFT、ASINH_a0.5、FIX0（僅 WS）× M0/OEWK；數值臂 | 歸因：不同全域映射／不經畫布的數值 scorer 下，背景尾端位移是否仍存在 |
| P1 | #97 P1，`kuo:~/i96_r1/p1/scoring_final` | 6 base × 24 條件 × 8 臂（base 為 DEV 子集） | 只作 smoke：重現 E2 `insample_far.csv` |
| REAL | #95 phase 1 封存（`i94_scores_meta.tar.gz`，PR #95 `7affc7d`） | 42 條 Yahoo/NAB 半合成（BASE＋注入）與自然序列 OWN/D1 分數 | 次要診斷，視原始序列能否在 kuo 以封存程式重建 |

- SA 與 DV 使用**同一組 30 個 DEV base**，不視為獨立資料；所有切分都以 base 為群組。P1 的 6 base 是其子集。
- 已核對（只讀 meta 與分數雜湊，未讀任何分數值）：三組 run manifest 的 90 個 per-base NPZ SHA-256 全數一致；以 main `vendor_i94/i94_fixture.py`（sha256 `32634634…`）重建 1,590 組 (base, 條件) 原始序列，標籤逐字相同，κ 與 meta 差 < 1e-9。
- 評估器：main `vendor_i94/i94_eval.py`（sha256 `62690409…`）原樣匯入，不修改。告警為嚴格 `>`；`far_point` 的負樣本 = 所有事件 ±8 以外的點（bg8）；`far_point_halo` = 所有事件 ±240 以外（bg240）。分數陣列一律不改，AP/VUS 因而逐值不變；本研究不另算任何轉換後分數的 AP。

## 2. 臂

- SA 主 anchor：`BASE_LMP`（OWN／OEWK，完整 LMP）。次 anchor：`M0_LMP`（OWN／M0 FIXED，LMP）。融合控制：`ZFUSE`（`BASE_LMP` 與 `TILE_P` 的逐序列 robust_z 等權）。`BASE_P`、`TILE_P` 只在機制描述中列出。
- DV：OEWK 下的 OWN、D1_SAFE、TRIM、RS_SOFT、ASINH_a0.5、FIX0；數值 `knn_ens`、`num_ens`、`knn1_m4`、`diff1`。只用於 A 段歸因。

## 3. A 段：機制診斷（固定 scorer）

對每個 (base, 條件, 臂)：背景分數的 q50、q95、q99、IQR，bg8 與 bg240 兩種遮罩；在同臂 LOBO τ0 下的 bg8／bg240 實測 FAR。

- **同遮罩配對**：S/WS 的背景與同 base N0 在**完全相同的點位集合**上比較（Δq99、Δq50、Δ(q99−q50)），分開整體位移與尾端形狀改變。bg240 可用點數 < 100 時該條件 abstain。
- **WS−W、S−N0、WS−S** 配對；依強事件類型、位置、generator 分層。
- **halo 分解**：far_point − far_point_halo，以及 bg8 告警中位於事件 ±240 內的比例。
- **歸因（DV）**：同一組條件下比較各映射與數值 scorer 的 Δq99(bg240)。OWN 有、而 RS_SOFT／FIX0／數值 scorer 沒有的位移，記為「與畫布映射相符」；FIX0 同時改變 detrend、映射與記憶，不能單獨因果歸因。無充分反事實時不宣稱正規化是唯一成因。

## 4. B 段：label-free 代理與可識別性

**代理（只用測試序列自己的原始 x，不用標籤、N0 或事件位置）**，預先命名：

- `c1 = ratio_q` = ptp(detrend x) / (q99.5 − q0.5)(detrend x)（#94 定義；**主代理**）。
- `c2` = ptp(detrend x) / (1.4826·MAD(detrend x))。
- `c3` = ptp(detrend x) / median_w ptp(detrend x[w])，w 為 240 點、步長 60 的視窗（全域／局部尺度比）。
- 診斷用、不可部署：oracle κ（meta，需同 base N0）。

近常數保護：分母 ≤ 1e-12 × ptp 時代理記為 NaN，由 fallback 處理。

**目標**（只作診斷或合法的 intervention-aware 訓練目標）：y = (q99(bg8 分數) − τ0) / s，s = 訓練 fold 正常分數合併後的 IQR。bg240 版本為敏感度分析。

**報告**：各代理與 y 的 Spearman（整體、強事件類型內、base 內）；held-out 預測誤差（MAE，單位 s），對照訓練 fold 的常數預測。

**切分**：
1. 外層 LOBO（30 fold，同 base 全部條件留出）。
2. 留出 base × 強事件類型：測試 base b 的類型 t，訓練只用其他 base 且排除類型 t（3×30）。
3. 留出 generator（3 fold）。

所有分箱、縮減、fallback 都只在訓練 fold 內決定。

**support**：N-only 契約下，訓練正常序列（N0/N1）的 c1 範圍與測試 S/WS 的 c1 比較，報外插比例。外插比例 > 50% 判 N-only `NOT_IDENTIFIED (support)`，不外插擬合。

**預先聲明的判定（主臂 BASE_LMP、主代理 c1）**：
- `IDENTIFIED`：LOBO 在 S/WS 上的 MAE ≤ 0.7 × 常數 MAE，**且**留出強事件類型時三種類型各自 ≤ 0.85 × 常數 MAE。
- `TYPE_SPECIFIC`：只滿足前半。
- `NOT_IDENTIFIED`：兩者都不滿足。

c2、c3 只列報，不以結果挑代理。

## 5. C 段：threshold-only pilot

只有 B 段 c1 為 `IDENTIFIED` 或 `TYPE_SPECIFIC` 才跑 τ(c) 臂（4、5）。控制 1、2、3、6 不依賴 c，一律評估，作為可重用的操作點基線。每序列單一 τ；分數不變。

1. `T0`：pooled LOBO τ（其他 29 base 的 N0/N1 點，與既有 evaluator 相同）。
2. `TQ`：訓練 base 的 N0/N1 **逐序列** q(1−α) 取 base 等權平均（與 pooled points 是不同 estimand）。
3. `TMAD`：τ = median(s_x) + k·MAD(s_x)，s_x 為測試序列自己的分數；k 在訓練 N0/N1 上使合併 FAR = α，每 fold 固定。高異常占比與污染問題照實報告。
4. `TC_IA`（intervention-aware）：τ = T0 + s·ĝ(c1)。ĝ 是訓練 base 全部條件上的分箱平均：依訓練 c1 的 6 個分位數箱，以 (n·ȳ_bin + λ·ȳ)/(n + λ) 縮減，λ = 5；超出訓練範圍時夾到邊界箱並標記。監督來源是訓練 base 的已知合成注入區外背景，**不是 normal-only，也不是 zero-shot**。
5. `TC_N`（N-only）：同 4，但只用訓練 base 的 N0/N1。測試 c1 超出訓練正常範圍時回退 T0，計入 fallback 率。
6. `ORACLE`：同序列 bg8 點的 q(1−α)，即 E2 的 matched-FAR。不可部署，只作上限。

敏感度：`TC_IA` 以 log c1 單變量線性取代分箱，只列報、不選擇。

## 6. D 段：評估

- α = 1% 為主，2% 為敏感度。
- **主要**：逐序列 bg8 FAR 的 |FAR−α|、signed FAR−α、p90 |FAR−α|、達標比例（|FAR−α| ≤ 0.5α），依 N（N0/N1）、BEN、W、S、WS 分組；macro 為每 base 平均後再跨 base 平均。另報 pooled point FAR。
- **同報**：false episodes／千點、W/WS weak recall 與 coverage、S/WS strong coverage、joint recall（±8 命中不保證獨立定位）、bg240 FAR、fallback／外插率。
- **配對**：以 base 為單位，對 T0、TQ、TMAD 取差；2,000 次 base bootstrap（seed `202612300001`），並列正負 base 數。區間以已擬合門檻為條件。
- **成功的寫法**（只決定措辭，不決定是否報告）：TC_IA 的 S/WS 平均 |FAR−α| 須低於 T0、TQ、TMAD（區間排除 0），N/BEN/W 的 |FAR−α| 惡化不超過 0.25 個百分點，且 WS weak recall 與 ORACLE 的距離小於 T0 與 ORACLE 的距離。否則依失敗型態標 `NOT_IDENTIFIED`、`SUPPORT_LIMITED` 或 `HEURISTIC_SUFFICIENT`（簡單控制已足夠）。
- 6 base 的 P1 與 30 base 的 DEV 都是探索性；沒有未曝光來源，不稱 confirmation。

## 7. 偏離紀錄

任何偏離本文件的步驟，追加記錄在 `DEVIATIONS.md`，附時間與理由，不改寫本文件。
