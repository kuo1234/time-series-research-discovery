# #98 R2｜P1 有限 adapter pilot 勘誤（P2 erratum）

**保留原結果；本勘誤僅補充**。`ADAPTER_PILOT_RESULTS.md`、`PILOT_PROTOCOL.md`、原 CSV／分數／程式一律不改；本檔與 `code/`、`results/` 為新增檔。所有數字由 `results/*.csv` 產生（`code/build_report.py`）。
**未重跑**：encode、訓練、adapter 打分、`i94_eval` 的 AP／VUS（BURST 分析直接讀 P1 的 `eval_rows.csv.gz`）、新的 held-out 資料、ZC5／RK(LMP+AD) 融合的 FAR；全程 CPU、0 GPU。門檻類指標（FAR、false episodes、事件召回、coverage）以自寫程式重算並先與 P1 對帳（§4）。

## 0. 摘要

1. Guide 由 **OWN canvas** 算出，對 min-max 仿射映射不變；與 raw-x guide 的差只來自去趨勢線與 240 點窗邊 padding，所以它**不是壓縮版，也不是獨立的 raw 分支**（§1）。
2. `AD-NUMONLY` 不是純數值對照：含每序列固定的 CLIP 中位 token 錨點、隨機初始化、參數量不同（§2）。
3. BURST 的 C3（guide 貢獻）下界對 bootstrap 次數／RNG 敏感：4,000 次 -0.0041～+0.0020、40,000 次 -0.0015～-0.0004；**不穩健**（§3）。
4. 名目 LOBO 1% 門檻在 E1 的實測 FAR 偏離名目值；改用各 base 自己 N0/N1 的 oracle 門檻後各臂 weak recall 上升（adapter 尤其明顯），但 adapter 在 WS／benign 序列的事件外 FAR 遠高於 BASE_LMP（§4，僅診斷、非可部署）。
5. PR／README 措辭見 §5。

## 1. Guide 的來源與不變性（項目 1）

程式事實（`guides.py`、`score_pilot.py`）：`z = pl.Own()(x)`（scipy 線性去趨勢，再以**整條序列** min-max）；每個 view 取 `z[s:s+240]`，窗內以 edge padding 做卷積；尺度常數取自**整條序列**——STFT／MORLET 為零 DC 增益核，能量除以整序列能量中位數再 `log1p`；RAWD 為 `(z−med)/MAD` 與 `diff/MAD`。因此 min-max 的仿射映射（`a·y+b`, a>0）被抵消；`z` 與 raw `x` 的 guide 只差 (i) 去趨勢線、(ii) 窗邊 padding（與 CLIP 看到的 window 相同，即**同一視野**）。

數值檢查（20 條合成序列，**非** E1／E2 實際序列；`results/guide_invariance.csv`、`guide_edge_padding.csv`）：

| guide | `G(z)` vs `G(a·y+b)` 最大絕對差 | `G(z)` vs `G(x raw)` 相對 RMS（斜率 0／1 sd／3 sd） | 窗邊 16 點相對差 | 距邊 16–48 點 | 中央 144 點 |
|---|---|---|---|---|---|
| RAWD | 1.2e-07（float32 捨入） | 0.532／0.394／0.756 | 0.0152 | 0.0000 | 0.0000 |
| STFT | 1.2e-07（float32 捨入） | 0.053／0.041／0.102 | 0.1472 | 0.0001 | 0.0000 |
| MORLET | 1.2e-07（float32 捨入） | 0.018／0.014／0.035 | 0.1236 | 0.0064 | 0.0000 |

解讀：guide 對 min-max 尺度不變（差在 float32 捨入）；與 raw-x guide 的差來自去趨勢線（RAWD 因 `med`／`MAD` 與趨勢耦合，差最大），窗邊 padding 只影響窗緣（表右三欄：STFT 在距邊 16–48 點處已降到 0.0001、MORLET 仍有 0.0064，與 MORLET 核較長一致）。所以「OWN guide」並非「尺度被壓縮的 guide」，但也不提供 CLIP 看不到的 raw 資訊。**以上為程式閱讀＋合成數值檢查，未在真實 E1／E2 序列上逐筆驗證。**

## 2. `AD-NUMONLY` 不是純數值對照（項目 2）

程式事實（`train.py::run_series`、`score_pilot.py`）：`x' = median_views(median_tokens(x_CLIP)) + Δ(0, g)`，其中錨點是**每序列一個常數 CLIP token**（先對 21 views、再對 token 取中位數）；Δ 只看 guide。錨點不含位置資訊，但它決定 `x'` 的 cosine 幾何（OEWK 的距離是 `x'` 之間的 cosine）。另外 NUMONLY 為隨機初始化（其他臂 `D` 零初始化，起點＝原 token），容量也不同：

| 臂 | 參數量（解析式＝ledger） | 每序列前向 FLOPs（ledger） |
|---|---|---|
| AD-MOR/AD-STFT/AD-NONE | 255,233（255,233） | 2.40 G |
| AD-RAWD | 251,073（251,073） | 2.36 G |
| AD-NUMONLY | 140,545（140,545） | 1.32 G |

故 NUMONLY 應稱為「**含常數 CLIP 錨點的 guide-only 解碼器**」，不是 capacity-matched 的 numeric-only 對照；P1 結果報告 §6 以它得出的「沒有 CLIP token 時 guide 解碼器不可用」只對這個特定設定成立。

## 3. BURST 敏感度（項目 3；E2-BURST、VUS-PR、n=12 base，讀 `eval_rows.csv.gz`）

**3.1 bootstrap 次數／RNG**（配對 percentile、單位 base、seed 先平均；每格 5 個 RNG seed 的下界範圍）：

| 對比 | 點估計 | 4,000 次下界 | 40,000 次下界 | 2,000,000 次下界 | P1 種子（4k／40k） | t 區間 | 精確 sign-flip p |
|---|---|---|---|---|---|---|---|
| C3 AD-MOR - AD-NONE | +0.0748 | -0.0041～+0.0020 | -0.0015～-0.0004 | -0.0007 | +0.0018／-0.0010 | [-0.0193, +0.1688] | 0.1050 |
| h1 AD-MOR - RK(LMP+GO_STFT) | -0.0207 | -0.1409～-0.1339 | -0.1413～-0.1381 | -0.1392 | -0.1412／-0.1401 | [-0.1510, +0.1095] | 0.7305 |
| C1 AD-MOR - BASE_LMP | +0.0910 | +0.0106～+0.0118 | +0.0116～+0.0127 | +0.0125 | +0.0136／+0.0126 | [-0.0120, +0.1940] | 0.0732 |
| C5 AD-MOR - AD-MOR[gshift] | +0.1327 | +0.0533～+0.0550 | +0.0541～+0.0547 | +0.0543 | +0.0543／+0.0542 | [+0.0237, +0.2416] | 0.0024 |

P1 種子重現 P1 報的 C3 下界（4k +0.0018、40k -0.0010）。C3 的 12 個 base 中 9 個為正；Wilcoxon p=0.0522。

**3.2 每個訓練 seed 單獨**（12 base；CI 取 5 個 RNG × 40,000 次的最寬界）；最後一列為 base×seed 叢集 bootstrap（同時重抽 base 與 3 個 seed）：

| 對比 | seed 0 | seed 1 | seed 2 | base＋seed 叢集 bootstrap |
|---|---|---|---|---|
| C3 AD-MOR - AD-NONE | +0.1505 [+0.0371, +0.2917] | +0.0392 [-0.0837, +0.1622] | +0.0345 [-0.0067, +0.0821] | +0.0748 [-0.0246, +0.1962] |
| h1 AD-MOR - RK(LMP+GO_STFT) | +0.0053 [-0.1290, +0.1198] | -0.0647 [-0.2117, +0.0696] | -0.0028 [-0.0987, +0.0773] | -0.0207 [-0.1514, +0.0881] |
| C1 AD-MOR - BASE_LMP | +0.1170 [+0.0163, +0.2449] | +0.0470 [-0.0476, +0.1523] | +0.1089 [+0.0387, +0.1938] | +0.0910 [-0.0000, +0.1963] |

**3.3 leave-one-base-out**（下界取 5 個 RNG × 40,000 次的範圍）：

| 對比 | 影響最大的 base（單 base 差值） | 去掉後均值 | 去掉後下界 | 去一個 base 後（5 RNG 中）下界曾>0 的次數 |
|---|---|---|---|---|
| C3 | 0009（+0.4126） | +0.0440 | -0.0173～-0.0165 | 2／12 |
| h1 | 0002（-0.4426） | +0.0176 | -0.0831～-0.0822 | 0／12 |

C3 逐 base 差值最大的兩個 base：0009（+0.4126）、0008（+0.2443），最負為 0004（-0.1686）；h1 最負為 0002（-0.4426）與 0004（-0.3731）。

**結論**：BURST 的 C3 下界在 0 附近且隨 B／RNG 變號，精確 sign-flip p=0.105，t 區間含 0；三個 seed 中只有 seed 0 的 CI 排除 0；效應主要來自 1–2 個 base（去掉影響最大的 base 後均值降至 +0.0440、下界仍為負；反過來只有去掉最負的 base 才使下界轉正）。**「guide 優於 CLIP-only」在 BURST 不穩健**。對 STFT 簡單融合（h1）的 CI 很寬、各 seed 符號不一，**未顯示 adapter 優於簡單融合**。相對地，C5（對齊 vs 錯位 guide）在各 RNG 下界皆 > 0（+0.0533～+0.0547），sign-flip p=0.0024：該 checkpoint 確實使用了對齊的 guide，但這不等於 guide 帶來了超過 CLIP-only 的增量。

## 4. 實測 FAR 與 matched-FAR（項目 4；E1 為 6 base、E2 為 12 base）

**對帳**：自寫的 τ 校準（pool 同 set 其餘 base 的 N0/N1、依 arm／readout／seed 分開、排序後取 `srt[floor(0.01·n)]`、嚴格 `>`）、事件命中、coverage、事件外 point FAR、false episodes（gap≤8）與 P1 `eval_rows.csv.gz` 逐列比對：10,488 列，`far_point@0.01`、`fa_ep_per_1k@0.01`、`tau@0.01`、`recall_weak`、`cover_weak`、`cover_strong` 最大絕對差：BASE_LMP 0.0e+00、AD-MOR[LMP] 0.0e+00、全部臂 0.0e+00（`results/far_validation.csv`）。AP／VUS 未重算。

**4.1 名目 LOBO 1% 門檻的實測值**（每格：point FAR％［base 為單位 bootstrap 95% CI］／false episodes per 1k；seed 與條件先平均）：

| 臂 | N0/N1 | BEN_LVL | BEN_AMP |
|---|---|---|---|
| BASE_LMP | 3.2% [0.0%, 9.5%] ／ 0.46 | 8.0% [0.2%, 22.1%] ／ 1.27 | 7.5% [0.0%, 21.7%] ／ 0.93 |
| BASE_P | 1.9% [0.1%, 4.8%] ／ 0.87 | 6.2% [0.7%, 15.7%] ／ 1.50 | 4.5% [0.1%, 12.3%] ／ 1.16 |
| AD-MOR [LMP] | 5.5% [0.0%, 16.6%] ／ 0.37 | 11.1% [0.0%, 32.4%] ／ 0.66 | 10.6% [0.0%, 31.9%] ／ 0.50 |
| AD-MOR [P] | 3.5% [0.0%, 10.5%] ／ 0.54 | 11.3% [0.1%, 32.5%] ／ 1.31 | 8.6% [0.0%, 25.5%] ／ 0.62 |
| AD-NONE [LMP] | 4.6% [0.0%, 13.8%] ／ 0.29 | 10.2% [0.0%, 29.1%] ／ 0.73 | 10.0% [0.0%, 30.0%] ／ 0.46 |
| AD-NONE [P] | 2.6% [0.0%, 7.8%] ／ 0.27 | 9.9% [0.1%, 27.8%] ／ 1.54 | 7.3% [0.1%, 21.3%] ／ 0.73 |
| AD-STFT [LMP] | 5.4% [0.0%, 16.2%] ／ 0.44 | 11.2% [0.0%, 32.4%] ／ 0.69 | 11.1% [0.0%, 33.4%] ／ 0.50 |
| AD-STFT [P] | 3.3% [0.0%, 9.8%] ／ 0.42 | 11.6% [0.1%, 33.0%] ／ 1.47 | 9.1% [0.0%, 26.6%] ／ 0.93 |
| RK(LMP+NUM) | 1.0% [0.6%, 1.5%] ／ 1.27 | 2.3% [2.0%, 2.7%] ／ 1.39 | 1.5% [0.6%, 2.4%] ／ 1.39 |
| RK(LMP+GO_STFT) | 1.0% [0.6%, 1.4%] ／ 1.56 | 2.1% [1.9%, 2.2%] ／ 1.04 | 1.4% [0.5%, 2.3%] ／ 1.74 |
| NUM_knn1_m4 | 1.4% [0.2%, 3.0%] ／ 1.85 | 2.3% [1.1%, 3.5%] ／ 2.55 | 3.9% [1.0%, 7.5%] ／ 3.12 |

**4.2 oracle 診斷（僅診斷、非可部署門檻）**：`oracle_own`＝對每個 held-out base，用**該 base 自己的 N0/N1** 把 point FAR 校準到 1%（`floor(0.01·2880)=28` 點；E1 N0/N1 實測 FAR 為 1.0%）；`oracle_pool`（用全部 base 的 N0/N1，含自己）見 `far_summary.csv`。「事件外 point FAR」＝事件±8 點以外、score>τ 的點比例（P1 `far_point` 定義）。E1 結果（recall／coverage：箭頭左＝名目 LOBO、右＝oracle_own［CI］）：

| 臂 | WS weak recall | W weak recall | WS strong coverage | WS 事件外 point FAR（oracle） | BEN_LVL point FAR（oracle） |
|---|---|---|---|---|---|
| BASE_LMP | 0.62 → 0.89 [0.78, 0.99] | 0.33 → 0.75 [0.58, 0.92] | 1.00 → 1.00 [1.00, 1.00] | 11.2% [7.7%, 14.9%] | 5.8% [2.7%, 10.5%] |
| BASE_P | 0.81 → 0.92 [0.81, 1.00] | 0.58 → 0.75 [0.58, 0.92] | 0.98 → 0.97 [0.92, 1.00] | 7.1% [5.7%, 8.9%] | 3.2% [1.8%, 4.9%] |
| AD-MOR [LMP] | 0.41 → 0.98 [0.95, 1.00] | 0.17 → 0.78 [0.56, 0.97] | 1.00 → 1.00 [1.00, 1.00] | 29.1% [21.1%, 35.9%] | 27.4% [15.6%, 38.6%] |
| AD-MOR [P] | 0.71 → 1.00 [1.00, 1.00] | 0.22 → 0.89 [0.72, 1.00] | 1.00 → 1.00 [1.00, 1.00] | 33.1% [23.8%, 42.0%] | 21.9% [12.2%, 31.4%] |
| AD-NONE [LMP] | 0.52 → 0.97 [0.94, 1.00] | 0.17 → 0.78 [0.56, 0.97] | 1.00 → 1.00 [1.00, 1.00] | 32.3% [22.5%, 41.1%] | 27.7% [16.5%, 39.0%] |
| AD-NONE [P] | 0.75 → 1.00 [0.99, 1.00] | 0.33 → 0.86 [0.64, 1.00] | 1.00 → 1.00 [1.00, 1.00] | 35.5% [25.2%, 45.9%] | 20.5% [10.6%, 31.3%] |
| AD-STFT [LMP] | 0.56 → 0.99 [0.98, 1.00] | 0.17 → 0.81 [0.58, 1.00] | 1.00 → 1.00 [1.00, 1.00] | 28.7% [23.4%, 33.7%] | 22.5% [14.2%, 31.0%] |
| AD-STFT [P] | 0.86 → 1.00 [1.00, 1.00] | 0.33 → 0.92 [0.75, 1.00] | 1.00 → 1.00 [1.00, 1.00] | 35.4% [28.4%, 43.1%] | 14.2% [9.8%, 19.0%] |
| RK(LMP+NUM) | 0.57 → 0.54 [0.36, 0.74] | 1.00 → 1.00 [1.00, 1.00] | 0.57 → 0.58 [0.56, 0.62] | 0.0% [0.0%, 0.1%] | 2.4% [1.7%, 3.0%] |
| RK(LMP+GO_STFT) | 0.53 → 0.43 [0.32, 0.57] | 1.00 → 1.00 [1.00, 1.00] | 0.62 → 0.62 [0.60, 0.63] | 0.9% [0.6%, 1.2%] | 2.1% [1.8%, 2.3%] |
| NUM_knn1_m4 | 1.00 → 1.00 [1.00, 1.00] | 1.00 → 1.00 [1.00, 1.00] | 0.66 → 0.67 [0.59, 0.76] | 1.3% [1.1%, 1.5%] | 2.7% [1.6%, 3.8%] |

E2（weak recall，名目 LOBO → oracle_own［CI］；12 base）：

| 臂 | BURST | FREQ | PHASE |
|---|---|---|---|
| BASE_LMP | 0.50 → 0.58 [0.33, 0.83] | 0.25 → 0.25 [0.00, 0.50] | 0.33 → 0.42 [0.17, 0.67] |
| BASE_P | 0.58 → 0.58 [0.33, 0.83] | 0.33 → 0.33 [0.08, 0.58] | 0.33 → 0.50 [0.25, 0.75] |
| AD-MOR [LMP] | 0.58 → 0.61 [0.33, 0.86] | 0.50 → 0.53 [0.31, 0.75] | 0.31 → 0.33 [0.08, 0.58] |
| AD-MOR [P] | 0.67 → 0.78 [0.58, 0.94] | 0.47 → 0.56 [0.31, 0.81] | 0.31 → 0.36 [0.11, 0.64] |
| AD-NONE [LMP] | 0.50 → 0.50 [0.28, 0.72] | 0.42 → 0.44 [0.25, 0.64] | 0.31 → 0.33 [0.11, 0.58] |
| AD-NONE [P] | 0.69 → 0.75 [0.56, 0.92] | 0.56 → 0.61 [0.39, 0.83] | 0.22 → 0.22 [0.03, 0.44] |
| AD-STFT [LMP] | 0.47 → 0.50 [0.31, 0.69] | 0.50 → 0.47 [0.22, 0.72] | 0.28 → 0.28 [0.06, 0.53] |
| AD-STFT [P] | 0.61 → 0.61 [0.39, 0.81] | 0.58 → 0.61 [0.36, 0.83] | 0.19 → 0.28 [0.06, 0.53] |
| RK(LMP+GO_STFT) | 0.92 → 0.92 [0.75, 1.00] | 0.58 → 0.58 [0.33, 0.83] | 0.50 → 0.50 [0.25, 0.75] |

**判讀**：(i) E1 名目門檻下 AD-MOR[LMP] 的 N0/N1 FAR 為 5.5%（BASE_LMP 3.2%），benign 平移（BEN_LVL）下 11.1%（BASE_LMP 8.0%）。(ii) WS weak recall 在名目門檻下 AD-MOR[LMP] 0.412，用各 base 自己的 τ 後為 0.977（BASE_LMP 0.625→0.889）；全 base pool 的 oracle 幾乎不變（AD-MOR[LMP] 0.426），說明 P1 低 recall 的主因是**跨 base 的分數尺度異質**，而非 LOBO 本身。(iii) 但 WS 序列的事件外 point FAR 在 oracle 下 AD-MOR[LMP] 29.1%、BASE_LMP 11.2%：adapter 的 oracle FAR 偏高（強事件使整個窗亮起，推測 WS 的 weak recall 部分來自強事件的 halo：AD-MOR[LMP] 的 oracle recall 在 WS 0.977 高於 W 0.778，而 BASE_LMP 為 0.889 對 0.750）；W 上 AD-MOR 與 BASE_LMP 差異小，n=6 base，CI 重疊。(iv) 閾值無關的 weak local AP／VUS 仍是 P1 報的結論（adapter 在 E1 較差），oracle recall 不推翻它。(v) E2 在 oracle 下各臂 recall 相對名目的變動最多 0.167，BURST 的 AD-MOR 與 RK(LMP+GO_STFT) 仍以後者較高。

## 5. PR／README 建議措辭（項目 5）

- Guide 由 **OWN canvas 序列**計算（仿射不變；與 raw-x 的差僅去趨勢線與窗邊 padding；視野同 CLIP），**不是**獨立 raw 分支，也**不是**尺度壓縮的 guide。
- `AD-NUMONLY` 為「含每序列常數 CLIP 中位 token 錨點的 guide-only 解碼器（隨機初始化、0.14M 參數）」，**不是**容量匹配的純數值對照。
- BURST 上 guide 的增量證據對 bootstrap 次數／RNG、訓練 seed、個別 base 敏感（C3 下界≈0），僅為探索性線索；不宣稱 adapter 超過簡單融合、不宣稱 wavelet 特異性。
- 名目 1% 門檻在 E1 的實測 FAR 偏離大；oracle matched-FAR 僅為診斷。

## 6. 檔案

`code/`：`common.py`（路徑常數與重算函式）、`e1_guide_provenance.py`（§1–2）、`e3_burst_sensitivity.py`（§3）、`e4_realised_far.py`（§4）、`build_report.py`。重放：`cd code && python3 e1_guide_provenance.py && python3 e3_burst_sensitivity.py && python3 e4_realised_far.py && python3 build_report.py`。`results/`：`guide_invariance.csv`、`guide_edge_padding.csv`、`adapter_params.csv`、`burst_*.csv`、`far_validation.csv`、`far_rows.csv.gz`、`far_summary.csv`。
