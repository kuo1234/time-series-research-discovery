# I100 R6-B｜Reviewer 勘誤 1（fold 契約修正、oracle 定義修正、解讀限縮）

基準：PR #101 HEAD `e894065`。依 [Reviewer 6115017674](https://github.com/kuo1234/time-series-research-discovery/pull/101#pullrequestreview-6115017674)。性質：append-only 的 0-encode CPU 重放。沒有新 GPU 模型執行、沒有 training；CONFIRM 維持封存。原 README、PROTOCOL、DEVIATIONS、程式與結果全部保留；README 只在最上方加一行勘誤提示。

- 程式：[`erratum1/code/`](erratum1/code/)（`e1_folds.py` fold 內目標與事後臂、`e1_oracle.py` 匹配 FP 預算 oracle、`e1_run.py` 端到端重放）。原研究的 `code/` 只被匯入、未修改。
- 測試：[`erratum1/tests/test_e1.py`](erratum1/tests/test_e1.py)，9 項通過；原 `tests/test_r6b.py` 9 項仍通過。
- 結果：[`erratum1/results/`](erratum1/results/)；檔案雜湊見 [`REVIEW_MANIFEST_E1.sha256`](REVIEW_MANIFEST_E1.sha256)。
- 重放：`python erratum1/code/e1_run.py <vendor_i94> <inputs> <real_archive> results erratum1/results`（約 2.7 分鐘 CPU），輸入同原 [REPLAY.md](../REPLAY.md)。互動分析與重放的全部輸出逐值一致（≤ 9e-16）。

## 判定（修正後）

| 項目 | 原判定 | 修正後 |
|---|---|---|
| A. 機制 | `HALO_DOMINATED` | **`HALO_DOMINATED / TEMPORAL_SUPPORT_ASSOCIATED / MECHANISM_NOT_FULLY_ISOLATED`** |
| B. c1 代理（預先聲明的規則） | `NOT_IDENTIFIED` | **`NOT_IDENTIFIED`（維持）**；fold 契約修正後 LOBO MAE 比 0.844 → 0.838，24/30 base 優於訓練均值常數。未達門檻，**不等於代理完全無資訊**。 |
| B. N-only support | `NOT_IDENTIFIED (support)` | 維持；c1／c2／c3 外插率 51.2%／100%／100%，與模型誤差分開陳述。 |
| C. 「oracle 前緣」 | 「每序列單一 τ 的上限」 | **改名為「等逐序列 FAR oracle 曲線」**，不是任意純量門檻的包絡。新增逐序列匹配實際 FP 預算的純量 oracle（§3）。 |
| 簡單控制 | `HEURISTIC_SUFFICIENT` | **限縮**為「N／BEN／W 相對 pooled T0 有 scoped 改善」；逐序列校準未解決（§4.3）。 |

目前的 c1／c3／κ 序列層級純量校準仍建議停止；這不是「任何序列層級校準都不可能」的宣告。局部時間支援／異常證據的歸因列為下一步假說，等本 PR 再審後決定，不在本 PR 擴大。

## 1. P0｜Phase B fold 契約

**問題（確認）**：原 `r6b_phaseB.add_target` 在外層切分**之前**，為每個 base 各自計算 LOBO τ0 與 s。外層留出 base C 時，訓練 base A 的目標所用 τ0 仍含 C 的 N0/N1；LGEN 更含整個留出 generator 的正常資料。這不是直接使用測試事件標籤，但違反 grouped outer 契約。另外，s 實際上是「其他 base 逐序列 bg8 IQR 的中位數」，不是 PROTOCOL 寫的 pooled IQR。

**修正**（`e1_folds.py`）：
- 每個外層 fold 只用該 fold 訓練 base 的 N0/N1 計算 τ0_fold（i94 strict `>` 規則）。s_fold 主規格為 pooled 正常點的 IQR；原本的作法改名為 `medser`，保留作對照。
- 訓練列與測試列共用同一組 (τ0_fold, s_fold)。
- LTYPE 不讀測試 base 的正常資料；LGEN 不讀測試 generator 的任何正常資料。
- 目標主規格改用**離散嚴格 `>` order statistic**（與實際部署的門檻同一規則）。原本的 numpy 線性分位數改名為 `lin` 並列，不混稱；`lin@0.01` 與原 `bg8_q99` 逐值相同（≤ 1.8e-15）。
- α = 2% 的目標取第 98 百分位（測試驗證：1,000 點取第 979 個值，嚴格大於者恰 20 點）。
- MAE 同時報「訓練均值常數」（預先聲明）與「訓練中位數常數」（MAE 的最佳常數）。
- `fit_bin` 對空集合、單一 c 值、NaN c、零尺度都有明確 fallback。
- 回歸測試：改動留出 base／留出 generator 的正常陣列（×50+7），訓練側的 τ0、s、目標與模型預測完全不變；三種切分的 base／type／generator 無重疊。

**重報**（BASE_LMP，α = 1%，離散目標，pooled s；S/WS，base 巨觀平均；[`e1_phaseB_heldout.csv`](erratum1/results/e1_phaseB_heldout.csv)）：

| 代理 | LOBO（對均值／對中位數） | 優於均值常數的 base | 留出 BUMP64 | 留出 SHIFT128 | 留出 SPIKE4 | LGEN |
|---|---|---:|---:|---:|---:|---:|
| **c1** | **0.838 ／ 0.851** | 24/30 | 0.775 | 0.894 | **2.560** | 0.825 |
| c2 | 0.961 ／ 0.975 | 13/30 | 1.202 | 1.162 | 0.865 | 1.077 |
| c3 | 0.864 ／ 0.876 | 19/30 | 1.167 | 1.035 | 1.313 | 0.816 |
| κ（oracle，不可部署） | 0.949 ／ 0.962 | 19/30 | 1.254 | 0.940 | 0.860 | 1.009 |

- 預先聲明規則（LOBO ≤ 0.70 且三類各 ≤ 0.85）下，c1 在 3 臂 × 2 α × 3 種目標規格共 18 種組合**全部**為 `NOT_IDENTIFIED`（[`e1_run_log.json`](erratum1/results/e1_run_log.json)）。
- c1 留出 SPIKE4 時 100% 的測試序列落在訓練範圍外，誤差為常數的 2.56 倍；這是外插失敗，不只是訊號弱。
- **N-only support** 是獨立的觀察：訓練正常序列的範圍之外的 S/WS 測試序列，c1 51.2%、c2 100%、c3 100%。c3 在 N-only 下 MAE 比 0.686（30/30 base 改善），但測試列 100% 在範圍外，改善完全來自把預測夾到邊界箱的外插，不能視為識別。

**事後臂 PH_*（重算；仍只作示意）**：fold 內目標與 α 對應目標修正後（[`e1_posthoc_series.csv.gz`](erratum1/results/e1_posthoc_series.csv.gz)），BASE_LMP 實測 FAR：

| α | 方法 | N | BEN | W | S | WS | WS weak recall |
|---|---|---:|---:|---:|---:|---:|---:|
| 1% | PH_c1 | 0.22% | 1.88% | 0.63% | 1.29% | 1.80% | 0.456 |
| 1% | PH_c3 | 3.27% | 8.29% | 3.96% | 1.15% | 1.50% | 0.431 |
| 2% | PH_c1 | 0.48% | 3.40% | 1.34% | 2.17% | 2.92% | 0.577 |
| 2% | PH_c3 | 4.86% | 12.45% | 5.69% | 2.02% | 2.70% | 0.569 |

原本 α = 2% 誤用 q99 目標，使 S/WS 偏保守（原 WS 2.42%，修正後 2.92%）；α = 1% 變化很小。留出強事件類型時 PH_c1 的 FAR：BUMP64 1.49%、SHIFT128 3.73%、SPIKE4 3.95%（100% 超出範圍），結論不變：遇到沒見過的強事件類型就失準。修正後沒有出現新的正向訊號，不開新的 sweep。

## 2. P0｜Phase C oracle 定義

**問題（確認）**：原 `oracle_frontier` 是每條序列以相同名目 α 取標籤定義的 bg8 門檻，再平均 FAR／recall。它是**等逐序列 FAR oracle 曲線**，不是「同一 macro FAR 預算下任意純量門檻的最優包絡」：把 FP 預算在序列間重新分配，可以得到更高的平均 recall（測試 `test_equal_per_series_far_is_not_the_scalar_envelope` 給出兩序列反例：總 FP 同為 2，等分只偵測 1 個事件，集中分配可偵測 2 個）。因此，原報告「VLM_SLIDE 越過所有純量門檻」與「1% oracle recall 0.423 是任何單一 τ 的上限」**撤回**。0.423 對 0.682 只描述「同逐序列 FAR 限制」下的取捨。原曲線與檔案保留，名稱改正。

## 3. 新增：逐序列匹配實際 FP 預算的純量 oracle

對每個 (base, 條件, 臂)，預算 B = VLM_SLIDE 在相同 bg8 遮罩、嚴格 `>` 下的實際 FP 點數。純量 oracle 取使 #(bg8 分數 > τ) ≤ B 的**最低**τ（`e1_oracle.budget_tau`）；遇到 tie 時實際 FP 可能少於 B，照實記錄。B = 0 時 τ = bg8 最大值。

在全部 3 臂 × 2 α 中，oracle 0 次超出預算，最多少用 7 個 FP 點；83 條序列預算為 0。此比較使用標籤，只作 oracle 診斷，不能部署；VLM_SLIDE 是既有上游方法，不具新穎性。

VLM_SLIDE − 匹配預算純量 oracle（BASE_LMP，α = 1%；base 配對，4,000 次 bootstrap；[`e1_matched_budget_paired.csv`](erratum1/results/e1_matched_budget_paired.csv)）：

| 條件 | 指標 | 差 [95%] | 正／負 base |
|---|---|---|---|
| WS | weak recall | +0.205 [+0.115, +0.293] | 23／5 |
| WS | weak coverage | +0.040 [−0.053, +0.130] | 18／12 |
| WS | strong coverage | −0.370 [−0.390, −0.350] | 0／30 |
| WS | joint recall | +0.160 [+0.067, +0.256] | 20／8 |
| WS | false episodes／千點 | +1.301 [+1.173, +1.433] | 30／0 |
| W | weak recall | +0.008 [−0.050, +0.058] | 3／2 |
| W | weak coverage | −0.112 [−0.155, −0.066] | 4／25 |
| S | strong coverage | −0.385 [−0.403, −0.368] | 0／30 |
| N+BEN | false episodes／千點 | +0.584 [+0.457, +0.712] | 27／1 |
| WS：SHIFT128 | weak recall／strong coverage | +0.369／−0.628 | — |
| WS：BUMP64 | weak recall／strong coverage | +0.100／−0.452 | — |
| WS：SPIKE4 | weak recall／strong coverage | +0.144／−0.031 | — |

各臂與 α 的 WS weak recall 差：BASE_LMP +0.205（1%）、+0.116（2%）；M0_LMP +0.106、+0.058 [−0.015, +0.135]；ZFUSE +0.119、+0.031 [−0.017, +0.076]。

**修正後陳述**：在同一條序列、相同實際 FP 預算下，上游 sliding 局部門檻在含強事件的序列上比最佳純量門檻多偵測弱事件（主要來自 SHIFT128）；代價是強事件 coverage 大幅下降與更多 false episodes，在只有弱事件的 W 上沒有優勢。這不是 macro 預算下的全域最優比較，也不是新方法；本 PR 不重調 sliding、不另開局部門檻方法。

## 4. P1｜解讀限縮

### 4.1 Phase A：誤報的空間分布與「新增誤報」

審查所列數字核對無誤（SA BASE_LMP WS，同臂 LOBO τ0，α = 1%）：±8 外 FAR 4.8426%。分母同為 bg8 點時，強事件 halo 貢獻 4.7239、弱事件 halo（不含強事件 halo）0.1082、遠背景 0.0105 個百分點；±240 外的條件 FAR 為 0.027%。這是**目前 FP 的空間分布**，不是新增 FP 的因果份額。

新增誤報：以相同遮罩、相同 τ0、相同分母，與同 base N0 在**同一組點位**的 FP 相減（[`e1_added_fp_summary_pp.csv`](erratum1/results/e1_added_fp_summary_pp.csv)；單位：百分點）：

| 臂（WS） | 強事件 halo | 弱事件 halo | 遠背景 |
|---|---:|---:|---:|
| SA BASE_LMP | +4.07（N0 同點位 0.66） | +0.01 | −0.48 |
| SA M0_LMP | +0.56 | −0.15 | −0.43 |
| SA ZFUSE | +3.16 | −0.09 | −0.46 |
| SA TILE_P | +0.14 | −0.11 | −0.54 |
| DV OWN:OEWK | +4.97 | +0.00 | −0.56 |
| DV RS_SOFT:OEWK | +5.45 | +0.13 | +0.86 |
| DV FIX0:OEWK | +3.29 | +0.12 | +0.40 |
| DV 數值 kNN 集成 | +6.80 | −0.04 | −0.21 |
| DV 數值 kNN m=4 | −0.02 | −0.04 | +0.02 |
| DV 一階差分 | −0.08 | −0.06 | −0.23 |

**修正後陳述**：
- 新增誤報集中在強事件 halo。FIX0、RS_SOFT 與長視窗數值 kNN 也有，所以全域 min-max **不是必要條件**。
- 但不同 scorer 同時改變了特徵、記憶、reference 與投影：OWN+M0 與 OWN+OEWK 幾何相同，WS FAR 卻是 1.01% 對 4.84%（halo 新增 +0.56 對 +4.07）。因此不能把 halo 完全歸因於時間支援，只能說「與時間支援相關」。
- 原「遠背景下壓只出現在 min-max」修正為：數值 kNN 集成／m=4／差分的遠背景 Δq99 也為 −0.52／−0.16／−0.35 個正常 IQR（原 §2.2 表）。視覺 min-max 類映射較顯著，替代映射減緩，但它不是唯一原因。
- E2 的 J−I gap 相關不作為單一 detector 尾端的因果證據。

### 4.2 真實半合成

注入序列相對同序列 BASE，以同一個 BASE 門檻、同分母，按優先序分區：注入 halo → 真實事件 halo → 遠背景（[`e1_real_added_fp_summary.csv`](erratum1/results/e1_real_added_fp_summary.csv)）。OWN，排除退化序列（41 條／層）：

| 臂 | 注入 | 注入 halo | 真實事件 halo | 遠背景 |
|---|---|---:|---:|---:|
| OEWK | L4 r4 → L128 r16 | +2.54 → +6.86 | −0.36 → −0.00 | −0.17 → −0.02 |
| M0 | L4 r4 → L128 r16 | +2.10 → +4.76 | −0.33 → −0.37 | −0.08 → −0.01 |

- 把退化序列 `art_increase_spike_density`（BASE c1 = 1.000）放回時，OEWK 遠背景變為 +0.86～+1.93；M0 不受影響。這是已披露的失效例。
- 有效樣本：原 §2.3 的遠背景位移表要求遠背景 ≥ 100 點，每層 29–32 條；本表不設此條件，每層 41 條（含退化序列 42 條）。兩者不是同一有效樣本，不互相替代。

### 4.3 簡單控制只是 scoped 改善

逐序列落在 [0.5α, 1.5α] 的比例（BASE_LMP，α = 1%；[`e1_per_series_tolerance.csv`](erratum1/results/e1_per_series_tolerance.csv)）：

| 方法 | N | BEN | W | S | WS |
|---|---:|---:|---:|---:|---:|
| T0 | 5.0% | 10.0% | 5.8% | 11.1% | 9.3% |
| TMAD | 10.0% | 21.7% | 20.8% | 5.9% | 9.5% |
| TMS | 30.0% | 23.3% | 23.3% | 18.9% | 22.7% |

- T0 下 75% 的正常序列 FAR 為 0，pooled 1% 由少數序列撐起。
- TMS 的 N 平均 FAR 1.02%，但逐序列只有 30% 落在容差內；在 WS 有 63% 的序列 FAR 為 0，weak recall 0.112、strong coverage 0.646。
- 因此原「`HEURISTIC_SUFFICIENT`」限縮為：N／BEN／W 相對 pooled T0 有 scoped 改善；逐序列可靠性**沒有**解決。
- 經驗版 CRC 不是有限樣本保證；同 base 的 N0/N1 相關，58 條正常序列不能視為獨立可交換單位。

### 4.4 重放完整性

`e1_run.py` 的入口會先檢查以下各項，任何一項不符就拋出 `IntegrityError` 並停止：
- SA 的 30 base × 53 條件 × 5 臂：per-base NPZ 的 SHA-256 與 run manifest 一致；每臂條件集合相同；長度皆為 1440 且為有限值；標籤與 fixture 重建逐字相同。
- DV 兩個 manifest 一致。

原 90 個 NPZ 的報告證據保留。原配對 bootstrap 的區間是以已擬合的 fold 為條件，沒有缺失 group。

## 5. 可重用評估規約（補充原 README §6）

以下五種診斷回答不同問題，必須分開報告、分開命名：

1. **合法 LOBO 門檻**：可部署；報實測 FAR 與逐序列容差比例。
2. **等逐序列 FAR oracle 曲線**：每條序列相同名目 FAR；不是純量門檻的包絡。
3. **逐序列匹配實際 FP 預算的純量 oracle**：與任一比較方法同序列、同 FP 預算；tie 時照實報告實際 FP。
4. **halo 分解**：目前 FP 的空間分布（強事件 halo／弱事件 halo／遠背景，同分母）。
5. **同位置基線的新增誤報**：相對 N0／BASE，同遮罩、同 τ、同分母。

分數不變、AP/VUS 不受 threshold-only 影響的契約維持。外部文獻未重新獨立核對，不宣稱新穎性。

保持 Draft，等待 Reviewer；不自行 merge。
