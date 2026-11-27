# R6 Step 1 — Reviewer 審查勘誤 1（Erratum 1）

- 對應審查：review `6083974086`（PR #92，HEAD `3acd12804b237702bc16a5974c95e3627a3e3b26`）。Reviewer 判語：`DESCRIPTIVE_PHASE_EFFECT_SUPPORTED` / `COVERAGE_RATIO_CI_QUALIFICATION_REQUIRED` / `CALIBRATION_METHOD_NOT_JUSTIFIED` / `HOLD_NEW_EXPERIMENTS`。
- 性質：**post-hoc 統計覆核**，不是新的確認性實驗。只重讀原 66 條 normal score arrays（FIT 18／HO-G 18／HO-T 30）。0 新資料、0 anomaly label、0 encode、0 GPU、0 訓練；未開啟任何含事件的 score 檔（程式內建 `guarded_load` 只允許 `*_normal.npz` 與 `rank_calibration_tables.npz`，`r6_erratum1_summary.json` 記錄 `event_bearing_score_file_opened=false`）。
- **append-only：** 原 PROTOCOL、replay、`r6_step1_diag.py`、`r6_step1_posthoc.py`、summary、結果報告與所有 CSV 一律未動。原 B4／CV 標籤不被覆寫，下列 reviewer qualification 與之並列。
- 沿用原 bootstrap：series cluster bootstrap、B=2000、seed `202611250001`、按 split（FIT／HO-G／HO-T）抽樣、同一組 `BIDX`（對 FIT 18、HO-G 18、HO-T 30 依序抽取）。獨立覆核程式重現了原檔 **55 個 ratio 的點估計與 CI**，以及 **28 個 Het family 的 CI**（相對容差 2e-5；兩者 NaN 相同亦算相符）。
- 不做 Step 2、τ(m)、AP/VUS、新 fixture、R1/R5 原型。

## 0. 勘誤總表

| # | 項目 | 原敘述／原結果 | 勘誤後 | 狀態 |
|---|---|---|---|---|
| A1 | ratio bootstrap 的非有限 draw | 18.98 [7.99, 25.05] 等 CI 刪除非有限值，未揭露比例 | 55 個 ratio 中 23 個 CI 並非用滿 2000 draws。主分析 e(m=1)/e(m=4) 與 e(k=1)/e(k=4) 只有 1312/2000 有限，**688/2000（34.4%）為「正數/0」**，0/0 為 0。該 CI 是 *conditional-on-finite*，不是無條件 95% CI | 限縮 |
| A2 | 配對差 | 以兩個 ratio 的 CI 是否重疊判讀 | 改用相同重抽索引的配對差與差中差（§2）。ALL 資料：(m1−m4)−(k1−k4) = +0.0406 [+0.0186, +0.0696]（e），方向仍成立 | 新增（原標籤未變） |
| A2b | 關鍵序列 `test_202612054024_normal` | 僅描述集中度 | 移除後 e 型差中差 +0.0314 [+0.0131, +0.0510]（−22.6%）；e 型 m=1/m=4 與 k=1/k=4 比值變成無定義（m=4 分母 0），w 型與 (c) 比值仍可定義 | 新增／限縮 |
| A3 | θ、estimand、PH vs AP | 未說明 | FIT θ 固定，CI 為 conditional on fitted threshold；bootstrap 不按 generator 分層；PH−AP 配對 Het 差附於 §3 | 新增 |
| B1 | 非四視窗區點數 | 「只影響兩端 240/720」 | **360/720**（m=1、2、3 各 120 點，m=4 為 360 點）；m=1 專指兩端共 120 點（每端 60） | **更正** |
| B2 | q50/q99（pooled IQR 單位）附表 | 主要 stratum table 未完整交付 | 補 `B1_q50_q99_pooled_IQR_table.csv`（992 列；IQR 於所有 stratum 皆有定義，0 個不可定義） | 新增 |
| B3 | `e_overall_HO` | 各 stratum 等權平均 | CV：等權 2.046%，count-weighted 全序列 1.464%；CS 僅 m=4 區（360/720）。見 §4 | 更正 |
| B4 | hash/契約核對 | 僅 R6 seal | 51 項 PASS，0 項 FAIL，3 項 raw-byte DOCUMENTED_DIFF（語意 hash 全數相符），2 項 **GAP**（§4） | 新增 |
| C1 | 「跨生成器穩定／生成器無關」 | 結果報告 §2、§0 一句話 | 限縮為「在這三個生成器皆觀察到相近 phase 輪廓」；不可寫成普遍 generator-independent；bilinear 機制未被識別 | 限縮 |
| C2 | m=4 coset 與 CV 解讀 | e 由單一序列主導 | 52/52 超越點來自同一序列；內部 coset 的 w 2.92–2.99% 是額外描述性證據；四視窗平均抑制 phase 異質性 ≠ 已解決異常定位 | 限縮 |
| C3 | 去掉 regime-switch 的 1.13 [0.68, 1.82] | 「可由平均效應解釋／完整解釋」 | 僅為 averaging-compatible；CI 含 1 不是等價；regime-switch 週期解釋未驗證；CV geometry 不識別獨立因果效應 | 限縮 |
| C4 | AP/VUS／CLIP 表徵 | （原報告已無此主張） | 重申：任何 normal-only 結果不支持 AP/VUS 提升；改 threshold 不改排序；conditional rank transform 為另一方法且未授權 | 重申 |

**原標籤（不覆寫）：** `PH_PIPELINE_TAIL_SHIFT`（P、M、LMP）、`PH_NOT_DISTINGUISHABLE`（L）、`CV_EDGE_BEYOND_AVERAGING`、`R6_STEP1_SIGNAL_PRESENT` 全部**維持**。理由：CV 標籤依原判準取決於 (c) 序列邊緣比值，其 2000/2000 draws 皆有限、CI 不含 1；PH 標籤不使用含零分母的 ratio。被限縮的是敘述（兩比值 CI「不重疊」、「生成器無關」、「可完整解釋」），不是標籤。

## 1. A1：bootstrap ratio 的零分母統計

m=4 的 52 個超越點全部在 HO-T 的 `test_202612054024_normal`（HO-G m=4 超越 0；HO-T 其他 29 條 0）。HO-T 重抽 30 條時漏抽該序列的理論機率為 (29/30)^30 = 0.3617；實際 2000 draws 中漏抽 688 次（0.344），與 e(m=4)=0 的 draws 完全是同一批（`draws_e(m=4)==0_identical_to_missing_key_draws = True`）。

分類定義：den=0 且 num=0 → 0/0；den=0 且 num>0 → 正數/0；den>0 且 num=0 → ratio 恰為 0（有限，仍列入原 CI）。下表「有限 draws」含 ratio=0 者。「extended-real」欄是**敏感度**：把 +∞ 當作排序中最大的元素（不替換成大數、不加 pseudo-count），0/0 排除；上界為 inf 代表超過 2.5% 的 draws 為 +∞，無條件 95% 區間的上界無法用有限數表示。

| ratio | 點估計 | 原 CI（finite-only，已重現） | 有限 draws /2000 | 0/0 | 正數/0 | extended-real 區間 |
|---|---|---|---|---|---|---|
| e(m=1)/e(m=4)  [主分析 e] | 18.9808 | 7.99 – 25.05 | 1312 | 0 | 688 | 8.33 – inf |
| e(k=1)/e(k=4) 內部  [主分析 e] | 5.49038 | 2.64 – 7.03 | 1312 | 0 | 688 | 2.71 – inf |
| (c) 序列邊緣／內部同欄位  [主分析 e] | 2.89443 | 2.14 – 4.15 | 2000 | 0 | 0 | 2.14 – 4.15 |
| (b) 視窗邊緣欄／中央欄  [主分析 e] | 1.48261 | 1.02 – 2.82 | 2000 | 0 | 0 | 1.02 – 2.82 |
| e(m=1)/e(內部 k=1 全欄)  [主分析 e] | 3.45709 | 2.50 – 5.17 | 2000 | 0 | 0 | 2.50 – 5.17 |
| post-hoc 左邊緣／內部 j<60（e, 全部48） | 12.6364 | 7.20 – 30.54 | 2000 | 0 | 0 | 7.19 – 30.53 |
| post-hoc 右邊緣／內部 j≥180（e, 全部48） | 0.556364 | 0.00 – 1.29 | 2000 | 0 | 0 | 0.00 – 1.29 |
| post-hoc m=1/m=4（w, 去掉 regime-switch） | 2.02326 | 1.16 – 3.52 | 2000 | 0 | 0 | 1.16 – 3.52 |
| post-hoc 兩側合併 (c)（w, 去掉 regime-switch） | 1.13254 | 0.68 – 1.82 | 2000 | 0 | 0 | 0.68 – 1.82 |
| post-hoc m=1/m=4（e, 去掉 regime-switch） | inf | nan – nan | 0 | 80 | 1920 | inf – inf |
| post-hoc m=1/m=4（e, 只有 chirp） | nan(0/0) | nan – nan | 0 | 2000 | 0 | nan – nan |
| post-hoc m=1/m=4（e, 只有 AR2） | inf | nan – nan | 0 | 80 | 1920 | inf – inf |

完整 55 列（含各 generator 子集、e/w）見 `A1_ratio_bootstrap_validity.csv`；Het 的 bootstrap NaN（`mean e = 0`）見 `A1b_het_bootstrap_validity.csv`：CS_post（LMP_RAW 等）的 Het 有定義的 draws 只有 1312/2000，NaN 計數為 P_RAW 688/2000；M_RAW 688/2000；L_RAW 26/2000；LMP_RAW 688/2000，所以 coset Het 的 CI 退化（與原報告一致），不得用來估異質性大小。

**解讀：**
1. 18.98 與 5.49 的**點估計**不變；原區間 [7.99, 25.05]、[2.64, 7.03] 只是 conditional-on-finite（即「HO-T 重抽到關鍵序列」）。把 +∞ 保留為排序元素後，兩者變成 [8.33, ∞) 與 [2.71, ∞)，**會重疊**，因此原文「兩個比值的 CI 不重疊」不能當作無條件證據，予以撤回此句的證據角色。
2. 這不改變 CV 標籤：標籤取決於 (c)（2000/2000 有限，2.89 [2.14, 4.15]，不含 1）。
3. 55 列中 23 列的原 CI 未用滿 2000 draws（主分析 2 列、post-hoc 21 列），其中 10 列完全沒有有限 draw（皆為 e 型，限於單一 generator 或去掉 regime-switch 的子集，m=4 或內部分母為 0），不得解讀。w 型 ratio 在 ALL 與去掉 regime-switch 兩個子集皆 2000/2000 有限（含 1.13 [0.68, 1.82] 與 2.02 [1.16, 3.52]），不受影響；只有 only-regime-switch 的 w 型 m=1/m=4 與 k=1/k=4 各有 91/2000 為正數/0（1909 有限）。
4. 本節 CI 是 percentile bootstrap，不是檢定；CI 含 1 或不含 1 不等於等價／差異檢定。

## 2. A2：相同重抽索引下的直接配對差（`A2_paired_differences_same_draws.csv`）

差值在**同一個 draw** 內相減，因此不涉及除法，2000/2000 draws 皆有定義。恆等式：m=4 與內部 k=4 是同一組值，故 (m1−m4)−(k1−k4) = e(m=1) − e(內部 k=1)（程式在每個 draw、每個子集、e/w 兩個指標都 assert 此恆等式）。e = 超過 FIT 固定 q99 的比例；w = 序列內 q95 超越率。下表為差值（比例單位，非百分點）[95% percentile CI] 與 draws 中差>0 的比例。

**全部 48 條 held-out 序列（ALL）**

| 指標 | 對比 | 點估計 | 95% CI | P(draw>0) |
|---|---|---|---|---|
| e | m1−m4 | +0.0541 | [+0.0279, +0.0877] | 1.000 |
| e | k1−k4 | +0.0135 | [+0.0078, +0.0205] | 1.000 |
| e | (m1−m4)−(k1−k4) | +0.0406 | [+0.0186, +0.0696] | 1.000 |
| e | 系列邊緣−配對內部邊緣欄 | +0.0374 | [+0.0163, +0.0646] | 1.000 |
| e | 左邊緣−內部 j<60 | +0.0889 | [+0.0443, +0.1467] | 1.000 |
| e | 右邊緣−內部 j≥180 | -0.0141 | [-0.0326, +0.0076] | 0.086 |
| w | m1−m4 | +0.0955 | [+0.0631, +0.1269] | 1.000 |
| w | k1−k4 | +0.0551 | [+0.0433, +0.0673] | 1.000 |
| w | (m1−m4)−(k1−k4) | +0.0405 | [+0.0054, +0.0738] | 0.990 |
| w | 系列邊緣−配對內部邊緣欄 | +0.0428 | [+0.0119, +0.0729] | 0.997 |
| w | 左邊緣−內部 j<60 | +0.1259 | [+0.0632, +0.1898] | 1.000 |
| w | 右邊緣−內部 j≥180 | -0.0403 | [-0.0798, +0.0057] | 0.044 |

**去掉 regime_switch_oscillator（32 條）**

| 指標 | 對比 | 點估計 | 95% CI | P(draw>0) |
|---|---|---|---|---|
| e | m1−m4 | +0.0164 | [+0.0000, +0.0399] | 0.960 |
| e | k1−k4 | +0.0035 | [+0.0009, +0.0067] | 1.000 |
| e | (m1−m4)−(k1−k4) | +0.0129 | [-0.0042, +0.0369] | 0.889 |
| e | 系列邊緣−配對內部邊緣欄 | +0.0140 | [-0.0027, +0.0375] | 0.908 |
| e | 左邊緣−內部 j<60 | +0.0199 | [-0.0050, +0.0650] | 0.811 |
| e | 右邊緣−內部 j≥180 | +0.0081 | [-0.0054, +0.0319] | 0.641 |
| w | m1−m4 | +0.0420 | [+0.0082, +0.0773] | 0.996 |
| w | k1−k4 | +0.0468 | [+0.0313, +0.0637] | 1.000 |
| w | (m1−m4)−(k1−k4) | -0.0048 | [-0.0453, +0.0360] | 0.400 |
| w | 系列邊緣−配對內部邊緣欄 | +0.0097 | [-0.0267, +0.0490] | 0.680 |
| w | 左邊緣−內部 j<60 | +0.0086 | [-0.0436, +0.0676] | 0.597 |
| w | 右邊緣−內部 j≥180 | +0.0109 | [-0.0380, +0.0694] | 0.632 |

**只有 regime_switch_oscillator（16 條）**

| 指標 | 對比 | 點估計 | 95% CI | P(draw>0) |
|---|---|---|---|---|
| e | m1−m4 | +0.1295 | [+0.0702, +0.2063] | 1.000 |
| e | k1−k4 | +0.0335 | [+0.0210, +0.0488] | 1.000 |
| e | (m1−m4)−(k1−k4) | +0.0961 | [+0.0487, +0.1614] | 1.000 |
| e | 系列邊緣−配對內部邊緣欄 | +0.0842 | [+0.0390, +0.1491] | 1.000 |
| e | 左邊緣−內部 j<60 | +0.2269 | [+0.1278, +0.3445] | 1.000 |
| e | 右邊緣−內部 j≥180 | -0.0585 | [-0.0931, -0.0226] | 0.002 |
| w | m1−m4 | +0.2026 | [+0.1691, +0.2340] | 1.000 |
| w | k1−k4 | +0.0716 | [+0.0585, +0.0839] | 1.000 |
| w | (m1−m4)−(k1−k4) | +0.1310 | [+0.0934, +0.1660] | 1.000 |
| w | 系列邊緣−配對內部邊緣欄 | +0.1089 | [+0.0706, +0.1443] | 1.000 |
| w | 左邊緣−內部 j<60 | +0.3606 | [+0.2944, +0.4234] | 1.000 |
| w | 右邊緣−內部 j≥180 | -0.1427 | [-0.1766, -0.1007] | 0.000 |

（`near_resonant_ar2`、`two_frequency_chirp` 單獨子集見 CSV；單一 generator 的 e 型差因超越點極少而不穩，僅供參考。）

**讀法：**
1. ALL 資料下，序列邊緣的超越率在同一批重抽內一致高於「內部單 view、相同視窗欄位」，且差中差 CI 不含 0；與 (c) 比值的結論同向。
2. 邊緣超額**只在左邊緣**：左邊緣−內部 j<60 為 +0.0889 [+0.0443, +0.1467]（e），右邊緣−內部 j≥180 為 -0.0141 [-0.0326, +0.0076]，CI 含 0 且點估計為負。regime-switch 單獨時右邊緣明顯**低於**內部（-0.0585 [-0.0931, -0.0226]），與原報告「只在左邊緣、集中在 regime_switch」一致，但這是左右 regime 與資料內容的混雜，不是已驗證的機制。
3. 去掉 regime-switch 後，差中差 e：+0.0129 [-0.0042, +0.0369]；w：-0.0048 [-0.0453, +0.0360]；系列邊緣−配對內部 e：+0.0140 [-0.0027, +0.0375]。三者 CI 皆含 0，**與 averaging-compatible**，但 CI 寬度（約 ±0.04 w）不足以宣稱等價，也未做等價檢定。
4. 這些差值依賴固定 FIT θ（e）或每序列自身 q95（w，非可部署的固定門檻）。

## 3. A2b：關鍵序列 leave-one-series-out，以及 A3 的方法限定

**LOSO（移除 `test_202612054024_normal`，HO-T n=29，同 seed 對 FIT 18／HO-G 18／HO-T 29 重新抽樣）。** 原點估計 → 移除後點估計與 CI：

| 指標 | 對比 | ALL 原點估計 | LOSO 點估計 | LOSO 95% CI |
|---|---|---|---|---|
| e | m1−m4 | +0.0541 | +0.0429 | [+0.0220, +0.0654] |
| e | k1−k4 | +0.0135 | +0.0115 | [+0.0066, +0.0168] |
| e | (m1−m4)−(k1−k4) | +0.0406 | +0.0314 | [+0.0131, +0.0510] |
| e | 系列邊緣−配對內部邊緣欄 | +0.0374 | +0.0281 | [+0.0119, +0.0461] |
| w | m1−m4 | +0.0955 | +0.0947 | [+0.0620, +0.1270] |
| w | k1−k4 | +0.0551 | +0.0559 | [+0.0435, +0.0685] |
| w | (m1−m4)−(k1−k4) | +0.0405 | +0.0389 | [+0.0027, +0.0735] |
| w | 系列邊緣−配對內部邊緣欄 | +0.0428 | +0.0420 | [+0.0111, +0.0718] |

1. 方向與顯著性（CI 不含 0）在 ALL 子集移除該序列後仍成立；但 e 型差中差由 +0.0406 降至 +0.0314（−22.6%），顯示 e 型量級有一部分來自單一序列。
2. 移除後 m=4 沒有任何超越點：e(m=4) = 0，故 e 型 m=1/m=4 與 k=1/k=4 比值在 2000/2000 draws 皆為正數/0（無定義）。w 型仍可定義：m=1/m=4 = 4.23 [2.65, 6.94]，k=1/k=4 = 2.90 [2.27, 3.97]，(c) 的 e 型 = 2.89 [1.97, 4.56]、w 型 = 1.51 [1.13, 1.97]（完整表：`A2b_LOSO_key_series_*.csv`）。
3. 逐條 leave-one-out（48 條，點估計，`A2c_*.csv`）：e 型 (m1−m4) 範圍 0.0429–0.0553（全樣本 0.0541，最小值出現在移除關鍵序列）；e 型差中差範圍 0.0314–0.0421（全樣本 0.0406）；w 型差中差範圍 0.0349–0.0453（全樣本 0.0405）。w 型對任何單一序列都穩定得多。

**A3 方法限定（不涉及新統計，但必須載明）：**
1. 所有 e 型 CI 的 θ 取自 FIT split 的 q99 並**固定**，CI 是 conditional on fitted threshold，**不含 FIT 門檻估計的不確定性**。
2. bootstrap 按 split（FIT／HO-G／HO-T）分層，**不按 generator 分層**；estimand 是原混合樣本（HO 的 48 條中三種 generator 各 16 條，regime-switch 佔 1/3）下的描述，不同的 generator 配比會得到不同量級。
3. CI 重疊／含 1 不是等價檢定；原 PH vs AP control 的預定判準（PH Het CI 下界 > AP Het 點估計）只是描述性判準，且 AP 與 PH 不獨立（NMI 0.51；view 0/4/8 時 AP=PH）。
4. 同一組 draws 的配對 Het 差（PH−AP）作敏感度，**不是事後新增的 gate**：

| scale | Het(PH) | Het(AP) | PH−AP | 95% CI | P(draw>0) |
|---|---|---|---|---|---|
| P | 0.875 | 0.263 | +0.612 | [+0.463, +0.779] | 1.0000 |
| M | 0.277 | 0.103 | +0.173 | [+0.096, +0.255] | 1.0000 |
| L | 0.092 | 0.047 | +0.045 | [+0.018, +0.087] | 0.9975 |
| LMP | 0.314 | 0.110 | +0.205 | [+0.147, +0.269] | 1.0000 |

L 的 PH−AP 差亦為正，但 L 的原標籤 `PH_NOT_DISTINGUISHABLE` 來自 max/min=1.30 < 1.5，未改變。

## 4. B 節：文件數字與交付

**B-1 點數更正。** T=720、W=240、stride=60：m=1、m=2、m=3 各 120 點，m=4 為 360 點（180–539）；非四視窗區共 **360/720**，原摘要的 240/720 為誤。m=1 指兩端各 60 點、共 120 點；HO-T 的 m=1／m=4 值數分別為 30×120=3600、30×360=10800（原 §1 表格正確）。以上由程式從 runner 的 `timestamp_views` 重算並列入 contract check。

**B-2 q50/q99 附表。** `B1_q50_q99_pooled_IQR_table.csv`（992 列）涵蓋 PH／AP／PC／WE／VS（pre-stitch，P、M、L、LMP）與 CV／CS（stitched，*_RAW）的每個水準，分 FIT、HO-G、HO-T、HO(G+T) 四種 split。定義：IQR = 該 (scale, stage, split) 全部值（所有水準合併）的 Q75−Q25（numpy 線性插值）；raw 單位 = score 原值；「normalized」有兩欄：`q/IQR`（原值除以 IQR）與 `(q−pooled q)/IQR`（相對該 split 合併分位數的偏移，以 IQR 為單位）。IQR=0 時會顯式標 `UNDEFINED(IQR=0)`；本資料 0 個 stratum 不可定義。例如 HO(G+T)：P 的 phase 7 q99 = 0.2206（偏移 +0.27 IQR），phase 13 = 0.2017（偏移 -0.26 IQR）；LMP_RAW 的 m=1 q99 = 0.1396，m=4 q99 = 0.1221（IQR=0.0219）。

**B-3 count-weighted overall rate。** 原 `e_overall_HO = mean(e_ho)` 是各 stratum 等權平均。水準 n 相同的 family（PH、AP、PC）兩者一致；不等寬的 family 會偏離：

| family | scale | 水準數 | e 等權（原） | e count-weighted | w 等權 | w count-weighted | 分母定義域 |
|---|---|---|---|---|---|---|---|
| PH | P | 16 | 1.311% | 1.311% | 5.000% | 5.000% | 2160（每序列） |
| PH | LMP | 16 | 1.565% | 1.565% | 4.991% | 4.991% | 2160（每序列） |
| WE | P | 3 | 0.966% | 1.311% | 4.287% | 5.000% | 2160（每序列） |
| WE | LMP | 3 | 1.472% | 1.565% | 4.493% | 4.991% | 2160（每序列） |
| VS | P | 4 | 1.241% | 1.311% | 4.865% | 5.000% | 2160（每序列） |
| VS | LMP | 4 | 1.413% | 1.565% | 4.797% | 4.991% | 2160（每序列） |
| CV_post | LMP_RAW | 4 | 2.046% | 1.464% | 5.988% | 4.980% | 720（每序列） |
| CS_post | LMP_RAW | 4 | 0.301% | 0.301% | 2.963% | 2.963% | 360（每序列） |

1. CV（stitched LMP_RAW）：等權 2.046% vs 全序列 count-weighted **1.464%**（= HO 全 720 點的 point FAR；FIT 自身 1.003%、HO-G 1.188%、HO-T 1.630%）。子域等權平均不可當作全序列 FAR。
2. CS（coset）只涵蓋 m=4 區（360/720，每 coset 90 點）：其 0.301% 是**四視窗區**的超越率，不是全序列；且其 52 個超越點全在同一序列。
3. w 指標使用每條序列**全域** q95 作門檻（CS 亦以全 720 點的 q95，再只在 m=4 區計算比例），不是可部署的固定 threshold；因此 w 描述同序列相對分布，不等於可操作的 FAR。

**B-4 hash 與契約核對**（`B3_contract_checks.csv`，共 56 項）：

| 項 | 結果 |
|---|---|
| runner `round5_scale_view_plugin.py` sha256 `0955f428…a7da` vs PROTOCOL 封存值、vs Round 5 `encode_manifest.runner_sha256` | PASS／PASS |
| `rank_calibration_tables.npz` sha256 vs PROTOCOL 封存值 | PASS |
| rank tables 內容 vs FIT 18 條 pre-stitch 值（64 張表逐一排序相等）；各表 count 2430 vs `calibration_state.rank_fit_table_counts` | PASS／PASS |
| `series_manifest.json`、`timestamp_mapping_manifest.json` file sha256 vs PROTOCOL 封存值 | PASS／PASS |
| 三個 manifest 的**語意 hash**（`sha256(json.dumps(json.load(f)))`）vs Round 5 `encode_manifest` 記載值 | 三者皆 PASS |
| 三個 manifest 的**原始位元組 hash** vs `encode_manifest` 記載值 | 皆不相等（DOCUMENTED_DIFF）：Round 5 備忘錄只記載 `series_manifest.json` 曾壓縮重存；timestamp 與 seed manifest 的原始位元組差異**備忘錄未記載**，但語意 hash 相符 |
| 66 個 normal 檔：per-file sha256／series_id／split／seed／generator／檔名 vs `INPUT_MANIFEST.csv`（同順序）；依檔名排序串接 hash vs PROTOCOL `58c7780f…d84c` | PASS／PASS |
| uniqueness：series_id、base_seed、score_file、per-file sha256 各 66 個相異 | PASS |
| shape/finite/role：全部 (9,240,4)、全有限、四個 key arrays 與 runner 幾何一致；角色 seeds 為 FIT 202612052001–2018、HO-G 202612053001–3018、HO-T 202612054001–4030，與 `generator_seed_manifest` 的 seed_namespaces 一致、與 support bank seeds 不相交；每 split 的 generator 計數與 `generator_allocation`（6/6/6、6/6/6、10/10/10）一致 | PASS |
| 原 diag 腳本 sha256 vs summary JSON 的 `script_sha256`，以及 diag／posthoc sha256 是否寫入結果報告 | PASS |

**未通過／缺口（誠實記錄，不猜測）：**
1. **GAP**：Round 5 自身沒有 `rank_calibration_tables.npz` 的檔案 hash 記錄（`encode_manifest`、`calibration_state`、結果備忘錄皆無）；此檔只被 R6 PROTOCOL 封存值固定，內容正確性改由「與 FIT 陣列逐表相等」交叉驗證。
2. **GAP**：Round 5 沒有 `raw_scores/*.npz` 的 per-file hash 清單；per-file hash 只存在於 R6 的 `INPUT_MANIFEST.csv`／PROTOCOL 串接 hash。Round 5 端的來源證據只剩 `raw_series_count=366` 與 runner hash。
3. Round 5 的 `series_manifest.json` 等三個 manifest 的位元組不是 `encode_manifest` 記載時的位元組；此為已知壓縮重存的結果，本覆核只能以語意 hash 確認內容等價，無法還原原始位元組。

## 5. C 節：科學主張的修正範圍

1. **P pre-stitch PH：** q99/IQR 在三個 split 一致、序列內 w 輪廓在三個 generator 相近（P 的 w max/min：AR2 4.85、regime-switch 12.46、chirp 5.69），支持「與 patch 幾何相關的正常尾端調變」。但分析對象已是 2D interpolation 加 top-row aggregation 之後的 `point_scores`，**不足以識別 bilinear 插值是唯一成因**；AP 對照與 PH 不獨立。不可寫「生成器無關」，只能寫「在這三個生成器皆觀察到」。
2. **m=4 coset：** pooled e 由單一序列主導；序列內 w 在四個 coset 為 2.92–2.99%（原 `stratum_tables.csv`）接近，是額外的描述性證據。四視窗平均抑制了正常 phase 異質性，**不代表異常定位問題已解決**。
3. **左邊緣／regime-switch：** 左邊緣與生成器的混雜是觀察（§2：左 +、右 −）；regime-switch 週期（t<240 為 64、t≥480 為 60）的解釋**尚未驗證**。去掉 regime-switch 後 1.13 [0.68, 1.82] 與配對差的 CI 含 0，只是 averaging-compatible，不等於已證明完全由平均效應解釋。R6 的 CV geometry 不識別獨立的因果效應。
4. **不外推：** 不用任何 normal-only 結果主張 AP/VUS 提升或 CLIP 表徵改善；只改 threshold 不改分數排序；conditional rank transform 是不同方法，未被授權。R1/R5 可引用 PH 作為動機，但不據此宣告 overlap patch 有增益。FIT/HO-G/HO-T 是不同 seed split，但 66 條序列皆已曝光；結果只對 Round 5 外部支援 memory/renderer/scorer 成立，不直接外推 R3 或上游 self-reference。

## 6. 本次勘誤與原結果的差異摘要

| 項目 | 原 | 重算 |
|---|---|---|
| e(m=1)/e(m=4) 點估計 | 18.98 | 18.98（不變；重現） |
| 同 CI | [7.99, 25.05]，未註明 | 同值，但僅 1312/2000 有限（688 為正數/0）；extended-real [8.33, ∞) |
| e(k=1)/e(k=4) | 5.49 [2.64, 7.03] | 同值；1312/2000 有限；extended-real [2.71, ∞) |
| (c) 序列邊緣比值 | 2.89 [2.14, 4.15] | 同值；2000/2000 有限 |
| 差中差 (m1−m4)−(k1−k4)，e | 無 | +0.0406 [+0.0186, +0.0696] |
| 差中差，w | 無 | +0.0405 [+0.0054, +0.0738] |
| 去掉 regime-switch，差中差 e／w | 無 | +0.0129 [-0.0042, +0.0369]／-0.0048 [-0.0453, +0.0360] |
| 非四視窗區 | 240/720 | 360/720 |
| CV `e_overall_HO` | 2.046%（等權） | count-weighted 全序列 1.464% |
| 原標籤 | — | 全部維持 |

## 7. 未完成事項與停止點

1. 2 項 hash GAP（§4）無法由現有資料補齊；若需補，應由 Round 5 擁有者提供當時的 `rank_calibration_tables.npz` 與 raw score 檔 hash 記錄。
2. 不含 FIT 門檻估計不確定性的 CI；若需要，需另設計（例如以 FIT 序列重抽估 θ），此處不做。
3. 單一 generator 的 e 型 ratio 因超越點稀少大多無法解讀，已在 A1 表標示。
4. 依指示在此停止：不啟動 Step 2、τ(m)、AP/VUS、新 fixture 或 R1/R5 原型。PR 維持 Draft，等待 Reviewer 再審。

## 8. 重現與檔案

```
python reviews/r6_erratum_1/r6_erratum1_check.py <round5_dir>/ result/ PROTOCOL.md reviews/r6_erratum_1/tables/
python reviews/r6_erratum_1/test_r6_erratum1.py reviews/r6_erratum_1/tables/     # 18 tests
```
（Round 5 目錄取自 PR #90 分支 `ddcb0b8` 的 `research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/`；覆核只需其中 runner、manifests、rank tables 與 66 個 `*_normal.npz`。）

- `reviews/r6_erratum_1/r6_erratum1_check.py` — 獨立覆核程式（含 hash/契約檢核、guarded I/O）
- `reviews/r6_erratum_1/r6_erratum1_lib.py` — 純函式（分類、CI、extended-real 區間）
- `reviews/r6_erratum_1/test_r6_erratum1.py` — 18 項測試（純函式 + 表格一致性）
- `reviews/r6_erratum_1/tables/` — `A1_*`、`A2*_*`、`A3_*`、`B1_*`、`B2_*`、`B3_*`、`REGRESSION_*`、`r6_erratum1_summary.json`

**運算足跡：** 本機 CPU 單程序（約數十秒）；0 encode、0 GPU、0 訓練、0 新資料、0 anomaly label。
