# H3 Addendum｜局部邊界偵測器（DEV-only）

**日期：2026-12-02｜狀態：探索性分析；非確認性結論**

## 摘要

本 addendum 檢驗三種局部偵測臂 `TILE_P`、`NUM_knn1_m4`、`BASE_P` 的 `DET_LOC` 與 `DET_TRIM`，使用 margin 0／8。偵測門檻為每個 held-out DEV base 以其餘五個 base 的 N0/N1 分數計算 LOBO 99.9 百分位，並以 strict `>` 判定。修補時，遮罩內維持原始分數，遮罩外使用現有 I1 `c̃` 分數、reference=`c`；沒有偵測觸發時維持原分數。數值臂使用既有 deterministic scorer 重算，未呼叫 encoder。

核心結果沒有顯示單一局部偵測器同時保住弱事件與強事件能力：

- WS 上 `DET_LOC_NUM_knn1_m4` 的弱召回最高（m=8：0.625），但強覆蓋僅 0.684、VUS-PR 0.553；相對 `OR_FULL_LMP_OEWK_m8_refc` 的弱召回差為 +0.208 `[+0.111,+0.319]`，強覆蓋差為 −0.316 `[−0.363,−0.268]`。
- `DET_TRIM_NUM_knn1_m4` m=0 的 VUS-PR 為 0.787，與 OR_FULL 的 0.790 接近；但弱召回為 0.500，強覆蓋為 0.888，分別低於 OR_FULL 的 0.417（弱召回較高）及 1.000（強覆蓋較低）。m=8 的 VUS-PR 降至 0.664。
- `DET_TRIM` 遮罩比 `DET_LOC` 更集中，通常提高遮罩 precision；margin 8 提高 mask recall，但 WS/S 均增加遠端超標點比例，且多數組合的 VUS-PR 下降。
- W-only `BASE_LMP` 弱召回為 0.500，OR_FULL WS 為 0.417。base 配對差 +0.083 `[−0.097,+0.361]`，區間跨 0；資料不足以判定兩者相等或不同。這是跨不同條件集合的描述性比較，不是條件層級因果比較。

## 範圍與定義

- **資料限制：** 6 個已曝光 DEV base；108 個 S／WS 事件條件，另有 36 個無 `c̃` 的 N0/N1/W/BEN 條件。僅讀取現有 DEV metadata、分數快取與已發布評估門檻。
- **執行限制：** 0 新 encode、0 訓練；未讀取、生成或解封 CONFIRM 資料、token 或標籤。數值臂以現有 deterministic numeric scorer 重算；沒有產圖或呼叫 encoder。
- **門檻：** 各 held-out base 的偵測門檻分別以其他五個 DEV base 的 N0/N1 分數池計算 99.9 百分位，strict `>`。逐 base 門檻範圍：`BASE_LMP` 0.0920–0.1051、`TILE_P` 0.1517–0.1613、`NUM_knn1_m4` 0.1724–0.2002、`BASE_P` 0.1334–0.1432。OR readout 使用相同 held-out 規則的 N0/N1 1% 評估門檻；既有 baseline 沿用已發布 LOBO 門檻。
- **`DET_LOC_X`：** X 的全部超標點各自向兩側擴張 margin，遮罩取聯集。
- **`DET_TRIM_X`：** 先找 `BASE_LMP` 超標連續段；只在段內含有 X 超標點時保留遮罩，遮罩取該段第一至最後一個 X 超標點再擴張 margin。沒有 X 支持的 LMP 段不保留在遮罩內。
- **分數修補：** 事件條件若有偵測觸發，遮罩內保留原始 readout 分數，遮罩外換成現有 `c̃` 分數（ref=`c`）；沒有觸發則整條保留原分數。偵測器本身不使用事件標籤。
- **統計單位：** 先在每個 base 內對條件等權平均，再以 6 個 base 計算平均與 95% base-bootstrap CI（10,000 draws，seed=`202612021003`）。完整逐條件值與配對差見 CSV；無多重比較校正。

## WS 絕對指標

下表為主要 `LMP_OEWK` readout 跨 6 bases 的平均值。`weak/strong coverage` 是事件本體超門檻比例；`shift inner64` 是 SHIFT128 強事件中央 64 點覆蓋；`far` 是排除所有事件 ±8 後的超門檻點比例。信賴區間見 `local_boundary_metric_summary.csv`。

| 偵測器臂 | m | 弱局部 AP | 弱召回@1% | 弱覆蓋@1% | 強局部 AP | 強覆蓋@1% | SHIFT inner64 | 聯合召回@1% | far | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DET_LOC × TILE_P | 0 | .938 | .556 | .484 | .685 | .583 | .018 | .556 | .008 | .561 |
| DET_LOC × TILE_P | 8 | .871 | .569 | .507 | .756 | .673 | .066 | .569 | .020 | .508 |
| DET_LOC × NUM_knn1_m4 | 0 | 1.000 | .597 | .485 | .682 | .575 | .088 | .597 | .004 | .620 |
| DET_LOC × NUM_knn1_m4 | 8 | 1.000 | .625 | .532 | .772 | .684 | .235 | .625 | .010 | .553 |
| DET_LOC × BASE_P | 0 | .841 | .556 | .520 | .890 | .877 | .587 | .556 | .030 | .602 |
| DET_LOC × BASE_P | 8 | .730 | .556 | .535 | .912 | .923 | .707 | .556 | .040 | .586 |
| DET_TRIM × TILE_P | 0 | .905 | .486 | .460 | .882 | .874 | .722 | .486 | .013 | .716 |
| DET_TRIM × TILE_P | 8 | .866 | .486 | .464 | .903 | .902 | .727 | .486 | .021 | .629 |
| DET_TRIM × NUM_knn1_m4 | 0 | .967 | .500 | .474 | .900 | .888 | .740 | .500 | .010 | .787 |
| DET_TRIM × NUM_knn1_m4 | 8 | .967 | .500 | .478 | .916 | .905 | .753 | .500 | .015 | .664 |
| DET_TRIM × BASE_P | 0 | .841 | .500 | .474 | .909 | .923 | .753 | .500 | .030 | .618 |
| DET_TRIM × BASE_P | 8 | .721 | .500 | .480 | .918 | .940 | .775 | .500 | .039 | .591 |

第二個 `BASE_P` readout 的 WS 弱召回（m=0／8 相同）依上述臂順序為：`DET_LOC` TILE .750／.750、NUM .806／.806、BASE_P .722／.722；`DET_TRIM` TILE .694／.694、NUM .708／.708、BASE_P .708／.708。其餘指標與 CI 見同一份 metric summary。

## S 絕對指標

S 條件沒有弱事件；下表仍為主要 `LMP_OEWK` readout 的跨 base 平均值。

| 偵測器臂 | m | 強局部 AP | 強覆蓋@1% | SHIFT inner64 | far |
|---|---:|---:|---:|---:|---:|
| DET_LOC × TILE_P | 0 | .679 | .581 | .019 | .004 |
| DET_LOC × TILE_P | 8 | .754 | .672 | .067 | .014 |
| DET_LOC × NUM_knn1_m4 | 0 | .678 | .575 | .089 | .000 |
| DET_LOC × NUM_knn1_m4 | 8 | .767 | .684 | .235 | .005 |
| DET_LOC × BASE_P | 0 | .893 | .879 | .585 | .022 |
| DET_LOC × BASE_P | 8 | .918 | .928 | .723 | .031 |
| DET_TRIM × TILE_P | 0 | .903 | .896 | .778 | .006 |
| DET_TRIM × TILE_P | 8 | .924 | .924 | .783 | .014 |
| DET_TRIM × NUM_knn1_m4 | 0 | .916 | .903 | .778 | .002 |
| DET_TRIM × NUM_knn1_m4 | 8 | .929 | .917 | .785 | .007 |
| DET_TRIM × BASE_P | 0 | .921 | .933 | .784 | .022 |
| DET_TRIM × BASE_P | 8 | .928 | .947 | .799 | .031 |

S 條件的 `BASE_P` readout 數值亦列於完整 metric summary；相較 LMP readout，主要趨勢相同。

## 遮罩品質

遮罩目標定義為真實強事件 span ±8。每種方法在全部事件條件均命中強事件本體（event-hit=1.000）；下表列 WS/S 的平均 mask precision／recall，95% CI 見 `local_boundary_mask_summary.csv`。

| 偵測器臂 | m | WS precision | WS recall | S precision | S recall |
|---|---:|---:|---:|---:|---:|
| DET_LOC × TILE_P | 0 | .620 | .463 | .893 | .465 |
| DET_LOC × TILE_P | 8 | .466 | .707 | .696 | .706 |
| DET_LOC × NUM_knn1_m4 | 0 | .541 | .338 | .897 | .339 |
| DET_LOC × NUM_knn1_m4 | 8 | .435 | .719 | .741 | .719 |
| DET_LOC × BASE_P | 0 | .540 | .891 | .639 | .892 |
| DET_LOC × BASE_P | 8 | .442 | .931 | .532 | .936 |
| DET_TRIM × TILE_P | 0 | .741 | .726 | .896 | .746 |
| DET_TRIM × TILE_P | 8 | .627 | .911 | .744 | .929 |
| DET_TRIM × NUM_knn1_m4 | 0 | .805 | .635 | .988 | .630 |
| DET_TRIM × NUM_knn1_m4 | 8 | .694 | .916 | .845 | .927 |
| DET_TRIM × BASE_P | 0 | .578 | .931 | .662 | .941 |
| DET_TRIM × BASE_P | 8 | .471 | .947 | .542 | .953 |

`DET_TRIM` 的 NUM 臂在 m=0 有最高 mask precision（WS .805、S .988），但 recall 分別只有 .635、.630；擴至 m=8 後 recall 升至 .916、.927，precision 降至 .694、.845。這是定位取捨，不是獨立測試集的偵測率估計。

## 配對比較

差值均為 treatment − control，先在 base 內等權平均。WS 的 `DET_TRIM_NUM_knn1_m4` 對照結果：

| 比較 | 弱召回差 [95% CI] | 弱局部 AP 差 [95% CI] | 強覆蓋差 [95% CI] | VUS-PR 差 [95% CI] | far 差 [95% CI] |
|---|---:|---:|---:|---:|---:|
| m=0 − OR_FULL LMP m=8 | +.083 `[+.028,+.139]` | −.033 `[−.067,−.006]` | −.112 `[−.234,−.026]` | −.003 `[−.070,+.064]` | +.006 `[+.002,+.012]` |
| m=8 − OR_FULL LMP m=8 | +.083 `[+.028,+.139]` | −.033 `[−.067,−.006]` | −.095 `[−.195,−.022]` | −.126 `[−.182,−.076]` | +.011 `[+.007,+.016]` |
| m=0 − OR_DET LMP m=8 | .000 `[.000,.000]` | +.250 `[+.108,+.393]` | −.081 `[−.151,−.022]` | +.185 `[+.130,+.247]` | −.035 `[−.046,−.026]` |
| m=8 − OR_DET LMP m=8 | .000 `[.000,.000]` | +.250 `[+.108,+.393]` | −.063 `[−.113,−.019]` | +.062 `[+.025,+.107]` | −.031 `[−.042,−.021]` |
| m=0 − BASE_LMP | −.167 `[−.250,−.083]` | +.343 `[+.127,+.573]` | −.112 `[−.234,−.026]` | +.213 `[+.132,+.298]` | −.046 `[−.055,−.036]` |
| m=0 − BASE_P | −.306 `[−.431,−.167]` | +.157 `[+.021,+.333]` | −.082 `[−.176,−.001]` | +.175 `[+.099,+.255]` | −.032 `[−.041,−.024]` |

另外，WS `DET_LOC_NUM_knn1_m4` m=8 相對 OR_FULL 的弱召回 +.208 `[+.111,+.319]`，但強覆蓋 −.316 `[−.363,−.268]`、VUS-PR −.237 `[−.272,−.209]`，far +.006 `[+.005,+.007]`。所有 detector × readout × margin 對既有 baseline、OR_FULL／OR_DET 的配對結果見 `local_boundary_paired_deltas.csv`；m=8−m=0 配對比較見 `local_boundary_margin_deltas.csv`。margin 8 在 6 個 LMP WS 臂均提高 far；VUS-PR 點估計均降低。

## 無 `c̃` 條件觸發

這 36 個 N0/N1/W/BEN 條件沒有 `c̃`，不會執行分數修補。下表為任何段觸發的條件數／比例；段數在 margin 擴張前統計。`DET_LOC` 計 X 超標連通段；`DET_TRIM` 計有 X 支持的 BASE_LMP 閘段，無支持閘段不保留在遮罩。

| 規則 | X 臂 | 有觸發條件 | 觸發段總數 | 平均段／條件 | 無支持 LMP 段 |
|---|---|---:|---:|---:|---:|
| DET_LOC | TILE_P | 23/36 (63.9%) | 47 | 1.31 | — |
| DET_LOC | NUM_knn1_m4 | 23/36 (63.9%) | 43 | 1.19 | — |
| DET_LOC | BASE_P | 12/36 (33.3%) | 28 | 0.78 | — |
| DET_TRIM | TILE_P | 7/36 (19.4%) | 7 | 0.19 | 21 |
| DET_TRIM | NUM_knn1_m4 | 6/36 (16.7%) | 6 | 0.17 | 22 |
| DET_TRIM | BASE_P | 8/36 (22.2%) | 19 | 0.53 | 9 |

DET_LOC 的觸發條件率在 W 子集（12 條件）為 TILE 11/12、NUM 12/12、BASE_P 5/12；DET_TRIM 分別為 3/12、3/12、3/12。上述都是以「強事件偵測器」為目標時計為非事件觸發的 DEV 描述值，不是一般部署假警率；逐條件段數與 raw 超標點數見 `local_boundary_no_ctilde_triggers.csv`。

## W-only 弱召回與 OR_FULL 比較

使用既有各臂 LOBO 1% 門檻，在 12 個 W-only 條件（每 base 2 個弱事件）先做 base 內平均：

| 方法 | 弱召回@1% [95% base-bootstrap CI] |
|---|---:|
| BASE_LMP | .500 `[.167,.833]` |
| BASE_P | .583 `[.333,.833]` |
| TILE_P | 1.000 `[1.000,1.000]` |
| NUM_knn1_m4 | 1.000 `[1.000,1.000]` |

`BASE_LMP` 在 SHIFT32／SPIKE4 分層分別為 .333 `[.000,.667]`／.667 `[.333,1.000]`；`BASE_P` 為 .500 `[.167,.833]`／.667 `[.333,1.000]`。TILE_P 與 NUM_knn1_m4 在兩個弱事件分層皆為 1.000。

比較目標 `OR_FULL_LMP_OEWK_m8_refc` 的 WS 弱召回為 .417 `[.153,.708]`。以六個 base 配對計算 W-only 減 OR_FULL 的差：

| W-only 方法 | 平均差 [95% CI] | 正／負 base |
|---|---:|---:|
| BASE_LMP | +.083 `[−.097,+.361]` | 1／2 |
| BASE_P | +.167 `[−.056,+.444]` | 2／1 |
| TILE_P | +.583 `[+.292,+.847]` | 5／0 |
| NUM_knn1_m4 | +.583 `[+.292,+.847]` | 5／0 |

因此，`BASE_LMP` 與 OR_FULL 的點估計不同（.500 vs .417），但 6-base paired CI 跨 0；這不構成「相等」的證明，也沒有足夠資料支持差異。兩者條件集合不同（W-only 的 12 條件 vs WS 的 72 條件），只應視為 base 配對描述性比較；完整 per-condition 數值見 `w_only_weak_recall_conditions.csv` 與 `w_only_vs_or_full_paired.csv`。

## 驗證、產物與限制

- 新分析共有 68,040 條逐條件 metric、2,592 條 mask 診斷、9,792 條與控制的配對差；數值分數 hash 共 144 條。門檻、輸入檔案 hash、執行限制及輸出 hash 見 `local_boundary_manifest.json`。
- 新分析重算既有 BASE／OR 方法的 summary，與原 `metric_summary.csv` 比較最大絕對差為 `9.05e-7`；基線摘要 parity 通過 `5e-5` 門檻。數值重建為 deterministic scorer，未做新 encode。
- 僅 6 個 base，bootstrap 無法補足樣本數；大量方法／指標比較沒有多重比較校正。結果限於已曝光 DEV 與現有快取，不可外推為正式部署效能。這些局部方法雖不使用事件標籤產生遮罩，但分數修補使用既有 I1 `c̃` 快取，仍不是完整部署驗證。
- 原 `H3_HEADROOM_REPORT.md` 未修改。

新增重現與資料產物：

- `analyze_local_boundary.py`：局部偵測器計算程式。
- `local_boundary_condition_metrics.csv`、`local_boundary_metric_summary.csv`：逐條件與彙總指標。
- `local_boundary_mask_diagnostics.csv`、`local_boundary_mask_summary.csv`：遮罩診斷與品質。
- `local_boundary_paired_deltas.csv`、`local_boundary_margin_deltas.csv`：配對控制與 margin 比較。
- `local_boundary_no_ctilde_triggers.csv`、`local_boundary_trigger_summary.csv`：無 `c̃` 觸發明細與彙總。
- `local_boundary_thresholds.csv`、`local_boundary_numeric_score_hashes.csv`、`local_boundary_input_hashes.csv`：門檻與重現證據。
- `w_only_weak_recall.csv`、`w_only_weak_recall_conditions.csv`、`w_only_vs_or_full_paired.csv`：W-only 回答及配對比較。
- `local_boundary_manifest.json`：分析設定與輸入／輸出 hash。
- `SHA256SUMS.txt`：H3 目錄交付檔案 SHA-256 清單（清單本身除外）。
