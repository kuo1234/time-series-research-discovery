# I96 R1｜Reviewer 勘誤 2（P1 解讀修正與 0-encode 補充對照）

基準：PR #97 HEAD `652cd67`。性質：**事後追加的離線重放**，全部 0 新 CLIP encode、0 training，沒有讀取 #94 或 i96 CONFIRM，也沒有改動任何封存結果。P1 的 `RESULTS.md`、表格與分數一律保留；本文件只追加修正與新對照。所有新臂都使用固定等權，沒有依標籤選擇權重或臂。

- 重放程式：[`erratum2/code/e2_replay.py`](erratum2/code/e2_replay.py)，在 kuo GB10 上讀 P1 的 float32 inference cache 與 `scoring_final/`，job `402aa6c8`，輸出另存於 `kuo:~/i96_r1/p1/erratum2_run/`。
- 表格程式：[`erratum2/code/e2_tables.py`](erratum2/code/e2_tables.py)，只讀已提交的 CSV，可在 study 目錄直接重跑。
- 結果檔在 [`erratum2/results/`](erratum2/results/)。

## E2-1｜V 在算術上就是兩個獨立 OEWK 格點的平均（修正「保留全局＋tile 表徵」）

`p1_match.py` 的 `INDEP_VIEW` 等於 `0.5·(kth_j min_r d_G + kth_j min_r d_T)`。`TINT_P`、`TILE_P` 則分別對同一個細化 global G 與 tile T 做 OEWK，使用相同的 eligibility、k=3 與 `0.5(1−cos)`。因此：

> V 的 token 格點 ≡ (TINT 格點 + TILE 格點)/2，只是在 top-25% row readout 之前融合。V 沒有任何聯合表徵或聯合記憶。

用 cache 直接核對 144 條件（[identity_checks.csv](erratum2/results/identity_checks.csv)）：
- V 格點相對兩支 OEWK 平均的最大 |Δ| 為 0。
- 投影後的 stitched 分數 0。
- 兩支重算分數相對 `TINT_P`/`TILE_P` 重放分數為 0/0。
- V 與 stitch 後的 raw 平均 `(TINT_P+TILE_P)/2` 則不同，最大 |Δ| 介於 0.0052–0.0141，因為 readout 是非線性的。

**修正：** P1 判定句「保留全局＋tile 表徵的增量」改為「保留全局與 tile 兩支 OEWK 分數在 readout 前的等權融合」。README §表中的 H-A5「全局＋tile 聯合記憶優於分數融合：部分成立」，依 P1 改判為**不成立**：V 已重現 JOINT 的增益，而 V 本身就是分數融合，只是融合位置和尺度不同。

## E2-2｜分數融合的 2×2：WS 的增益來自融合位置，W-only 偏好逐序列尺度

固定等權，2×2 = {原始距離、逐條件 robust_z} × {readout 前、stitch 後}：
- V：raw × readout 前（P1 原臂）
- `RAWFUSE_TINT = (TINT_P+TILE_P)/2`：raw × stitch 後
- `ZGRID_TINT = project((rz(TINT 格點)+rz(TILE 格點))/2)`：z × readout 前，rz 取整個條件的格點
- `ZFUSE_TINT`：z × stitch 後（P1 原臂）
- 另加 `RAWFUSE_P = (BASE_P+TILE_P)/2`

評估沿用 P1 evaluator 與 LOBO 門檻（[e2_eval_paired.csv](erratum2/results/e2_eval_paired.csv)）。

| 配對（WS VUS-PR） | 差 [95% base bootstrap]（正 base 數） |
|---|---|
| V − ZFUSE_TINT（P1 已見） | +0.0160 [+0.0078, +0.0244]（6/6 正） |
| 位置效應，raw：V − RAWFUSE_TINT | +0.0111 [+0.0053, +0.0173]（6/6 正） |
| 位置效應，z：ZGRID_TINT − ZFUSE_TINT | +0.0157 [+0.0071, +0.0247]（6/6 正） |
| 尺度效應，stitch 後：RAWFUSE_TINT − ZFUSE_TINT | +0.0049 [+0.0010, +0.0089]（5/6 正） |
| 尺度效應，readout 前：V − ZGRID_TINT | +0.0003 [-0.0017, +0.0024]（2/6 正） |

| 配對（W-only weak local AP） | 差 |
|---|---|
| V − ZFUSE_P | -0.0327 [-0.0665, -0.0021]（1/6 正） |
| 位置效應，raw：V − RAWFUSE_TINT | -0.0007 [-0.0084, +0.0064]（2/6 正） |
| 尺度效應，stitch 後：RAWFUSE_TINT − ZFUSE_TINT | -0.0244 [-0.0526, -0.0030]（1/6 正） |
| 尺度效應，readout 前：V − ZGRID_TINT | -0.0140 [-0.0307, -0.0011]（1/6 正） |

W-only 的其他差：V − ZFUSE_P 的 weak halo AP 為 -0.0247 [-0.0479, -0.0042]（1/6 正），VUS 為 -0.0132 [-0.0320, +0.0012]（2/6 正）。

**解讀：**
- 在含強異常的 WS 中，V 相對 z 融合的 VUS 增益主要來自「readout 前融合」，與尺度無關。
- 在最乾淨的 W-only 中，逐序列 robust_z 的分支加權較好，融合位置幾乎無影響。
- 所以 P1 的「全局＋tile 增益」取決於條件，而且只是分數融合的工程選擇。

**附帶發現：** `ZGRID_TINT` 在 S/WS 序列的非事件點誤報率（名目 1% LOBO）高達 62.7%（WS）與 71.0%（S），但在 W 只有 1.2%。格點層級的逐序列正規化，在強異常造成的壓縮下會失效（見 E2-3）。這一臂只用來拆解排序指標，不可作為方法候選。

## E2-3｜Gap 章節修正：事件專屬抬升存在；和 N0 比較被強異常造成的整體位移混雜

P1 `RESULTS.md`「Gap：正常也會抬升」以 `Projected − aligned N0` 推論「沒有共同的事件專屬分數抬升」。**這個推論不成立。** 改在同一序列內比較事件和自己的 halo／背景（[gap_within_series.csv](erratum2/results/gap_within_series.csv)，projected gap，逐 base 平均）：

| 條件 | 事件 − 參照 | 平均 | 範圍 | 正 base |
|---|---|---:|---|---:|
| WS | weak − weak_halo | +0.00160 | [-0.00010, +0.00269] | 5/6 |
| WS | weak − background | +0.00153 | [+0.00069, +0.00253] | 6/6 |
| WS | strong − strong_halo | +0.00319 | [+0.00134, +0.00426] | 6/6 |
| WS | strong − background | +0.00305 | [+0.00125, +0.00502] | 6/6 |
| S | strong − strong_halo | +0.00307 | [+0.00208, +0.00408] | 6/6 |
| S | strong − background | +0.00306 | [+0.00164, +0.00499] | 6/6 |
| W | weak − weak_halo | +0.00029 | [-0.00091, +0.00118] | 4/6 |
| W | weak − background | +0.00034 | [-0.00119, +0.00189] | 5/6 |

背景相對同位置 N0 的位移（[gap_shift_vs_N0.csv](erratum2/results/gap_shift_vs_N0.csv)）：W -0.00012（3/6 為負）、S -0.00287（6/6）、WS -0.00271（6/6）。只要序列含強異常，整條序列的 gap 就會一起下降，`minus_aligned_N0` 因此把這個位移和事件效應混在一起。

**壓縮檢查：** 定義 κ = ptp(detrend(x_cond)) / ptp(detrend(x_N0 of same base))，即 OWN min-max 對正常段的壓縮倍數（[own_kappa.csv](erratum2/results/own_kappa.csv)）。S/WS 的 κ 平均 4.84；W 約 1.07。在 S/WS 共 108 條件上，κ 與背景 gap 位移的 Spearman 為 -0.82（base 內排序 -0.84）。分強異常類型：
- `SPIKE4_a5`：-0.74（base 內 -0.51）
- `SHIFT128_a3`：-0.29（base 內 -0.17）

這和 R3 的 OWN 壓縮機制一致，但只是相關證據；長 shift 內的劑量反應很弱，一部分相關來自強異常類型本身（[kappa_gap_corr.csv](erratum2/results/kappa_gap_corr.csv)）。這裡的 κ 需要同一 base 的 N0，因此不是 label-free 指標。

**修正後陳述：** shared-token gap 在強事件上有一致的序列內抬升（S、WS 皆 6/6，約 +0.003）；WS 弱事件大多為正；乾淨的 W-only 接近零。抬升幅度小，而且沒有轉成排序增益（WS VUS J−I −0.0002），所以停止 shared-token 候選的結論不變。

## E2-4｜操作點：P1 的 recall／覆蓋比較是在不同的實際誤報率下做的

同一批 W/S/WS 序列的非事件點誤報率（名目 1%、LOBO；[insample_far.csv](erratum2/results/insample_far.csv)）因臂而異。例如 WS：`ZFUSE_P` 3.95%、`ZFUSE_TINT` 4.14%、J 1.88%、V 2.22%、`TILE_P` 1.01%、`BASE_P` 4.41%。

改為**逐序列對齊誤報率**再比：每條序列、每個臂，取非事件點（±8 外，和 evaluator 的 far_point 同一集合）分數的 99 百分位為門檻，實測 far_point 介於 0.99%–1.06%。這個門檻用標籤定義負樣本，只能作描述性的排序檢查，不能部署（[e2_matched_far_paired.csv](erratum2/results/e2_matched_far_paired.csv)、[levels](erratum2/results/e2_matched_far_levels.csv)）。

| 配對（相同序列內 1% FAR） | 差 [95%]（正／負 base） |
|---|---|
| WS J−I strong coverage（P1 原報 −0.0323） | +0.0041 [+0.0011, +0.0077]（5 正／1 負） |
| S J−I strong coverage | +0.0050 [+0.0002, +0.0109]（4 正／1 負） |
| WS J−I weak recall | +0.0417 [+0.0000, +0.0972]（2 正／0 負） |
| WS J−I weak coverage | +0.0052 [-0.0009, +0.0113]（3 正／1 負） |
| W J−I weak coverage | -0.0052 [-0.0104, +0.0000]（0 正／2 負） |
| WS J−ZFUSE_P weak recall（P1 原報 −0.1111） | +0.1111 [+0.0417, +0.1806]（4 正／0 負） |
| WS J−ZFUSE_P weak coverage | +0.0286 [+0.0165, +0.0443]（6 正／0 負） |
| WS J−ZFUSE_P strong coverage | +0.0015 [-0.0043, +0.0087]（3 正／3 負） |
| W V−ZFUSE_P weak coverage | -0.0130 [-0.0260, -0.0026]（0 正／3 負） |
| WS TILE_P−V weak recall | +0.0833 [+0.0278, +0.1528]（4 正／0 負） |
| WS TILE_P−V strong coverage | -0.0318 [-0.0624, -0.0092]（0 正／6 負） |

**修正：**
1. P1 所報「J−I 強覆蓋 −0.0323，六個 base 皆負」，是門檻從 N0/N1 轉移到含強異常序列時的偏差。對齊誤報率後，差為 +0.004。
2. 「兩個 score fusion 的 weak/joint recall 1.0、強覆蓋更高」，是因為它們在 WS 序列中以約 2 倍的誤報率運作。對齊後，WS 的 weak recall 與 coverage 改為 J/V 高於 z 融合；W-only 仍是 `ZFUSE_P` 的 coverage 略高。
3. 相同誤報率下，WS 弱事件 recall 最高的是 **`TILE_P` 單支**（0.917，J 0.875，V 0.833，`ZFUSE_P` 0.764，`BASE_P` 0.500）。代價是強覆蓋最低（0.641，`BASE_P` 0.698）。

## 對 P1 判定的影響

- **停止 shared-token 候選：維持。**
  - 排序指標（AP/VUS）J−I ≈ 0。
  - 對齊誤報率後，J−I 在 WS 只有小幅正值（weak recall +0.042，僅 2 base 為正），在 W-only 為負。
  - 弱事件偵測上，`TILE_P` 單支優於 J。
- **需改寫的句子：**
  - 「保留全局＋tile 表徵的增量」改為「readout 前的兩支分數融合，在含強異常的條件下 VUS 較高；在 W-only 劣於逐序列 z 融合；沒有證據需要聯合表徵」。
  - 「沒有共同的事件專屬分數抬升」改為 E2-3 的修正後陳述。
  - 「J 降低強事件覆蓋」改為「在 LOBO 門檻下較低；對齊實際誤報率後不再存在」。
  - 「fusion recall 1.0／強覆蓋更高」須加註實際誤報率。
- 6 個 base 的 bootstrap 只作描述，同時並列正負 base 數。

## 值得保留的觀察（不在本輪執行，需 Reviewer/Owner 決定）

1. **強異常造成的整體分數位移會破壞門檻轉移。**
   - κ 與 gap 位移強相關。
   - 同一名目門檻下，各臂在 WS 的實際誤報率相差 2–4 倍；格點層級 z 正規化甚至到 60–70%。
   - 這是一個 pipeline 內生的情境變數，與 #94 的尺度主權問題、以及「門檻依情境而變（τ(c)）」的框架相接。
   - 最小下一步（0 encode）：在既有 P1 與 #94 分數上，檢查 label-free 的壓縮指標（例如 #94 的 ratio_q）能否預測序列內的分數位移，以及 τ(κ) 能否把實際誤報率拉回名目值。
   - 文獻新穎性未查。Round 5 曾以 phase 條件化校準拉低 AP，需注意門檻條件化只影響門檻型指標。
2. **在強異常共存下救回弱事件，靠的是 tile 的時間跨度，不是融合。** `TILE_P` 單支在相同誤報率下 weak recall 最高，與 E-CAUSE「token 時間跨度」的歸因一致。tile／event-length matching 已被判定為新穎性不足，數值 kNN 也常勝出，因此只能作為 #94 的已知元件。
3. **評估慣例。** 往後含強異常的 fixture，報告 recall／coverage 時應並列序列內非事件誤報率或相同誤報率比較；事件效應應以序列內對照為主，不以 aligned N0 為主。

CONFIRM 維持封存；PR 維持 Draft，等待 Reviewer。
