# I102｜Temporal Evidence Attribution：ViT4TS 的 Halo 從哪裡來

> **追加（I1，Owner 授權）**：固定 renderer 的事件移除介入已執行，共 2,289 張 global encode，契約見 [PROTOCOL_I1.md](PROTOCOL_I1.md)（`7c6414f`，在 encode 前提交）。下表中「memory／reference」一列由「未識別」更新為「已識別、次要」。結果見 [§2.6](#26-i1固定-renderer-的四項分解)。原文其餘部分保留。

Issue #102。起點 main `3d2465b`。契約見 [PROTOCOL.md](PROTOCOL.md)（`a9cdd54`，在任何標籤彙總之前提交），偏離見 [DEVIATIONS.md](DEVIATIONS.md)。

- 預算：0 新 CLIP encode、0 render、0 訓練，只用 CPU 重放 #97 P1 token cache。
- 唯讀釘選：#101 `b6bf5a5`、#99 `954ffb3`。
- 資料全是已曝光的 DEV（6 base × 24 條件），結果屬**探索性**；CONFIRM 未解封。

## 結論

| 問題 | 判定 |
|---|---|
| 強事件旁的高分（Halo）主要來自哪裡？ | **`IN_WINDOW_CONTEXT_IDENTIFIED`**：同一時間點、同一像素內容下，含強事件的 view 比不含的 view 高 +7.0／+5.0／+3.2 IQR（距離 8–60／60–120／120–240），6/6 base 同號。context 受限的 TILE 支近乎 0（+0.2／0.0／0.0）。 |
| renderer（全域 min-max）？ | **不是 halo 來源，是反向抵銷**：不含強事件的 view 全面被壓低 −1.1～−2.9 IQR。淨 halo ＝ 視窗內 context 抬升 − 全域壓縮。 |
| memory／reference？ | **調整幅度，不是來源**：M0 與 OEWK 的 context DiD 相近（+5.0 vs +7.0）。M0 halo 較小，主因是全域壓縮較深（遠背景 −2.6 vs −1.1）。允許重疊 view 當 reference（ALLJ）只把 DiD 降到 +5.6。原始 query × reference token 交換因 renderer 不一致而不可解讀（交互作用約 −22 IQR）。**I1 後**：reference 污染 R 為 +0.08／+0.14／+0.23（H1／H2／H3，6/6 base 為正），只占 query 項的 1%–22%，判定**已識別、次要**；交互作用降到 −0.12。 |
| **I1 四項分解**（LMP_OEWK，H1） | 原 halo +5.03 ＝ renderer −1.34 ＋ query context **+6.41** ＋ reference +0.08 ＋ 交互作用 −0.12。query 項占事件效果的 100%，6/6 base。弱事件局部對比的損失（SAME 4.05 → 2.27）也幾乎全部來自 query 側：只換 reference 時為 4.61，只換 query 時為 2.31。 |
| overlap／readout？ | **只是傳遞**：stitch 平均把含事件 view 的抬升帶到 ±240。距強事件 8–60 點的超門檻點，只有 30% 有任何不含事件的 view 可用，所以 min／median／挑 view 原理上救不了最近的 halo。 |
| 弱事件 | 在 WS 中，LMP 的 weak hit 上升（W 0.33 → SAME 0.92），但局部對比下降（4.05 → 2.27）。**WS 的 weak recall 含 halo 加分**，不是局部證據。 |
| 方法候選 CWD（事後設計） | 可識別（跨視窗差異 R² ≈ 0.33，6 fold 的 β 0.0227–0.0249），但作為 readout **劣於既有 ZFUSE／TILE／overlap-min**。**不建議發展**。 |

**一句話**：在這個 fixture 上，ViT4TS 的 halo 是 CLIP 視窗內 self-attention 把強事件「寫進」同視窗其他 token 的結果，再被重疊平均傳開；renderer 壓縮與 memory 只改變它被抵銷多少。這補上了 #101 `MECHANISM_NOT_FULLY_ISOLATED` 中「時間支援」的具體成分。但能用的對策（縮短 token 的 context，例如 tile）是 #97 已知的元件，本輪沒有新方法。

![fig](results/fig_tea_mechanism.png)

**圖**：
- (a) 淨 halo：同 base，c 對 c⁻（強事件移除）的 stitched 差，以 N0 IQR 為單位。
- (b) 視窗內 context 的 difference-in-differences。
- (c) 逐 view 的 v_c − v_c⁻：含強事件的 view（E，實線）與不含的 view（NE，虛線）。

## 1. 資料與完整性

- **token**：#97 P1 cache（`kuo:~/i96_r1/p1/run/tokens`，144 檔）。`cache_manifest.json` sha256 `a0e82d49…`，`plan.json` `c9591402…`；逐檔核對 SHA-256。
- **配對**：S → N0、WS → W|weak。fixture 是加法注入，所以 c 與 c⁻ 只差強事件。
- **強事件**：SPIKE4_a5、SHIFT128_a3 × SAME／NEAR／FAR（間距 24／120／300 點）；弱事件：SPIKE4_a0.4、SHIFT32_a0.4。共 108 個配對。
- **parity**（`tests/test_tea.py`，6 passed）：
  - query＝reference 時，`LMP_OEWK`／`LMP_M0` 與 vendor `arms()` 的 stitched 分數差 ≤ 4e-17，與 SA `BASE_LMP`／`M0_LMP` 逐值相同。
  - `BASE_P`／`TILE_P`／`JOINT_P` 對 P1 replay 的差 ≤ 8e-8。
- **per-window 向量**（疊合前）：`results/factorial/*.npz`。每 base 396 陣列，6 檔共 39 MB，雜湊在各 `log_*.json`。重做 Phase 1／2 不需要 12 GB cache。
- **與上游 VLM4TS 的差異**：上游還有 EWMA 平滑與 μ+zσ 門檻。本輪沿用 i94 契約（stitch 之後不平滑；門檻 = 其他 5 base 的 N0/N1 pooled，strict `>`）。

## 2. 機制證據（Phase 1，[`results/phase1/summary_all.csv`](results/phase1/summary_all.csv)）

區域以強事件距離 d 定義：H1 8–60、H2 60–120、H3 120–240、FAR > 240，並排除弱事件 ±8。單位是同 base N0 stitched 分數的 IQR。先 base 內平均，再跨 base 平均，括號為正／負 base 數（n=6）。

### 2.1 淨 halo（A，`level_c − level_p`）

| 臂 | H1 | H2 | H3 | FAR |
|---|---:|---:|---:|---:|
| LMP_OEWK（原 ViT4TS） | **+5.03 (6/0)** | +1.98 (5/1) | −0.18 (3/3) | −1.12 (0/6) |
| LMP_M0 | +1.97 (5/1) | −0.40 | −1.89 | −2.50 |
| BASE_P（只有 P 尺度） | +3.14 (6/0) | +0.96 | −0.60 | −1.15 |
| TILE_P | −0.57 (0/6) | −2.06 | −2.04 | −1.94 |

在 LOBO 門檻下，LMP_OEWK 有 51% 的 H1 點越線；強事件移除後同一批點只有 9%。

### 2.2 視窗內 context（B2，renderer 自洽的 DiD）

C(t) = [含強事件 view 的平均 − 不含的 view 的平均]，取同一時間點。用 c 的 C(t) 減去同 view／同 t 在 c⁻ 的 C(t)，以扣除 view 位置與 patch 相位的固定差。

| 臂 | H1 | H2 | H3 | 弱事件點 |
|---|---:|---:|---:|---:|
| LMP_OEWK | **+6.97 (6/0)** | **+4.99 (6/0)** | **+3.23 (6/0)** | +3.31 (6/0) |
| LMP_M0 | +4.98 (6/0) | +3.34 (6/0) | +2.12 (6/0) | +2.05 (5/1) |
| BASE_P | +5.14 (6/0) | +3.48 (6/0) | +2.11 (6/0) | +1.72 (5/1) |
| JOINT_P | +2.31 (6/0) | +1.48 (6/0) | +0.79 (6/0) | +0.66 (5/1) |
| **TILE_P** | **+0.21 (5/1)** | −0.00 | −0.04 | +0.01 |
| LMP_OEWK，ALLJ（允許重疊 reference） | +5.58 (6/0) | +4.20 (6/0) | +3.04 (6/0) | +1.80 (5/1) |

- 預先聲明的「context 已識別」條件全部滿足：H1–H3 都 > 0、6/6 base、TILE 明顯較小。
- 抬升隨與事件的像素距離遞減（圖 c：8–32 點 +7.4，128–240 點 +2.1），但整個 240 點視窗都受影響。這與 ViT 全域 self-attention 一致；L/M pooling 半徑 ≤ 3 patch、bilinear 只有 16 px，都解釋不了 120–240 點的抬升。
- 不含事件的 view 的變化全是負值（−1.1～−2.9），對應全域 min-max 壓縮。
- SPIKE4（4 點）與 SHIFT128（128 點）的 DiD 幾乎相同（H1 +7.06／+7.14，[`summary_by_type.csv`](results/phase1/summary_by_type.csv)）：context 項不隨事件長度放大。
- 淨 halo 的差異主要來自壓縮：SPIKE4 的遠背景 −2.19、SHIFT128 −0.32。這解釋了 #101 中 halo 誤報以 SHIFT128 最多（7.6%）。
- 歸因限制：attention 與 L/M pooling 在 P1 cache 裡無法再拆（兩者都在 global 支）。但 BASE_P（無 L/M）DiD 仍為 +5.1，所以 pooling 不是必要條件。這與 E-CTX（#53）「無 attention 時 drift 為 0」的結果方向一致，但本輪沒有重做 attention 介入。

### 2.3 token 交換的 2×2（A：Q／R／I）——不可解讀，照實報告

以 c⁻ 的 reference 打分 c 的 query（或反之），LMP_OEWK 在 H1 得到 Q = +14.3、R = +13.2、I = −22.4，6/6 base。原因是單一交換格把被壓縮的 token 拿去與未壓縮的 token 比，量到的是 renderer 不一致。因此「reference 污染」無法從這個 cache 識別，需要固定 renderer 的介入（§5 I1）。

### 2.4 readout（D）

LMP_OEWK、LOBO 門檻下：

- H1 的超門檻點只有 30% 至少被一個不含事件的 view 覆蓋。這些點中，96% 若只平均不含事件的 view 就會降到門檻以下。
- H2／H3 分別有 73%／89% 的超門檻點有可用的不含事件 view。
- 所以「挑 view／min／median」這類 readout 原理上只能處理 60 點以外的 halo，處理不了最近、誤報最多的 H1。

### 2.5 弱事件（E，LMP_OEWK，LOBO 門檻）

| | W | WS SAME | WS NEAR | WS FAR |
|---|---:|---:|---:|---:|
| weak hit | 0.33 | 0.92 | 0.54 | 0.42 |
| 峰值（IQR） | 4.39 | 7.75 | 5.44 | 4.74 |
| 局部對比（峰值 − 周圍 16–64 點中位數） | 4.05 | **2.27** | 3.83 | 4.83 |

共享視窗時，弱事件的峰值被 context 抬高，周圍抬得更多：hit 增加，局部可分性下降。WS 的 weak recall（含 #101 Sliding 的 +.205）應與 local AP／局部對比並列解讀。只有 FAR（不共享視窗）的對比上升，來自全域壓縮讓周圍更低。

### 2.6 I1：固定 renderer 的四項分解

**設計**：c̃ 是把 c 的 `Own` 擬合參數（detrend 線、min、max）套到 c⁻ 上：renderer 與 c 完全相同，只少了強事件。

**完整性**：
- 108 條 c 以 `Own()` 重繪，影像雜湊與 P1 逐張相同（[`render_parity.json`](results/i1/render_parity.json)）。
- encode smoke（重編 c 本身）與 cache max|Δ| = 0。
- 共 2,289 張（＝ 上限），帳見 [`ledger.jsonl`](results/i1/ledger.jsonl)。
- per-window 向量在 `results/i1/factorial/`（15 MB）；1.8 GB token 留在 `kuo:~/i102/out/i1/tokens`。

**分解**：s(c,c) − s(c⁻,c⁻) = REND [s(c̃,c̃) − s(c⁻,c⁻)] ＋ Q [s(c,c̃) − s(c̃,c̃)] ＋ R [s(c̃,c) − s(c̃,c̃)] ＋ I。

結果見 [`i1_summary.csv`](results/i1/i1_summary.csv)，單位 N0 IQR，括號為正／負 base：

| 臂 | 區域 | 原 halo | REND | **Q** | R | I |
|---|---|---:|---:|---:|---:|---:|
| LMP_OEWK | H1 | +5.03 | −1.34 (0/6) | **+6.41 (6/0)** | +0.08 (6/0) | −0.12 |
| | H2 | +1.98 | −1.29 | **+3.25 (6/0)** | +0.14 (6/0) | −0.11 |
| | H3 | −0.18 | −1.40 | **+1.05 (6/0)** | +0.23 (6/0) | −0.06 |
| | FAR | −1.12 | −1.48 | 0 | +0.35 (6/0) | 0 |
| LMP_M0 | H1 | +1.97 | −2.73 | +5.55 | +0.44 | −1.29 |
| BASE_P | H1 | +3.14 | −1.37 | +4.55 | +0.06 | −0.09 |

**依預先聲明規則**：
- **query context 主導**：在 H1–H3，Q 占 (Q+R+I) 約 100%，6/6 base。
- **reference 污染已識別但次要**：R > 0，6/6 base，但 |R| < 0.25|Q|。R 在 FAR 最大（+0.35）：含事件的 reference view 讓遠處正常 token 稍難匹配，與 halo 無關。
- **renderer**：在 halo 與 FAR 都是幾乎等量的負值（約 −1.3 至 −1.5）。這是全域、與距離無關的壓縮。
  - SPIKE4（−2.1～−2.3）比 SHIFT128（−0.5～−0.6）深得多。
  - 兩者的 Q 相近：H1 分別為 +6.0 與 +6.8。
- **一致性**：固定 renderer 的 DiD（c vs c̃）在 LMP_OEWK 為 +6.51／+4.82／+3.47，6/6 base，重現 Phase 1 B2 的 +6.97／+4.99／+3.23。
- **交互作用**：I 從 Phase 1 單純交換的約 −22 降到 −0.12，確認 Phase 1 的大交互作用是 renderer 不一致的假象。
  - M0 的 I = −1.29 較明顯：query 與 median memory 同時含事件時，效應會部分相消。

**弱事件**（WS，LMP_OEWK，局部對比；[`i1_summary_ws_pos.csv`](results/i1/i1_summary_ws_pos.csv)）：

| 位置 | W（c⁻） | 只換 renderer（c̃） | 只換 reference（q=c̃, r=c） | 只換 query（q=c, r=c̃） | WS（c） |
|---|---:|---:|---:|---:|---:|
| SAME | 4.05 | 4.68 | 4.61 | **2.31** | 2.27 |
| NEAR | 4.05 | 4.75 | 4.67 | **3.85** | 3.83 |
| FAR | 4.05 | 4.89 | 4.83 | 4.89 | 4.83 |

共享視窗時，弱事件的可分性損失幾乎全部來自 query tokens 內的強事件 context。reference 污染不是遮蔽來源；全域壓縮反而讓對比略升。

## 3. 方法探索（Phase 2，事後設計，D2）

**CWD（cross-window context deconvolution）**：

- 假設 v_i(t) = a(t) + g_i(t)，a(t) 是所有覆蓋 t 的 view 共有的局部證據，g_i(t) 是 view i 其他內容帶來的 context 項。
- 同一 t 的跨 view 差異只含 g。以 TILE 的 robust-z 超額作為 context-free 的「熱度」，g_i = β·核加權熱度（排除 |p′−p| ≤ margin）。
- 只用其他 5 base 的無標籤序列，以最小平方擬合 β、核寬與 margin，最後 stitch(v − ĝ)。

**識別**：可重現。6 個 fold 的 β 為 0.0227–0.0249，核寬都選到網格上界 240（等於近乎視窗等權），margin 都是 8。跨 view 差異的 R² 為 0.31–0.35。核寬落在網格邊界，表示 context 項接近整窗偏移。

**效果**（[`paired_budget.csv`](results/phase2/paired_budget.csv)、[`paired_legit.csv`](results/phase2/paired_legit.csv)；WS，base 配對，n=6）：

| 方法 | 匹配 1% FP 預算 oracle：weak hit | strong coverage | 合法門檻：weak local AP | VUS-PR | W：weak local AP |
|---|---:|---:|---:|---:|---:|
| LMP（原 ViT4TS） | 0.278 | 0.738 | 0.624 | 0.574 | 0.968 |
| CWD | 0.458 | 0.711 | 0.806 | 0.585 | 0.917 |
| OVL_MIN（不新） | 0.514 | 0.764 | 0.748 | 0.666 | 0.967 |
| ZFUSE（LMP+TILE） | 0.667 | 0.680 | 0.837 | 0.669 | 0.957 |
| TILE_P | 0.917 | 0.639 | 0.858 | 0.689 | 0.844 |
| LMP_DIFF1（#99 數值融合） | 1.000 | 0.693 | 0.631 | 0.653 | 0.789 |

**CWD 與其他方法的配對差**：

| 對照 | 指標 | 差 [95%] | 正／負 base |
|---|---|---|---|
| CWD − LMP | weak hit | +0.181 [+0.056, +0.389] | 5/0 |
| CWD − LMP | strong coverage | −0.027 | — |
| CWD − LMP | WS weak local AP | +0.183 | 4/2 |
| CWD − LMP | W weak local AP | −0.051 | 0/4 |
| CWD − LMP | W VUS | −0.086 | — |
| CWD − ZFUSE | weak hit | −0.208 [−0.375, −0.028] | — |
| CWD − ZFUSE | WS VUS | −0.084 | 0/6 |
| CWD − OVL_MIN | weak hit | −0.056 | — |
| CWD − OVL_MIN | strong coverage | −0.053 | — |

**判定**：CWD 相對原 LMP 有局部改善，但在弱定位與 VUS 上被既有 ZFUSE／TILE 支配。整體上也沒有勝過不新的 overlap-min。數學上，CWD 的 stitched 結果等於「LMP 減去 TILE 熱度的 center-surround 平滑」，屬於結構化分數融合。**停止，不發展為方法。**

**門檻備註**：合法 LOBO 門檻只用 10 條正常序列，跨 base 異質很大（例如 LMP 在 N0 的 FAR 為 6.3%、在 N1 為 0%）。所以主要比較放在匹配 FP 預算的 oracle 與門檻無關的 AP／VUS。

## 4. 文獻與新穎性

完整筆記見 [literature/LITERATURE_NOTES.md](literature/LITERATURE_NOTES.md) 與 [literature_i102_sources.csv](literature/literature_i102_sources.csv)。2026-12-01 初查，非系統性回顧；標註了全文、程式、摘要或未取得。

- **官方 ViT4TS／VLM4TS（全文＋程式）**：
  - 全域 detrend + min-max 後以固定 y 軸繪製，**不是**逐視窗正規化。
  - overlap 是平均，之後接 EWMA 與 μ+zσ 門檻；sliding 局部門檻已在程式中（預設關閉）。
  - 本輪的 renderer 結論與此一致。
- **Disjoint or Overlapping?（2606.09874，全文）**：只研究重建誤差的 overlap 平均與 stride，沒有 halo、遮蔽、反事實或 context 排除。
- **VETime（摘要＋程式）**：使用不重疊 chunk，沒有 overlap 聚合。
- **Time-RCD（摘要＋程式）**：做視窗內相對 context 差異；其限制「異常被吸進 reference」恰為本題的鏡像。
- **已有、不新**：
  - mean／median／min／max／harmonic overlap；
  - 位置加權；
  - sliding 門檻；
  - leave-event-out 重打分（MMA Dynamic Anomaly Filtering）；
  - 同一位置跨 tile 預測不一致的診斷（Buglakova et al., ICCV 2025）；
  - 統計上的 swamping／masking 概念；
  - 抑制 attention context（AnomalyCLIP V-V attention）。
- **可能的增量（未證明不存在）**：在已讀文獻中，沒有看到對視覺式 TSAD 的 halo 做「renderer 自洽的同時間點跨視窗 DiD」歸因，也沒有看到「視窗內 context 抬升 − 全域壓縮抵銷」的雙因子描述。這是**實證診斷**，不是方法。CWD 的運算元屬於融合，新穎性風險高。

## 5. 若要繼續：最小 encode 介入計畫（未執行，需另行授權）

| 代號 | 介入 | 回答 | 成本 |
|---|---|---|---|
| **I1** | 用 c 的 `Own.fit` 參數 `apply` 到 c⁻（同 renderer、移除事件像素），只編 global | reference 污染 vs query context 的乾淨 2×2；renderer 不一致消失 | 6 base × 18 = 108 條 × 21 張 = **2,268 張** |
| I2 | 遮蔽視窗內事件欄（空白），label-free 版本遮 TILE 熱區 | 直接量 g_i，驗證 CWD 的加法假設 | 約同 I1 |
| I3 | 最後數層 attention 改 V-V／限制在 60 欄內 | attention vs L/M pooling | 需改 forward；#77 E-READ 顯示 identity attention 有代價 |

建議順序：只有在需要論文層級的「reference 污染」量化時才做 I1。方法上不建議再開 readout 類候選。

**更新**：I1 已執行（§2.6）。I2／I3 仍未執行。I3 是剩下唯一能把 attention 與 L/M pooling 再拆開的介入；不過 BASE_P（無 L/M）的 Q 仍有 +4.55，所以 pooling 不是必要條件。

## 6. 建議

1. **把 #101 的 `MECHANISM_NOT_FULLY_ISOLATED` 更新為**：halo ＝ 視窗內 context 抬升（主要成分，TILE 對照下消失）× overlap 平均傳遞，被全域 renderer 壓縮部分抵銷；memory 規則與重疊排除只改變幅度。I1 進一步顯示 reference 污染為正但次要（約 Q 的 1%–22%），弱事件遮蔽也來自 query 側 context。
2. **評估規約**：含強事件共存的 WS weak recall 必須並列 weak local AP 或局部對比，並依 SAME／NEAR／FAR 分層。共享視窗時 hit 會被 context 抬高。
3. **方法**：不發展 CWD 或任何 readout／min／median 變體。要減少 halo，有效的是縮短 token 的 context（tile／短支援數值分支），這是 #97／#99 已知的元件。是否值得作為論文主張，取決於能否超越 ZFUSE／LMP_DIFF1；本輪證據不支持。
4. 本輪結果只有 6 base，同時用於機制分析與事後評估，不能作為確認。

## 7. 限制

- 只有 6 DEV base（P1 cache）、2 種強事件 × 3 位置、2 種弱事件；bootstrap 只作描述。
- B2 假設 view 位置效應在 c 與 c⁻ 間相同；P1 的 4 種 patch 相位都在同一組 view 內，夥伴扣除可去掉固定差，但不保證高階交互為 0。
- 「context」包含 attention 與 L/M pooling 的合併效應；P 尺度的對照只能說 pooling 非必要。
- CWD 的 β／核在 grid 邊界（λ = 240），未擴大網格；方法已停止，不再調。
- 沒有使用 SA 30 base 擴大（沒有 per-window 資料）；沒有真實資料。

## 8. 重放

見 [REPLAY.md](REPLAY.md)。
