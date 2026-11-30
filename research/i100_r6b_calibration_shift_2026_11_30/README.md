> **勘誤（2026-11-30，Reviewer 6115017674）**：Phase B 的 fold 契約、α=2% 事後目標與「oracle 前緣」的定義已修正，A／C 的解讀已限縮；見 [reviews/R6B_REVIEW_ERRATUM_1.md](reviews/R6B_REVIEW_ERRATUM_1.md)。以下原文保留不變。

# I100 R6-B｜Normalization-induced Calibration Shift：ViT4TS 門檻轉移的識別結果

Issue #100。起點 main `3d2465b`。執行契約 [PROTOCOL.md](PROTOCOL.md) 在任何以標籤定義的計算之前提交（`b086d73`）；偏離記錄在 [DEVIATIONS.md](DEVIATIONS.md)。0 新 CLIP encode、0 GPU、0 訓練；CONFIRM 維持封存。所有資料都是已曝光 DEV，結果屬**探索性**。

## 結論

| 問題 | 判定 |
|---|---|
| A. 強異常共存時，背景分數與門檻轉移發生了什麼？ | **`HALO_DOMINATED`**：遠離事件的背景被壓**低**；多出來的誤報幾乎全落在強事件 ±240 的 halo 內。halo 來自 scorer 的視窗支援，不是正規化。 |
| B. label-free 序列層級代理能否預測背景尾端？ | 主代理 c1（ratio_q）**`NOT_IDENTIFIED`**（預先聲明的規則）；N-only 契約 **`NOT_IDENTIFIED (support)`**。連不可部署的 oracle κ 也不行。 |
| C. τ(c) 能否改善 FAR／recall 取捨？ | 未達 B 段門檻，正式 τ(c) 臂不執行。事後示意顯示：τ(c) 只是沿著每序列單一 τ 的 oracle 前緣往保守端移動，遇到沒見過的強事件類型就失準。 |
| 簡單控制 | N／BEN／W 下 **`HEURISTIC_SUFFICIENT`**：每序列 μ+k·σ（`TMS`）或 median+k·MAD（`TMAD`）已明顯優於 pooled τ0。S/WS 下沒有任何每序列單一 τ 能同時保住 FAR 與弱事件 recall。 |

**一句話**：#97 E2 觀察到的「強異常下實測 FAR 2–4 倍」不是可用序列層級情境 c(x) 校正的整體尾端位移，而是強事件周圍的局部 halo；每序列 τ(c) 是錯誤的工具。若要處理，情境必須是**局部**的（例如距強事件的距離），本輪未做，只列為下一步假說。

![fig](results/fig_r6b_halo_frontier.png)

**圖**：(a) DV 的 WS 條件，各映射／scorer 在同臂 LOBO τ0（名目 1%）下的 ±8 外誤報率，拆成「強事件 ±240 內」與「更遠的背景」；30 base × 16 WS 條件，先 base 內平均再跨 base 平均。*FIX0 的 N0/N1 沿用 OWN（#95 協定）。(b)(c) SA `BASE_LMP`，各門檻方法的實測 FAR 與 weak recall；灰線是每序列 oracle 門檻在 α = 0.2%–12% 的前緣。空心點為事後臂。

## 1. 資料與完整性

| 代號 | 來源 | 規模 | 角色 |
|---|---|---|---|
| SA | #96 Stage A `kuo:~/i96_r1/stageA` | 30 DEV base × 53 條件 × 5 臂（`BASE_LMP`、`M0_LMP`、`ZFUSE`、`BASE_P`、`TILE_P`） | 主要 |
| DV | #95 phase 2 `kuo:~/i94_resume_547f3e9.vZVC7Q`（PR #95 `7affc7d`） | 同 30 base × 28 條件 × 11 臂（6 種映射 + 4 種數值 scorer + M0） | 歸因 |
| P1 | #97 P1 `kuo:~/i96_r1/p1/scoring_final` | 6 base（DEV 子集）× 24 條件 × 8 臂 | smoke |
| REAL | #95 phase 1 `i94_scores_meta.tar.gz`（PR #95 `7affc7d`） | 42 條 Yahoo/NAB 注入序列，OWN/D1 × M0/OEWK | 次要、label-aware 診斷 |

檢查（[run_log.json](results/run_log.json)）：
- 90 個 per-base NPZ 的 SHA-256 與三份 run manifest 全部一致。
- 以 main `vendor_i94/i94_fixture.py`（sha256 `32634634…`）重建 1,590 組原始序列：標籤逐字相同，κ 與 meta 差 < 1e-9。
- P1 重現 E2 `insample_far.csv`：最大差 1.3e-16。
- SA `BASE_LMP` 對 DV `OWN:OEWK`（840 個共同條件）：最大差 8.4e-7（兩條 GPU 打分路徑）。
- 重現 #95 報告的 N0/N1 FAR：OWN/OEWK 1.43%／0.74%，D1_SAFE 0.78%／1.31%。
- 評估器為 main `vendor_i94/i94_eval.py`（sha256 `62690409…`），原樣匯入。分數從未修改，AP/VUS 因此逐值不變；本研究沒有計算任何轉換後分數的 AP。

## 2. A 段：機制

### 2.1 遠背景下壓，誤報集中在 halo（SA，同臂 LOBO τ0，α = 1%）

Δq 為背景（所有事件 ±240 外）相對**同 base N0 在相同點位**的差，以該臂 N0/N1 背景 IQR 為單位；先 base 內平均再跨 base 平均。

| 臂 | 條件 | ±8 外 FAR | ±240 外 FAR | Δq50 | Δq99 | Δq99<0 的 base | 強事件 halo 誤報 | 遠背景誤報 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BASE_LMP | N | 1.08% | 1.08% | −0.01 | +0.07 | 15/30 | — | — |
| BASE_LMP | BEN | 3.86% | 3.86% | +0.72 | +2.54 | 0/30 | — | — |
| BASE_LMP | W | 1.79% | 1.35% | +0.02 | +0.08 | 9/30 | — | 0.90% |
| BASE_LMP | S | 3.94% | 0.02% | −1.47 | −1.93 | 29/30 | 3.93% | 0.01% |
| BASE_LMP | WS | 4.84% | 0.03% | −1.24 | −1.72 | 28/30 | 4.72% | 0.01% |
| M0_LMP | WS | 1.01% | 0.00% | −2.26 | −2.45 | 29/30 | 1.00% | 0.00% |
| ZFUSE | WS | 3.63% | 0.01% | −0.20 | −1.10 | 30/30 | 3.51% | 0.01% |

「halo 誤報」與「遠背景誤報」的分母都是 ±8 外的點，兩者加總即 ±8 外 FAR（W 另有弱事件 halo）。WS 中 halo 只佔背景點約 33%，所以 halo 區內的實際誤報率約 14%。依強事件類型（BASE_LMP，WS）：SHIFT128_a3 7.6%、BUMP64_a3 3.6%、SPIKE4_a5 2.9%。

**解讀**：在同一個 τ0 下，強異常讓遠背景更「安靜」（FAR 接近 0），卻讓鄰近強事件的點大量越線。E2 κ 與 gap 位移的負相關（−0.82）方向與此一致。BEN（永久 level／amplitude 變化，無事件標籤）是另一種機制：整條序列真的出現了訓練正常中沒有的內容。

### 2.2 歸因（DV，WS，同臂 LOBO τ0）

| scorer | ±8 外 FAR | Δq50 | Δq99 | Δq99<0 的 base | 強事件 halo 誤報 | 遠背景誤報 |
|---|---:|---:|---:|---:|---:|---:|
| OWN min-max／OEWK | 5.65% | −0.80 | −1.25 | 25/30 | 5.65% | 0.00% |
| D1_SAFE／OEWK | 6.87% | −1.09 | −1.47 | 26/30 | 6.87% | 0.00% |
| TRIM／OEWK | 5.85% | −0.75 | −1.41 | 23/30 | 5.81% | 0.04% |
| OWN／M0 | 1.00% | −1.92 | −2.04 | 29/30 | 1.00% | 0.00% |
| RS_SOFT／OEWK | 7.38% | +0.49 | +0.49 | 5/30 | 5.97% | 1.22% |
| ASINH_a0.5／OEWK | 4.45% | +0.57 | +0.66 | 4/30 | 3.45% | 0.99% |
| FIX0／OEWK（W-only 固定映射 oracle） | 5.04% | +0.36 | +0.39 | 3/30 | 3.96% | 0.96% |
| 數值 kNN 集成 | 7.76% | −0.20 | −0.52 | 16/30 | 7.02% | 0.69% |
| 數值 kNN，m = 4 | 1.05% | −0.13 | −0.16 | 13/30 | 0.30% | 0.70% |
| 一階差分 | 0.36% | −0.09 | −0.35 | 29/30 | 0.11% | 0.23% |

- **遠背景下壓**只出現在全域 min-max 類映射（OWN、D1_SAFE、TRIM、M0）。保留尺度的 RS_SOFT、ASINH 與 FIX0 下，遠背景 FAR 回到約 1%。這與「畫布正規化壓縮」相符；但 FIX0 同時改變 detrend、映射與記憶，不能單獨因果歸因。
- **halo 誤報**在**所有** OEWK 映射都存在，包括 FIX0（3.96%）與 RS_SOFT（5.97%）；在長視窗的數值 kNN 集成中更大（7.02%），在短支援的 m = 4 kNN（0.30%）與一階差分（0.11%）中幾乎消失。所以 halo 是 scorer 的**視窗支援**造成的，不是正規化。修正正規化（Issue 提到的管線側修復，文獻控制 C10）不能消除它。

### 2.3 真實半合成（次要、label-aware）

門檻是同序列 BASE 的非事件 q99（#95 phase 1 的做法，不可部署）。遠背景 = 真實事件與注入事件 ±240 外。`art_increase_spike_density`（BASE c1 = 1.000，近常數）是退化序列，在注入後遠背景 FAR 達 88.5%；已標記並自摘要排除（[real_semisyn_rows.csv.gz](results/real_semisyn_rows.csv.gz) 仍保留）。

OWN／OEWK（n = 29–32 條序列，[real_semisyn_summary.csv](results/real_semisyn_summary.csv)）：

| 注入 | 遠背景 Δq99 中位數 | Δq99<0 | ±8 外 FAR | 注入事件 halo | 遠背景 FAR | BASE 遠背景 FAR |
|---|---:|---:|---:|---:|---:|---:|
| L4, r4 | −1.53 | 28/31 | 3.08% | 2.86% | 0.03% | 0.46% |
| L4, r16 | −2.97 | 29/31 | 3.38% | 3.23% | 0.15% | 0.46% |
| L32, r4 | −1.31 | 27/32 | 3.40% | 3.21% | 0.10% | 0.65% |
| L32, r16 | −2.41 | 30/32 | 4.35% | 4.02% | 0.38% | 0.65% |
| L128, r4 | −1.13 | 23/29 | 5.08% | 4.59% | 0.29% | 0.67% |
| L128, r16 | −1.50 | 23/29 | 6.88% | 6.14% | 0.59% | 0.67% |

真實資料重現同一型態：遠背景被壓低，多出的誤報集中在注入事件的 halo。D1 對 4 點短 spike 會裁切而不壓縮，對應的 Δq99 中位數約為 0。c1 與遠背景 Δq99 的 Spearman 在 OWN 下只有 −0.22～−0.23，在 D1 下變號（+0.42～+0.53）；c1 不是跨正規化器穩定的壓縮指標。

## 3. B 段：label-free 代理的可識別性

目標 y = (q99(±8 外背景) − τ0) / s，s 為訓練 fold 的正常背景 IQR。MAE 比 = 分箱模型 / 訓練常數，在 S/WS、以 base 平均（≤ 1 表示有用；[phaseB_heldout.csv](results/phaseB_heldout.csv)）。

| 代理（BASE_LMP，bg8） | LOBO | 留出 generator | 留出 BUMP64 | 留出 SHIFT128 | 留出 SPIKE4 |
|---|---:|---:|---:|---:|---:|
| **c1 ratio_q（主）** | **0.844** | 0.829 | 0.778 | 0.880 | **2.510** |
| c2 ptp/MAD | 0.965 | 1.080 | 1.194 | 1.158 | 0.878 |
| c3 全域／局部範圍比 | 0.866 | 0.825 | 1.153 | 1.038 | 1.384 |
| κ（oracle，不可部署） | 0.953 | 0.991 | 1.251 | 0.940 | 0.874 |

- 預先聲明的規則要求 LOBO ≤ 0.70，且三種類型各 ≤ 0.85。c1 兩者都不滿足，判 **`NOT_IDENTIFIED`**。
- **c1 本身對長強事件幾乎無感**：S/WS 中位數 1.044–1.046，N 為 1.060，W 為 1.080。BUMP64／SHIFT128 佔序列 4%–9%，落在 0.5% 尾端之內，這與 #94 已知的「分位數尺度對長事件不變」一致。c3 則跟得上 κ（S/WS 中位數 5.3 vs N 1.35），但仍無法預測 bg8 q99。
- **N0/N1 本身就很分散**：同一個 τ0 下，正常序列 y 的四分位距為 −3.46～−0.45。多數序列低於 τ0，pooled 1% 由少數序列撐起。這種跨序列異質性與壓縮無關，是 pooled τ0 誤差的另一個主要來源。
- **遠背景目標（bg240）**：c1 與 y 在 base 內的 Spearman 中位數為 −0.73（壓縮越大，遠背景越低），但 LOBO MAE 比仍為 0.837，因為 base 間差異主導。
- **N-only support**：訓練正常序列的 c 範圍之外的 S/WS 測試序列比例，c1 51.2%，c2 與 c3 都是 100%。超過協定的 50% 上限，判 `NOT_IDENTIFIED (support)`：只用乾淨正常資料，無法識別強異常共存下的背景尾端。

## 4. C 段：門檻方法（SA，BASE_LMP，α = 1%）

所有門檻都在其他 29 個 base 上擬合（LOBO）；分數不變。macro = base 內平均再跨 base 平均（[phaseC_summary.csv](results/phaseC_summary.csv)、[phaseC_paired.csv](results/phaseC_paired.csv)）。

| 方法 | N | BEN | W | S | WS | WS weak recall | S/WS strong coverage（WS） | W weak recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 pooled LOBO（＝TCRC） | 1.08% | 3.86% | 1.79% | 3.94% | 4.84% | 0.682 | 0.999 | 0.550 |
| TQ 逐序列 q99 平均 | 6.90% | 17.15% | 7.75% | 8.97% | 10.66% | 0.848 | 1.000 | 0.775 |
| TMAD median + k·MAD | 1.05% | 1.48% | 0.98% | 5.71% | 4.70% | 0.693 | 0.952 | 0.767 |
| **TMS mean + k·SD** | **1.02%** | **1.23%** | 0.39% | 0.53% | 0.37% | **0.112** | 0.646 | 0.842 |
| VLM_MS 上游 mean + z·SD | 2.53% | 2.43% | 1.07% | 0.98% | 0.82% | 0.297 | 0.774 | 0.908 |
| VLM_MED 上游 median + z·MAD | 10.65% | 11.22% | 9.36% | 16.92% | 15.75% | 0.969 | 1.000 | 0.975 |
| TSELF 自身 q99 | 0.97% | 0.97% | 0.17% | 0.00% | 0.00% | 0.046 | 0.421 | 0.867 |
| VLM_SLIDE 上游局部（非單一 τ，描述性） | 3.50% | 3.41% | 2.56% | 3.41% | 2.56% | 0.818 | 0.546 | 0.933 |
| PH_c1（事後） | 0.24% | 2.06% | 0.72% | 1.33% | 1.84% | 0.456 | 0.892 | 0.467 |
| PH_κ（事後，oracle 特徵） | 3.03% | 8.02% | 3.85% | 1.31% | 1.71% | 0.420 | 0.912 | 0.608 |
| ORACLE 每序列 q99（不可部署） | 0.97% | 0.97% | 0.95% | 0.96% | 0.96% | 0.423 | 0.870 | 0.867 |

配對差（30 base，2,000 次 base bootstrap，以已擬合門檻為條件）：

- **TMS − T0**，|FAR − α|：N −0.84 個百分點 [−1.59, −0.26]，BEN −2.91 [−5.20, −1.13]，W −1.44 [−3.28, −0.21]，S/WS −2.74 [−3.41, −2.12]（29/30 base 改善）。W weak recall +0.292 [+0.167, +0.417]（15 正／0 負）。**代價**：WS weak recall −0.570 [−0.645, −0.494]（0/30），S/WS strong coverage −0.331（0/30）。
- **TMAD − T0**，|FAR − α|：BEN −2.41 [−4.53, −0.78]，W −1.12 [−2.91, −0.03]，N −0.42 [−1.10, +0.09]，S/WS +0.81 [−0.37, +2.04]。W weak recall +0.217 [+0.092, +0.342]，WS weak recall 幾乎不變（+0.010）。
- **ORACLE − T0**：WS weak recall −0.259 [−0.319, −0.202]（2 正／27 負），S/WS strong coverage −0.126。**即使每條序列都完美校準到 1%，WS 也要付出約 26 個百分點的弱事件 recall。**
- **PH_c1 − T0**（事後）：S/WS |FAR − α| −2.38 [−2.88, −1.88]（0 正／30 負），但 WS weak recall −0.226 [−0.277, −0.178]，與 ORACLE 的代價幾乎相同。

**留出強事件類型後的事後 τ(c)**（[posthoc_ltype_series.csv.gz](results/posthoc_ltype_series.csv.gz)；訓練排除測試 base 與該類型）：

| 留出類型 | T0 | PH_c1 | PH_c1 超出訓練範圍 | PH_c3 | PH_κ |
|---|---:|---:|---:|---:|---:|
| BUMP64_a3 | 3.56% | 1.56% | 0% | 0.48% | 0.44% |
| SHIFT128_a3 | 7.58% | 3.73% | 52% | 4.61% | 3.94% |
| SPIKE4_a5 | 2.85% | **3.98%** | 100% | 0.45% | 1.09% |

沒見過的強事件類型上，τ(c) 的校準誤差回到 T0 的量級，SPIKE4 甚至比 T0 差。M0_LMP 上 PH_c1 在 N／BEN／W 分別給出 6.15%／7.46%／4.61%，跨臂也不穩定。

**α = 2% 敏感度**：方法排序不變（[phaseC_summary.csv](results/phaseC_summary.csv)）。M0_LMP 的 halo 很小（WS 在 T0 下 1.01%），沒有強異常下的 FAR 問題。ZFUSE 是逐序列 robust_z 分數，TMAD 與 T0 幾乎等價。

**圖 (b)(c) 的讀法**：每序列單一 τ 只能落在 oracle 前緣上或其下方。T0 與 TMAD 在 WS 位於前緣下方；PH 與 TMS 往左下移動。唯一位於前緣**上方**的是上游的局部門檻 `VLM_SLIDE`：FAR 2.56% 時 weak recall 0.818，而前緣在 2%–3% 之間約為 0.58–0.72。代價是 strong coverage 0.546，以及 N/BEN 的 false episodes 每千點多 1.82 個。

## 5. 文獻與新穎性

完整報告見 [literature/LITERATURE_R6B.md](literature/LITERATURE_R6B.md) 與 [literature/literature_r6b_sources.csv](literature/literature_r6b_sources.csv)（60 筆：全文 25、僅摘要 31、未取得 4；非系統性回顧，「全文」指以關鍵字定位閱讀）。

- **方法不新**：每序列自適應門檻（SPOT/DSPOT、NDT、ViT4TS 原生 μ+z·σ）、median/MAD、conformal 離群偵測與污染、Mondrian／條件 conformal（Gibbs–Cherian–Candès 2023 已涵蓋以 {1, c} 函數類做條件校準）、conformal risk control 都是既有方法。τ(c) 在統計上只是它們的特例。
- **ViT4TS 原生門檻**：已核對 VLM4TS@`0be0fc5` `src/evaluation/evaluation_utils.py`。預設為每序列 μ + z·σ（z = Φ⁻¹(1−α)），可選 median + z·MAD（MAD 未乘 1.4826）與 T/3 視窗的 sliding 局部門檻。本輪已把三者都列為控制。
- **可能的實證增量**：在已讀文獻中未發現對「全域 min-max 渲染 → 遠背景被壓低 → 但強事件 halo 使實測 FAR 偏離名目，且不同 scorer 差異大」的記載。這是「未發現」，不是「已證明不存在」。本輪結果把這個現象具體化為「halo 主導、與視窗支援相關」，但它屬於評估／操作點層級的實證觀察，不是新方法。
- 文獻報告指出，污染會讓 conformal 偏保守（Bashari 等 2025）。本輪的遠背景下壓方向與之相容，halo 則是另一個不在該框架內的局部效應。

## 6. 可重用的評估規約

往後任何含強異常共存的 ViT4TS fixture，報告門檻型指標時：
1. 同時報 `far_point`（±8 外）與 `far_point_halo`（±240 外），並把 ±8 外誤報拆成「強事件 halo」與「遠背景」（`r6b_analysis.halo_decomp`）。
2. 名目 FAR 相同時，並列各臂的實測 FAR；recall／coverage 比較加上 oracle 前緣（`oracle_frontier`）或相同實測 FAR 的對照。
3. 背景位移以**同 base N0 的相同點位**比較（`r6b_rows` 的 `n0bg*` 欄位），並分開 Δq50（整體）與 Δq99（尾端）。
4. pooled τ0 之外，至少列出上游原生每序列門檻（`VLM_MS`）與 `TMS`／`TMAD`。
5. 所有序列等長時，序列為單位的 CRC 與 pooled τ 相同；有限樣本 CRC 在 58 條正常序列下無法認證 α = 1%（1/59 ≈ 1.7%）。

`code/r6b_data.py`、`code/r6b_rows.py` 只依賴 main 的 `vendor_i94`，不覆寫 #94/#95/#97 的歷史 evaluator。

## 7. 限制

- 30 個 DEV base 在 SA、DV、P1 中重複出現，全部已曝光；切分以 base 為群組，但沒有未曝光來源，不稱 confirmation。
- SA 的強事件只有三種類型，留出類型的檢驗每次只有 2 種可訓練。
- 真實資料只做 label-aware 配對診斷；366 條自然序列沒有合法的正常校準集，本輪不做門檻轉移。
- halo 的寬度用 ±240（一個視窗）定義；它同時是 evaluator 的既有設定與 ViT4TS 的視窗長度，沒有掃描其他寬度。
- 「halo 誤報」是否應算作誤報，取決於評估契約；±8 的容忍度遠窄於 240 點的視窗。本輪沿用既有契約，不改變其定義。
- 事後臂（PH_*）不參與判定。
- 互動分析中 ORACLE 的門檻曾因從 CSV 讀回而損失浮點精度，導致每條序列多算一個告警點；正式結果全部來自 `r6b_analysis.py` 直接重放，ORACLE 的 FAR ≤ α，符合設計。其餘方法的互動與重放結果逐值一致（≤ 4e-15）。

## 8. 建議

1. **停止序列層級 τ(c)／τ(κ) 門檻轉移這條線。** 主代理不可識別，N-only 沒有 support，事後擬合也跨類型失準；簡單的每序列 μ+k·σ 在非強事件條件下已足夠。
2. **若要繼續研究強異常共存下的操作點，情境必須是局部的。** 上游 sliding 局部門檻是唯一越過單一 τ 前緣的方法，但強事件 coverage 與 benign 誤報代價很大。最小的 0-encode 下一步可以是：以「距最近高分區段的距離」或局部視窗分位數構成局部門檻，與 VLM_SLIDE、TMS、ORACLE 前緣同口徑比較。這需要 Reviewer／Owner 另行授權。
3. **對 NSTC「τ(c)」框架的含義**：在這組 ViT4TS 證據中，有效的情境是時間上局部的（halo 位置、視窗支援），不是序列層級的尺度壓縮。
4. 第 6 節的評估規約可以直接用於重讀 #99（R2）的「point FAR 有些下降、false episodes 增加」等門檻型結論。

## 9. 重放與檔案

見 [REPLAY.md](REPLAY.md)。主要輸出都在 `results/`：
- `rows_SA.csv.gz`、`rows_DV.csv.gz`：逐 (base, 條件, 臂) 的背景分位數、同遮罩 N0、τ0、實測 FAR、代理。
- `phaseA_summary.csv`、`phaseA_halo_series.csv.gz`：機制摘要與 halo 拆解。
- `phaseB_heldout.csv`、`phaseB_spearman.csv`：可識別性。
- `phaseC_series.csv.gz`、`phaseC_summary.csv`、`phaseC_paired.csv`、`posthoc_ltype_series.csv.gz`、`oracle_frontier.csv.gz`：門檻方法。
- `real_semisyn_rows.csv.gz`、`real_semisyn_summary.csv`、`real_semisyn_rho.csv`：真實半合成。
- `fig_r6b_halo_frontier.png`、`run_log.json`。

完整檔案雜湊見 [MANIFEST.sha256](MANIFEST.sha256)。
