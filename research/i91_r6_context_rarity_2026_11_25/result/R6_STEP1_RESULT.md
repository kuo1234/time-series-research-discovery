# Issue #91 R6 第 1 步結果：管線情境下的正常分數分布（描述性）

- 協議：[`../PROTOCOL.md`](../PROTOCOL.md)，封存 commit `5024abe`（在任何新統計量計算之前推送）。
- 腳本：`r6_step1_diag.py`（sha256 `b0fd4352d55910fb9453d994daef7d1ed1c29ca952359cc55dcb3c5db53319ae`，依協議執行一次）。`r6_step1_posthoc.py`（sha256 `70ebb7ed943219c34d62a8dd5f212cda2fe94c5ee757d277e9830e4347c6e904`，**post-hoc**，看過主結果後才決定，執行一次）。
- 資料：Round 5 凍結的 66 個 `*_normal.npz`（FIT 18 / HO-G 18 / HO-T 30）。0 encode、0 label、未讀任何含事件的分數檔。整個執行在本機 CPU 上約 25 秒。
- 統計單位：序列（base seed）。不確定性用 series cluster bootstrap（B=2000，seed 202611250001），不報 p 值。

## 0. 結論摘要

| 項目 | 結果 |
|---|---|
| §7.1 原數字 | **逐位重現**（`REPLAY_MATCH`）；定義、樣本數、CI 已補齊（§1） |
| PH（pre-stitch local patch phase） | P、M、LMP：`PH_PIPELINE_TAIL_SHIFT`；L：`PH_NOT_DISTINGUISHABLE` |
| CV（stitched LMP_RAW 的覆蓋數） | `CV_EDGE_BEYOND_AVERAGING` |
| 預先寫定的總判 | `R6_STEP1_SIGNAL_PRESENT` |
| **post-hoc 限定（必讀）** | (1) phase 效應是 pre-stitch 的 patch 幾何現象，在 4-view stitched 分數上大致抵消（coset 超越率 0.28–0.32%）。(2) 「超出平均效應的邊緣效應」只出現在**左**邊緣，而且來自 regime_switch_oscillator 生成器；拿掉該生成器後，邊緣對內部的比值是 1.13 [0.68, 1.82]，可由平均效應解釋。(3) 尾端集中在單一序列 `test_202612054024_normal`。 |

**對 Owner 的一句話：** 唯一乾淨、跨生成器穩定的管線情境，是 pre-stitch 的 patch 相位，而它在產出的 stitched 分數裡大致會被 4-view 平均抵消。stitched 分數剩下的情境差異主要是「被平均的 view 數」，也就是可預期的變異縮減，只影響序列兩端 240/720 個時間點。因此 R6 第 2 步若要做，合理範圍只剩**覆蓋數感知的邊緣門檻**，定位是 operating-point（FAR）貢獻，不是表示能力的提升。phase 的發現反而跟 R1/R5 比較相關：它顯示 15 欄 patch map 的 bilinear 上採樣把 16 點週期的尾端調變帶進了分數。

![Fig. 1](r6_step1_fig.png)

**圖 1.** (a) held-out 正常序列（HO-G＋HO-T，n=48）各 local patch phase 的 pre-stitch 分數，超過 FIT split pooled q99 的比例。陰影為 95% series-bootstrap CI，只畫 P 與 LMP；虛線為名目 1%。(b) stitched LMP_RAW 在覆蓋數 m=1–4 的超越率（橘點，邊緣帶），對照 4-view 內部區 t∈[180,540) 中「k 個 view 平均」的偽覆蓋分數（灰方塊）。空心三角是 post-hoc 的左（view 0、j<60）、右（view 8、j≥180）邊緣分拆。m=4 與 k=4 是同一組值。

## 1. Part A：§7.1 數字的重現與定義

`prior_cell76_replay.py` 的輸出與 §7.1 原文逐位一致（`partA_replay_stdout.txt`）。

| §7.1 敘述 | 實際定義 |
|---|---|
| 「P 尺度 16 個 patch phase 間 q99 差距約 0.63 IQR」 | channel：pre-stitch `point_scores[:, :, P]`。分層：local patch phase = j mod 16。split：**FIT（rank_fit）18 條**，每 phase n=2430（18 序列 × 9 view × 15 欄）。IQR：16 個 phase pooled 後（n=38,880）的 Q75−Q25 = 0.0341（numpy 線性插值）。q99 範圍 0.1987（phase 14）至 0.2202（phase 7）。 |
| 「L 尺度約 0.14 IQR」 | 同上，L channel，FIT。 |
| 「覆蓋數 4→1 時 q99 約 0.1238→0.1384」 | channel：stitched `LMP_RAW`。split：**HO-T 的 normal 條件 30 條（不是校準 split）**。所有 seed、所有時間點合併：m=1 與 m=4 各 3,600 與 10,800 個值。 |
| KS 0.021..0.131（原未寫入 issue） | 各 phase 對「含自身」的 pooled 分布做比較。改用 leave-one-phase-out 參照後，FIT 為 0.023..0.140，偏差很小。 |

**補上的不確定性（`partA_*.csv`）：**

| 統計量 | FIT | HO-G | HO-T |
|---|---|---|---|
| P：(max−min) q99 / IQR | 0.629 [0.530, 0.775] | 0.579 [0.490, 0.741] | 0.542 [0.427, 0.677] |
| M | 0.284 [0.225, 0.529] | 0.347 [0.247, 0.431] | 0.278 [0.207, 0.395] |
| L | 0.138 [0.056, 0.283] | 0.134 [0.055, 0.253] | 0.156 [0.052, 0.213] |
| LMP | 0.358 [0.253, 0.502] | 0.312 [0.232, 0.406] | 0.308 [0.213, 0.451] |
| LMP_RAW q99(m=1) − q99(m=4) | +0.0127 [+0.0068, +0.0156] | +0.0233 [+0.0140, +0.0292] | +0.0146 [+0.0104, +0.0173] |

HO-T 的 m=1 q99 是 0.1384 [0.1298, 0.1437]，m=4 是 0.1238 [0.1141, 0.1333]。兩個數字在三個獨立 split 方向一致。q99 的 bootstrap CI 明顯偏斜（點估計靠近上界），反映尾端由少數序列主導（§4）。

## 2. Part B：phase 情境（pre-stitch）

held-out 超越率 e（%），HO 合併 n=48：

| phase | 0 | 3 | 5 | 7 | 8 | 10 | 13 | 15 |
|---|---|---|---|---|---|---|---|---|
| P | 0.46 | 0.94 | 1.85 | **4.00** | 3.77 | 0.88 | **0.37** | 0.43 |
| LMP | 1.16 | 1.17 | 1.59 | 2.56 | **2.65** | 1.81 | 1.27 | 1.17 |

| scale | Het (CV) [95% CI] | 絕對相位對照 Het | max/min | HO-G vs HO-T 輪廓 Spearman | 標籤 |
|---|---|---|---|---|---|
| P | 0.875 [0.686, 1.091] | 0.263 | 10.79 | 0.987 | `PH_PIPELINE_TAIL_SHIFT` |
| M | 0.277 [0.204, 0.396] | 0.103 | 2.68 | 0.993 | `PH_PIPELINE_TAIL_SHIFT` |
| L | 0.092 [0.054, 0.219] | 0.047 | 1.30 | 0.869 | `PH_NOT_DISTINGUISHABLE`（max/min < 1.5） |
| LMP | 0.314 [0.216, 0.459] | 0.110 | 2.39 | 0.966 | `PH_PIPELINE_TAIL_SHIFT` |

- **序列內指標 w**（每條序列以自己的 q95 為門檻，名目 5%）：P 在 phase 7 是 12.2%、phase 14 是 1.8%；LMP 在 phase 8 是 8.2%、phase 0–1 是 3.5%。所以這是同序列內的偏移，不是序列間尺度差異造成的。
- **對照的強度：** 絕對相位 AP 與 PH 共享一半資訊（NMI 0.51；view 0/4/8 的 AP 就等於 PH，見 `collinearity.csv`）。所以 AP 的 Het 有一部分是 PH 洩漏進來的，用它當對照偏保守。
- **跨生成器（post-hoc，`posthoc_P_phase_by_generator.csv`）：** P 尺度的 w 輪廓在三種生成器都在 phase 7 達峰、13–15 見底，max/min 分別是 4.85（AR2）、12.46（regime-switch）、5.69（chirp）。這是**生成器無關的管線現象**。
- **未檢驗的機制假說：** runner 的 `numpy_bilinear_upsample` 採 align_corners=False，patch k 的中心落在 j = 16k + 7.5。所以 phase 7/8 幾乎是單一 patch 的原值，phase 0/15 約是相鄰兩個 patch 的等權插值，插值會壓低極值。觀察到的最低點落在 13–14 而非 15/0，略不對稱，原因未查。
- **stitch 之後：** 4-view 區每個 t 由 phase coset {r, r+4, r+8, r+12} 平均而成。LMP_RAW 的 coset 超越率是 0.32/0.28/0.28/0.32%（max/min 1.17），phase 效應大致抵消。這個 Het 的 bootstrap CI 退化，原因是 m=4 的 52 個超越點全部來自同一條序列（§4），不能拿來估計異質性的大小。

## 3. Part B：覆蓋數情境（stitched LMP_RAW）

| 組別（HO，n=48） | e（%） [95% CI] | w（%） |
|---|---|---|
| m=1（序列邊緣帶） | 5.71 [2.80, 9.57] | 12.5 |
| m=2 | 1.65 [0.17, 4.13] | 5.1 |
| m=3 | 0.52 [0.00, 1.56] | 3.3 |
| m=4（= 內部 k=4） | 0.30 [0.00, 0.90] | 3.0 |
| 內部 k=1（單 view，所有欄） | 1.65 [0.79, 2.89] | — |
| 內部 k=1，視窗邊緣欄 j<60 或 j≥180 | 1.97 [0.97, 3.31] | — |
| 內部 k=1，視窗中央欄 60≤j<180 | 1.33 [0.50, 2.57] | — |

| 比值 | 點估計 [95% CI] |
|---|---|
| e(m=1)/e(m=4) | 18.98 [7.99, 25.05] |
| e(k=1)/e(k=4)，內部（純平均效應） | 5.49 [2.64, 7.03] |
| (b) 視窗邊緣欄／中央欄，內部單 view | 1.48 [1.02, 2.82] |
| (c) 序列邊緣／內部同欄位單 view | 2.89 [2.14, 4.15] |

依協議 B4：兩個比值的 CI 不重疊，且 (c) 的 CI 不含 1，判為 `CV_EDGE_BEYOND_AVERAGING`。

**post-hoc 拆解（`posthoc_edge_ratios.csv`）推翻了「序列邊緣是乾淨管線情境」的讀法：**

| 子集 | 指標 | 左邊緣／內部 j<60 | 右邊緣／內部 j≥180 | 兩側合併 (c) | m=1/m=4 | 內部 k=1/k=4 |
|---|---|---|---|---|---|---|
| 全部 48 | e | 12.64 [7.20, 30.54] | 0.56 [0.00, 1.29] | 2.89 [2.14, 4.15] | 18.98 | 5.49 |
| 全部 48 | w | 3.44 [2.03, 5.78] | 0.64 [0.34, 1.06] | 1.52 [1.14, 1.96] | 4.22 [2.66, 6.97] | 2.86 [2.23, 3.91] |
| 僅 regime-switch 16 | w | 12.60 [8.31, 20.63] | 0.16 [0.05, 0.33] | 2.08 [1.63, 2.61] | 30.92 | 11.57 |
| 去掉 regime-switch 32 | w | 1.14 [0.43, 2.46] | 1.13 [0.59, 1.92] | **1.13 [0.68, 1.82]** | 2.02 [1.16, 3.52] | 2.14 [1.69, 2.81] |

- 邊緣超額**只出現在左邊緣**，而且集中在 regime_switch_oscillator。這個生成器在 t<240 的週期是 64，正好是 patch 寬 16 的整數倍；t≥480 的週期是 60。左右邊緣因此落在不同的 regime，所以這更像是「位置 × 資料內容」的混雜，而不是覆蓋數或邊緣這種管線幾何。這只是假說，未檢驗。
- 對 AR2 與 chirp 兩種生成器，m=1/m=4（w 比 2.02）與內部 k=1/k=4（2.14）幾乎相同，**覆蓋數效應可由平均效應完整解釋**。

## 4. 尾端集中度（post-hoc，`posthoc_concentration.csv`）

held-out 正常序列中，`test_202612054024_normal`（regime-switch）是每一組超越點的最大貢獻者：

- m=4 區 52 個超越點中，52 個（100%）來自它。
- 左邊緣 278 個中佔 21.6%；右邊緣 51 個中佔 52.9%，而右邊緣的超越點只來自 3 條序列。
- AR2 在 P 尺度 pre-stitch 只有 3 個超越點，chirp 也很少。

所以以 FIT q99 為門檻的 e 指標，大部分訊號來自 regime-switch 生成器，與 Round 5 審計觀察到的「gate-cal 超越全部來自 regime-switch」一致。序列內指標 w 每條序列等權，是比較穩健的描述。

## 5. 限制

1. 這是 Round 5 合成 fixture 的結果，記憶是固定的外部 support bank。上游 ViT4TS 用同序列中位數記憶（self-reference），phase 與覆蓋數效應不一定相同（E-R5-1 的 E4 範圍限定同樣適用）。
2. 66 條序列全部已曝光，本研究只做描述，不構成確認。
3. 沒有評估任何排序指標（AP/VUS），也沒有讀任何含事件的分數。正常分布的偏移不等於有用的排序訊號；Round 5 phase-stratified rank calibration 的 LMP_CAL−LMP_RAW = −0.0585 就是反例。phase 效應的峰值落在 patch 中心，那裡也可能正是 patch 證據最集中的位置，把它校平可能會移除定位資訊。這只是假說，可以解釋該反例，但未檢驗。
4. 多重比較：共 4 個 PH 標籤加 1 個 CV 標籤，未做校正，只作描述用途。

## 6. 與協議的偏差（揭露）

1. 協議 §5 列的 `partA_replay.json` 實際拆成 `partA_replay_stdout.txt`、`partA_phase_q99_by_split.csv`、`partA_coverage_q99_by_split.csv`，以及 `r6_step1_summary.json` 的 `partA` 欄位；內容涵蓋協議要求。
2. `r6_step1_diag.py` 在協議封存之後才寫成，只執行一次，沒有先行試跑產出數字。
3. §3 的左右分拆、§2 的生成器分層、§4 的集中度、w 版本的拆解都是 **post-hoc**，不改動 B4 的任何標籤。

## 7. 給 Owner 的選項（不自動執行）

- **A. 停在這裡：** 把 R6 降為「已描述、訊號限於 pre-stitch 幾何」，回到 R1/R3/R5。
- **B. R6 第 2 步，窄版：** 只做 coverage-aware 的邊緣門檻（τ(m)，正常資料擬合、獨立 split 驗證 FAR／episodes），定位為 operating-point 貢獻。需要另一份協議。
- **C. 轉給 R1/R5 當證據：** 測試 R5 的水平 stride 8/4，或 R1 的特徵精緻化，能否消除 P 尺度 16 點週期的尾端調變，並同時保住 patch 中心的定位資訊。用的是同一組正常分數的零 label 指標，可作為 R5 的最小前置檢查。
