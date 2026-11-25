# Issue #91 R3 結果：全序列 min–max 造成的異常遮蔽（合成配對實驗）

- 協議：[`../PROTOCOL.md`](../PROTOCOL.md)，封存於 `39e8cd6`（在任何分析 seed 的 render/encode 之前）。[`../AMENDMENT_A1.md`](../AMENDMENT_A1.md) 於 `7201fd3` 推送：Stage 2 改在 kuo 上執行，時間點在 Stage 1 評分之後、任何指標之前。
- 執行：
  - Stage 1 在本機 CPU，用封存程式碼（runner `9a5b9396…`、common `b7c39fd0…`），13,406 次 encode，1,841 秒。
  - Stage 2 在 kuo GB10，用 A1 程式碼（runner `71e5feb9…`、common `211d291b…`），kuo job `a361288b`，33,461 次 encode，1,138 秒。
  - 指標腳本 `r3_metrics.py` sha256 `4423019b…`，A1 版；`stage1()` 與封存版相同。
- Gates：本機與 kuo 皆通過。R0 = 0 px（三種生成器），G1/G2 ≤ 2.8e-17，G3 通過。
- 跨平台 parity（smoke seed，描述性）：kuo GPU 與本機 CPU 的 stitched 分數 max |d| = 1.9e-6，90 條向量的 Spearman ρ 最小值 0.99999986。兩平台事件 meta 完全一致，浮點欄位差 ≤ 2.1e-14。
- 規模：30 個 base（AR2 / SEAS / RWS 各 10），T = 1440、21 個 view。0 訓練，不用任何真實資料。

## 0. 結論摘要

| 判定 | 結果 |
|---|---|
| Stage 1 self-reference | **`MASKING_PRESENT_SELF`**：SPIKE4-FAR 與 REV16-FAR 兩格成立 |
| 歸因 | 兩格皆 **`NORM_ATTRIBUTED`**：oracle 尺度回復了 98%（SPIKE4）與 90%（REV16）的損失；detrend 份額約 0 |
| Stage 1 獨立參照（REF） | `MASKING_PRESENT_REF`（只有 SPIKE4-NEAR 一格） |
| Stage 2 D1_ROBUSTQ | `D_SCOPED_FIX`：OEWK-SPIKE4、M0-SPIKE4、M0-REV16。`D_NOT_SUFFICIENT`：OEWK-REV16（回復 82%，但無強事件 guard 的 CI 下界 −0.057，低於 −0.05） |
| Stage 2 D2_PERWIN | 四格皆 `D_NOT_SUFFICIENT`，SPIKE4 反而惡化 |

**一句話：** 在上游 ViT4TS 的 self-reference 記憶下，同序列中一個強 spike 透過全序列 min–max 壓縮整條序列，會讓另一個弱事件的偵測與定位明顯變差，而且幾乎全部可歸因於 min–max 尺度。換成簡單的 robust quantile 尺度（D1）可以回復大部分損失，在沒有強事件時也沒有傷害。這是**管線修補（pipeline repair）**，不是新方法：robust 尺度與移除極端值在 line-plot 時序視覺化中都有先例，見 §5。

![Fig. 1](r3_masking_fig.png)

**圖 1.** OEWK arm，FAR 配置（強弱事件不共享視窗），n = 30 個 base，陰影為 95% base-bootstrap CI。橫軸 r 為強事件振幅對無事件基底全距的倍數，對應的壓縮比中位數 κ 約為 1.5 / 4.4 / 16。虛線是只有弱事件時的水準。(a) 4 點 spike 的事件排名 ER；(b) 16 點時間反轉的 ER；(c) 4 點 spike 的點層級 AP。上游 min–max 與 oracle 取自 Stage 1（本機）；D1、D2 取自 Stage 2（kuo），兩平台的 OWN 值在三位小數內一致。

## 1. Stage 1：遮蔽是否存在（主要指標 ER，r = 16）

| arm | 弱事件 | 距離 | ER(W) | ER(WS) | Δ [95% CI] | 98.75% 上界 | 判定 |
|---|---|---|---|---|---|---|---|
| OEWK | SPIKE4 | NEAR | 0.997 | 0.975 | −0.022 [−0.028, −0.016] | −0.014 | 未達 −0.05 |
| OEWK | SPIKE4 | FAR | 0.998 | 0.890 | **−0.108 [−0.132, −0.084]** | −0.077 | 成立 |
| OEWK | REV16 | NEAR | 0.866 | 0.950 | +0.084 [+0.025, +0.157] | +0.177 | 不成立（見 §3） |
| OEWK | REV16 | FAR | 0.866 | 0.620 | **−0.246 [−0.313, −0.177]** | −0.160 | 成立 |
| M0 | SPIKE4 | FAR | 0.982 | 0.881 | −0.100 [−0.123, −0.078] | — | 符號一致 |
| M0 | REV16 | FAR | 0.813 | 0.611 | −0.202 [−0.274, −0.127] | — | 符號一致 |

- **劑量反應（OEWK、FAR，r = 1 / 4 / 16）**：SPIKE4 的 Δ 為 −0.004 / −0.023 / −0.108；REV16 為 −0.075 / −0.150 / −0.246。
- **一致性（post-hoc）**：兩個 FAR 格都有 29/30 個 base 的 Δ < 0。依生成器拆開，OEWK SPIKE4-FAR 的 Δ 為 AR2 −0.120、RWS −0.063、SEAS −0.140；REV16-FAR 為 AR2 −0.150、RWS −0.264、SEAS −0.324。
- **floor**：所有格的 W-only ER 都 ≥ 0.80，沒有 `FLOOR_UNINFORMATIVE`。REV16 的 M0 為 0.813，接近門檻。

## 2. 歸因

| OEWK，r = 16 | 損失 Δ | oracle 回復 ER(FULLFIX) − ER(WS) [95% CI] | detrend 份額 ER(DTFIX) − ER(WS) [95% CI] |
|---|---|---|---|
| SPIKE4-FAR | −0.108 | +0.106 [+0.083, +0.130] | −0.004 [−0.011, +0.002] |
| REV16-FAR | −0.246 | +0.222 [+0.149, +0.291] | +0.022 [−0.001, +0.053] |

**損失幾乎全部來自 min–max 尺度；全序列 linear detrend 的貢獻可忽略。** oracle 讓強事件超出畫布並被裁切，弱事件就回到它單獨存在時的幾何尺度。

**點層級定位（次要指標 AP）的崩落比事件偵測更劇烈，而且在 NEAR 配置也成立：**

| OEWK，SPIKE4 | AP(W) | AP(WS) r=1 / 4 / 16 | AP(FULLFIX) r=16 | ΔAP r=16 [95% CI] |
|---|---|---|---|---|
| FAR | 0.880 | 0.737 / 0.398 / 0.062 | 0.853 | −0.818 [−0.933, −0.693] |
| NEAR | 0.879 | 0.783 / 0.474 / 0.108 | 0.849 | −0.771 [−0.885, −0.645] |

在中度壓縮（r = 4，κ ≈ 4.4）時，SPIKE4 的 AP 就已經失去一半以上，但 ER 只降 0.023。也就是說，弱 spike 通常仍是區域內最高的分數，但周圍正常點的分數被抬到同一水準，精確位置因此無法分辨。

## 3. 需要注意的格

- **REV16-NEAR 的 ER 反而上升（+0.084），AP 卻下降（−0.250）。** 連 oracle（FULLFIX）的 ER 都比 W 高約 0.02。強事件在共享視窗中把周邊分數整體墊高，弱事件 ±8 區間的最大值也跟著升高。所以 NEAR 配置的 ER 受同視窗干擾（spillover），不適合用來判讀遮蔽。這是協議設計上的限制：Neg 只排除強事件 ±16 點，而干擾範圍比這更大。
- **REF（獨立正常參照）不是單調的**：SPIKE4-FAR 在 r = 4 時 Δ = −0.161，r = 16 時只有 −0.076。查詢被壓縮、參照沒有被壓縮時，整條序列的視窗一起變得「異常」，機制是全域抬升而不是遮蔽，與 Issue #91 對 Round 5 外推的修正一致。REF 只有 SPIKE4-NEAR 一格（−0.154）符合判定規則。

## 4. Stage 2：可部署的正規化替代（r = 16，FAR）

| 候選 | arm | 弱事件 | (a) 回復 [95% CI] | 佔 Stage 1 損失 | (b) 無強事件 guard [95% CI] | 判定 |
|---|---|---|---|---|---|---|
| D1 | OEWK | SPIKE4 | +0.105 [+0.082, +0.129] | 97% | +0.000 [−0.000, +0.001] | `D_SCOPED_FIX` |
| D1 | OEWK | REV16 | +0.201 [+0.128, +0.271] | 82% | −0.005 [−0.057, +0.033] | `D_NOT_SUFFICIENT`（b 下界 < −0.05） |
| D1 | M0 | SPIKE4 | +0.105 [+0.081, +0.130] | 104% | +0.007 [−0.003, +0.019] | `D_SCOPED_FIX` |
| D1 | M0 | REV16 | +0.158 [+0.077, +0.233] | 78% | −0.008 [−0.041, +0.024] | `D_SCOPED_FIX` |
| D2 | OEWK | SPIKE4 | −0.128 [−0.152, −0.104] | — | −0.001 | `D_NOT_SUFFICIENT` |
| D2 | OEWK | REV16 | −0.026 [−0.085, +0.035] | — | −0.024 | `D_NOT_SUFFICIENT` |

- **D1 對定位（AP，OEWK）的效果：**
  - SPIKE4-FAR：0.062 → 0.753；SPIKE4-NEAR：0.108 → 0.821；REV16-FAR：0.023 → 0.202。W-only 時分別是 0.880 / 0.879 / 0.344。
  - 沒有強事件時，D1 的 AP 略升：SPIKE4 0.880 → 0.882，REV16 0.343 → 0.376。
  - D1 對 REV16 NEAR 的 ER 從被墊高的 0.950 拉回 0.892，接近 W-only 的 0.866。
- **D2（逐視窗 min–max）會讓情況更糟。** 每個視窗各自拉伸，正常視窗的尺度彼此不一致，self-reference 記憶失去比較基準，SPIKE4 的 AP（r = 16，M0/OEWK，NEAR/FAR）掉到 0.007–0.042。
- **強事件 guard (c) 在這個 fixture 上飽和**：self arms 在 OWN 與 D1 下的強事件 ER 和 AP 都是 1.000，所以 (c) = 0 沒有判讀力，不能解讀為「D1 不傷害強事件偵測」。D1 把 4 點強 spike 裁切在畫布邊緣，它仍然是最突出的特徵。
- **OEWK-REV16 判為不足的原因：** guard 的 CI 下界 −0.057 主要來自 SEAS 生成器（post-hoc：SEAS 的 W-only 差 −0.051，AR2 +0.022，RWS +0.013）。

## 5. 範圍與限制

1. **新穎性：** 「大偏差異常遮蔽小偏差異常」在影像轉換 TSAD 的文獻中已有一般性的提法。ViTST 在 line plot 中移除極端值，survey 也有整理 line plot 需要合適 y 軸範圍的做法。所以 D1 屬於既有技術。本研究的貢獻是**在 ViT4TS 的 self-reference CLIP 管線中量化這個失效模式並做歸因**，依 owner 的標準，D1 應標為 novelty-insufficient 的管線修補。
2. **只有合成資料。** 強事件只有 4 點 spike，佔 T 的 0.28%，所以剛好落在 D1 的 0.5% 尾端之外。若強異常較長（例如 > 7 點的高振幅 level shift），D1 的分位數會把它納入，遮蔽可能重新出現。這一點未測。
3. **Stage 2 與 Stage 1 用同一組 base**，D1 的結果是探索性的。協議 §6 已寫明，正向結果需要在新 seed 或真實資料上確認。
4. **NEAR 配置的 ER 受 spillover 干擾**（§3），遮蔽判定只在 FAR 成立。NEAR 的定位損失（AP）則很明確。
5. 弱事件只有兩種（4 點 spike ±0.4·R_b、16 點反轉），基底只有三種生成器，T = 1440。真實序列更長；同樣倍數的強事件下壓縮比相同，但每個視窗的內容不同，這點未測。

## 6. 建議的下一步（不自動執行）

- **真實資料確認（最直接）：** 在已曝光的 Yahoo A1/A2 等含多個異常、而且振幅差異大的序列上，比較上游 min–max 與 D1（q0.5/q99.5 → [0.1, 0.9]），先封存協議。這需要 kuo 上的 paper-11 資料；屬探索性，除非另找未曝光來源。
- **補上長強事件的情境**（level shift、長 bump），檢驗 D1 分位數設定的適用邊界；也可以預先寫定 q 的選法（例如依 series 長度設定）。
- 如果真實資料也成立，D1 可以作為 ViT4TS 的一個可歸因、範圍明確的前處理修補，與 OEWK（記憶修補）並列。在論文中的定位是「applicability boundary + pipeline repair」，不是新演算法。

## 7. 揭露

1. A1（平台變更）是 owner 在 Stage 1 執行中提出，並在 Stage 1 指標計算前推送。Stage 1 沒有重跑。
2. §1 的生成器拆解與每格 29/30 計數、§4 的 SEAS guard 拆解都是 **post-hoc**，不影響任何標籤。
3. 強事件 guard (c) 的飽和是協議設計的疏漏，guard 應納入 r = 1 或用 AP 等不會飽和的指標；本研究不追加修改。
4. 分數檔：`stage1_scores_npz.tar.gz`（sha256 前綴 `94d2637f15a2`）與 `stage2_scores_npz.tar.gz`（`3a844d062fd0`），內含每個 base 的 stitched 向量與事件 meta。
