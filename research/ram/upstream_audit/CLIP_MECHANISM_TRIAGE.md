# CLIP 機制選題比較（F／M／R）— evidence-to-hypothesis 排序與最小實驗選擇

> **DOCS-ONLY。** 依 Issue #60 Reviewer 6630924297（`CLIP_MECHANISM_TRIAGE_DOCS_GO / NEW_EXECUTION_NOT_AUTHORIZED`）。本文件沒有啟動任何 CPU／GPU 研究 job、沒有新 encode、沒有補跑 AUDIT-1 L1、沒有讀新標籤。表中數字都取自已提交的結果檔（各列註明來源）；唯一新算的是把已提交 CSV 依群組取平均（MM-D、E-LAYER A），沒有新的模型運算。
> 所有 A3／NAB 證據都是**已讀資料**，只能用來生成假說。

## 1. 三個候選問題

| 代號 | 問題 | 需要的最小可辨識量 |
|---|---|---|
| **F** 特徵 | 在 A0 token 空間裡，異常 patch 與正常 patch 本身分不分得開？ | 在 render 幾何相同的條件下，patch 層級的 normal/anomaly 分離度，並對照 pixel patch（PIX） |
| **M** 匹配 | 合法的參考匹配會不會被污染或遮蔽（同一事件的重疊窗口、另一次事件、跨 regime 的正常窗口）？ | 每個異常 query patch 的**最近參考窗口 ID** 與類別；label-free 記憶對照 oracle-clean 記憶 |
| **R** 投影 | 分數從 15×15 patch 圖到 1-D 時間序列（L／M harmonic、融合、bilinear、top-60 列讀出、4 窗縫合）時，資訊損失多少？ | 同一張圖在 patch、column、時間點三個層級的排序品質落差 |

## 2. 現有證據交叉核對

| 研究 | 結果（來源） | 對 F | 對 M | 對 R |
|---|---|---|---|---|
| E-LAYER A（A3 100，已讀） | VUS：A0 0.440、PONLY 0.495、B6 0.470、**DIFF 0.903**、Chronos 0.881（`elayer_A_per_series.csv` 平均） | 原始序列裡的資訊在 A3 遠多於 vision 管線保留的：**落差 0.46**，是全專案最大且尚未解釋的損失 | — | PONLY > A0：L／M pooling＋harmonic 在 A3 損失 0.055 |
| MM-D（A3／NABDEV／NABU，已讀） | M0 → OEWK(AP_k3_ovl)：A3 0.440 → 0.455；NABDEV 0.336 → 0.542；NABU 0.393 → 0.464（`mmd_per_series_arm.csv`） | — | **A3 上記憶幾乎不是瓶頸**（+0.015），NAB 上是（+0.13 到 +0.21） | — |
| MM-3／P3（UCR 82、WSD 79，已讀） | UCR OEWK−M0 +0.290；排除重疊只 +0.002；WSD overlap 排除 +0.044 | — | 增益主要來自 median → order statistic，**不是**去除重疊／自我匹配 | — |
| MM-D D5、LFAS-1a | RX_k3 − AP_k3_self = +0.0133（但 RX 控制本身會移除部分重疊窗口，不是完全與時間無關）；k 選擇無增益；CLEAN 序列 S1′ 最高 | — | 「污染」解釋沒有直接支持 | — |
| E-ENC（TSB-AD Z，已讀） | FIXED − PIX +0.140 [0.042, 0.282]；random ViT ≈ 像素 | CLIP 特徵在序列層級**有增益** | — | — |
| E-LAYER B（SMD 44；Stage B 時為新資料，現已讀） | B6 − A0 −0.0501；A0 0.426 ≫ DIFF 0.165 | 較淺層不是通用改善；SMD 上 vision 很強 | — | — |
| E-CTX-0（合成 28） | E1 context drift 0.18·Ḡ；E2 patch FAR 無有害增加；時間分數用了非上游讀出（勘誤 E-a） | 特徵受非局部影響，但沒有測到有害後果 | — | E-CTX 的時間分數描述不可用 |
| GX | 配對 vs 不配對 render 只是操作檢查；rank 反例弱 | — | — | — |
| AUDIT-1（A3，L0 only） | 前景讀出與官方讀出平均差 9.95e−5；E 中位 208／240 | — | — | 「ink-patch 可及 row」這個 lever 在 A3 **不可辨識**；不排除 R 的其他部分 |

**交叉後的重點：** A3 與 NAB 的損失位置不同。A3：記憶幾乎無關（+0.015），但 vision 管線比 |diff| 低 0.46 → 損失在 F、R，或 render。NAB：記憶占大宗（+0.13 到 +0.21）。所以單一「CLIP 是根因」的敘事目前不成立，也還無法排除。

## 3. 排序

| 排名 | 假說 | 證據強度 | 現有快取可否辨識 | 新穎性 | 成本 |
|---|---|---|---|---|---|
| 1 | **F＋R 在 A3 的分段損失**（同一張圖的 patch → column → 時間點，加上 token 層級 oracle 分離度與 PIX 對照） | 高：落差 0.46 已觀測且未解釋 | **可以**：`mmd_tokens_w240` A3 100 條（sha 已驗）＋已重繪驗證的影像；0 encode | 中：rendered-TS ViT 管線的分段歸因未見先例（搜尋非窮盡）；方法元件都是既有的 | 低：CPU＋GPU 矩陣運算，與 MM-D 同量級 |
| 2 | **M 最近參考 ID**（NAB） | 中：NAB 記憶效應大，但 MM-3／D5／LFAS 都不支持「污染」 | 部分：NABDEV／NABU 有 token；UCR／WSD 沒有 token（需 82,297 次 encode） | **低**：twin-freak／k-th NN discord（MP 文獻）、MuSc、SoftPatch、CleanCon 直接相關 | 低（NAB）／高（UCR） |
| 3 | **F 的 encoder 根因**（需 encoder-level 介入） | 未知：要先有 1 的結果 | **不行**：需新 encode（random ViT、層、CLIP normalization 對照）與合成注入 | 中低：locality operators 都是既有方法 | 中 |

**理由：** 排名 1 鎖定全專案最大的未解釋損失，用現有快取、0 encode 就能把損失定位到「token 本身」或「token 之後的投影」。M 在 NAB 的作用是 MM-3 論文主線的解釋分析，但新穎性低、上游意義有限，可留在論文的分析章節。排名 3 只有在 1 指向 token 層級時才有意義。

## 4. 快取與資料清單（什麼可以做 matched comparison）

| 資料 | token | 影像 | 標籤狀態 | 可支援 |
|---|---|---|---|---|
| A3 100、NABDEV 11、NABU 34 | A0 final＋ln_post，fp32，sha 已驗（145／145） | 重繪逐位元相同（AUDIT-1 P2） | 已讀 | F／R 分段、M 最近參考 ID；**只能診斷** |
| UCR 82、WSD 79（P3） | 無（只有 7 個 arm 的逐點分數） | 無快取 | 已讀 | 什麼都不行，除非重新 encode 82,297 次 |
| P1 合成 435 | 無 | 可由 seed 重建 | 生成器已知 | 新 seed = 新的合成資料，可做 encoder 介入；需 encode |
| E-LAYER B SMD 44 | 無（只有縫合向量） | 可重繪 | 已讀 | 不行 |
| SMD 720 保留池 | 無 | 未繪 | 點標籤未讀，但有 channel 級標籤存在性預篩；同一 family；machine-disjoint 只有 5 台 | 不適合確認（Reviewer 5762959811） |
| E-CTX 合成 28 | patch 分數、drift | — | 合成 | 只有 patch 層級，沒有 2-D 圖與上游讀出 |

**NABU 不當新的驗證集。** 它是 E-CONFIRM 的確認集，已讀；排名 1 的設計只用 A3（主要）與 NABDEV（描述）。

**乾淨的確認資料目前不存在。** 任何診斷結果要升級成方法主張，都需要新的外部資料（例如 KPI／AIOps-2018、TSB-AD-U 以外的 UCR）並由 owner 決定。

## 5. 最小實驗選擇：AUDIT-2「分段損失階梯」（只是設計方向，未授權）

**唯一問題：** 在 A3 上，A0 管線比 |diff| 少掉的排序資訊，是在 token 層級就不存在，還是在 token 之後的投影步驟才丟失？

**單位統一：** 每個窗口的每個 pixel column（w240 時 1 column = 1 時間點）。事件標籤只在 L1 接上，沿用 AUDIT-1 的 L0／L1 雜湊順序。

| 階 | 量 | 記憶 | 對照 |
|---|---|---|---|
| S0 | |diff| 在同一 column 單位的 AUROC／AP | — | 上界參考 |
| S1 token | 每個 patch column 的最大 P 尺度 1-NN 距離（不經 harmonic、不上採樣） | (a) M0；(b) **oracle-clean**：記憶只含不與事件重疊的窗口（用已讀標籤，純診斷） | PIX：同樣流程但用 16×16 像素向量 |
| S2 融合圖 | (L＋M＋P)/3 的 15×15 圖，取 patch column 最大值 | 同上 | PONLY |
| S3 讀出 | 官方 top-60 列讀出後的 column 值 | 同上 | — |
| S4 時間 | 縫合＋對齊後的時間分數（= 現行 FIXED） | 同上 | — |

**判讀（事前要固定，草案）：**
- S1(oracle) 與 S0 的差 ≥ 0.10 AUROC，且 S1 中 CLIP ≈ PIX（差 < 0.02）→ 損失在 **token／render**，排名 3 的 encoder 介入才值得寫協定；
- S1(oracle) 接近 S0，但 S1 → S4 中某一步下降 ≥ 0.05 且 CI 排除 0 → 損失在 **R 的那一步**，只能提出那一步的**一個**介入；
- oracle 與 M0 的差 ≥ 0.05 → M 在 A3 也有作用（與 MM-D 不一致時要報告）；
- 都不成立 → `NO_IDENTIFIABLE_STAGE`，停止上游路線，寫入論文限制章節。

**成本上限：** 0 encode；不載入 CLIP 權重；GPU 只做 P 尺度 pairwise（A3 每條 25 窗，遠小於 MM-D 的 9.9×10¹⁰ 次內積）；wall ≤ 30 分；單一 job。

**已知風險：**
- AUROC 在 column 單位上與 VUS-PR 不同，只作診斷；
- oracle-clean 記憶用到標籤，是上界，不是可部署方法；
- A3 已讀，結論只能是 `A3_READ` 的假說。

## 6. 新穎性與先例

| 方向 | 直接先例 | 我們能說的 |
|---|---|---|
| M | Matrix Profile 的 twin-freak 問題，以及 k-th NN／left-MP（DAMP）解法；MuSc（每參考 min 的 interval average）；SoftPatch、CleanCon（記憶組成） | 沒有元件新穎性；只能作為 MM-3 增益的解釋分析 |
| F | 通用 ZSAD 文獻已指出預訓練特徵分離度有限（例如 AD-DINOv3）；locality operators（WinCLIP、MaskCLIP、DPAM 等）是既有方法 | rendered-TS 上 patch 層級分離度與 PIX 對照的測量，未見先例（搜尋非窮盡） |
| R | AnomalyDINO 的 top-1% 平均、上游 top-60 讀出都是既有的讀出運算子 | 分段損失的量化是診斷貢獻，不是新運算子 |

## 7. GO／NO-GO（請 Reviewer 判定）

| 選項 | 內容 |
|---|---|
| `AUDIT_2_LADDER_DESIGN_GO` | 准許把 §5 寫成封存協定 d0（仍是 docs-only；執行需另行授權） |
| `M_DIAGNOSTIC_AS_THESIS_ANALYSIS` | M 最近參考 ID 只在 NAB 作為 MM-3 論文的解釋分析，不列為上游研究 |
| `UPSTREAM_LINE_ARCHIVE` | 不再做上游診斷，論文以 MM-3／OEWK 主線加限制章節收尾 |

**我的建議：** 第一選項。理由是 A3 上 0.46 的落差是現有資料中最大、而且用 0 encode 就可能定位的損失。如果 Reviewer 認為 A3 已讀過度，第三選項也可以接受。不建議直接做 encoder 介入（排名 3），因為還沒有證據指向 token 層級。

## 8. 附帶的 docs-only 更正

`audit1/result/AUDIT_1_RESULT.md` §4：把「每個 240 窗口內做 min-max 縮放」更正為「全序列 detrend＋min-max，繪圖固定 `ylim(0,1)`，markersize 0.1」（上游 `preprocess.py` L179–183、L302），並註明 E 偏高的來源（線條跨高度 vs. 遮罩 OR 膨脹）未驗證；新增 §5 範圍限定。`l0_stop.json`、`l0_manifest.json`、封存 SHA、原 job log 不變。
