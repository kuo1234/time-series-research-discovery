# ADVERSARIAL_REVIEW.md — C1–C6 對抗式審查

審查日：2026-11-10。唯讀；未使用付費 API／遠端算力。所有數字來自我對三份 per-series CSV 的重算（腳本 `recompute_review.py`，輸出 `review_contrasts.csv`／`review_contrasts_levels.csv`），或 runner 原始碼。**所有資料的標籤都已被讀過，以下沒有任何數字構成獨立確認。**

## 0. 範圍與偏離（deviations）

1. **未重跑任何 CLIP 編碼或 runner**：本機只有 CSV 與 runner 原始碼，沒有 tokens／圖像（`RUN` 目錄不在 snapshot）。因此「設計批判」是靜態閱讀程式碼，所有「未被識別的歸因」是**論證**，不是我跑出的消融。
2. **未取得 `score_info.json`**：CLEAN 臂的 fallback 比例（`clean_fallback_queries`）我沒看到，故「CLEAN≈OEWK ⇒ 無污染」的穩健性只能論證，**標 NOT_VERIFIED**。
3. **DIFF＋SubPCA 的 z-score 平均不可算**：CSV 只存各臂的 VUS／M1，不存 score 向量。
4. **文獻**：本次只用 web_search 片段＋repo 的 LIT_A/LIT_B 筆記；**沒有讀 MADRID、VETime、VisAnomReasoner、ViTs 的方法段全文**，故皆標 NOT_VERIFIED（僅「概念層級相近」）。未做 arXiv 全文抓取。
5. Bootstrap：每 benchmark 內重抽序列（seed 0、1000 次）再取 benchmark 等權平均；CI 與摘要差 ≤0.001（例如 DX-2 WIDE_interp：我的 +0.020 [0.010,0.029] vs 摘要 [0.011,0.029]）。

## 1. 獨立重算（任務 1）

### 1.1 與摘要的吻合度
所有摘要數字都重現（DX-1 的 CLIP/PIX/RAWV/RAWD/DIFF 家族表、COLAP 表、oracle 差 Yahoo −0.0068／NAB −0.017／NASA +0.039、PXD-1 的 density／context 對比、DX-2 P1 0.530→0.549／0.563、NT +0.008）。**唯一需要補充的是「摘要沒說的」**：

- DX-2 所謂「WIDE_interp／WIDE_tile 融合」實際是 **`ZMEAN_WIDE_*_PONLY`（4 px/pt 端只用 P scale）**，不是 FULL。csv 裡**沒有** `ZMEAN_WIDE_*_FULL`。
- 該臂是從 **8 個融合變體（2 規則×4 來源）事後挑出**：P1 範圍 0.531–0.563（`ZMAX_T60_FULL` 0.531 ≈ 基線 0.530）。最佳（tile，0.563）與次佳都是看過標籤後的選擇。
- COLAP：A1 只有 54／64 條有定義（`cl.any() and not cl.all()` 才算），其餘 benchmark 全覆蓋。

### 1.2 DX-1 家族表（VUS，benchmark 等權）
| 臂 | NAB | NASA | Yahoo | P1 |
|---|---|---|---|---|
| CLIP OEWK FULL | 0.491 | 0.639 | 0.523 | 0.530 |
| CLIP CLEAN（oracle）| 0.475 | 0.677 | 0.516 | 0.526 |
| PIX | 0.225 | 0.395 | 0.490 | 0.352 |
| RAWV | 0.283 | 0.394 | 0.570 | 0.408 |
| RAWD（L2）| 0.318 | 0.442 | 0.629 | 0.454 |
| DIFF | 0.154 | 0.141 | 0.701 | 0.350 |
| Chronos | 0.168 | 0.321 | 0.790 | 0.422 |
| MP／SubPCA | 0.260／0.355 | 0.353／0.435 | 0.394／0.207 | 0.326／0.316 |

CLIP−RAWD：NAB +0.173 [0.113,0.240]、NASA +0.196 [0.141,0.247]、**Yahoo −0.106 [−0.125,−0.087]**。8 個臂裡 CLIP 只在 5／11 個 benchmark 最高；Yahoo 四組最佳全是非視覺（Chronos×3、DIFF×1）。

### 1.3 Column-level AP（讀出前，P scale）— **C2 的核心證據被打回**
| benchmark | CLIP | PIX | RAWV | RAWD | PIX−CLIP（序列比例 PIX>CLIP）|
|---|---|---|---|---|---|
| A1 | 0.616 | 0.209 | 0.694 | 0.762 | −0.407（7%）|
| A2 | 0.757 | 0.191 | 0.842 | 0.966 | −0.566（10%）|
| **A3** | 0.550 | **0.711** | 0.992 | 0.990 | **+0.161（83%）**|
| **A4** | 0.400 | **0.545** | 0.635 | 0.790 | **+0.145（79%）**|
| NAB×5、MSL、SMAP | 0.20–0.51 | 0.13–0.28 | — | — | 全部 −0.05 至 −0.24（0–25%）|

**「像素保留、CLIP 丟失」只在 A3／A4（200 條合成序列、全部 POINT）成立；其餘 9 個 benchmark 上 PIX 遠差於 CLIP**。所以不是「CLIP 對細線的普遍缺陷」，而是「CLIP token 對 A3／A4 這種合成高頻點事件較不敏感」。

### 1.4 讀出前後：16-pt 顆粒度上限（我自己算的，推論＋模擬）
- A3 M1（讀出後，P-only）：CLIP 0.132、PIX 0.138、RAWV 0.163、RAWD 0.174；但讀出前 column AP：PIX 0.711、RAWD 0.990。**讀出後 PIX≈CLIP**。
- 但 column AP（標籤＝16 點內任一點）與點級 AP **粒度不同**，不能直接把 0.99→0.17 當成「讀出損失」。我模擬（5 個單點事件、長度 4800、列級分數完美但在 g 點內為常數）的點級 AP 上限：g=1：1.000；g=4：0.355；g=16：0.118。
- 標準管線 stride=60，4 個相位 {0,12,8,4} mod 16（**我的推論，未讀 `stitch_anomaly_maps` 驗證**）⇒ 重疊平均後有效粒度約 4 pt，與 4 px/pt 單版本相同。PXD-1 的 T60_PONLY 在 A3 M1 = 0.248、WIDE_tile_PONLY = 0.292（接近 g=4 上限），標準 CLIP PONLY = 0.132。
- 含義：**「token 時間跨度限制點異常」在點級 AP 上近乎恆等式**（AP ≤ ~1/g），不是需要實證發現的機制；C1 的點異常增益大部分是在「買回顆粒度」。

### 1.5 PXD-1（VUS／M1，benchmark 等權；括號為 95% CI）
| 對比 | NAB | NASA | Yahoo | P1 |
|---|---|---|---|---|
| density T60−W240_1V（VUS）| −0.098 [−0.142,−0.053] | −0.120 [−0.170,−0.074] | +0.155 [0.137,0.174] | −0.010 [−0.033,0.011] |
| context WIDE_interp−T60（VUS）| +0.023 [−0.012,0.061] | +0.056 [0.017,0.098] | −0.070 [−0.093,−0.049] | −0.005 |
| context WIDE_tile−T60（VUS）| +0.059 [0.012,0.106] | −0.080 [−0.126,−0.034] | −0.018 [−0.033,−0.004] | +0.006 |
| density（M1）| −0.101 | −0.123 | +0.178 | −0.004 |

- **context 效應的符號取決於 pos-emb 處理**：同一個 NASA，interp +0.056、tile −0.080。兩種處理都是 OOD，所以「context 小」不能解讀為「encoder context 不重要」，只能說「這兩種不乾淨的操作都沒有穩定增益」。
- 每個 benchmark 的 density（VUS）：NAB_Art −0.186、AdEx −0.042、AWS −0.125、Traffic −0.041、Tweets −0.098；MSL −0.112、SMAP −0.127；A1 +0.056、A2 +0.111、A3 +0.269、A4 +0.185。**符號完全按資料來源分裂，不是按「點／長」**（見 1.7）。

### 1.6 聚合目標敏感性（P1，VUS）
| 對比 | benchmark 等權 | source 等權（NAB／NASA／Yahoo）| 序列加權 |
|---|---|---|---|
| density T60−W240_1V | −0.010 | −0.021 | **+0.094** |
| context interp−T60 | −0.005 | +0.003 | −0.043 |
| DX-2 ZMEAN_interp_PONLY−OEWK | +0.020 | +0.016 | +0.078 |
| DX-2 ZMEAN_tile_PONLY−OEWK | +0.034 | +0.022 | +0.098 |
| CLIP−RAWD | +0.076 | +0.088 | **−0.039** |

Yahoo 占 364／488 = 75% 序列（benchmark 等權則 4／11 = 36%）。**density 效應與 CLIP−RAWD 的符號會隨聚合方式翻轉**；DX-2 的增益在序列加權下放大 4 倍，因為它純粹來自 Yahoo。且 repo 證據審計 §14.3 指出 A3 TS4／A4 TS4 序列分數完全相同、A2 有 7 條飽和重複——有效樣本小於 364。

### 1.7 Strata 與來源完全混淆（C1 的 point／long 二分無法獨立於資料集）
| benchmark | LONG | MIXED | POINT | SHORT |
|---|---|---|---|---|
| NAB×5 | 43 | 0 | 0 | 1 |
| MSL／SMAP | 73 | 3 | 0 | 4 |
| A1 | 5 | 28 | 15 | 16 |
| A2 | 0 | 0 | 67 | 33 |
| A3／A4 | 0 | 0 | 200 | 0 |

唯一的「來源內」變異是 **A1（n=64）**：density 效應 POINT +0.152（15 條）、MIXED +0.070（28）、LONG +0.035（5）、SHORT **−0.052**（16）。SHORT 為負、POINT 為正，與「點異常需要小 token」方向一致但 n 很小且 A1 的 SHORT/MIXED 沒有 CI；其餘全是跨資料集比較。NAB/NASA 的 LONG 序列也與 Yahoo 在雜訊結構、週期、長度（T 1.4k vs 4–16k）上不同——**「異常長度」與「資料集」不可分**。

### 1.8 CLEAN／oracle 與「1 版 vs 4 版」
- CLEAN−OEWK：P1 −0.003 [−0.011,0.005]；NAB −0.017、NASA +0.039 [0.011,0.070]、Yahoo −0.007。A3 窗口含事件比例約 0.70（ARCH 蒙地卡羅 0.743，真實 A3 0.704），所以 CLEAN 在 Yahoo 很可能大量 fallback 回 OEWK——**「Yahoo 無污染」的結論取決於一個在 Yahoo 可能多半沒作用的 oracle；`clean_fallback_queries` 未見 → NOT_VERIFIED**。NASA +0.039 是唯一顯示污染可能有害的位置，與「不是 memory contamination」的說法有張力。
- 版本數：標準管線每個時間點平均 4 個重疊版本；tile 臂只有 1 版。OEWK_FULL(4v) − W240_1V = +0.053 [0.039,0.068]（P1），Yahoo +0.047、NAB +0.062、NASA +0.045。所以「T60 vs W240_1V」是 1 版對 1 版（公平），但與**標準管線**比：T60_FULL − OEWK_FULL = NAB −0.160、NASA −0.164、Yahoo +0.109、**P1 −0.063**。「直接跑 w60」比現行 ViT4TS 平均差。
- DX-2 融合是 4 版（標準）＋1 版（tile），融合端對 4 px/pt 吃虧，這點對 C1 有利；但 DX-2 **缺一個關鍵對照：標準 OEWK 與「另一個 1 px/pt 視圖」（例如相位平移）的融合**——若集成本身就有 +0.02，則增益不能歸因於「密度」。

## 2. DX-1／PXD-1 設計批判（任務 2；靜態閱讀 `dx1.py`、`pxd1.py`）

**DX-1（換 token，同一記憶規則）— 除了「表徵」外還有：**
1. **距離度量不同**：CLIP/PIX/RAWV 用 `ms.pairdist`（cosine），RAWD 用 `pairdist_l2`。RAWD 與 RAWV 的差異＝(|Δ| vs 值) × (L2 vs cosine) 兩個因素。RAWV 用 cosine 對尺度不變，會把「同形不同幅」視為相同。
2. **RAW 臂的 token 只有 15 個獨特者／窗口**（`seg_tokens` 沿 row 維複製 15 次），記憶庫有效大小與 CLIP/PIX（225 個獨特）不同；k=3 的鄰居在 RAW 臂常是同一欄的重複 row。
3. **PIX 是 16×16×3 原始像素向量的 cosine**：大部分 patch 全白，cosine 退化，這是 E-ENC 舊定義；它不是「像素保留的資訊」的公平上限，而是一個弱對照。因此「PIX column AP 0.71 > CLIP 0.55（A3）」不足以推論「CLIP 丟了資訊」。
4. **COLAP 的列分數 = P scale 15 row 取 max**（`max(dim=1)`）；RAW 臂 15 row 完全相同，CLIP/PIX 取最大 row——對不同表徵的偏差不同；且 COLAP 與 M1 粒度不同（見 1.4）。
5. **CLEAN fallback**（<3 條乾淨參考則回 OEWK 參考）使 CLEAN≠純淨記憶；見 1.8。
6. 未被識別的歸因：（a）「PIX<CLIP 是編碼器好」與「PIX 本身退化」；（b）「RAWD 勝 Yahoo＝CLIP 在 Yahoo 丟資訊」與「L2＋|Δ| 本質是 DIFF」——RAWD-in-pipeline 對 DIFF 在 Yahoo 差 −0.049 [−0.073,−0.026]，即**管線本身（16-pt 欄＋讀出）就傷點異常**，而不是 CLIP 專有。

**PXD-1（密度 vs context）— 除了「密度／context」外還有：**
1. **記憶庫組成不同**：tile 臂每單位 60 點、互不重疊；標準窗口每單位 240 點且 stride 60（4 倍冗餘）。k=3 取第 3 近鄰時，窗口臂的 3 個鄰居常是同一事件的重疊副本（DX-2 NT 的 +0.008 暗示影響不大，但僅在 1 px 臂測過，沒在 tile 臂測過）；而 tile 臂 |i−j|>3 排除的是 ≥ 240 點，卻也排除了未重疊的 60–180 點鄰近 tile，與窗口臂的時間排除半徑相同但**排除的單位數目不同**。
2. **邊界效應**：tile 每 60 點就有影像邊界，邊界 token 佔比是 240-點窗口的 4 倍；WIDE 臂是 4 個獨立渲染 tile 的像素拼接，**tile 交界處線條斷裂**（沒有連接上一 tile 末點與下一 tile 首點的線段），這不是「同一條時間序列」的 identical pixels。
3. **位置編碼 OOD**：interp（15×15→15×60 bicubic）與 tile（重複 4 次）都不是 CLIP 訓練分佈；兩者在 NASA 的符號相反（+0.056／−0.080），顯示 context 對比被 pos-emb 人工物主導。
4. **L／M pooling 的時間跨度也縮 4 倍**：多尺度金字塔整體被縮放，所以不是只改「P token 跨度」。T60 的 L/M 尺度每 token 覆蓋的時間點數也縮為 1/4，與 W240_1V 不同，harmonic／平均融合所混合的時間尺度因此整體改變。
5. **幾何**：4 px/pt 時線段斜率、筆畫寬度（linewidth 固定）與像素混疊比例全變；「時間跨度」與「筆畫幾何」不可分。
6. **讀出不同**：tile／1V 臂用「top-60 row 平均＋逐點平均、不做重疊平均」，標準管線用上游 stitch（有 gate 但只在 1 條序列報告）。
7. **T60 vs W240_1V 同時改了 context（60 vs 240）與密度**；只有靠 WIDE−T60 的 context 對比間接扣除，而該對比自身有 pos-emb 混淆。更乾淨的是 WIDE_interp−W240_1V：Yahoo +0.085 [0.064,0.107]、NAB −0.075 [−0.118,−0.037]、NASA −0.064 [−0.108,−0.024]（pxd1_contrasts_ci.csv）。符號依舊按來源分裂。

**因此未被識別的歸因**：（i）「token 時間跨度是主控變數」——被 pooling、邊界、記憶庫、粒度上限（1.4）同時改變；（ii）「encoder context 不重要」——只在兩個 OOD pos-emb 方案下顯示不穩定；（iii）「contamination 不是主因」——依賴可能多半 fallback 的 CLEAN；（iv）「CLIP 在細線上丟失資訊」——只在 A3/A4。

## 3. 文獻檢索（任務 3；全部 NOT_VERIFIED 除非另述）
| 目標 | 來源 | 判斷 |
|---|---|---|
| C1：多長度／多尺度視窗集成 | MADRID（ICDM 2023，IEEE 10415747，片段）、MERLIN（Nakamura+ 2020，片段）：跨長度範圍運行 discord 並合併長度正規化的 profile（aeon PR #3702 描述）| **概念層級先例**：「單一視窗長度不夠、跨尺度融合」是 TSAD 老想法。方法細節 NOT_VERIFIED。|
| C1：解析度–context 兩難 | ViT4TS 原論文（arXiv 2506.06836；alphaxiv 摘要與 abstract 片段）明確把「resolution–context dilemma」當動機，並用多尺度池化處理 | **你的 C1 敘事就是原論文的動機**；差異只在「改變像素密度而不是池化」。|
| C1：視覺 TSAD 多尺度／多幾何 | VETime（arXiv 2602.16681，片段）：多尺度對比學習＋fold；LIT_A 確認「多 fold 幾何」僅 VETime、訓練式 | 部分重疊，但為訓練式；NOT_VERIFIED 方法段。|
| C1：multiresolution 集成（非視覺）| RAMED（AAAI 2021，片段）| 非視覺，同概念。|
| C1：渲染敏感性 | VisAnomReasoner（arXiv 2605.30344，片段）：渲染選擇「可顯著影響」微調 VLM 表現 | 與 frozen 補丁記憶不同，僅提示渲染參數敏感；未讀。|
| C2：CLIP 在合成異常上的輕量適配 | CLIP-ADA（arXiv 2403.09493）：凍結 CLIP＋自監督合成擾動影像；GS-CLIP（2602.19206）Depth-LoRA；MoECLIP（2603.03101）LoRA experts；AF-CLIP（2507.19949）| **影像 AD 領域是成熟做法**；「對渲染折線圖」我（與 LIT_A Q6）**沒找到**，但不等於不存在。|
| C2：ViT 漏掉細線 | 僅找到泛論（arXiv 2410.19836：16 px patch 限制像素級特徵）| **沒找到專門針對 1-px 折線的證據**；我自己的 DX-1 證據又只在 A3/A4 成立。|
| 其他 | Namura & Ichikawa arXiv 2408.14756（training-free，影像基礎模型）| 前驅；未讀方法。|

## 4. 簡單基線攻擊（任務 4）
| 候選 | 最簡單的使它失去意義的基線 | 可算結果 |
|---|---|---|
| C1 | (a) 直接 T60；(b) Chronos／DIFF；(c) 按資料家族挑最佳 | T60_FULL P1 0.466 < 標準 0.530（−0.063）。融合後 Yahoo 0.523→0.634（interp）／0.662（tile），仍 < DIFF 0.701、< Chronos 0.790，≈ RAWD 0.629。NAB＋NASA（7 組平均）融合後 0.533→0.501／0.507（掉）。**家族 oracle（NAB／NASA 用 CLIP、Yahoo 用 Chronos）P1 = 0.627 > 任何 C1 結果（0.549–0.563）**（用標籤選＝上限，不可部署）。|
| C2 | 換成 RAWD／DIFF 特徵或直接用 Chronos | Yahoo：RAWD 0.629、DIFF 0.701、Chronos 0.790，皆 > CLIP 0.523；任何 CLIP 適配要先贏這些。|
| C3 | MuSc 原公式、MP kNN | 組件皆有先例（LIT_B）；DX-2(b) 非平凡鄰居 +0.008 [−0.000,0.018]。|
| C4 | 其本身就是基線 | RAWD-in-pipeline P1 0.454；MP 0.326；Chronos 0.422；皆 < CLIP 0.530；但 Yahoo 全贏。|
| C5 | 對 CLIP 欄分數乘 \|Δx\| 引導＝與 DIFF 融合 | **無法由 CSV 算**；理論上等同 C6。|
| C6 | 逐家族選最佳（oracle）| 0.627（見上）；label-free 規則：repo E-HYB 已報告無非劣規則；DIFF＋SubPCA z 平均**不可算**。|

## 5. 十問與判定（任務 5）
（Q1 重要性／Q2 更簡單方法／Q3 他人已做／Q4 無增益則假說錯？／Q5 增益能否歸因／Q6 單一家族是否成立／Q7 「只是 kNN／調尺度／特徵融合」／Q8 與 OEWK 風險報酬／Q9 機制可觀測／Q10 值得當核心）

| | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| Q1 | 中：分辨率–context 是 ViT4TS 自己的動機 | 低：Yahoo 被 Wu&Keogh 判為平凡（EVIDENCE_AUDIT §14.6，摘要層）| 中 | 中 | 中 | 中 |
| Q2 | 是：DIFF／Chronos 在 Yahoo 更好；oracle router 0.627 | 是：RAWD／DIFF | 是：MuSc＋kNN | — | 是：與 DIFF 融合 | 是：路由器 |
| Q3 | 概念已有（MADRID/MERLIN、ViT4TS 動機）| 影像 AD 已有；渲染折線圖未找到 | 組件全有 | 是 | 引導式上採樣文獻存在（LIT_A，未讀）| MSAD 類（LIT_A/EV）|
| Q4 | 增益僅 Yahoo ⇒ 假說「token 跨度主控」不成立於 NAB/NASA | A3/A4 外 PIX<CLIP ⇒ 假說不成立 | 增益已有 | — | — | 已知無規則 |
| Q5 | **否**：版本數、邊界、pooling、pos-emb、粒度上限皆混淆 | **否**：PIX 弱對照；讀出後 PIX≈CLIP | 部分（RXF 對照事後重做）| — | 未測 | 未測 |
| Q6 | **否**：+0.111 Yahoo、−0.035 NAB、−0.027 NASA | 否（僅 A3/A4）| 否：增益 NAB/NASA、Yahoo≈0 | 反向 | 預期僅 Yahoo | 預期 |
| Q7 | **是**：「就是 scale tuning／兩視圖集成」 | 是（又一個 CLIP adapter）| 是：「就是 MuSc／MP kNN」 | — | 是：「就是 DIFF 融合」 | 是：「就是 feature fusion」 |
| Q8 | 高風險、低報酬（P1 +0.02–0.03，單一家族）| 高風險（需要訓練、新標籤）| 低風險、中報酬 | 高風險、低報酬 | 中風險 | 高風險（已有負結果）|
| Q9 | 有可觀測量（粒度上限），但接近恆等式 | 弱 | 有（Eq.1–Eq.2 對應，LIT_B 已核對）| — | 有 | 弱 |
| Q10 | 作為分析章可；作為方法不行 | 否 | **可（需縮小宣稱）** | 否 | 否（改為 C6 的一部分）| 作為敘事 B 的負結果章 |

**判定**
| 候選 | 判定 | 最致命的反對 | 能定案的單一實驗 |
|---|---|---|---|
| C1 | **SURVIVES_ONLY_AS_ANALYSIS** | 密度效應的符號按資料來源分裂（NAB −0.098／NASA −0.120／Yahoo +0.155）、在序列加權下反號（+0.094），且 strata≡來源；融合增益全來自 Yahoo 而該處 DIFF／Chronos 仍更好；「token 跨度限制點 AP」近似粒度恆等式 | **新資料、固定基底序列的因子實驗**：在同一批常態序列（非已讀標籤）注入長度受控的異常（點／短／長），全因子 px/pt × context × 相位版本數（1 vs 4），identical pixels、同 pos-emb；預先登記對比。|
| C2 | **WEAK** | 「像素保留」僅 A3/A4（200 條合成）成立；其餘 9 組 PIX 遠差於 CLIP；讀出後 PIX≈CLIP（A3 M1 0.138 vs 0.132）| 零訓練的上限檢查：把 RAWD token 換成 CLIP token，在**同一 16-pt 讀出下**比較；若 A3 差距在讀出後消失，C2 即被殺。|
| C3 | **SURVIVES（縮小宣稱）** | 無新機制：「就是 MuSc Eq.1/2＋Matrix Profile 排除區」；增益全來自 NAB/NASA（+0.1085／+0.1017，Yahoo +0.0007，EV §5.3）| 需要新的點異常類型但非 Yahoo 的未讀資料（repo 已指出 KPI／AIOps）上跑 OEWK vs raw-kNN vs median prototype，預先登記。|
| C4 | **WEAK** | 沒有任何非視覺臂全面勝出：RAWD P1 0.454 < CLIP 0.530；NAB／NASA CLIP 領先 0.17／0.20（CI 不含 0）| 在 NAB/NASA/UCR 上對最強非視覺基線（MP-kNN、Chronos）做配對比較。|
| C5 | **WEAK** | 未被 CSV 識別；引入 raw 1D 訊號即成為 DIFF 融合（＝C6），且「大部分損失在讀出」被粒度混淆 | 零訓練：以 \|Δx\| 對 CLIP 欄分數做欄內引導，看 Yahoo M1 與 NAB 是否不降；若不降，這就是 DIFF 閘門混合，不是讀出創新。|
| C6 | **SURVIVES_ONLY_AS_ANALYSIS**（負結果）| E-HYB 已找不到 label-free 非劣規則；oracle 0.627 需標籤 | 用未讀資料驗證單一預先登記規則；否則只能報告「無規則」。|

## 6. 整體決策（任務 6）
**證據最支持：`CONTINUE_VIT4TS_WITH_SCOPED_OEWK`**，C1 的 DX-1／PXD-1 作為「控制分解與適用邊界」分析章，**不**作為新機制。

- 理由：OEWK 是唯一有正向、跨資料集（NAB/NASA、repo 的 UCR／TELCO 結果，未重讀）證據且組件來源透明的改動；C1 的方法版本（雙密度融合）P1 +0.020–0.034，增益僅來自 Yahoo，而 Yahoo 恰是 DIFF／Chronos 已更強、基準本身有爭議之處；C2/C5/C6 要不是建立在 A3/A4 單一現象上，就是退化成「混 raw 訊號」。
- 不選 `NO_DEFENSIBLE_NOVELTY_FOUND` 的理由：控制分解本身（density／context／memory／encoder 四因子，加上「粒度上限」與「聚合敏感性」）是可防衛的分析貢獻；但**新穎性宣稱必須限於測量而不是方法**。

**反駁我自己的選擇**：scoped OEWK 其實沒有新機制，委員會一句「這是 MuSc 加排除區」就能把核心砍掉；而其證據（+0.068）全部來自已讀標籤的 NAB/NASA，且 Yahoo 為零，**可能只是弱基線（median prototype）上的修復**——對照強非視覺基線，P1 0.530 與 family-oracle 0.627 的差距更說明「視覺管線在多數 regime 並非最優」。反過來，C1 的雙密度融合在序列加權下有 +0.078～+0.098，bootstrap CI 不含 0，若委員會接受 Yahoo 類點異常是重要場景，它是比 OEWK 更「方法式」的貢獻；我低估它的原因主要是 Yahoo 的 benchmark 品質與選臂的事後性，這兩點若被預先登記的新資料推翻，判定應升級。另外 PIVOT 也未被排除：如果新資料上 OEWK 仍僅在 NAB/NASA 類（長異常、平滑）有效，論文價值會落在「何時視覺管線有用」的適用性分析上（敘事 B），那時 `PIVOT_TO_ANOTHER_TSAD_ARCHITECTURE` 的論據會變強。

## 7. 還會殺死目前選擇的事
1. 在預先登記的新點異常資料上，OEWK ≤ raw-kNN（RAWD-in-pipeline 或 MP）。
2. CLEAN 的 fallback 比例 > 50%（NOT_VERIFIED），使「污染無關」不成立，OEWK 的機制說明需重寫。
3. 預先登記的雙密度融合在新資料上不優於「CLIP 單視圖 4 版相位平均＋第二個 1 px 視圖」的集成對照。

## 產出檔
- `recompute_review.py`、`review_contrasts.csv`、`review_contrasts_levels.csv`（見最終回覆的 version id）。
