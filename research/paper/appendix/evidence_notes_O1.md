# O1 / ViT4TS baseline 研究線：證據筆記（docs-only 稽核）

- 對應表格：`evidence_rows_O1.csv`（54 列：44 列 O1 主線／ O1 周邊、10 列早期非 VLM 研究，低詳細度）。
- 讀取基準：`origin/main` tip `d75623c`（2026-11-04，Merge E-CTX-0 #53）。所有檔案只用 `git archive`／`git show` 讀取（唯讀）；數字皆從已 commit 的檔案複製，未支持者寫 `NOT_ASSESSED`。
- 政策（Issue #58）：0 GPU、0 encode、0 新下載、0 標籤存取；唯讀 CPU 重算僅用於交叉驗證（見 §5）。
- 狀態詞彙：CONFIRMED_WITHIN_SCOPE / EXPLORATORY / HARM / INCONCLUSIVE / NOT_RUN / NEGATIVE_STOP（預登記停止）/ REPRODUCTION / AUDIT_ONLY。每列的 `status` 是該列主要性質；細節見 `caveats`。
- 事故揭露：作業初期我誤把一份檔案樹清單（`tree_main.txt`）寫進你的 repo 根目錄（untracked）。已透過 `delete_host_files` 取得核准並移至垃圾桶；之後再無任何寫入（`git status` 當時僅顯示既有 untracked 項目）。

---

## (a) 各研究「可主張／不可主張」

### 基準重現與評估器
**O1-01 Phase R**
- 可主張：論文時期 `0be0fc5` 的 w240 ViT4TS 在 A3／Art／AdEx 9/9 格重現（|Δ|≤0.0005：0.6141／0.5455／0.6154）。
- 不可主張：附錄 w28 F1-max 0.906 已重現（未重現）；時間尺度證據；NAB 6／5 條序列上的任何泛化。

**O1-02 E1／E1b 計數**
- 可主張：repo pair-counting 是唯一能重現 Table 1 的規則（A3 附錄公式只有 0.553）；已發表表格 ViT4TS 16/33、VLM4TS 15/33 格與每真值一次計數不一致（條件式）；真實預測上 Art α=0.1 TP 膨脹 5、Art F1-max 0.545→0.444、AdEx 0.615→0.583。
- 不可主張：A3／A4 單點事件被灌水（沒有）；baselines 與 ViT4TS 同一評估器（UNVERIFIED）。

**O1-03 baseline audit**
- 可主張：在論文自己的指標下，未被比較的簡單基線在 7 組平均（Chronos-Bolt 殘差 0.596 > ORIG 0.547）上較強；論文缺簡單基線（`SIMPLE_BASELINE_COVERAGE_GAP`）。
- 不可主張：「最佳簡單基線」可部署（事後最大值）；Stage 2 的比較（只重跑 Stage 1）。

### Stage 1 時序定位／平滑（E-ALIGN、E-CONFIRM）
**O1-04／05 E-ALIGN**
- 可主張（預登記）：Stage 0 `E_ALIGN_STOP_NEGLIGIBLE`（m=−2）。（探索性）A3 w240 修正 idx 後 raw AP +0.0500 [0.0314, 0.0738]；w28 pilot20 +0.1828（20/20）；單修 bug 令因果 EWMA 路徑 M2 0.0819→0.0500。
- 不可主張：D1 可忽略（proxy 與主指標不相關）；機制唯一辨識（ZP 另改變雜訊與峰寬）；任何確認性結論（A3 被大量探索、值落在 0.05 邊界）。

**O1-06 E-CONFIRM**
- 可主張：預登記規則下 A4 raw ΔM1(FIXED−ORIG)=+0.0210 [0.0110, 0.0313]（`REPAIR_CONFIRMED`）；NABU 對 FIXED vs ORIG 非劣（−0.0009）；A4 上最佳數值基線 VUS-PR（Chronos 0.7391）比 FIXED（0.2684）高 0.471；NABU 上 FIXED 0.3934 與 POLY 0.4175 差距 CI [−0.048, 0.102] 含 0。
- 不可主張：母體效應 ≥0.02（CI 下界 0.011）；FIXED 改善原系統告警路徑（A4 causal M2 −0.0199、22/100 為正）；「打平」；R6 為唯一資料支持方向（已撤回）；LC 為精確相位校正。

### 擴充資料、編碼器對照與合成
**O1-07／08 E-EXPAND**
- 可主張：原論文 11 組中 10 組由釋出程式碼重現（A1 0.614、A2 0.892、MSL 0.543、SMAP 0.726；A4 不符 0.442 vs 0.565）；X（188 條）上 FIXED 的 macro VUS-PR 0.459 是最高的單一方法，但 `Q1_NONE`。
- 不可主張：視覺特有機制已被通過（Q1 為嚴格條件，12 族僅 4 族 FIXED 勝過所有非視覺基線）；FIXED 的領先完全來自時間範圍（PH1：差距 +0.139，CI [−0.093, 0.370] 含 0，兩個結論都不成立）；融合 V（0.362）優於 FIXED。

**O1-09 E-ENC**
- 可主張：同一管線下 CLIP 預訓練特徵相對最佳替代特徵（PIX）在未讀 Z 上 +0.140 [0.042, 0.282]（去重 n=70：+0.180 [0.066, 0.290]）；RVIT≈PIX（增益來自預訓練權重而非 ViT 架構）。
- 不可主張：視覺為必要；FIXED 勝過 SubPCA（Z 上 −0.028，CI 含 0；點估計 SubPCA 0.692 > FIXED 0.664）；任何非視覺特徵都較差。TSB-AD-U 自此無乾淨確認集。

**O1-10 EA1／O1-11 SYN-1**
- 可主張：真實資料上 Δ1 與短中 lag 自相關峰值代理指標有關聯（ρ +0.45 [0.22, 0.68]，族群內僅 +0.19）；合成實驗中真週期使 CLIP 對 SubPCA 的優勢縮小（PER_LOW −0.144 [−0.183, −0.108]），平滑非週期背景最有利（PST_PERS +0.162）。
- 不可主張：週期性機制（H-PER `CONTRADICTED`）；CLIP 增益不分序列類型（已撤回）；合成結論外推至真實資料；memory-b 條件可估計 transductive 洩漏。

### 時間尺度（G1、G2、S1/S2）
**O1-12／13／14 G1**
- 可主張：A3 80 條確認集 w28 整體設定 raw ΔM1 +0.2451 [0.2229, 0.2656]（77/80）`G1_CONFIRM_PASS`；M2（causal EWMA）僅 +0.0641；NAB Art −0.0984（0/6）、AdEx −0.1633（1/5）`G1N_GUARDRAIL_FAIL`；repo 計數在 Art 上掩蓋傷害（0.5455→0.6667 vs Orion 不變 0.4444）。
- 不可主張：像素解析度為原因（窗長、拉伸、patch 統計、memory、窗口數同時變動）；效率（9.48×）；其他資料集；新穎性（等同論文附錄設定）；「最佳尺度取決於事件尺度」（已降為相關、因果未隔離）。

**O1-15 G2-D0／O1-16 P0／O1-17 P1／O1-18 FC**
- 可主張：粗分數有真實的挑窗訊號（K=10 覆蓋 0.531 vs 隨機 0.165）；5 條 A3 上 m=12 sparse memory 與 full memory 的局部 hybrid 增益接近；P1 gate 從未觸發（最長高分段 ≤169 < 240，H-CS 未被真正測試）；FC 單一幾何 `FC_PILOT_STOP`。
- 不可主張：「取回 65%／88%」是保證；memory 可壓縮 20× 無損；整個「解析度–脈絡」取捨無法解（只否定一種幾何）；MAXFUSE 近乎通過（事後）。

**O1-19 反向稽核**
- 可主張：附錄 w28 0.906 在 α≤0.5、三種計數、有無 EWMA、pooled／逐序列 oracle 的所有組合下最大 0.862；不限 α 時 unweighted contextual F1 退化為 1.000；EWMA 把 w28 落在前 1% 的比例由 0.5421 降到 0.2354。
- 不可主張：0.906 在任何評估器下都不可能（其他後處理未測）；根因已知（UNVERIFIED）。

**O1-20 S1／O1-21 S2**
- 可主張：預登記的三個告警算子均失敗（`S1_NO_NOVEL_METHOD`）；五個 label-blind median 規則失敗（`S2_NOT_IDENTIFIABLE_STOP`）；精確 pooled oracle NAB +0.080（全來自 AdEx）。
- 不可主張：序列內沒有任何 label-free 可分訊號（過度推論，已勘誤）；NAB 沒有可爭取空間（已撤回）。

### 決策層與幾何（H3／H4／H5／GX）
**O1-22 H3、O1-23 H4、O1-24 H5**
- 可主張：H3 具體 1% 尾端校準版本缺少 selection-matched null（`H3_DESIGN_STOP`，純算術）；H4 平均聚合在 fine-U AP +0.0554（4/5）但告警篩選失敗；H5 `H5_NO_INCREMENT`（label 前）。
- 不可主張：H5 降低 F1（未測）；H4 AVERAGING_HELPS 為穩健（RANDOM_OWNER 0.510 > MEAN 0.400）；任何跨資料集結論（n=5，反覆使用）。

**O1-25／26 GX**
- 可主張：渲染／參考記憶幾何改變分數量級（PAD query/FULL memory MAD 0.14146、0.11304、0.08422；PAD/PAD 0.00678、0.01142、0.03389）；工程 parity 144/144、最大差 0。
- 不可主張：PAD 改善偵測；唯一的「shape% vs rendering%」分解；排序不穩或排序可恢復（n=4 query 兩者皆不成立）；FIXED 下的 GX（NOT_ASSESSED）。

### 審查文件與 Stage 2
**O1-27／28／29／30／31／44**（審查、提案、有效性複審、渲染事實）
- 可主張：idx+1 與 0 基 board 的錯位是程式事實（H5 的 NaN 與 224/225 finite 計數佐證）；唯一獨立確認的改動（idx 修正）只在 raw 分數層（A4 +0.021），原 causal 告警路徑 AP 下降（A4 −0.020、A3 −0.032）。
- 不可主張：任何 Stage-1 改動經 Stage 2 後的端到端品質；跨論文 TSFM 數字作為同 split 基線；重設計模組（R2–R5、R7）已被驗證。

**O1-32／33 I38／I40**
- 可主張：FIXED+causal 在 A3 w240 讓候選命中 280→273、FP 候選 28→44、近失 19→42；FIXED+LC 命中 297、F1 0.469；A3 w28 FIXED+LC 命中 51、F1 0.279。
- 不可主張：時序與門檻上移可分離（16/19 同時成立）；LC 為精確補償；ZP 在候選層級優於 LC（w240 無）。

**O1-34／35／36／37 I42／I44／I46／I48**（12 條已讀序列，皆探索性）
- 可主張：GPT-4o（relay）在 A3 作者 prompt 下三個 α 都未超過 Stage 1（0.610／0.500／0.417 vs 0.612／0.519／0.444）；NAB α=0.001 單格 0.222→0.625（全來自 ADD）；非 A3 的刪除 14/14 為 FP；A3 的 ADD 命中 0/11。
- 不可主張：替代模型（Mistral、Llama）的失敗外推到 GPT-4o；GPT-4o（2024-11-20 snapshot）等於論文 Table 1 設定；NAB 增益穩健（CODE 與 CODE_REP 方向相反）；VLM 作為 FP 抑制器為新穎（先例 arXiv 2503.21833）。

### Stage 1 memory matching（MM／E-CTX）
**O1-38～42 MM 系列**
- 可主張：UCR 82 條 sequence-disjoint：OEWK−M0 +0.2901 [+0.2177, +0.3650]（73/82）`MEMORY_GAIN_CONFIRMED`；增益來自 median→kNN 的 order statistic（固定路徑算術拆解：原型形式＋self-matching set +0.1235、距離聚合 +0.1650，不是隔離的因果比例），時間排除約 0（+0.0016）；NAB（已讀）排除重疊窗口 +0.0263 [+0.0104, +0.0438]。
- 不可主張：source-disjoint／新 family holdout；時間排除或 k=3 是普遍主因（UCR k1 更好，WSD k3 更好）；WSD 改善（+0.0203，`INCONCLUSIVE`）；新穎性（Matrix Profile exclusion zone、MuSc、論文 all-pairs）；Facility domain 勝過 MP（−0.0695）。

**O1-43 E-CTX-0**
- 可主張（合成）：改一欄 patch 會改變他處 pixel-identical patch 的 token（0.0421 [0.0407, 0.0436]=0.18 Ḡ）；未偵測到有害的 false-alarm spill-over（ΔFAR −0.0010 [−0.0021, +0.0001]）。
- 不可主張：真實資料效果；解析度–脈絡兩難；事件層級誤報；非 reviewer PASS（owner 先授權執行）。

### 早期非 VLM（EARLY-01～10，低詳細度）
- DUET G0（`G0_NO_COMPELLING_SIGNAL`）、CvLoss S0（`S0_NO_ACTIONABLE_DEPENDENCE`）、IGAD G0（`G0_STANDARD_SURROGATE_SUFFICIENT`）、CANDI A1（`CONTAMINATION_BUT_NO_MATERIAL_HARM`）、frozen-CLIP P2（`P2_RECOVERY_STOP_UNPROMISING`）、HAI A pilot（`A_PILOT_STOP_NO_UNIQUE_RELATION_GAIN`）、O2/O2B/O2C（`O2C_NATIVE_SCORER_BLOCKED_STOP`）、P0.5–P0.7（`METHOD_NOT_ACCEPTED`）、reference-memory review（`MEMORY_NOVELTY_TOO_LOW_STOP`）、PaAno/TimeRCD/HYDRA triage（`NOVELTY_OR_BASELINE_SUBSUMED_STOP`）。
- 共通限制：多為合成／小樣本／單資料集；與 ViT4TS 相關性：DUET、CvLoss、IGAD 為多變量關係測度（低）；CANDI 為串流 memory 污染（與「ViT4TS memory 被污染」假說平行，低–中）；P2／HAI／O2 為多通道視覺（被 MLLM4TS 覆蓋）；EARLY-09 與 MM 系列直接相關（中）。

---

## (b) Vision vs numeric：各族／資料集的 macro VUS-PR（raw 分數）

### b1. 同 split、同評估器（E-CONFIRM；PR #37 預登記執行的 A4／NABU；A3／NABDEV 為描述）
來源：research/vlm4ts_o1_temporal_scale/e_confirm/results/ec_per_series.csv@4a70127; research/vlm4ts_o1_temporal_scale/e_confirm/results/ec_summary.json@4a70127（以 `ec_per_series.csv` 逐資料集重算 macro，與 `ec_summary.json` 的 A3／A4／NABU／NABDEV 合計一致；AWS 17 列含 1 條無標籤序列，標註 n=16）。基線：DIFF=|Δx|、MP=Matrix Profile（TSB-AD）、SubPCA、POLY（TSB-AD 預設超參數）、CHRONOS=Chronos-Bolt-base 殘差（自實作，context 50；TimesFM 未跑）。

| family (dataset) | status_in_project | n標註序列 | events | VUS_ORIG | VUS_FIXED | VUS_PONLY | VUS_DIFF | VUS_MP | VUS_SubPCA | VUS_POLY | VUS_CHRONOS | best_numeric | FIXED_minus_best_numeric |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YAHOOA3 | A3 (explored/dev) | 100 | 939 | 0.3762 | 0.4404 | 0.4955 | 0.9027 | 0.4764 | 0.1677 | 0.2900 | 0.8808 | DIFF | -0.4623 |
| YAHOOA4 | A4 (E-CONFIRM confirm, read) | 100 | 835 | 0.2336 | 0.2684 | 0.3407 | 0.6890 | 0.4576 | 0.0977 | 0.1684 | 0.7391 | CHRONOS | -0.4707 |
| artificialWithAnomaly | NABDEV Art (dev) | 6 | 6 | 0.2977 | 0.3037 | 0.2128 | 0.1363 | 0.7203 | 0.4004 | 0.4996 | 0.1507 | MP | -0.4166 |
| realAWSCloudwatch | NABU AWS (E-CONFIRM, read) | 16 | 30 | 0.3833 | 0.3876 | 0.3448 | 0.1506 | 0.1815 | 0.3448 | 0.4648 | 0.1666 | POLY | -0.0772 |
| realAdExchange | NABDEV AdEx (dev) | 5 | 11 | 0.3820 | 0.3746 | 0.3384 | 0.1689 | 0.1511 | 0.3051 | 0.3460 | 0.1851 | POLY | 0.0286 |
| realTraffic | NABU Traffic | 7 | 14 | 0.5617 | 0.5689 | 0.4995 | 0.1847 | 0.1515 | 0.5084 | 0.5385 | 0.2022 | POLY | 0.0304 |
| realTweets | NABU Tweets | 10 | 33 | 0.2922 | 0.2798 | 0.2291 | 0.1276 | 0.0962 | 0.2188 | 0.2572 | 0.1336 | POLY | 0.0226 |

- 解讀（描述性）：FIXED 僅在 AdEx（+0.0286）、Traffic（+0.0304）、Tweets（+0.0226）高於所有五個數值基線，且 AdEx／Traffic／Tweets 各只有 5／7／10 條序列；A3／A4／Art／AWS 皆輸（−0.46／−0.47／−0.42／−0.08）。最佳基線為事後取最大，偏向基線。
- 彙總（`ec_summary.json`，NABU＝AWS+Traffic+Tweets，33 標註序列）：FIXED 0.3934 vs POLY 0.4175（差 +0.0241，bootstrap CI [−0.0478, 0.102]）；A4：FIXED 0.2684 vs CHRONOS 0.7391（差 +0.4707，CI [0.4295, 0.5118]）。
- 與 baseline_audit 表（FIXED 0.304／0.388／0.375／0.569／0.280／0.440／0.268；最佳基線 0.720 MP／0.465 POLY／0.346 POLY／0.538 POLY／0.257 POLY／0.903 |diff|／0.739 Chronos）逐格一致（四捨五入）。

### b2. 外部資料族（E-EXPAND；P＝論文開發族、X＝TSB-AD-U 188 條）
來源：research/vlm4ts_o1_temporal_scale/e_expand/results/ex_per_series.csv@ec4b483（`ex_per_series.csv`，macro 為各族內序列平均；非視覺 10 基線：DIFF、ROLLMAD、STL、MP、POLY、SubPCA、IForest、ARIMA（閉式近似）、CHRONOS、TIMESFM-2.5）。

| group | family | n_series | FIXED | best_nonvision | best_nonvision_VUS | FIXED_minus_best_nonvision | best_overall |
|---|---|---|---|---|---|---|---|
| P | MSL | 27 | 0.5063 | IForest | 0.4659 | 0.0404 | FIXED |
| P | SMAP | 53 | 0.5677 | POLY | 0.4684 | 0.0993 | ORIG |
| P | YAHOOA1 | 67 | 0.5354 | TIMESFM | 0.6014 | -0.0660 | TIMESFM |
| P | YAHOOA2 | 100 | 0.8438 | CHRONOS | 0.9499 | -0.1061 | CHRONOS |
| X | CATSv2 | 1 | 0.4272 | MP | 0.3599 | 0.0673 | ORIG |
| X | IOPS | 15 | 0.5272 | POLY | 0.3102 | 0.2170 | FIXED |
| X | MGAB | 8 | 0.0052 | MP | 0.2890 | -0.2838 | MP |
| X | OPPORTUNITY | 27 | 0.5556 | SubPCA | 0.9139 | -0.3583 | SubPCA |
| X | Power | 1 | 0.1344 | MP | 0.1456 | -0.0112 | ORIG |
| X | SED | 2 | 0.0884 | IForest | 0.8004 | -0.7120 | IForest |
| X | SMD | 33 | 0.7601 | POLY | 0.6121 | 0.1480 | FIXED |
| X | SWaT | 1 | 0.1622 | SubPCA | 0.3930 | -0.2308 | SubPCA |
| X | Stock | 8 | 0.7731 | TIMESFM | 0.9878 | -0.2147 | TIMESFM |
| X | TAO | 2 | 0.8622 | ROLLMAD | 1.0000 | -0.1378 | ROLLMAD |
| X | UCR | 70 | 0.2255 | MP | 0.3397 | -0.1142 | MP |
| X | WSD | 20 | 0.6837 | POLY | 0.4106 | 0.2731 | PONLY |

- X 整體：FIXED 0.459、SubPCA 0.334、POLY 0.285（E-EXPAND 結果文件）；FIXED 勝過所有 10 個非視覺基線的族：IOPS、SMD、WSD、CATSv2（4/12，其中 CATSv2 只有 1 條序列）。P：MSL、SMAP 勝過；A1（TimesFM）、A2（Chronos）輸。
- Z（E-ENC，未讀保留集）：FIXED 0.664 vs SubPCA 0.692、SubPCA_S240 0.652、IForest 0.630（去重 n=70：FIXED 0.623、SubPCA 0.650）。逐族表未獨立重算（Z 的逐族檔：`e_enc/results/ee_per_series.csv` 可算，未做）。

---

## (c) 文件之間的矛盾／過時敘述（以 commit 檔案為準）

1. **Stage 2 是否存在**：`VLM4TS_OPTIMIZATION_EFFECTIVENESS_REVIEW_2026-10-29.md` 寫「repo 沒有任何 Stage 2（VLM）呼叫或結果」並把一切記為 `NOT_ASSESSED_END_TO_END`；但 I42／I44（2026-10-29）、I46／I48（2026-10-30）已在 main（替代模型與 relay GPT-4o，12 條已讀序列）。端到端論述應以 O1-34～37 為準。
2. **MM 狀態**：`O1/README.md` 開頭 banner 引述 `MM3_CONFIRM_BLOCKED_PENDING_DATA_CONTRACT`；`mm/README.md`（2026-11-02 之後）已有 P3：UCR `MEMORY_GAIN_CONFIRMED`，Reviewer gate `UCR_MEMORY_GAIN_PROTOCOL_PASS / CLAIM_SCOPE_REVISION_REQUIRED / MM4_NOT_AUTHORIZED`。
3. **PR 狀態**：`research/RESEARCH_STATUS_2026-10-24.md`（更新至 2026-11-02）寫 Stage 2 stacked PRs #37–#49 仍開啟；origin/main 已包含 `i38`–`i48`、`e_align`…`syn1` 等內容。
4. **上游 y 軸／縮放**：`research/vlm4ts_reference_memory/RESEARCH_REVIEW.md` 寫呼叫 `y_scale=None`（每窗 auto y limits）；`PHASE_R_PROTOCOL.md`、`vlm4ts_mechanism_audit.md`、`mm/P51_REVIEW_CORRECTIONS.md` 指出 CLI 預設 `standardization=True` → 全序列 detrend＋MinMax、`ylim(0,1)`（同 markersize 0.1 vs 函式預設 2 的「函式預設 vs CLI 實際值」問題）。P1 設計文件的「每窗獨立 min-max」已在 P51 勘誤。
5. **G1 增益是否被 bug 混雜**：獨立審查 N1／RC1 說「G1 增益混雜 bug，不能當時間尺度證據」；E-ALIGN 顯示修正後 w28−w240 差距擴大（pilot20 0.217→0.388），審查的 N1 為過度推論，且審查的合成預測（w240 偏移 −7；w28 FIXED 改變 <0.02）與實測（−2；+0.183）不符。審查報告保留原文並加更正。
6. **E-ALIGN 的判定層級**：預登記判定是 `E_ALIGN_STOP_NEGLIGIBLE`（A4 未用）；其後的 Stage 1 為探索性，且主效應 0.050021 正好在 0.05 門檻；之後 E-CONFIRM 在 A4 上只得 +0.0210。README／PR 標題曾只呈現 raw 指標（OPT review Q1 承認）。
7. **ZP vs LC**：E-CONFIRM S2（AP 層級）`NONTIMING_COMPONENT`：A4 ZP−LC +0.0257 [0.0129, 0.0385]；I40（候選層級，w240 點異常）ZP 無 LC 以外增量（A3 命中 −7、FP −10、F1 −0.005）。AP 與候選指標分歧。
8. **E-ENC vs EA1／SYN-1**：E-ENC 描述 CLIP 相對 PIX 的優勢在 LONG 最大；EA1 描述 CLIP 相對 SubPCA 對短事件較有利（不同對照對象，EA1 自己註明「情境型／長事件靠視覺」未得到支持）。EA1 的「週期性」解讀被 SYN-1 `H-PER = CONTRADICTED` 推翻，EA1 勘誤 E1 也撤回「週期性」措辭。
9. **H4 標籤**：`H4_AVERAGING_HELPS`（結果文件）vs 審查 N8「`CONTRADICTED`」：RANDOM_OWNER 控制臂 fine-U AP 0.510154 高於 MEAN 0.400123。
10. **G1N 結語**：`G1_NAB_RESULT.md` 仍寫「最佳時間尺度與事件尺度相依」；`O1_REAUDIT_FINDINGS.md` §D.2.5 改為「與資料集特性相關，因果未隔離」（G1N 文件未改）。
11. **G2 成本與壓縮宣稱**：P0 原文「memory 可壓縮約 20× 無損」→ 勘誤；cascade 成本 1.44× → 1.88×（cache 對 cache），m=25 為 2.40×；P1 表 no-cache F hybrid 287／5.74× → 297／5.94×。
12. **Phase R 範圍**：`R_REPRODUCED` 只重現 w240；舊 README／banner 曾寫成「重現 ViT4TS」（DOCUMENTATION_ONLY，已更正）。附錄 w28 0.906 未重現。
13. **計數規則**：任務敘述稱論文指標為「unweighted contextual event F1-max」；baseline_audit 指出附錄公式、程式碼 pair-counting、Orion unweighted 是三種不同規則，Table 1 只能由程式碼規則重現。
14. **A4 重現**：10/11 格重現，A4 0.442 vs 0.565；歸因於未實作的 change-point 標準化是 UNVERIFIED。E-CONFIRM 報 A4 80 正／19 負，OPT review 由四捨五入 CSV 重算為 79／19／2（不影響判定）。
15. **S2／H5 原文**：S2 原文「NAB 沒有可爭取的空間」已被精確 pooled oracle（NAB +0.080）撤回但原文保留；H5 kill-test 文件稱成因未辨識，root-cause 文件以原始碼推導 idx+1→NaN 並自限為「不能確認 view58 的實際座標」，recovery 實測 raw finite 224/225。
16. **GX 排序**：技術複審 banner 以 TS4「PAD/PAD Spearman 仍 0」作為最重要反例；獨立審查 N5 判定該量測效度 UNVERIFIED（n=4、canonical 4 個 query 幾乎相等、PAD native median 被空白欄主導）。
17. **n 的口徑**：E-ENC 結果寫 P n=244（有標註）；`ee_per_series.csv` P 組有 247 列（3 條 YAHOOA1 無 VUS）。E-CONFIRM AWS 17 列／16 標註。
18. **MM 機制敘述**：RXF「約 95% 增益來自時間排除」為三臂代數分解而非不變比例（已限縮）；UCR 上時間排除 +0.0016（無差異）。

---

## 5. 範圍聲明與重算驗證
- 逐列 `ver` 斷言：每列的關鍵數字字串都已用程式對 commit 檔案文字做存在性檢查（不符會中止）。
- 由原始 CSV 重算並與文件一致：G1 confirm（M1_A 0.0650、M1_B 0.3101、Δ+0.2451、77 正）；E-ALIGN A3 w240 M1 0.0665／0.1165／0.1335、ΔM1 0.050021（90 正）、M2 0.0819／0.0500；w28 pilot20 M1 0.2891／0.4720（文件 0.4719，CSV 5 位小數捨入）／0.5586；E-ENC P／X／Z macro VUS-PR FIXED 0.666／0.459／0.664；E-CONFIRM 各資料集 VUS-PR 與 baseline_audit 表一致。重算結果存於 `recompute_checks.json`（工作區，未另行提交為 artifact）。
- 未做：bootstrap CI 重算（引自原文件）、Z 逐族 VUS 表、各 STOP 之外的 reviewer 留言原文取回（repo 內只有各文件引述的 comment 編號／標籤；GitHub 留言未讀）。`reviewer_verdict_quote` 欄僅包含 committed 檔案內出現的字串，其餘寫 `NOT_ASSESSED`。
