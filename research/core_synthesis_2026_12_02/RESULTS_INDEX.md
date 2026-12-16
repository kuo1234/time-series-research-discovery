# ViT4TS++ 結果索引

> 本索引依目前分支可讀的日誌、預登記、報告整理；數字照錄來源，不重新計算。狀態反映文件所記錄的進度，不代表本索引另行檢查遠端程序。

## 目前的結論（2026-12-16）

- **Stage 7 主方法線**（586 條／286 組的巢狀外折；已曝光 DEV）：
  - Phase 1 零樣本組合 `NO_ZERO_SHOT_GAIN`（最終組合 B0）；
  - P2 監督閘控 `READOUT_NO_GAIN`；
  - P3 兩臂 `P3_NO_GAIN`；
  - **P4-ROUTE 逐欄路由 `P4_EFFECTIVE`**：ROUTE − P2 `+.0403 [+.0257,+.0561]`；
  - P4-ROUTE+PT（逐點專家）`P4_NO_GAIN`。
- **P4-ROUTE 的主張範圍很窄**：
  - 對同條件的整序列模型選擇 MSAD-Vote 是 `+.0166 [−.0084,+.0420]`：優越性未成立，等效性也未驗證；
  - 沒有勝過長度樹 LEN；
  - UCR 上逐欄權重反而有害；
  - 機制拆解顯示，增益主要來自「權重變化 × 各專家平均分數」這一項，而不是權重與當下訊號的交互作用。
- **來源分組有洩漏，重跑後增益大幅縮小**：SMD 與 Exathlon 的同源序列跨折。以來源隔離的 `groups_v2` 重跑後，ROUTE − P2 從 `+.0403` 降到 `+.0161 [+.0006,+.0320]`（`P4_POSITIVE_SMALL`）；ROUTE − SERIES 從 `+.0336` 降到 `+.0057`（跨零），「逐欄勝過整序列」的證據消失；MSAD-Vote − B0 從 `+.0314` 降到 `+.0042`（跨零）。
- **Stage 6 ALIGN**：`ALIGN_NO_GAIN`（估計的時間對齊不比不對齊或刻意錯位更有用）。
- **Stage 12（目前方向，issue #122）**：依週期定窗長沒有優勢（`NO_PERIOD_ADVANTAGE`）；只用前綴當參考與統計量掉 `.207`（`PREFIX_PENALTY_LARGE`）。研究問題改為時間結構感知（相位、轉換、週期長度），正在做漏報分類小試驗。
- **EDB：BLOCKED，保持封存**。沒有任何路徑滿足 A8 的條件 (a)–(c)；P4-ROUTE 只差 UCR 守衛（CI 下界 −.054，門檻 > −.05）。
- **外部確認**：目前沒有足夠的獨立資料。3W 與 CARE 都不足；+.03 的效應約需 150 個獨立來源。
- **探索支線都沒有正向證據**：
  - Stage 8：VLM 候選重選、畫法比較；
  - Stage 9：固定投影；
  - Stage 10：VLM 回寫；
  - Stage 11：製程時鐘、時頻候選、多相位、開放構想。
- **較早的階段**：
  - Stage 5 的 P1–P4 未建立可轉移的方法增益；P5 的 `+.100` 依預登記 STOP。
  - Stage 6 的機制修正沒有轉成特異的自然任務效益。

## 實驗結果

欄位中的「判定」照日誌／報告用語；若來源沒有 CI 或沒有結果，明確標示未提供。

### Stage 5 — 監督讀出與參考可信度

| 代號 | 目的（一句話） | 預登記與修正案 | 主機 | 判定 | 關鍵數字（含 CI） | 主要檔案 | 狀態 |
|---|---|---|---|---|---|---|---|
| S5-P1 | 檢驗真實標註監督的時間欄讀出能否改善零樣本 PCW_x30。 | [`PREREG_S5_P1.md`](stage5/PREREG_S5_P1.md) + A1 | kuo | 依預登記不升級 P2；保留機制分析。 | M4−PCW_x30：全體 VUS-PR `+.049 [.024,.073]`；UCR `−.173 [−.276,−.081]`、NONUCR `−.077 [−.155,−.005]`，觸發分層傷害守衛。 | [`STAGE5_LOG.md`](stage5/STAGE5_LOG.md)；[`S5_P1_REPORT.md`](stage5/agents/S5_P1/S5_P1_REPORT.md) | 完成 |
| S5-P2 | 檢驗專家閘控與型態平衡取樣能否補救 P1 的分層缺口。 | [`PREREG_S5_P2.md`](stage5/PREREG_S5_P2.md) + C1 | kuo | 依預登記停止；不執行 DEV-B。 | M5b−PCW_x30 `+.045 [.027,.063]`；UCR `−.085 [−.153,−.018]` 未過守衛。M5−M4 閘控 `+.018 [.003,.033]`；M5b−M5 平衡取樣 `−.021`。 | [`STAGE5_LOG.md`](stage5/STAGE5_LOG.md)；[`S5_P2_REPORT.md`](stage5/agents/S5_P2/S5_P2_REPORT.md) | 完成 |
| S5-P3 | 檢驗以 label-free 特徵在監督讀出與 PCW_k3 間路由，並以 DEV-B 一次性驗證。 | [`PREREG_S5_P3.md`](stage5/PREREG_S5_P3.md) | kuo | DEV-B 判 `DEV_B_FAIL`，不重跑、不調整。 | R−PCW_x30：全體 `+.084 [.050,.117]`；MULTI `+.108 [.071,.146]`；UCR `+.030 [.014,.047]`；NONUCR `−.052 [−.154,+.026]`，越過 −.05 守衛。 | [`STAGE5_LOG.md`](stage5/STAGE5_LOG.md)；[`S5_P3_REPORT.md`](stage5/agents/S5_P3/S5_P3_REPORT.md) | 完成 |
| S5-P4 | 檢驗保真專家閘控路由，並在 INCART-S 做一次外部評估。 | [`PREREG_S5_P4.md`](stage5/PREREG_S5_P4.md) + C1/C2/A1 | kuo | 外部主要結果 `HARMFUL`。 | 開發 R4−PCW_x30 `+.048 [.032,.063]`；INCART-S R4−PCW_x30 `−.108 [−.201,−.013]`（15 病人／34 筆）；R4−EGR-v2 `−.184 [−.306,−.067]`。 | [`STAGE5_LOG.md`](stage5/STAGE5_LOG.md)；[`S5_P4_REPORT.md`](stage5/agents/S5_P4/S5_P4_REPORT.md)；[`S5_REVIEW_R10.md`](stage5/reviews/S5_REVIEW_R10.md) | 完成 |
| S5-P5 | 檢驗參考支持度／可信度代理是否可特異修復副本遮蔽並支援方法增益。 | [`PREREG_S5_P5.md`](stage5/PREREG_S5_P5.md) v1.2 + E1-A/E1-B | kuo | 依決策表 STOP；不開 P6。`+.100` 是整套 EGR-RR 讀出相對 PCW_x30 的開發差，不能歸因為 RR 的獨立增量。 | D-A EGR-RR−PCW_x30 `+.100 [.082,.117]`；RR−EGR-old `+.0086 [.0002,.017]`；RR−RR-shuffle `+.0044 [−.003,.011]`；INCART RR−EGR-old `−.037 [−.066,−.009]`。 | [`STAGE5_LOG.md`](stage5/STAGE5_LOG.md)；[`S5_P5_REPORT.md`](stage5/agents/S5_P5/S5_P5_REPORT.md)；[`S5_REVIEW_R10.md`](stage5/reviews/S5_REVIEW_R10.md) | 完成 |
| S5-EDB／S7-EDB 稽核 | 稽核 EDB 的來源血緣、標籤轉換與保管契約，不是效能評估。 | [`PREREG_S5_P5.md`](stage5/PREREG_S5_P5.md) §7；[`PREREG_S7_EDB.md`](stage7/PREREG_S7_EDB.md) A1/A3/A6/A7 | metadata／保管端；S7 稽核記於 repo | 初始血緣審核判 EDB `INELIGIBLE`（可認證 lineage-clean cohort 為 0）；其後 Stage 7 標籤契約稽核 `PASS`，但未評分、未解封。兩次稽核範圍不同。 | 初始圖：90 records、79 groups；排除 31 組後 48 組僅為 sensitivity 候選。後續 S7 稽核：89 筆合格、排除 11 筆、62 個有效受試者群；保管稽核彙總另曾記 87/89、0、2。 | [`EDB_SUBJECT_GRAPH_REPORT_V1.md`](stage5/agents/S5_DATA/EDB_SUBJECT_GRAPH_REPORT_V1.md)；[`EDB_EXPOSURE_LOG_V1.md`](stage5/agents/S5_DATA/EDB_EXPOSURE_LOG_V1.md)；[`STAGE7_LOG.md`](stage7/STAGE7_LOG.md)；[`S7_EDB_FIX_BEFORE_SCORE_REMEDIATION_REPORT.md`](stage7/agents/S7_EDB/S7_EDB_FIX_BEFORE_SCORE_REMEDIATION_REPORT.md) | 完成（稽核）；評分待執行 |

### Stage 6 — 機制探針、效用與可修補空間

| 代號 | 目的（一句話） | 預登記與修正案 | 主機 | 判定 | 關鍵數字（含 CI） | 主要檔案 | 狀態 |
|---|---|---|---|---|---|---|---|
| S6-W3-mini | 在相同讀出契約下比較預訓練視覺表徵、隨機 ViT 與 raw 對照。 | [`STAGE6_PLAN_DRAFT.md`](stage6/STAGE6_PLAN_DRAFT.md) §4 + S6-A3/A5；共用 [`S6_ANALYSIS_CONTRACT.md`](stage6/agents/S6_W0/S6_ANALYSIS_CONTRACT.md) | kuo | 預訓練表徵相對 random/raw 有優勢；CLIP 特異／語言對齊優勢未確立。 | 原生參考 CLIP−DINOv1：AP `−.010 [−.065,.047]`、候選召回 `−.015 [−.067,.028]`、VUS-PR `+.047 [.006,.095]`。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_W1_REPORT.md`](stage6/agents/S6_W1/S6_W1_REPORT.md) | 完成 |
| S6-W1b′ | 在計分 patch 像素不變時，測試視窗外情境排列是否改變其分數。 | [`STAGE6_PLAN_DRAFT.md`](stage6/STAGE6_PLAN_DRAFT.md) S6-A6/A8 + R11 更正 | kuo | 按原分流解除 `FULL_W2_Q` 暫停；應稱「拼接 context 敏感性」，不代表已證明自然異常效用。 | q2′ C_ctx′ `+2.53 [1.61,3.46]`（13 組）；q3′ C_ctx′−C_ctx′_mask `+2.16 [1.38,2.94]`；CI 照報告原格式。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_E1_REPORT.md`](stage6/agents/S6_E1/S6_E1_REPORT.md) | 完成 |
| S6-E1 | 分解末層 residual／FFN／attention 變體下的 halo 與副本遮蔽探針。 | [`STAGE6_PLAN_DRAFT.md`](stage6/STAGE6_PLAN_DRAFT.md) S6-A6/A7/A8 + R11 更正 | kuo、lab（依報告，各自完成比較） | 取捨依表示與 PCW 幾何契約而異；不得簡化成「移除 residual 即純局部」。 | 管線契約：標準版正常 ΔQ `+1.36`、弱目標 ΔR `−3.77`、C_ctx′ `+2.53`；固定標準 PCW 下 residual 的弱 ΔR raw 由 `−.042` 變 `+.016`（40/40 組為正）。來源未在此列提供上述每項 CI。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_E1_REPORT.md`](stage6/agents/S6_E1/S6_E1_REPORT.md) | 完成 |
| S6-A12 | 檢查 residual × 統計幾何、最近參考身分與接縫／遠端因素的替代解釋。 | [`STAGE6_PLAN_DRAFT.md`](stage6/STAGE6_PLAN_DRAFT.md) S6-A12 + R11/R12 措辭更正 | kuo | 主要是描述性識別補充；顯示均值×covariance 交互及幾何塌縮風險，不是方法效益判定。 | 強遮蔽需變體自有均值與 covariance 同時出現；交互 `−.044`。有效 rank 約 55–60（固定標準統計量）對管線契約約 300。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_E1_REPORT.md`](stage6/agents/S6_E1/S6_E1_REPORT.md) §11 | 完成 |
| S6-key-block | 以特異 attention 邊刪除和等量隨機欄對照，檢驗 halo 傳遞路徑。 | [`STAGE6_PLAN_DRAFT.md`](stage6/STAGE6_PLAN_DRAFT.md) S6-A8/A7；R11 修正解讀 | kuo、lab | 兩個所測預訓練 checkpoint 的刪邊較對照更能降低 ΔQ；單一隨機初始化未確立特異下降。不是可加的自然傳遞份額。 | 修正版 KB_TARGET 特異縮減：CLIP 正常 `.39`、弱目標 `.49`；DINOv1 `.29`、`.42`；隨機 ViT `−.04`、`−.46`。正式數字以 `results/S6_E1_keyblock_target_fixed.json` 為準；CI 見報告／JSON。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_E1_REPORT.md`](stage6/agents/S6_E1/S6_E1_REPORT.md)；[`S6_E1_keyblock_target_fixed.json`](stage6/agents/S6_E1/results/S6_E1_keyblock_target_fixed.json) | 完成 |
| S6-GEO | 檢驗移除末層 residual 的幾何路徑能否提升自然資料排序。 | [`PREREG_GEO.md`](stage6/PREREG_GEO.md) + GEO-A1 | lab | `GEO_NO_GAIN_SINGLE_HARMFUL`；機制探針改善未轉成自然任務效用。 | G3−G0 VUS-PR `−.0105 [−.0220,+.0008]`；G1 b 路徑−G0 `−.0461 [−.0616,−.0308]`。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_GEO_REPORT.md`](stage6/agents/S6_GEO/S6_GEO_REPORT.md) | 完成 |
| S6-W2-Q | 檢驗多層輸入及選擇性目標是否減少 halo 並保留自然效用。 | [`PREREG_W2.md`](stage6/PREREG_W2.md) + W2-A2 | lab | 主要 halo 判準未通過；只支持對指定人工共窗尖峰探針較穩健，不能宣稱自然 halo 已修復。 | Q2−Q1 主要 halo `−.13 [−1.63,1.38]`；Q2−Q3 `+.82 [−.91,2.48]`；次要 point AP Q2−Q1 `+.0085 [.0027,.0147]`；VUS-PR `+.003 [−.003,.010]`。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_W2Q_REPORT.md`](stage6/agents/S6_W2Q/S6_W2Q_REPORT.md) | 完成 |
| S6-HEADROOM | 以標籤知情干預估計指定參考清洗／clean-view 操作的修補空間。 | [`PREREG_HEADROOM.md`](stage6/PREREG_HEADROOM.md) + HEADROOM-A1 | lab2 | H-R 證據不足；H-Q 是負值；H-RQ 屬潛在改善空間分級，不等同部署方法增益。 | x30 VUS-PR：H-R−H0 `+.0193 [.0091,.0296]`（證據不足）；H-Q−H0 `−.0010 [−.0051,.0020]`；H-RQ−H0 `+.0206 [.0100,.0311]`；交互 `+.0022 [−.0008,.0063]`。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_HEADROOM_REPORT.md`](stage6/agents/S6_HEADROOM/S6_HEADROOM_REPORT.md) | 完成 |
| S6-W2-R | 檢驗配對參考讀出 C 是否比 query-only 與打亂配對更有效。 | [`PREREG_W2.md`](stage6/PREREG_W2.md) + W2-A1/A2 | kuo | `W2R_NOT_SUPPORTED`；未確立正確配對特異增益或副本遮蔽修復。C-xshuffle、C-scalar 未執行，向量必要性未測。 | 511 序列／381 組：C−B VUS-PR `+0.007813 [0.002727,0.012979]`；C−C-shuffle `+0.003211 [−0.002332,0.008479]`。 | [`STAGE6_LOG.md`](stage6/STAGE6_LOG.md)；[`S6_W2R_REPORT.md`](stage6/agents/S6_W2R/S6_W2R_REPORT.md) | 完成（主分析） |
| S6-ALIGN | 比較估計時間對齊與錯位對照對配對讀出的額外價值。 | [`PREREG_ALIGN.md`](stage6/PREREG_ALIGN.md) + ALIGN-A1/A2 | kuo GPU | **`ALIGN_NO_GAIN`**：AL1、AL2、AL4 未通過，AL3（不比 B 差）通過。用 `groups_v1` 分折（已揭露）。 | 511 條／381 組：C-align − C-full `+.0012 [−.0030,+.0059]`；C-align − C-misalign `+.0024 [−.0032,+.0086]`；C-align − B `+.0090 [+.0034,+.0148]`；groups_v2 計分敏感度結論相同。 | [`formal/analysis_report.md`](stage6/agents/S6_ALIGN/formal/analysis_report.md)；[`STAGE6_LOG.md`](stage6/STAGE6_LOG.md) | 完成（#109） |
| S6-RESOLUTION | 以不同重疊視窗拼接方式檢查點分數的時間解析度假說。 | 探索性；決策見 [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md) 方向 A 第二輪安排 | lab2（CPU） | R3 被視為 VUS 邊界容差的產物，不是方法增益。 | P5 511 條／381 組：R3 − R0 VUS-PR `+.0153 [.0107,.0201]`，但 AP `−.014 [−.019,−.009]`；R1 `−.051`、R2 `−.060`。 | [`RESOLUTION_REPORT.md`](stage6/agents/S6_RESOLUTION/RESOLUTION_REPORT.md)；[`STAGE6_LOG.md`](stage6/STAGE6_LOG.md) | 完成（#110） |

### Stage 7 — ViT4TS++ 主方法線

586 條／286 組（`groups_v1`）的巢狀外折估計，組等權、組級 bootstrap；都在已曝光的 DEV 上。最新的總表在 [`S7_DECISION_FULL.md`](stage7/agents/S7_RUN/S7_DECISION_FULL.md)，由 [`decide.py`](stage7/agents/S7_DECIDE/decide.py) 依預登記重算。

| 代號 | 目的（一句話） | 預登記與修正案 | 主機 | 判定 | 關鍵數字（含 CI） | 主要檔案 | 狀態 |
|---|---|---|---|---|---|---|---|
| S7-Phase 1 | 以零樣本組合在來源組巢狀框架中選擇基礎系統。 | [`PREREG_S7.md`](stage7/PREREG_S7.md) + S7-A1/A3/A6/A7 | kuo | `NO_ZERO_SHOT_GAIN`；全池最終組合 = B0。 | 外折組合 − B0 `+.0004 [−.0010,+.0017]`；單一元件：R2 `+.016`（UCR `−.069`）、T7 `+.009`。 | [`phase1_formal/`](stage7/agents/S7_RUN/phase1_formal/)；[`STAGE7_LOG.md`](stage7/STAGE7_LOG.md) | 完成 |
| S7-P2 | 在 Phase 1 最終組合上訓練監督閘控讀出。 | [`PREREG_S7_P2.md`](stage7/PREREG_S7_P2.md) + A1–A3 | kuo | `READOUT_NO_GAIN`。閘門不含 P5 EGR 的 novelty8（已揭露）。 | P2 − P1 `+.0073 [−.0179,+.0311]`；UCR `−.0529 [−.0938,−.0137]`；P2 − APP `+.0983`；去 OPPORTUNITY `−.0144`。 | [`phase2_formal/`](stage7/agents/S7_RUN/phase2_formal/)；[`P2_PRE_RESULT_AUDIT.md`](stage7/agents/S7_AUDIT/P2_PRE_RESULT_AUDIT.md) | 完成（#106） |
| S7-P3 | 以 P2 為對照，檢驗 pairwise 排序（RANK）與局部路徑（PATH）。 | [`PREREG_S7_P3.md`](stage7/PREREG_S7_P3.md) v1 | kuo | 兩臂 `P3_NO_GAIN`（Holm）。 | RANK − P2 `−.0081 [−.0220,+.0055]`；PATH − P2 `+.0140 [+.0004,+.0276]`，Holm 調整後 p `.090`。 | [`phase3_formal/`](stage7/agents/S7_RUN/phase3_formal/) | 完成（#107） |
| S7-P4-ROUTE | 在零樣本證據路徑之間做逐欄（16 點）監督路由。 | [`PREREG_S7_P4.md`](stage7/PREREG_S7_P4.md) v1 + A1–A6 | kuo | **`P4_EFFECTIVE`**；主張範圍見下兩列。 | ROUTE − P2 `+.0403 [+.0257,+.0561]`（三層皆正）；− SERIES `+.0336 [+.0168,+.0503]`；− LEN `+.0230 [−.0012,+.0476]`；− B0 `+.0480`，去 OPPORTUNITY `+.0166` 跨零；UCR − B0 CI 下界 `−.054`。 | [`phase4_formal/`](stage7/agents/S7_RUN/phase4_formal/)；[`P3_P4_PRE_RESULT_AUDIT.md`](stage7/agents/S7_AUDIT/P3_P4_PRE_RESULT_AUDIT.md) | 完成（#115） |
| S7-P4-ROUTE+PT | 加入逐點數值專家 PT（一階差分 robust-z）。 | P4-A2/A3 | kuo | `P4_NO_GAIN`；不進 EDB。 | ROUTE+PT − ROUTE `−.0035 [−.0119,+.0047]`，UCR `−.021`；事件長度中位數 = 1 的子集 `+.031 [+.007,+.059]`；點 AP 有改善。 | [`phase4_pt_formal/`](stage7/agents/S7_RUN/phase4_pt_formal/) | 完成 |
| S7-P4-A5 | MSAD 的公平復現（同候選池、同折）與不訓練的 OE。 | P4-A5 | kuo GPU | `COMPARABLE_TO_MODEL_SELECTION`：優越性未成立、等效性未驗證；ROUTE 勝過 OE 與 MSAD-local。 | ROUTE − MSAD-Vote `+.0166 [−.0084,+.0420]`（UCR `−.054`，去 OPPORTUNITY `−.0035`）；ROUTE − OE `+.0691`；MSAD-Vote − B0 `+.0314 [+.0171,+.0467]`。 | [`phase4_msad_formal/`](stage7/agents/S7_RUN/phase4_msad_formal/)；[`NOVELTY_MAP.md`](stage7/agents/S7_P4/NOVELTY_MAP.md) | 完成 |
| S7-EDB | 依凍結選擇表選出最多一個系統做外部轉移評估。 | [`PREREG_S7_EDB.md`](stage7/PREREG_S7_EDB.md) A6–A9 | — | **BLOCKED，保持封存**；未準備 INCART、未讀任何 EDB 資料。 | P3 兩臂 (a) 不成立；P4-ROUTE (c) 不成立；P2、P1 不成立。 | [`S7_DECISION_P2_P3_P4.md`](stage7/agents/S7_RUN/S7_DECISION_P2_P3_P4.md) | 完成（#108） |
| S7-P4-A7 | 獨立審查後的診斷：局部對應、來源核查、小項目、新資料資格。 | P4-A7 | kuo、CPU | 局部對應：全體與 TSB 支持，UCR 不支持；SMD／Exathlon 同源跨折；3W／CARE 不足以做確認。 | 權重沿時間平移：ROUTE − SHIFT `+.253 [+.216,+.289]`；來源合併後 ROUTE − P2 `+.029 [+.016,+.043]`；P2 影子與序列版 190 值逐位元相同。 | [`LOCAL_ALIGNMENT_REPORT.md`](stage7/agents/S7_P4_DIAG/LOCAL_ALIGNMENT_REPORT.md)；[`SOURCE_AUDIT_REPORT.md`](stage7/agents/S7_SOURCE_AUDIT/SOURCE_AUDIT_REPORT.md)；[`DATA_ELIGIBILITY_REPORT.md`](stage7/agents/S7_3W_AUDIT/DATA_ELIGIBILITY_REPORT.md) | 完成 |
| S7-P4-A8/A9 診斷 | 權重與分數的拆解、候選重播、轉秩 × 專家選擇、等權推論對照。 | P4-A8 A、P4-A9 第 1–3 點 | kuo、CPU | 候選重播與 2×2：沒有可推薦的通用規則；拆解：增益主要來自權重變化 × 各專家平均分數，UCR 與 TSB-MULTI 方向相反。 | 拆解 VUS-PR：只用平均權重 `.6134`、加權重偏移項 `.6735`、加交互項 `.6455`、完整 `.6815`；UCR 上完整 − 加交互項 `−.0539`；等權對照：ROUTE − 同模型七路各 1/7 `+.0494 [+.0276,+.0714]`（UCR `−.0601`、TSB-MULTI `+.0641`、TSB-SINGLE `+.0556`），等權 − OE `+.0197`。 | [`S7_P4_REPLAY/`](stage7/agents/S7_P4_REPLAY/)；[`DECOMPOSITION_REPORT.md`](stage7/agents/S7_P4_DIAG/DECOMPOSITION_REPORT.md) | 完成 |
| S7-來源隔離重跑 | 以 `groups_v2` 重跑 Phase 1 選擇、P2、ROUTE、SERIES、LEN、MSAD、OE。 | P4-A8 B、P4-A9 第 4 點 | lab A6000 | 主分析 **`P4_POSITIVE_SMALL`**（與原判定並列，不取代）；原分組的增益大多來自同源洩漏。 | 559 條／226 組：ROUTE − P2 `+.0161 [+.0006,+.0320]`；− SERIES `+.0057 [−.0143,+.0255]`；− MSAD-Vote `+.0061`；− LEN `+.0037`；− B0 `+.0103`（後四者跨零）；− OE `+.0327 [+.0065,+.0581]`；MSAD-Vote − B0 `+.0042`。 | [`main_formal/`](stage7/agents/S7_SRC_RERUN/main_formal/)；[`proxy_formal/`](stage7/agents/S7_SRC_RERUN/proxy_formal/)；[`groups_v2.csv`](stage4/data_manifests/groups_v2.csv) | 完成；代理分組版（586 條／233 組，含 OPPORTUNITY）`P4_NO_GAIN`：ROUTE − P2 `+.0100 [−.0045,+.0250]`，其餘比較全部跨零 |

審查紀錄：[`S7_P2_P3_P4_INDEPENDENT_REVIEW_55bf91a.md`](stage7/agents/S7_AUDIT/S7_P2_P3_P4_INDEPENDENT_REVIEW_55bf91a.md)、[`S7_REVIEW_FOLLOWUP_3d9ea80.md`](stage7/agents/S7_AUDIT/S7_REVIEW_FOLLOWUP_3d9ea80.md)、[`S7_REVIEW_FOLLOWUP_2_73d276d.md`](stage7/agents/S7_AUDIT/S7_REVIEW_FOLLOWUP_2_73d276d.md)；回覆：[`S7_REVIEW_RESPONSE_a63476b.md`](stage7/agents/S7_AUDIT/S7_REVIEW_RESPONSE_a63476b.md)、[`S7_REVIEW_RESPONSE_2_859d68d.md`](stage7/agents/S7_AUDIT/S7_REVIEW_RESPONSE_2_859d68d.md)。

### Stage 8 — 平行探索支線（不替代 ViT4TS++ 主結果）

| 代號 | 目的（一句話） | 預登記與修正案 | 主機 | 判定 | 關鍵數字（含 CI） | 主要檔案 | 狀態 |
|---|---|---|---|---|---|---|---|
| S8-G0 | 判斷固定候選池是否留下足夠 unmatched FP 供 VLM keep/reject。 | [`PREREG_S8_VLM.md`](stage8/PREREG_S8_VLM.md) | CPU／本地資料流程 | `STOP_NO_FP_ROOM`；依登記停止，不執行 G1。 | 511 序列／381 組；unmatched FP 佔候選 `9.65%`（低於 `20%`）；另一條件換算 `19.23`（未低於 6）。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`G0_REPORT.md`](stage8/agents/S8_VLM/G0_REPORT.md) | 完成 |
| S8-G0′ | 在第二層候選上估計重排可能性並判斷 VLM 是否多餘。 | [`PREREG_S8_VLM.md`](stage8/PREREG_S8_VLM.md) + S8-A1 | CPU | 通過停止條件；准許進入 G1′ 的凍結準備，不代表 VLM 已有增益。 | oracle 重排召回增量 `+.0874`（門檻 `+.03`）；B1′ 數值重排 `−.0425`。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`G0P_REPORT.md`](stage8/agents/S8_VLM/G0P_REPORT.md) | 完成 |
| S8-G1′ | 評估凍結候選上的 Qwen4 圖像／數值重排。 | [`PREREG_S8_VLM.md`](stage8/PREREG_S8_VLM.md) + S8-A2/A4/A5 | kuo 服務、lab2 client | `STOP_CURRENT_CONFIGURATION`；主要終點與刪除風險守衛未通過。 | 216 次呼叫；V1−B0 `−.0137 [−.0876,+.0475]`；R_del′ `13.4% [4.7%,24.0%]`。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`G1P_REPORT.md`](stage8/agents/S8_VLM/G1P_REPORT.md) | 完成 |
| S8-G1″ | 探索不同提示並在另抽 packet 驗證選出的提示。 | 探索性追加，見 [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；無獨立預登記修正案 | kuo／lab2 | 留出驗證未顯示優於兩個對照的清楚證據；現有候選重選設定停止。 | 驗證 P3−B0 `+.0005 [0,+.0016]`；P3−B1′ `+.023 [−.017,+.069]`；64 個 packet 中 61 個回傳 B0。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`G1PP_REPORT.md`](stage8/agents/S8_VLM/G1PP_REPORT.md) | 完成 |
| 方向 A：A3/A4 | 測試等閱讀量交換及增加候選來源能否帶來額外唯一事件召回。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；依 `S5_REVIEW_DIRECTION_A_astra63.md` 決策 | lab2 CPU | 等覆蓋下證據式交換未勝；不訓練複雜交換／搜尋模型。標準不重疊 NMS 是工程修正。 | 不重疊 NMS／貪婪最大覆蓋 `+3.55 pp`，聯集點數 `315,120 (+17%)`；A4 保留舊命中的多窗上限 `−0.70 pp`（低於 `+2 pp` 門檻）。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`DIRA_A3_A4_REPORT.md`](stage8/agents/S8_DIRA/DIRA_A3_A4_REPORT.md) | 完成 |
| 方向 A：第二輪 | 在閱讀範圍固定下，檢驗多尺度局部峰末位單換是否可提升唯一事件召回。 | [`S5_REVIEW_DIRECTION_A_round2_astra63.md`](stage5/reviews/S5_REVIEW_DIRECTION_A_round2_astra63.md) 所列規則；見 [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md) | lab2 CPU；S7 差集重播於 kuo | P5 與新序列差集均有小幅召回差；屬第二終點，不改 VUS-PR。 | P5 `+1.070 pp [.420,1.814]`，組平均流失 `2.87%`；S7 差集 `+1.539 pp [.418,3.001]`。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`DIRA_ROUND2_REPORT.md`](stage8/agents/S8_DIRA/DIRA_ROUND2_REPORT.md) | 完成 |
| 方向 A：A5 | 拆分局部峰、秩轉換與背景百分位的貢獻。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；方向 A 第三輪審查建議 | lab2 CPU | 局部峰成分有小幅訊號；背景百分位降低增量同時降低流失；設定為已曝光資料探索。 | raw16 P5 `+1.87 [.91,2.98]`、組流失 `5.6%`；s16 `+1.06 [.42,1.80]`、組流失 `2.9%`。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`DIRA_A5_REPORT.md`](stage8/agents/S8_DIRA/DIRA_A5_REPORT.md) | 完成 |
| 方向 A：A6 | 檢驗擴大候選池能否讓局部峰交換救回新增事件。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；第三輪方向 A 規則 | lab2 CPU | 不擴池；新增候選沒有轉成可用的選入增量。 | P5 rank16/raw16 換池差 `+.003`／`+.005 pp`；S7 差集三種方法均未選入新候選，換池差 `−.255 pp [−.633,0.000]`。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；[`DIRA_A6_REPORT.md`](stage8/agents/S8_DIRA/DIRA_A6_REPORT.md) | 完成 |
| 方向 A：A7 | 在 Stage 7 最終組合（B0）的分數上重播固定閱讀量的候選交換。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md) 方向 A 安排 | kuo | 末位單換有小幅召回差；是 589 全池的整合重播，不是外折成效。 | multi `+1.117 pp [.275,2.170]`、s16 `+1.100 pp`；不重疊 NMS240 `+6.405 pp`，但閱讀範圍多 28%。 | [`DIRA_A7_REPORT.md`](stage8/agents/S8_DIRA/A7/DIRA_A7_REPORT.md) | 完成（#111） |
| S8-G1R | 同一提示下比較兩種時間序列畫法（局部 2,160 點、共用縱軸、刻度）。 | 探索性，見 [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md) | kuo | 問題不在畫法；VLM 候選重選結案。 | 候選 AP：PCW `.810`、OLD `.778`、NEW `.751`；NEW − OLD `−.027 [−.085,.023]`；偏離很小的真異常 90% 以上被 VLM 判成正常。 | [`G1R_REPORT.md`](stage8/agents/S8_VLM/G1R_RENDER/G1R_REPORT.md) | 完成 |

### Stage 9–11 — 其他探索（都沒有正向證據）

| 代號 | 目的（一句話） | 判定 | 關鍵數字 | 主要檔案 | 狀態 |
|---|---|---|---|---|---|
| S9-FPS | 固定位置投影能否取代逐序列位置置中。 | 沒有增量，不升級。 | 24 組：FP − ZCA-only `+.0011`、FP − FPRAND `+.0011`。 | [`S9_FPS_PILOT_REPORT.md`](stage9/agents/S9_FPS_PILOT/S9_FPS_PILOT_REPORT.md) | 完成（#113） |
| S10 G0-a | 把 VLM 判斷回寫參考庫的空間。 | `G0A_STOP_NO_ROOM`。 | 後段命中：B0 18；標籤知情的最佳刪除 17。 | [`S10_G0A_REPORT.md`](stage10/agents/S10_G0A/S10_G0A_REPORT.md) | 完成（#114） |
| S11-CLOCK | 共用製程時鐘：區分整批變速與跨感測器失同步。 | 負面／無法判定：資料沒有跨通道事件。 | Batch Distillation 120 個標註事件都不涉及兩個以上通道。 | [`S11_CLOCK/REPORT.md`](stage11/S11_CLOCK/REPORT.md) | 完成（#116） |
| S11-PHASE | 多相位一致性：用其餘相位預測被遮住的欄差。 | `STOP_NO_ROBUST_GAIN`。 | 欄寬 16 的反問題只在相位 0 穩健勝過零差。 | [`S11_PHASE/REPORT.md`](stage11/S11_PHASE/REPORT.md) | 完成（#117） |
| S11-TF | 時頻候選能否救回全漏事件。 | 沒有正向證據。 | 驗證半 CWT − ROUTE 召回 `−.243 [−.309,−.181]`。 | [`S11_TF/REPORT.md`](stage11/S11_TF/REPORT.md) | 完成（#120） |
| S11-IDEAS | 視覺表示表達不了的異常類型（開放構想）。 | `STOP_DO_NOT_ADVANCE`。 | 最好的構想（尺度污染）與 S7 T10 相近；DEV 分數檔只對上 167/511 條。 | [`S11_IDEAS/IDEAS.md`](stage11/S11_IDEAS/IDEAS.md) | 完成 |

### Stage 12 — 時間結構感知與 PR #121 前置檢查（已曝光 DEV；groups_v2 559 條／226 組；只在測試段評分）

| 代號 | 目的（一句話） | 預登記 | 主機 | 判定 | 關鍵數字（含 CI） | 主要檔案 | 狀態 |
|---|---|---|---|---|---|---|---|
| S12-PERIOD | 依週期定窗長能否勝過固定 240；只用前綴當參考的代價。 | [`PREREG_S12_PERIOD.md`](stage12/PREREG_S12_PERIOD.md) | lab A6000 | `NO_PERIOD_ADVANTAGE`、`PREFIX_PENALTY_LARGE` | PERk − FIX240 `+.0039 [−.0053,+.0144]`；PER1 − FIX240 `−.0135`；FIX240-PREF − FIX240 `−.2070 [−.2502,−.1651]`；可靠週期 460/559。 | [`REPORT.md`](stage12/S12_PERIOD/REPORT.md)；[`series.csv`](stage12/S12_PERIOD/series.csv)；[`POINT_SCORES.md`](stage12/S12_PERIOD/POINT_SCORES.md) | 完成 |
| S12-PROBES P2/P3 | 測試段超出前綴範圍的比例；週期切換規則的敏感度。 | [`PREREG_S12_PROBES.md`](stage12/PREREG_S12_PROBES.md) | lab CPU | 描述性 | 超出範圍：正常點 `21%`（TSB-MULTI `26%`、UCR `4.5%`）；切換：3 輪／5% 回彈 `13.7%` → 10 輪／20% `~1%`。 | [`S12_PROBES/REPORT.md`](stage12/S12_PROBES/REPORT.md) | 完成 |
| S12-PROBES P1/P4 | 線上逐點分數（右邊緣、發布延遲）；合成能力矩陣（8 種注入 × 6 個專家）。 | 同上 | lab GPU | 尚無判定 | P4 的 CPU 部分：SCALE 偵測率 LEFT-MP `83.7%`、T `72.5%`、D `0.3%`。 | [`S12_PROBES/`](stage12/S12_PROBES/) | 進行中 |
| S12-TAXONOMY 小試驗 | B0 漏掉的事件屬於哪種時間結構；相位感知比對 PHASE 與同候選數隨機對照 RAND。 | [`PREREG_S12_TAXONOMY.md`](stage12/PREREG_S12_TAXONOMY.md)（小試驗 11 條） | kuo | 尚無判定 | — | `stage12/S12_TAXONOMY/pilot/` | 進行中（#122） |

## 舊 PR 核對（唯讀）

核對方式：`gh pr view <n> --repo kuo1234/time-series-research-discovery` 檢視 PR 目的、分支與檔案清單；以 `git show origin/<PR branch>:<path>` 檢視分支 README／結果；再確認 PR #104 分支 `research/core-synthesis-2026-12-02` 的檔案樹與 `research/core_synthesis_2026_12_02/` 摘要。#104 分支當前 ref 與本工作樹 HEAD 均為 `4fa004c42bfa71b31a01137c557ba098663b61db`。五個舊 PR 的原始研究目錄均未以同名目錄併入 #104。

| PR | 判定 | 核對摘要 |
|---|---|---|
| [#103](https://github.com/kuo1234/time-series-research-discovery/pull/103) | 部分包含 | #104 的 `README.md`、Stage 2/3 報告及後續審查整理了 query-context halo 的主要結論與引用；`research/i102_temporal_evidence_attribution_2026_12_01/`、原始 protocol、程式與結果檔未在 #104 分支。 |
| [#101](https://github.com/kuo1234/time-series-research-discovery/pull/101) | 部分包含 | calibration shift／halo 及 scalar τ(c) 限制有摘要或引用於 #104 的研究整理、Stage 3/4 報告；`research/i100_r6b_calibration_shift_2026_11_30/` 與 erratum、重算工件未併入。 |
| [#99](https://github.com/kuo1234/time-series-research-discovery/pull/99) | 部分包含 | #104 中有時頻與 adapter 的 scoped 結論、負結果及 FREQ/FREQX 引用；`research/i98_r2_wavelet_temporal_adapter/`、P2/P3 原始報告與結果未併入。 |
| [#95](https://github.com/kuo1234/time-series-research-discovery/pull/95) | 部分包含 | #104 的分析與審查文件引用弱異常／RS_SOFT 及其效益限制，屬摘要與二手引用；`research/i94_weak_anomaly_rescue_2026_11_27/`、phase 2 原始報告與逐條結果未併入。 |
| [#87](https://github.com/kuo1234/time-series-research-discovery/pull/87) | 未包含 | #104 分支沒有 `research/i86_reassessment_2026_11_22/`，也未摘要該 PR 的 EVAL-ART-0、EXT-JOIN-0 與研究定位決策；個別文件提及 cross-paradigm #87/#90 不等於納入這個 PR 的主要結論或檔案。 |

以上只核對 PR 內容與 #104 分支檔案，不關閉 PR、不留言，也不改動任何舊 PR 分支。
