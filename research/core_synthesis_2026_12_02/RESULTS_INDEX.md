# ViT4TS++ 結果索引

> 本索引依目前分支可讀的日誌、預登記、報告整理；數字照錄來源，不重新計算。狀態反映文件所記錄的進度，不代表本索引另行檢查遠端程序。

## 目前的結論

- Stage 5 的 P1–P4 均未建立可轉移的一般方法增益；P5 開發集 EGR-RR 對 PCW_x30 有 `+.100 [.082,.117]`，但 RR 增量條件未通過，故依預登記 STOP。
- Stage 6 的 GEO、W2-Q 與 W2-R 都未證明預期的機制修正帶來特異自然任務效益；W2-R 的 C−B 有小幅自然指標差，但 C−C-shuffle 未確立。
- 小幅訊號包括 W2-Q 的次要 point AP `+.0085 [.0027,.0147]`、W2-R 的 C−B VUS-PR `+.007813 [0.002727,0.012979]`，以及 HEADROOM 的 H-RQ 點估計；它們均不等於主要方法判準通過。
- Stage 7 Phase 1 的正式巢狀執行仍在進行；P2 等 Phase 1，P3 等 P2，尚無可列的主結果方向。
- EDB 尚未做模型評分或解封；依 A7 選擇表，最終只評一個符合條件的系統，否則維持 BLOCKED。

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
| S6-ALIGN | 比較估計時間對齊與錯位對照對配對讀出的額外價值。 | [`PREREG_ALIGN.md`](stage6/PREREG_ALIGN.md) + ALIGN-A1/A2 | kuo；等候 Stage 7 P2/P3 資源／狀態閘 | 尚無自然資料效能判定；正式 fit 已有部分執行，後續仍待 P2/P3 放行。 | 無研究指標／CI；報告記載 C-align seed 20261208 folds 1/2 有訓練收據，其他 fit 與 OOF 尚未完成。 | [`S6_ALIGN_REPORT.md`](stage6/agents/S6_ALIGN/S6_ALIGN_REPORT.md)；[`STAGE6_LOG.md`](stage6/STAGE6_LOG.md) | 進行中 |
| S6-RESOLUTION | 以不同重疊視窗拼接方式檢查點分數的時間解析度假說。 | 獨立 `PREREG` 未找到；決策見 [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md) 方向 A 第二輪安排 | lab2（CPU） | 尚無判定。 | 報告／數字尚未出現；不推測方向。 | [`run.py`](stage6/agents/S6_RESOLUTION/run.py)、[`STAGE8_LOG.md`](stage8/STAGE8_LOG.md) | 進行中 |

### Stage 7 — ViT4TS++ 主方法線

| 代號 | 目的（一句話） | 預登記與修正案 | 主機 | 判定 | 關鍵數字（含 CI） | 主要檔案 | 狀態 |
|---|---|---|---|---|---|---|---|
| S7-Phase 1 | 以零樣本組合在凍結的來源組巢狀框架中選擇基礎系統。 | [`PREREG_S7.md`](stage7/PREREG_S7.md) + S7-A1/A3/A6/A7 | kuo | 正式執行中，候選指標尚未解鎖；目前沒有 Phase 1 效能判定。 | 全池 B0 parity `589/589` passed；正式指標尚未公開。 | [`STAGE7_LOG.md`](stage7/STAGE7_LOG.md)；[`run_s7_phase1.py`](stage7/agents/S7_P1/run_s7_phase1.py)；[`S7_P1_REPORT.md`](stage7/agents/S7_P1/S7_P1_REPORT.md) | 進行中 |
| S7-P2 | 在 Phase 1 最終組合上訓練監督閘控讀出，並按凍結比較契約評估。 | [`PREREG_S7_P2.md`](stage7/PREREG_S7_P2.md) + P2-A1/A2/A3 | lab2（token encode）；訓練／評估依執行契約 | 等待 Phase 1 完成與解鎖；無效能判定。 | 無研究數字／CI；token 編碼已完成但不能當作方法結果。 | [`STAGE7_LOG.md`](stage7/STAGE7_LOG.md)；[`run_p2_unattended.py`](stage7/agents/S7_P2/run_p2_unattended.py)；[`p2_pipeline.py`](stage7/agents/S7_P2/p2_pipeline.py) | 等待 Phase 1 |
| S7-P3 | 以 Phase 2 為對照，檢驗創新讀出是否帶來額外方法效益。 | [`PREREG_S7_P3.md`](stage7/PREREG_S7_P3.md) v1；[`PREREG_S7_EDB.md`](stage7/PREREG_S7_EDB.md) A7 | kuo（等 P2） | `P3_WAITING_P2`；無效能判定。 | 無研究數字／CI。 | [`STAGE7_LOG.md`](stage7/STAGE7_LOG.md)；[`run_p3_unattended.py`](stage7/agents/S7_P3/run_p3_unattended.py)；[`p3_pipeline.py`](stage7/agents/S7_P3/p3_pipeline.py) | 等待 P2 |
| S7-EDB | 依凍結選擇表選出最多一個 Stage 7 系統做外部轉移評估。 | [`PREREG_S7_EDB.md`](stage7/PREREG_S7_EDB.md) A6/A7 | 外部保管／計分環境；尚未評分 | 未解封、未評分；正式 `READY_TO_SCORE` 仍受阻。選擇順序 P3-RANK→P3-PATH→P2→P1 資格→BLOCKED。 | 僅有資料契約稽核數（見 S5-EDB／S7-EDB 稽核列）；沒有模型效能數字或 CI。 | [`PREREG_S7_EDB.md`](stage7/PREREG_S7_EDB.md)；[`S7_EDB_FIX_BEFORE_SCORE_REMEDIATION_REPORT.md`](stage7/agents/S7_EDB/S7_EDB_FIX_BEFORE_SCORE_REMEDIATION_REPORT.md)；[`s7_edb_score_entrypoint.py`](stage7/agents/S7_EDB/s7_edb_score_entrypoint.py) | 待執行 |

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
| 方向 A：A7 | 在 Stage 7 最終組合的分數上重播固定閱讀量的候選交換。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md) 方向 A 安排 | kuo（待 Phase 1 最終點分數） | 尚未判定。 | 尚無結果／CI。 | [`STAGE8_LOG.md`](stage8/STAGE8_LOG.md)；方向 A 待產出的 A7 報告尚不存在。 | 待執行 |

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
