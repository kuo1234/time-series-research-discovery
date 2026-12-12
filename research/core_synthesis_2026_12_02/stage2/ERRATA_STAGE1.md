# 第一階段（§0–§11）勘誤（append-only）

日期：2026-12-03｜依據：[`REVIEW_PR104_2026-12-03.md`](REVIEW_PR104_2026-12-03.md)（Reviewer 審查 HEAD `92e1df1`）＋主模型自審。原報告文字不改寫；以下各條**取代**對應段落的措辭與判決。數字來源以檔案標出。

## 判決總覽

`ACCEPT_EXPLORATORY_EVIDENCE_WITH_QUALIFICATIONS / RELATIVE_CONTEXT_AMPLIFICATION_SUPPORTED / LEAKAGE_COVERAGE_TRADEOFF_EMPIRICAL / ORACLE_HEADROOM_SUPPORTED / DEPLOYABLE_METHOD_NOT_YET_TESTED`

## 勘誤條目

| # | 原文位置 | 原主張 | 更正後 | 依據 |
|---|---|---|---|---|
| E1 | §4.2、PR 摘要第 1 點 | 「adapter 放大 query context」；「#99 殘留的 WS 代價就是 #103 的 halo 機制，約 1.5 倍」 | 在**各臂自有 N0-IQR 尺度**下，H1 區 Q 的**相對分數效應被放大**（BASE 6.406；P1 +9.972；P2/P3 +3.047～+3.378；6/6 base）。共同 BASE-IQR 尺度下絕對 Q 反而下降。這不等同 token 傳遞量，也不是唯一因果。「就是同一機制、約 1.5 倍」降為【推論】。C 的 17–32 點 FAR +30.79 pp 來自不同的已曝光 H3D，只是交叉證據 | `agents/H1_replay/REPORT.md` 勘誤 1；`agents/C_adapter/C_ADAPTER_REPORT.md` |
| E2 | §2、§4.4 H2 列 | context-matched memory 是「BoundarySupport 的時間序列反例」 | H2 donor 取自同 base 的其他合成條件，且使用真實 type/position，renderer 也不同：只是 **mechanism control**；不是可部署方法，也**不是完整 BoundarySupport 復現**。「BoundarySupport 原則在時間序列失效」降為【推論，限已測設定】 | Reviewer；`agents/H2_ctxmem/` |
| E3 | §0、§4.4、§6 方向 1 第 3 點 | 「任何只抑制 context 的做法都會同時切掉長事件內部」；「洩漏—覆蓋糾纏定理」 | **已測介入（TILE、XTYPE-P、局部殘差＋LMP 錨點、末 3 層 identity）的經驗取捨**；不是普遍不可突破的定理。撤回「定理」一詞 | Reviewer；§4.4 表本身只列 4 個介入 |
| E4 | §10.2、§11、PR 摘要第 4 點 | 「閘門 (a)(b) 在 DEV 上通過」；LBCA「幾乎拿回全部 oracle 增益」 | 只能稱 **oracle-assisted headroom**：遮罩 label-free，但遮罩外修補用的是 I1 完美 c̃。**不是 deployable pass**。WS 強覆蓋 −.049 [−.180, +.051] 的 CI 含 0 **不是不劣證明**。**S-only** 強覆蓋 −.062 [−.151, +.010]（1／3 base）、SHIFT inner64 −.119 [−.368, +.065]（1／3），點估計已超過 §11 擬議的 .05／.10 容差（若同樣適用於 S） | `agents/H3_headroom/fusion_paired_deltas.csv`（S, FZ_TRIM_TILE vs ZFUSE） |
| E5 | §10 表、§10.1 | OR_FULL 是「上界」；DET_TRIM「拿回 oracle 幾乎全部空間」 | OR_FULL 對遮罩 margin 高度敏感（WS VUS m0／m8／m16／m32 = .953／.790／.682／.598）；DET_TRIM .787 接近的是 **m8**，不是同條件的 m0 oracle。FZ_TRIM_TILE .801 甚至略高於 FZ_OR_TILE .798。因此這是**特定 oracle 參照，不是數學上界** | `agents/H3_headroom/H3_HEADROOM_REPORT.md`「OR_FULL 設定敏感度」；`H3_ADDENDUM_FUSION.md` |
| E6 | §10 第 2 點、§11 第 1(i) 點 | 「洩漏與時間支援是兩層**可分離／獨立**的失效」 | W-only .500 vs OR_FULL .417 來自不同條件、CI 跨 0；六-base 重校準後 W-only 為 .333。**不能證明兩者相等，也不能證明兩種失效因果獨立**。降為【假說】；之後要用 matched W／WS、固定共同 renderer／reference 的配對，在同一閾值報排序與實測 FP。#97 舊門檻與六-base 重校準的數字必須分開，不得混用 | `H3_ADDENDUM_FUSION.md`「資料與門檻」 |
| E7 | §10.1「無 c̃ 的 36 個條件中只有 6 個誤觸發」、§10.2「N0、N1、BEN、W 的 FAR 與 ZFUSE 相同」 | 被讀成「候選對正常／良性／弱條件無傷害」 | **關鍵 oracle leak**：`analyze_fusion.py` 等只在有 c̃ 的 S/WS 修補；36 個 N/BEN/W 無 c̃，一律不修補，但 DET_TRIM 在其中仍有 6／36 觸發。所以 N/BEN/W 逐值等於 ZFUSE 是**分支契約，不是 no-harm 證據**。可部署候選不得依真實事件類別或 cache 是否存在決定是否修補；所有條件必須走同一條 label-free routing，正常門檻也要用完整候選 pipeline 校準 | Reviewer；S2B 契約稽核（Stage 2） |
| E8 | §10.1–10.2（主模型自審新增） | FZ_TRIM 的強覆蓋代價反映可部署代價 | I1 c̃ 移除的是**整個**強事件。遮罩沒蓋到的強事件殘段，在遮罩外被換成「事件不存在」的分數：對 halo 偏樂觀（殘段本身的 context 也一起消失），對覆蓋偏悲觀（殘段自身證據也被抹掉）。所以 FZ_TRIM 的 halo 與覆蓋數字都**不是**可部署修補的估計 | 主模型自審；S2B 以 mask recall 量化 |
| E9 | H3 報告與 manifest | 數值 score parity 即可 | H3 本機重生 raw 雜湊 **0／108 exact match**（macOS NumPy 2.5.3 與原始環境不同），已揭露。單一 Linux 例子不能代表全批。新 encode 前，必須在正確環境驗證全批 raw 與 renderer pixel parity；數值 score parity 不能取代 raw parity | `agents/H3_headroom/raw_input_parity.csv`；Stage 2 S2C |
| E10 | §程序與偏差紀錄、F／H3 manifest | 「沒有存取 CONFIRM」 | 保留：未生成、未讀取、未解封 CONFIRM 資料／token／標籤。但 F 與 H3 都看過 `i94_fixture.py` 中的保留 seed 宣告；**不得寫成「完全未見保留資訊」**。Stage 2 的新確認改用全新 seed namespace／生成機制 | Reviewer |
| E11 | §4.3、§5 K7、§8 | 「context 不變性」整體淘汰 | 改為 `GLOBAL_INVARIANCE_NO_GO / SELECTIVE_COUNTERFACTUAL_ADAPTATION_NOT_TESTED`。D 的反例只對**無差別**的 context invariance／projection 成立；Reviewer 原構想中的單向 weak marginal preservation、只在已知 nuisance 區域約束，並沒有被測過（它不要求 DiD=0，也不要求推論 clean twins）。不預設 selective 版本會成功 | Reviewer；`agents/D_counterfactual/` |
| E12 | §11 第 2、3 點 | LBCA「附條件主推方法」；「V1 任一項失敗，方法線停止，論文回到純分析定位」 | LBCA 只是**有 oracle 動機的候選之一**，不是必走方案。V1 失敗只停止該候選，不否定其他機制或方向；純分析是備案，不是失敗後的唯一出路 | Reviewer |
| E13 | §3 | 新穎性判斷 | 限有限範圍查核；不宣稱世界首創。Stage 2 S2D 以全文與官方程式補查 | Reviewer |

## 不受影響的部分

- I1 固定 renderer 分解（Q 為 H1 halo 主分量）、B 的投影負結果、F 的 CTX_ANCHOR 負結果，在已測設定內接受。
- Attention 是跨 patch 的唯一架構路徑；但**哪一層／哪個 head、以及能否修復**仍未知。
