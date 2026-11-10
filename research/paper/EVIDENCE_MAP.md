# D1 — EVIDENCE_MAP（Paper-P0，Issue #58）

> **Docs only.** 0 GPU、0 encode、0 下載、0 標籤存取、0 調參。所有數字取自已提交檔案；只有在標 `RECOMPUTED` 的地方，才是以已提交的逐序列 CSV 做唯讀 CPU 重算（描述用，**不是**封存統計量）。
> 引用基準：`main` = **d75623c**（含 PR #2–#53）；PR #55 E-LAYER head = **0997d52**（Draft）；PR #57 E-HYB head = **75afb72**（Draft，未審查）。
> 路徑前綴 `O1/` = `research/vlm4ts_o1_temporal_scale/`。逐列完整欄位（hypothesis／change／seal／data／split／labels／metric／baselines／result／status／source）在 `appendix/evidence_rows_*.csv`（O1 54 列、MM_E 26 列、Stage2 23 列）。本文件是這三張表的分層摘要。

## 0. 狀態詞彙

| 狀態 | 意義 |
|---|---|
| `CONFIRMED_WITHIN_SCOPE` | 先封存協定、在當時未讀過的資料上一次性執行，主要判定通過；**只在其明確範圍內**成立 |
| `EXPLORATORY` | 已讀／開發資料、或事後分析；只能描述 |
| `HARM` | 預註冊判定為有害（或在指定指標上劣於基準） |
| `INCONCLUSIVE` | CI 含 0 或規則判定不確定；**不是 harm** |
| `NOT_RUN` | 設計了但沒有執行（含因偏離而取消） |
| `NEGATIVE_STOP` | 預註冊停損觸發 |
| `REPRODUCTION` / `AUDIT_ONLY` | 重現或稽核，不構成方法主張 |

## 1. 核心研究（Issue #58 指定必須涵蓋）

| # | 研究 | 假說／改動（相對上游 ViT4TS @0be0fc5） | 封存 commit | 資料／split／read status／標籤／去重 | 指標／CI／cluster | 基線 | 結果（逐字） | 狀態 | 來源 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **FIXED M0**（E-ALIGN → E-CONFIRM） | D1：harmonic board 的 `idx+1` 與 0-based board 錯位 → 改成 `isin(idx)`；其餘不動 | E-ALIGN b027a0d（Stage 0）、Amend. 1 78f5eaf；E-CONFIRM 3c1903d／1876173 | A3（已讀、大量探索）；A4＋NABU 為 E-CONFIRM 的 unread confirm（執行後即為已讀） | raw AP M1、causal EWMA AP M2；series bootstrap 95% | ORIG | E-ALIGN Stage 0 `E_ALIGN_STOP_NEGLIGIBLE`；Stage 1（探索）A3 FIXED−ORIG +0.0500 [0.0314, 0.0738]。**E-CONFIRM A4 ΔM1 +0.0210 [0.0110, 0.0313] `REPAIR_CONFIRMED`**；NABU 非劣（−0.0009）；但 A4 causal M2 −0.0199 | `CONFIRMED_WITHIN_SCOPE`（raw 分數層）；告警路徑 `HARM` 方向 | `O1/e_align/E_ALIGN_RESULT.md`、`O1/e_confirm/E_CONFIRM_RESULT.md`@4a70127 |
| 2 | **Renderer／時間對齊事實** | 確認上游 CLI 為整條序列 detrend + MinMax、`ylim(0,1)`；D1 `idx+1` 錯位為程式事實 | b027a0d | 程式碼稽核 | — | — | H5 的 NaN 與 224/225 finite 計數佐證錯位；P1／E-CTX v0 的「每窗獨立 min-max」為錯誤，已在 P51 勘誤 | `CONFIRMED_WITHIN_SCOPE`（程式事實） | `O1/mm/P51_REVIEW_CORRECTIONS.md`@f6a7cb4 |
| 3 | **MM-1／MM-2／MM-R** | 參考記憶的相位條件化、window-kNN、時間重疊排除 | mm1 sha c3b5779c…、mm2 sha 4805a521…；MM-R 4632a75（對帳，無封存） | MM-1 合成；MM-2 A3／A4／NABDEV／NABU（全部已讀） | VUS-PR、M2；series bootstrap 2,000、95% | M0、POLY | NABDEV OEWK−M0 +0.2056 [+0.0706, +0.3576]；NABU +0.0702 [+0.0348, +0.1106]；A3 +0.0146 [+0.0020, +0.0275]；A4 +0.0112 [−0.0064, +0.0320]；相位條件化無獨立增益（PCWK−AP_k3_ovl NABU M2 −0.0067） | `EXPLORATORY` | `O1/mm/mm2/MM2_RESULT.md`、`O1/mm/mmr/MMR_RECONCILIATION.md`@4632a75 |
| 4 | **MM-D／RXF**（+事後敏感度） | 時間排除 vs cardinality：隨機排除同數量窗口的對照 | mmd 43eec4c、rxf 3f64a5f（預測檔未修改）；敏感度 6c6e519（事後） | 已讀 NAB 44 條 | VUS；series bootstrap | AP_k3_self、隨機排除 | RXF F1（時間排除）+0.0263 [+0.0104, +0.0438]；F2（純 cardinality）+0.0013 [−0.0012, +0.0046]；NAB 合計 OEWK−M0 +0.1040 [+0.0575, +0.1563]；「約 95% 來自時間排除」只是**代數分解** | `EXPLORATORY`／`AUDIT_ONLY` | `O1/mm/mmd/MMD_RESULT.md`、`O1/mm/rxf/RXF_RESULT.md`@6c6e519 |
| 5 | **MM-3：P0 → P1 → P2 → P3 UCR** | C\* = **OEWK = AP_k3_ovl**（all-pairs 每參考窗 min、跨窗 k=3 order statistic、排除時間重疊窗）vs M0（median-reference） | P0 e5f2de2；P2 9bf7cd7（P1 執行與任何 UCR／WSD 標籤讀取**之前**）；結果 ba37afc | UCR 82（P0 凍結 83，成本政策排除 1）；**sequence-disjoint within family**；去重 containment <0.05；來源對照 `UNTRUSTED`（tr 一致率 0.00877） | VUS-PR；cluster bootstrap 10,000、**97.5%**（Bonferroni）；cluster = 內容群集（82 = 82，等同逐序列） | M0、MP、POLY、DIFF、AP_med_self、AP_k1_ovl | **OEWK−M0 +0.2901，97.5% CI [+0.2177, +0.3650]，73 好／6 差／3 平（共 82） → `MEMORY_GAIN_CONFIRMED`**；S1 時間排除 +0.0016 [−0.0087, +0.0124]；S2 k3−k1 −0.0328 [−0.0470, −0.0206]；vs MP +0.0875（95% [+0.0041, +0.1724]；97.5% [−0.0087, +0.1853]） | **`CONFIRMED_WITHIN_SCOPE`** | `O1/mm/p3_holdout_run/P3_RESULT.md`、`out/p3_summary.json`@ba37afc |
| 6 | **MM-3：P3 WSD** | 同上 | 同上 | WSD 79；sequence-disjoint within family；單一 domain（WebService） | 同上 | 同上 | OEWK−M0 +0.0203，97.5% CI [−0.0323, +0.0757]，36 好／39 差／4 平（共 79） → `MEMORY_GAIN_INCONCLUSIVE`；S1 +0.0443 [+0.0270, +0.0643]；S2 k3−k1 +0.0457 [+0.0273, +0.0670]；AP_med_self 0.663 > OEWK 0.646 | `INCONCLUSIVE`（**不是 harm**） | 同上 |
| 7 | **P51 勘誤／軸分解** | UCR 增量沿固定路徑 M0 → AP_med_self → AP_k3_self → AP_k3_ovl 做**算術拆解**（不是隔離的因果比例：M0 → AP_med_self 同時改變原型形式與 self-matching set，M0 的 median 含 query 本身）；domain LODO | f6a7cb4（事後描述） | UCR 82／WSD 79（已讀） | 配對差 | — | UCR：M0→AP_med_self +0.1235、→AP_k3_self +0.1650、時間排除 +0.0016；每個 domain 與每個 LODO 下界皆 >0（Medical +0.2870、Facility +0.3116、HumanActivity +0.2496）；Facility 對 MP −0.0695 | `AUDIT_ONLY` | `O1/mm/P51_REVIEW_CORRECTIONS.md`、`p51_review/out/r3_matched_contrasts.csv`、`r2_ucr_domain_lodo.csv`@f6a7cb4 |
| 8 | **E-CTX-0 v1** | 合成單一 patch column 介入：遠處 pixel-identical patch 的 token 是否改變（E1）；patch FAR 是否上升（E2） | 設計 48be20b；seal f8ee9fe；結果 479ac40；repro c8302ea；merge → d75623c | 7 個合成背景、28 series、w240；無真實資料 | 特徵距離；stratified bootstrap | C0（conv1，無 attention） | **E1 Δ_feat 0.0421 [0.0407, 0.0436] = 0.18·Ḡ → `CONTEXT_EFFECT_OBSERVED`**；C0 = 0；**E2 ΔFAR −0.0010 [−0.0021, +0.0001] → `NO_HARMFUL_SPILLOVER_DETECTED`**；E-CTX-1 未觸發；repro `REPRODUCED_EXACT` | E1 `CONFIRMED_WITHIN_SCOPE`（合成）；E2 `NEGATIVE_STOP` | `O1/ectx/results/E_CTX_RESULT.md`@479ac40 |
| 9 | **E-LAYER Stage A** | token 來源改為 resblocks[5]（B6）／[8]（B9）殘差流；PONLY、LMIX | 7646e95（owner 授權 seal+run） | 已讀 **A3 100 ＋ NABDEV 11**（`E_LAYER_PREREG.md` §2；`resultsA/elayer_A_result.json`）〔R1 更正：原誤寫為 A3／A4／NABDEV／NABU〕 | VUS-PR；series bootstrap | A0（final tokens = FIXED M0） | B6−A0 A3 +0.0297 [+0.0017, +0.0511] → `STAGE_A_SIGNAL(B6)`；NABDEV −0.0189 | `EXPLORATORY` | `O1/elayer/resultsA/E_LAYER_A_RESULT.md`@e1d7600（PR #55 head 0997d52） |
| 10 | **E-LAYER Stage B0／B** | 在 unread 資料上確認 B6 | B0 40d9d9c；A1 修正 Eva＋Tuning 排除規則；**A2 4929442**（owner 授權新外部資料 SMD） | 44 條有標註：**SMD 40 channel／23 machine**（17 台 2 條）、NAB realKnownCause 2、Stock 2；SMD 依標籤**存在**預篩；標籤 = `interpretation_label` 聯集（**proxy**） | VUS-PR；封存的 bootstrap 把 channel 視為獨立；事後 machine-cluster（27 clusters） | A0、DIFF、MP | B0 v1／v2 `STAGE_B_DATA_INSUFFICIENT`；**B6−A0 −0.0501 [−0.0889, −0.0124]，11/44 → `STAGE_B_HARM`**；machine-cluster：channel-weighted −0.0501 [−0.0890, −0.0132]、cluster-equal −0.0507 [−0.0950, −0.0118]；描述：A0 0.426 vs DIFF 0.165／MP 0.090 | **`HARM`**（B6）；B0 `NEGATIVE_STOP` | `O1/elayer/resultsB/E_LAYER_B_RESULT.md`@1bc1a6c、`E_LAYER_B_APPENDIX.md`@20140e4 |
| 11 | **E-HYB Stage A** | label-free 融合：ViT4TS（A0）×原始值偵測器（DIFF／MP／POLY…），含 spike gate κ = max/p99 | 8c07e0b（owner 授權 seal+run） | 已讀 A3／A4／NABDEV／NABU／ELB_SMD（E-LAYER Stage B 的 44 條，此時已讀） | VUS-PR；非劣界 | A0 | **`NO_NONINFERIOR_CANDIDATE`**；H_max A3 +0.376、A4 +0.349，但 NABDEV −0.072、NABU −0.106、ELB_SMD −0.076；κ 中位數 A3 1.71 vs SMD 7.79（方向錯）；選定 H\* = G_10 在 ELB_SMD −0.054 [−0.080, −0.027]；只有 dataset-identity router 處處獲勝 | `EXPLORATORY` | `O1/ehyb/resultsA/E_HYB_A_RESULT.md`@75afb72 |
| 12 | **E-HYB Stage B** | unread 確認 | **Amendment B1**@75afb72（Stage A 後、任何 Stage B 資料接觸前） | 保留 B0 v3 的 **720 條 `NOT_SELECTED_QUOTA` SMD channel**（未經內容測試、渲染或評分；但已依非常數＋`interpretation_label` ≥ 1 點預篩；分屬 28 台 machine，其中 E-LAYER 未讀的只有 5 台） | — | — | **未執行**（Stage A 無候選；預註冊未規範此情形 → 揭露的偏離） | **`NOT_RUN`** | `O1/ehyb/run/E_HYB_AMENDMENT_B1.md`@75afb72 |
| 13 | **Stage 2：i38／i40** | Stage 1 分數改善是否變成更好的候選區間（causal／ZP／LC 平滑） | I38_PLAN 0e7d4da；I40_PLAN 11cf4ce | A3／A4／NAB（已讀）；0 VLM 呼叫 | 候選命中／FP／Orion F1 | ORIG+causal | A3 w240：FIXED+causal 命中 280→273、FP 28→44、F1 0.449→0.435；w28 causal：raw AP +0.1828 但命中 −13、F1 −0.0741；FIXED+LC A3 F1 0.469，w28 0.279 | causal `HARM`；其餘 `EXPLORATORY` | `O1/i38_stage2_candidates/I38_RESULT.md`@f2869aa、`O1/i40_lc_zp/I40_RESULT.md`@d1281bf |
| 14 | **Stage 2：i42／i44／i46／i48** | 以替代 VLM／GPT-4o（relay）重建 Stage 2；delete-only／safe fallback 政策重放 | I42 4a7d15b；I44 87b3fee／5473317；I46 155ed25（GT 前封存）；I48 353b1a9 | **12 條已讀序列**（A3 point 8、NAB long 3、normal control 1）；GPT-4o 實際回傳 `gpt-4o-2024-11-20` | pooled Orion F1（α = 0.1／0.01／0.001） | Stage-1-only | i42：Stage 1 F1 0.526 > B0 0.468／B1 0.474／B2 0.500；i44 A3：Stage 1 0.612／0.519／0.444 vs NIM 0.519／0.297／0.098、LOCAL 0.444／0.356／0.282；i48 GPT-4o CODE A3 0.610／0.500／0.417；NAB α=0.001 0.222→0.625（全部來自 ADD）；GPT-4o 在 NAB＋normal 的刪除 14/14 皆 FP | A3 `HARM`（替代模型）；GPT-4o `EXPLORATORY`／`INCONCLUSIVE` | `O1/i42_stage2_pilot/I42_RESULT.md`@b8d6bc6、`O1/i44_stage2_paper_protocol/I44_RESULT.md`@e32457c、`O1/i46_stage2_edit_attribution/RESULT.md`@cb01ce6、`O1/i48_stage2_gpt4o/RESULT.md`@f6127c9 |

## 2. 其他研究（依與論文的相關性分層）

### 2.1 高相關：重現、評估器與 vision-vs-numeric

| 研究 | 結果（逐字） | 狀態 | 來源 |
|---|---|---|---|
| Phase R（論文時期 w240 重現） | A3／Art／AdEx 9/9 格 \|Δ\| ≤ 0.0005（0.6141／0.5455／0.6154）；附錄 w28 0.906 **未重現**（反向稽核最大 0.862） | `REPRODUCTION` | `O1/results/phase_r/PHASE_R_RESULT.md`@997c2a6 |
| E1／E1b 計數規則 | 只有 repo pair-counting 能重現 Table 1；逐真值計數時 Art F1-max 0.545→0.444 | `CONFIRMED_WITHIN_SCOPE`（評估器事實） | `O1/evidence/e1_*`@d558235／8b4a8b2 |
| Baseline audit | 簡單基線缺口 `SIMPLE_BASELINE_COVERAGE_GAP`；7 組平均 Chronos-Bolt 殘差 0.596 > ORIG 0.547 | `AUDIT_ONLY` | `O1/baseline_audit/BASELINE_AUDIT_AND_DATA_EXPANSION.md`@7f6bf27 |
| E-EXPAND | 論文 11 格中 10 格重現（A4 0.442 vs 0.565 不符）；X（188 條 TSB-AD-U）FIXED 0.459 為最高單一方法，但 `Q1_NONE`（12 族中只有 4 族勝過所有非視覺基線） | `REPRODUCTION`／`INCONCLUSIVE` | `O1/e_expand/E_EXPAND_RESULT.md`@ec21856（逐序列 `ex_per_series.csv`@ec4b483） |
| E-ENC | 未讀 Z：CLIP − PIX +0.140 [0.042, 0.282]；RVIT ≈ PIX；vs SubPCA −0.028（CI 含 0） | `CONFIRMED_WITHIN_SCOPE` | `O1/e_enc/E_ENC_RESULT.md`@833568d |
| G1 時間尺度 | A3 80 條 w28−w240 ΔM1 +0.2451 [0.2229, 0.2656] `G1_CONFIRM_PASS`；NAB guardrail Art −0.0984、AdEx −0.1633 `G1N_GUARDRAIL_FAIL` | A3 `CONFIRMED_WITHIN_SCOPE`；NAB `HARM` | `O1/g1/results_confirm/G1_CONFIRM_RESULT.md`@81dec70、`O1/g1/results_nab/G1_NAB_RESULT.md`@a25c4f5 |
| SYN-1／EA1 | 合成：真週期縮小 CLIP 對 SubPCA 的優勢（PER_LOW −0.144）；H-PER `CONTRADICTED` | `CONFIRMED_WITHIN_SCOPE`（合成）／`EXPLORATORY` | O1 列 O1-10／O1-11 |

### 2.2 中相關：記憶／決策層的停損

G2-D0／P0／P1／FC（`AUDIT_ONLY`／`INCONCLUSIVE`／`NEGATIVE_STOP`）、S1 `S1_NO_NOVEL_METHOD`、S2 `S2_NOT_IDENTIFIABLE_STOP`、H3 `H3_DESIGN_STOP`、H4、H5 `H5_NO_INCREMENT`、GX（幾何改變分數量級，但沒有偵測改善）、P1 合成否證（H1a +0.0685 [+0.0357, +0.1046]；R=1 時 k1 較好 −0.015）。詳見 `appendix/evidence_rows_O1.csv` O1-15～O1-26 與 `evidence_rows_MM_E.csv` MM-09。

### 2.3 低相關：早期非 VLM 路線（EARLY-01～10）

DUET、CvLoss、IGAD、CANDI、frozen-CLIP P2、HAI、O2、P0.5–P0.7、reference-memory review（`MEMORY_NOVELTY_TOO_LOW_STOP`）、PaAno／TimeRCD／HYDRA triage。全部 `NEGATIVE_STOP`，只用來說明研究路徑。

## 3. 讀資料帳（影響「還剩什麼乾淨資料」）

1. Yahoo A1–A4、NAB（6 族）、NASA MSL／SMAP、TSB-AD-U Eva／Tuning：**全部已讀**。
2. UCR 82／WSD 79（P3）：P3 之後已讀；P0 排除的 UCR 候選（58 條近重複、11 條候選間重複、6 條 Tuning）不是乾淨資料。**UCR／WSD 已沒有經過稽核的剩餘乾淨序列。**
3. SMD：E-LAYER Stage B 的 40 條，在 E-HYB Stage A 用作選擇資料後成為已讀；**B0 v3 的 720 條 `NOT_SELECTED_QUOTA` channel 未渲染、未評分、未讀逐點標籤**（E-HYB B1 保留），但已有 channel 層級的 label-presence 預篩；machine-disjoint 的部分最多 5 台（121 條 channel），且屬同一 SMD family（R2 更正）。
4. TSB-AD-U Z（E-ENC 用過）：自此沒有乾淨確認集。

## 4. 數字來源分級

- 每個數字都來自 `appendix/` 三張證據表的 `result_numbers_verbatim`，並附 `source_files_with_commit`；子代理已逐列對 commit 檔案文字做存在性檢查。
- `RECOMPUTED`：只用在 `appendix/oewk_vs_m0_all_families.csv` 與 `p3_arm_vs_M0_per_family.csv` 中 `provenance = RECOMPUTED` 的列（NAB 子族、P1／MM-1 分層、P3 的非封存 arm）。這些重算對已封存的 4 個 P3 對比逐位元重現，對 MMR 的 12 個對比也重現了 mean 與 CI；合併 NAB 的 CI 有 bootstrap 順序造成的小差異（重算 [+0.0574, +0.1606] vs 已提交 [+0.0575, +0.1563]）。**論文正文只引用已提交值。**
- 不同研究的 CI 慣例不同（P3：10,000 次、cluster、97.5%；MM-2／MMR／MMD：2,000 次、series、95%；E-LAYER：封存 bootstrap 視 channel 為獨立），**跨研究的 CI 不可直接比較**。
- Reviewer verdict：證據表只收錄 commit 檔案中出現的逐字標籤。另外，本 session 先前讀過的 PR 審查中有兩個最終標籤：E-CTX-0（PR #53）`REPRO_SUPPLEMENT_ACCEPTED / E_CTX_0_ARCHIVAL_GO`；E-LAYER（PR #55）`E_LAYER_TECHNICAL_ACCEPT / B6_NO_GO / ARCHIVAL_READY_AFTER_DOC_TIDY`。MMR、P0、P1 的 Reviewer 原文為 `NOT_ASSESSED`；E-HYB（PR #57）**尚未審查**。

## 5. 勘誤交叉引用（2026-11-04，附加）

- E-a：E-CTX 結果中的「0.25 row-quantile 融合時間分數」是 E-CTX 自己的下四分位數讀出，不是上游 ViT4TS 的讀出（每欄最高 60 個 row 的平均）。第 8 列的 E1／E2 判定不變。
- E-b：A0 token 經 `ln_post`，E-LAYER 的 B6／B9 沒有經過；第 9–10 列的數字與 `STAGE_B_HARM` 不變，但「較淺層較局部」的解讀要加註混淆。
- 詳見 [CORRECTIONS_Ea_Eb.md](CORRECTIONS_Ea_Eb.md)。

## 6. 原論文 11 組三軌（2026-11-10，附加）

> 本節只附加交叉引用；§0–§5 原文不改。引用基準：PR #70 head `0b052e0`（PR #66 → #68 → #70 堆疊）。

| # | 研究 | 改動 | 封存／結果 | 主結果（P1，11 組等權 VUS-PR） | 狀態 |
|---|---|---|---|---|---|
| 15 | **PAPER11-C** | (OEWK+C) − OEWK | v1 `f5769c8`＋Amend. 1 `0eef001`；結果 `48713ba`；勘誤 `5b68cb3` | +0.0174 [−0.0037, +0.0408] INCONCLUSIVE；S1（C 從未計算過的 5 組）−0.0429 HARM；OEWK − FIXED +0.0681 [+0.0475, +0.0902] | `EXPLORATORY`（C 停止） |
| 16 | **PAPER11-MA-P0** | memory 聚合 R0–R5 | `7cf8b46`；結果 `ce16402`；勘誤 `d97dac5` | R0 +0.0323 GAIN、R2 +0.0295 GAIN、R1 +0.0064 NS；R5 = OEWK − FIXED +0.0681 | `EXPLORATORY` |
| 17 | **PAPER11-SCALE-P0** | 單尺度 vs FULL 融合 | `37b5f57`；結果 `0b052e0`；勘誤 1（2026-11-10） | SP −0.0119 NS（Holm）、SL −0.0151 NS、SM −0.0187 HARM → `FUSION_BASELINE_RETAINED`；H-DIL `DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED` | `EXPLORATORY` |

- 三軌的總表、增量基準（相對 FIXED，不是 ORIG）、解釋上限、失敗範圍、兩個候選問題，以及主線選項，見 [PAPER11_THREE_TRACKS_SYNTHESIS.md](PAPER11_THREE_TRACKS_SYNTHESIS.md)。
- §3 讀資料帳不變：paper-11 的 11 組全部已讀。
