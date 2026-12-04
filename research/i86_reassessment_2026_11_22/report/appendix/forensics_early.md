# 早期研究鏈鑑識報告（Issue/PR #1–#50 與已合併至 main 的 ViT4TS 證據；zh-TW）

> 範圍：repo `kuo1234/time-series-research-discovery`，唯讀（僅用 GitHub REST API）；main 讀取點 `ce7dcf7d`。引用格式：PR/Issue 號 + commit SHA + 檔案路徑；`EA-xxx` 為同批 `evidence_early.csv` 的列號（72 列）。所有數字照來源檔逐字轉錄並已用程式比對是否出現在被引用檔案；日期為 GitHub commit 日期（UTC，與 repo 文件內的 Asia/Taipei 日期可能差一天）。
> 沒有計算任何標籤型指標、沒有送出運算、沒有下載資料、沒有對 GitHub 做任何寫入。

## 0. #1–#19（及其他非主線項）是否屬於「單變量 ViT4TS / TSAD」研究線

| 項目 | 判定 | 理由（來源） | 列 |
|---|---|---|---|
| #1/#2 DUET CCM | **非本線** | 多通道關係度量（CausalRivers）；`experiments/r2_duet_g0/g0_report.md`@9d1c451 | EA-001 |
| #3/#4 CvLoss S0 | **非本線** | 多通道損失設計；`experiments/r3_cvloss_s0/s0_report.md`@363a294 | EA-002 |
| #5/#12 CANDI A1 | **非本線**（但其 SMD 資料暴露與帳本有關，見 §4） | 多變量線上記憶；`research/candi_fpm_contamination_a1/FINAL_GATE.md`@418a6ac | EA-005, EA-067 |
| #6 B3 coarse-to-fine | 未執行，無 PR／判定 | `research/RESEARCH_STATUS_2026-10-24.md` | （不立列） |
| #7、#30、#32、#34 | docs-only，無實驗資料 | 各 PR 內文與審查留言；`research/tsad_method_discovery_2026`、`research/vlm4ts_reference_memory` 的檔案本身未逐行開啟 | EA-011 |
| #8/#10 IGAD | 非本線（合成、多通道） | `experiments/igad_g0/g0_report.md`@0278a8d | EA-003 |
| #9/#11 VLM4TS G0 | 非本線（多通道關係事件）；用官方 ViT4TS 第一階段但 `G0_PROTOCOL_INVALID` | `experiments/vlm4ts_g0/official_g0_report.md`@a1e6e51 | EA-004 |
| #13/#14 frozen-CLIP SWaT P2、#19 HAI pilot（含 #15–#18 提案） | 非本線（雙／多通道；#19 僅拿 ViT4TS native score-core 當對照臂 5/17） | `research/P2_attempt2_results.md`@6a32b95、`research/proposal_a_time_aligned_relation/PILOT_REPORT.md`@9c97961 | EA-006, EA-007 |
| #22–#25 O2 overlay | 非本線（多通道渲染；僅讀 PR 內文，`research/proposal_o2_plot_overlay/*` 未開啟） | PR #23/#24/#25 | EA-008 |
| #26/#27 逐點時頻融合 P0.5–P07 | **邊緣**：合成資料、非 ViT4TS 權重；屬 #20 的「整合設計」支線 | `research/issue20_integration_design/*`@b23a032…9be2853 | EA-009, EA-010 |
| #20/#21（Phase R、G1、G2、H3–H5）、#28/#29（S1/S2）、#35/#36（GX）、#37（E-ALIGN／E-CONFIRM／baseline audit／E-EXPAND／E-ENC／EA-1／SYN-1）、#38–#49（Stage 2）、#50/#51（MM）、#53/#55/#57（E-CTX／E-LAYER／E-HYB）、#59/#61（Paper-P0／勘誤） | **本線** | 見 CSV | EA-012 起 |

## 1. 穩健發現（僅限下列範圍；「穩健」＝協定先封存＋之後未被撤回，且不依賴單一序列）

1. **Phase R：論文時期 w240 設定可精確重現**。F1-max 0.6141／0.5455／0.6154 對論文 0.614／0.545／0.615，9/9 格 |Δ|≤0.0005（`results/phase_r/PHASE_R_RESULT.md`@997c2a6，封存 e28a53e；EA-012）。範圍只含 w240、A3＋NAB 的 6/5 條；後續 E-EXPAND 把 P 組 4/4 重現、baseline audit 把 NAB 三組重現，整體 10/11，唯 A4 不符（0.442 vs 論文 0.565）（EA-034）。
2. **評估器性質（程式＋真實預測雙重驗證）**：repo 的 pair-counting 在「一個長事件被多段偵測覆蓋」時灌水（Art F1-max 0.545→0.444、AdEx 0.615→0.583；A3 不變）；不限制 α 的 unweighted F1-max 對任何分數都退化為 1.000（EA-013、EA-015、EA-019；`O1_REAUDIT_FINDINGS.md`@fdd1361…88da2d2）。
3. **D1（`idx+1` 錯位）是真缺陷，修復在 raw 分數層小而可複製**：A3 w240 +0.0500 [0.0314,0.0738]（探索性，剛好在 0.05 邊界）；未讀 A4 +0.0210 [0.0110,0.0313]（預登記 `REPAIR_CONFIRMED`，CI 下界 0.011<0.02）；NABU −0.0009（非劣，margin −0.03）（EA-038、EA-040、EA-041；`e_align/E_ALIGN_RESULT.md`、`e_confirm/E_CONFIRM_RESULT.md`@4a70127）。範圍：raw 分數層；在上游因果 EWMA 告警路徑上 A3 M2 0.0819→0.0500、A4 M2 0.0535→0.0335 反而變差。
4. **「保住 A3 點異常增益 vs 不傷長事件」的結構性取捨**在不同層一再出現：w28（G1N：Art −0.0984、AdEx −0.1633）、局部細看（G2-D0：K=25 Art −0.056／AdEx −0.125）、focus+context（FC −0.170，0/20）、後處理（S1）、融合（E-HYB：H_max A3 +0.376 但 NABDEV −0.072／NABU −0.106／SMD −0.076）（EA-018、EA-020、EA-023、EA-029、EA-065）。這是「重複觀察」而非因果識別，且全部在已讀資料上。
5. **簡單數值基線在點異常資料上遠勝 ViT4TS（同 split、同評估器）**：A4 VUS-PR Chronos-Bolt 0.739、|diff| 0.689、MP 0.458 對 FIXED 0.268；NABU 上 POLY 0.418 對 FIXED 0.393，差 +0.024 [−0.048,0.102]（未定）（EA-042、EA-033）。限制：Chronos 為 Bolt-base 自實作、最佳基線事後取最大。
6. **CLIP 預訓練特徵在同管線下有貢獻**：Z 上 FIXED−PIX +0.140 [0.042,0.282]；去重（70 條）+0.180 [0.066,0.290]，LOFO 全為正；隨機 ViT≈原始像素（EA-043，`e_enc/E_ENC_RESULT.md`@833568d）。僅 7 個 family；對 SubPCA 未定（EA-044）。
7. **kNN 順序統計量記憶（OEWK）在 UCR 的封存確認**：+0.2901，97.5% CI [0.2177,0.3650]，73 好／6 差／3 平（n=82）（EA-059，`mm/p3_holdout_run/P3_RESULT.md`@ba37afc，協定 9bf7cd7 封存於讀任何 UCR/WSD 標籤與 P1 執行之前）。**範圍極窄**：family 內序列不相交（非來源不相交）、增益來自 median→order statistic（M0→AP_med_self +0.1235、→AP_k3_self +0.1650、時間排除 +0.0016）、M0 在 UCR 特別弱（0.192<MP 0.395）、對 MP 僅 95% 下界 +0.0041（97.5% 含 0、Facility −0.0695）、k1 優於預封存的 k3（−0.033）。
8. **Stage 2（僅 12 條已讀序列）**：A3 上沒有任何 Stage 2 變體（2 個 90B 替代模型、GPT-4o 中轉）勝過 Stage 1；GPT-4o 在 NAB＋正常對照的 14 次刪除全為 FP，A3 刪除 16/40 為 TP（EA-048…EA-051）。樣本極小、模型非論文快照。
9. **E-LAYER B6 在未讀資料上 HARM**：−0.0501 [−0.0889,−0.0124]（11/44），machine-cluster（27 群）−0.0507 [−0.0950,−0.0118]（EA-064）。這是整條鏈唯一在「新資料」上被判為 HARM 的內部改動。
10. **不穩健／不可引用為穩健**：MM-D D1（NAB +0.0142）一條 `art_daily_nojump` 佔總和 36.8%，拿掉後 +0.0092 [−0.0008,+0.0191] 含 0（EA-055）；H4／G2-P0 皆只有 5 條 A3（EA-026、EA-021）；GX 只有 3 條序列、0 GT（EA-045）。RXF F1 通過同類 leave-out（拿掉 art_daily_nojump +0.0211 [0.0076,0.0350]）（EA-056）。

## 2. 被否證的「假說」vs 只是失敗的「方法」（刻意分開）

### 2.1 假說被否證（有可證偽的對照，且對照結果與假說相反；範圍標明）
| 假說 | 結果 | 範圍 | 列 |
|---|---|---|---|
| 真週期放大 CLIP 相對 SubPCA 的優勢（H-PER） | `CONTRADICTED`：SEASLOW−PERSLOW −0.144 [−0.183,−0.108] | 合成、單一週期 100、10 seeds/格 | EA-031 |
| 固定短窗（w28）普遍較好 | `G1N_GUARDRAIL_FAIL`：Art −0.0984、AdEx −0.1633 | A3 點事件 vs NAB 長事件（序列長度與領域同時不同；n=6/5） | EA-017, EA-018 |
| focus+context 單圖細看可取回 w28 定位增益（H-FC） | `FC_PILOT_STOP`：FC−PL −0.170（0/20）；NAB −0.033 | 僅此一種渲染（焦點解析度減半 vs 脈絡干擾無法分離） | EA-023 |
| 「ViT4TS 分數只是管線造成」 | 被 E-ENC C1 排除（+0.140 [0.042,0.282]） | 僅對所測替代特徵（PIX／隨機 ViT／RAWV） | EA-043 |
| 事前的 k3 遮蔽計數模型（R≥2 時 k3 被 masking） | P1 H1a `SUPPORTED` 與其相反：+0.0685 [0.0357,0.1046] | 合成 | EA-058 |
| 「中間層 token（B6）改善 ViT4TS」 | `STAGE_B_HARM` −0.0501 | SMD 40/44 ＋ NAB 2 ＋ Stock 2；SMD 為 proxy 標籤 | EA-064 |
| CANDI 的 FPM 污染造成實質傷害（out-of-line） | dAUPRC(oracle−official) −0.0036…+0.0024 < 門檻 +0.02 | SMD 2 台、一個 family | EA-005 |

### 2.2 只是「該方法／該操作化」失敗，**不構成對假說的否證**
| 項目 | 為什麼只是方法失敗（或根本未評估） | 列 |
|---|---|---|
| G2-P1 寬度 gate | gate 從未觸發（100% 窗通過），預檢沒有測到 H-CS；是設計錯誤，RANDK 也傷 NAB | EA-024 |
| H3（1% 經驗尾校準） | 校準單位 32–34 < 99，是該實作的解析度限制；明文「不是所有尾端方法的不可行定理」 | EA-025 |
| H4／H5 | H4 MEAN 篩選 FAIL（n=5）；H5 先 `TECH_BLOCKED`（idx+1 造成 NaN）再 `H5_NO_INCREMENT`，**labels_read=0**，品質 NOT_ASSESSED | EA-026–EA-028 |
| S1 的 C1–C3、S2 的五個特徵 | 僅封存的算子／特徵；兩者的「無法在序列內區分」過度推論已被勘誤撤回 | EA-029, EA-030 |
| E-HYB 融合 | 預登記 gate κ 方向相反；Stage B 未執行（B1）→ 無未讀資料證據 | EA-065, EA-066 |
| Stage 2（Llama-90B 兩臂） | 模型格式遵循弱（NIM 僅 19/36 schema 有效）；不外推到 GPT-4o／VLM4TS | EA-049 |
| 「記憶被異常污染是主因」 | 僅標籤層級估計（2–12%）＋5 條 A3 的 FmK 對照，且標註 PROVISIONAL；不是受控介入 | EA-070 |
| 逐點融合 P0.5–P07、O2、C1／#32／#34 | 合成資料或 docs-only gate | EA-008–EA-011 |

## 3. 技術瑕疵／勘誤與是否已更正

| # | 瑕疵 | 位置 | 更正狀態 |
|---|---|---|---|
| 1 | **D1：`harmonic_aggregation` 檢查 `idx+1` 與 0-based 板不對齊**（位置 224 無支援 → NaN）。首次在 H5 kill-test 暴露（`h5/H5_NUMERICS_ROOT_CAUSE.md`@8df7f11），後由 E-ALIGN 量化（EA-027、EA-037、EA-038） | G1/G2/S1/S2/H4/H5/GX 的原始鏈皆用 ORIG（含 bug） | **以 FIXED arm 修復並在 A4 raw 層確認**；舊結果**未重跑**（GX 明列 `NOT_ASSESSED under FIXED`） |
| 2 | repo pair-count F1 灌水；F1-max 在不限 α 時退化（EA-013、EA-015、EA-019） | 論文 Table 1 / 上游 `evaluation_utils.py` | 程式未改；之後報告改用 Orion unweighted／VUS-PR；G1N 檔內「determinism Δ=0」已更正為 1.8e-7／3.4e-7（a25c4f5） |
| 3 | 論文與可重現程式不一致（224/56/ViT-B-16 vs 240/60/B-16-plus-240；harmonic vs 算術平均；quantile vs top-25% 平均；無 CLIP 正規化；附錄 F1 公式重現不了 Table 1；`run_experiments.sh` 缺 Yahoo） | `O1/README.md` §2 E3；`O1_REAUDIT_FINDINGS.md` | 僅記錄；附錄 w28 0.906 **未解**（最大 0.862）（EA-014） |
| 4 | E-ALIGN Stage 0 的 proxy 有缺陷（67/562 位於 ±40 邊界）；「兩個互相抵銷的錯誤」說法過強 | `e_align/E_ALIGN_RESULT.md`、`E_ALIGN_REVIEW_RESPONSE.md`@bb00ba7 | 已在檔內改為「D1×因果平滑交互作用」；判定 STOP 不變（EA-037） |
| 5 | G2 成本記帳錯誤（247 vs 237；1.44× vs 1.88×；漏算 +K：297／5.94×）；P0 的「記憶壓縮 20 倍無損」措辭 | `g2/G2_P0_RESULT.md`、`G2_P1_DECISION.md` | 已勘誤（EA-022） |
| 6 | G2-P1 gate 設計錯誤（封存前未核對峰寬量級） | `g2/G2_P1_DECISION.md` §5.2 | 照實記錄；依規則不追加 gate 變體（EA-024） |
| 7 | S1、S2 的過度推論／oracle 不是上界 | `S1_RESULT.md`@513af29、`S2_REVIEW_AMENDMENT.md`@fc435fa | 已勘誤（EA-029、EA-030） |
| 8 | E-CONFIRM 措辭（C1–C4）；E-ALIGN ZP 的時間補償歸因（LC 非精確相位校正） | `e_confirm/E_CONFIRM_RESULT.md` | 已勘誤（EA-040、EA-042、EA-069） |
| 9 | EA-1 把 `acf_peak` 當週期性；E2「CLIP 增益不分類型」 | `ea1_error_analysis/EA1_RESULT.md`@c5e8b23 | 已撤回（EA-032） |
| 10 | SYN-1 記憶條件 b 被「記憶段另外正規化」混淆 | `syn1/SYN1_RESULT.md` | 僅揭露；乾淨版需改上游前處理並另行預註冊（未做）（EA-031） |
| 11 | MM-2 多處過度宣稱；相位估計器契約缺陷（浮點 vs 整數週期；P=288 估成 16/3/5） | `mm/mm2/MM2_RESULT.md` 勘誤 E1–E6；`mmr/MMR_RECONCILIATION.md` | 勘誤已附；契約**未修**（僅提案）（EA-053、EA-054） |
| 12 | P1 事後解釋「每窗獨立 min-max」為事實錯誤；P3「29.2 GB」應為 29,187.7 MiB | `mm/P51_REVIEW_CORRECTIONS.md`@f6a7cb4 | 已勘誤；kuo 端 `preprocess.py` byte 一致性 `NOT_ASSESSED`（EA-058、EA-061） |
| 13 | P0 封存腳本缺 UCR 來源 fallback，改以 `p0_finalize.py` 事後處理 | `mm/p0_holdout_audit/P0_RESULT.md` | 已揭露（EA-057） |
| 14 | E-CTX 把 `0.25 row-quantile` 當成上游讀出（實為每欄最高 60 列平均）；E-LAYER 的 B6/B9 未經 `ln_post`、A0 有 | `ERRATA_2026-11-04_Ea_Eb.md`（PR #61@94172ce） | 已勘誤；E1/E2 與 `STAGE_B_HARM` 判定不變（EA-062、EA-063） |
| 15 | E-LAYER B 的封存 bootstrap 把 channel 當獨立；E-HYB NABU n=33（預註冊 34）、CI 估計量與點估計不同 | `elayer/resultsB/E_LAYER_B_APPENDIX.md`、`ehyb/resultsA/E_HYB_A_RESULT.md` 稽核附註 | 以事後敏感度揭露；方向不變（EA-064、EA-065） |
| 16 | Paper-P0 證據地圖自身錯誤（E-LAYER A 資料誤列、「720 條未讀」誇大、SMD 兩種標籤語意矛盾、`SMALL_LOSS`、缺 3 個平手） | `paper/CORRECTIONS_R1_R3.md`@b03338e | 已更正（EA-068） |
| 17 | Stage 2：#45 把邊界修改同時算成 1 刪＋1 增（56 刪／36 增 vs 真 34／14）；5xx 視為空輸出使 NIM precision 虛高（0.909） | `i46…/RESULT.md`@cb01ce6、`i44…/I44_RESULT.md` | 已在 #46 重算（EA-049、EA-050） |
| 18 | **E-LAYER A2 稱「本專案從未讀過 TSB-AD-U 以外的 SMD channel」**，但 CANDI A1（#12）載入 SMD 機台 1-7/1-8/2-1/2-4/3-2 的 train/test/label 並對 2-1、3-2 評分，這五台全在 E-LAYER B 的 23 台之內 | `elayer/runB/E_LAYER_B_AMENDMENT_A2.md`@4929442 vs `research/candi_fpm_contamination_a1/FINAL_GATE.md`@418a6ac、`elayer/resultsB/elayer_B_smd_machine_summary.csv` | **我開過的文件中未見更正**（僅 CORRECTIONS_R1_R3 處理 23 台／label-presence 預篩）（EA-067） |
| 19 | E-CONFIRM A4 逐序列正負數：原報告 80/19，審查文件由 5 位小數 CSV 重算為 79/19/2 | `VLM4TS_OPTIMIZATION_EFFECTIVENESS_REVIEW_2026-10-29.md` §0 | 已註明，不影響判定（EA-040） |

## 4. 資料暴露帳本（誰在何時讀了什麼；日期為 UTC commit 日期）

| 資料／分割 | 首次標籤讀取（研究，commit） | 之後的重用 | 現況 |
|---|---|---|---|
| Yahoo A3 100 條 | 10-24 Phase R（997c2a6）；G1 pilot 20／confirm 80（a56854e／81dec70） | 至少 20 項研究（EA-072）：G2-D0/P0/FC/P1、re-audit、S1/S2、H3–H5、GX（無 GT）、E-ALIGN、I38/I40、Stage 2、MM-2/D/RXF、E-LAYER A、E-HYB | 完全暴露；其上選出的 K、m、gate、FIXED、ZP、C* 無確認價值 |
| NAB Art 6／AdEx 5 | 10-24 Phase R／G1N（ae2024b） | 同上 | 完全暴露 |
| Yahoo A4 100（835 事件） | **G2-D0（4cb60a4）與 G2-P1（edefcd9）明文「保留不讀」作 G2 confirm 候選**；10-27 被 E-CONFIRM 使用（預登記 3c1903d、結果 4a70127） | MM-2、E-HYB A | 已讀；原保留用途因 G2 線收束而改作 D1 修復確認 |
| NAB AWS 17／Traffic 7／Tweets 10（NABU，33 有標籤） | 10-27 E-CONFIRM（4a70127） | MM-2/D/RXF、E-HYB | 已讀 |
| Yahoo A1 67／A2 100、MSL 27、SMAP 53（P 組） | 10-27/28 E-EXPAND（4eaf84c 預登記；ec4b483 結果） | — | 已讀（論文 cohort，不適合作新方法 holdout） |
| TSB-AD-U Eva X 188（12 family，含 UCR 70、WSD 20、SMD 33） | 10-28 E-EXPAND | EA-1、E-HYB | 已讀 |
| TSB-AD-U Eva Z 85（84 有效、70 獨特內容） | 10-28 E-ENC（一次性；ea03edb／bfa1401） | EA-1 | 已讀；14 份 Exathlon 完全相同檔案（PH-DUP 0a1264b） |
| UCR 82／WSD 79（非 eval） | P0 僅 metadata 與內容 hash（11-02，c9b2448，**0 標籤**）；P3 標籤 11-02（ba37afc；`scores_manifest` 先於標籤讀取） | — | 已讀；UCR 近重複 58＋候選間重複 11＋Tuning 6 非乾淨；`EVIDENCE_MAP` §3：UCR/WSD 已無經稽核的乾淨序列 |
| SMD：CANDI（#12）機台 1-7/1-8/2-1/2-4/3-2；TSB-AD-U SMD 33；E-LAYER B 40 channel／23 台（11-03，1bc1a6c）；E-HYB A 的 ELB_SMD 40 | 見左 | E-HYB 作選擇資料 | 已讀；**720 條 NOT_SELECTED_QUOTA channel**（28 台，其中僅 5 台／121 條在已讀 23 台之外）未渲染／評分，但已依 `interpretation_label` 存在預篩 |
| NAB realKnownCause 2、Stock 2、artificialNoAnomaly 2 | 11-03 E-LAYER B | E-HYB | 已讀 |
| Stage 2 的 12 序列（A3 8、NAB 長事件 3、正常 1） | 10-29/30（b8d6bc6、e32457c、cb01ce6、f6127c9） | — | 已讀 |
| out-of-line：CausalRivers Donau/Iller、CzeLan、ETTh1、SWaT FIT101/LIT101 48 cases（#14）、HAI 22.04 train1/test2（#19）、ECL 前綴（無標籤，#24） | 10-22…10-24 | — | 與本線無共用序列 |
| 合成：MM-1 350、P1 435、SYN-1 640＋40、E-CTX 28 | — | — | 不耗用真實資料 |

**仍未讀**：TSB-AD-U 非 eval 約 520 條中除 P3 外的部分（family 已暴露；UCR 158、WSD 91、YAHOO 229 與已讀重疊）；SMD 上述 720 channel（非 label-blind、僅 5 台 machine-disjoint、同一 family）。**整條鏈沒有任何 `source_independent_confirm` 列（0/72）**。

## 5. 後續摘要中超出來源的主張

| # | 位置（後期文件） | 主張 | 來源實際支持 | 列 |
|---|---|---|---|---|
| 1 | Issue #86 brief | OEWK（overlap-excluded window kNN）是「最穩健的 repo 內改進」 | 只有 UCR 一個 within-family 封存確認；其增益不來自重疊排除（S1 +0.0016，NOT_DISTINGUISHABLE）；WSD INCONCLUSIVE；NAB 為探索（MM-D D1 依賴單一序列）；A3/A4 固定 α F1 為負點估計；k1 優於 k3 | EA-055, EA-059, EA-060 |
| 2 | `O1/README.md` 主張狀態表 | 「memory 被異常污染是主要問題：否定」 | 只有標籤層級估計與 5 條 A3 的 FmK 對照，自標 PROVISIONAL；非受控介入 | EA-070 |
| 3 | `EVIDENCE_MAP.md` 第 1 列 | FIXED M0 `CONFIRMED_WITHIN_SCOPE`，並與 E-ALIGN A3 +0.0500 併列 | A3 +0.0500 是探索性且在 0.05 邊界；A4 `REPAIR_CONFIRMED` 的 CI 下界 0.011<0.02（E-CONFIRM C1 自己註明）；告警路徑方向為 HARM | EA-038, EA-040 |
| 4 | `EVIDENCE_MAP.md` §2.1 與 `README.md`（E-ENC） | 「CLIP 增益確認」 | 7 個 family、14 份重複檔案；對 SubPCA 未定；僅對所測替代特徵 | EA-043, EA-044 |
| 5 | `EVIDENCE_MAP.md` 第 14 列／Stage 2 | 「GPT-4o 在 NAB＋normal 的刪除 14/14 皆 FP」 | 3 條 NAB＋1 條正常、各格僅抽樣一次；I46 的「VLM 當 FP 抑制器」只是未檢驗假說（n=3，2 條變好） | EA-050, EA-051 |
| 6 | `CLAIM_EVIDENCE_GAPS.md` §0 | 「失敗的只有 B6 一項是在 unread 資料上判定 HARM」 | 該 SMD 資料並非嚴格「unread」（EA-067）、依 label-presence 預篩、40/44 為 proxy 標籤；且 E-LAYER 兩次 DATA_INSUFFICIENT 後才換源 | EA-064, EA-067 |
| 7 | 各處「Reviewer／獨立審查」 | 獨立性 | #1–#51 的 191 則留言、35 則 review、51 個發起者全為同一帳號 `kuo1234`（`issues_1_51` API 計數）；獨立性只能視為角色而非身分 | — |
| 8 | 原始版 G2-P0／S1／S2／E-CONFIRM／MM-2／P1 | 各項已在檔內勘誤撤回 | 見 §3；應引用勘誤後版本，不是原文 | §3 |

（`RESEARCH_STATUS_2026-10-24.md` 2026-11-02 段落稱 Stage 2 堆疊 PR #37–#49「仍開啟」：這些 PR 在 #50 合併後數分鐘內（2026-11-02T05:57–05:59Z）才合併，屬時效落差，不是實質過度主張。）

## 6. 嚴格審稿人最需要的 10 個事實

1. **零個來源獨立確認**：72 列中沒有 `source_independent_confirm`；最強的是 UCR 82 條 within-family（來源對照 `ucr_tr_match_rate`=0.00877，cluster 數＝序列數 82＝82；`mm/p0_holdout_audit/P0_RESULT.md`@c9b2448、`P51_REVIEW_CORRECTIONS.md`@f6a7cb4）。
2. **A3 100＋NAB 11 被至少 20 項研究重用**，其上選出的規則／閾值／arm 沒有確認價值（EA-072）；A4、NABU、X、Z 都在 10-27/28 一次性耗盡（§4）。
3. **全部是離線 transductive 的 Stage 1**（記憶含 query 與異常窗、全序列正規化；`E_ENC_RESULT.md` 補充 2）；VLM4TS 端到端幾乎沒有證據（Stage 2 僅 12 條已讀序列，替代模型或中轉 GPT-4o 2024-11-20）。
4. **點異常上簡單數值基線大勝**：A4 Chronos-Bolt 0.739／|diff| 0.689／MP 0.458 對 FIXED 0.268；A3 |diff| 0.903 對 0.440（`e_confirm/E_CONFIRM_RESULT.md`@4a70127、`paper/TRADEOFF_AND_BASELINES.md` §3）；基線自實作、最佳者事後取最大。
5. **OEWK 的機制與強度被高估的風險**：UCR 增益來自 median→order statistic（+0.1235／+0.1650），重疊排除 +0.0016；M0 在 UCR 僅 0.192（<MP 0.395），對 MP 勉強；k1（0.515）優於預封存的 k3（0.483）；WSD +0.0203 [−0.0323,0.0757]；A3/A4 固定 α F1 0.435→0.412／0.291→0.282（無 CI）。
6. **D1 bug 貫穿 G1→G2→S1/S2→H4/H5 的原始鏈**：G1 的 +0.2451 兩臂皆含 bug；修正後 w28−w240 差距反而擴大（pilot20：0.217→0.388），但 FIXED 在因果 EWMA 告警路徑變差；舊結果未重跑。
7. **評估器本身不可靠**：repo pair-count 灌水（Art 0.545→0.444）；不限 α 的 F1-max 退化為 1.0；論文附錄 w28 0.906 在我們分數上最大 0.862（`O1_REAUDIT_FINDINGS.md`），根因未知。
8. **多個「確認」落在判準邊界或靠單點**：E-CONFIRM CI 下界 0.011<0.02；E-ALIGN A3 +0.050021 剛過 0.05；MM-D D1 靠單一序列（36.8%）；H4 的 +0.055355 來自 n=5 且 4/5。
9. **審查與授權的獨立性有限**：191 留言／35 review 皆 `kuo1234`；E-CTX、E-LAYER、E-HYB 由 owner 授權在 Reviewer 審查前執行，E-HYB（PR #57）：Reviewer 在 PR #59 review 5762959811 §4 要求須先完成專項審查，該審查「沒有發生」，改由 owner 指示 agent 做技術稽核後合併（`ehyb/README.md`@f0f57a0）。
10. **資料暴露敘述不完全精確**：E-LAYER A2「從未讀過 SMD」與 CANDI A1 衝突；「720 條未讀」非 label-blind；E-LAYER B 在兩次 DATA_INSUFFICIENT 後才改用 SMD（彈性停止，方向對結論不利故風險較低）。

## 7. 本報告的限制與未開啟的來源

- 未逐行開啟：`O1_TECHNICAL_REVIEW_2026-10-26.md`、`audit_2026-10-27/*`（僅讀 `ViT4TS_Independent_Research_Audit.md` 標頭與 Part 1 開頭）、`vlm4ts_landscape_notes.md`、`o1_prior_art_window_scale.md`、`mllm4ts_read_notes.md`、`VIT4TS_REDESIGN_PROPOSAL.md`、`paper/appendix/*`、`paper/PAPER11_THREE_TRACKS_SYNTHESIS.md`；PPM/PXE、CPD、I65、Paper11（屬他人切片）。
- 未開啟二進位／大型檔（npz、png、逐序列 CSV 大多僅在摘要文件層級引用）；所有逐序列統計皆引用結果文件而非重算（只以程式核對數字是否出現在來源）。
- out-of-line 項目（#8–#27、#30–#34）部分僅讀 PR 內文與審查留言（O2、docs-only 三案）；已在 CSV 的 source_file 欄標明。
- 引用的「獨立審查」留言是 repo 內文字，我無法驗證其實際獨立性（見事實 9）。
