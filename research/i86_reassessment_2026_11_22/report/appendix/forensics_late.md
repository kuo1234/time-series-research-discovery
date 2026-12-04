# 晚期研究鏈（Issue/PR #51–#85 + 未合併分支 discovery-2026-11-10）鑑識備忘錄

> 唯讀稽核。讀取方式：GitHub REST API（`GitHub` 憑證），僅開啟 Issue／PR 本文、issue 留言、PR review、以及各 PR head 或指定分支上的結果／協定／勘誤檔。**未寫入 GitHub、未計算任何標籤型指標、未提交運算、未下載資料。**
> 所有數字都是我實際開啟的檔案或留言所載之**已報告值**（沒有重算 CSV）。引用格式：`PR/Issue#｜commit｜路徑（章節/表）`。證據列對應 `evidence_late.csv` 的 `EB-xxx`，假說對應 `hypothesis_coverage.csv`。
> 「Reviewer」留言在 GitHub 上都是由帳號 `kuo1234` 發出（與 owner 同帳號），身分只能從文字推定；見 §6。

---

## 0. 讀取範圍與限制（先講清楚）

- **已開啟並用於證據列**：#51/#53/#55/#57/#59/#61(勘誤檔)/#62/#64/#66/#68/#70/#76/#77/#78/#80/#81/#82/#83/#85 的 PR 本文＋留言＋review；Issue #54/#56/#58/#60/#63/#65/#71–#75/#79/#84 的本文＋留言；以及下列主檔：`mm/p3_holdout_run/P3_RESULT.md`、`mm/p1_masking_design/P1_RESULT.md`、`mm/P51_REVIEW_CORRECTIONS.md`、`ectx/results/E_CTX_RESULT.md`、`ERRATA_2026-11-04_Ea_Eb.md`、`elayer/resultsA|B/*RESULT.md|APPENDIX.md`、`ehyb/resultsA/E_HYB_A_RESULT.md`、`research/paper/{REVIEW_DECISION,CLAIM_EVIDENCE_GAPS,PAPER11_THREE_TRACKS_SYNTHESIS}.md` 與兩個 appendix CSV、`research/ram/{lfas1a,upstream_audit/audit1,audit2/ph2}` 結果檔（分支 `research/ram-design-review`@78a99e9）、`ppm/{PPM_A_RESULT,telco/PPM_TELCO_RESULT,telco/PPM_TELCO_ADDENDUM_1,integration/phase1/PXE_PHASE1_REVIEW_ADDENDUM_20261112}.md`、`cpd_conditional_phase_density/CPD_P0_REVIEW_ERRATUM_20261112.md`、`i65_point_bottleneck/{I65_DIAGNOSIS,MG0_RESULT,MG1_RESULT,MG2_INGEST_RESULT,PAPER11_C_RESULT(+ERRATUM_1),ro1_gate0/GATE0_RESULT}.md`、`paper11_ma_p0/PAPER11_MA_P0_RESULT.md`、`paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT(+ERRATUM_1).md`、`next_round_2026_11_13/{G1A_RESULT,waveform_probe/RESULT,g2/RESULT}.md`、`independent_review_2026_11_14/eread/EREAD_RESULT.md`、`eframe/EFRAME_RESULT.md`、`ecause_2026_11_14/ECAUSE_REPORT.md`、`i79_.../f0/F0_RESULT.md`、`crosslayer_transform_review_2026_11_21/clp1/CLP1_RESULT.md`、`clip_adaptation_necessity_2026_11_21/tn1/TN1_RESULT.md`、`qb_numeric_baseline_2026_11_21/QB_RESULT.md`、`qbf_numeric_fusion_2026_11_22/FUSION_RESULT.md`、discovery 分支 `RESEARCH_DISCOVERY_REPORT.md` + `ADVERSARIAL_REVIEW.md` + `dx1/pxd1/dx2/dx3_contrasts_ci.csv`（@173c4e6）。
- **為了接地曝光帳而讀了 PR #50 的 `mm/mmr/MMR_RECONCILIATION.md`**（#50 不在我的切片，僅作脈絡）。
- **未開啟（只能引用他人轉述，已在 CSV 備註標明）**：`RAM_DESIGN_REVIEW.md`、`CLIP_SCORE_FAILURE_LOCALIZATION_AUDIT.md`、`AUDIT_2_RESULT.md`/`ph1_result.json`、`PPM_KNN_INTEGRATION_ASSESSMENT.md`、`I65_REVISION_1/2.md`、`GO_NO_GO.md`/`F0_PROTOCOL.md`、`CLP0_RESULT.md`、`APPENDIX_R1_REVIEWER_CORRECTIONS.md`、`PAPER11_MA_P0_RESULT_ERRATUM_1.md`、各 `*_per_series*.csv`／`*summary.json`、`EVIDENCE_AUDIT_matrix.md`、`ECAUSE_FREEZE.md`/`ECAUSE_PROTOCOL.md`。Issue #52/#67/#69 的本文未單獨讀（內容由 PR #53/#68/#70 與留言覆蓋）。
- **未使用** 496 筆專案記憶傾印檔（`project_memory_dump.md`）；任務書要求只當線索，我沒有用它作為任何引用來源。
- 所有「Reviewer 已驗收」的敘述我都不當作獨立證據：Reviewer 自己多處聲明「未在 kuo 重跑」。

---

## 1. 穩健發現（依證據成熟度排序；皆附範圍）

| # | 發現 | 證據（EB） | 成熟度與必附範圍 |
|---|---|---|---|
| R1 | **以逐窗口 kNN 順序統計量取代 median prototype（OEWK）在 UCR 82 條大幅提升**：OEWK−M0 +0.2901，97.5% CI [+0.2177,+0.3650]，73 好／6 差；三個 domain 與 LODO 下界皆 >0 | EB-005 (PR#51，ba37afc/f6a7cb4，`P3_RESULT.md`、`P51_REVIEW_CORRECTIONS.md`) | **本期唯一事前封存（P2 在讀標籤前）、當時未讀序列的確認結果。** 但僅為 `SEQUENCE_DISJOINT_WITHIN_FAMILY`：UCR 來源對照不可信（`ucr_tr_match_rate`=2/228），cluster 數=序列數=82，domain 只有 3；對 MP 僅 95% CI 勉強勝（97.5% CI 含 0；Facility −0.0695）；UCR 的 Eva 部分已讀 |
| R2 | **OEWK 的增量不是單一機制**：UCR 沿路徑 +0.1235（prototype→逐窗口並排除自身）／+0.1650（median→k3）／+0.0016（時間排除）；WSD 的 median→k3 為 −0.0604；paper-11 為 R0 +0.0323／R1 +0.0064 n.s.／R2 +0.0295；機制依 benchmark 家族而異 | EB-006、EB-008、EB-052、EB-053 | 代數 telescoping，非因果份額；R0 同時改兩因素、R2 與參考集大小混淆；三個成分皆有先例（all-pairs、k-th NN、Matrix Profile exclusion zone）。Reviewer 明判 `MEMORY_SIMPLE_BASELINE_SUFFICIENT`，**新穎性未建立** |
| R3 | **paper-11 上 OEWK−FIXED = +0.0681 [+0.0475,+0.0902]**（P1，11 組等權）可重現（Paper11-C dOEWK ≡ MA-P0 R5，逐位元 parity） | EB-050、EB-052 | `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`：標籤全已讀；**集中在 NAB（+0.1085）與 NASA（+0.1017），Yahoo ≈ +0.0007**（discovery 稽核，EB-077）；6 GAIN／5 INCONCLUSIVE，不是 11/11；去掉 NAB Art 仍 +0.0373 |
| R4 | **同一記憶規則下，ViT/CLIP token 在 NAB/NASA 與 TELCO 優於原始表徵**（TELCO APk3_ovl−RAW_APk3_ovl +0.2043；DX-1 CLIP−PIX NAB +0.267/NASA +0.244），但在 Yahoo 點異常上 CLIP−RAWD −0.106 | EB-035、EB-073、EB-071 | 表徵×距離（cos vs Euclid）×2D 讀出×窗口 self-attention 脈絡**綁在一起**，不是控制比較；TELCO 僅單一業者 12 KPI；Q-B 只在 65 條已曝光非 Yahoo、事件全部 ≥17 點上成立，且 A240_RAW 以 0.2 CPU 秒追平 VUS（+0.004 [−0.060,+0.063]），EVT 不輸／優於 INC |
| R5 | **ORIG→FIXED（`isin(idx+1)` 錯位修正）+0.0235（paper-11）**；E-CONFIRM A4 raw AP +0.0210 `REPAIR_CONFIRMED` | `PAPER11_THREE_TRACKS_SYNTHESIS.md` §2；EB-050 | 增量主要在 Yahoo（+0.0635），NAB −0.0005；A4 causal M2 反向 −0.0199；屬原系統程式修正，不是方法貢獻 |
| R6 | **score-to-point 讀出的粒度（16 點 patch、L/M 擴散、4 窗 stitch）對點級 AP 設下與特徵無關的條件式上限**；單點 AP 近乎粒度恆等式 | EB-042、`ADVERSARIAL_REVIEW.md`（g=4 上限 0.355、g=16 上限 0.118） | 合成 specified-oracle（Reviewer：不是任何 patch map 的上界）；G1 的 w28 增益量級可由讀出幾何重現（充分性，非因果）；Gate 0 顯示 FWHM 不是 VUS/AP 好代理（EB-045） |
| R7 | **E-CTX：同像素 query patch 的最終 token 因遠處內容而漂移**（E1 +0.0421 [0.0407,0.0436]；C0 為 0，故來自 attention） | EB-009 | 28 條合成序列（7 背景），ANOM 與 BENIGN 改動強度未匹配；E2（patch 層 FAR）不是 event/VUS 層 |
| R8 | **所有試圖超越 OEWK 的下游改造，在未讀資料或預註冊檢驗上全部失敗或僅探索性成立**（見 §2 清單） | EB-015、EB-025、EB-033、EB-037、EB-040、EB-045、EB-049、EB-054、EB-056、EB-058、EB-067、EB-069、EB-072 | 這是「方法失敗」的穩健累積，**不是**對上層研究問題的否證（§2） |
| R9 | **不存在 label-free 的 regime／尺度／方法路由**：E-HYB 的 κ=max/p99 方向相反；L/P 幅度比相關在各 benchmark 內正負不一；D6 跨層分歧 tile AUROC 0.455 < 隨機 | EB-017/018、EB-055、EB-067 | 皆在已讀資料；oracle router（用資料集身分）處處贏，說明異質性是真的，但無法部署 |

---

## 2. 被反駁的「假說」vs 失敗的「方法」

**嚴格區分**：反駁假說＝預註冊／受控設計下，結果與該機制陳述相反且設計有鑑別力；方法失敗＝某個固定實作沒達標，不推論上層假說。

### 2.1 假說層級（在其測試範圍內被反駁或被否定）
1. **計數模型先驗「R≥2 時 k=3 被 masking」被反駁**（k3−k1 +0.0685 [0.0357,0.1046]，合成）— EB-002。仍是合成、成因為事後解釋（BURST/OU 異質）。
2. **「重疊排除是普遍主要機制」被反駁**：UCR/k3 S1 +0.0016；但 WSD S1 +0.0443、NAB、paper-11 R2 為正 → 只能寫「依族群」— EB-006。
3. **S1′（k1/k3 分歧）作為污染／可靠度估計被反駁**：CLEAN 序列 S1′ 0.211 > 重複異常 0.200 — EB-026（只反駁此統計量）。
4. **H-LASTMIX（末段注意力混合造成損失）被反駁**：identity-attention 最後 1/3 個 block 使 TARGET −0.012/−0.028 — EB-062。
5. **H-Wcos（協方差白化是度量瓶頸）未獲支持**：Wcos−cos +0.0068 CI 含 0，且劣於中心化（−0.0738）— EB-047。
6. **「跨層分歧可預測 fine-stage 可救回性」被反駁（在已讀資料上）**：R_D6 AUROC 0.455 — EB-067。
7. **「像素密度是點異常增益主因」在合成 fixture 上被否定**（B−U −0.012）；主因是有效時間粒度／畫布佔用的打包效應 — EB-065（降級後的敘述）。
8. **Fable 的「寬畫布兩全」被所測兩種位置編碼處理否定** — EB-075。
9. **「A3 token 帶有超出局部斜率的事件資訊」無證據**（PH2，但為飽和 estimand，見 §4）— EB-030。
10. **「記憶污染限制 Yahoo 點異常」未獲支持**（oracle-clean −0.007；A3/A4 回退 29%/27%，檢驗力有限）— EB-074。

### 2.2 方法層級（只否定該實作；上層假說仍開放）
B6 直接替換（E-LAYER B −0.0501）；E-HYB 的 label-free 融合規則（`NO_NONINFERIOR_CANDIDATE`）；硬 PPM（TELCO 主對比 −0.0164）；PXE／H2′（score-level）；固定 CPD（drift+period-error 0.9412→0.0270）；LFAS k1/k3 router（−0.0030）；G1A 固定 NCE（+0.0071 < 0.02）；G2 masked-context B3 scorer（AP 0.0568）；GIR 讀出（`RO_PURE_NOT_IDENTIFIABLE`）；centering C（P1 inconclusive、S1 −0.0429）；單尺度取代 FULL；adaptive fusion（NO-GO）；跨層 Ridge 殘差（CLP-1 closed）；固定 16+240 RAW rank fusion（MIX−INC VUS −0.143）；E-CAUSE 候選 `B|B6|OEWK|P|V4`（NOVELTY_INSUFFICIENT，正式 confirm 無效）。

**這些失敗裡，作者／Reviewer 自己明載「不能推廣」的**：LFAS（只測一個統計量一種路由）、CPD（drift 與週期誤差混在同一生成器）、G2（fixture 無鑑別力、MSL_P-10 輸入退化）、GIR（僅 FUSED_OR 邊界未過；BIL_MIN 事後為正）、Q-BF（只否證排名平均）、C（只否證該定義的中心化）。

### 2.3 仍「完全未測」的上層假說（見 `hypothesis_coverage.csv`）
#73 跨尺度一致性殘差（H73-1/2）、#75 因果／抗污染的線上記憶（H75-1/2）、#71 的 source-disjoint 確認（H71-SD2b）、#72 的 soft context-conditioned retrieval、#79 的 H2（放大端到端）與 H3（fallback 行為）。

---

## 3. 仍未辨識的混淆

### 3.1 表徵 vs 渲染 vs 記憶/評分 vs 評估人工產物
| 層 | 未解之處 | 證據 |
|---|---|---|
| **表徵** | CLIP vs 原始值的差同時混入：距離（cos vs Euclid/√k）、2D 15×15 讀出 vs 1D、L/M/P 實作、final token 的窗口 self-attention 脈絡（Q-B Line A 的增量「可能來自窗口脈絡而非視覺」）；B6 vs FINAL 同時改深度與 `ln_post`（Errata E-b）及特徵幾何；`局部＋窗口`數值融合僅被一個排名平均算子否證（Q-BF），振幅保留型 z-融合、gate、學習式融合未測 | EB-035、EB-013、EB-071、EB-072、EB-062 |
| **渲染** | 像素密度／token 時間跨度／畫布佔用／位置編碼／線寬／窗長／視圖數在 PXD-1 與 E-CAUSE 皆打包變動；上游 marker=0.1、整條序列 detrend+min-max（非逐窗，P1 文件曾誤寫）、座標框（E-FRAME 主閘 NO-GO 但 secondary AP +0.0137）；ink 權重含邊框像素（G2）；A3 AUDIT-1 的 E=208 成因未驗證 | EB-004、EB-064、EB-065、EB-075、EB-028 |
| **記憶／評分** | R0 同時改「prototype→instance」與「自身排除」；R2 與參考集大小混淆（NAB 上隨機排除重現約一半）；k 的最優依族群反轉（UCR k1>k3，WSD k3>k1，paper-11 R3≈0）而無 label-free k 規則；參考稀疏化對 PPM 的代價只有 n=15 的相關證據；oracle-clean 縮小參考數 | EB-052、EB-006、EB-038、EB-074 |
| **評估人工產物** | VUS vs 固定 α F1 方向不一致（A3/A4 F1↓、WSD F1↑）；匯總權重翻轉符號（等權 vs 序列加權：SP −0.0119/+0.0283；C +0.0174/−0.0288；CLIP−RAWD +0.076/−0.039）；Yahoo 占 75% 序列但僅 36% 權重且有重複序列；EVT 近天花板；±8 容忍 vs 精確點 AP 混用風險；SMD 標籤為 interpretation proxy；「FPR」曾由標籤校準 ~5% by construction；Yahoo 為文獻批評之 trivial 基準 | EB-024、EB-055、EB-078、EB-016、EB-041 |

### 3.2 上下文 vs 局部支持
- E-CTX 顯示遠距漂移（d=8–10 約為 d=0 的 12%，>10×BENIGN），且 B3 在 oracle 下比 final 局部；**但**「淺層局部性」只在有 pristine counterpart 的條件下量到（EB-057），G2 的遮蔽上下文實作在合成 fixture 上 AP 低於隨機排序方向（AUROC 0.318，EB-058）。
- PXD-1 補回 240 點上下文時，內插與重複兩種位置編碼符號相反（NASA +0.056 vs −0.080），二者皆 OOD，所以「上下文不重要」不成立也不能反過來主張重要。
- H4 pooling 在 self-attention **之後**發生（E-CAUSE 審查），因此「patch 時間跨度」不是 encoder 原生支持的反事實。

### 3.3 來源／事件長度混淆
- POINT 層 282/282 為 Yahoo；LONG 層 116/121 為 NAB/NASA（EB-055）；A1 是唯一四層齊全的來源但 LONG n=5，無力判斷。
- UCR：每條恰 1 事件；WSD：中位 4 事件 → k 的反轉「與事件數一致」但只是相關。
- 因此「視覺擅長長事件／情境異常、原始值擅長點事件」只能寫成**跨資料族的描述性排序**，不能寫成因果；兩個封存 gate（E-HYB κ、Scale L/P）都沒有找到可部署的 label-free 代理量。

---

## 4. 技術瑕疵與勘誤（逐項，附來源）

1. **P1 前處理事實錯誤**（EB-004）：P1_DESIGN/RESULT 稱「每窗獨立 min-max」，實為全序列 detrend+min-max 且 `ylim(0,1)`（VLM4TS@0be0fc5 `preprocess.py` L38–49、L179–183）。kuo 端 `preprocess.py` byte 未 hash（NOT_ASSESSED）。
2. **P3 記憶體單位**：「29.2 GB」實為 29,187.7 MiB（`P51_REVIEW_CORRECTIONS.md` R4）。
3. **Errata E-a**（EB-012）：上游列讀出為「每欄最高 25% row 平均（top-60/240）」，E-CTX `fused_time` 用下四分位數；E-CTX 的遠場 Δt／argmax 22–42%／「空白 row 決定分位數」假說只適用該實作，**已撤回**（對上游讀出）。論文文字與程式碼不符早在 D4 記錄，之後文件仍沿用論文措辭。
4. **Errata E-b**（EB-013）：A0 = 最後 block 經 `ln_post`、未投影；B6/B9 為 residual stream 無 `ln_post`；「penultimate」用語錯誤，E-LAYER 的層效應混 normalization。
5. **PR #59 D1 的 E-LAYER Stage A 資料錯置**（A3/A4/NABDEV/NABU vs 實為 A3 100+NABDEV 11；EB-023）。
6. **E-HYB**：NABU n=33 vs 預註冊 34（腳本略過無標註序列，未事前揭露）；CI 與點估計估計量不一致（cluster-equal CI vs channel mean）；B1 事後取消 Stage B（EB-017）。
7. **ELB_SMD estimand 不一致出現兩次**：PPM Stage A（EB-032）與 PXE Phase I（EB-037；channel −0.0473 vs machine −0.0591，CI [−0.1020,−0.0238]）。
8. **PXE amendment 時序錯寫**：結果檔稱兩次修訂皆在任何對比計算前；實為 amendment 2 在 288 條部分對比（run_21055684_noTELCO）**之後**（EB-037）。
9. **CPD**：絕對 AP 表與 CSV 不符（drift 0.984→0.070 應為 0.9412→0.0270）；FPR 由測試序列真正常標籤校準，「大量誤報」主張撤回；ROCOD 作者誤植且稱「數學等價」無證；Issue #63 完成留言仍保留舊數字（EB-041）。
10. **TELCO**：P0b 缺口（切分時序、可匹配參考數）是**執行後**補做；Reviewer 要求的「雙方分別授權」未取得；標籤讀一次後從 job 目錄刪除、原始值與標籤未入庫（只有逐序列 metric 可重現）；測試長度 26,496（第三方文獻 25,143）（EB-033）。`VISION_ADDS_BEYOND_RAW_PHASE` 被改讀為 `VISION_PIPELINE_BEATS_TESTED_RAW_PHASE_BASELINE`（EB-035）。
11. **AUDIT-1** 首稿誤寫「每窗口 min-max」；E=208 vs 門檻 200 未放寬（正確）；成因（座標框、bilinear 擴張）未驗證（EB-028）。
12. **AUDIT-2 PH2「斜率 AUROC=1.0」是 target-conditioned 的飽和估計**：正例在 GT 事件點取 τ、負例在遠離事件處隨機取 τ（部署不可得）；低／中斜率三分位無正例（positivity 違反）（EB-030）。主分析 F 判 `F_PIPELINE_SUSPECT`（pooled null 0.6155）。PH1（+0.311）是看過主結果後的事後分析，被 PH2 推翻（EB-029、031）。
13. **TN-1**：主分析負例含邊框 token（AUROC 下限 ~0.75）— 作者自認設計缺陷；Addendum A 事後修正（EB-070）。
14. **PAPER11-C**：G3 parity 在三條 SMAP（不是一條）超過 1e-6（4.784825e-6），**門檻由 owner 放寬 10× 後從頭重跑**（Amendment 1 事後才審）；A4 evaluator parity 報 n=244（join 未篩 benchmark）（EB-051）。
15. **MA-P0**：事前承諾的 S1 五組敏感度未被封存 runner 執行（事後補算，標 POSTHOC）；R5 是 OEWK−**FIXED** 不是 −ORIG；加法分解非因果（EB-052）。
16. **Scale-P0**：H-DIL 標籤由人工依封存規則判讀（runner 未輸出）；`DIL_CONFOUNDED_BY_SOURCE`→`DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED`；P1 列單一比較標籤「HARM」未做 Holm（Holm 後 NS）（EB-054/055）。
17. **PR #76**：real_probe 用 full stitched OEWK 選候選，卻只重算單窗 P-only 225-token 平均（讀出契約不一致）；8 個 sham 有 4 個落在標註事件區間；PR 666 files／~90k 新增行（EB-059）。G2 的 33 窗 bank 只能取 7/8 參考（封存規則的 eligibility failure），117 窗為事後預先宣告的敏感度（EB-058）。
18. **PR #77（E-READ）**：HOLD **非盲測**——封存 commit 內 `ref_p11ma_per_series_arm.csv` 已含 HOLD 序列的 incumbent 與 DIFF VUS；TARGET（A3+A4）由已讀標籤定義；DUAL_MAX GUARD 邊際僅 0.002；bootstrap seed 用 `len(tag)`（均見 PR #78 `ECAUSE_REPORT.md` §1 的稽核，E-CAUSE 作者稱 PR #77 為「我自己的工作」）（EB-060/061）。
19. **PR #78（E-CAUSE）**：候選 confirm gate 與封存協定 §8 不一致（(i) 在 R_PT、(ii) 在 REV4 ∈ R_SHAPE4）；`U−C` 混入畫布佔用／位置編碼；數值對照在同一資料上取 best-of-8（EB-065/066）。先導種子 8001 的標籤相依數字封存前已看過。
20. **CLP-0**：協定僅本機記 sha256 未先推 seal；kuo SSH 逾時改本機 CPU（後以 GB10 token 交叉驗證 1.03e-5）（EB-069）。
21. **F0／成本**：「fine-only 很便宜」與「selective 比 dual-everywhere 省」是不同 comparator；成本僅算術估計，未測速（EB-068）。
22. **Q-BF 事前規則缺陷（自揭露）**：`COMPLEMENTARITY_SUPPORTED` 只要求 MIX 好過較差單臂（內插即滿足）（EB-072）。
23. **Fable discovery 的內部更正**：反方審查指出 DX-2「WIDE 融合」實為 P-only 4 px/pt、八選一事後挑選；PXD-1 第 1 次渲染 marker=2（上游 0.1）、第 2 次 fork+torch 死鎖（EB-075/076/078）。
24. **記錄性問題**：RAM 分支文件曾把上游 marker 寫成 2（discovery 報告 A.3 #1）；`Issue #63` 完成留言有亂碼「569X」。

---

## 5. 曝光帳（本期；`evidence_tier` 對照）

| 資料 | 角色／切分 | 本期曝光事件 | 目前狀態 |
|---|---|---|---|
| Yahoo A1–A4、NASA MSL/SMAP、NAB 5 子集（paper-11 共 492/488 標籤） | **已讀 DEV（反覆選方法）** | E-LAYER A、E-HYB、PPM、MM-D/RXF、PAPER11-C/MA/Scale、E-READ、F0、CLP-1、Q-B/Q-BF（DEV 非 Yahoo 65 條）、discovery DX/PXD | `exposed_read_data`；**E-READ 的 DEV 249／HOLD 243 是同一批已讀標籤的內部切半，不是 holdout**（HOLD 非盲） |
| Yahoo A3/A4 | 方法選擇資料（PPM 在 A3+NABDEV 選出；B6+P 的 TARGET 由 A3/A4 標籤定義） | 見上 | A4 為「同家族、未直接用於選擇」，不是獨立 |
| NAB 44 條（NABDEV 11 + NABU 33/34） | 開發集（MM-1→MM-2→MM-R→MM-D→RXF→P1 選出 OEWK；M-G1 看過後才聚焦 C） | EB-019、EB-047 | 開發集；NAB 五組同源 |
| TSB-AD-U eval 12 族 188 + 85 條 | 已讀（E-EXPAND／E-ENC） | MMR §4 | 已讀 |
| **UCR 82／WSD 79（非 eval）** | **P0 稽核、P2 協定在讀標籤前封存、P3 一次讀取** | #51 | 同家族 sequence-disjoint；P3 之後**即為已讀**；UCR 另有 Eva 70 已讀、Tuning 6／WSD 5 排除；成本政策排除最長 1 條 UCR |
| **SMD 40 channel（23/28 machines）＋NAB realKnownCause 2＋Stock 2** | E-LAYER Stage B「amended unread-source」；interpretation_label proxy；label-presence 預篩 | #55 | 外部（owner 授權）；之後又被 E-HYB 的 ELB_SMD、PPM、PXE 重複使用 → **已讀** |
| **SMD 其餘 720 channel** | `NOT_SELECTED_QUOTA` | #59 | 未讀逐點標籤、未渲染、未計分，但**已有 channel 層 label-presence 預篩**；僅剩 ≤5 台 machine-disjoint（121 channel），同一 SMD family → **不可當獨立確認** |
| **TELCO 12 KPI（IEEE DataPort，owner 提供）** | 外部單次確認（PPM 主對比）後再被 PXE 重用 | #62 | 標籤已讀；單一業者；P0b 補做在後；**不可再當確認** |
| **SKAB（35 檔）** | M-G2 候選；標籤隔離、0 解析、0 計分 | #66 | `NOT_SUITABLE`（n_eff=3）；`valve1/1.csv` 先前（Plan B）已讀含標籤計數 |
| ESA-ADB | 文件稽核 | #62 | `NOT_ELIGIBLE_FOR_UNCHANGED_PPM`，未下載 |
| **合成** | P1（435，已用來選 k3）；E-CTX 28；LFAS（重用 P1）；CPD 探索種子 101–103／「確認」201–205（同 commit）；G1A 201–220（已用）；G2 7101–7105（已用）；E-CAUSE DEV 8101–8110／CONFIRM 8201–8210（先導 8001 標籤已看）；TN-1 9001–9005；waveform 20 base；CLP-0 fixture | | **保留且未開啟**：G2 種子 7201–7220；Issue #84 文字另列 8301–8310、8401–8410 為不可用保留種子（本期未見其被使用） |
| **evidence_tier = `source_independent_confirm`** | — | — | **本期零列**：沒有任何結果達到來源獨立確認 |

---

## 6. 可能受 Reviewer／Owner 偏好引導之處（需審慎，皆指向可驗證記錄，不是動機推測）

1. **身分與授權鏈**：所有 Reviewer 留言／review 都由 `kuo1234`（owner 帳號）發出；AUDIT-1 的先前 Reviewer gate 被稱為「ChatGPT Reviewer gate」（Issue #60 comment 6630924297）；AUDIT-1 d0 的複審由 owner 指派的 Sonnet 子代理完成（非 Reviewer GO，comment 6630699389）；Issue #60 comment 6632990303 記載針對 AUDIT-2 d0 的 Reviewer 審查留言兩次被工具安全檢查擋下，由 owner 在對話中轉達、僅登錄決策標籤。→ Reviewer 獨立性無法由 repo 證明。
2. **「先授權、完成後一起 review」成為常態**：E-CTX-0、E-LAYER、E-HYB、LFAS-1a、AUDIT-1/2、TELCO、PXE 均由 owner 事前授權並在 Reviewer 判定前執行；owner 在 11/03（#53）明確覆蓋 `NO_PROTOCOL_SEAL／GPU_NO_GO`，在 11/04（#60）覆蓋 `NO_EXECUTION`。E-HYB 未經 Reviewer 要求的專項審查即合併（#57 README）。每次 seal→run 的 git 時序可核對，但「事前 Reviewer 把關」並不存在。
3. **政策放鬆鏈**：#58 允許「大贏小輸」並取代舊的全家族 −0.02 guardrail；11/04 owner 解除所有 CPU/GPU 人為上限與「每次 run 須核准」（#60 comment 6633397832）；11/09 owner 因 M-G2 外部 family 取得失敗，宣告「不再將取得全新外部 family 當作必要前置」（#66 comment 6733983881），轉向與原論文同 benchmark 的探索性比較。→ 提高研究者自由度與 forking paths（160 個 grid arm、8 個 DX-2 融合變體、C 在看過 NAB 後才被聚焦）。
4. **議題本身預設結論**：#58 D4 把敘事 A（OEWK/Memory Aggregation）標為「預設首選」；#63 的 CPD 候選由 Gemini 提出；#71–#75 預列先例與假說名稱；Reviewer 多次明示「不得以沒有新算子為 veto」，並一再把研究導向「機制消融／負結果章」。
5. **Reviewer 引導的轉向**：#53 review 建議中層 token → E-LAYER；#62 review 指定 ESA-ADB → 被作者以 P0 desk audit 推翻並改 TELCO；#76 review 要求 G2 protocol → G2 NO-GO；#77 review 建議下一步 #74；#78 review 建議轉 #75。E-LAYER/PPM 的 Reviewer 判定語常為「值得做新假說」，實際每條後續線都回到負結果。
6. **owner 歸檔合併覆蓋 Reviewer 的 Draft 指示**：11/12 對 #62/#64/#66/#68/#70 等「Owner-requested archival merge」，覆蓋 PR 內「維持 Draft／不要合併」；同日 owner 為多個 issue 加 closeout 留言並加註 `勘誤` 置頂。→ main 的內容 ≠ Reviewer 驗收範圍。
7. **同一作者鏈自審**：PR #78 稱 PR #77「是我自己的工作」，由其子代理審計；PR #77/#78/#80–#85 的「獨立審查」由同一 agent 家族完成。
8. **事後解釋與標籤**：`VISION_ADDS_BEYOND_RAW_PHASE`、`FUSION_BASELINE_RETAINED`、`LOCAL_GO_SCOPED`、`MEMORY_GAIN_CONFIRMED` 等標籤字面強於 Reviewer 後續限縮的範圍，需連同限縮語一併引用。

---

## 7. 嚴格 Reviewer 最需要的 10 項事實

1. **唯一事前封存、當時未讀的確認**是 UCR 82 條 OEWK−M0 +0.2901 [+0.2177,+0.3650]（EB-005）；它是 family 內 sequence-disjoint（非 source-disjoint）；WSD +0.0203 INCONCLUSIVE（EB-008）；對 MP 的優勢在 97.5% CI 與 Facility 不穩（EB-007）。
2. paper-11 的 OEWK 增量 +0.0681 是**相對 FIXED**、集中於 NAB/NASA（Yahoo≈0）、不是 11/11、且為已讀資料上的探索性結果；其拆解（R0 +0.0323、R2 +0.0295）都有先例且受 cardinality／兩因素混淆（EB-050、EB-052、EB-077）。
3. **沒有任何一列達到 `source_independent_confirm`**；沒有乾淨未讀 family（SMD 僅剩 ≤5 machines、TELCO/SKAB 已用或已曝光、paper-11/UCR/WSD 已讀）（§5）。
4. 所有超越 OEWK 的改造在未讀資料或預註冊檢驗上失敗：B6 −0.0501（EB-015）、C 的 S1 −0.0429（EB-049）、PPM TELCO −0.0164（EB-033）、PXE NABU/SMD/TELCO <−0.02（EB-037）、LFAS −0.0030（EB-025）、G1A +0.0071（EB-056）、G2 AP 0.0568（EB-058）、D6 AUROC 0.455（EB-067）、MIX−INC −0.143（EB-072）。
5. **點異常**：Chronos 勝 FULL 於 Yahoo A1–A4、DIFF 勝於 A1/A3/A4（A2 例外 0.676 vs 0.872）；NAB/NASA 與 LONG 層則 FULL ≫ DIFF/Chronos；此異質性與資料來源、事件長度、窗口數、密度全面混淆，沒有 label-free 路由（EB-079、EB-055、EB-017/018）。
6. **Q-B 的「視覺有範圍價值」**僅限 65 條已曝光非 Yahoo、事件全 ≥17 點、VUS 形狀；EVT 上 INC−A16_RAW +0.005 [−0.007,+0.018]、INC−DIFF −0.014；事後 A240_RAW 以 0.2 CPU 秒追平 VUS（+0.004 [−0.060,+0.063]）；Q-BF 只否證排名平均算子——因此「CLIP 必要／不必要」兩者皆未被證明（EB-071、EB-072）。
7. **機制語句多半被限縮或撤回**：E-a/E-b（讀出名稱與 ln_post）、E-CAUSE 的「sole cause」降為打包效應（畫布佔用／位置編碼）、E-READ 的 HOLD 非盲且 TARGET 由標籤定義、PH2 斜率 1.0 為 target-conditioned 飽和值、P1 前處理敘述錯誤（§4）。
8. **統計單位**：UCR 82 群=82 序列；SMD 23 machines 而非 40 channels；TELCO 12 KPI 單一來源；paper-11 的 11 組≠11 母體（NAB 五組同源、Yahoo A2–A4 合成）；匯總權重可翻轉結論符號（EB-055、EB-078）。
9. **程序彈性**：G3 門檻 1e-6→1e-5 後重跑；E-LAYER B0 兩次資料不足後以 A1/A2 換資料；E-HYB B1 取消 Stage B；MA-P0 預承諾 S1 未履行；PXE 修訂時序錯寫；多次 agent 轉錄數字與 CSV 不符而經 Reviewer 才被抓出（CPD、PR #59 D1、P3 單位）（EB-051、EB-080、EB-041、EB-023）。
10. **治理**：owner 先授權後 review 成為常態、Reviewer 與 owner 同帳號、部分 Reviewer 留言經轉達、owner 放寬外部確認與算力限制並於 11/12 覆蓋 Draft 指示做歸檔合併（EB-081、§6）。對外引用任何「Reviewer 驗收」須逐一確認是事前把關還是事後聯合審查。

---

## 8. 對 Issue #86 決策的直接含意（僅標示，不替上層下結論）
- 已有穩固理由**停止**的路線：再調 kNN/k/exclusion/median、centering/whitening、單尺度或兩兩尺度融合權重、PPM/PXE/CPD 變體、固定跨層 Ridge/NCE/masked-context scorer、selective-zoom router D6、rank-average 數值融合。
- **證據不足、不可宣稱已被否證**：淺層局部資訊的可部署利用（G2 之外）、soft context-conditioned retrieval、跨尺度一致性殘差（#73）、因果／抗污染線上記憶（#75）、時間粒度×事件長度的真實資料因果（#74）、振幅保留型數值多尺度基線 vs OEWK 的**預命名**確認（Q-B 建議的下一步，仍需未曝光來源）。
- 任何 claim-bearing 新實驗的**第一個瓶頸是資料**（§5：無乾淨未讀 family）。
