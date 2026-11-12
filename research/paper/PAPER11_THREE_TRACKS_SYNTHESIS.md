# PAPER11 三軌綜整：Centering／Memory／Scale（docs-only）

> **回應：** Reviewer 第十四輪（PR #70 comment 6759117088）`RESEARCH_SYNTHESIS_NEXT`。
> **性質：** docs-only。0 GPU、0 encode、0 新標籤讀取、0 新資料、0 調參、0 新計分。
> **數字來源：** 各列附 commit。標 `RECOMPUTED` 的數字，是從已提交的 `p11sc_per_series_arm.csv`（@`0b052e0`，sha256 `7553aa4c…4daa`）唯讀重算的描述值，**不是封存統計量**，彙整在 [`appendix/paper11_three_tracks_descriptive.csv`](appendix/paper11_three_tracks_descriptive.csv)。
> **引用基準：** PR #70 head `0b052e0`。PR #66 → #68 → #70 是堆疊分支，所以三軌的檔案都在這個 head 上。
> **證據等級：** 三軌都是 `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`。11 組的 GT 在先前輪次已讀，同一批資料族也多次被用來選方法。**這不是獨立確認。**

## 0. 摘要

1. **可重現的 benchmark 增量只有一項**：OEWK − FIXED = **+0.0681** [+0.0475, +0.0902]（P1，11 組等權 VUS-PR）。它相對的是 **FIXED（M0）**，不是 ORIG。ORIG → FIXED 的程式修正（+0.0235）必須分開寫。
2. 這個增量**不是 11/11**：6 組 GAIN、5 組 INCONCLUSIVE，集中在 NAB Art、NASA、NAB AWS／Tweets。它的兩個主要成分 R0（逐窗口 all-pairs，並排除 query）與 R2（排除時間重疊窗口）都有先例。**三輪驗收不等於已取得原創演算法貢獻。**
3. **C（centering）**：P1 為 INCONCLUSIVE；在從未計算過 C 的 5 組上 HARM；已停止，不再重調。**Scale**：FULL 保留為固定基準，但這不證明 FULL 最優。H-DIL 被來源混淆、無法辨識。adaptive fusion 判 NO-GO。
4. **失敗範圍**：在 Yahoo 點異常上，Chronos 在 A1–A4 都勝過所有 ViT 臂；DIFF 在 A1、A3、A4 勝過所有 ViT 臂，A2 是例外。模型無關的讀出分析（I65 P0-C）顯示：即使是理想 patch 偵測器，經 FIXED 讀出後的 VUS 上限也只有約 0.72–0.75。
5. 下一步提出 **2 個可被反例推翻的候選問題**（§5）。兩者都只是文件，**未授權執行**。論文主線待 Owner 在「OEWK 改良＋適用邊界」與「新架構／可驗證機制」之間決定；§6 附我的建議。

## 1. 三軌總表

| 項目 | PAPER11-C（Centering） | PAPER11-MA-P0（Memory 聚合） | PAPER11-SCALE-P0（L/M/P 融合） |
|---|---|---|---|
| Issue／PR | PR #66（Issue #65 線的延伸；owner 2026-11-09 改為 paper-11 範圍） | Issue #67／Draft PR #68 | Issue #69／Draft PR #70 |
| 協定與封存 | v1 `f5769c8`（`SHA256SUMS_SEAL` sha256 `7c3159f4…70f2`）；Amendment 1 `0eef001`（`SHA256SUMS_SEAL_A1` `58ae645d…d4aa`） | `7cf8b46`（`SHA256SUMS_SEAL` `ac64de43…2aa4`） | `37b5f57`（`SHA256SUMS_SEAL` `8d2c57f1…6752`） |
| 執行 | 新 encode 17,140＋50（G1）；第一次在標籤前於 G3 `TECH_STOP`（`e839461`），依 owner 決定以 Amendment 1 重跑一次 | 0 encode，一次；score manifest `52f26ac4…` | 0 encode，一次；scores_manifest `8334daff…`；runner `d210e276…` |
| 結果／勘誤 | 結果 `48713ba`；勘誤 1 `5b68cb3` | 結果 `ce16402`；勘誤 1 `d97dac5` | 結果 `0b052e0`；勘誤 1（本次提交） |
| 主要 estimand | ΔC = (OEWK+C) − OEWK，P1 | R0–R5（Holm-6），P1 | SP／SL／SM = 單尺度 − FULL（Holm-3），P1 |
| 主結果 | **+0.0174** [−0.0037, +0.0408] → `PAPER11_C_INCONCLUSIVE` | R0 **+0.0323** GAIN；R1 +0.0064 NS；R2 **+0.0295** GAIN；R3、R4 ≈ 0；R5 = OEWK − FIXED **+0.0681** | SP −0.0119（raw p 0.0288，Holm 0.0576 → NS）；SL −0.0151 NS；SM −0.0187 **HARM** → `FUSION_BASELINE_RETAINED` |
| 負面結果 | S1（C 從未計算過的 5 組）**−0.0429** [−0.0630, −0.0229] HARM；Yahoo A1–A4 經 Holm 後全部 HARM | R1 在新補 247 條上 −0.0257，方向為負；AP_k1_self − AP_k3_self −0.0634 | SM HARM；SL 在 Yahoo4 −0.0990；SP 在 NAB5 −0.0525、NASA2 −0.0344 |
| 統計異質性 | NAB Art +0.164、Tweets +0.122（Holm GAIN）vs Yahoo HARM；M1／M2 為 GAIN，VUS 為 INCONCLUSIVE | R1 正負並存（NAB Art +0.152、Tweets +0.056 vs A2 −0.075、AdEx −0.072）；R2 10/11 為正 | Yahoo4 SP +0.0502 vs NAB5 −0.0525；來源等權 SP −0.0122，序列加權 SP **+0.0283** |
| 因果限制 | C 是看過 NAB（M-G1）後才選的；S1 揭露了選擇風險 | R0 同時改變兩件事；R2 同時改變參考集大小（cardinality）；47%／43% 是代數 telescoping，不是因果比例 | H-DIL 分層由 GT 定義，且與來源重疊（POINT 282/282 為 Yahoo，LONG 116/121 為 NAB／NASA） |
| 已有先例 | 直接先例：Suzuki et al. EMNLP 2013（centering 降低 kNN hub）、Hara et al. AAAI 2015（localized centering）、BERT-whitening；見 `C_MECHANISM_SELF_REVIEW.md` §5 | Matrix Profile 的 exclusion zone；all-pairs 的 kNN 比對（VLM4TS 論文 Table 5 all-pairs、PatchCore、MuSc） | 多尺度等權融合即上游 ViT4TS 本身；單尺度消融是標準 ablation |
| Reviewer 判定 | 第十二輪 6735142724：接受為探索性；Amendment 1 附偏離接受；OEWK 增量受支持但新穎性未建立；C 停止 | 第十三輪 6736211803：`MEMORY_SIMPLE_BASELINE_SUFFICIENT / MEMORY_AGGREGATION_EXTENSION_STOP / SCALE_ABLATION_NEXT_DOCS_ONLY` | 第十四輪 6759117088：`PAPER11_SCALE_P0_RESULT_ACCEPTED_EXPLORATORY / FUSION_BASELINE_RETAINED / DIL_CONSISTENT_BUT_SOURCE_CONFOUNDED / ADAPTIVE_FUSION_NO_GO / TWO_SCALE_FOLLOWUP_NOT_RECOMMENDED / RESEARCH_SYNTHESIS_NEXT` |

來源：`i65_point_bottleneck/PAPER11_C_RESULT.md`＋`_ERRATUM_1.md`、`paper11_ma_p0/PAPER11_MA_P0_RESULT.md`＋`_ERRATUM_1.md`、`paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT.md`＋`_ERRATUM_1.md`（全部 @`0b052e0`，勘誤 1 為本次附加）。

## 2. 問題一：確認的增量是相對 FIXED，還是相對 ORIG？

**答：相對 FIXED。** 「原始 ViT4TS 的程式修正」與「memory 聚合的改變」必須分層報告。

| 步驟 | 改了什麼 | paper-11 P1（VUS） | paper-11 S1（5 組） | 在當時未讀資料上的封存證據 | 狀態 |
|---|---|---|---|---|---|
| ORIG → FIXED | harmonic board 的 `isin(idx+1)` 錯位修正（D1）；其餘不動 | +0.0235 [+0.017, +0.030] | +0.0393 | E-CONFIRM A4 raw AP M1 +0.0210 [0.0110, 0.0313] `REPAIR_CONFIRMED`；但 causal M2 −0.0199 為有害方向 | raw 分數層 `CONFIRMED_WITHIN_SCOPE`；paper-11 為探索性重現 |
| FIXED → OEWK | median prototype → 逐窗口 all-pairs、第 3 近鄰、排除 \|i − j\| ≤ 3 | **+0.0681** [+0.0475, +0.0902] | +0.0383 [+0.0170, +0.0608] | MM-3 UCR OEWK − M0 +0.2901，97.5% CI [+0.2177, +0.3650]，`CONFIRMED_WITHIN_SCOPE`（family 內 sequence-disjoint）；WSD +0.0203 `INCONCLUSIVE` | UCR 範圍內確認；paper-11 為可重現的探索性增量（Paper11-C 與 MA-P0 的 R5 逐位元相同） |
| ORIG → OEWK | 上兩步合計 | +0.0916（`RECOMPUTED` 點估計，無 CI） | — | — | **不可**當作單一主張；只作描述 |

- **寫法規則：** +0.0681 只能寫成「OEWK 相對 FIXED（M0）」。引用 +0.0916 時必須同時拆成 +0.0235（修正）與 +0.0681（聚合），並註明它沒有 CI、不是事前 contrast。
- **ORIG 本身的可重現性：** ORIG 的 F1-max 重現了論文 A1 0.6139、A2 0.8916、MSL 0.5435、SMAP 0.7259；A4 為 0.442，與論文的 0.565 不符，這個不符保留。
- **外部參考（owner 提供，描述）：** TELCO 上 APk3_ovl − A0 為 +0.2874 [0.2159, 0.3581]，12/0。這是 PPM 預註冊執行中的次要對照，不是 OEWK 的確認主判定。

## 3. 問題二：哪些已完成、哪些只是探索；解釋的上限

### 3.1 主張與狀態

| 主張 | 狀態 | 依據 |
|---|---|---|
| FIXED 修正改善 raw 分數 | `CONFIRMED_WITHIN_SCOPE`（A4）；paper-11 為探索性重現 | E-CONFIRM；Paper11-C ΔFIX |
| OEWK 改善 M0 | `CONFIRMED_WITHIN_SCOPE`（UCR，family 內）；paper-11 可重現但**不是 11/11** | MM-3 P3；Paper11-C E4 |
| C 是穩定增量 | **不成立**：P1 INCONCLUSIVE，S1 HARM，Yahoo 全部 HARM | Paper11-C |
| order statistic（R1）是可推廣的機制 | **未觀察到**跨 11 組的穩定平均增量；不能寫成「order statistic 無用」 | MA-P0 勘誤 E4 |
| 排除重疊窗口（R2）有效 | benchmark 上為正（探索性）；有 cardinality 混淆；有 MP 先例 | MA-P0；MM-D |
| 三尺度融合優於單尺度 | **未主張**。只有 `FUSION_BASELINE_RETAINED`：沒有任何單尺度在 P1 上整體改善 FULL | Scale-P0 勘誤 E3 |
| 事件長度決定最佳尺度（H-DIL） | 事前規則判 `DIL_CONSISTENT`（`LABEL_DERIVED_POST_RUN_FROM_PRESEALED_RULE`），但 `DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED` | Scale-P0 §4–§5；勘誤 E1–E2 |
| 存在 label-free 的尺度／方法路由 | **NO-GO**：E-HYB 的 κ 方向錯誤；L/P 幅度比為 Simpson 型相關 | E-HYB A；Scale-P0 §5b′ |

### 3.2 主要解釋上限

1. **C 在新資料上有害**：C 是看過 NAB 才選的。在 C 從未計算過的 5 組上 −0.0429，Yahoo 全部 HARM。因此 C 至多只能寫成「NAB 類的局部改善」這樣的條件性描述，而且沒有事先固定的 label-free 適用判準。
2. **R0 同時改變兩個因素**：prototype → 逐窗口比對，以及是否含 query。它不能歸為單一新演算法。
3. **R2 有 cardinality 混淆**：OEWK − AP_k3_self 同時縮小了參考集。Paper11 全範圍沒有做 cardinality-matched 隨機排除。MM-D 在 NAB 上，matched 隨機排除就能重現約一半的 R2（RX_k3 − AP_k3_self = +0.0133）。
4. **H-DIL 被來源混淆**：分層本身由 GT 定義，而且幾乎等於資料來源。A1 是唯一四層齊全的組，但其中 LONG 只有 n = 5（VUS SP +0.0305 [+0.0000, +0.0839]），既不能否證事件長度機制，也不能確認它。
5. **判定依賴匯總目標**：Scale 的 SP 在 P1 為 −0.0119，序列加權卻是 +0.0283；C 在 P1 為 +0.0174，序列加權是 −0.0288。所有判定都只對事前固定的「11 組等權」成立。
6. **代數分解不是因果比例**：R5 = R0 + R1 + R2 是固定路徑上的 telescoping 恆等式，換拆解順序，各步的份額就可能改變。
7. **11 組不是 11 個獨立母體**：NAB 五組同源；Yahoo A2–A4 是合成資料；另有 4 組完全相同的重複序列（敏感度分析顯示不影響結論）。
8. **指標不一致**：C 在 P1 的 M1／M2 為 GAIN，但主要指標 VUS 為 INCONCLUSIVE。M-G1 的 Wcos 在 A3 上 VUS 為正、M1 為負。引用 A3 的 VUS 時必須同時列出 M1。
9. **程序偏離（永久保留）**：C 第一次執行 `TECH_STOP` 後以 Amendment 1 放寬 G3；MA-P0 漏跑了事前承諾的 S1 敏感度（事後補算）；Scale 的 H-DIL 標籤由 runner 輸出事後依封存規則判讀。

### 3.3 失敗範圍：點異常上簡單基線仍然較強（`RECOMPUTED`，描述）

各格為 VUS-PR 平均。family 列為 benchmark 等權；stratum 與 benchmark 列為序列平均。DIFF 與 Chronos 的逐序列值是 E-EXPAND 已存向量，由 Scale runner 併入 CSV。

| 群組 | n | FULL（OEWK） | P_ONLY | DIFF | Chronos | DIFF > FULL | Chronos > FULL |
|---|---|---|---|---|---|---|---|
| NAB（5 組） | 44 | **0.491** | 0.439 | 0.154 | 0.168 | 3/44 | 3/44 |
| NASA（2 組） | 80 | **0.639** | 0.604 | 0.141 | 0.321 | 5/80 | 12/80 |
| Yahoo（4 組） | 364 | 0.523 | 0.573 | 0.701 | **0.790** | 235/364 | 324/364 |
| POINT 層 | 282 | 0.493 | 0.541 | 0.762 | **0.835** | 208/282 | 265/282 |
| LONG 層 | 121 | **0.570** | 0.530 | 0.168 | 0.273 | 10/121 | 17/121 |
| POINT × A1 | 15 | 0.477 | 0.518 | **0.689** | 0.677 | 11/15 | 10/15 |
| POINT × A2 | 67 | 0.872 | 0.870 | 0.676 | **0.944** | 6/67 | 61/67 |
| POINT × A3 | 100 | 0.455 | 0.507 | **0.903** | 0.881 | 97/100 | 96/100 |
| POINT × A4 | 100 | 0.280 | 0.358 | 0.689 | **0.739** | 94/100 | 98/100 |

- **範圍：** 在 Yahoo 點異常上，Chronos 在四組都勝過 FULL。DIFF 在 A1／A3／A4 勝過 FULL，但在 **A2 輸給 FULL**（0.676 vs 0.872）。所以「點異常」不是同質的失敗族（I65 §0.1 也有同樣的觀察）。
- **相反的一側：** 在 NAB／NASA 與 LONG 層，FULL 遠高於 DIFF 和 Chronos。這就是一直存在的 **regime complementarity**。
- **已知的部分原因（模型無關）：** I65 P0-C 顯示，給一個理想 patch 偵測器，FIXED 讀出後的 VUS 上限約 0.72–0.75；同一偵測器不經讀出（DIFFLIKE）是 0.93。A3 實測 FIXED 為 0.440，只有上限的約六成，所以 patch 層級還有一個**尚未辨識**的損失。
- **TimesFM、ROLLMAD、STL、IForest、ARIMA** 在 CSV 中只覆蓋 A1、A2、MSL、SMAP 共 244 條，不能與 P1 直接比較，因此本表不列。

## 4. 對 Reviewer 第十四輪的逐項判斷

依專案規則，Reviewer 的提案逐項評估，不全盤接受。

| # | Reviewer 的要點 | 我的判斷 | 依據／處理 |
|---|---|---|---|
| 1 | 從逐序列 CSV 重算 SP／SL／SM、來源等權與序列加權 | **同意，已獨立複核** | 本次從 `p11sc_per_series_arm.csv` 重算：SP −0.011858、來源等權 −0.012228、序列加權 +0.028303、Yahoo4 +0.050190、NAB5 −0.052485、NASA2 −0.034389，與 Reviewer 一致到小數第 6 位 |
| 2 | H-DIL 改標為 `DIL_SOURCE_CONFOUNDED_NOT_IDENTIFIED` | **同意** | 原文 `DIL_CONFOUNDED_BY_SOURCE` 暗示「由來源造成」的因果結論，A1 LONG n = 5 不足以支持。已寫入勘誤 E1 |
| 3 | DIL_CONSISTENT 標為 `LABEL_DERIVED_POST_RUN_FROM_PRESEALED_RULE` | **同意** | 原文的偏差 D1 已揭露，這次補上正式標記（勘誤 E2） |
| 4 | `FUSION_BASELINE_RETAINED` 不證明 FULL 優於 P／L-only；absence of improvement ≠ equivalence | **同意** | 勘誤 E3、E4 |
| 5 | 「四單尺度臂」其實是 FULL＋三單尺度；LM／LP／MP 未測 | **部分保留** | 協定、Issue #69 與結果文件寫的都是「四臂：FULL、P_ONLY、L_ONLY、M_ONLY」，沒有寫成「四個單尺度臂」。實質內容同意：兩兩組合**未測**，不能當成已被實驗否定。勘誤 E5 只補澄清 |
| 6 | 不建議展開 LM／LP／MP | **同意** | 理由是看過結果後才選的動機與比較家族擴大，不是成本：`sc_L`／`sc_M`／`sc_P` 已存，CPU 就能算，但不做 |
| 7 | adaptive fusion 需要 DIL_CONSISTENT **加上**事先可固定的 label-free 訊號 → NO-GO | **同意** | 這正是協定 §5 的後續門檻 |
| 8 | 不得宣稱跨家族泛化或新的融合演算法 | **同意** | 勘誤 E8 |
| 9 | 「PAPER11-MA-P0 的 OEWK − FIXED = +0.0681」 | **同意實質，補充出處** | 這個值最早是 Paper11-C 的 dOEWK；MA-P0 的 R5 是對它的逐位元 parity，不是第二次獨立估計，引用時寫「Paper11-C dOEWK＝MA-P0 R5」 |
| 10 | 三輪驗收 ≠ 足夠的原創演算法貢獻 | **同意** | §0 第 2 點、§6 |
| 11 | 新假說宜轉向 representation／time-point readout／label-free 定位訊號 | **大致同意，但對「label-free 定位訊號」保留** | label-free 路由已失敗兩次（E-HYB 的 κ、H-DIL 的 L/P 比），而且目前沒有未讀資料可以驗證第三種訊號。所以兩個候選都放在 representation 與讀出幾何上（§5），不提第三個 router |

## 5. 下一個新假說：兩個候選問題（未授權，只是文件）

**入選條件：** (a) 有明確的反例可以推翻；(b) 與 P07、I65（含 RO-1、M-G）、E-LAYER、E-HYB、H4／H5、G1 的既有結果不同；(c) 在讀任何標籤之前，就有一個 label-free 或純 oracle 的可辨識性閘門；(d) 先查新；(e) 不自動授權跑分。

**排除的方向（及理由）：**
- 兩兩尺度組合：同意 Reviewer #6。
- 再一個 label-free router：見 §4 #11。
- 再改 kNN、k、centering 或白化：MA-P0 已停止聚合擴展；M-G1 為 Wcos INCONCLUSIVE；C 有害。
- 替換讀出 operator：RO-1 GIR 為 `RO_PURE_NOT_IDENTIFIABLE`。
- 改用其他 encoder 層：B6 在未讀 SMD 上為 HARM。

兩個候選構成一個依序的分解：
- **Q-B** 先問：Yahoo 點異常上的劣勢屬於 memory 協定，還是屬於視覺管線？
- 若屬於視覺管線，**Q-A** 再問：是像素幾何，還是 token 本身？

### Q-B：Yahoo 點異常的劣勢來自 memory 協定，還是視覺管線？

- **背景：** POINT 層 FULL 0.493，DIFF 0.762，Chronos 0.835。TELCO 上，相同 memory 規則下，ViT token 比原始值好 +0.204（RAW_APk3_ovl 0.417 vs APk3_ovl 0.621）。但 paper-11 從來沒有「相同 memory 協定、只換表徵」的對照。
- **固定的對照臂（不新設計）：** `RAW_APk3_ovl`，**原樣沿用** `ppm/telco/telco_confirm.py` 的 `raw_arm`（`research/ppm-patch-phase-memory` @`2cfeeb6`）。
  - 它作用在 renderer 標準化後的原始值上，取 16／32／48 點片段，使用同一 memory 規則（k3、\|i − j\| > 3），以 harmonic 回投，線性內插到 240 點，再做 stitch 平均。
  - 它與 FULL 的差別是「CLIP token＋2D 讀出」對上「原始值片段＋1D 讀出」，兩者綁在一起。這是有意的：Q-B 只回答第一層分解。
- **可推翻的陳述（H-MEM）：** 在 A3＋A4（以 benchmark 身分定義母體，label-free）上，RAW_APk3_ovl 的 VUS 不實質高於 FULL，且仍明顯低於 DIFF。若成立，劣勢屬於兩者共享的 memory 協定（transductive kNN 遇到重複出現的尖峰），不屬於視覺管線。
- **競爭陳述（H-VIS）：** RAW_APk3_ovl 在 A3＋A4 上實質高於 FULL，並接近 DIFF。若成立，劣勢在視覺管線，於是 Q-A 有動機。
- **對 TELCO 方向的反例：** 若在 NAB＋NASA 上 RAW_APk3_ovl ≥ FULL，「視覺在 contextual 族勝過原始值」在 paper-11 上就不成立。
- **與既有研究的差別：**
  - E-HYB：把視覺分數與 DIFF／MP／POLY **融合或路由**，沒有固定 memory 協定。
  - E-ENC：在 M0 下比較 CLIP／PIX／RVIT，資料是 Z，不是 OEWK，也沒有原始值臂。
  - PPM／TELCO：只在 TELCO 上比較。
  - 本題**不是新的 kNN 變體**：RAW_APk3_ovl 是既有的固定對照，用來歸因。這與 Reviewer「不再試 kNN」的限制一致。
- **查新（初步）：** 原始值片段的 kNN／discord 加 exclusion zone 就是 Matrix Profile／DAMP 的設定；影像基礎模型加 PatchCore 式比對的 TSAD 也已有先例（ITF-TAD，arXiv 2408.14756）。對照臂本身沒有新穎性，貢獻只在歸因。
- **可辨識性閘門 G-B0（label-free，讀標籤前）：**
  - 對每條序列，計算 RAW_APk3_ovl 與 FULL 分數的 Spearman ρ 與前 1% 的 Jaccard，在 A3＋A4、NAB＋NASA 兩個母體分別計算。
  - 若兩個母體的中位 ρ 都 ≥ 0.95，**且**中位 Jaccard 都 ≥ 0.80，判 `QB_NOT_IDENTIFIABLE`：兩種表徵的排序可互換，停止，不讀標籤。
  - 門檻沿用 M-G0 G-I 的形式，是待審草案。
- **成本與資料：** CPU、0 encode。但標籤階段會重用已讀的 paper-11 GT，所以結果只能是探索性。依 owner 2026-11-05 的決定，zero-shot、免訓練的方法可以重用已讀資料。仍需 owner 授權。
- **論文價值：** 主線選 A 時，它補上「為什麼視覺式方法在尖峰上輸」這一章，而且是可辨識的分解；主線選 B 時，它決定 Q-A 值不值得花 GPU。

### Q-A：固定 240 點上下文、提高每點像素數，能否得到 w28 的點異常定位增益，而不付出 w28 在 NAB 的代價？

- **背景：**
  - VLM4TS 原論文已提出「resolution–context dilemma」，但它的解法是兩階段分解：Stage 2 交給 VLM，沒有在 Stage 1 的渲染幾何上處理。
  - G1 的 w28 同時改變了「每點像素數」與「上下文長度」：A3 M1 +0.245 `G1_CONFIRM_PASS`，但 NAB guardrail FAIL。
  - I65 P0-C Addendum 1 顯示，讀出的擴散寬度固定在**像素**上，所以 G1 的量級可以由讀出幾何重現。但這只是充分性論證，不是因果證明。
  - 這個構想最早是 `VIT4TS_REDESIGN_PROPOSAL.md` 的 R5（寬畫布），從未查新或驗證。
- **可推翻的陳述（H-PXD）：** 在固定 W = 240、固定 OEWK memory、固定讀出 operator 的條件下，把同一窗口畫在 k 倍寬的畫布上（224 × k·224，位置嵌入內插），會使 A3＋A4 的零容忍 M1 上升，且 NAB＋NASA 的 VUS 不低於事前邊界。
- **反例：**
  1. 模型無關的 oracle 預測：在可行的 k 下增益低於門檻 → 不可辨識，**在任何 encode 之前停止**。
  2. 真實資料上 A3＋A4 的 M1 沒有增益 → 固定上下文時，像素密度重現不了 G1 的增益，讀出幾何在真實資料上不是瓶頸。
  3. NAB 受損程度接近 w28 → 損害來自像素幾何或 CLIP 的解析度偏移，而不是上下文變短。
- **與既有研究的差別：**
  - G1：改的是窗口長度，也就是上下文。
  - RO-1：替換讀出 operator，不重新 encode。
  - H4／H5：在 w28 下做多視角預算或條件式重觀測。
  - E-LAYER：換層。E-HYB：與原始值融合。P07：不同系統的融合。
  - I65 只做到 oracle 層級的診斷；本題正是 I65 留下沒有做的辨識實驗。
- **查新（初步；4 次 web 檢索，未逐篇精讀，標 `NOT_VERIFIED`）：**
  - VLM4TS（arXiv 2506.06836）提出 dilemma，以兩階段解決。
  - MSPE（arXiv 2405.18240）指出 vanilla ViT 的 patch embedding 不適應解析度改變，高層特徵會偏移，這是本題的 OOD 風險。
  - Kaleido（arXiv 2610.04786）在 VisionTS 預測任務上研究渲染幾何（每列涵蓋多少時間）。
  - ViTAR（arXiv 2403.18361）研究任意解析度的 ViT。
  - **尚未找到**「固定上下文、改變每點像素數」的 Stage-1 TSAD 研究，但這需要完整查新才能下結論。
- **可辨識性閘門：**
  - **G-A0（純 oracle、CPU、0 模型、0 真實資料）：** 原樣沿用 P0-C PH-A2 的生成器（T = 1680、K = 10、h = 3、s = 0.01、24 條、seed 20261107）。在 W = 240 下比較 k ∈ {1, 2, 3} 的 FIXED 讀出（FUSED_MEAN／FUSED_OR）。若 k = 2 或 3 相對 k = 1 的 VUS 增益 < +0.03，**且**零容忍 AP 增益 < +0.05 → `PXD_NOT_IDENTIFIABLE`，停止。VUS 門檻與 RO-1 G0-c 相同。
  - **G-A1（需要少量 encode，label-free）：** 同一批窗口在 k = 1 與 k = 2 下的 P 尺度 OEWK 分數（對齊到相同時間格），計算逐序列 Spearman 中位數。≥ 0.98 → 沒有改變（不可辨識）；< 0.3 → `OOD_SUSPECT`，交 Reviewer 決定。這些門檻是草案。
- **成本與資料：** 需要 GPU 重新 encode；k = 2 時 token 數加倍，attention 成本約為 4 倍。只能用已讀的 paper-11 資料，所以是探索性；**沒有乾淨的未讀 family，確認被擋住**（`CONFIRM_BLOCKED`）。
- **論文價值：** 若成立，這是 Stage 1 唯一可驗證的新機制候選（對應主線 B）。若被推翻，它可以強化「讀出幾何與上下文」的邊界章（對應主線 A）。

**建議順序（只是提議）：** 先 Q-B 的 G-B0（CPU，便宜，而且決定 Q-A 有沒有動機），再 Q-A 的 G-A0（純 oracle）。兩者都要先寫成正式協定、經 Reviewer 審查並由 owner 授權。

## 6. 論文主線：交 Owner 決定

| 面向 | A：「OEWK 改良＋適用邊界」 | B：「新架構／可驗證機制」 |
|---|---|---|
| 已有正向證據 | UCR 封存確認 +0.2901（family 內）；paper-11 可重現 +0.0681（探索性，非 11/11）；FIXED 修正（A4 確認） | 目前沒有。唯一的機制候選是 Q-A，尚未通過任何閘門 |
| 負面結果怎麼用 | 全部可以吸收：C、R1、H-DIL、融合、E-LAYER、E-HYB、H4／H5 組成「範圍外改動」與失敗分析章 | 只能當動機 |
| 新穎性風險 | 中到高：組件都有先例。貢獻只能是「在 rendered-TS ViT 的 memory 中引入 exclusion zone／all-pairs 的範圍內確認＋部件分解＋失敗邊界」 | 依 Q-A 的結果而定；查新未完成 |
| 需要的新實驗 | 不需要也能寫；Q-B 可補強邊界章（CPU） | 需要 GPU 重新 encode；沒有未讀 family 可以確認 |
| 主要風險 | 口試質疑「只是把 median 換成 kNN」；外部效度只到 UCR family 內 | 新機制若在 oracle 或真實資料上被推翻，就沒有主結果 |

**我的建議：以 A 為主線**（與 `THESIS_OUTLINE_AND_POSITIONING.md` 的敘事 A 一致，加入 paper-11 一章）。Q-B 作為可選的 CPU 補強。只有在 Owner 明確想走 B 時才啟動 Q-A，而且要先過 G-A0。理由：
- (1) 現有唯一封存的正向結果屬於 A；
- (2) B 沒有未讀資料可以確認；
- (3) 這符合專案原則：改進近期論文的一個核心機制，不要求打敗 SOTA。

## 7. 本文件不做的事

- 不授權 Q-A、Q-B 或任何閘門；不開新 GPU 任務；不讀標籤；不新增 encode。
- 不計算 LM／LP／MP；不再調 C、k、白化或融合權重。
- PR #70 維持 Draft，保留 sealed scripts 與一次執行的紀錄。
- 正式實驗 Issue 等 Owner 決定主線後才發。

## 附錄 A：數字來源

| 內容 | 檔案（@`0b052e0`） |
|---|---|
| C 主結果、比較鏈、各組 | `research/vlm4ts_o1_temporal_scale/i65_point_bottleneck/PAPER11_C_RESULT.md` §1–§3；勘誤 E1–E4 |
| MA R0–R5、各組、機制解讀 | `research/vlm4ts_o1_temporal_scale/paper11_ma_p0/PAPER11_MA_P0_RESULT.md` §1–§4；勘誤 E1–E7 |
| Scale SP／SL／SM、H-DIL、事後檢查 | `research/vlm4ts_o1_temporal_scale/paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT.md` §0–§5；勘誤 1 |
| `RECOMPUTED` 描述表 | `research/paper/appendix/paper11_three_tracks_descriptive.csv`（由 `p11sc_per_series_arm.csv` 重算；不含 TimesFM 等部分覆蓋的臂） |
| 封存確認（UCR、A4） | `research/paper/EVIDENCE_MAP.md` 第 1、5、6 列 |
| 讀出 oracle 上限、R5 寬畫布、M-G1、RO-1 | `i65_point_bottleneck/I65_DIAGNOSIS.md` §0；`VIT4TS_REDESIGN_PROPOSAL.md` R5；`MG1_REVIEW_AND_DECISION.md`；`ro1_gate0/GATE0_RESULT.md` |
| RAW_APk3_ovl 定義、TELCO 數字 | `research/ppm-patch-phase-memory` @`2cfeeb6`：`ppm/telco/telco_confirm.py`、`PPM_TELCO_RESULT.md` |
