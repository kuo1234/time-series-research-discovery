# ViT4TS／VLM4TS 視覺式異常偵測 — 目前優先研究主線

> **主線定位（2026-10-27）：CURRENT PRIMARY RESEARCH / ACTIVE**。目前此路線是整個 Repository 的優先研究對象，並非定稿的論文題目；技術問題包含 temporal scale、normal-reference reliability、rendering/patch geometry、score-to-alarm stability，及有條件的 native image AD 轉移。先前整合進 `main` 的各 PR 均已 Merge，研究會在新分支繼續。本目錄涵蓋 [Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20) 的 O1 主線（Phase R、G1、G2、S1/S2、H3/H4/H5）及獨立的 [GX Issue #35](https://github.com/kuo1234/time-series-research-discovery/issues/35)／[PR #36](https://github.com/kuo1234/time-series-research-discovery/pull/36)。**某個已執行 Pilot 的 STOP／REFRAME 是該特定方法及資料條件的結論，不代表此研究領域、研究問題或下一個方法假說已結束。** 過去各實驗的原始報告、來源 SHA、授權邊界和負結果一律保留，不追認成正結果。
>
> **已完成實驗的證據**：Phase R 重現 paper-era ViT4TS；G1 在 A3 短窗排序改善但 NAB Art/AdEx 退步；G2/H4/H5 探索記憶成本、局部覆蓋、重查與決策，**H5 特定 8+2 Pilot 為 `H5_NO_INCREMENT`（prelabel）**。GX P2 使用 **198 真實 ViT image forwards／144 Query–M12 評分配對／288 Source–Adapter parity calls**，在三個 exploratory series 上觀察 rendering × reference 的分數／排序敏感性；**PAD/PAD 可降低與 FULL/FULL 的 score-scale 差異，不能保證 ranking，也尚未證明 AP/F1 改善**。
>
> **目前開放研究方向**：Query／normal-reference 幾何一致性以外的可靠度機制、不同 Patch/ROI 對應與位置敏感性、異常分數 vs 實際檢出品質、以及向 **原生工業 Image Anomaly Detection** 的可否證遷移（PatchCore／WinCLIP／AnomalyDINO 等強基線）。**允許新設計甚至換 Backbone，但不得把舊 GX 描述性結果當成新方法的性能證明**；應由新假說與同成本 baseline、未使用資料決定。
>
> **MM memory-matching study（2026-10-31～11-02，[PR #50](https://github.com/kuo1234/time-series-research-discovery/pull/50) 以封存紀錄合併）：** [mm/README.md](mm/README.md)。MM-1 合成、MM-2 已讀真實資料、MM-R 核對、MM-D 與 RX_far 隨機排除對照。在已讀 NAB 上，排除時間重疊窗口的 window-kNN（OEWK）是 Stage 1 memory matching 觀察到的主要增益機制。這是探索性結果，不是 confirm，效果依 family 而異，也未證明新穎性。Reviewer 判定為 `MM3_CONFIRM_BLOCKED_PENDING_DATA_CONTRACT`。
>
> **主線入口／外部複審**：[O1_TECHNICAL_REVIEW_2026-10-26.md](O1_TECHNICAL_REVIEW_2026-10-26.md)（已更新至2026-10-27，含 GX 固定 SHA 和 Image AD 對應）；[GX 3×3 result@ae516ff](https://github.com/kuo1234/time-series-research-discovery/blob/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_MATCHED_MEMORY_SUMMARY.md)；[Issue #20 研究追蹤](https://github.com/kuo1234/time-series-research-discovery/issues/20)。下方 2026-10-24/25 狀態段落僅代表**當時的實驗快照**，不能用來判斷目前是否仍需授權當時已完成的執行。

---

## 既有研究與審查歷程（歷史原文保留以供稽核）

# VLM4TS 可優化點審查：避開 MLLM4TS 重疊的單一機制候選

> **2026-10-25 H4 第二次 CPU pilot（最新）**：依 owner 新授權，封存 `9212fc9` 在 kuo 完成五條 A3（13.33s、零新編碼）。主 fine-U AP 的 MEAN−OWNER=+0.055355（4/5 正、去 TS5 +0.066416），但方法 alert screen FAIL，P5 比 S10 少觀測10/48事件。判定為機制訊號／低新穎性，不能稱 O1 方法成功。見 [完整結果](h4/H4_CPU_ATTEMPT2_RESULT.md)。兩次 claim 與首次失敗證據皆保留；NAB/A4/confirm NOT_ASSESSED。

> **2026-10-25 H4 第一次 CPU pilot（歷史）**：一次已授權執行以 `H4_TECH_BLOCKED` 結束；五條 cache／幾何檢查完成，首條無標籤 scoring 後摘要缺欄位而退出。labels_read=0、new_encodes=0，所有品質結論 NOT_ASSESSED；永久 claim 與完整失敗證據保留，見 [H4_CPU_RESULT.md](h4/H4_CPU_RESULT.md)。後續已依 owner 指示修正摘要 metadata 來源並新增回歸測試，見 [H4_CPU_REPAIR.md](h4/H4_CPU_REPAIR.md)；永久 claim 未解除、未重跑。

> **2026-10-25 H4 CPU protocol（準備階段歷史）**：[正式設計複審 6398225174](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6398225174) 只允許準備／封存，不授權執行。新增 [H4_CPU_PROTOCOL.md](h4/H4_CPU_PROTOCOL.md)、guarded harness 與 no-label algebraic fixtures；A 的 fine-only common-U AP 是關鍵無校準機制檢查，B 以 coverage/selection tradeoff 為主、identity quality 僅描述。本次沒有連線 kuo、讀私有資料或執行真實 scoring；等待 protocol review 與 owner 授權，之後才可一次執行，結果另 commit。

> **2026-10-25 H3 驗收／H4 設計（前階段）**：[Reviewer 6398013547](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6398013547) 接受 `9351c07` 的具體 1% empirical-null STOP，O1 繼續。新增 [H4_PROPOSAL.md](h4/H4_PROPOSAL.md)：同預算多視角／重疊定位的靜態設計，當時 `H4_MECHANISM_DESIGN_RESEARCHABLE / H4_LOW_NOVELTY`、待審查；後續審查見上方。此次沒有 CPU quality scoring、forward 或新資料存取；任何未來 pilot 須先另 push 獨立協定 commit，再另案授權執行。以下既有方法 STOP 與負結果保留。

> **2026-10-25 H3／H-Y1 設計調查**：[獨立設計筆記](h3/O1_H3_DESIGN_NOTE.md)。kuo 上既存 artifact／窗口幾何盤點已完成（零新分數、零 forward）；目前 m12／≤2× 的逐序列窗口經驗尾校準版本為 `H3_DESIGN_STOP`，selection-matched null 尚未成立。此判定不否定所有 H3／interval 方法，也不撤銷下方歷史結果；沒有執行品質 pilot。

> **現況（2026-10-25，本段優先於下方所有狀態敘述）**：
> - **Phase R** `R_REPRODUCED` 只重現論文時期 0be0fc5 的 **w240 基準**（9/9 格）；附錄 w28 的 0.906 **未重現**（G1 pooled 為 0.663），原因見 [O1_REAUDIT_FINDINGS.md](O1_REAUDIT_FINDINGS.md) §A。
> - **G1**：confirm `G1_CONFIRM_PASS`（同設定下 w28 vs w240 的 raw AUPRC）；NAB guardrail `G1N_GUARDRAIL_FAIL`。
> - **G2**：D0 `G2_D0_REFRAME`；P0 `P0_APPROX_VIABLE`；P1 `P1C_GATE_FAIL`；FC `FC_PILOT_STOP`。這個方法分支已停止。
> - **反向稽核**（CPU-only）：[O1_REAUDIT_FINDINGS.md](O1_REAUDIT_FINDINGS.md)。
> - 除了已授權且完成的 G2-P0／G2-FC，其他 GPU 執行均未授權。PR #21 維持 Draft，#20 不關閉。
>
> 以下為 2026-10-24 的歷史狀態，已過時，保留作紀錄：
>
> **狀態：Phase R = `R_REPRODUCED`（2026-10-24，[結果](results/phase_r/PHASE_R_RESULT.md)）。** 論文時期 ViT4TS 在 Yahoo A3／Art／AdEx 上 9/9 格與論文吻合到 3 位小數；E1b 的計數膨脹預測在真實預測上逐格兌現。G1、G2 仍未授權。G1 座標 parity 預檢已完成：B PASS，A 的 FAIL 屬基準設定本身的邊界性質（影響 0 個標籤點），C 改列 exploratory。A/B pilot 已執行：`G1P_PROCEED_REQUEST`，Reviewer 驗收通過但只限篩選（[結果](g1/results_pilot/G1_PILOT_RESULT.md)）。**G1 confirm = `G1_CONFIRM_PASS`**：80 條 A3 確認集上 ΔM1 為 +0.245，95% CI [0.223, 0.266]（[結果](g1/results_confirm/G1_CONFIRM_RESULT.md)）。這只表示 w28 整體設定在排序指標上勝出，不歸因於單一因素；成本約 9.48 倍。Reviewer 已驗收（6385145648）。**NAB 描述性 guardrail = `G1N_GUARDRAIL_FAIL`**：Art 的 ΔM1 為 −0.098（0/6 為正），AdEx 為 −0.163（1/5 為正）。不得宣稱固定短窗普遍適用。另外，Art 的 repo F1-max 看似提高（0.545 → 0.667），Orion 的計數卻不變，代表計數膨脹掩蓋了傷害（[結果](g1/results_nab/G1_NAB_RESULT.md)）。**G2-D0（純 CPU）= `G2_D0_REFRAME`**，Reviewer 驗收為 REFRAME_ACCEPTED（[G2_D0_FEASIBILITY.md](g2/G2_D0_FEASIBILITY.md)）。G2-P0 memory fidelity 診斷協定（5 條序列，1,185 次編碼）已封存，等待 owner 授權（[G2_P0_MEMORY_FIDELITY_PROTOCOL.md](g2/G2_P0_MEMORY_FIDELITY_PROTOCOL.md)）。 以下為 v3 時的狀態說明：**Phase 0 v3（`PHASE0_DESIGN_ONLY`）**，對應 [Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20)。v1 經 Reviewer 判為 `O1_DESIGN_RESEARCHABLE_CONDITIONAL` / `PHASE0_REVISION_REQUIRED`（[2026-10-24 留言](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6380317600)）；v2 逐項回應後，Reviewer 複審（[留言](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6382177247)）要求再修 1 個 P0 與 1 個 P1，並同步文件；本版（v3）完成這些修補，待確認。本目錄沒有任何模型執行結果，也**不授權** Phase R/G1/G2、CLIP forward、下載或訓練；#9、#13/#14、#16 的既有 STOP 不變。
>
> **刻意未提交**：論文全文抽取文字與 PDF（著作權）、Orion 原始 `datasets.csv`/`anomalies.csv`（含 Yahoo Webscope 標籤，只提交彙總統計）、上游 VLM4TS 程式碼副本（repo 無 LICENSE 檔）、Orion 程式碼副本。
>
> **可重跑的 CPU 檢查（皆無模型、無資料下載）**：
> - E1 評估器 toy：`python evidence/e1_evaluator_toys.py <VLM4TS@8ab8c16 checkout> <Orion@10b76ac checkout> evidence/e1_toy_table.csv`。預測區間由連續布林遮罩產生，Stage 1 可以產生；腳本內含 self-check。
> - E1b 已發表表格一致性：`python evidence/e1_published_consistency.py evidence`，只讀本資料夾的 CSV。
> - 標籤層級診斷：`python evidence/vlm4ts_label_diagnostics.py <含 Orion datasets.csv 與 anomalies.csv 的目錄>`（這兩個檔需自行從 Orion S3 取得）。

## 修訂紀錄（回應 Reviewer 2026-10-24：v2 第一輪、v3 複審）

| # | Reviewer 意見 | v2 處理 | 檔案 |
|---|---|---|---|
| P0-1 | E1 toy 的碎片彼此重疊，Stage 1 產生不了；不能外推到 A3/A4 | 撤回 v1 toy，改用連續遮罩產生的合法預測（T1–T9），重疊情境另列 S1（Stage 2 類）。結果：單點事件不會重複計數（T6）；長事件被不重疊碎片覆蓋才會（T8/T9）。「碎片化解釋 A3/A4 高分」降為 UNVERIFIED。另新增 E1b：在已發表的 P/R 上做整數一致性檢驗 | [e1_evaluator_toys.py](evidence/e1_evaluator_toys.py)、[e1_toy_table.csv](evidence/e1_toy_table.csv)、[e1_published_consistency.py](evidence/e1_published_consistency.py) |
| P0-2 | Orion 端點判定誤用底層 API | 改用公開入口 `contextual_f1_score(weighted=False/True)`（會先 `_pad()`）；`[5,5]` 對 `[5,8]` 兩邊都算命中，v1 的「端點相接漏判」撤回，原文以刪除線保留於審計檔 | [vlm4ts_mechanism_audit.md](vlm4ts_mechanism_audit.md) §2.5、§4.1 |
| P0-3 | 窗口與影像尺寸不能混用 | Phase R 只凍結 `0be0fc5`（240 點／240 px／ViT-B-16-plus-240 + `laion400m_e31`）；G1 在同一設定下只改窗口（240 對 28），另加 28 點不拉伸的診斷臂；論文文字的 224 設定不混入 | [PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md)、[phase_r_config.json](phase_r_config.json)、[G1_CONTROLLED_MATRIX.md](G1_CONTROLLED_MATRIX.md) |
| P0-4 | 「28 較好」≠ 解析度是原因 | G1 主指標改為 point-level AUPRC（raw 與 EWMA 分數分開）、VUS-PR 次要、固定 α F1（兩種計數）；記錄窗口數、每窗事件密度、memory 組成與分數分布 | [G1_CONTROLLED_MATRIX.md](G1_CONTROLLED_MATRIX.md) §2–3 |
| P1-5 | 新穎性只能「有待驗證」 | 全文改為「有待驗證」；補查 label-free 選窗與預算式 coarse-to-fine 先例 | 本檔 §5、[o1_prior_art_window_scale.md](o1_prior_art_window_scale.md) |
| P1-6 | (a)/(b) 成本不同 | G2 前只凍結一種方案並寫明選擇準則的取得成本；若 (b) 必須先跑完所有尺度，不得宣稱效率；對照加入固定 240、固定 28、ACF、相同預算策略；oracle 只作上界 | [G1_CONTROLLED_MATRIX.md](G1_CONTROLLED_MATRIX.md) §7 |
| P1-7 | 資料集組成與洩漏 | 每資料集 macro 與 event-weighted 同報；序列層級配對 bootstrap；非 A3/A4 列為 guardrail；所有選擇不讀 test labels | 同上 §4–5 |
| P1-8 | 閘門要精確 | `R_REPRODUCED` 改為三個資料集各自 \|ΔF1-max\| ≤ 0.05（主要評估器、pooled、α∈{0.1,0.01,0.001}、參照 Table 1/13–15）；ACF 等效邊界 0.02；成本以影像編碼數為主；all-pairs memory 改列「可行性待證」，不擋 Phase R；授權前提列明 | [PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md) §5–7 |
| v3-P0 | Phase R 的 markersize 與上游 CLI 不符 | 改為 CLI 實際值 **0.1**（`preprocess.py __main__` 覆寫函式預設 2），並列出 CLI 實際值與函式預設的對照表。另發現並預先登記 4 個入口程式缺陷與中性修補（B1：`--n_shot` 讓子程序無聲失敗；B2：`semi_supervised`；B3：相對路徑；B4：缺 metadata 檔），新增「無分數檔即判 blocked」防護 | [PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md) §2.1–2.2、[phase_r_config.json](phase_r_config.json) |
| v3-P1 | E1b 自稱列舉「所有」解，實際只搜 ±3 | 改為由四捨五入區間推出的完整整數邊界，FP 以封閉式計數，加 R≈1 回歸測試與暴力法交叉核對；重產兩份 CSV。6/66 格解數修正，判定與上界不變 | [e1_published_consistency.py](evidence/e1_published_consistency.py) |
| v3-docs | Issue #20 本文與 PR #21 描述仍含 v1 舊結論 | 兩者開頭加上 v2/v3 更新摘要，過時內容以刪除線標記，並指向凍結的 Phase R 協定；原始紀錄保留 | Issue #20、PR #21 |
| A1（Phase R 執行前封存） | Reviewer 最終判定 [6382455359](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6382455359)：`O1_DESIGN_RESEARCHABLE`；Phase R 前須確認 Yahoo 權利、更正 B3＋no-forward preflight、封存單一設定 | Amendment 1：backend 改為 kuo GB10（CUDA float32，套件鎖 2025-11-08 版本）；B3 改為三個入口各自從模組目錄啟動；新增中性修補 B6（`_agg_allshot.npy` 檔名不符，又一個無聲失敗）；preflight 腳本；Yahoo A3 改用官方 HF release（commit `02e7302`），不用 Orion bucket 的 Yahoo；執行腳本一併封存。演算法、評估器、閘門不變 | [PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md) §9、[phase_r_config.json](phase_r_config.json)、[phase_r/](phase_r/) |
| A2（gate run 前封存） | 第一次 no-forward preflight 只有版本比對失敗（torch wheel 的 metadata 沒有 `+cu130`） | preflight 改用執行期 `__version__` 比對；記錄 checkpoint 的實際來源與 SHA-256、資料計數 PASS、Yahoo 檔案的 blob SHA-1 核對結果 | [PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md) §10 |

## 主張狀態表

| 主張 | 狀態 | 依據 |
|---|---|---|
| Phase R：0be0fc5 ViT4TS 可精確重現（A3 0.614、Art 0.545、AdEx 0.615） | **CONFIRMED** | [PHASE_R_RESULT.md](results/phase_r/PHASE_R_RESULT.md)；9/9 格 \|Δ\| ≤ 0.0005 |
| E1 在真實預測上膨脹 Art／AdEx 的 F1（−0.101／−0.032），A3 不受影響 | **CONFIRMED（3 個資料集）** | [e1b_prediction_vs_observed.csv](results/phase_r/e1b_prediction_vs_observed.csv)；其他資料集仍為條件式推論 |
| repo 評估器對每個（預測，重疊真值）配對計一次 TP | **CONFIRMED** | 程式碼（HEAD `evaluate.py`、`0be0fc5 evaluation_utils.py`） |
| Stage 1 預測互不重疊時，單點真值不會被重複計數 | **CONFIRMED** | toy T6（合法預測） |
| 長真值被不重疊碎片覆蓋時，repo F1 高於 Orion unweighted | **CONFIRMED**（toy） | T8/T9：0.857 vs 0.667 |
| 已發表 ViT4TS 16/33、VLM4TS 15/33 格不可能出自每真值一次的計數 | **CONFIRMED（條件式）** | E1b v3 窮舉代數整數解；前提為 pooled、3 位小數、事件數同 Orion、轉錄正確 |
| Phase R 繪圖 markersize = 0.1（CLI 實際值） | **CONFIRMED** | `0be0fc5 preprocess.py __main__` |
| 論文時期入口程式照文件寫法執行會失敗（B1–B4） | **CONFIRMED（靜態閱讀程式碼）** | `0be0fc5 vision_inference.py`、`vision_inference_subproc.py`；尚未實際執行 |
| ViT4TS 已發表 F1-max 在 NAB/NASA 高估至少 0.028–0.102 | **HYPOTHESIS（上界推論）** | E1b 上界；需 Phase R 的實際預測核對 |
| baselines 與 ViT4TS/VLM4TS 用同一評估器 | **UNVERIFIED** | 論文稱 baselines 經 Orion pipeline |
| 端點相接時 Orion 算漏判 | **撤回** | 公開入口會先 `_pad()` |
| window 28 在 A3/A4 大幅提升 F1-max | **CONFIRMED（論文報告值，oracle 選窗）** | 論文附錄 |
| 提升的原因是時間解析度 | **HYPOTHESIS** | 需 G1（含 G1-C 診斷臂）分離 |
| 小窗碎片化解釋 A3/A4 的提升 | **UNVERIFIED（降級）** | 單點事件不重複計數，T6 |
| training-free 的 ViT4TS 時間多尺度尚無人做 | **有待驗證** | 引用覆蓋為 provisional；見 §5 |
| memory 被異常污染是主要問題 | **否定（標籤層級，PROVISIONAL）** | 每位置污染率 2–12% |

查核日：2026-10-24。範圍：論文（arXiv 2506.06836 v2 含附錄）、官方程式（ZLHe0/VLM4TS `8ab8c16`，main 未前進；另比對論文時期 `0be0fc5`）、MLLM4TS（arXiv 2510.07513 v1）、42 筆已核對的近期文獻。**沒有執行任何模型推論、GPU、VLM API 或訓練**；所有效能數字皆取自論文表格，或是用 Orion 標籤檔做的標籤層級計算。

## 0. 結論

1. **過去四次失敗的共通點**：#9 G0、dual-stage、#13 P2、#16 A 都是把 VLM4TS 改成「多通道／關係」。這是原方法沒有的新任務，正好落在 MLLM4TS（訓練式、多通道 composite、patch↔時間欄對齊）、VETime、CATCH 已佔據的空間。#16 A1 的「14 欄平均描述子」在機制上就是 MLLM4TS §3.2 的 temporal-aware alignment（欄向 average pooling + 內插）的凍結版。
2. **MLLM4TS 沒有覆蓋的空間**明確存在：training-free/zero-shot AD、reference-memory patch matching、VLM 驗證階段、閾值、單變量 benchmark、串流。所以**安全區＝ViT4TS 內部機制 × 原論文 11 個單變量 benchmark × 維持 training-free**。
3. **最有證據的單一缺陷是 A2「固定時間尺度」**（推薦主線 O1）。論文自己的附錄顯示：只把 window 224 改成 28，A3 的 ViT4TS F1-max 就從 0.614 升到 0.906，A4 從 0.565 升到 0.844。A3+A4 佔全部 2,349 個事件中的 1,774 個（75.5%）。Stage 2 的 VLM 在 A3/A4 所有 α 下都比 Stage 1 更差（A3 α=0.1：0.614→0.497）。也就是說，兩個階段都沒有解決論文自己提出的 resolution–context dilemma。
4. **任何改良都要先處理評估協議問題**：
   - repo 的 TP 規則在「長事件被多段不重疊碎片覆蓋」時會灌高 F1（合法 toy：0.857 vs Orion 0.667）；單點事件不受影響（v2 更正）。已發表 P/R 有 16/33 格（ViT4TS）不可能出自每真值一次的計數，集中在 NAB/NASA（E1b）；
   - F1-max 是對 α 取 oracle；
   - HEAD 預設設定（openai 權重、window 240 配 224 px、算術平均融合）與論文不同。

   第一個切片必須是「論文時期 `0be0fc5` 設定的 ViT4TS 重現 + 兩種計數」，見 [PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md)。

## 1. 與 MLLM4TS 的重疊邊界

依 MLLM4TS 審讀（[mllm4ts_read_notes.md](mllm4ts_read_notes.md)、[mllm4ts_axis_coverage.csv](evidence/mllm4ts_axis_coverage.csv)）：

- **MLLM4TS 是什麼**：每通道畫成彩色 strip，再垂直疊成 composite image；凍結 CLIP-ViT-L/14 取 patch tokens，接一層線性投影；§3.2 把同一水平索引的 patch 做欄向池化並內插到數值 token 長度；與 RevIN 數值 embedding 做 early fusion 後進 GPT-2（只調 pos-emb/LN）；AD 用重建 MSE。**每個資料集都要 fine-tune**，只評 TSB-AD-M（VUS-PR 0.349 vs TS-only 0.296）。zero/few-shot 只做 forecasting。
- **已被 MLLM4TS 做掉（不要再提）**：多通道 composite 彩色圖 + frozen CLIP；frozen CLIP + 可學習投影 + 數值分支融合的重建式 AD；視覺 patch↔時間欄對齊；「加影像輸入能提升多變量 AD」這個一般命題。
- **MLLM4TS 完全沒做（A3、A4、A6、A7、A9、training-free、univariate 皆 NOT_COVERED）**：reference memory / patch matching、VLM 驗證、閾值與 interval extraction、串流、training-free AD、單變量 benchmark。v1 也沒有引用或比較 VLM4TS。
- **限制**：MLLM4TS 官方程式碼 NOT_FOUND；TMLR 終稿（OpenReview）被 browser challenge 擋住，只讀了 arXiv v1。

其他直接競品（[vlm4ts_landscape_notes.md](vlm4ts_landscape_notes.md)）：
- **VETime**（arXiv 2602.16681，NeurIPS 2026）：訓練式；以 ACF 決定 folding 週期，在自己的重跑中以 Aff-F1 勝過 VLM4TS，且約快 100 倍。指標與 F1-max 不可直接比較。
- **Ericsson 2608.07427**：唯一擴充 VLM4TS 流程的第三方工作，方向是多通道。
- **VisAnomReasoner、AnomSeer**：以 SFT/RL 訓練小型 VLM，取代 Stage 2。
- 沒有找到作者本人的後續作，也沒有 ViT4TS++ 類工作。

| 軸 | 飽和度（vision-TSAD 內） | 與 MLLM4TS |
|---|---|---|
| A1 渲染/正規化 | HIGH | PARTIAL |
| A2 時間尺度 | MEDIUM（vision-TSAD 內未找到 training-free 的時間多尺度；新穎性**有待驗證**，見 §5） | NOT_COVERED |
| A3 reference memory | MEDIUM（無人修改 ViT4TS memory；影像 AD 很飽和） | NOT_COVERED |
| A4 patch matching | MEDIUM | NOT_COVERED |
| A5 聚合/對齊 | MEDIUM（只在訓練式架構出現） | PARTIAL |
| A6 閾值 | vision 內 LOW、一般 TSAD HIGH | NOT_COVERED |
| A7 Stage-2 VLM | HIGH | NOT_COVERED |
| A8 成本 | MEDIUM | PARTIAL |
| A9 串流 | LOW | NOT_COVERED |
| A10 多通道 | HIGH | COVERED |
| A11 骨幹 | MEDIUM | PARTIAL |

## 2. 先處理：評估協議與重現性（不是貢獻，但不處理任何結果都不可信）

完整清單見 [vlm4ts_mechanism_audit.md](vlm4ts_mechanism_audit.md)（D1–D17）。

- **E1 TP 計數（v2 更正）**：`evaluate.py`（論文時期 `0be0fc5 evaluation_utils.window_wise_metrics` 相同）對每個偵測區間累加它重疊到的真實區間數；Orion unweighted contextual F1 則每個真實區間只計一次。以 Stage 1 可以產生的預測（連續遮罩、互不重疊）比較 VLM4TS 評估器與 Orion 公開入口（[e1_toy_table.csv](evidence/e1_toy_table.csv)）：

  | toy | repo F1 | Orion unweighted | Orion weighted |
  |---|---:|---:|---:|
  | T2 點真值 [5,5]、預測 [5,8]（端點） | 1.000 | 1.000 | 0.400 |
  | T6 類 A3：3 點真值，2 中 + 1 誤報 | 0.667 | 0.667 | 0.333 |
  | T8 長真值 3 段不重疊碎片 + 1 漏掉的點真值 | 0.857 | 0.667 | 0.581 |
  | T9 長真值 3 段不重疊碎片 + 1 誤報 | 0.857 | 0.667 | 0.545 |
  | S1 重疊預測（只可能出現在 Stage 2 類輸出） | 0.857 | 0.667 | 0.286 |

  結論：單點事件（A3/A4）不受 E1 影響，「小窗碎片化解釋 A3/A4」降為 UNVERIFIED。E1 的風險在長事件資料集。
- **E1b 已發表表格一致性（v2 新增，v3 改為窮舉）**：對論文 Tables 7–9 每一格的 3 位小數 P/R，從四捨五入區間（±0.0005）推出 TP 與 FP 的完整整數邊界，窮舉所有符合比率方程的代數整數解 (TP, 命中真值數 h, FP)。這些解沒有加入區間幾何限制，不保證每一組都能由實際偵測實現；但「沒有 TP = h 的解」與「每真值 F1 上界」兩個結論對任何幾何都成立。v2 只在 c±3 附近搜尋，不是窮舉，有 6/66 格的解數偏低（如 ViT4TS MSL α=0.1：1,905 → 20,305）。改為窮舉後，所有一致性判定與上界數值都沒有改變。若沒有任何一組 TP = h，該格就不可能出自每真值一次的計數。結果（[逐格](evidence/e1_published_pr_integer_consistency.csv)、[F1-max 上界](evidence/e1_published_f1max_per_truth_bound.csv)）：
  - ViT4TS 16/33 格、VLM4TS 15/33 格不一致，集中在 MSL、SMAP、Tweets、AWS、Art；Yahoo A2–A4 全部一致；
  - 改用每真值一次計數時，ViT4TS F1-max 的上界比已發表值低：Art ≥ 0.102、Tweets ≥ 0.060、SMAP ≥ 0.042、MSL/AdEx/Traf ≥ 0.032、AWS ≥ 0.028；
  - VLM4TS 的缺口：SMAP ≥ 0.051、Tweets ≥ 0.041、AWS ≥ 0.026、MSL ≥ 0.016，其餘為 0；
  - VLM4TS Art α=0.01（P 0.546、R 0.857）找不到任何整數解，可能是印刷或轉錄問題，待查。

  前提是發表值為 pooled、3 位小數、事件數等於 Orion 標籤、轉錄正確。baselines 是否用同一評估器 UNVERIFIED；若 baselines 用的是 Orion 計數，NAB/NASA 上的比較就不在同一把尺上。這只是條件式推論，要由 Phase R 的實際預測核對。
- **E2 F1-max**：論文 Table 1 是「每資料集 pooled F1 對 α∈{0.1,0.01,0.001} 取 max」（審計以 132 格核對，0 格不符）；HEAD 的 `aggregate_results.py` 則是「每條序列各自對 α 取 max 再平均」。兩者都用了 test labels 選 α，per-dataset oracle 比最佳單一 α 高約 +0.05。VLM4TS 的 F1-max 是 3 次獨立 GPT-4o 呼叫中的最大值。
- **E3 設定不一致**：
  - 論文寫 ViT-B/16 + LAION-400M、224 窗。
  - HEAD 用 `pretrained='openai'`，runner 卻用 `window_size=240`、影像 224，所以 1 點 ≠ 1 像素欄。
  - 論文時期用 ViT-B-16-plus-240 + laion400m_e31。
  - 尺度融合：論文寫 harmonic，程式碼是算術平均 /3。
  - 列聚合：論文寫 quantile，程式碼是 top-25% 平均。
  - 沒有套用 CLIP mean/std 正規化。
  - 論文說信心=1 的區間會丟棄，程式碼沒實作。
  - `run_experiments.sh` 漏掉 Yahoo A1–A4。
  - README 稱 MIT，但 repo 沒有 LICENSE 檔。
- **重現狀態：PARTIAL**。Stage 1 是 deterministic，CPU 可跑，但要手動還原論文時期設定。Stage 2 無法逐位元重現（付費 GPT-4o、無 temperature/seed）。

## 3. 候選優化點總表

| ID | 軸 | 原任務中的缺陷（證據） | 單一開關 | MLLM4TS 重疊 | 其他先例風險 | 判定 |
|---|---|---|---|---|---|---|
| **O1** | A2 時間尺度 | 固定 224/240 點窗；「multi-scale」只是空間 2×2/3×3 池化。A3/A4 有 99.6%/99.8% 是單點事件；window 28 使 F1-max 0.614→0.906、0.565→0.844（附錄，oracle 選窗）；兩階段在 A3/A4 都輸 AER（0.497 vs 0.711、0.474 vs 0.614）| 固定窗 → label-free 時間尺度機制（多尺度融合，或每序列自選尺度）| 無（A2 NOT_COVERED）| 中：多解析度 TSAD、ACF 週期定窗（TSB-AD、VETime 屬訓練式）| **推薦主線** |
| O2 | A3 memory | 逐維 median 把所有窗壓成單一原型（每尺度 N 個合成 token），抹平多模態正常；論文 Table 5 的 all-pairs 相對 default 9 格平均 +0.040（8/9 上升），但 all-pairs 程式碼未釋出。**「異常污染 memory」假說被標籤計算否定**（每位置污染率約 2–12%，遠低於 median 的 50% breakdown；PROVISIONAL）| median → 同記憶預算的多原型（medoid/coreset）| 無 | **高**：PatchCore coreset、MuSc（ICLR 2024，test-set mutual scoring）、AnomalyDINO、ReMem（CVPR 2026 open access，抗污染動態 memory）| 條件備選；容易被視為拼接現成模組 |
| O3 | A7 Stage 2 | 整條序列單圖（1200×342 px），A3/A4 單點事件在圖上只約 0.7 px（PROVISIONAL）；33 格中 9 格 VLM4TS < ViT4TS（A3/A4 全部 6 格）；方法段說「每個候選以更大時間尺度重繪」，但程式碼只畫整條序列 | 每個候選加一張局部放大圖 | 無 | 中高：TAMA、visual zoom；訓練式 VLM 已很擁擠 | 與 O1 同根因；需付費 VLM，放第二階段 |
| O4 | A6 閾值 | μ+zσ 名目 α；最佳 α 跨資料集分散；oracle α 增益約 +0.05 | median/MAD（既有旗標）或 label-free 操作點 | 無 | 高（SPOT/EVT/conformal），審稿人視為後處理 | 只作為所有候選的評估配套 |
| O5 | A5 聚合 | 論文與程式碼不一致（harmonic/算術、quantile/top-mean）| 改成論文宣稱的版本 | 部分 | 低，但等同調參 | 重現性註記，不作題目 |
| O6 | A9 串流 | 全序列 detrend/min-max、全窗 memory、全序列 Gaussian 閾值都是離線 transductive | prefix memory + 因果閾值 | 無 | LOW | 原 benchmark 是離線任務，缺陷不在原任務，且需要多個開關；不推薦當主線 |
| O7 | A11 骨幹/層 | 取最後一層 token（論文寫 penultimate）、無 CLIP 正規化 | 換 DINOv2/SigLIP、改層 | 部分 | 換模組 | 不推薦（審稿人規則） |
| O8 | A8 成本 | memory pass 以 batch=1 再編碼一次 | 快取 embedding | 部分 | — | 純工程 |
| O9 | A10 多通道 | — | — | **COVERED** | HIGH | 停止（四次 STOP + MLLM4TS/VETime/Ericsson）|

逐點證據與 CPU 可否證檢查見 [vlm4ts_optimization_points.csv](evidence/vlm4ts_optimization_points.csv)；42 筆文獻見 [vlm4ts_landscape.csv](evidence/vlm4ts_landscape.csv)。

## 4. 推薦主線 O1：ViT4TS 的時間尺度覆蓋

**問題（先於技術）**：VLM4TS 的核心主張是用兩階段解決 resolution–context dilemma：Stage 1 用小窗看細節，Stage 2 用全序列圖看脈絡。但 Stage 1 的時間解析度固定為 1 點/像素欄、224 點窗（論文文字；論文時期程式碼為 240 點／240 px）；Stage 2 又把整條序列壓進約 1,200 px。對密集的單點異常（A3/A4，佔 75.5% 事件），兩階段都在錯誤的時間尺度上看：224 窗內常含多個事件（240 窗含 ≥2 事件的比例約 A3 39%、A4 34%，window 28 時約 1%；PROVISIONAL），Stage 2 則幾乎看不到這些事件。這個缺陷存在於**原論文、原 benchmark**，有作者自己的 oracle 證據，而且 MLLM4TS 與 VETime 都沒有在 training-free 框架內處理它。

**候選機制（G2 才需要；在 G1 有訊號前不凍結、不申請）**：
- (a) **時間尺度金字塔融合**：在 `0be0fc5` 設定下，同一序列以數個點數（例如 {240, 120, 60, 28}）映射到同一張 240 px 影像；每個尺度沿用原本的 cross-patch memory 評分，再以不讀標籤的固定規則融合到同一時間軸。
- (b) **每序列 label-free 選尺度**：用不讀標籤的準則只選一個尺度。若準則必須先跑完所有尺度才能計算，就不能宣稱效率優勢。

G2 前只能凍結其中一種，並寫清楚選擇準則的取得成本與失效模式。Reviewer 的方法層級建議是「固定推論預算下的 label-free 解析度配置」，這只列為 G1 成立後的候選，不視為 O1 已成立。

**必須比較的對照（G2）**：
- 固定 240（`0be0fc5` default）；
- 固定 28；
- **label-free 選窗 must-beat 集合**（§5）：ACF（`find_length` 與 rank 2/3）、AutoPeriod、SuSS、MWF、全尺度 uniform 融合、隨機單一尺度。機制對其中最強者的差 < 0.02，或 95% CI 包含 0，即 STOP；
- 相同影像編碼預算的簡單策略（隨機或週期尺度）；
- per-dataset oracle 窗：只作上界，不當 label-free 基線；
- all-pairs memory：可行性待證，若可重現才加入。

**指標與統計**（細節見 [G1_CONTROLLED_MATRIX.md](G1_CONTROLLED_MATRIX.md)）：
- 主指標：point-level AUPRC（s_raw 與 s_ewma 分開報）；
- 次要：VUS-PR，以及固定 α 的 F1（repo 與 Orion unweighted 兩種計數）；
- F1-max 只與論文對照；
- 每資料集 macro 與 event-weighted 同報；以序列為單位做配對 bootstrap。

**成本**（`0be0fc5` 設定，T=1680，n = ⌊(T−w)/s⌋+1，s = w/4；序列長度為估計值）：

| 設定 | 窗口數 | 相對固定 240 |
|---|---:|---:|
| 固定 240（stride 60） | 25 | 1× |
| 固定 28（stride 7） | 237 | 9.5× |
| 四尺度 {240, 120, 60, 28} | 424 | 17.0× |

memory pass 另計。只有影像編碼數 ≤ 固定 240 的 2 倍時，才可提出效率主張。

**預先 STOP（細化 #20 §7，不放寬任何一條）**：
1. Phase R：任一資料集 \|ΔF1-max\| > 0.05 → `R_REPRO_GAP_STOP`；授權或資料問題 → `R_DATA_OR_LICENSE_BLOCKED`。
2. G1：`G1_THRESHOLD_ONLY` 或 `G1_NO_SIGNAL` → 停止 O1 的解析度主張。
3. G2：對 must-beat 集合中最強者等效（差 < 0.02 或 CI 含 0）→ STOP。
4. 任何收益若在 Orion unweighted 計數下消失（尤其長事件的 guardrail 資料集）→ 不採計。
5. 非 A3/A4 資料集 ΔM1 macro < −0.02 → 不得宣稱普遍有效。
6. 不以 test labels 選尺度、閾值、融合規則或資料集子集；負結果原樣保留。

**已知風險**：
- 審稿人可能把「選窗」視為調參，所以機制必須 label-free，並以 §5 的 must-beat 集合作為否證對照；
- window 28 的證據只來自 A3/A4，對其他資料集的影響 UNVERIFIED；
- A3/A4 的收益可能部分來自 Gaussian 閾值，G1 用 threshold-free 指標分離。

**下一步（仍未授權）**：
1. 本 v2 再審；
2. owner 確認 Yahoo S5 使用權；
3. 另案申請 Phase R（[PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md)，約 6,000 次影像編碼、本機 CPU）；
4. Phase R 通過後才考慮申請 G1（約 119,000 次影像編碼）。

暫不申請 G2，也不直接做四尺度融合。全程 0 VLM、0 訓練。

## 5. 先例補查：label-free 選窗與預算式 coarse-to-fine（v2 新增）

完整筆記見 [o1_prior_art_window_scale.md](o1_prior_art_window_scale.md)，逐筆清單見 [o1_prior_art_window_scale.csv](evidence/o1_prior_art_window_scale.csv)（48 筆已核對，另有 2 筆 UNVERIFIED）。

- **O1 本身**：在本次檢索範圍內，沒有找到「training-free、對繪圖影像做多時間尺度打分、用 frozen ViT」的工作，也沒有任何一筆判為 SUBSUMES。最接近的幾筆都至少缺兩個條件：
  - ITF-TAD：CWT scalogram，固定窗 256；
  - VETime：只有單一 ACF 週期，且是訓練式；
  - KALEIDO：多種 fold 幾何 + 凍結 MAE，但做的是 forecasting；
  - TAMA：固定窗 + 付費 LMM 放大；
  - ViTs：人工設定窗長，且是訓練式。

  這只是「檢索中未找到」，不是「已證明不存在」。
- **一般原則是先例**：
  - label-free 單一窗長選擇：Ermshaus 等人的 window-size selection 綜述、TSB-AD `find_length`、SPIRAL、VETime；
  - 全長度打分與融合：MERLIN/MERLIN++、MADRID、GDFlex、MAD；
  - 預算式或分層推論：TSB-AutoAD、CARE、TAMA 的放大驗證。
- **must-beat 集合**（G2 必須打贏，取代 v1 只列 ACF 的寫法）：
  1. TSB-AD `find_length`（ACF），以及 `find_length_rank` 的前 3 個候選；
  2. AutoPeriod；
  3. SuSS；
  4. MWF；
  5. 跑完全部候選尺度後做 uniform / rank-mean 融合；
  6. 隨機選一個尺度。

  在 Ermshaus 的異常偵測評比中，AutoPeriod 與 ACF 排名最高。
- **便宜的選擇訊號**：ACF、FFT、AutoPeriod、SuSS、MWF 只看原始序列，不必跑完所有尺度。但它們選的是「週期」。A3/A4 的單點事件與週期的關係，在任何一筆文獻中都沒有測過。
- **保守的剩餘差異**（都屬「未找到」）：
  1. 把「時間跨度／時間↔像素比」當成 frozen-ViT transductive-memory 偵測器的控制軸並量測其作用（ViT4TS 原文把 adaptive window/patch sizing 列為 future work）；
  2. 以事件尺度（密度）而非週期為依據的 label-free 選擇器；
  3. 在同一個 frozen ViT 內做粗窗篩選 → 細窗驗證的尺度級聯。

  新穎性只能表述為「把已知的 label-free 選擇／融合原則移植到 ViT4TS，並以上列 must-beat 集合檢驗」。若 ACF、SuSS、AutoPeriod 或 uniform 融合已拿回大部分 oracle 收益，依 #20 規則 O1 的機制主張失敗。
- **限制**：MADRID 與 GDFlex 的方法段沒有讀到（PDF 只在 Dropbox 的動態 CDN，或需付費），只依摘要與二手描述；部分 2026 preprint 只讀到摘要或部分方法。

## 6. 若不走 O1 的替代

- **O2**（多原型 memory）的證據來自論文自己的 Table 5，但新穎性最弱，必須表述成「median 壓縮誤差」，並以 all-pairs 作為上界。
- **O3**（候選局部放大驗證）與 O1 同根因（時間↔像素解析度），需要付費 VLM（或改用免費 VLM，但就不能與 GPT-4o 數字比較），且 VLM 重複呼叫變異未知。適合在 O1 成立後當第二階段。

## 7. 證據限制（所有子任務的申報）

- 沒有任何 CLIP/VLM 推論，O1–O3 的「效果」全部來自論文表格或標籤層級計算。
- 依賴序列長度的數字（窗口事件密度、像素寬度、污染率）用 Table 4 總點數 ÷ 訊號數估計，標為 PROVISIONAL。
- 論文以 arXiv v2 文字抽取版閱讀；AAAI 正式版差異 UNVERIFIED。
- 引用覆蓋不完整：OpenAlex 只回 2 筆，改用 Semantic Scholar 補到 18 筆；「沒有人做 X」的陳述屬 provisional，新穎性只能寫「有待驗證」。
- E1b 是對已發表 3 位小數 P/R 的算術推論，前提為 pooled 計數、事件數等於 Orion 標籤、表格轉錄正確；不是實際預測的重算。
- MLLM4TS 只讀 v1；TMLR 終稿與程式碼都未取得。
- 審計子任務為讀標籤檔，經使用者核准存取 sintel-orion S3（只下載了 `datasets.csv` 與 `anomalies.csv` 兩個小文字檔）。

## 附件

- [vlm4ts_mechanism_audit.md](vlm4ts_mechanism_audit.md)：論文/程式逐軸審計、D1–D17 不一致清單
- [vlm4ts_optimization_points.csv](evidence/vlm4ts_optimization_points.csv)：11 列候選、證據指標、CPU 否證檢查
- [vlm4ts_paper_f1_per_alpha_parsed.csv](evidence/vlm4ts_paper_f1_per_alpha_parsed.csv)：論文 Tables 1/13–15 解析值
- [vlm4ts_dataset_geometry.csv](evidence/vlm4ts_dataset_geometry.csv)：11 資料集事件幾何（Orion 標籤）
- [mllm4ts_read_notes.md](mllm4ts_read_notes.md)、[mllm4ts_axis_coverage.csv](evidence/mllm4ts_axis_coverage.csv)
- [vlm4ts_landscape_notes.md](vlm4ts_landscape_notes.md)、[vlm4ts_landscape.csv](evidence/vlm4ts_landscape.csv)
- [o1_prior_art_window_scale.md](o1_prior_art_window_scale.md)、[o1_prior_art_window_scale.csv](evidence/o1_prior_art_window_scale.csv)：label-free 選窗、全長度打分、coarse-to-fine 先例補查（v2）
- [vlm4ts_paper_precision_recall_parsed.csv](evidence/vlm4ts_paper_precision_recall_parsed.csv)：論文 Tables 7–9 precision/recall（含 Tweets 疑似對調的標註）
- [vlm4ts_yahoo_event_geometry.csv](evidence/vlm4ts_yahoo_event_geometry.csv)、[vlm4ts_yahoo_window_density.csv](evidence/vlm4ts_yahoo_window_density.csv)：Yahoo 事件長度與每窗事件密度（PROVISIONAL）
- [vlm4ts_label_diagnostics.py](evidence/vlm4ts_label_diagnostics.py)：產生上述標籤層級統計的腳本
- [PHASE_R_PROTOCOL.md](PHASE_R_PROTOCOL.md)、[phase_r_config.json](phase_r_config.json)：Phase R 單一精確設定與閘門（草案，未授權）
- [G1_CONTROLLED_MATRIX.md](G1_CONTROLLED_MATRIX.md)：G1 受控設計、指標定義、判定與成本（草案，未授權）
- [e1_evaluator_toys.py](evidence/e1_evaluator_toys.py)、[e1_toy_table.csv](evidence/e1_toy_table.csv)：E1 合法預測 toy（VLM4TS 評估器 vs Orion 公開入口）
- [e1_published_consistency.py](evidence/e1_published_consistency.py)、[e1_published_pr_integer_consistency.csv](evidence/e1_published_pr_integer_consistency.csv)、[e1_published_f1max_per_truth_bound.csv](evidence/e1_published_f1max_per_truth_bound.csv)：E1b 已發表表格整數一致性
- v1 的 `vlm4ts_tp_fragmentation_check.py` 已移除（其碎片 toy 彼此重疊，Stage 1 產生不了；由上列 v2 檔案取代）
